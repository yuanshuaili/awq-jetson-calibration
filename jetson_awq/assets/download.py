"""Resumable downloads with SHA256 verification and atomic publication."""

import hashlib
import re
import time

CHECKPOINT_SIZE = 2_631_639_353  # Bytes in the pinned facebook/opt-1.3b checkpoint.
RANGE_BYTES = 32 << 20
RANGE_ATTEMPTS = 4


def make_session():
    """Load requests only for networked runs, after installing local dependencies."""
    import sys

    from jetson_awq.runtime import ROOT

    sys.path.insert(0, str(ROOT / ".deps"))
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    session = requests.Session()
    retry = Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def response_span(response, offset):
    """Return start, exclusive end and total bytes. A full stream may lack a length."""
    if response.status_code == 200:
        # Some servers ignore Range and return the whole object.
        length = response.headers.get("Content-Length")
        size = int(length) if length is not None else None
        return 0, size, size
    if response.status_code != 206:
        raise RuntimeError(f"Unexpected HTTP {response.status_code}")
    value = response.headers.get("Content-Range", "")
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value)
    if match:
        start, last, size = map(int, match.groups())
        if start == offset and start <= last < size:
            return start, last + 1, size
    raise RuntimeError(f"Invalid Content-Range at byte {offset}: {value!r}")


class IncompleteDownload(RuntimeError):
    """A short response can safely be continued at the last written byte."""


def write_response(response, part, start, end):
    with part.open("ab" if start else "wb") as handle:
        if handle.tell() != start:
            raise RuntimeError(f"Partial file changed during download: {part}")
        for chunk in response.iter_content(1 << 20):
            if end is not None and handle.tell() + len(chunk) > end:
                raise RuntimeError(f"Response exceeds declared length: {part}")
            handle.write(chunk)
        if end is not None and handle.tell() != end:
            raise IncompleteDownload(f"Incomplete download: {part}. Rerun to resume.")


def fetch_checkpoint(session, url, part, offset):
    """Retry only interrupted transfers and resume inside the current bounded range."""
    from requests.exceptions import ChunkedEncodingError, ConnectionError, Timeout

    if offset >= CHECKPOINT_SIZE:
        return False  # A complete, valid .part was already handled by ensure_asset.
    while offset < CHECKPOINT_SIZE:
        end = min(offset + RANGE_BYTES, CHECKPOINT_SIZE)
        for attempt in range(RANGE_ATTEMPTS):
            headers = {"Accept-Encoding": "identity", "Range": f"bytes={offset}-{end - 1}"}
            writing = False
            try:
                with session.get(url, headers=headers, stream=True, timeout=(20, 90)) as response:
                    response.raise_for_status()
                    expected = (offset, end, CHECKPOINT_SIZE)
                    if response.status_code != 206 or response_span(response, offset) != expected:
                        raise RuntimeError(
                            f"Invalid checkpoint Content-Range for {headers['Range']}"
                        )
                    writing = True
                    write_response(response, part, offset, end)
                break
            except (ChunkedEncodingError, ConnectionError, Timeout, IncompleteDownload):
                # The file context has closed, so the on-disk length includes buffered writes.
                if writing:
                    offset = part.stat().st_size
                if offset == end:
                    break
                if attempt + 1 == RANGE_ATTEMPTS:
                    raise
                print(f"Retrying checkpoint bytes {offset}-{end - 1}", flush=True)
                time.sleep(2**attempt)
        offset = end
    return True


def fetch_file(session, url, part, offset):
    """Return False if the server rejects an existing partial file."""
    if part.name == "pytorch_model.bin.part":
        return fetch_checkpoint(session, url, part, offset)
    while True:
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with session.get(url, headers=headers, stream=True, timeout=(20, 90)) as response:
            if offset and response.status_code == 416:
                return False
            response.raise_for_status()
            start, end, total = response_span(response, offset)
            write_response(response, part, start, end)
        if end == total:
            return True
        offset = end  # The server limited the range. Request the next segment.


def ensure_asset(path, url, digest, *, offline, session):
    if path.exists():
        if sha256(path) != digest:
            raise RuntimeError(
                f"SHA256 mismatch: {path}. Preserve or move the file before retrying."
            )
        return
    if offline:
        raise RuntimeError(f"Missing offline asset: {path}. Omit --offline to download it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    # A previous run may have finished writing but stopped before the rename.
    if offset and sha256(part) == digest:
        part.replace(path)
        return
    print(f"Downloading {path.name} from byte {offset}", flush=True)
    if not fetch_file(session, url, part, offset) or sha256(part) != digest:
        # A stale or corrupted prefix cannot be repaired by appending more bytes.
        if not offset or not fetch_file(session, url, part, 0) or sha256(part) != digest:
            raise RuntimeError(f"SHA256 mismatch: {part}. File not published.")
    part.replace(path)
