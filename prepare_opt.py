"""Fetch or verify OPT-1.3B, its official AWQ cache and the WikiText test split.

The Pile calibration input has its own pinned provenance in prepare_pile.py.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent
OPT_REVISION = "3f5c25d0bc631cb57ac65913f76e22c2dfb61d62"
AWQ_REVISION = "0e923cdca92648b7b07f76c1da5e94e218f69109"
OPT_SHA256 = {
    "LICENSE.md": "11203fa656a6dfd929ded198012b18d5d0f2b95e24d13298be37b70c327329a4",
    "config.json": "f1aaceefb7d34d346e9b0400d95fdb4970567bcbe1d4aba1068c5402099b644f",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "special_tokens_map.json": "0f3cd5f307a2735cfee31ddf33be88655e8be165ee2cdc26ced966f04258adf0",
    "tokenizer_config.json": "d1e4185b43a0a06421ab7218d5c1a775350bd13024507b34fbed25dcf6c14c6b",
    "vocab.json": "06b4d46c8e752d410213d9548eb27a54db70fda0319b6271fb8d59dead5e1cab",
    "pytorch_model.bin": "cf7d5c970d6ddbd3b03009b397c0422e147edd5c8020d47a8d2fac0b11a3b08d",
}
AWQ_FILE = "opt-1.3b-w3-g128.pt"
AWQ_SHA256 = "781c946dfe593890f7d067b09588774a7ceedc6ad20de1dbafcd90ff76c479bb"
CHECKPOINT_SIZE = 2_631_639_353  # Bytes in the pinned facebook/opt-1.3b checkpoint.
RANGE_BYTES = 32 << 20
RANGE_ATTEMPTS = 4


def resources(root):
    data = root / "data"
    sources = json.loads((data / "sources.json").read_text())
    hashes = json.loads((data / "hashes.json").read_text())
    wiki = (f"https://huggingface.co/datasets/{sources['dataset_id']}/resolve/"
            f"{sources['dataset_revision']}/wikitext-2-raw-v1/test-00000-of-00001.parquet")
    yield data / "test.parquet", wiki, hashes["data/test.parquet"]
    for name, digest in OPT_SHA256.items():
        url = f"https://huggingface.co/facebook/opt-1.3b/resolve/{OPT_REVISION}/{name}"
        yield data / "opt" / name, url, digest
    url = f"https://huggingface.co/datasets/mit-han-lab/awq-model-zoo/resolve/{AWQ_REVISION}/{AWQ_FILE}"
    yield data / "opt" / AWQ_FILE, url, AWQ_SHA256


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
                        raise RuntimeError(f"Invalid checkpoint Content-Range for {headers['Range']}")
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
                time.sleep(2 ** attempt)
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
            raise RuntimeError(f"SHA256 mismatch: {path}. Preserve or move the file before retrying.")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Only verify complete local files")
    args = parser.parse_args()
    session = None
    if not args.offline:
        sys.path.insert(0, str(ROOT / ".deps"))
        from prepare_assets import SESSION  # Shared requests retry policy for public Hugging Face URLs.
        session = SESSION
    for path, url, digest in resources(ROOT):
        ensure_asset(path, url, digest, offline=args.offline, session=session)
        print(f"SHA256 verified: {path.relative_to(ROOT)} {digest}", flush=True)


if __name__ == "__main__":
    main()
