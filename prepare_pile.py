"""Reproduce llm-awq's 128-sample Pile calibration for facebook/opt-1.3b.

Run after preparing the tokenizer in data/opt. Only the local cache holds raw
documents. --offline validates the prepared JSON or builds it from that cache.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".deps"))
MODEL = ROOT / "data/opt"
OUTPUT = MODEL / "pile_tokens.json"
ARCHIVE = ROOT / ".cache_pile/val.jsonl.zst"
SOURCE = "mit-han-lab/pile-val-backup"
REVISION = "2f5e46ae6a69cf0dce4b12f78241c408936ca0e4"
URL = f"https://huggingface.co/datasets/{SOURCE}/resolve/{REVISION}/{ARCHIVE.name}"
SOURCE_SHA256 = "264c875d8bbd355d8daa9d032b75fd8fb91606218bb84dd1155b203fcd5fab92"
SOURCE_ROWS = 214670  # JSONL records in the pinned, SHA256-verified archive
OUTPUT_SHA256 = "4c8e8bc194b06e21a35eaeed4e2d718aa409079e0175c569954460db002fd000"
SEED = 42
N_SAMPLES = 128
BLOCK_SIZE = 512
TOKENIZER_FILES = ("config.json", "merges.txt", "special_tokens_map.json",
                   "tokenizer_config.json", "vocab.json")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_archive(offline):
    if not ARCHIVE.exists():
        if offline:
            raise FileNotFoundError(f"Offline preparation needs {ARCHIVE} or {OUTPUT}")
        from prepare_assets import SESSION
        from prepare_opt import ensure_asset
        ensure_asset(ARCHIVE, URL, SOURCE_SHA256, offline=False, session=SESSION)
    if sha256(ARCHIVE) != SOURCE_SHA256:
        raise ValueError(f"Unexpected Pile SHA256. Check the cached file at {ARCHIVE}")


def shuffled_texts(path, row_count, window=512):
    """Apply Dataset.shuffle to all row IDs, buffering only a few documents."""
    import numpy as np
    import pyarrow as pa

    order = np.random.default_rng(SEED).permutation(row_count)
    for start in range(0, len(order), window):
        indices = order[start:start + window].tolist()
        wanted = set(indices)
        selected = {}
        stream = pa.input_stream(str(path), compression="zstd")
        with io.BufferedReader(stream, buffer_size=1 << 20) as lines:
            count = 0
            for count, line in enumerate(lines, start=1):
                if count - 1 in wanted:
                    selected[count - 1] = json.loads(line)["text"]
        if count != row_count:
            raise ValueError(f"Expected {row_count} Pile records, read {count}")
        for index in indices:
            yield selected[index]


def calibrate(texts, tokenizer, n_samples=N_SAMPLES):
    """Mirror MIT HAN Lab llm-awq's awq/utils/calib_data.py."""
    ids = []
    accepted = skipped_long = skipped_empty = 0
    for text in texts:
        encoded = tokenizer.encode(text.strip())
        if len(encoded) > 512:
            skipped_long += 1
            continue
        if not encoded:
            skipped_empty += 1
            continue
        ids.extend(encoded)
        accepted += 1
        if accepted == n_samples:
            break
    if accepted != n_samples:
        raise ValueError(f"Accepted {accepted} documents, expected {n_samples}")
    used = len(ids) // BLOCK_SIZE * BLOCK_SIZE
    blocks = [ids[i:i + BLOCK_SIZE] for i in range(0, used, BLOCK_SIZE)]
    stats = dict(n_samples=accepted, scanned_rows=accepted + skipped_long + skipped_empty,
                 skipped_long=skipped_long, skipped_empty=skipped_empty,
                 block_size=BLOCK_SIZE, n_blocks=len(blocks), n_tokens=used,
                 dropped_tokens=len(ids) - used)
    return stats, blocks


def build(offline, tokenizer_hashes):
    get_archive(offline)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=False, local_files_only=True)
    if tokenizer.encode("") != [2]:
        raise ValueError("Expected OPT's tokenizer with add_bos_token=True and BOS id 2")
    stats, blocks = calibrate(shuffled_texts(ARCHIVE, SOURCE_ROWS), tokenizer)
    digest = hashlib.sha256(json.dumps(blocks, separators=(",", ":")).encode()).hexdigest()
    return dict(source=SOURCE, revision=REVISION, split="validation", source_sha256=SOURCE_SHA256,
                source_rows=SOURCE_ROWS, seed=SEED, tokenizer=tokenizer.__class__.__name__,
                tokenizer_sha256=tokenizer_hashes, bos_token_id=tokenizer.bos_token_id,
                **stats, blocks_sha256=digest, blocks=blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true",
                        help="Check existing tokens or rebuild from the local archive without downloading.")
    args = parser.parse_args()
    tokenizer_hashes = {name: sha256(MODEL / name) for name in TOKENIZER_FILES}
    check_only = args.offline and OUTPUT.exists()
    if check_only:
        payload = OUTPUT.read_bytes()
    else:
        result = build(args.offline, tokenizer_hashes)
        payload = (json.dumps(result, separators=(",", ":")) + "\n").encode()
    if hashlib.sha256(payload).hexdigest() != OUTPUT_SHA256:
        raise ValueError("Pile calibration differs from the pinned OPT-1.3B reference")
    result = json.loads(payload)
    if result["tokenizer_sha256"] != tokenizer_hashes:
        raise ValueError("Current tokenizer differs from the calibration inputs")
    if not check_only:
        temp = OUTPUT.with_suffix(".json.part")
        temp.write_bytes(payload)
        temp.replace(OUTPUT)
    print(f"{OUTPUT}: {result['n_samples']} samples -> {result['n_blocks']} blocks "
          f"of {result['block_size']} tokens, SHA256 {sha256(OUTPUT)}")


if __name__ == "__main__":
    # Tokenizer only. Avoid importing model frameworks on a low-memory Jetson.
    os.environ.update(USE_TORCH="0", USE_TF="0", USE_FLAX="0")
    main()
