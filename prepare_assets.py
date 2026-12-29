"""Prepare the exact Qwen2.5 and WikiText files listed in the public manifest."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".deps"))

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SESSION = requests.Session()
SESSION.mount("https://", HTTPAdapter(max_retries=Retry(
    total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))


def resources(root):
    sources = json.loads((root / "data/sources.json").read_text())
    hashes = json.loads((root / "data/hashes.json").read_text())
    base = f"https://huggingface.co/{sources['model_id']}/resolve/{sources['model_revision']}"
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "LICENSE", "model.safetensors"):
        key = f"data/model/{name}"
        yield root / key, f"{base}/{name}", hashes[key]
    wiki = (f"https://huggingface.co/datasets/{sources['dataset_id']}/resolve/"
            f"{sources['dataset_revision']}/wikitext-2-raw-v1")
    for split in ("train", "validation", "test"):
        key = f"data/{split}.parquet"
        yield root / key, f"{wiki}/{split}-00000-of-00001.parquet", hashes[key]


def main():
    from prepare_opt import ensure_asset
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Verify existing files without downloading")
    args = parser.parse_args()
    for path, url, digest in resources(ROOT):
        ensure_asset(path, url, digest, offline=args.offline, session=SESSION)
        print(f"SHA256 verified: {path.relative_to(ROOT)} {digest}", flush=True)


if __name__ == "__main__":
    main()
