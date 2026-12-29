"""Fetch or verify OPT-1.3B, its official AWQ cache and the WikiText test split.

The Pile calibration input has its own pinned provenance in jetson_awq/assets/pile.py.
"""

import argparse
import json

from jetson_awq.assets.download import ensure_asset, make_session
from jetson_awq.runtime import ROOT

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


def resources(root):
    data = root / "data"
    sources = json.loads((data / "sources.json").read_text())
    hashes = json.loads((data / "hashes.json").read_text())
    wiki = (
        f"https://huggingface.co/datasets/{sources['dataset_id']}/resolve/"
        f"{sources['dataset_revision']}/wikitext-2-raw-v1/test-00000-of-00001.parquet"
    )
    yield data / "test.parquet", wiki, hashes["data/test.parquet"]
    for name, digest in OPT_SHA256.items():
        url = f"https://huggingface.co/facebook/opt-1.3b/resolve/{OPT_REVISION}/{name}"
        yield data / "opt" / name, url, digest
    url = f"https://huggingface.co/datasets/mit-han-lab/awq-model-zoo/resolve/{AWQ_REVISION}/{AWQ_FILE}"
    yield data / "opt" / AWQ_FILE, url, AWQ_SHA256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Only verify complete local files")
    args = parser.parse_args()
    session = None if args.offline else make_session()
    for path, url, digest in resources(ROOT):
        ensure_asset(path, url, digest, offline=args.offline, session=session)
        print(f"SHA256 verified: {path.relative_to(ROOT)} {digest}", flush=True)


if __name__ == "__main__":
    main()
