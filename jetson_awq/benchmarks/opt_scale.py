"""Isolate scale scoring for OPT layer 0 / fc1, keeping every Pile token."""
import argparse
import gc
import json
import time
from pathlib import Path

import torch
from transformers import OPTConfig

from jetson_awq.assets.pile import OUTPUT_SHA256
from jetson_awq.calibration.edge import OPT_HASH, embedding, load_model_layer
from jetson_awq.calibration.opt import _search, collect_features
from jetson_awq.measurement import hash_file, tensor_sha256
from jetson_awq.runtime import ROOT


@torch.no_grad()
def benchmark(batch):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    folder = ROOT / "data/opt"
    path = folder / "pytorch_model.bin"
    tokens = folder / "pile_tokens.json"
    if hash_file(path) != OPT_HASH or hash_file(tokens) != OUTPUT_SHA256:
        raise ValueError("Unexpected OPT weight or token file")
    ids = torch.tensor(json.loads(tokens.read_text())["blocks"], dtype=torch.long)
    if tuple(ids.shape) != (60, 512):
        raise ValueError("Expected all 60 Pile blocks")
    cfg = OPTConfig.from_pretrained(folder, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    cfg.use_cache = False
    device = torch.device("cuda")
    x = embedding(path, ids, torch.float16, True).to(device)
    layer = load_model_layer(path, cfg, 0, device, torch.float16, True)
    nxt, features = collect_features(layer, x, 4)
    fc = layer.fc1
    inp = features["fc1"]
    del x, nxt, layer, features
    record = dict(
        batch=batch,
        input_sha256=tensor_sha256(ids),
        weight_sha256=tensor_sha256(fc.weight),
        feature_sha256=tensor_sha256(inp),
        feature_shape=list(inp.shape),
        checkpoint_sha256=OPT_HASH,
        torch=torch.__version__,
        module="model.decoder.layers.0.fc1",
        peak_mib=[], base_mib=[], seconds=[],
        source_sha256=hash_file(Path(__file__)),
        search_sha256=hash_file(ROOT / "jetson_awq/calibration/opt.py"),
    )
    # One untimed warm-up followed by three synchronized calls. Peak allocation
    # includes the fixed fc1 parameters and input but no other projections.
    for repeat in range(4):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        scale, info = _search(fc, [fc], inp, batch)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t
        peak = torch.cuda.max_memory_allocated()
        digest = tensor_sha256(scale)
        if repeat == 0:
            record.update(info, scale_sha256=digest)
        else:
            if digest != record["scale_sha256"] or info["index"] != record["index"]:
                raise RuntimeError("Scale choice changed across identical calls")
            record["base_mib"].append(before / 2**20)
            record["seconds"].append(elapsed)
            record["peak_mib"].append(peak / 2**20)
        del scale
    if tensor_sha256(fc.weight) != record["weight_sha256"]:
        raise ValueError("Weight not restored")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=int, choices=(4, 60))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    record = benchmark(args.batch)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as out:
        json.dump(record, out, indent=2, allow_nan=False)
        out.write("\n")
    print(args.out, record["peak_mib"], flush=True)


if __name__ == "__main__":
    main()
