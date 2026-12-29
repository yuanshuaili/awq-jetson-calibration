"""Measure AWQ clipping on real layer-0 weights and WikiText activations."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen2Config

from jetson_awq.baseline import auto_clip_layer
from jetson_awq.calibration.grouped_clip import auto_clip_layer_grouped
from jetson_awq.evaluation.qwen import (
    atomic_json,
    embed_tokens,
    forward_batched,
    load_layer,
    token_blocks,
)
from jetson_awq.runtime import ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", type=Path, default=ROOT / "artifacts/clipping_benchmark.json")
    args = p.parse_args()
    if args.out.exists():
        p.error("output already exists; preserve raw benchmark evidence")
    torch.set_num_threads(2)
    device = torch.device("cuda")
    config = Qwen2Config.from_pretrained(ROOT / "data/model", local_files_only=True)
    config._attn_implementation = "eager"
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "data/model", local_files_only=True)
    ids, info = token_blocks("train", tokenizer, 4, 128, seed=42)
    result = {
        "status": "running",
        "repeats": args.repeats,
        "input": info,
        "memory_metric": "torch.cuda.max_memory_allocated minus pre-call allocated; excludes context and host RSS",
        "cases": [],
        "environment": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name()},
    }
    with torch.no_grad(), safe_open(ROOT / "data/model/model.safetensors", framework="pt") as sf:
        hidden = embed_tokens(sf, ids, torch.float16)
        layer = load_layer(sf, config, 0, device, torch.float16)
        features = {}
        handles = []
        for name in ["mlp.gate_proj", "mlp.down_proj"]:
            m = layer.get_submodule(name)

            def hook(m, inp, out, name=name):
                features[name] = inp[0].detach().cpu()

            handles.append(m.register_forward_hook(hook))
        # One batch collects all calibration inputs in a single hook invocation.
        forward_batched(layer, hidden, device, batch_size=4)
        for h in handles:
            h.remove()
        for name in features:
            w = layer.get_submodule(name).weight.detach()
            x = features[name].to(device)
            cfg = {"zero_point": True, "q_group_size": 128}
            case = {
                "name": name,
                "weight_shape": list(w.shape),
                "tokens": x.numel() // x.shape[-1],
                "methods": {},
            }
            clips = {}
            # Alternate order across repetitions to reduce a simple ordering bias.
            timings = {"broadcast": [], "grouped": []}
            peaks = {"broadcast": [], "grouped": []}
            funcs = {"broadcast": auto_clip_layer, "grouped": auto_clip_layer_grouped}
            for method, fn in funcs.items():
                fn(w, x, 4, cfg)  # warm up each implementation
                torch.cuda.synchronize()
            for repeat in range(args.repeats):
                order = ["broadcast", "grouped"] if repeat % 2 == 0 else ["grouped", "broadcast"]
                for method in order:
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    out = funcs[method](w, x, 4, cfg)
                    torch.cuda.synchronize()
                    timings[method].append(time.perf_counter() - start)
                    peaks[method].append((torch.cuda.max_memory_allocated() - base) / 1024**2)
                    clips[method] = out.cpu()
                    del out
            for method in funcs:
                case["methods"][method] = {
                    "seconds": timings[method],
                    "seconds_median": statistics.median(timings[method]),
                    "temporary_mib": peaks[method],
                    "temporary_mib_max": max(peaks[method]),
                }
            case["threshold_agreement_fraction"] = (
                (clips["broadcast"] == clips["grouped"]).float().mean().item()
            )
            case["threshold_max_abs_difference"] = (
                (clips["broadcast"] - clips["grouped"]).abs().max().item()
            )
            case["speedup"] = (
                case["methods"]["broadcast"]["seconds_median"]
                / case["methods"]["grouped"]["seconds_median"]
            )
            case["memory_reduction_fraction"] = (
                1
                - case["methods"]["grouped"]["temporary_mib_max"]
                / case["methods"]["broadcast"]["temporary_mib_max"]
            )
            result["cases"].append(case)
            atomic_json(args.out, result)
            print(json.dumps(case, ensure_ascii=False), flush=True)
    result["status"] = "complete"
    atomic_json(args.out, result)


if __name__ == "__main__":
    main()
