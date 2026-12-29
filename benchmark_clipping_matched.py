"""Audit AWQ clipping speed with matched cleanup policies on real activations.

The original full-function comparison includes upstream gc.collect/empty_cache;
the second mode suppresses those calls inside BOTH implementations. The latter
separates the matrix contraction change from an asymmetric cleanup policy.
It is a clipping-function benchmark, not full calibration or inference timing.
"""
import argparse
from contextlib import ExitStack, contextmanager
import gc
import hashlib
import inspect
import json
from pathlib import Path
import platform
import statistics
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_experiment import (torch, safe_open, Qwen2Config, AutoTokenizer, token_blocks,
                            embed_tokens, load_layer, forward_batched, atomic_json)
from awq.quantize.auto_clip import auto_clip_layer
from grouped_clip import auto_clip_layer_grouped

MODES = ("original_full_call", "matched_no_internal_cleanup")


@contextmanager
def cleanup_policy(mode):
    """Scope patches to one call, restoring originals even if the call fails.

    Mutable counters distinguish suppressed calls from calls that do not exist
    in an implementation. Context creation and restoration are outside timing.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown cleanup policy: {mode}")
    counts = {"gc_collect_suppressed": 0, "cuda_empty_cache_suppressed": 0}
    if mode == "original_full_call":
        yield counts
        return

    def no_gc(*args, **kwargs):
        counts["gc_collect_suppressed"] += 1
        return 0

    def no_empty(*args, **kwargs):
        counts["cuda_empty_cache_suppressed"] += 1

    with ExitStack() as stack:
        stack.enter_context(patch.object(gc, "collect", no_gc))
        stack.enter_context(patch.object(torch.cuda, "empty_cache", no_empty))
        yield counts


def hash_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tensor_sha256(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def measure_call(fn, w, x, config, mode):
    """Equal external cleanup; synchronization brackets the measured function."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with cleanup_policy(mode) as counts:
        start = time.perf_counter()
        output = fn(w, x, 4, config, n_grid=20, max_shrink=.5, n_sample_token=512)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        temporary_mib = (torch.cuda.max_memory_allocated() - base) / 1024**2
    metadata = {"seconds": seconds, "temporary_mib": temporary_mib,
                "precall_cuda_allocated_mib": base / 1024**2,
                "suppressed_cleanup_calls": dict(counts)}
    return output.detach().cpu(), metadata


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/clipping_benchmark_matched.json")
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("at least 3 repetitions are required")
    if args.out.exists():
        parser.error("output exists; choose another path to preserve raw evidence")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; this benchmark requires Jetson GPU access")
    device = torch.device("cuda")
    config = Qwen2Config.from_pretrained(ROOT / "data/model", local_files_only=True)
    config._attn_implementation = "eager"
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "data/model", local_files_only=True)
    ids, info = token_blocks("train", tokenizer, 4, 128, seed=42)
    source_paths = [Path(__file__), ROOT / "run_experiment.py",
                    Path(inspect.getsourcefile(inspect.unwrap(auto_clip_layer))),
                    Path(inspect.getsourcefile(inspect.unwrap(auto_clip_layer_grouped)))]
    result = {
        "status": "running", "repeats": args.repeats, "input": info,
        "sources": json.loads((ROOT / "data/sources.json").read_text()),
        "model_sha256": hash_file(ROOT / "data/model/model.safetensors"),
        "source_sha256": {str(p): hash_file(p) for p in source_paths},
        "environment": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
                        "python": platform.python_version(), "machine": platform.machine()},
        "configuration": {"layer": 0, "dtype": "float16", "calibration_seed": 42,
                          "calibration_tokens": 512, "n_bit": 4, "group_size": 128,
                          "zero_point": True, "n_grid": 20, "max_shrink": .5,
                          "sample_tokens": 512},
        "cleanup": {
            "external_before_every_call": "gc.collect; torch.cuda.empty_cache; CUDA synchronize",
            "original_full_call": "unmodified complete functions, including implementation-specific internal cleanup",
            "matched_no_internal_cleanup": "gc.collect and torch.cuda.empty_cache patched to equal noops inside both functions",
            "patch_setup_and_restore": "excluded from measured interval",
            "timing": "wall-clock complete clipping call plus final CUDA synchronize",
            "order": "alternates broadcast/grouped order each repeat; reverses initial order for second mode",
            "warmup": "one unmeasured call per mode and implementation"},
        "memory_metric": "max_memory_allocated minus pre-call memory_allocated; excludes CUDA context and host RSS",
        "cases": []}
    atomic_json(args.out, result)
    with safe_open(ROOT / "data/model/model.safetensors", framework="pt") as weights:
        hidden = embed_tokens(weights, ids, torch.float16)
        layer = load_layer(weights, config, 0, device, torch.float16)
        features, handles = {}, []
        for name in ["mlp.gate_proj", "mlp.down_proj"]:
            def hook(module, inp, output, name=name):
                features[name] = inp[0].detach().cpu()
            handles.append(layer.get_submodule(name).register_forward_hook(hook))
        try:
            forward_batched(layer, hidden, device, batch_size=4)
        finally:
            for handle in handles:
                handle.remove()
        funcs = {"broadcast": auto_clip_layer, "grouped": auto_clip_layer_grouped}
        quant_config = {"zero_point": True, "q_group_size": 128}
        for name, feature in features.items():
            weight = layer.get_submodule(name).weight.detach()
            x = feature.to(device)
            case = {"name": name, "weight_shape": list(weight.shape),
                    "input_shape": list(x.shape), "weight_sha256": tensor_sha256(weight),
                    "activation_sha256": tensor_sha256(feature), "modes": {}}
            saved_outputs = {}
            for mode_index, mode in enumerate(MODES):
                for method, fn in funcs.items():
                    warm, _ = measure_call(fn, weight, x, quant_config, mode)
                    del warm
                samples = {method: [] for method in funcs}
                thresholds = {}
                orders = []
                for repeat in range(args.repeats):
                    order = ["broadcast", "grouped"] if (repeat + mode_index) % 2 == 0 else ["grouped", "broadcast"]
                    orders.append(order)
                    for method in order:
                        output, measured = measure_call(funcs[method], weight, x, quant_config, mode)
                        samples[method].append(measured)
                        thresholds[method] = output
                saved_outputs[mode] = thresholds
                detail = {"order": orders, "methods": {}}
                for method in funcs:
                    records = samples[method]
                    detail["methods"][method] = {
                        "measurements": records,
                        "seconds_median": statistics.median(r["seconds"] for r in records),
                        "temporary_mib_max": max(r["temporary_mib"] for r in records)}
                detail["speedup"] = detail["methods"]["broadcast"]["seconds_median"] / detail["methods"]["grouped"]["seconds_median"]
                detail["memory_reduction_fraction"] = 1 - detail["methods"]["grouped"]["temporary_mib_max"] / detail["methods"]["broadcast"]["temporary_mib_max"]
                detail["threshold_agreement_fraction"] = (thresholds["broadcast"] == thresholds["grouped"]).float().mean().item()
                detail["threshold_max_abs_difference"] = (thresholds["broadcast"] - thresholds["grouped"]).abs().max().item()
                case["modes"][mode] = detail
                print(name, mode, "speedup", round(detail["speedup"], 3),
                      "temporary MiB", {m: round(d["temporary_mib_max"], 3) for m, d in detail["methods"].items()}, flush=True)
            case["cleanup_does_not_change_thresholds"] = {
                method: torch.equal(saved_outputs[MODES[0]][method], saved_outputs[MODES[1]][method])
                for method in funcs}
            result["cases"].append(case)
            atomic_json(args.out, result)
    result["status"] = "complete"
    atomic_json(args.out, result)


if __name__ == "__main__":
    main()
