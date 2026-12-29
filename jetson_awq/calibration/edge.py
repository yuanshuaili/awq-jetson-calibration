"""Independent, layer-streamed AWQ calibration on a Jetson. No evaluation or kernel timing."""

import argparse
import gc
import json
import platform
import resource
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from transformers import AutoTokenizer, OPTConfig, Qwen2Config
from transformers.models.opt.modeling_opt import OPTDecoderLayer

from jetson_awq.baseline import auto_clip_layer, pseudo_quantize_tensor
from jetson_awq.calibration.auto_scale_risk import auto_scale_block
from jetson_awq.calibration.grouped_clip import auto_clip_layer_grouped
from jetson_awq.calibration.risk_search import RiskPolicy
from jetson_awq.evaluation.qwen import (
    apply_scales,
    atomic_json,
    available_mib,
    layer_kwargs,
    token_blocks,
)
from jetson_awq.measurement import cleanup_policy, hash_file, tensor_sha256
from jetson_awq.runtime import ROOT

QCFG = {"zero_point": True, "q_group_size": 128}
OPT_HASH = "cf7d5c970d6ddbd3b03009b397c0422e147edd5c8020d47a8d2fac0b11a3b08d"


def budget_nvml_assertion(budget_mib, exc):
    # On some Jetson builds, describing an allocator failure triggers an NVML
    # assert before a normal CUDA OOM exception can be created. Keep it distinct.
    return (
        budget_mib is not None
        and isinstance(exc, RuntimeError)
        and "NVML_SUCCESS == r INTERNAL ASSERT FAILED" in str(exc)
        and "CUDACachingAllocator.cpp" in str(exc)
    )


def budget_fraction(mib, total_bytes):
    if total_bytes <= 0 or not 0 < mib * 2**20 <= total_bytes:
        raise ValueError("CUDA budget must be positive and within device memory")
    return mib * 2**20 / total_bytes


def broadcast_bytes(out_dim, in_dim, tokens, item_size):
    if out_dim % 64 or in_dim % 128 or min(out_dim, in_dim, tokens, item_size) <= 0:
        raise ValueError("Invalid matrix dimensions or element size")
    return (256 if out_dim % 256 == 0 else 64) * tokens * in_dim * item_size


def snapshot(module):
    return {name: t.detach().cpu().clone() for name, t in module.state_dict().items()}


def clip_threshold(weight, x, bits, backend):
    if backend not in ("broadcast", "grouped"):
        raise ValueError("Unknown clipping backend")
    fn = auto_clip_layer if backend == "broadcast" else auto_clip_layer_grouped
    n = min(512, x.numel() // x.shape[-1])
    with cleanup_policy("matched_no_internal_cleanup"):
        return fn(weight, x, bits, QCFG, n_sample_token=n)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def mem_sample():
    info = dict(
        line.split(":", 1)
        for line in Path("/proc/self/status").read_text().splitlines()
        if ":" in line
    )
    return float(info["VmRSS"].split()[0]) / 1024, available_mib()


@contextmanager
def monitor(results, device):
    initial, system = mem_sample()
    results.update(
        start_rss_mib=initial,
        sampled_peak_rss_mib=initial,
        start_available_mib=system,
        min_available_mib=system,
        sample_period_ms=50,
    )
    done = threading.Event()

    def sample():
        while True:
            rss, free = mem_sample()
            results["sampled_peak_rss_mib"] = max(results["sampled_peak_rss_mib"], rss)
            results["min_available_mib"] = min(results["min_available_mib"], free)
            if done.wait(0.05):
                return

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        yield
    finally:
        done.set()
        thread.join()
        results["process_hwm_mib"] = peak_rss()
        if device.type == "cuda":
            results["cuda_reserved_peak_mib"] = torch.cuda.max_memory_reserved() / 2**20
        results["cuda_allocated_peak_mib"] = (
            torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
        )


def load_model_layer(path, config, index, device, dtype, opt):
    # Qwen RoPE inv_freq is non-persistent: state_dict cannot materialize it
    # from meta. Use exactly the validated full initialization of the PPL run.
    if not opt:
        from jetson_awq.evaluation.qwen import load_layer

        with safe_open(path, framework="pt") as weights:
            layer = load_layer(weights, config, index, device, dtype)
        if any(t.is_meta for t in layer.buffers()):
            raise RuntimeError("Unmaterialized Qwen buffers")
        return layer
    with torch.device("meta"):
        layer = OPTDecoderLayer(config)
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    prefix = (
        f"model.decoder.layers.{index}."
        if "model.decoder.embed_tokens.weight" in weights
        else f"decoder.layers.{index}."
    )
    sd = {
        k[len(prefix) :]: v.to(device=device, dtype=dtype, copy=True)
        for k, v in weights.items()
        if k.startswith(prefix)
    }
    layer.load_state_dict(sd, assign=True)
    return layer.eval()


def embedding(path, ids, dtype, opt):
    if opt:
        sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if "decoder.embed_tokens.weight" in sd:
            sd = {"model." + k: v for k, v in sd.items()}
        return sd["model.decoder.embed_tokens.weight"][ids].to(dtype) + sd[
            "model.decoder.embed_positions.weight"
        ][2 : ids.shape[1] + 2].to(dtype)
    with safe_open(path, framework="pt") as weights:
        return weights.get_tensor("model.embed_tokens.weight")[ids].to(dtype)


@torch.no_grad()
def one_layer(layer, x, opt, bits, backend, device, progress):
    progress["stage"] = "forward"
    features = {}

    def capture(name):
        def hook(module, inp, out):
            features[name] = inp[0].detach().cpu()

        return hook

    hooks = [
        m.register_forward_hook(capture(n))
        for n, m in layer.named_modules()
        if isinstance(m, torch.nn.Linear)
    ]
    # OPT SDPA uses its own causal mask for unpadded blocks.
    kwargs = {} if opt else layer_kwargs(x)
    try:
        nxt = layer(x, **kwargs)[0].cpu()
    finally:
        for h in hooks:
            h.remove()
    progress["stage"] = "scale_search"
    traces = []
    policy = RiskPolicy(mode="mean")
    groups = auto_scale_block(
        layer,
        kwargs.copy(),
        w_bit=bits,
        q_config=QCFG,
        input_feat=features,
        policy=policy,
        trace=traces,
    )
    sel = apply_scales(layer, groups, features, traces, policy)
    sync(device)
    clip_start = time.perf_counter()
    maxima = {}
    for name, linear in layer.named_modules():
        if isinstance(linear, torch.nn.Linear) and not any(
            t in name for t in ("q_", "k_", "query", "key", "Wqkv")
        ):
            w = linear.weight
            progress["stage"] = "clip/" + name
            z = features[name].to(device)
            if device.type == "cuda":
                tokens = z.numel() // z.shape[-1]
                sampled = len(range(0, tokens, max(1, tokens // 512)))
                progress["clip_context"] = dict(
                    matrix=name,
                    shape=list(w.shape),
                    tokens=sampled,
                    analytic_broadcast_product_mib=broadcast_bytes(
                        *w.shape, sampled, w.element_size()
                    )
                    / 2**20,
                    allocated_before_mib=torch.cuda.memory_allocated() / 2**20,
                    reserved_before_mib=torch.cuda.memory_reserved() / 2**20,
                )
            maxima[name] = clip_threshold(w, z, bits, backend)
            del z
    sync(device)
    clip_seconds = time.perf_counter() - clip_start
    progress["stage"] = "quantize"
    for name, linear in layer.named_modules():
        if not isinstance(linear, torch.nn.Linear):
            continue
        w = linear.weight
        if name in maxima:
            m = maxima[name]
            w.view(*m.shape[:2], -1).clamp_(-m, m)
        w.copy_(pseudo_quantize_tensor(w, n_bit=bits, **QCFG))
    sync(device)
    return nxt, dict(
        clip_seconds=clip_seconds,
        scale_indices=[s["selected_index"] for s in sel],
        threshold_sha256={n: tensor_sha256(v) for n, v in maxima.items()},
    )


def inputs(args):
    opt = args.model == "opt"
    if opt:
        folder = ROOT / "data/opt"
        path = folder / "pytorch_model.bin"
        config = OPTConfig.from_pretrained(folder, local_files_only=True)
        config._attn_implementation = "sdpa"
        from jetson_awq.assets.pile import OUTPUT_SHA256

        if hash_file(folder / "pile_tokens.json") != OUTPUT_SHA256:
            raise ValueError("Unexpected Pile calibration")
        pile = json.loads((folder / "pile_tokens.json").read_text())
        ids = torch.tensor(pile["blocks"], dtype=torch.long)
        if args.tokens:
            if args.tokens > ids.numel() or (args.tokens > 512 and args.tokens % 512):
                raise ValueError("Choose <=512 tokens or a multiple of 512 within Pile")
            ids = ids.flatten()[: args.tokens].reshape(-1, min(args.tokens, 512))
        expected = OPT_HASH
    else:
        folder = ROOT / "data/model"
        path = folder / "model.safetensors"
        config = Qwen2Config.from_pretrained(folder, local_files_only=True)
        config._attn_implementation = "eager"
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        ids, _ = token_blocks("train", tok, 4, 128, 42)
        if not 1 <= args.tokens <= 512 or (args.tokens > 128 and args.tokens % 128):
            raise ValueError("Choose <=128 tokens or 128,256,384,512 for Qwen")
        ids = ids.flatten()[: args.tokens].reshape(-1, min(args.tokens, 128))
        expected = json.loads((ROOT / "data/hashes.json").read_text())[
            "data/model/model.safetensors"
        ]
    if hash_file(path) != expected:
        raise ValueError("Weight SHA256 mismatch")
    return path, config, ids, expected


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["qwen", "opt"], required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--backend", choices=["broadcast", "grouped"], required=True)
    p.add_argument(
        "--tokens", type=int, default=0, help="0 uses all official Pile calibration blocks for OPT"
    )
    p.add_argument("--budget-mib", type=int, help="Limit this process CUDA allocator only")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save-dir", type=Path)
    p.add_argument("--layers", type=int, default=24)
    args = p.parse_args()
    if args.out.exists() or args.tokens < 0 or not 1 <= args.layers <= 24:
        p.error("Choose a new output file, nonnegative token count and 1..24 layers")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    opt = args.model == "opt"
    device = torch.device(args.device)
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    bits = 3 if opt else 4
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if args.budget_mib is not None:
        if device.type != "cuda":
            p.error("--budget-mib requires --device cuda")
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(budget_fraction(args.budget_mib, total), 0)
    path, config, ids, weight_hash = inputs(args)
    result = dict(
        status="running",
        budget_mib=args.budget_mib,
        started=datetime.now().astimezone().isoformat(),
        model="facebook/opt-1.3b" if opt else "Qwen/Qwen2.5-0.5B",
        weight_sha256=weight_hash,
        bits=bits,
        group_size=128,
        zero_point=True,
        input_shape=list(ids.shape),
        input_sha256=tensor_sha256(ids),
        calibration_source="pile-val-backup" if opt else "WikiText-2 train",
        seed=42,
        device=str(device),
        dtype=str(dtype),
        threads=args.threads,
        backend=args.backend,
        hardware=Path("/proc/device-tree/model").read_text().strip("\0")
        if Path("/proc/device-tree/model").exists()
        else platform.machine(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        layers=[],
        memory={},
        source_sha256={
            str(f.relative_to(ROOT)): hash_file(f)
            for f in [
                Path(__file__).resolve(),
                ROOT / "jetson_awq/calibration/grouped_clip.py",
                ROOT / "jetson_awq/calibration/risk_search.py",
                ROOT / "jetson_awq/calibration/auto_scale_risk.py",
                ROOT / "jetson_awq/evaluation/qwen.py",
                ROOT / "jetson_awq/measurement.py",
            ]
        },
    )
    atomic_json(args.out, result)
    gc.collect()
    sync(device)
    progress = {"stage": "embedding", "layer": None}
    try:
        with monitor(result["memory"], device):
            start = time.perf_counter()
            x = embedding(path, ids, dtype, opt)
            for i in range(args.layers):
                if available_mib() < 550:
                    raise MemoryError("Low system memory before next layer")
                progress.update(stage="load", layer=i)
                t = time.perf_counter()
                layer = load_model_layer(path, config, i, device, dtype, opt)
                x, info = one_layer(layer, x.to(device), opt, bits, args.backend, device, progress)
                info["compute_seconds"] = time.perf_counter() - t
                if args.save_dir:
                    torch.save(
                        {
                            k: v.to(device="cpu", dtype=torch.float16)
                            for k, v in layer.state_dict().items()
                        },
                        args.save_dir / f"layer_{i:02d}.pt",
                    )
                del layer
                info.update(
                    index=i, elapsed_seconds=time.perf_counter() - start, process_hwm_mib=peak_rss()
                )
                result["layers"].append(info)
                atomic_json(args.out, result)
                print(
                    f"{args.backend} {i + 1:2}/{args.layers} {info['elapsed_seconds']:.2f}s RSS HWM {peak_rss():.1f} MiB",
                    flush=True,
                )
            sync(device)
            result.update(
                wall_seconds=time.perf_counter() - start,
                compute_seconds=sum(r["compute_seconds"] for r in result["layers"]),
                clip_seconds=sum(r["clip_seconds"] for r in result["layers"]),
                saved_fp16_layers=bool(args.save_dir),
            )
        result["status"] = "complete" if args.layers == config.num_hidden_layers else "partial"
    except torch.cuda.OutOfMemoryError as e:
        result.update(
            status="budget_oom" if args.budget_mib else "oom",
            error=str(e),
            failed_stage=progress["stage"],
            failed_layer=progress["layer"],
            allocated_at_error_mib=torch.cuda.memory_allocated() / 2**20,
            reserved_at_error_mib=torch.cuda.memory_reserved() / 2**20,
            elapsed_before_error_s=time.perf_counter() - start,
        )
        print(result["status"], progress, str(e), flush=True)
        if args.budget_mib is None:
            raise
    except Exception as e:
        result.update(
            status="failed",
            error=str(e),
            failed_stage=progress["stage"],
            failed_layer=progress["layer"],
        )
        if not budget_nvml_assertion(args.budget_mib, e):
            raise
        result.update(
            status="budget_nvml_error",
            allocated_at_error_mib=torch.cuda.memory_allocated() / 2**20,
            reserved_at_error_mib=torch.cuda.memory_reserved() / 2**20,
            elapsed_before_error_s=time.perf_counter() - start,
        )
        print(result["status"], progress, str(e), flush=True)
    finally:
        if result.get("failed_stage", "").startswith("clip/"):
            result["clip_context"] = progress.get("clip_context")
        atomic_json(args.out, result)


if __name__ == "__main__":
    main()
