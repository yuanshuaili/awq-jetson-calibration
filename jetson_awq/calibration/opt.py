"""Local W3-g128 OPT calibration with bounded candidate error buffers.

Recompute all scales and clipping thresholds on the Nano. Never reads the MIT
AWQ cache, WikiText validation or test data. The saved per-layer tensors are
FP16 quantize/dequantize simulation, not packed INT3 inference weights.
"""

import argparse
import gc
import json
import math
import time
from datetime import datetime
from pathlib import Path

import torch
import transformers
from transformers import OPTConfig

from jetson_awq.assets.pile import OUTPUT_SHA256
from jetson_awq.baseline import auto_scale_block, pseudo_quantize_tensor, scale_fc_fc, scale_ln_fcs
from jetson_awq.calibration.edge import (
    OPT_HASH,
    QCFG,
    clip_threshold,
    embedding,
    load_model_layer,
    monitor,
    sync,
)
from jetson_awq.evaluation.qwen import atomic_json, available_mib
from jetson_awq.measurement import hash_file, tensor_sha256
from jetson_awq.runtime import ROOT

# OPT's Q/K/V share an input. Only V is clipped. FC1 and FC2 input hooks
# receive flattened [batch * sequence, width] tensors in this Transformers version.
GROUPS = (
    (
        "self_attn_layer_norm",
        ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
        "self_attn",
    ),
    ("self_attn.v_proj", ("self_attn.out_proj",), "self_attn.out_proj"),
    ("final_layer_norm", ("fc1",), "fc1"),
    ("fc1", ("fc2",), "fc2"),
)


def sample_rows(x):
    flat = x.reshape(-1, x.shape[-1])
    return flat[:: max(1, len(flat) // 512)].contiguous()


@torch.no_grad()
def collect_features(layer, x, batch):
    features = {}

    def capture(name):
        def hook(module, inp):
            row = inp[0].view(len(piece), x.shape[1], -1)
            if name not in features:
                features[name] = x.new_empty((*x.shape[:2], row.shape[-1]))
            features[name][offset : offset + len(piece)].copy_(row)

        return hook

    handles = [
        layer.get_submodule(names[0]).register_forward_pre_hook(capture(names[0]))
        for _, names, _ in GROUPS
    ]
    next_x = torch.empty_like(x)
    try:
        for offset in range(0, len(x), batch):
            piece = x[offset : offset + batch]
            next_x[offset : offset + len(piece)].copy_(layer(piece, use_cache=False)[0])
    finally:
        for h in handles:
            h.remove()
    return next_x, features


def _out(block, x):
    output = block(x)
    return output[0] if isinstance(output, tuple) else output


@torch.no_grad()
def _search(block, linears, x, batch):
    # Preserve the upstream reduction order for channel scales: rounding a
    # near-tie here can move a weight across a discrete quantizer boundary.
    # The FP16 magnitude buffer is released before collecting the references.
    chunks = x.split(batch)
    activation = x.reshape(-1, x.shape[-1]).abs().mean(0)
    refs = [_out(block, z) for z in chunks]
    output_size = sum(y.numel() for y in refs)
    # Original tensors stay untouched. Restore all bindings even on an exception.
    old = [m.weight for m in linears]
    scores = []
    scales = []
    try:
        for i in range(20):
            s = activation.pow(i / 20).clamp(min=1e-4)
            s = s / (s.max() * s.min()).sqrt()
            scales.append(s)
            for m, w in zip(linears, old):
                q = pseudo_quantize_tensor(w * s, n_bit=3, **QCFG)
                m.weight = torch.nn.Parameter(q / s, requires_grad=False)
                del q
            # Weight each element equally, including a shorter last batch.
            totals = []
            for z, y in zip(chunks, refs):
                diff = (y - _out(block, z)).float()
                totals.append(diff.square_().sum())
                del diff
            scores.append(torch.stack(totals).sum() / output_size)
    finally:
        for m, w in zip(linears, old):
            m.weight = w
    scores = torch.stack(scores).tolist()
    if not all(map(math.isfinite, scores)):
        raise ArithmeticError("Non-finite candidate scores")
    best = min(range(len(scores)), key=scores.__getitem__)
    return scales[best], dict(index=best, mse=scores)


@torch.no_grad()
def find_scales(layer, features, batch):
    groups, logs = [], []
    for prev, names, inspect in GROUPS:
        s, record = _search(
            layer.get_submodule(inspect),
            [layer.get_submodule(n) for n in names],
            features[names[0]],
            batch,
        )
        groups.append((prev, names, s))
        logs.append(dict(record, module=inspect))
    return groups, logs


@torch.no_grad()
def calibrate_layer(
    layer, x, batch, *, scale_search="batched", backend="grouped", search_batch=None, progress=None
):
    """Keep activation capture identical across scale and clipping implementations."""
    if scale_search not in ("upstream", "batched") or backend not in ("grouped", "broadcast"):
        raise ValueError("Unsupported OPT calibration policy")
    progress = {} if progress is None else progress
    progress["stage"] = "feature_capture"
    nxt, features = collect_features(layer, x, batch)
    sync(x.device)
    progress["stage"] = "scale_search"
    start = time.perf_counter()
    if scale_search == "upstream":
        # Run the unmodified upstream search. It returns CPU scales, not grid indices.
        groups = auto_scale_block(layer, {}, 3, QCFG, features)
        groups = [(prev, names, scale.to(x.device)) for prev, names, scale in groups]
        logs = []
    else:
        groups, logs = find_scales(layer, features, search_batch or batch)
    sync(x.device)
    scale_seconds = time.perf_counter() - start
    # This is cumulative from calibration start, not an isolated operator peak.
    peak_to_search = torch.cuda.max_memory_allocated() / 2**20 if x.is_cuda else None
    progress["stage"] = "apply_scales"
    # The reference implementation divides the features before decimation.
    # A channelwise division commutes with row selection. Save only used rows.
    sampled = {}
    for prev, names, scale in groups:
        modules = [layer.get_submodule(n) for n in names]
        parent = layer.get_submodule(prev)
        if isinstance(parent, torch.nn.Linear):
            scale_fc_fc(parent, modules[0], scale)
        else:
            scale_ln_fcs(parent, modules, scale)
        sampled[names[-1]] = sample_rows(features.pop(names[0])) / scale
    sync(x.device)
    start = time.perf_counter()
    bounds = {}
    for n, z in sampled.items():
        progress["stage"] = "clip/" + n
        bounds[n] = clip_threshold(layer.get_submodule(n).weight, z, 3, backend)
    sync(x.device)
    clip_seconds = time.perf_counter() - start
    progress["stage"] = "quantize"
    for name, m in layer.named_modules():
        if isinstance(m, torch.nn.Linear):
            if name in bounds:
                lim = bounds[name]
                m.weight.view(*lim.shape[:2], -1).clamp_(-lim, lim)
            m.weight.copy_(pseudo_quantize_tensor(m.weight, n_bit=3, **QCFG))
    return nxt, dict(
        scale_indices=[e["index"] for e in logs],
        searches=logs,
        scale_seconds=scale_seconds,
        peak_through_search_mib=peak_to_search,
        scale_sha256={prev: tensor_sha256(scale) for prev, _, scale in groups},
        clip_seconds=clip_seconds,
        threshold_sha256={k: tensor_sha256(v) for k, v in bounds.items()},
        rows_per_clip={k: len(z) for k, z in sampled.items()},
    )


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--save-dir", required=True, type=Path)
    p.add_argument("--batch", type=int, default=4, help="Complete 512-token sequences per forward")
    p.add_argument("--layers", type=int, default=24)
    p.add_argument("--scale-search", choices=["upstream", "batched"], default="batched")
    p.add_argument("--clip-backend", choices=["broadcast", "grouped"], default="grouped")
    p.add_argument("--search-batch", type=int, help="Only override scale scoring batch size")
    args = p.parse_args()
    if args.search_batch is not None and (args.search_batch < 1 or args.scale_search == "upstream"):
        p.error("--search-batch requires batched search and a positive size")
    if args.out.exists() or args.save_dir.exists() or args.batch < 1 or not 1 <= args.layers <= 24:
        p.error("Require fresh output paths, positive batch size and 1..24 layers")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    folder = ROOT / "data/opt"
    path = folder / "pytorch_model.bin"
    pile_path = folder / "pile_tokens.json"
    if hash_file(path) != OPT_HASH or hash_file(pile_path) != OUTPUT_SHA256:
        raise ValueError("Unexpected checkpoint or Pile token digest")
    pile = json.loads(pile_path.read_text())
    ids = torch.tensor(pile["blocks"], dtype=torch.long)
    cfg = OPTConfig.from_pretrained(folder, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    cfg.use_cache = False
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.save_dir.mkdir(parents=True)
    rec = dict(
        status="running",
        started=datetime.now().astimezone().isoformat(),
        model="facebook/opt-1.3b",
        weight_sha256=OPT_HASH,
        backend=args.clip_backend,
        scale_search=args.scale_search,
        search_batch=len(ids) if args.scale_search == "upstream" else args.search_batch or args.batch,
        device="cuda",
        torch=torch.__version__,
        transformers=transformers.__version__,
        dtype="torch.float16",
        bits=3,
        group_size=128,
        zero_point=True,
        seed=42,
        batch=args.batch,
        calibration_source=pile["source"],
        source_revision=pile["revision"],
        input_shape=list(ids.shape),
        input_sha256=tensor_sha256(ids),
        pile_file_sha256=OUTPUT_SHA256,
        search_grid=20,
        clip_grid=10,
        cache_used=False,
        memory={},
        layers=[],
        source_sha256={
            str(f.relative_to(ROOT)): hash_file(f)
            for f in [
                Path(__file__).resolve(),
                ROOT / "jetson_awq/calibration/edge.py",
                ROOT / "jetson_awq/calibration/grouped_clip.py",
                ROOT / "third_party/llm-awq-local/awq/quantize/auto_scale.py",
                ROOT / "third_party/llm-awq-local/awq/quantize/auto_clip.py",
                ROOT / "third_party/llm-awq-local/awq/quantize/quantizer.py",
            ]
        },
    )
    atomic_json(args.out, rec)
    gc.collect()
    sync(device)
    progress = {"stage": "embedding"}
    start = time.perf_counter()
    try:
        with monitor(rec["memory"], device):
            x = embedding(path, ids, torch.float16, True).to(device)
            for i in range(args.layers):
                progress.update(layer=i, stage="load_layer")
                if available_mib() < 550:
                    raise MemoryError("Low system memory before next layer")
                t = time.perf_counter()
                layer = load_model_layer(path, cfg, i, device, torch.float16, True)
                x, info = calibrate_layer(
                    layer, x, args.batch, scale_search=args.scale_search,
                    backend=args.clip_backend, search_batch=args.search_batch, progress=progress,
                )
                progress["stage"] = "write_layer"
                sync(device)
                info["compute_seconds"] = time.perf_counter() - t
                target = args.save_dir / f"layer_{i:02d}.pt"
                torch.save({k: v.cpu() for k, v in layer.state_dict().items()}, target)
                del layer
                info.update(
                    index=i, sha256=hash_file(target), elapsed_seconds=time.perf_counter() - start
                )
                rec["layers"].append(info)
                atomic_json(args.out, rec)
                print(
                    f"OPT {i + 1}/{args.layers} elapsed={info['elapsed_seconds']:.1f}s GPU peak={torch.cuda.max_memory_allocated() / 2**20:.1f} MiB",
                    flush=True,
                )
        rec.update(
            status="complete" if len(rec["layers"]) == cfg.num_hidden_layers else "partial",
            wall_seconds=time.perf_counter() - start,
            compute_seconds=sum(x["compute_seconds"] for x in rec["layers"]),
            scale_seconds=sum(x["scale_seconds"] for x in rec["layers"]),
            clip_seconds=sum(x["clip_seconds"] for x in rec["layers"]),
        )
        if rec["status"] == "complete":
            atomic_json(
                args.save_dir / "manifest.json",
                {
                    k: rec[k]
                    for k in (
                        "status",
                        "backend",
                        "scale_search",
                        "search_batch",
                        "model",
                        "weight_sha256",
                        "bits",
                        "group_size",
                        "input_sha256",
                        "layers",
                    )
                },
            )
    except Exception as exc:
        rec.update(
            status="failed", error=str(exc), error_type=type(exc).__name__,
            failure=progress, elapsed_before_error_s=time.perf_counter() - start,
        )
        raise
    finally:
        atomic_json(args.out, rec)


if __name__ == "__main__":
    main()
