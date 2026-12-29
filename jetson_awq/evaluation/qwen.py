"""Layer-streamed Qwen2 experiment for an 8GB Jetson.

Actual pretrained weights, actual WikiText splits, FP16 computation and W4-g128
quantize/dequantize simulation. This runner does NOT benchmark packed INT4 kernels.
"""

import argparse
import gc
import hashlib
import json
import math
import platform
import random
import resource
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

from jetson_awq.baseline import auto_clip_layer, get_op_by_name, pseudo_quantize_tensor
from jetson_awq.baseline import auto_scale_block as original_auto_scale_block
from jetson_awq.calibration.auto_scale_risk import (
    auto_scale_block,
    scale_fc_fc,
    scale_ln_fcs,
)
from jetson_awq.calibration.grouped_clip import auto_clip_layer_grouped
from jetson_awq.calibration.risk_search import RiskPolicy, choose_candidate, error_stats
from jetson_awq.runtime import ROOT


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def available_mib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024
    return 0


def token_blocks(split, tokenizer, count, length, seed=None):
    import pyarrow.parquet as pq

    texts = pq.read_table(ROOT / f"data/{split}.parquet", columns=["text"])["text"].to_pylist()
    # Limit tokenization memory; training takes a fixed prefix, chosen before results.
    # The final experiment should also test larger/alternative calibration pools.
    text = "\n\n".join(texts)[:500_000]
    ids = tokenizer.encode(text, add_special_tokens=False)
    starts = list(range(0, len(ids) - length + 1, length))
    if count > len(starts):
        raise ValueError(f"not enough {split} blocks")
    starts = starts[:count] if seed is None else random.Random(seed).sample(starts, count)
    blocks = torch.tensor([ids[s : s + length] for s in starts], dtype=torch.long)
    info = {
        "split": split,
        "starts": starts,
        "count": count,
        "length": length,
        "pool_prefix_chars": 500_000,
        "tokens_sha256": hashlib.sha256(blocks.numpy().tobytes()).hexdigest(),
    }
    return blocks, info


@torch.no_grad()
def embed_tokens(weights, ids, dtype):
    # safetensors maps the embedding; only selected rows are copied into RAM.
    emb = weights.get_tensor("model.embed_tokens.weight")
    return F.embedding(ids, emb).to(dtype)


def load_layer(weights, config, i, device, dtype):
    # Construct one small layer, never instantiate the full model.
    layer = Qwen2DecoderLayer(config, layer_idx=i).to(dtype)
    prefix = f"model.layers.{i}."
    state = {
        k[len(prefix) :]: weights.get_tensor(k).to(dtype)
        for k in weights.keys()
        if k.startswith(prefix)
    }
    layer.load_state_dict(state)
    return layer.eval().to(device)


def layer_kwargs(x):
    n = x.shape[1]
    positions = torch.arange(n, device=x.device)
    mask = torch.full((n, n), torch.finfo(x.dtype).min, device=x.device, dtype=x.dtype)
    return {
        "attention_mask": mask.triu(1)[None, None],
        "position_ids": positions[None],
        "cache_position": positions,
        "use_cache": False,
    }


@torch.no_grad()
def forward_batched(layer, hidden, device, batch_size=4):
    ys = []
    for x in hidden.split(batch_size):
        x = x.to(device)
        ys.append(layer(x, **layer_kwargs(x))[0].cpu())
    return torch.cat(ys)


@torch.no_grad()
def apply_scales(layer, groups, features, traces, policy):
    selections = []
    for (previous, names, _), trace in zip(groups, traces):
        idx, base = choose_candidate(trace["candidates"], policy)
        alpha = trace["candidates"][idx]["alpha"]
        inp = features[names[0]].to(next(layer.parameters()).device)
        scales = inp.abs().reshape(-1, inp.shape[-1]).mean(0).pow(alpha).clamp(min=1e-4)
        scales /= (scales.min() * scales.max()).sqrt()
        prev = get_op_by_name(layer, previous)
        linears = [get_op_by_name(layer, n) for n in names]
        if isinstance(prev, torch.nn.Linear):
            scale_fc_fc(prev, linears[0], scales)
        else:
            scale_ln_fcs(prev, linears, scales)
        for name in names:
            features[name] = features[name] / scales.to(
                device=features[name].device, dtype=features[name].dtype
            )
        selections.append(
            {
                "group": names,
                "baseline_index": base,
                "selected_index": idx,
                "baseline": trace["candidates"][base],
                "selected": trace["candidates"][idx],
            }
        )
    return selections


@torch.no_grad()
def quantize_layer(layer, features, device, clip, tensor_cache=None, clip_backend="broadcast"):
    for name, linear in layer.named_modules():
        if not isinstance(linear, torch.nn.Linear):
            continue
        # Clipping depends only on this matrix and its calibration input, not
        # the other matrices or the method label. Reuse exact byte-identical cases.
        do_clip = clip and not any(part in name for part in ["q_", "k_", "query", "key", "Wqkv"])
        cache_key = None
        if tensor_cache is not None:
            digest = hashlib.sha256(linear.weight.detach().cpu().contiguous().numpy().tobytes())
            if do_clip:
                digest.update(features[name].contiguous().numpy().tobytes())
            cache_key = (clip_backend, do_clip, tuple(linear.weight.shape), digest.hexdigest())
            if cache_key in tensor_cache:
                linear.weight.copy_(tensor_cache[cache_key].to(device))
                continue
        if do_clip:
            clip_func = auto_clip_layer if clip_backend == "broadcast" else auto_clip_layer_grouped
            maxval = clip_func(
                linear.weight,
                features[name].to(device),
                n_bit=4,
                q_config={"zero_point": True, "q_group_size": 128},
                n_sample_token=min(512, features[name].numel() // features[name].shape[-1]),
            )
            shape = linear.weight.shape
            grouped = linear.weight.reshape(*maxval.shape[:2], -1)
            linear.weight.copy_(grouped.clamp(-maxval, maxval).reshape(shape))
        linear.weight.copy_(
            pseudo_quantize_tensor(linear.weight, n_bit=4, zero_point=True, q_group_size=128)
        )
        if tensor_cache is not None:
            tensor_cache[cache_key] = linear.weight.detach().cpu().clone()


@torch.no_grad()
def streamed_nll(weights, hidden, ids, config, device, dtype, vocab_chunk=4096):
    """Exact full-vocabulary CE without keeping the full output head on the GPU."""
    norm = weights.get_tensor("model.norm.weight").to(device=device, dtype=dtype)
    head_name = (
        "lm_head.weight" if "lm_head.weight" in weights.keys() else "model.embed_tokens.weight"
    )
    head = weights.get_slice(head_name)
    h = hidden[:, :-1].reshape(-1, hidden.shape[-1]).to(device)
    variance = h.float().square().mean(-1, keepdim=True)
    h = (h.float() * torch.rsqrt(variance + config.rms_norm_eps)).to(dtype) * norm
    target = ids[:, 1:].reshape(-1).to(device)
    logz = torch.full((h.shape[0],), -torch.inf, device=device)
    correct = torch.zeros_like(logz)
    for start in range(0, config.vocab_size, vocab_chunk):
        end = min(start + vocab_chunk, config.vocab_size)
        rows = head[start:end].to(device=device, dtype=dtype)
        for offset in range(0, h.shape[0], 512):
            stop = min(offset + 512, h.shape[0])
            logits = F.linear(h[offset:stop], rows).float()
            logz[offset:stop] = torch.logaddexp(logz[offset:stop], torch.logsumexp(logits, -1))
            targets = target[offset:stop]
            valid = (targets >= start) & (targets < end)
            local = (targets - start).clamp(0, end - start - 1)
            correct[offset:stop] += logits.gather(1, local[:, None]).squeeze(1) * valid
    return (logz - correct).cpu()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--calib-blocks", type=int, default=4)
    p.add_argument("--eval-blocks", type=int, default=16)
    p.add_argument("--seqlen", type=int, default=128)
    p.add_argument("--tolerance", type=float, default=0.02)
    p.add_argument("--tail-fraction", type=float, default=0.10)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--max-layers", type=int, default=24)
    p.add_argument("--forward-batch-size", type=int, default=4)
    p.add_argument("--no-clip", action="store_true", help="matched scaling-only ablation")
    p.add_argument("--clip-backend", choices=["broadcast", "grouped"], default="broadcast")
    p.add_argument(
        "--compare-broadcast",
        action="store_true",
        help="also evaluate original AWQ clipping in the same run",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if (
        min(args.calib_blocks, args.eval_blocks, args.seqlen, args.forward_batch_size) < 1
        or args.seqlen < 2
    ):
        p.error("positive block counts and seqlen >= 2 required")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        p.error("output exists; choose a new path to preserve experimental evidence")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. On Jetson, run with GPU device access.")
    if available_mib() < 550:
        raise SystemExit("MemAvailable < 550 MiB; defer experiment until memory is available.")
    device = torch.device(args.device)
    dtype = torch.float16
    config = Qwen2Config.from_pretrained(ROOT / "data/model", local_files_only=True)
    config._attn_implementation = "eager"
    if not 1 <= args.max_layers <= config.num_hidden_layers:
        p.error("invalid layer count")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "data/model", local_files_only=True)
    calib_ids, calib_info = token_blocks(
        "train", tokenizer, args.calib_blocks, args.seqlen, args.seed
    )
    eval_ids, eval_info = token_blocks(args.split, tokenizer, args.eval_blocks, args.seqlen)
    del tokenizer
    gc.collect()
    policies = {
        "awq": RiskPolicy(mode="mean", tail_fraction=args.tail_fraction),
        "tr_awq": RiskPolicy(tolerance=args.tolerance, tail_fraction=args.tail_fraction),
        "tail_only": RiskPolicy(mode="tail", tail_fraction=args.tail_fraction),
    }
    if args.compare_broadcast:
        if args.clip_backend != "grouped":
            p.error("--compare-broadcast requires --clip-backend grouped")
        policies["awq_broadcast"] = RiskPolicy(mode="mean", tail_fraction=args.tail_fraction)
    result = {
        "status": "running",
        "args": {**vars(args), "out": str(args.out)},
        "sources": json.loads((ROOT / "data/sources.json").read_text()),
        "calibration": calib_info,
        "evaluation": eval_info,
        "policies": {k: asdict(v) for k, v in policies.items()},
        "environment": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "machine": platform.machine(),
            "device": str(device),
            "dtype": str(dtype),
            "mem_available_mib_start": available_mib(),
        },
        "source_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                ROOT / "jetson_awq/calibration/risk_search.py",
                ROOT / "jetson_awq/calibration/auto_scale_risk.py",
                ROOT / "jetson_awq/calibration/grouped_clip.py",
            ]
        },
        "quantization": "W4A16-g128-asymmetric, quantize/dequantize simulation; embeddings/head FP16",
        "layers": [],
        "metrics": {},
    }
    for relative, digest in result["source_sha256"].items():
        snapshot = ROOT / "artifacts/sources" / digest / Path(relative).name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes((ROOT / relative).read_bytes())
    atomic_json(args.out, result)
    start_time = time.perf_counter()
    with safe_open(ROOT / "data/model/model.safetensors", framework="pt", device="cpu") as weights:
        calib = embed_tokens(weights, calib_ids, dtype)
        initial = embed_tokens(weights, eval_ids, dtype)
        hidden = {k: initial.clone() for k in ["fp16", "rtn", *policies]}
        for i in range(args.max_layers):
            t = time.perf_counter()
            layer = load_layer(weights, config, i, device, dtype)
            original = {k: v.detach().cpu().clone() for k, v in layer.state_dict().items()}
            features = defaultdict(list)

            def hook(name, buffers=features):
                def capture(module, inp, out):
                    buffers[name].append(inp[0].detach().cpu())

                return capture

            handles = [
                m.register_forward_hook(hook(n))
                for n, m in layer.named_modules()
                if isinstance(m, torch.nn.Linear)
            ]
            next_calib = forward_batched(layer, calib, device, args.forward_batch_size)
            for handle in handles:
                handle.remove()
            features = {k: torch.cat(v) for k, v in features.items()}
            del hook, handles
            fp_eval = forward_batched(layer, hidden["fp16"], device, args.forward_batch_size)
            traces = []
            groups = auto_scale_block(
                layer,
                layer_kwargs(calib.to(device)),
                w_bit=4,
                q_config={"zero_point": True, "q_group_size": 128},
                input_feat=features,
                policy=policies["awq"],
                trace=traces,
            )
            search_seconds = time.perf_counter() - t
            if i == 0:
                legacy = original_auto_scale_block(
                    layer,
                    layer_kwargs(calib.to(device)),
                    w_bit=4,
                    q_config={"zero_point": True, "q_group_size": 128},
                    input_feat=features,
                )
                equal = all(
                    a[:2] == b[:2] and torch.equal(a[2], b[2]) for a, b in zip(groups, legacy)
                ) and len(groups) == len(legacy)
                result["baseline_check"] = {"first_layer_scales_exactly_equal_to_original": equal}
                if not equal:
                    raise RuntimeError("AWQ baseline scales differ from original implementation")
            layer_record = {
                "index": i,
                "searches": traces,
                "methods": {},
                "load_forward_search_seconds": search_seconds,
            }
            quantized_cache = {}
            tensor_cache = {}
            for method in ["rtn", *policies]:
                if args.device == "cuda":
                    torch.cuda.synchronize()
                method_start = time.perf_counter()
                layer.load_state_dict(original)
                method_features = {k: v.clone() for k, v in features.items()}
                selections = []
                if method in policies:
                    selections = apply_scales(
                        layer, groups, method_features, traces, policies[method]
                    )
                backend = "broadcast" if method == "awq_broadcast" else args.clip_backend
                cache_key = (
                    backend,
                    method == "rtn",
                    tuple(s["selected_index"] for s in selections),
                )
                if cache_key in quantized_cache:
                    layer.load_state_dict(quantized_cache[cache_key])
                else:
                    quantize_layer(
                        layer,
                        method_features,
                        device,
                        clip=(method in policies and not args.no_clip),
                        tensor_cache=tensor_cache,
                        clip_backend=backend,
                    )
                    quantized_cache[cache_key] = {
                        k: v.detach().cpu().clone() for k, v in layer.state_dict().items()
                    }
                if args.device == "cuda":
                    torch.cuda.synchronize()
                quant_seconds = time.perf_counter() - method_start
                output = forward_batched(layer, hidden[method], device, args.forward_batch_size)
                layer_record["methods"][method] = {
                    "selections": selections,
                    "accumulated_output_error": error_stats(fp_eval, output),
                    "quantize_or_cache_seconds": quant_seconds,
                    "forward_seconds": time.perf_counter() - method_start - quant_seconds,
                }
                hidden[method] = output
            hidden["fp16"] = fp_eval
            calib = next_calib
            layer_record["elapsed_seconds"] = time.perf_counter() - t
            result["layers"].append(layer_record)
            atomic_json(args.out, result)
            print(
                f"layer {i + 1}/{args.max_layers}: {layer_record['elapsed_seconds']:.1f}s, "
                f"MemAvailable={available_mib():.0f} MiB",
                flush=True,
            )
            del (
                layer,
                original,
                features,
                method_features,
                groups,
                traces,
                quantized_cache,
                tensor_cache,
            )
            gc.collect()
            if args.device == "cuda":
                torch.cuda.empty_cache()
            if available_mib() < 220:
                raise SystemExit(
                    "MemAvailable < 220 MiB; partial evidence saved, experiment stopped."
                )
        if args.max_layers == config.num_hidden_layers:
            for method, h in hidden.items():
                nll = streamed_nll(weights, h, eval_ids, config, device, dtype)
                result["metrics"][method] = {
                    "nll_mean": nll.mean().item(),
                    "ppl": math.exp(nll.mean().item()),
                    "predicted_tokens": nll.numel(),
                    "nll_tail10": nll.topk(max(1, math.ceil(nll.numel() * 0.1)))
                    .values.mean()
                    .item(),
                    "block_nll": nll.reshape(args.eval_blocks, args.seqlen - 1).mean(1).tolist(),
                }
                print(method, result["metrics"][method], flush=True)
                atomic_json(args.out, result)
            result["status"] = "complete"
        else:
            result["status"] = "partial_layers_no_ppl"
    result["elapsed_seconds"] = time.perf_counter() - start_time
    result["peak_process_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    atomic_json(args.out, result)


if __name__ == "__main__":
    main()
