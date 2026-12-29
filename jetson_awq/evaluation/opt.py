"""Layer-streamed OPT-1.3B WikiText-2-raw-v1 test PPL, following llm-awq/awq/entry.py.

Use --limit-blocks 0 for the full split. W3g128 is simulated weight quantization.
CPU promotes linear products and causal SDPA to float32, rounding their outputs to
float16. Active linear weights are cached as float32 for one layer at a time.
Embeddings, layer norms, residuals, stored activations and logits are float16.
CUDA uses native float16. Cross entropy and PPL use float32 on both paths.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, OPTConfig
from transformers.models.opt.modeling_opt import OPTDecoderLayer

from jetson_awq.runtime import ROOT

MODEL = ROOT / "data/opt"
MODEL_SHA256 = "cf7d5c970d6ddbd3b03009b397c0422e147edd5c8020d47a8d2fac0b11a3b08d"
OFFICIAL_SHA256 = "781c946dfe593890f7d067b09588774a7ceedc6ad20de1dbafcd90ff76c479bb"
TEST = ROOT / "data/test.parquet"
SEQLEN = 2048
CALIBRATED = ("broadcast", "grouped")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_calibration(folder, method, layer_count):
    meta = json.loads((folder / "manifest.json").read_text())
    expected = {
        "status": "complete",
        "model": "facebook/opt-1.3b",
        "backend": method,
        "bits": 3,
        "group_size": 128,
        "weight_sha256": MODEL_SHA256,
    }
    if any(meta.get(k) != v for k, v in expected.items()) or len(meta["layers"]) != layer_count:
        raise ValueError("Calibration metadata does not match the requested run")
    for i, rec in enumerate(meta["layers"]):
        if rec["index"] != i or sha256(folder / f"layer_{i:02d}.pt") != rec["sha256"]:
            raise ValueError(f"Calibration mismatch at layer {i}")
    return meta["input_sha256"]


def load_checkpoint(path):
    """Check the pinned checkpoint BEFORE loading it. Never write into mapped tensors."""
    if sha256(path) != MODEL_SHA256:
        raise ValueError(f"OPT SHA256 mismatch for {path}")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    # The original OPTModel checkpoint and OPTForCausalLM use different prefixes.
    return {("model." + k if k.startswith("decoder.") else k): v for k, v in state.items()}


def token_blocks(rows, tokenizer, length, limit_blocks):
    """Keep tokenizer defaults (including one BOS) and every empty WikiText row."""
    ids = tokenizer("\n\n".join(rows), return_tensors="pt").input_ids[0]
    available = ids.numel() // length
    if not available or not 0 <= limit_blocks <= available:
        raise ValueError(f"Requested {limit_blocks} blocks, available {available}")
    count = limit_blocks or available
    return ids[: count * length].view(count, length), ids.numel()


def load_official_cache(path):
    if sha256(path) != OFFICIAL_SHA256:
        raise ValueError(f"Official AWQ cache SHA256 mismatch for {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.no_grad()
def apply_official(layer, index, cache):
    """OPT-specific apply_awq, preserving upstream order without forced CUDA moves."""
    from jetson_awq.baseline import scale_fc_fc, scale_ln_fcs

    prefix = f"model.decoder.layers.{index}."
    scales = [row for row in cache["scale"] if row[0].startswith(prefix)]
    clips = [row for row in cache["clip"] if row[0].startswith(prefix)]
    if len(scales) != 4 or len(clips) != 4:
        raise ValueError(f"Incomplete official OPT cache for layer {index}")
    for previous, names, scale in scales:
        prev = layer.get_submodule(previous.removeprefix(prefix))
        targets = [layer.get_submodule(name.removeprefix(prefix)) for name in names]
        if isinstance(prev, torch.nn.Linear):
            scale_fc_fc(prev, targets[0], scale)
        else:
            scale_ln_fcs(prev, targets, scale)
    for name, bound in clips:
        weight = layer.get_submodule(name.removeprefix(prefix)).weight
        bound = bound.to(weight)
        weight.view(*bound.shape[:2], -1).clamp_(-bound, bound)


@torch.no_grad()
def load_layer(
    weights, config, index, device, method="fp16", calibration_dir=None, official_cache=None
):
    if method in CALIBRATED:
        path = calibration_dir / f"layer_{index:02d}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    else:
        prefix = f"model.decoder.layers.{index}."
        state = {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
    with torch.device("meta"):
        layer = OPTDecoderLayer(config).half()
    layer.to_empty(device=device)
    layer.load_state_dict(state, strict=True)  # Copy, keeping the mapped source untouched.
    if method == "official":
        apply_official(layer, index, official_cache)
    if method in ("rtn", "official"):
        # Identical to the bundled official awq/quantize/quantizer.py.
        from jetson_awq.baseline import pseudo_quantize_tensor

        for module in layer.modules():
            if isinstance(module, torch.nn.Linear):
                module.weight.copy_(
                    pseudo_quantize_tensor(
                        module.weight, n_bit=3, zero_point=True, q_group_size=128
                    )
                )
    return layer.eval()


def prepare_cpu_layer(layer):
    """Avoid slow native CPU half GEMMs while retaining HF's OPT decoder and SDPA."""

    def fp32_input(module, args):
        return (args[0].half().float(),)

    def rounded_output(module, args, result):
        return result.half()

    def sdpa_input(module, args, result):
        return result.half().float()

    for name, module in layer.named_modules():
        if isinstance(module, torch.nn.Linear):
            module.float()
            module.register_forward_pre_hook(fp32_input)
            # HF scales Q by 1/8 for OPT-1.3B before causal SDPA. Its result
            # is rounded to half by the input hook on the output projection.
            is_qkv = name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
            module.register_forward_hook(sdpa_input if is_qkv else rounded_output)
    return layer


@torch.inference_mode()
def evaluate_blocks(weights, config, ids, device, method, calibration_dir=None, logit_chunk=256):
    """One mean shifted loss per independent block. Keep only one layer on device."""
    if config.word_embed_proj_dim != config.hidden_size or not config.do_layer_norm_before:
        raise ValueError("Expected the pre-norm OPT-1.3B architecture without input projection")
    device = torch.device(device)
    config._attn_implementation = "sdpa"
    config.use_cache = False
    cache = load_official_cache(MODEL / "opt-1.3b-w3-g128.pt") if method == "official" else None
    embedding = weights["model.decoder.embed_tokens.weight"]
    positions = weights["model.decoder.embed_positions.weight"]
    # Without padding, OPTLearnedPositionalEmbedding starts each block at offset 2.
    hidden = F.embedding(ids, embedding).half()
    hidden.add_(positions[2 : 2 + ids.size(1)].half())
    start = time.monotonic()
    for index in range(config.num_hidden_layers):
        layer = load_layer(weights, config, index, device, method, calibration_dir, cache)
        if device.type == "cpu":
            prepare_cpu_layer(layer)
        for block in hidden.split(1):
            # No padding or cache. OPTSdpaAttention uses is_causal=True for length > 1.
            block.copy_(layer(block.to(device), use_cache=False)[0])
        del layer
        print(
            f"{method} layer {index + 1}/{config.num_hidden_layers} "
            f"({time.monotonic() - start:.1f}s)",
            flush=True,
        )

    norm_weight = weights["model.decoder.final_layer_norm.weight"].to(device, torch.float16)
    norm_bias = weights["model.decoder.final_layer_norm.bias"].to(device, torch.float16)
    head = weights.get("lm_head.weight", embedding).to(device, torch.float16)
    if device.type == "cpu":
        head = head.float()
    losses = []
    for block, row in zip(hidden, ids):
        x = F.layer_norm(block[:-1].to(device), (config.hidden_size,), norm_weight, norm_bias)
        targets = row[1:].to(device)
        # Split only along token positions. Every prediction uses the full vocabulary.
        parts = []
        for h, y in zip(x.split(logit_chunk), targets.split(logit_chunk)):
            logits = F.linear(h.to(head.dtype), head).half().float()
            parts.append(F.cross_entropy(logits, y, reduction="none"))
            del logits
        losses.append(torch.cat(parts).mean())
    losses = torch.stack(losses)
    if not torch.isfinite(losses).all():
        raise ValueError("Non-finite OPT cross entropy")
    return losses


def perplexity(losses, length):
    # Keep the original entry.py arithmetic, including its equal block weighting.
    return torch.exp((losses * length).sum() / (len(losses) * length)).item()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--method", choices=("fp16", "rtn", "official", *CALIBRATED), required=True)
    parser.add_argument("--calibration-dir", type=Path)
    parser.add_argument("--limit-blocks", type=int, default=0, help="0 = all complete blocks")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.limit_blocks < 0:
        parser.error("--limit-blocks must be nonnegative")
    if args.method in CALIBRATED and args.calibration_dir is None:
        parser.error("--calibration-dir is required for broadcast and grouped")
    if args.out.exists():
        parser.error("output exists, choose a new --out to preserve experimental evidence")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    torch.set_num_threads(6)
    import pyarrow.parquet as pq

    start = time.monotonic()
    config = OPTConfig.from_pretrained(MODEL, local_files_only=True)
    calibration_input = None
    if args.method in CALIBRATED:
        calibration_input = validate_calibration(
            args.calibration_dir, args.method, config.num_hidden_layers
        )
    test_hash = sha256(TEST)
    if test_hash != json.loads((ROOT / "data/hashes.json").read_text())["data/test.parquet"]:
        raise ValueError("WikiText test split SHA256 mismatch")
    rows = pq.read_table(TEST, columns=["text"])["text"].to_pylist()
    enc = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, use_fast=False)
    ids, count = token_blocks(rows, enc, SEQLEN, args.limit_blocks)
    print(f"{len(ids)}/{count // SEQLEN} complete WikiText blocks", flush=True)
    weights = load_checkpoint(MODEL / "pytorch_model.bin")
    losses = evaluate_blocks(weights, config, ids, args.device, args.method, args.calibration_dir)
    result = {
        "model": "facebook/opt-1.3b",
        "model_sha256": MODEL_SHA256,
        "method": args.method,
        "device": args.device,
        "official_cache_sha256": OFFICIAL_SHA256 if args.method == "official" else None,
        "quantization": None if args.method == "fp16" else "W3A16-g128 asymmetric, simulated",
        "calibration_dir": args.calibration_dir.name if args.method in CALIBRATED else None,
        "calibration_input_sha256": calibration_input,
        "eval_script_sha256": sha256(Path(__file__)),
        "precision": "FP16 storage, FP32 linear and SDPA with FP16 output rounding, FP32 CE"
        if args.device == "cpu"
        else "FP16, FP32 CE",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "dataset": "wikitext-2-raw-v1",
        "split": "test",
        "test_sha256": test_hash,
        "tokenizer": type(enc).__name__,
        "tokens_sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        "total_tokens": count,
        "seqlen": SEQLEN,
        "available_blocks": count // SEQLEN,
        "blocks": len(ids),
        "full_test": len(ids) == count // SEQLEN,
        "tail_tokens": count % SEQLEN,
        "predicted_tokens": len(ids) * (SEQLEN - 1),
        "mean_nll": losses.mean().item(),
        "block_mean_nll": losses.tolist(),
        "ppl": perplexity(losses, SEQLEN),
        "elapsed_s": time.monotonic() - start,
    }
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as output:
        output.write(data)
    print(f"{args.method} PPL {result['ppl']:.6f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
