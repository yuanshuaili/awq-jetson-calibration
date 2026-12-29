"""Tail-risk constrained AWQ scale search; no training or inference-format changes."""

import math
from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class RiskPolicy:
    mode: str = "guarded"
    tolerance: float = 0.02
    tail_fraction: float = 0.10

    def __post_init__(self):
        if self.mode not in {"mean", "tail", "guarded"}:
            raise ValueError("mode must be mean, tail or guarded")
        if not math.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        if not 0 < self.tail_fraction <= 1:
            raise ValueError("tail_fraction must be in (0, 1]")


def error_stats(reference, actual, tail_fraction=0.1):
    """Each item is one token, averaged over the final (hidden) dimension."""
    if reference.shape != actual.shape or reference.ndim < 2:
        raise ValueError("matching tensors with a final hidden dimension required")
    if not 0 < tail_fraction <= 1 or not reference.numel():
        raise ValueError("nonempty output and valid tail fraction required")
    # Match supplied AWQ's subtraction dtype, then accumulate in float32.
    errors = (reference - actual).float().square().mean(-1).reshape(-1)
    if not torch.isfinite(errors).all():
        raise ValueError("nonfinite reconstruction error")
    k = max(1, math.ceil(errors.numel() * tail_fraction))
    return {
        "mean": errors.mean().item(),
        "tail": errors.topk(k, sorted=False).values.mean().item(),
        "max": errors.max().item(),
        "tokens": errors.numel(),
    }


def choose_candidate(records, policy):
    if not records:
        raise ValueError("no candidates")
    if any(not all(math.isfinite(r[k]) and r[k] >= 0 for k in ("mean", "tail")) for r in records):
        raise ValueError("invalid candidate scores")
    base = min(range(len(records)), key=lambda i: records[i]["mean"])
    if policy.mode == "mean":
        return base, base
    eligible = range(len(records))
    if policy.mode == "guarded":
        bound = (1 + policy.tolerance) * records[base]["mean"]
        eligible = [i for i in eligible if records[i]["mean"] <= bound]
    selected = min(eligible, key=lambda i: (records[i]["tail"], records[i]["mean"], i))
    return selected, base


@torch.no_grad()
def search_module_scale(block, linears, x, kwargs, quantize, policy=None, trace=None):
    """Same alpha grid and activation statistic as the supplied AWQ implementation.

    Restores all parameters and buffers even if an evaluated candidate fails.
    Store only scalar diagnostics, never calibration activations in the trace.
    """
    policy = policy or RiskPolicy()
    kwargs = dict(kwargs)
    x = x.to(next(block.parameters()).device)
    snapshot = {k: v.detach().cpu().clone() for k, v in block.state_dict().items()}
    scales_all, records = [], []

    def output():
        y = block(x, **kwargs)
        return y[0] if isinstance(y, tuple) else y

    try:
        reference = output()
        activation = x.abs().reshape(-1, x.shape[-1]).mean(0)
        for i in range(20):
            scales = activation.pow(i / 20).clamp(min=1e-4).view(-1)
            scales = scales / (scales.max() * scales.min()).sqrt()
            for linear in linears:
                linear.weight.mul_(scales.view(1, -1).to(linear.weight.device))
                linear.weight.copy_(quantize(linear.weight) / scales.view(1, -1))
            stats = error_stats(reference, output(), policy.tail_fraction)
            records.append({"alpha": i / 20, **stats})
            scales_all.append(scales.detach().cpu())
            block.load_state_dict(snapshot)
        selected, base = choose_candidate(records, policy)
        if trace is not None:
            trace.append(
                {
                    "policy": asdict(policy),
                    "baseline_index": base,
                    "selected_index": selected,
                    "candidates": records,
                }
            )
        return scales_all[selected].to(x.device)
    finally:
        block.load_state_dict(snapshot)
