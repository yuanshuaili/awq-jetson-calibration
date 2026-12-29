"""Low-memory AWQ clipping using group-batched matrix products.

Same real-arithmetic contraction and search grid as upstream auto_clip_layer.
FP16 GEMM accumulates products differently from multiply-then-sum; this is a
numerical change and must be evaluated, not described as bitwise equivalence.
"""
import torch


def grouped_outputs(weight, inputs):
    """weight [C,G,K], inputs [T,G,K] -> partial outputs [C,T,G]."""
    return torch.bmm(inputs.permute(1, 0, 2).contiguous(),
                     weight.permute(1, 2, 0).contiguous()).permute(2, 1, 0)


@torch.no_grad()
def auto_clip_layer_grouped(w, input_feat, n_bit, q_config, n_grid=20,
                            max_shrink=.5, n_sample_token=512):
    from awq.quantize.quantizer import pseudo_quantize_tensor
    if w.ndim != 2:
        raise ValueError("matrix weight required")
    group_size = q_config["q_group_size"] if q_config["q_group_size"] > 0 else w.shape[1]
    if w.shape[1] % group_size:
        raise ValueError("group size must divide input channels")
    x = input_feat.reshape(-1, w.shape[1])
    stride = max(1, x.shape[0] // n_sample_token)
    x = x[::stride].reshape(-1, w.shape[1] // group_size, group_size).to(w.device)
    weights = w.reshape(w.shape[0], -1, group_size)
    oc_batch_size = 256 if w.shape[0] % 256 == 0 else 64
    if w.shape[0] % oc_batch_size:
        raise ValueError("output channels must be divisible by 64")
    best = []
    for offset in range(0, w.shape[0], oc_batch_size):
        block = weights[offset:offset + oc_batch_size]
        org_max = block.abs().amax(-1, keepdim=True)
        best_max = org_max.clone()
        min_errors = torch.ones_like(org_max) * 1e9
        reference = grouped_outputs(block, x)
        for i in range(int(max_shrink * n_grid)):
            maxval = org_max * (1 - i / n_grid)
            clipped = block.clamp(-maxval, maxval)
            quant = pseudo_quantize_tensor(clipped, n_bit=n_bit, **q_config)
            actual = grouped_outputs(quant, x)
            errors = (actual - reference).pow(2).mean(1).reshape_as(min_errors)
            better = errors < min_errors
            min_errors[better] = errors[better]
            best_max[better] = maxval[better]
        best.append(best_max)
    return torch.cat(best)
