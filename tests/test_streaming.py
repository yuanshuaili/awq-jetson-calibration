import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

from jetson_awq.calibration.auto_scale_risk import auto_scale_block
from jetson_awq.calibration.risk_search import RiskPolicy
from jetson_awq.evaluation.qwen import (
    apply_scales,
    layer_kwargs,
    quantize_layer,
    streamed_nll,
)


class StreamingTests(unittest.TestCase):
    def test_clipping_cache_requires_matching_weights_and_inputs(self):
        torch.manual_seed(18)
        original = torch.nn.Sequential(torch.nn.Linear(128, 64))
        features = {"0": torch.randn(1, 16, 128)}
        calls = []

        def clip(w, x, **kwargs):
            calls.append(1)
            return w.reshape(64, 1, 128).abs().amax(-1, keepdim=True)

        cache = {}
        a, b, c, d = [copy.deepcopy(original) for _ in range(4)]
        with (
            patch("jetson_awq.evaluation.qwen.auto_clip_layer", clip),
            patch("jetson_awq.evaluation.qwen.auto_clip_layer_grouped", clip),
        ):
            quantize_layer(a, features, torch.device("cpu"), True, cache)
            quantize_layer(b, features, torch.device("cpu"), True, cache)
            self.assertEqual(len(calls), 1)
            self.assertTrue(torch.equal(a[0].weight, b[0].weight))
            quantize_layer(c, {"0": features["0"] * 2}, torch.device("cpu"), True, cache)
            self.assertEqual(len(calls), 2)
            quantize_layer(d, features, torch.device("cpu"), True, cache, clip_backend="grouped")
            self.assertEqual(len(calls), 3)  # no cross-backend cache leakage

    def test_streamed_ce_matches_full_vocabulary(self):
        torch.manual_seed(4)
        config = Qwen2Config(hidden_size=16, vocab_size=37)
        hidden = torch.randn(2, 6, 16).half()
        ids = torch.randint(0, 37, (2, 6))
        head = torch.randn(37, 16).half()
        norm = torch.randn(16).half()
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "fixture.safetensors")
            save_file({"model.embed_tokens.weight": head, "model.norm.weight": norm}, p)
            with safe_open(p, framework="pt") as w:
                actual = streamed_nll(
                    w, hidden, ids, config, torch.device("cpu"), torch.float16, vocab_chunk=7
                )
        h = hidden[:, :-1].float()
        h = (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + config.rms_norm_eps)).half() * norm
        logits = F.linear(h, head).float()
        expected = F.cross_entropy(logits.reshape(-1, 37), ids[:, 1:].reshape(-1), reduction="none")
        self.assertTrue(torch.allclose(actual, expected, atol=2e-5))

    def test_qwen_equivalent_scaling(self):
        torch.manual_seed(9)
        config = Qwen2Config(
            hidden_size=128,
            intermediate_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=1,
        )
        config._attn_implementation = "eager"
        block = Qwen2DecoderLayer(config, layer_idx=0).eval()
        x = torch.randn(2, 8, 128)
        features = {}

        def hook(name):
            return lambda m, inp, out: features.__setitem__(name, inp[0].detach().clone())

        handles = [
            m.register_forward_hook(hook(n))
            for n, m in block.named_modules()
            if isinstance(m, torch.nn.Linear)
        ]
        with torch.no_grad():
            expected = block(x, **layer_kwargs(x))[0]
            for h in handles:
                h.remove()
            traces = []
            groups = auto_scale_block(
                block, layer_kwargs(x), None, {}, features, policy=RiskPolicy(), trace=traces
            )
            apply_scales(block, groups, features, traces, RiskPolicy())
            actual = block(x, **layer_kwargs(x))[0]
        self.assertTrue(torch.allclose(actual, expected, atol=2e-6, rtol=1e-5))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
