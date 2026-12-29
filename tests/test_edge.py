import unittest
from pathlib import Path

import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

import jetson_awq.calibration.edge as edge


class EdgeCalibrationTests(unittest.TestCase):
    def test_groups_and_budget(self):
        self.assertEqual(edge.broadcast_bytes(896, 4864, 512, 2), 304 * 1024 * 1024)
        self.assertEqual(edge.broadcast_bytes(2048, 8192, 512, 2), 2048 * 1024 * 1024)
        self.assertEqual(edge.broadcast_bytes(896, 4864, 64, 4), 76 * 1024 * 1024)

    def test_safe_budget(self):
        with self.assertRaises(ValueError):
            edge.broadcast_bytes(63, 128, 512, 2)

    def test_repaired_cpu_state(self):
        layer = torch.nn.Linear(128, 64)
        source = layer.weight.detach().clone()
        changed = layer.weight.detach().clone().add_(3)
        state = edge.snapshot(layer)
        layer.weight.data.copy_(changed)
        layer.load_state_dict(state)
        self.assertTrue(torch.equal(layer.weight, source))

    def test_matching_thresholds(self):
        torch.manual_seed(1)
        x = torch.randn(1, 32, 128)
        w = torch.randn(64, 128)
        a = edge.clip_threshold(w, x, 3, "broadcast")
        b = edge.clip_threshold(w, x, 3, "grouped")
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(a.shape, (64, 1, 1))

    def test_finite_budget_inputs(self):
        with self.assertRaises(ValueError):
            edge.clip_threshold(torch.randn(64, 128), torch.randn(1, 32, 128), 3, "invalid")

    def test_cuda_budget_fraction_and_invalid_values(self):
        self.assertEqual(edge.budget_fraction(256, 8 * 1024**3), 1 / 32)
        for value in [0, -1, 8193]:
            with self.assertRaises(ValueError):
                edge.budget_fraction(value, 8 * 1024**3)

    def test_qwen_loader_materializes_rotary_and_matches_reference(self):
        import tempfile

        from safetensors.torch import save_file

        cfg = edge.Qwen2Config(
            hidden_size=128,
            intermediate_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=1,
        )
        cfg._attn_implementation = "eager"
        ref = Qwen2DecoderLayer(cfg, layer_idx=0).eval()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fixture.safetensors"
            save_file({"model.layers.0." + k: v for k, v in ref.state_dict().items()}, path)
            model = edge.load_model_layer(path, cfg, 0, torch.device("cpu"), torch.float32, False)
            self.assertFalse(any(t.is_meta for t in model.buffers()))
            x = torch.randn(1, 8, 128)
            torch.testing.assert_close(
                model(x, **edge.layer_kwargs(x))[0], ref(x, **edge.layer_kwargs(x))[0]
            )

    def test_budget_diagnostic_does_not_swallow_unrelated_failures(self):
        err = RuntimeError(
            'NVML_SUCCESS == r INTERNAL ASSERT FAILED at "/pytorch/c10/cuda/CUDACachingAllocator.cpp":1319'
        )
        self.assertTrue(edge.budget_nvml_assertion(256, err))
        self.assertFalse(edge.budget_nvml_assertion(None, err))
        self.assertFalse(edge.budget_nvml_assertion(256, RuntimeError("unrelated error")))

    def test_clean_checkout_uses_published_weight_checksum(self):
        import json
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            manifest = {"data/model/model.safetensors": "expected"}
            (root / "data/hashes.json").write_text(json.dumps(manifest))
            with (
                patch.object(edge, "ROOT", root),
                patch.object(edge.Qwen2Config, "from_pretrained", return_value=SimpleNamespace()),
                patch.object(edge.AutoTokenizer, "from_pretrained"),
                patch.object(edge, "token_blocks", return_value=(torch.arange(512), {})),
                patch.object(edge, "hash_file", return_value="expected"),
            ):
                _, _, ids, digest = edge.inputs(SimpleNamespace(model="qwen", tokens=512))
                self.assertEqual(tuple(ids.shape), (4, 128))
                self.assertEqual(digest, "expected")
