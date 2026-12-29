"""Offline CPU tests for the OPT evaluator. No pretrained weights required."""

import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import OPTConfig, OPTForCausalLM

import jetson_awq.evaluation.opt as opt


class OPTTests(unittest.TestCase):
    def test_tokenization_keeps_empty_rows_and_one_bos_and_drops_only_tail(self):
        # Use a tiny local tokenizer fixture so even a weights-free submission
        # can verify the concatenation, single BOS and partial-block behavior.
        class TestEncoder:
            bos_token_id = 2

            def __call__(self, text, return_tensors):
                from types import SimpleNamespace

                return SimpleNamespace(input_ids=torch.tensor([[2, *text.encode("utf-8")]]))

        enc = TestEncoder()
        rows = ["Hello", "", "world", "Hello", " there"]
        expected = enc("Hello\n\n\n\nworld\n\nHello\n\n there", return_tensors="pt").input_ids[0]
        self.assertEqual(expected[0], enc.bos_token_id)
        length = 4
        blocks, count = opt.token_blocks(rows, enc, length, 0)
        self.assertEqual(count, len(expected))
        self.assertGreaterEqual(len(blocks), 2)
        self.assertTrue(torch.equal(blocks, expected.unfold(0, length, length)))
        self.assertTrue(torch.equal(opt.token_blocks(rows, enc, length, 1)[0], blocks[:1]))
        for invalid in (-1, len(blocks) + 1):
            with self.assertRaises(ValueError):
                opt.token_blocks(rows, enc, length, invalid)
        with self.assertRaises(ValueError):
            opt.token_blocks(["Hello"], enc, 2048, 0)

    def test_load_rejects_bad_hash_before_deserializing_and_normalizes_opt_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pytorch_model.bin"
            path.write_bytes(b"incomplete checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                opt.load_checkpoint(path)
            torch.save({"decoder.embed_tokens.weight": torch.ones(2, 3)}, path)
            with patch.object(opt, "MODEL_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()):
                state = opt.load_checkpoint(path)
            self.assertTrue(
                torch.equal(state["model.decoder.embed_tokens.weight"], torch.ones(2, 3))
            )

    def tiny_model(self):
        torch.manual_seed(721)
        config = OPTConfig(
            vocab_size=41,
            hidden_size=128,
            ffn_dim=256,
            num_attention_heads=4,
            num_hidden_layers=2,
            max_position_embeddings=16,
            dropout=0.0,
            use_cache=False,
        )
        config._attn_implementation = "sdpa"
        model = OPTForCausalLM(config).half().eval()
        return model, torch.randint(3, 41, (2, 9))

    @torch.inference_mode()
    def test_streamed_fp16_shift_and_chunked_head_match_hf_for_each_block(self):
        model, ids = self.tiny_model()
        expected = []
        for row in ids:
            logits = model(row[None]).logits[0, :-1].float()
            expected.append(F.cross_entropy(logits, row[1:]))
        expected = torch.stack(expected)
        state = model.state_dict()
        del state["lm_head.weight"]  # Tied embeddings in OPTModel checkpoints.
        actual = opt.evaluate_blocks(state, model.config, ids, "cpu", "fp16", logit_chunk=3)
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=0)
        self.assertAlmostEqual(
            opt.perplexity(actual, ids.shape[1]), torch.exp(expected.mean()).item(), delta=0.01
        )

    @torch.inference_mode()
    def test_rtn_changes_only_linear_weights_without_writing_to_checkpoint(self):
        from jetson_awq.baseline import pseudo_quantize_tensor

        model, _ = self.tiny_model()
        original = model.model.decoder.layers[1]
        state = model.state_dict()
        before = {name: value.clone() for name, value in original.state_dict().items()}
        result = opt.load_layer(state, model.config, 1, "cpu", "rtn")
        linear_keys = {
            f"{name}.weight"
            for name, m in original.named_modules()
            if isinstance(m, torch.nn.Linear)
        }
        self.assertEqual(len(linear_keys), 6)
        for name, value in result.state_dict().items():
            ref = before[name]
            self.assertTrue(torch.equal(original.state_dict()[name], ref))
            if name in linear_keys:
                ref = pseudo_quantize_tensor(ref, n_bit=3, q_group_size=128, zero_point=True)
            self.assertTrue(torch.equal(value, ref), name)

    @torch.inference_mode()
    def test_calibrated_layers_use_complete_unprefixed_state_including_bias(self):
        model, ids = self.tiny_model()
        state = {k: v.clone() for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for index, layer in enumerate(model.model.decoder.layers):
                layer.fc2.bias.copy_(torch.randn_like(layer.fc2.bias) * 0.3)
                torch.save(layer.state_dict(), directory / f"layer_{index:02d}.pt")
            logits = model(ids).logits[:, :-1].float()
            expected = torch.stack([F.cross_entropy(x, y[1:]) for x, y in zip(logits, ids)])
            for method in ("broadcast", "grouped"):
                actual = opt.evaluate_blocks(state, model.config, ids, "cpu", method, directory)
                torch.testing.assert_close(actual, expected, atol=2e-4, rtol=0)
            torch.save({"fc2.weight": layer.fc2.weight}, directory / "layer_00.pt")
            with self.assertRaisesRegex(RuntimeError, "Missing key"):
                opt.load_layer(state, model.config, 0, "cpu", "grouped", directory)

    def test_calibrated_methods_require_calibration_dir(self):
        for method in ("grouped", "broadcast"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                opt.parse_args(["--device", "cpu", "--method", method, "--out", "unused.json"])

    @torch.inference_mode()
    def test_official_cache_scales_then_clips_then_quantizes_each_layer(self):
        from jetson_awq.baseline import pseudo_quantize_tensor

        model, _ = self.tiny_model()
        ref = model.model.decoder.layers[1]
        ref.fc1.bias.fill_(0.3)
        prefix = "model.decoder.layers.1."
        groups = [
            (
                "self_attn_layer_norm",
                ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                2,
                128,
            ),
            ("self_attn.v_proj", ["self_attn.out_proj"], 4, 128),
            ("final_layer_norm", ["fc1"], 3, 128),
            ("fc1", ["fc2"], 2, 256),
        ]
        scales = [
            (
                prefix + prev,
                tuple(prefix + x for x in names),
                torch.full((width,), value, dtype=torch.half),
            )
            for prev, names, value, width in groups
        ]
        names = ("self_attn.v_proj", "self_attn.out_proj", "fc1", "fc2")
        clips = [
            (
                prefix + name,
                torch.full(
                    (
                        ref.get_submodule(name).out_features,
                        ref.get_submodule(name).in_features // 128,
                        1,
                    ),
                    0.015,
                    dtype=torch.half,
                ),
            )
            for name in names
        ]
        cache = {"scale": scales, "clip": clips}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.pt"
            torch.save(cache, path)
            with self.assertRaisesRegex(ValueError, "SHA256"):
                opt.load_official_cache(path)
            with patch.object(
                opt, "OFFICIAL_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
            ):
                loaded = opt.load_official_cache(path)
        result = opt.load_layer(
            model.state_dict(), model.config, 1, "cpu", "official", official_cache=loaded
        )
        self.assertTrue(torch.equal(result.fc1.bias, ref.fc1.bias / 2))
        self.assertTrue(
            torch.equal(result.final_layer_norm.weight, ref.final_layer_norm.weight / 3)
        )
        for name, expected in [
            ("fc1", (ref.fc1.weight * 3 / 2).clamp(-0.015, 0.015)),
            ("self_attn.q_proj", ref.self_attn.q_proj.weight * 2),
            ("self_attn.v_proj", (ref.self_attn.v_proj.weight * 2 / 4).clamp(-0.015, 0.015)),
        ]:
            quantized = pseudo_quantize_tensor(expected, n_bit=3, q_group_size=128, zero_point=True)
            self.assertTrue(torch.equal(result.get_submodule(name).weight, quantized), name)
        with self.assertRaisesRegex(ValueError, "layer 0"):
            opt.load_layer(
                model.state_dict(), model.config, 0, "cpu", "official", official_cache=loaded
            )


class CalibrationProvenanceTests(unittest.TestCase):
    def test_manifest_binds_method_model_and_all_layers(self):
        import json

        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            p = folder / "layer_00.pt"
            p.write_bytes(b"fixture")
            md = {
                "model": "facebook/opt-1.3b",
                "backend": "grouped",
                "status": "complete",
                "bits": 3,
                "group_size": 128,
                "weight_sha256": opt.MODEL_SHA256,
                "input_sha256": "abc",
                "layers": [{"index": 0, "sha256": opt.sha256(p)}],
            }
            (folder / "manifest.json").write_text(json.dumps(md))
            self.assertEqual(opt.validate_calibration(folder, "grouped", 1), "abc")
            with self.assertRaises(ValueError):
                opt.validate_calibration(folder, "broadcast", 1)
            with self.assertRaises(ValueError):
                opt.validate_calibration(folder, "grouped", 2)
            p.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                opt.validate_calibration(folder, "grouped", 1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
