"""No weight downloads. Check chunked OPT calibration against unchunked AWQ."""

import copy
import unittest

import torch
from transformers import OPTConfig
from transformers.models.opt.modeling_opt import OPTDecoderLayer

import jetson_awq.calibration.opt as oc
from jetson_awq.baseline import auto_scale_block
from jetson_awq.calibration.edge import one_layer


class StreamTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)
        cfg = OPTConfig(
            hidden_size=128,
            ffn_dim=256,
            num_attention_heads=4,
            num_hidden_layers=1,
            dropout=0.0,
            use_cache=False,
        )
        cfg._attn_implementation = "sdpa"
        self.layer = OPTDecoderLayer(cfg).eval()
        self.x = torch.randn(5, 10, 128)

    @torch.no_grad()
    def test_stats_and_outputs_match(self):
        a = copy.deepcopy(self.layer)
        y, features = oc.collect_features(a, self.x, 2)
        torch.testing.assert_close(y, self.layer(self.x)[0], rtol=2e-5, atol=1e-6)
        self.assertEqual(len(features), 4)
        self.assertEqual(features["fc2"].shape, (5, 10, 256))
        reference = auto_scale_block(copy.deepcopy(a), {}, 3, oc.QCFG, features)
        before = {k: v.clone() for k, v in a.state_dict().items()}
        groups, logs = oc.find_scales(a, features, 2)
        for k, v in a.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]))
        for expected, actual, log in zip(reference, groups, logs):
            self.assertEqual(expected[:2], actual[:2])
            torch.testing.assert_close(expected[2], actual[2], rtol=2e-5, atol=1e-6)
            self.assertEqual(len(log["mse"]), 20)
        self.assertEqual(len(groups), 4)

    def test_qdq_matches_unsplit_on_fixture(self):
        ref = copy.deepcopy(self.layer)
        expected_y, info = one_layer(ref, self.x, True, 3, "grouped", torch.device("cpu"), {})
        y, stats = oc.calibrate_layer(self.layer, self.x, 2)
        self.assertEqual(info["scale_indices"], stats["scale_indices"])
        torch.testing.assert_close(expected_y, y, rtol=2e-5, atol=1e-6)
        for n, v in self.layer.state_dict().items():
            torch.testing.assert_close(v, ref.state_dict()[n], rtol=1e-4, atol=1e-6)

    @torch.no_grad()
    def test_upstream_search_and_broadcast_are_selectable(self):
        from unittest.mock import patch

        # Upstream snapshots use .cpu() and need a copy on a CPU-only fixture.
        layer = copy.deepcopy(self.layer)
        with patch.object(oc, "auto_scale_block", wraps=auto_scale_block) as search, \
             patch.object(oc, "clip_threshold", wraps=oc.clip_threshold) as clip:
            y, record = oc.calibrate_layer(layer, self.x, 2, scale_search="upstream",
                                           backend="broadcast")
        search.assert_called_once()
        self.assertEqual([c.args[3] for c in clip.call_args_list], ["broadcast"] * 4)
        self.assertEqual(len(record["scale_sha256"]), 4)
        self.assertEqual(y.shape, self.x.shape)
        self.assertEqual(record["scale_indices"], [])
        self.assertGreater(record["scale_seconds"], 0)

    def test_scale_batch_is_independent_of_feature_collection(self):
        from unittest.mock import patch

        with patch.object(oc, "find_scales", wraps=oc.find_scales) as search, \
             patch.object(oc, "collect_features", wraps=oc.collect_features) as capture:
            oc.calibrate_layer(self.layer, self.x, 2, search_batch=5)
        self.assertEqual(capture.call_args.args[-1], 2)
        self.assertEqual(search.call_args.args[-1], 5)

    def test_sampling_flattens_before_stride(self):
        x = torch.arange(60 * 512 * 2).reshape(60, 512, 2)
        self.assertTrue(torch.equal(oc.sample_rows(x), x.view(-1, 2)[::60]))
        self.assertEqual(oc.sample_rows(x[:3]).shape, (512, 2))

    def test_failed_candidate_restores_weights(self):
        from unittest.mock import patch

        _, features = oc.collect_features(self.layer, self.x, 2)
        old = copy.deepcopy(self.layer.state_dict())
        with patch.object(oc, "pseudo_quantize_tensor", side_effect=RuntimeError("fixture")):
            with self.assertRaisesRegex(RuntimeError, "fixture"):
                oc.find_scales(self.layer, features, 2)
        for k, v in old.items():
            self.assertTrue(torch.equal(self.layer.state_dict()[k], v))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
