"""Checks for preventing invalid full-model claims without loading model weights."""

import math
import unittest

import scripts.summarize as metrics


class SummaryTests(unittest.TestCase):
    def test_incomplete_cannot_produce_speedup(self):
        with self.assertRaises(ValueError):
            metrics.check_layers({"status": "running", "layers": [{}] * 24})
        with self.assertRaises(ValueError):
            metrics.check_layers({"status": "complete", "layers": [{"index": 0}] * 24})

    def test_verify_all_blocks_and_ppl(self):
        e = {
            "blocks": 2,
            "available_blocks": 2,
            "seqlen": 2048,
            "full_test": True,
            "predicted_tokens": 4094,
            "ppl": math.exp(2.5),
            "block_mean_nll": [2.0, 3.0],
            "total_tokens": 4250,
            "tail_tokens": 154,
        }
        metrics.check_ppl(e)
        for k, v in [
            ("ppl", 9.0),
            ("predicted_tokens", 4096),
            ("available_blocks", 3),
            ("block_mean_nll", [2.0]),
            ("tail_tokens", 0),
            ("full_test", False),
        ]:
            with self.assertRaises(ValueError):
                metrics.check_ppl(dict(e, **{k: v}))

    def test_historical_seed_inputs_must_match(self):
        layers = [{"index": i, "scale_indices": [1, 2, 3]} for i in range(24)]
        hist = {
            "calibration": {"tokens_sha256": "tok"},
            "layers": [{"searches": [{"baseline_index": x} for x in (1, 2, 3)]} for _ in layers],
        }
        run = {"input_sha256": "tok", "status": "complete", "layers": layers}
        self.assertEqual(metrics.match_historical(run, hist), 72)
        with self.assertRaises(ValueError):
            metrics.match_historical(dict(run, input_sha256="other"), hist)
        layers[18]["scale_indices"][1] = 5
        with self.assertRaises(ValueError):
            metrics.match_historical(run, hist)
