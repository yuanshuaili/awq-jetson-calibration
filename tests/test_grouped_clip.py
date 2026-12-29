import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime_paths import setup_paths
setup_paths()
import torch
from grouped_clip import grouped_outputs, auto_clip_layer_grouped
from awq.quantize.auto_clip import auto_clip_layer


class GroupedClipTests(unittest.TestCase):
    def test_group_axis_and_contraction(self):
        torch.manual_seed(25)
        for shape in [(5, 7, 3, 16), (3, 11, 2, 32)]:
            co, tokens, groups, size = shape
            w = torch.randn(co, groups, size, dtype=torch.float64)
            x = torch.randn(tokens, groups, size, dtype=torch.float64)
            expected = (w[:, None] * x[None]).sum(-1)
            actual = grouped_outputs(w, x)
            self.assertTrue(torch.allclose(actual, expected, atol=1e-12))

    def test_clipping_search_matches_fp32_fixture(self):
        torch.manual_seed(26)
        w = torch.randn(64, 256) * .1
        x = torch.randn(32, 256)
        cfg = {"q_group_size": 128, "zero_point": True}
        a = auto_clip_layer(w, x, 4, cfg, n_sample_token=32)
        b = auto_clip_layer_grouped(w, x, 4, cfg, n_sample_token=32)
        self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
