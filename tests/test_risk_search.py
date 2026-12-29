import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime_paths import setup_paths
setup_paths()
import torch
from risk_search import RiskPolicy, choose_candidate, error_stats, search_module_scale
from awq.quantize.quantizer import pseudo_quantize_tensor


class RiskSearchTests(unittest.TestCase):
    def test_guard_and_tail_pareto(self):
        records = [{"mean": 1., "tail": 10.}, {"mean": 1.01, "tail": 8.},
                   {"mean": 1.10, "tail": 6.}]
        self.assertEqual(choose_candidate(records, RiskPolicy())[0], 1)
        self.assertEqual(choose_candidate(records, RiskPolicy(mode="tail"))[0], 2)
        self.assertEqual(choose_candidate(records, RiskPolicy(mode="mean"))[0], 0)

    def test_zero_error_guard(self):
        records = [{"mean": 0., "tail": 0.}, {"mean": 1e-20, "tail": 1e-20}]
        self.assertEqual(choose_candidate(records, RiskPolicy())[0], 0)

    def test_token_axis_and_tail_rounding(self):
        a = torch.zeros(2, 2, 3)
        b = torch.tensor([0., 1., 2., 3.]).reshape(2, 2, 1).expand_as(a)
        r = error_stats(a, b, .5)
        self.assertEqual(r["tokens"], 4)
        self.assertAlmostEqual(r["mean"], 3.5)
        self.assertAlmostEqual(r["tail"], 6.5)

    def test_invalid_inputs(self):
        for kwargs in [{"tolerance": -1}, {"tail_fraction": 0}, {"mode": "x"}]:
            with self.assertRaises(ValueError):
                RiskPolicy(**kwargs)
        with self.assertRaises(ValueError):
            choose_candidate([{"mean": float("nan"), "tail": 0}], RiskPolicy())

    def test_restoration_and_legacy_alpha(self):
        torch.manual_seed(17)
        layer = torch.nn.Linear(32, 16)
        original = {k: v.clone() for k, v in layer.state_dict().items()}
        x = torch.randn(3, 12, 32) * torch.logspace(-1, 1, 32)
        x[..., 0] = 0  # inactive channel remains finite
        q = lambda w: pseudo_quantize_tensor(w, n_bit=4, q_group_size=16)
        trace = []
        s = search_module_scale(layer, [layer], x, {}, q, RiskPolicy(mode="mean"), trace)
        with torch.no_grad():
            y = layer(x)
            act = x.abs().reshape(-1, 32).mean(0)
            losses, scales = [], []
            for i in range(20):
                scale = act.pow(i / 20).clamp(min=1e-4)
                scale /= (scale.min() * scale.max()).sqrt()
                layer.weight.copy_(q(original["weight"] * scale) / scale)
                losses.append((y - layer(x)).float().square().mean().item())
                scales.append(scale)
            layer.load_state_dict(original)
        self.assertTrue(torch.equal(s, scales[min(range(20), key=losses.__getitem__)]))
        for k, v in layer.state_dict().items():
            self.assertTrue(torch.equal(v, original[k]))
        # The actual search records obey the intended calibration guarantee.
        idx, base = choose_candidate(trace[0]["candidates"], RiskPolicy())
        a, b = trace[0]["candidates"][idx], trace[0]["candidates"][base]
        self.assertLessEqual(a["mean"], b["mean"] * 1.02)
        self.assertLessEqual(a["tail"], b["tail"])

    def test_exception_restores_weights(self):
        layer = torch.nn.Linear(8, 4)
        original = layer.weight.detach().clone()
        def fail(_):
            raise RuntimeError("intentional quantizer failure")
        with self.assertRaisesRegex(RuntimeError, "intentional"):
            search_module_scale(layer, [layer], torch.randn(1, 2, 8), {}, fail)
        self.assertTrue(torch.equal(layer.weight, original))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
