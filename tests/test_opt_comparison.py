"""Offline checks for the independent OPT calibration contrast."""
from pathlib import Path
import sys
import unittest

from scripts.reproduce import build_commands


class ComparisonTests(unittest.TestCase):
    def test_opt_in_plan_is_separate_from_all_and_works_offline(self):
        root = Path(__file__).resolve().parents[1]
        stages = dict(build_commands(sys.executable, root, root / "unused", "compare", True, True))
        self.assertIn("--offline", stages["opt_assets"])
        self.assertIn("--offline", stages["pile_inputs"])
        self.assertNotIn("assets", stages)
        self.assertIn("scripts.compare_opt", stages["opt_comparison"])

    def test_only_recognized_cuda_allocation_errors_are_recordable(self):
        from scripts.compare_opt import failure_kind

        record = {"status": "failed", "failure": {"stage": "scale_search", "layer": 0},
                  "error_type": "RuntimeError",
                  "error": 'NVML_SUCCESS == r INTERNAL ASSERT FAILED at "CUDACachingAllocator.cpp"'}
        self.assertEqual(failure_kind(record), "allocator_nvml_assertion")
        self.assertEqual(failure_kind(dict(record, error_type="OutOfMemoryError",
                                           error="CUDA out of memory.")), "cuda_oom")
        for bad in (dict(record, status="running"), dict(record, error="NVML error"),
                    dict(record, failure={"stage": "write_layer", "layer": 0})):
            with self.assertRaises(ValueError):
                failure_kind(bad)

    def test_fc1_pairs_require_identical_features(self):
        from scripts.compare_opt import compare_fc1

        a = dict(batch=60, input_sha256="i", feature_sha256="f", weight_sha256="w",
                 scale_sha256="s", peak_mib=[100., 100., 100.], index=3)
        b = dict(a, batch=4, peak_mib=[75., 75., 75.])
        self.assertEqual(compare_fc1(a, b)["peak_reduction_pct"], 25.)
        with self.assertRaises(ValueError):
            compare_fc1(a, dict(b, feature_sha256="other"))

    def test_baseline_assertion_skips_only_its_own_evaluation(self):
        import json
        import subprocess
        import tempfile
        from unittest.mock import patch

        from scripts.compare_opt import run

        def exercise(directory, failure):
            jobs = []

            def simulate(command, **kwargs):
                name = Path(command[-1]).stem
                jobs.append(name)
                if name == "upstream" and failure:
                    Path(command[-1]).write_text(json.dumps(failure))
                    return subprocess.CompletedProcess(command, 1)
                return subprocess.CompletedProcess(command, 0)

            with patch("scripts.compare_opt.subprocess.run", side_effect=simulate):
                run(directory)
            return jobs

        with tempfile.TemporaryDirectory() as tmp:
            jobs = exercise(Path(tmp), None)
            self.assertEqual(jobs, ["upstream", "upstream_ppl", "search16", "search32",
                                    "grouped", "grouped_ppl", "fc1_60", "fc1_4"])
        with tempfile.TemporaryDirectory() as tmp:
            other = exercise(Path(tmp), dict(
                status="failed", failure={"stage": "scale_search", "layer": 0},
                error_type="RuntimeError",
                error='NVML_SUCCESS == r INTERNAL ASSERT FAILED at "CUDACachingAllocator.cpp"',
            ))
            self.assertEqual(other, [name for name in jobs if name != "upstream_ppl"])
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            exercise(Path(tmp), {"status": "failed", "error": "wrong checksum"})

    def test_paired_scores_reject_replaced_or_partial_evaluation(self):
        from unittest.mock import patch
        from scripts.compare_opt import checked_score

        run = dict(backend="grouped", input_sha256="pile", weight_sha256="weight",
                   layers=[{"index": i} for i in range(24)], status="complete")
        result = dict(method="grouped", calibration_dir="grouped_layers",
                      model_sha256="weight", calibration_input_sha256="pile",
                      seqlen=2048, available_blocks=140, blocks=140, predicted_tokens=286580,
                      total_tokens=287645, tail_tokens=925, full_test=True,
                      official_cache_sha256=None, block_mean_nll=[0.] * 140, ppl=1.)
        with patch("scripts.compare_opt.read", return_value=result):
            self.assertEqual(checked_score(Path("."), "grouped", run), result)
        for change in ({"calibration_input_sha256": "mismatch"}, {"blocks": 10},
                       {"full_test": False}, {"ppl": 10.}, {"official_cache_sha256": "cache"}):
            with patch("scripts.compare_opt.read", return_value=dict(result, **change)):
                with self.assertRaises(ValueError):
                    checked_score(Path("."), "grouped", run)
