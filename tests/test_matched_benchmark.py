import gc
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from benchmark_clipping_matched import cleanup_policy


class MatchedCleanupTests(unittest.TestCase):
    def test_noops_apply_to_both_calls_and_originals_are_restored(self):
        with patch.object(gc, "collect", return_value=11) as original_gc, \
                patch.object(torch.cuda, "empty_cache") as original_empty:
            for method in ["broadcast", "grouped"]:
                with self.subTest(method=method):
                    with cleanup_policy("matched_no_internal_cleanup") as calls:
                        self.assertEqual(gc.collect(), 0)
                        torch.cuda.empty_cache()
                        self.assertEqual(calls, {"gc_collect_suppressed": 1,
                                                 "cuda_empty_cache_suppressed": 1})
                    self.assertIs(gc.collect, original_gc)
                    self.assertIs(torch.cuda.empty_cache, original_empty)
            original_gc.assert_not_called()
            original_empty.assert_not_called()

    def test_full_call_preserves_original_cleanup(self):
        with patch.object(gc, "collect", return_value=11) as original_gc, \
                patch.object(torch.cuda, "empty_cache") as original_empty:
            with cleanup_policy("original_full_call") as calls:
                self.assertEqual(gc.collect(), 11)
                torch.cuda.empty_cache()
            original_gc.assert_called_once()
            original_empty.assert_called_once()
            self.assertEqual(calls, {"gc_collect_suppressed": 0,
                                     "cuda_empty_cache_suppressed": 0})

    def test_exception_restores_cleanup(self):
        before_gc, before_empty = gc.collect, torch.cuda.empty_cache
        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
            with cleanup_policy("matched_no_internal_cleanup"):
                raise RuntimeError("fixture failure")
        self.assertIs(gc.collect, before_gc)
        self.assertIs(torch.cuda.empty_cache, before_empty)

    def test_unknown_policy_fails(self):
        with self.assertRaises(ValueError):
            with cleanup_policy("bad"):
                pass


if __name__ == "__main__":
    unittest.main()
