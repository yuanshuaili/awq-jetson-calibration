"""The saved comparison must use one model, fixed data and the recorded evaluator."""

import unittest

import scripts.summarize as metrics
from jetson_awq.assets.opt import OPT_SHA256
from jetson_awq.assets.pile import OUTPUT_SHA256, REVISION


class EdgeProvenanceTests(unittest.TestCase):
    def test_bad_calibration_provenance_rejected(self):
        info = dict(
            model="facebook/opt-1.3b",
            weight_sha256=OPT_SHA256["pytorch_model.bin"],
            device="cuda",
            dtype="torch.float16",
            bits=3,
            group_size=128,
            zero_point=True,
            input_shape=[60, 512],
            batch=4,
            seed=42,
            search_grid=20,
            clip_grid=10,
            source_revision=REVISION,
            pile_file_sha256=OUTPUT_SHA256,
            cache_used=False,
        )
        metrics.check_opt_provenance(info)
        for key in info:
            with self.subTest(changed=key), self.assertRaises(ValueError):
                metrics.check_opt_provenance({**info, key: None})

    def test_mismatched_evaluations_are_rejected(self):
        first = dict(
            model="facebook/opt-1.3b",
            model_sha256=OPT_SHA256["pytorch_model.bin"],
            split="test",
            dataset="wikitext-2-raw-v1",
            test_sha256="data",
            tokens_sha256="tokens",
            tokenizer="GPT2Tokenizer",
            precision="FP16, FP32 CE",
            device="cuda",
            torch="torch",
            transformers="transformers",
            eval_script_sha256="code",
            total_tokens=287645,
            seqlen=2048,
            blocks=140,
            predicted_tokens=286580,
        )
        other = {**first, "method": "rtn", "quantization": "W3A16-g128 asymmetric, simulated"}
        metrics.check_same_evaluation(first, other)
        for field in first:
            with self.subTest(changed=field), self.assertRaises(ValueError):
                metrics.check_same_evaluation(first, {**other, field: "changed"})
