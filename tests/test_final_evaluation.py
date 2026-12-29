import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import scripts.resume as resume


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        (self.folder / "opt_layers").mkdir()
        (self.folder / "opt_layers/manifest.json").write_text("{}")
        self.plan = {
            "status": "running",
            "stages": [
                {"name": k, "returncode": 0}
                for k in ("opt_fp16", "opt_rtn", "opt_official", "pile_inputs", "opt_calibration")
            ]
            + [{"name": "opt_grouped"}],
        }
        self.save()

    def save(self):
        (self.folder / "deployment.json").write_text(json.dumps(self.plan))

    def test_no_overwrite_or_missing_calibration(self):
        self.plan["stages"][-2]["returncode"] = 1
        self.save()
        with self.assertRaisesRegex(RuntimeError, "completed calibration"):
            resume.resume(self.folder)
        self.plan["stages"][-2]["returncode"] = 0
        self.save()
        (self.folder / "opt_grouped.json").write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "overwrite"):
            resume.resume(self.folder)

    def test_only_final_evaluation_and_check_are_run(self):
        with (
            patch.object(resume, "execute_commands") as runner,
            patch.object(resume, "probe_interpreter", return_value={}),
        ):
            resume.resume(self.folder)
        stages, root, folder, env = runner.call_args.args
        self.assertEqual([k for k, _ in stages], ["opt_grouped", "output_checks"])
        self.assertEqual(folder, self.folder / "evaluation_resume")
        self.assertIn(str(self.folder / "opt_grouped.json"), stages[0][1])
        self.assertEqual(self.plan, json.loads((self.folder / "deployment.json").read_text()))
