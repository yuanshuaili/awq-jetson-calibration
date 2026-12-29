"""Public interfaces must work from a checkout without private files."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class RepositoryTests(unittest.TestCase):
    def test_single_entrypoint_from_outside_the_repo(self):
        with tempfile.TemporaryDirectory(prefix="校准 run ") as work:
            probe = Path(work) / "test python"
            probe.write_text(
                "#!"
                + sys.executable
                + '\nprint(\'{"python_version":[3,12],"torch_version":"test","cuda_available":true}\')\n'
            )
            probe.chmod(0o755)
            for args, expected in (([], "all"), (["smoke"], "smoke"), (["--mode", "edge"], "edge")):
                output = subprocess.check_output(
                    [str(ROOT / "reproduce.sh"), *args, "--check", "--python", str(probe)],
                    cwd=work,
                    text=True,
                )
                self.assertEqual(json.loads(output)["mode"], expected)
                self.assertFalse(Path(json.loads(output)["output_dir"]).exists())

    def test_all_launch_targets_are_importable_modules(self):
        from importlib.util import find_spec

        from scripts.reproduce import build_commands

        stages = build_commands(sys.executable, ROOT, ROOT / "unused", "all", False, False)
        modules = [cmd[cmd.index("-m") + 1] for _, cmd in stages if "-m" in cmd]
        self.assertIn("jetson_awq.calibration.edge", modules)
        self.assertIn("jetson_awq.assets.qwen", modules)
        for module in modules:
            self.assertIsNotNone(find_spec(module), module)
        self.assertTrue(Path(dict(stages)["dependencies"][-1]).is_file())

    def test_calibration_is_usable_without_importing_an_evaluator(self):
        # A fresh process cannot accidentally reuse sys.path changes from another test.
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from jetson_awq.calibration.auto_scale_risk import auto_scale_block",
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
