"""Test environment failures and actual subprocess stage lifecycle, without GPU work."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import reproduce as boot

ROOT = Path(__file__).resolve().parents[1]


class BootstrapTests(unittest.TestCase):
    def test_missing_cuda_is_rejected_before_installation(self):
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            boot.validate_probe(
                {"python_version": [3, 12], "torch_version": "2.12", "cuda_available": False}
            )

    def test_explicit_interpreter_failure_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError, "explicit"):
                boot.select_interpreter(Path(d), explicit=str(Path(d) / "missing python"))

    def test_check_is_read_only_with_unicode_space_path(self):
        with tempfile.TemporaryDirectory(prefix="course 课程 ") as d:
            d = Path(d)
            fake = d / "fake python"
            fake.write_text(
                "#!" + sys.executable + "\nimport json\nprint(json.dumps({"
                "'python_version':[3,12],'torch_version':'fixture','cuda_available':True}))\n"
            )
            fake.chmod(0o755)
            output = d / "results not created"
            result = subprocess.run(
                [
                    "bash",
                    str(ROOT / "reproduce.sh"),
                    "--check",
                    "--python",
                    str(fake),
                    "--output-dir",
                    str(output),
                ],
                capture_output=True,
                text=True,
                cwd=d,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(json.loads(result.stdout)["environment"]["cuda_available"])
            self.assertFalse(output.exists())

    def test_stage_failure_is_recorded_and_stops_later_commands(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "new run"
            marker = root / "should not exist"
            stages = [
                ("fails", [sys.executable, "-c", "raise SystemExit(7)"]),
                ("later", [sys.executable, "-c", f"open({str(marker)!r},'w').write('bad')"]),
            ]
            with self.assertRaises(RuntimeError):
                boot.execute_commands(stages, root, out, {})
            state = json.loads((out / "deployment.json").read_text())
            self.assertEqual(state["status"], "failed")
            self.assertEqual(state["stages"][0]["returncode"], 7)
            self.assertFalse(marker.exists())

    def test_existing_run_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "run"
            out.mkdir()
            saved = out / "evidence.json"
            saved.write_text("original")
            with self.assertRaisesRegex(RuntimeError, "exists"):
                boot.execute_commands([], root, out, {})
            self.assertEqual(saved.read_text(), "original")

    def test_install_targets_private_directory_and_never_installs_torch(self):
        stages = boot.build_commands(
            Path(sys.executable),
            ROOT,
            Path("/tmp/course-run"),
            mode="full",
            no_install=False,
            offline=True,
        )
        command = dict(stages)["dependencies"]
        self.assertIn("--target", command)
        self.assertIn(str(ROOT / ".deps"), command)
        self.assertIn("--no-deps", command)
        self.assertIn("--no-cache-dir", command)
        self.assertIn("--disable-pip-version-check", command)
        self.assertFalse(any(arg == "torch" for arg in command))

    def test_smoke_does_not_launch_full_campaign(self):
        stages = boot.build_commands(
            Path(sys.executable),
            ROOT,
            Path("/tmp/course-run"),
            mode="smoke",
            no_install=True,
            offline=True,
        )
        self.assertNotIn("dependencies", dict(stages))
        self.assertNotIn("campaign", dict(stages))
        command = dict(stages)["smoke"]
        self.assertEqual(command[command.index("--max-layers") + 1], "1")

    def test_offline_assets_reject_corrupt_data(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "data").mkdir()
            (root / "data/sample.txt").write_text("changed")
            (root / "data/hashes.json").write_text(json.dumps({"data/sample.txt": "0" * 64}))
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                boot.verify_assets(root)

    def test_user_pip_configuration_is_not_inherited_by_installation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "run"
            captured = root / "environment.json"
            code = (
                "import os,json; from pathlib import Path; Path("
                + repr(str(captured))
                + ").write_text(json.dumps("
                "{k:os.environ.get(k) for k in ['PIP_CONFIG_FILE','PIP_TARGET','PIP_CACHE_DIR']}))"
            )
            with patch.dict(os.environ, {"PIP_TARGET": "/outside", "PIP_CACHE_DIR": "/outside"}):
                boot.execute_commands([("probe", [sys.executable, "-c", code])], root, out, {})
            actual = json.loads(captured.read_text())
            self.assertEqual(
                actual, {"PIP_CONFIG_FILE": os.devnull, "PIP_TARGET": None, "PIP_CACHE_DIR": None}
            )


if __name__ == "__main__":
    unittest.main()
