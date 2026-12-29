"""Exercise the combined launcher with temporary files, without torch or downloads."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import scripts.reproduce as boot
from jetson_awq.assets.opt import AWQ_SHA256

ROOT = Path(__file__).resolve().parents[1]


class CombinedLauncherTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="一键 复现 ")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.out = self.root / "new run"

    def test_check_uses_explicit_python_and_never_creates_output(self):
        fake = self.root / "fixture python"
        fake.write_text(
            "#!" + sys.executable + "\n"
            'print(\'{"python_version":[3,12],"torch_version":"test","cuda_available":true}\')\n'
        )
        fake.chmod(0o755)
        for mode in ("all", "full"):
            args = [] if mode == "all" else ["--mode", mode]
            result = subprocess.run(
                [
                    "bash",
                    str(ROOT / "reproduce.sh"),
                    *args,
                    "--check",
                    "--offline",
                    "--no-install",
                    "--python",
                    str(fake),
                    "--output-dir",
                    str(self.out),
                ],
                cwd=self.root,
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(result.stdout)
            self.assertEqual(plan["mode"], mode)
            self.assertEqual(plan["python"], str(fake))
            self.assertEqual(plan["output_dir"], str(self.out))
            self.assertNotIn("dependencies", plan["planned_stages"])
            self.assertEqual("opt_official" in plan["planned_stages"], mode == "all")
            self.assertFalse(self.out.exists())

    def test_uses_each_standalone_experiment_once_with_distinct_directories(self):
        for offline in (False, True):
            with self.subTest(offline=offline):
                stages = boot.build_commands(
                    sys.executable, ROOT, self.out, "all", offline, offline
                )
                names = [name for name, _ in stages]
                commands = dict(stages)
                self.assertEqual(len(names), len(commands))
                self.assertEqual(names.count("dependencies"), int(not offline))
                self.assertEqual(names.count("assets"), int(not offline))
                for step in ("runtime", "tests", "asset_checksums", "opt_assets", "pile_inputs"):
                    self.assertEqual(names.count(step), 1)
                for step in ("opt_assets", "pile_inputs"):
                    self.assertEqual("--offline" in commands[step], offline)
                expected = [
                    (
                        "edge",
                        ["qwen_grouped", "qwen_broadcast", "budget_grouped", "budget_broadcast"],
                    ),
                    (
                        "paper",
                        ["opt_fp16", "opt_rtn", "opt_official", "opt_calibration", "opt_grouped"],
                    ),
                    ("full", ["campaign", "matched_clipping"]),
                ]
                positions = []
                for group, jobs in expected:
                    individual = dict(
                        boot.build_commands(
                            sys.executable, ROOT, self.out / group, group, True, offline
                        )
                    )
                    for job in jobs:
                        self.assertEqual(commands[job], individual[job])
                        positions.append(names.index(job))
                self.assertEqual(positions, sorted(positions))
                summary = [
                    sys.executable,
                    "-B",
                    "-u",
                    "-m",
                    "scripts.summarize",
                    "--edge",
                    str(self.out / "edge"),
                    "--paper",
                    str(self.out / "paper"),
                    "--out",
                    str(self.out / "summary.json"),
                ]
                self.assertIn(summary, commands.values())
                self.assertLess(positions[-1], list(commands.values()).index(summary))
                self.assertNotIn("smoke", names)
                self.assertFalse(self.out.exists())

    def test_combined_output_check_validates_each_group(self):
        def write(path, **data):
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(json.dumps(data))

        for backend in ("grouped", "broadcast"):
            for prefix, mib in (("qwen", None), ("budget", 256)):
                write(
                    self.out / "edge" / f"{prefix}_{backend}.json",
                    status="complete",
                    backend=backend,
                    input_sha256="q",
                    input_shape=[4, 128],
                    budget_mib=mib,
                    layers=[{}] * 24,
                )
        write(
            self.out / "paper/opt_calibration.json",
            status="complete",
            layers=[{}] * 24,
            backend="grouped",
            cache_used=False,
            input_shape=[60, 512],
        )
        for method in ("fp16", "rtn", "official", "grouped"):
            write(
                self.out / "paper" / f"opt_{method}.json",
                method=method,
                official_cache_sha256=AWQ_SHA256 if method == "official" else None,
                calibration_dir="opt_layers" if method == "grouped" else None,
                ppl=12.4,
                full_test=True,
                blocks=2,
                available_blocks=2,
                seqlen=2048,
                tokens_sha256="o",
            )
        for name in (
            "validation_seed42_grouped",
            "test_paired_seed42",
            "test_paired_seed43",
            "test_paired_seed44",
            "clipping_benchmark",
            "clipping_benchmark_matched",
        ):
            write(self.out / "full" / f"{name}.json", status="complete")
        write(self.out / "summary.json", qwen={"test": True}, opt={"test": True})
        command = dict(boot.build_commands(sys.executable, ROOT, self.out, "all", True, True))[
            "output_checks"
        ]
        result = subprocess.run(command, cwd=self.root, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for filename in (
            "edge/qwen_broadcast.json",
            "paper/opt_official.json",
            "full/test_paired_seed44.json",
        ):
            path = self.out / filename
            valid = path.read_bytes()
            write(path, status="partial")
            with self.subTest(filename=filename), self.assertRaises(RuntimeError):
                boot.validate_outputs(self.out, "all")
            path.write_bytes(valid)


if __name__ == "__main__":
    unittest.main()
