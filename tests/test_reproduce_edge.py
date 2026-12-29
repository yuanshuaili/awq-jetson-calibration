"""Validate launcher plans and output gates without loading model frameworks."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import scripts.reproduce as boot


def option(command, name):
    return command[command.index(name) + 1]


ROOT = Path(__file__).resolve().parents[1]


class EdgeLauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="课程 实验 ")
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def plan(self, mode, offline=True):
        stages = boot.build_commands(
            sys.executable, ROOT, self.out, mode, no_install=True, offline=offline
        )
        self.assertEqual(stages[-1][0], "output_checks")
        return [command for _, command in stages]

    def test_new_modes_can_be_checked_from_another_working_directory(self):
        fake = self.out / "python fixture"
        fake.write_text(
            "#!" + sys.executable + "\n"
            'print(\'{"python_version":[3,12],"torch_version":"test","cuda_available":true}\')\n'
        )
        fake.chmod(0o755)
        for mode in ("edge", "paper"):
            with self.subTest(mode=mode):
                out = self.out / mode
                result = subprocess.run(
                    [
                        "bash",
                        str(ROOT / "reproduce.sh"),
                        "--mode",
                        mode,
                        "--check",
                        "--python",
                        str(fake),
                        "--offline",
                        "--no-install",
                        "--output-dir",
                        str(out),
                    ],
                    text=True,
                    capture_output=True,
                    cwd=self.out,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["mode"], mode)
                self.assertFalse(out.exists())

    def test_edge_launches_four_independent_qwen_runs(self):
        plan = self.plan("edge")
        commands = [c for c in plan if "jetson_awq.calibration.edge" in c]
        self.assertEqual(len(commands), 4)
        runs = []
        for cmd in commands:
            self.assertEqual(option(cmd, "--model"), "qwen")
            self.assertEqual(option(cmd, "--device"), "cuda")
            self.assertEqual(option(cmd, "--tokens"), "512")
            self.assertNotIn("--layers", cmd)
            runs.append(
                (
                    option(cmd, "--backend"),
                    option(cmd, "--budget-mib") if "--budget-mib" in cmd else None,
                    Path(option(cmd, "--out")).relative_to(self.out).as_posix(),
                )
            )
        self.assertEqual(
            runs,
            [
                ("grouped", None, "qwen_grouped.json"),
                ("broadcast", None, "qwen_broadcast.json"),
                ("grouped", "256", "budget_grouped.json"),
                ("broadcast", "256", "budget_broadcast.json"),
            ],
        )
        for script in ("scripts.campaign", "jetson_awq.assets.opt", "jetson_awq.assets.pile"):
            self.assertFalse(any(script in cmd for cmd in plan))

    def test_paper_runs_official_comparison_then_separate_local_calibration(self):
        for offline in (False, True):
            with self.subTest(offline=offline):
                plan = self.plan("paper", offline)
                scripts = [
                    (arg, cmd) for cmd in plan for arg in cmd if arg.startswith("jetson_awq.")
                ]
                self.assertEqual(
                    [name for name, _ in scripts],
                    [
                        "jetson_awq.assets.opt",
                        "jetson_awq.evaluation.opt",
                        "jetson_awq.evaluation.opt",
                        "jetson_awq.evaluation.opt",
                        "jetson_awq.assets.pile",
                        "jetson_awq.calibration.opt",
                        "jetson_awq.evaluation.opt",
                    ],
                )
                commands = [cmd for _, cmd in scripts]
                for c in (commands[0], commands[4]):
                    self.assertEqual("--offline" in c, offline)
                for cmd, method in zip(
                    commands[1:4] + commands[-1:], ("fp16", "rtn", "official", "grouped")
                ):
                    self.assertEqual(option(cmd, "--method"), method)
                    self.assertEqual(option(cmd, "--device"), "cuda")
                    self.assertEqual(option(cmd, "--out"), str(self.out / f"opt_{method}.json"))
                    self.assertNotIn("--limit-blocks", cmd)
                    self.assertEqual("--calibration-dir" in cmd, method == "grouped")
                self.assertEqual(
                    option(commands[5], "--out"), str(self.out / "opt_calibration.json")
                )
                self.assertEqual(option(commands[5], "--save-dir"), str(self.out / "opt_layers"))
                self.assertEqual(
                    option(commands[-1], "--calibration-dir"), str(self.out / "opt_layers")
                )
                self.assertFalse(any("jetson_awq.assets.qwen" in cmd for cmd in plan))

    def write(self, name, payload):
        (self.out / name).write_text(json.dumps(payload))

    def test_budget_failures_require_stage_and_error_and_only_apply_to_limited_runs(self):
        for backend in ("grouped", "broadcast"):
            payload = dict(
                status="complete",
                backend=backend,
                input_shape=[4, 128],
                input_sha256="same",
                layers=[{"index": i} for i in range(24)],
            )
            self.write(f"qwen_{backend}.json", payload)
            self.write(f"budget_{backend}.json", {**payload, "budget_mib": 256})
        boot.validate_outputs(self.out, "edge")
        for status, message in (
            ("budget_oom", "CUDA out of memory"),
            ("budget_nvml_error", "NVML assertion failed"),
        ):
            failure = {
                **payload,
                "budget_mib": 256,
                "status": status,
                "layers": [],
                "failed_stage": "clip",
                "error": message,
            }
            self.write("budget_broadcast.json", failure)
            with self.subTest(status=status):
                boot.validate_outputs(self.out, "edge")
            for changes in (dict(failed_stage=None), dict(error=""), dict(error="   ")):
                with self.subTest(status=status, changes=changes):
                    self.write("budget_broadcast.json", {**failure, **changes})
                    with self.assertRaises(RuntimeError):
                        boot.validate_outputs(self.out, "edge")
        self.write("budget_broadcast.json", {**payload, "budget_mib": 256})
        for changes in (
            dict(status="budget_oom"),
            dict(status="budget_nvml_error"),
            dict(layers=payload["layers"][:-1]),
            dict(input_sha256="different"),
            dict(backend="grouped"),
            dict(input_shape=[2, 128]),
        ):
            with self.subTest(changes=changes):
                self.write("qwen_broadcast.json", {**payload, **changes})
                with self.assertRaises(RuntimeError):
                    boot.validate_outputs(self.out, "edge")
        self.write("qwen_broadcast.json", payload)
        budget = {**payload, "backend": "grouped", "budget_mib": 256}
        for changes in (
            dict(status="failed"),
            dict(backend="broadcast"),
            dict(budget_mib=512),
            dict(input_sha256="different"),
            dict(layers=[]),
        ):
            with self.subTest(changes=changes):
                self.write("budget_grouped.json", {**budget, **changes})
                with self.assertRaises(RuntimeError):
                    boot.validate_outputs(self.out, "edge")

    def test_paper_requires_four_complete_paired_scores_and_24_calibrated_layers(self):
        official_hash = "781c946dfe593890f7d067b09588774a7ceedc6ad20de1dbafcd90ff76c479bb"
        for method in ("fp16", "rtn", "official", "grouped"):
            payload = dict(
                method=method,
                ppl=17.2,
                full_test=True,
                blocks=2,
                available_blocks=2,
                seqlen=2048,
                tokens_sha256="same",
                calibration_dir="opt_layers" if method == "grouped" else None,
                official_cache_sha256=official_hash if method == "official" else None,
            )
            self.write(f"opt_{method}.json", payload)
        calibration = dict(
            status="complete",
            backend="grouped",
            cache_used=False,
            input_shape=[60, 512],
            layers=[{"index": i} for i in range(24)],
        )
        self.write("opt_calibration.json", calibration)
        boot.validate_outputs(self.out, "paper")
        for changes in (
            dict(full_test=False),
            dict(blocks=1),
            dict(seqlen=128),
            dict(method="official"),
            dict(official_cache_sha256=official_hash),
            dict(calibration_dir=None),
            dict(tokens_sha256="other"),
            dict(ppl=-1),
            dict(ppl=float("inf")),
            dict(ppl=True),
        ):
            with self.subTest(changes=changes):
                self.write("opt_grouped.json", {**payload, **changes})
                with self.assertRaises(RuntimeError):
                    boot.validate_outputs(self.out, "paper")
        self.write("opt_grouped.json", payload)
        for changes in (
            dict(status="partial"),
            dict(layers=calibration["layers"][:-1]),
            dict(cache_used=True),
            dict(backend="broadcast"),
            dict(input_shape=[1, 512]),
        ):
            with self.subTest(changes=changes):
                self.write("opt_calibration.json", {**calibration, **changes})
                with self.assertRaises(RuntimeError):
                    boot.validate_outputs(self.out, "paper")
        self.write("opt_calibration.json", calibration)
        self.write(
            "opt_official.json",
            {
                **payload,
                "method": "official",
                "calibration_dir": None,
                "official_cache_sha256": "wrong",
            },
        )
        with self.assertRaises(RuntimeError):
            boot.validate_outputs(self.out, "paper")


if __name__ == "__main__":
    unittest.main()
