"""Run the frozen paired comparison sequentially on the one available Jetson."""

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from jetson_awq.runtime import ROOT

PYTHON = Path(sys.executable)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/reruns" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    protocol = destination / "frozen_protocol.json"
    settings = {
        "model": "Qwen/Qwen2.5-0.5B",
        "seed_list": [42, 43, 44],
        "calibration": "WikiText train, 4 blocks of 128 tokens",
        "test": "WikiText test, first 64 blocks of 128 tokens, 8128 predicted tokens",
        "precision": "W4A16, g128, asymmetric zero point, FP16 arithmetic",
        "primary": "grouped clipping vs original broadcast clipping; same AWQ scales",
        "accuracy_tolerance": "exploratory noninferiority margin: relative PPL increase <=1%; report paired block uncertainty",
        "secondary": "TR-AWQ epsilon=0.02, tail fraction=0.10; tail-only ablation",
        "compute": "one Jetson, sequential jobs; clipping benchmark not concurrent with model experiments",
        "source_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                ROOT / "jetson_awq/evaluation/qwen.py",
                *sorted((ROOT / "jetson_awq/calibration").glob("*.py")),
            ]
        },
    }
    if not protocol.exists():
        settings["frozen_at_asia_shanghai"] = datetime.datetime.now(
            datetime.timezone(datetime.timedelta(hours=8))
        ).isoformat()
        protocol.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n")
    else:
        previous = json.loads(protocol.read_text())
        if previous["source_sha256"] != settings["source_sha256"]:
            raise RuntimeError(
                "Source differs from this run's protocol; choose a new output directory"
            )

    def run(cmd, out):
        if out.exists():
            state = json.loads(out.read_text()).get("status")
            if state == "complete":
                print("already complete", out.name, flush=True)
                return
            raise RuntimeError(f"Existing incomplete run must be inspected: {out}")
        print("starting", out.name, flush=True)
        subprocess.run([str(PYTHON), "-B", "-u", *map(str, cmd)], check=True, cwd=ROOT)

    run(
        ["-m", "jetson_awq.benchmarks.clipping", "--out", destination / "clipping_benchmark.json"],
        destination / "clipping_benchmark.json",
    )
    run(
        [
            "-m",
            "jetson_awq.evaluation.qwen",
            "--seed",
            42,
            "--split",
            "validation",
            "--eval-blocks",
            16,
            "--clip-backend",
            "grouped",
            "--out",
            destination / "validation_seed42_grouped.json",
        ],
        destination / "validation_seed42_grouped.json",
    )
    for seed in settings["seed_list"]:
        out = destination / f"test_paired_seed{seed}.json"
        run(
            [
                "-m",
                "jetson_awq.evaluation.qwen",
                "--seed",
                seed,
                "--split",
                "test",
                "--eval-blocks",
                64,
                "--clip-backend",
                "grouped",
                "--compare-broadcast",
                "--out",
                out,
            ],
            out,
        )
    print("Rerun completed in", destination)


if __name__ == "__main__":
    main()
