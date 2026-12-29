"""Run matched OPT-1.3B controls in separate processes and audit their outputs."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import median

from scripts.summarize import (
    check_layers,
    check_opt_provenance,
    check_ppl,
    check_same_evaluation,
    read,
)


def failure_kind(record):
    """Keep Jetson's allocator assertion separate from a reported CUDA OOM."""
    stage = record.get("failure", {}).get("stage", "")
    error = record.get("error", "")
    if record.get("status") == "failed" and (
        stage == "scale_search" or stage.startswith("clip/")
    ):
        if record.get("error_type") == "OutOfMemoryError" and "CUDA out of memory" in error:
            return "cuda_oom"
        if (
            record.get("error_type") == "RuntimeError"
            and "NVML_SUCCESS == r INTERNAL ASSERT FAILED" in error
            and "CUDACachingAllocator.cpp" in error
        ):
            return "allocator_nvml_assertion"
    raise ValueError(f"Unexpected calibration failure at {stage}: {error}")


def compare_fc1(a, b):
    for key in ("input_sha256", "feature_sha256", "weight_sha256"):
        if not a.get(key) or a[key] != b.get(key):
            raise ValueError(f"Unpaired fc1 control: {key}")
    peaks = []
    for record, batch in ((a, 60), (b, 4)):
        values = record["peak_mib"]
        if record["batch"] != batch or len(values) != 3 or not all(
            math.isfinite(x) and x > 0 for x in values
        ):
            raise ValueError("Invalid fc1 peak measurements")
        peaks.append(max(values))
    return {
        "batch60_peak_mib": peaks[0],
        "batch4_peak_mib": peaks[1],
        "peak_reduction_pct": 100 * (1 - peaks[1] / peaks[0]),
        "same_choice": a["index"] == b["index"] and a["scale_sha256"] == b["scale_sha256"],
    }


def checked_score(folder, tag, calibration):
    check_layers(calibration)
    score = read(folder / f"{tag}_ppl.json")
    check_ppl(score)
    if (
        score["method"] != calibration["backend"]
        or score["model_sha256"] != calibration["weight_sha256"]
        or score["calibration_input_sha256"] != calibration["input_sha256"]
        or score["official_cache_sha256"] is not None
        or score["calibration_dir"] != f"{tag}_layers"
        or score["blocks"] != 140
    ):
        raise ValueError("OPT evaluation does not match calibration")
    return score


def summarize(folder):
    upstream, grouped, s16, s32 = [
        read(folder / f"{tag}.json") for tag in ("upstream", "grouped", "search16", "search32")
    ]
    for run, batch in ((upstream, 60), (grouped, 4), (s16, 16), (s32, 32)):
        check_opt_provenance(run)
        for key in ("input_sha256", "torch", "transformers", "source_sha256"):
            if not run.get(key) or run[key] != grouped[key]:
                raise ValueError(f"Inconsistent OPT protocol: {key}")
        expected = ("upstream", "broadcast") if batch == 60 else ("batched", "grouped")
        if (run["scale_search"], run["backend"]) != expected or run["search_batch"] != batch:
            raise ValueError(f"Unexpected calibration variant for batch {batch}")
    for run in (s16, s32):
        if run["status"] != "partial" or [x["index"] for x in run["layers"]] != [0]:
            raise ValueError("Expected exactly one layer in the batch sweep")
    score = checked_score(folder, "grouped", grouped)
    out = {}
    for name, rec in (("upstream", upstream), ("grouped", grouped)):
        row = dict(
            completed_layers=len(rec["layers"]),
            peak_observed_mib=rec["memory"]["cuda_allocated_peak_mib"],
            min_available_mib=rec["memory"]["min_available_mib"],
        )
        if rec["status"] == "complete":
            other = checked_score(folder, name, rec)
            check_same_evaluation(score, other)
            row.update(status="complete", seconds=rec["wall_seconds"], ppl=other["ppl"])
        else:
            # No extrapolation of a partial peak, elapsed time or perplexity.
            row.update(status=failure_kind(rec), failure=rec["failure"])
        out[name] = row
    sweep = {}
    for run in (grouped, s16, s32):
        layer = run["layers"][0]
        sweep[str(run["search_batch"])] = dict(
            peak_through_search_mib=layer["peak_through_search_mib"],
            scale_seconds=layer["scale_seconds"],
            same_scales=layer["scale_sha256"] == grouped["layers"][0]["scale_sha256"],
            same_layer_file=layer["sha256"] == grouped["layers"][0]["sha256"],
        )
    out["first_layer"] = sweep
    fc = [read(folder / f"fc1_{batch}.json") for batch in (60, 4)]
    out["fc1"] = compare_fc1(*fc)
    for probe in fc:
        if (
            probe["input_sha256"] != grouped["input_sha256"]
            or probe["checkpoint_sha256"] != grouped["weight_sha256"]
            or probe["search_sha256"] != grouped["source_sha256"]["jetson_awq/calibration/opt.py"]
            or probe["feature_shape"] != [60, 512, 2048]
            or len(probe["mse"]) != 20 or len(probe["seconds"]) != 3
        ):
            raise ValueError("Unexpected fc1 inputs or candidate grid")
        out["fc1"][f"batch{probe['batch']}_median_seconds"] = median(probe["seconds"])
    return out


def run(folder):
    def launch(name, module, *args):
        print(f"Starting {name}", flush=True)
        command = [sys.executable, "-B", "-u", "-m", "jetson_awq." + module, *map(str, args),
                   "--out", str(folder / f"{name}.json")]
        with (folder / f"{name}.log").open("x") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            if name != "upstream":
                result.check_returncode()
            print("Upstream stopped:", failure_kind(read(folder / "upstream.json")), flush=True)
            return False
        return True

    def calibrate(name, *flags):
        layers = folder / f"{name}_layers"
        return launch(name, "calibration.opt", "--save-dir", layers, *flags)

    def evaluate(name, backend):
        launch(name + "_ppl", "evaluation.opt", "--device", "cuda", "--method", backend,
               "--calibration-dir", folder / f"{name}_layers")

    if calibrate("upstream", "--scale-search", "upstream", "--clip-backend", "broadcast"):
        evaluate("upstream", "broadcast")
    for batch in (16, 32):
        calibrate(f"search{batch}", "--search-batch", batch, "--layers", 1)
    calibrate("grouped", "--search-batch", 4)
    evaluate("grouped", "grouped")
    for batch in (60, 4):
        launch(f"fc1_{batch}", "benchmarks.opt_scale", "--batch", batch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if not args.summary_only:
        run(args.directory)
    body = json.dumps(summarize(args.directory), indent=2, allow_nan=False)
    if not args.summary_only:
        with (args.directory / "comparison.json").open("x") as stream:
            stream.write(body + "\n")
    print(body)
