"""One-command experiment setup using an existing, platform-compatible PyTorch."""

import argparse
import datetime
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

from jetson_awq.runtime import ROOT

PAPER_METHODS = ("fp16", "rtn", "official")
EDGE_BACKENDS = ("grouped", "broadcast")
EDGE_RUNS = (("qwen", None), ("budget", 256))
ALL_GROUPS = ("edge", "paper", "full")


def validate_probe(info):
    version = tuple(info.get("python_version", [])[:2])
    if not (version and (3, 11) <= version < (3, 13)):
        raise RuntimeError("Use Python 3.11 or 3.12 for the pinned experiment dependencies.")
    if not info.get("torch_version"):
        raise RuntimeError("A working platform-compatible PyTorch installation is required first.")
    if not info.get("cuda_available"):
        raise RuntimeError(
            "CUDA is unavailable. Use a CUDA-enabled PyTorch interpreter and expose the GPU."
        )


def probe_interpreter(python, root):
    code = (
        "import sys,json; sys.path.insert(0," + repr(str(root / ".deps")) + "); "
        "import torch; print(json.dumps({'python_version':list(sys.version_info[:2]),"
        "'torch_version':torch.__version__,'cuda_available':torch.cuda.is_available(),"
        "'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))"
    )
    try:
        result = subprocess.run(
            [str(python), "-B", "-c", code], capture_output=True, text=True, timeout=60
        )
        if result.returncode:
            raise RuntimeError(result.stderr.strip()[-1500:] or "PyTorch import failed")
        info = json.loads(result.stdout.strip().splitlines()[-1])
        validate_probe(info)
        return info
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(str(error)) from error


def select_interpreter(root, explicit=None):
    explicit = explicit or os.environ.get("COURSE_PYTHON")
    if explicit:
        candidate = shutil.which(explicit) or str(Path(explicit).absolute())
        try:
            return Path(candidate), probe_interpreter(candidate, root)
        except RuntimeError as error:
            raise RuntimeError(
                f"The explicit PyTorch interpreter failed: {candidate}: {error}"
            ) from error
    candidates = [Path(sys.executable)]
    if shutil.which("python3"):
        candidates.append(Path(shutil.which("python3")))
    errors = []
    seen = set()
    for candidate in candidates:
        # Preserve venv invocation paths: resolving symlinks would lose that venv.
        candidate = candidate.absolute()
        if str(candidate) in seen:
            continue
        seen.add(str(candidate))
        try:
            return candidate, probe_interpreter(candidate, root)
        except RuntimeError as error:
            errors.append(f"{candidate}: {error}")
    raise RuntimeError(
        "No usable CUDA PyTorch interpreter. Pass --python PATH or COURSE_PYTHON.\n"
        + "\n".join(errors)
    )


def verify_assets(root):
    manifest = root / "data/hashes.json"
    if not manifest.exists():
        raise RuntimeError("Missing resource manifest. Restore data/hashes.json from Git.")
    for relative, expected in json.loads(manifest.read_text()).items():
        path = root / relative
        if not path.is_file():
            raise RuntimeError(f"Missing offline asset: {relative}. Omit --offline to download it.")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise RuntimeError(f"Asset checksum mismatch: {relative}")


def validate_edge(out):
    input_digest = None
    for prefix, budget in EDGE_RUNS:
        for backend in EDGE_BACKENDS:
            path = out / f"{prefix}_{backend}.json"
            data = json.loads(path.read_text())
            complete = data.get("status") == "complete" and len(data.get("layers", [])) == 24
            # Keep the Jetson NVML assertion distinct from a CUDA OOM.
            recorded_failure = (
                budget is not None
                and data.get("status") in ("budget_oom", "budget_nvml_error")
                and all(
                    isinstance(data.get(key), str) and data[key].strip()
                    for key in ("failed_stage", "error")
                )
            )
            if (
                not (complete or recorded_failure)
                or data.get("backend") != backend
                or data.get("budget_mib") != budget
                or data.get("input_shape") != [4, 128]
                or not data.get("input_sha256")
                or (input_digest is not None and data["input_sha256"] != input_digest)
            ):
                raise RuntimeError(f"Incomplete or unpaired Qwen calibration: {path}")
            input_digest = data["input_sha256"]


def validate_paper(out):
    from jetson_awq.assets.opt import AWQ_SHA256

    calibration = json.loads((out / "opt_calibration.json").read_text())
    if (
        calibration.get("status") != "complete"
        or len(calibration.get("layers", [])) != 24
        or calibration.get("backend") != "grouped"
        or calibration.get("cache_used") is not False
        or calibration.get("input_shape") != [60, 512]
    ):
        raise RuntimeError(
            "Expected a complete local grouped OPT calibration without cached parameters"
        )
    token_digest = None
    for method in (*PAPER_METHODS, "grouped"):
        path = out / f"opt_{method}.json"
        score = json.loads(path.read_text())
        expected_cache = AWQ_SHA256 if method == "official" else None
        expected_layers = "opt_layers" if method == "grouped" else None
        if (
            score.get("method") != method
            or score.get("official_cache_sha256") != expected_cache
            or score.get("calibration_dir") != expected_layers
        ):
            raise RuntimeError(f"Unexpected OPT parameter source: {path}")
        ppl = score.get("ppl")
        if (
            score.get("full_test") is not True
            or score.get("seqlen") != 2048
            or score.get("blocks", 0) <= 0
            or score["blocks"] != score.get("available_blocks")
            or not score.get("tokens_sha256")
            or (token_digest is not None and score["tokens_sha256"] != token_digest)
            or type(ppl) not in (int, float)
            or not math.isfinite(ppl)
            or ppl <= 0
        ):
            raise RuntimeError(f"Incomplete or unpaired OPT test PPL: {path}")
        token_digest = score["tokens_sha256"]


def validate_outputs(out, mode):
    if mode == "all":
        for group in ALL_GROUPS:
            validate_outputs(out / group, group)
        summary = json.loads((out / "summary.json").read_text())
        if not summary.get("qwen") or not summary.get("opt"):
            raise RuntimeError("Missing Qwen or OPT results in summary.json")
        return
    if mode == "compare":
        from scripts.compare_opt import summarize

        if json.loads((out / "comparison.json").read_text()) != summarize(out):
            raise RuntimeError("Comparison summary does not match raw runs")
        return
    if mode == "edge":
        return validate_edge(out)
    if mode == "paper":
        return validate_paper(out)
    required = (
        ["smoke.json"]
        if mode == "smoke"
        else [
            "validation_seed42_grouped.json",
            "test_paired_seed42.json",
            "test_paired_seed43.json",
            "test_paired_seed44.json",
            "clipping_benchmark.json",
            "clipping_benchmark_matched.json",
        ]
    )
    for name in required:
        data = json.loads((out / name).read_text())
        expected = "partial_layers_no_ppl" if mode == "smoke" else "complete"
        if data.get("status") != expected:
            raise RuntimeError(f"Incomplete experiment output: {name}")


def build_commands(python, root, out, mode, no_install, offline):
    executable = str(python)
    run = [executable, "-B", "-u"]
    offline_args = ["--offline"] if offline else []
    commands = []
    if not no_install:
        commands.append(
            (
                "dependencies",
                [
                    executable,
                    "-m",
                    "pip",
                    "--disable-pip-version-check",
                    "install",
                    "--upgrade",
                    "--no-cache-dir",
                    "--target",
                    str(root / ".deps"),
                    "--no-deps",
                    "-r",
                    str(root / "requirements.txt"),
                ],
            )
        )
    ready = (
        "import sys; sys.path.insert(0," + repr(str(root)) + "); "
        "from jetson_awq.runtime import setup_paths; setup_paths(); "
        "import torch,transformers,pyarrow,accelerate,safetensors; "
        "from awq.quantize.auto_scale import auto_scale_block; print('Experiment dependencies ready')"
    )
    commands.append(("runtime", [executable, "-B", "-c", ready]))
    opt_assets = ("opt_assets", [*run, "-m", "jetson_awq.assets.opt", *offline_args])
    if mode in ("paper", "compare"):
        commands.append(opt_assets)
    else:
        if not offline:
            commands.append(("assets", [executable, "-B", "-m", "jetson_awq.assets.qwen"]))
        verify = (
            "import sys; sys.path.insert(0," + repr(str(root)) + "); "
            "from scripts.reproduce import verify_assets; from pathlib import Path; "
            "verify_assets(Path(" + repr(str(root)) + ")); print('Resource SHA256 verified')"
        )
        commands.append(("asset_checksums", [executable, "-B", "-c", verify]))
    commands.append(
        ("tests", [executable, "-B", "-m", "unittest", "discover", "-s", str(root / "tests"), "-v"])
    )
    for group in ALL_GROUPS if mode == "all" else (mode,):
        if mode == "all" and group == "paper":
            commands.append(opt_assets)
        destination = out / group if mode == "all" else out
        commands.extend(experiment_commands(executable, root, destination, group, offline_args))
    if mode == "all":
        commands.append(
            (
                "edge_paper_summary",
                [
                    *run,
                    "-m",
                    "scripts.summarize",
                    "--edge",
                    str(out / "edge"),
                    "--paper",
                    str(out / "paper"),
                    "--out",
                    str(out / "summary.json"),
                ],
            )
        )
    final_check = (
        "import sys; sys.path.insert(0," + repr(str(root)) + "); "
        "from scripts.reproduce import validate_outputs; from pathlib import Path; "
        "validate_outputs(Path(" + repr(str(out)) + ")," + repr(mode) + ")"
    )
    commands.append(("output_checks", [executable, "-B", "-c", final_check]))
    return commands


def experiment_commands(executable, root, out, mode, offline_args):
    """Use the same experiment arguments for standalone and combined runs."""
    run = [executable, "-B", "-u"]
    commands = []
    if mode == "smoke":
        commands.append(
            (
                "smoke",
                [
                    executable,
                    "-B",
                    "-u",
                    "-m",
                    "jetson_awq.evaluation.qwen",
                    "--max-layers",
                    "1",
                    "--calib-blocks",
                    "4",
                    "--eval-blocks",
                    "2",
                    "--clip-backend",
                    "grouped",
                    "--out",
                    str(out / "smoke.json"),
                ],
            )
        )
    elif mode == "edge":
        for prefix, budget in EDGE_RUNS:
            budget_args = ["--budget-mib", str(budget)] if budget is not None else []
            for backend in EDGE_BACKENDS:
                name = f"{prefix}_{backend}"
                commands.append(
                    (
                        name,
                        [
                            *run,
                            "-m",
                            "jetson_awq.calibration.edge",
                            "--model",
                            "qwen",
                            "--device",
                            "cuda",
                            "--tokens",
                            "512",
                            "--backend",
                            backend,
                            *budget_args,
                            "--out",
                            str(out / f"{name}.json"),
                        ],
                    )
                )
    elif mode == "compare":
        commands.append(("pile_inputs", [*run, "-m", "jetson_awq.assets.pile", *offline_args]))
        commands.append(("opt_comparison", [*run, "-m", "scripts.compare_opt", str(out)]))
    elif mode == "paper":
        evaluate = [*run, "-m", "jetson_awq.evaluation.opt", "--device", "cuda"]
        for method in PAPER_METHODS:
            commands.append(
                (
                    f"opt_{method}",
                    [*evaluate, "--method", method, "--out", str(out / f"opt_{method}.json")],
                )
            )
        layers = str(out / "opt_layers")
        commands.append(("pile_inputs", [*run, "-m", "jetson_awq.assets.pile", *offline_args]))
        commands.append(
            (
                "opt_calibration",
                [
                    *run,
                    "-m",
                    "jetson_awq.calibration.opt",
                    "--out",
                    str(out / "opt_calibration.json"),
                    "--save-dir",
                    layers,
                ],
            )
        )
        commands.append(
            (
                "opt_grouped",
                [
                    *evaluate,
                    "--method",
                    "grouped",
                    "--calibration-dir",
                    layers,
                    "--out",
                    str(out / "opt_grouped.json"),
                ],
            )
        )
    else:
        commands.append(
            (
                "campaign",
                [executable, "-B", "-u", "-m", "scripts.campaign", "--output-dir", str(out)],
            )
        )
        commands.append(
            (
                "matched_clipping",
                [
                    executable,
                    "-B",
                    "-u",
                    "-m",
                    "jetson_awq.benchmarks.matched",
                    "--out",
                    str(out / "clipping_benchmark_matched.json"),
                ],
            )
        )
    return commands


def execute_commands(stages, root, out, environment):
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise RuntimeError(
            f"Output directory already exists: {out}; use a new directory."
        ) from error
    env = os.environ.copy()
    for name in list(env):
        if name.startswith("PIP_"):
            del env[name]
    env["PIP_CONFIG_FILE"] = os.devnull
    env["PYTHONPATH"] = os.pathsep.join([str(root / ".deps"), str(root), env.get("PYTHONPATH", "")])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["COURSE_PRECISION_ONLY"] = "1"
    state = {
        "status": "running",
        "environment": environment,
        "stages": [],
        "started_asia_shanghai": datetime.datetime.now(
            datetime.timezone(datetime.timedelta(hours=8))
        ).isoformat(),
    }
    state_file = out / "deployment.json"

    def save():
        temporary = state_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(state_file)

    save()
    with (out / "deployment.log").open("w") as log:
        try:
            for name, command in stages:
                print(f"[{name}] {out / 'deployment.log'}", flush=True)
                entry = {"name": name, "command": [str(arg) for arg in command]}
                state["stages"].append(entry)
                save()
                result = subprocess.run(
                    command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT
                )
                entry["returncode"] = result.returncode
                save()
                if result.returncode:
                    raise RuntimeError(
                        f"Stage {name} failed ({result.returncode}); see {out / 'deployment.log'}"
                    )
            state["status"] = "complete"
        except (RuntimeError, OSError, KeyboardInterrupt) as error:
            state["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            state["error"] = str(error)
            raise
        finally:
            save()
    return state


def main():
    parser = argparse.ArgumentParser(
        prog="./reproduce.sh",
        description=__doc__,
        usage="%(prog)s [smoke|edge|paper|compare|full|all] [options]",
        epilog="Examples: ./reproduce.sh smoke  |  ./reproduce.sh paper --check  |  ./reproduce.sh all --offline --no-install",
    )
    parser.add_argument(
        "--python", help="Existing CUDA PyTorch interpreter; never replaced by this script"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Read-only environment check; no installs/downloads/experiments",
    )
    parser.add_argument(
        "--mode",
        choices=["full", "smoke", "edge", "paper", "compare", "all"],
        default="all",
        help="full: Qwen campaign; smoke: one layer; edge: Qwen calibration and "
        "budget probes; paper: OPT Table 3 comparison followed by local grouped AWQ; "
        "compare: high-memory OPT calibration controls (opt-in); "
        "all (default): edge, paper, full and a Qwen/OPT summary",
    )
    parser.add_argument(
        "--no-install",
        action="store_true",
        help="Use dependencies already available to the interpreter",
    )
    parser.add_argument(
        "--offline", action="store_true", help="Require existing assets and verify their SHA256"
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    out = (
        args.output_dir
        or ROOT / "results/reruns" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    ).absolute()
    try:
        python, info = select_interpreter(ROOT, args.python)
        stages = build_commands(python, ROOT, out, args.mode, args.no_install, args.offline)
        if args.check:
            print(
                json.dumps(
                    {
                        "python": str(python),
                        "environment": info,
                        "mode": args.mode,
                        "output_dir": str(out),
                        "planned_stages": [name for name, _ in stages],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        execute_commands(stages, ROOT, out, {"python": str(python), **info, "mode": args.mode})
        print("Completed:", out)
        if args.mode == "smoke":
            print(
                "Single-layer smoke verified. This does not rerun complete PPL or the three-seed campaign."
            )
        elif args.mode == "compare":
            print("OPT comparison:", out / "comparison.json")
        elif args.mode == "all":
            print("Summary:", out / "summary.json")
    except (RuntimeError, OSError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
