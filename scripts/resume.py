"""Resume only the final OPT evaluation after an interrupted paper run."""

import argparse
import json
import sys
from pathlib import Path

from scripts.reproduce import ROOT, build_commands, execute_commands, probe_interpreter


def resume(out):
    old = json.loads((out / "deployment.json").read_text())
    if (out / "opt_grouped.json").exists() or (out / "evaluation_resume").exists():
        raise RuntimeError("Refusing to overwrite a previous evaluation or continuation")
    required = {"opt_fp16", "opt_rtn", "opt_official", "pile_inputs", "opt_calibration"}
    succeeded = {step["name"] for step in old["stages"] if step.get("returncode") == 0}
    if not required <= succeeded or not (out / "opt_layers/manifest.json").is_file():
        raise RuntimeError("Expected a completed calibration and all three reference tests")
    python = Path(sys.executable)
    commands = build_commands(python, ROOT, out, "paper", True, True)
    final = [stage for stage in commands if stage[0] in ("opt_grouped", "output_checks")]
    if len(final) != 2:
        raise RuntimeError("Missing evaluation or validation stage")
    execute_commands(final, ROOT, out / "evaluation_resume", probe_interpreter(python, ROOT))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    resume(p.parse_args().directory.absolute())
