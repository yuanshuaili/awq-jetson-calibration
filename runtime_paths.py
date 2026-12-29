"""Resolve the submitted local baseline without depending on the parent workspace."""
import importlib.util
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parent


def setup_paths():
    baseline = ROOT / "third_party/llm-awq-local"
    if not (baseline / "awq/quantize/auto_scale.py").exists():
        raise ImportError("Missing bundled baseline: third_party/llm-awq-local")
    sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / ".deps"), str(baseline)]
    # Upstream qmodule imports packed CUDA kernels eagerly even when only the
    # pure-PyTorch quantizer/ScaledActivation is used. Do not modify its snapshot.
    force_precision = os.environ.get("COURSE_PRECISION_ONLY") == "1"
    missing = ("awq_inference_engine" not in sys.modules
               and importlib.util.find_spec("awq_inference_engine") is None)
    if force_precision or missing:
        if "awq_inference_engine" not in sys.modules:
            fallback = types.ModuleType("awq_inference_engine")
            fallback.__file__ = "<course precision-only guard>"
            fallback.__spec__ = None
            def unavailable(name):
                if name.startswith("__"):
                    raise AttributeError(name)
                raise RuntimeError(
                    "Packed INT4 kernels are unavailable in precision-only mode. "
                    "See the upstream llm-awq repository for TinyChat inference kernels."
                )
            fallback.__getattr__ = unavailable
            sys.modules["awq_inference_engine"] = fallback
    return baseline
