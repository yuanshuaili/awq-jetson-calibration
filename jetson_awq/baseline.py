"""Expose the pinned upstream AWQ subset without requiring a system installation."""

from jetson_awq.runtime import setup_paths

# The original package uses absolute imports and expects the CUDA extension.
# Resolve the bundled snapshot and precision-only guard before importing it.
setup_paths()

from awq.quantize.auto_clip import auto_clip_layer  # noqa: E402
from awq.quantize.auto_scale import (  # noqa: E402
    auto_scale_block,
    scale_fc_fc,
    scale_ln_fcs,
)
from awq.quantize.qmodule import ScaledActivation  # noqa: E402
from awq.quantize.quantizer import pseudo_quantize_tensor  # noqa: E402
from awq.utils.module import get_op_by_name, get_op_name, set_op_by_name  # noqa: E402

__all__ = [
    "ScaledActivation",
    "auto_clip_layer",
    "auto_scale_block",
    "get_op_by_name",
    "get_op_name",
    "pseudo_quantize_tensor",
    "scale_fc_fc",
    "scale_ln_fcs",
    "set_op_by_name",
]
