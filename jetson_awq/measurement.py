"""Shared cleanup controls and input fingerprints for paired experiments."""

import gc
import hashlib
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

MODES = ("original_full_call", "matched_no_internal_cleanup")


@contextmanager
def cleanup_policy(mode):
    """Scope patches to one call, restoring originals even if the call fails.

    Mutable counters distinguish suppressed calls from calls that do not exist
    in an implementation. Context creation and restoration are outside timing.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown cleanup policy: {mode}")
    counts = {"gc_collect_suppressed": 0, "cuda_empty_cache_suppressed": 0}
    if mode == "original_full_call":
        yield counts
        return

    def no_gc(*args, **kwargs):
        counts["gc_collect_suppressed"] += 1
        return 0

    def no_empty(*args, **kwargs):
        counts["cuda_empty_cache_suppressed"] += 1

    with ExitStack() as stack:
        stack.enter_context(patch.object(gc, "collect", no_gc))
        stack.enter_context(patch.object(torch.cuda, "empty_cache", no_empty))
        yield counts


def hash_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tensor_sha256(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
