"""Quartz Python package (lazy imports keep stdlib-only CLI usable without PyTorch)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, str] = {
    "BlockCompressor": "quartz.attention",
    "QuartzGlobalAttention": "quartz.attention",
    "extract_rotated_prope": "quartz.attention",
    "extract_unrotated_prope": "quartz.attention",
    "BlockMeta": "quartz.blocks",
    "Modality": "quartz.blocks",
    "build_typed_blocks": "quartz.blocks",
    "TwoStageJointSchemaHead": "quartz.head",
    "HybridLoopState": "quartz.looped_core",
    "QuartzLoopedCore": "quartz.looped_core",
    "QuartzMTPDrafter": "quartz.mtp",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is not None:
        mod = import_module(mod_name)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
