"""Explicit, reversible XR-1 throughput presets with the same effective batch."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class XRPerformance:
    batch: int = 1
    accumulation: int = 2
    ffn_checkpointing: bool = True
    vision_checkpointing: bool = True
    compile_dit: bool = False
    bucket_views: bool = False

    def metadata(self) -> dict:
        return asdict(self)


PRESETS = {
    "baseline": XRPerformance(),
    "batch2": XRPerformance(batch=2, accumulation=1),
    "no_ffn": XRPerformance(batch=2, accumulation=1, ffn_checkpointing=False),
    "fast": XRPerformance(
        batch=2, accumulation=1, ffn_checkpointing=False, vision_checkpointing=False, bucket_views=True
    ),
    "capacity4": XRPerformance(
        batch=4, accumulation=1, ffn_checkpointing=False, vision_checkpointing=False, bucket_views=True
    ),
    "capacity8": XRPerformance(
        batch=8, accumulation=1, ffn_checkpointing=False, vision_checkpointing=False, bucket_views=True
    ),
    "capacity8_checkpoint": XRPerformance(batch=8, accumulation=1, bucket_views=True),
    "compiled": XRPerformance(
        batch=2,
        accumulation=1,
        ffn_checkpointing=False,
        vision_checkpointing=False,
        compile_dit=True,
        bucket_views=True,
    ),
}


def selected_performance() -> tuple[str, XRPerformance] | None:
    name = os.environ.get("NERO_XR_PRESET")
    if name is None:
        return None
    if name not in PRESETS:
        raise ValueError(f"Unknown XR performance preset: {name}")
    return name, PRESETS[name]
