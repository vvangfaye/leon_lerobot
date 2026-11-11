"""Track a fixed sample budget and its original learning-rate schedule."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SampleBudget:
    anchor_step: int
    anchor_samples: int
    effective_batch: int
    total_samples: int = 800000
    original_effective_batch: int = 8

    @property
    def target_step(self) -> int:
        return self.anchor_step + math.ceil((self.total_samples - self.anchor_samples) / self.effective_batch)

    @property
    def original_target_steps(self) -> int:
        return math.ceil(self.total_samples / self.original_effective_batch)

    def samples_at(self, step: int) -> int:
        return self.anchor_samples + (step - self.anchor_step) * self.effective_batch

    def schedule_step(self, step: int) -> float:
        return self.samples_at(step) / self.original_effective_batch

    def metadata(self) -> dict:
        return asdict(self)


def resumed_budget(step: int, effective_batch: int, saved: dict | None = None) -> SampleBudget:
    prior = SampleBudget(**saved) if saved else None
    return SampleBudget(
        anchor_step=step,
        anchor_samples=prior.samples_at(step) if prior else step * 8,
        effective_batch=effective_batch,
        total_samples=prior.total_samples if prior else 800000,
        original_effective_batch=prior.original_effective_batch if prior else 8,
    )


def active_budget() -> SampleBudget | None:
    value = os.environ.get("NERO_XR_SAMPLE_BUDGET")
    return SampleBudget(**json.loads(value)) if value else None
