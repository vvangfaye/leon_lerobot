"""Shared positive-advantage prompt conditioning for the local RECAP variant."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from lerobot.utils.recap import RecapPolicyMetadata, condition_recap_task


def training_tasks(
    tasks: Sequence[str],
    positive: Sequence[bool],
    metadata: RecapPolicyMetadata,
    *,
    dropout: float,
    rng: np.random.Generator,
) -> tuple[list[str], np.ndarray]:
    """Condition high-advantage samples; retain an unconditional training branch.

    Low-advantage samples are never given the positive condition. This is
    positive-only classifier-free training, rather than advantage-weighted BC.
    The first release deploys the positive branch at guidance scale one only.
    """
    if not 0 <= dropout < 1:
        raise ValueError("Positive-condition dropout must be in [0, 1)")
    labels = np.asarray(positive)
    if labels.dtype != np.bool_ or labels.shape != (len(tasks),):
        raise ValueError("Expected one boolean advantage label per task")
    retained = labels & (rng.random(len(tasks)) >= dropout)
    result = []
    for task, conditioned in zip(tasks, retained, strict=True):
        if not isinstance(task, str) or not task.strip():
            raise ValueError("Every training sample needs a nonempty task")
        if task.startswith(metadata.prompt_prefix):
            raise ValueError("Training tasks must not already contain the RECAP condition")
        result.append(condition_recap_task(task, metadata) if conditioned else task)
    return result, retained
