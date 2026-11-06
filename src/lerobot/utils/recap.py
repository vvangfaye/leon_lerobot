"""Shared deployment contract for local advantage-conditioned PI05 training.

This contract describes the local RECAP-style variant, not a reproduction of
the original value architecture. Guidance scale one selects the positive
condition directly; higher scales require velocity-level CFG and are rejected.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RECAP_SCHEMA = "lerobot.pi05.recap.v1"
RECAP_METHOD = "recap_style_advantage_conditioned_flow_matching"
POSITIVE_PROMPT_PREFIX = "Advantage: positive. "


@dataclass(frozen=True)
class RecapPolicyMetadata:
    base_checkpoint: str
    guidance_scale: float = 1.0
    prompt_prefix: str = POSITIVE_PROMPT_PREFIX

    def __post_init__(self) -> None:
        if not isinstance(self.base_checkpoint, str) or not self.base_checkpoint.strip():
            raise ValueError("RECAP metadata requires the source checkpoint")
        if (
            type(self.guidance_scale) not in (int, float)
            or not math.isfinite(self.guidance_scale)
            or self.guidance_scale != 1.0
        ):
            raise ValueError("Local RECAP supports guidance_scale=1 only; velocity-level CFG is not enabled")
        if self.prompt_prefix != POSITIVE_PROMPT_PREFIX:
            raise ValueError("RECAP prompt prefix does not match the training/deployment contract")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "schema": RECAP_SCHEMA,
            "method": RECAP_METHOD,
            "scope": "positive_conditioned",
            "base_checkpoint": self.base_checkpoint,
            "guidance_scale": float(self.guidance_scale),
            "prompt_prefix": self.prompt_prefix,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> RecapPolicyMetadata:
        if not isinstance(value, dict):
            raise ValueError("RECAP metadata must be an object")
        expected = {
            "schema_version": 1,
            "schema": RECAP_SCHEMA,
            "method": RECAP_METHOD,
            "scope": "positive_conditioned",
        }
        if type(value.get("schema_version")) is not int or any(
            value.get(key) != expected_value for key, expected_value in expected.items()
        ):
            raise ValueError("Unsupported RECAP checkpoint metadata")
        required = ("base_checkpoint", "guidance_scale", "prompt_prefix")
        if any(key not in value for key in required):
            raise ValueError("Incomplete RECAP checkpoint metadata")
        return cls(**{key: value[key] for key in required})


def load_recap_metadata(checkpoint: str | Path) -> RecapPolicyMetadata | None:
    path = Path(checkpoint) / "recap_policy.json"
    if not path.exists():
        return None
    return RecapPolicyMetadata.from_dict(json.loads(path.read_text()))


def condition_recap_task(task: str, metadata: RecapPolicyMetadata | None) -> str:
    if not isinstance(task, str) or not task.strip():
        raise ValueError("Task must be a nonempty string")
    if metadata is None:
        return task
    if task.startswith(metadata.prompt_prefix):
        raise ValueError("Task already contains the RECAP condition; supply the original task text")
    return metadata.prompt_prefix + task
