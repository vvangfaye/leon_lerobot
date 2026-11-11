"""Storage policy for native Cosmos checkpoints."""

import os
from pathlib import Path
from typing import Any

from cosmos_policy._src.imaginaire.utils.callback import Callback

from .checkpointing import prune_checkpoints
from .cosmos_checkpoint import retain_model_checkpoint


class WeightsOnlyCheckpoint(Callback):
    def on_save_checkpoint(self, model: Any, state_dict: dict) -> None:
        retain_model_checkpoint(state_dict)


class CheckpointRetention(Callback):
    def on_save_checkpoint_success(self, iteration: int = 0, elapsed_time: float = 0) -> None:
        if int(os.environ.get("RANK", "0")) != 0:
            return
        directory = Path(self.config.job.path_local) / "checkpoints"
        name = f"iter_{iteration:09d}"
        marker = directory / "latest_checkpoint.txt"
        if not marker.is_file() or marker.read_text().strip() != name:
            raise RuntimeError(
                "Checkpoint save did not publish the expected iteration; retaining all older files"
            )
        if not (directory / name / "model/.metadata").is_file():
            raise RuntimeError("Checkpoint model state is incomplete; retaining all older files")
        prune_checkpoints(directory, "cosmos", int(os.environ.get("NERO_CHECKPOINT_KEEP", "2")))
