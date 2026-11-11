"""Cosmos callbacks used only by the sequential SCO training queue."""

import os
from pathlib import Path
from typing import Any

from cosmos_policy._src.imaginaire.utils.callback import Callback
from cosmos_policy._src.predict2.checkpointer.dcp import DistributedCheckpointer

from .remaining_perf import UpdateMonitor


class NativeProgress(Callback):
    def on_train_start(self, model: Any, iteration: int = 0) -> None:
        self.timer = UpdateMonitor(
            "cosmos", Path(os.environ["NERO_OUTPUT"]), int(os.environ["NERO_BATCH"]), iteration
        )

    def on_training_step_end(
        self, model: Any, data_batch: Any, output_batch: Any, loss: Any, iteration: int = 0
    ) -> None:
        self.timer.update(iteration, model.parameters(), loss)


class BenchmarkCheckpointer(DistributedCheckpointer):
    def __init__(
        self, config_checkpoint: Any, config_job: Any, callbacks: Any = None, disable_async: bool = True
    ):
        super().__init__(config_checkpoint, config_job, callbacks, disable_async=True)

    def save(self, model: Any, optimizer: Any, scheduler: Any, grad_scaler: Any, iteration: int) -> None:
        # These fresh-weight timing trials intentionally do not become resume points.
        pass
