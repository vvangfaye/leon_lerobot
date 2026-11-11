"""Lightning integration for bounded checkpoints, including checkpoints used to resume."""

import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

from lightning.pytorch.callbacks import Callback, ModelCheckpoint

from .checkpointing import adapt_xiaomi_data_resume, prune_checkpoints
from .dataset import write_json
from .xr_budget import active_budget
from .xr_performance import XRPerformance


def training_topology(trainer: Any) -> dict[str, int]:
    return {
        "world_size": int(trainer.world_size),
        "batch_per_gpu": int(trainer.datamodule.batch_size),
        "gradient_accumulation": int(trainer.accumulate_grad_batches),
    }


class ResumeStateAudit(Callback):
    """Check restored optimizer state and report progress from every DDP rank."""

    def __init__(self, directory: Path, expected_step: int, *, restart_data_order: bool = False) -> None:
        super().__init__()
        self.directory = directory
        self.expected_step = expected_step
        self.report: dict[str, Any] = {}
        self.last_reported_step = expected_step
        self.restart_data_order = restart_data_order
        self.data_order_restarted = False

    def on_load_checkpoint(self, trainer: Any, pl_module: Any, checkpoint: dict) -> None:
        self.data_order_restarted = adapt_xiaomi_data_resume(
            checkpoint,
            training_topology(trainer),
            force=self.restart_data_order and "nero_training_topology" not in checkpoint,
        )

    def publish(self, rank: int) -> None:
        path = self.directory / f"resume_rank_{rank}.json"
        temporary = path.with_suffix(".tmp")
        write_json(temporary, self.report)
        temporary.replace(path)

    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        steps = {
            int(state["step"])
            for optimizer in trainer.optimizers
            for state in optimizer.state.values()
            if "step" in state
        }
        schedulers = [int(config.scheduler.last_epoch) for config in trainer.lr_scheduler_configs]
        if trainer.global_step != self.expected_step or steps != {self.expected_step}:
            raise ValueError("Restored optimizer state does not match the requested checkpoint step")
        if not schedulers or any(step != self.expected_step for step in schedulers):
            raise ValueError("Restored scheduler does not match the requested checkpoint step")
        self.report = {
            "rank": trainer.global_rank,
            "run_id": os.environ.get("NERO_RUN_ID"),
            "updated_at": time.time(),
            "world_size": trainer.world_size,
            "device": str(pl_module.device),
            "resume_step": self.expected_step,
            "optimizer_state_steps": sorted(steps),
            "scheduler_steps": schedulers,
            "learning_rates": [group["lr"] for opt in trainer.optimizers for group in opt.param_groups],
            "effective_batch": trainer.datamodule.batch_size
            * trainer.world_size
            * trainer.accumulate_grad_batches,
            "optimizer_step": trainer.global_step,
            "data_order_restarted": self.data_order_restarted,
        }
        self.publish(trainer.global_rank)

    def on_train_batch_end(
        self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        step = trainer.global_step
        if step < self.last_reported_step + 10 or not isinstance(outputs, dict) or "loss" not in outputs:
            return
        loss = float(outputs["loss"].detach())
        if not math.isfinite(loss):
            raise ValueError("Resumed training produced a non-finite loss")
        self.report.update(optimizer_step=step, loss=loss, updated_at=time.time())
        self.publish(trainer.global_rank)
        self.last_reported_step = step


class RetainingModelCheckpoint(ModelCheckpoint):
    def on_save_checkpoint(self, trainer: Any, pl_module: Any, checkpoint: dict) -> None:
        super().on_save_checkpoint(trainer, pl_module, checkpoint)
        checkpoint["nero_training_topology"] = training_topology(trainer)
        budget = active_budget()
        if budget is not None:
            checkpoint["nero_sample_budget"] = budget.metadata()

    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        super().on_train_start(trainer, pl_module)
        self._starting_step = trainer.global_step

    def on_train_batch_end(
        self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        if trainer.global_step <= getattr(self, "_starting_step", 0):
            return
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        if trainer.is_global_zero and self.dirpath is not None:
            directory = Path(self.dirpath)
            if (directory / f"step-{trainer.global_step:09d}.ckpt").is_file():
                # Lightning deliberately keeps the original resume file. It is
                # safe to retire that file after a newer complete save here.
                prune_checkpoints(directory, "xiaomi", self.save_top_k)


class XRThroughput(Callback):
    """Measure optimizer updates after warmup; optionally end a bounded benchmark."""

    def __init__(self, directory: Path, name: str, tuning: XRPerformance, *, benchmark: bool = False):
        super().__init__()
        self.directory = directory
        self.name = name
        self.tuning = tuning
        self.benchmark = benchmark
        self.warmup = 20
        self.measure = 60
        self.start_step = 0
        self.measure_start = 0.0
        self.last_time = 0.0
        self.last_step = 0
        self.intervals: list[float] = []
        self.input_wait: list[float] = []
        self.last_batch_end: float | None = None

    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        import torch

        self.start_step = trainer.global_step
        self.last_step = trainer.global_step
        budget = active_budget()
        if budget is not None:
            for config in trainer.lr_scheduler_configs:
                scheduler = config.scheduler
                scheduler.lr_lambdas = [
                    (lambda step, original=fn: original(budget.schedule_step(step)))
                    for fn in scheduler.lr_lambdas
                ]
        if not self.tuning.vision_checkpointing:
            pl_module.model.vlm.model.visual.gradient_checkpointing_disable()
        if self.tuning.compile_dit:
            # Compile only the callable: keep state_dict keys identical for resume.
            pl_module.model.dit.forward = torch.compile(pl_module.model.dit.forward, dynamic=False)
        self.parameters = {
            "total": sum(p.numel() for p in pl_module.parameters()),
            "trainable": sum(p.numel() for p in pl_module.parameters() if p.requires_grad),
        }

    def on_train_batch_start(self, trainer: Any, pl_module: Any, batch: Any, batch_idx: int) -> None:
        # The upstream packed collator may otherwise silently omit a long sample.
        if int(batch["state"].shape[0]) != self.tuning.batch:
            raise ValueError("Packed collation dropped a sample; effective batch would change")
        if self.last_batch_end is not None and self.measure_start:
            self.input_wait.append(time.monotonic() - self.last_batch_end)

    def on_train_batch_end(
        self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        import torch

        self.last_batch_end = time.monotonic()
        step = trainer.global_step
        if step == self.last_step:
            return
        self.last_step = step
        updates = step - self.start_step
        if updates == self.warmup:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self.measure_start = self.last_time = time.monotonic()
            return
        if updates <= self.warmup:
            return
        now = time.monotonic()
        self.intervals.append(now - self.last_time)
        self.last_time = now
        measured = updates - self.warmup
        if measured % self.measure:
            return
        torch.cuda.synchronize()
        elapsed = time.monotonic() - self.measure_start
        loss = float(outputs["loss"].detach())
        if not math.isfinite(loss):
            raise ValueError("Throughput measurement produced a non-finite loss")
        report = {
            "preset": self.name,
            "options": self.tuning.metadata(),
            "rank": trainer.global_rank,
            "world_size": trainer.world_size,
            "run_id": os.environ.get("NERO_RUN_ID"),
            "started_from_step": self.start_step,
            "optimizer_step": step,
            "measured_updates": measured,
            "elapsed_seconds": elapsed,
            "seconds_per_update": elapsed / measured,
            "median_update_seconds": statistics.median(self.intervals),
            "input_wait_seconds": sum(self.input_wait),
            "max_memory_allocated": torch.cuda.max_memory_allocated(),
            "max_memory_reserved": torch.cuda.max_memory_reserved(),
            "parameters": self.parameters,
            "loss": loss,
            "updated_at": time.time(),
        }
        write_json(self.directory / f"throughput_rank_{trainer.global_rank}.json", report)
        if self.benchmark:
            trainer.should_stop = True
