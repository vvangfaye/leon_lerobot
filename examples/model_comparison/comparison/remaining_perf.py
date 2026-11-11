"""Measure real optimizer updates for the native G0.5 and Cosmos workers."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any

from .dataset import write_json


class UpdateMonitor:
    def __init__(self, model: str, output: Path, batch: int, start_step: int = 0):
        self.model, self.output, self.batch = model, output, batch
        self.start_step = start_step
        self.step = start_step
        self.started = 0.0
        self.benchmark = os.environ.get("NERO_SCO_BENCHMARK") == "1"
        self.last_norm: Any = None

    def update(self, step: int, parameters: Any, loss: Any = None) -> None:
        import torch

        self.step = step
        updates = step - self.start_step
        if updates == 20:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self.started = time.monotonic()
        if updates < 20 or (updates - 20) % 60 or updates == 20:
            return
        torch.cuda.synchronize()
        elapsed = time.monotonic() - self.started
        parameters = list(parameters)
        metric = float(loss.detach()) if loss is not None else float(self.last_norm)
        if not math.isfinite(metric):
            raise ValueError("Non-finite native training loss or gradient norm")
        world = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        report = {
            "model": self.model,
            "rank": rank,
            "world_size": world,
            "batch_per_gpu": self.batch,
            "effective_batch": self.batch * world,
            "optimizer_step": step,
            "start_step": self.start_step,
            "measured_updates": updates - 20,
            "seconds_per_update": elapsed / (updates - 20),
            "samples_per_second": self.batch * world * (updates - 20) / elapsed,
            "max_memory_reserved": torch.cuda.max_memory_reserved(),
            "max_memory_allocated": torch.cuda.max_memory_allocated(),
            "trainable_parameters": sum(p.numel() for p in parameters if p.requires_grad),
            "loss" if loss is not None else "gradient_norm": metric,
            "updated_at": time.time(),
        }
        target = self.output / f"rank_progress_{rank}.json"
        temporary = target.with_suffix(".tmp")
        write_json(temporary, report)
        temporary.replace(target)


class G05Monitor:
    def __init__(self, output: Path, batch: int, start_step: int = 0):
        self.timer = UpdateMonitor("g05", output, batch, start_step)

    def __enter__(self) -> G05Monitor:
        import bitsandbytes as bnb
        import torch

        self.optimizer_type = bnb.optim.AdamW8bit
        self.original_step = self.optimizer_type.step
        self.original_clip = torch.nn.utils.clip_grad_norm_

        def clip(*args: Any, **kwargs: Any):
            result = self.original_clip(*args, **kwargs)
            self.timer.last_norm = result
            return result

        def step(optimizer: Any, *args: Any, **kwargs: Any):
            result = self.original_step(optimizer, *args, **kwargs)
            parameters = [p for group in optimizer.param_groups for p in group["params"]]
            self.timer.update(self.timer.step + 1, parameters)
            return result

        torch.nn.utils.clip_grad_norm_ = clip
        self.optimizer_type.step = step
        return self

    def __exit__(self, *args: Any) -> None:
        import torch

        torch.nn.utils.clip_grad_norm_ = self.original_clip
        self.optimizer_type.step = self.original_step


def benchmark_g05_saver(output: Path, **state: Any) -> Path:
    """The isolated benchmark discards weights; production keeps native full saves."""
    return Path(output) / f"benchmark_step_{state['step']}"
