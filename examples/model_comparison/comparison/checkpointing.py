"""Atomic native checkpoint writes and bounded local retention."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

PATTERNS = {
    "xiaomi": re.compile(r"step-(\d+)\.ckpt"),
    "g05": re.compile(r"step_(\d+)\.pt"),
    "cosmos": re.compile(r"iter_(\d+)"),
}


def adapt_xiaomi_data_resume(checkpoint: dict, topology: dict, *, force: bool = False) -> bool:
    """Restart data order after a topology change without resetting learned state."""
    previous = checkpoint.get("nero_training_topology")
    if not force and (previous is None or previous == topology):
        return False
    fit = checkpoint.get("loops", {}).get("fit_loop", {})
    fit.get("state_dict", {}).pop("combined_loader", None)
    progress = fit.get("epoch_loop.batch_progress", {})
    if "current" in progress:
        progress["current"] = dict.fromkeys(progress["current"], 0)
        progress["is_last_batch"] = False
    # The old checkpoint saved its log cursor just before incrementing it. A
    # fresh data iterator starts at an epoch boundary, so account for that here.
    fit.setdefault("epoch_loop.state_dict", {})["_batches_that_stepped"] = int(checkpoint["global_step"])
    checkpoint["nero_data_order_restart"] = {
        "at_optimizer_step": int(checkpoint["global_step"]),
        "previous_topology": previous,
        "current_topology": topology,
    }
    return True


def atomic_checkpoint_link(target: Path, link: Path) -> None:
    temporary = link.with_name(f".{link.name}.{uuid4().hex}.tmp")
    try:
        temporary.symlink_to(os.path.relpath(target, link.parent))
        temporary.replace(link)
    finally:
        temporary.unlink(missing_ok=True)


def prune_checkpoints(directory: Path, model: str, keep: int) -> list[Path]:
    """Remove older numbered checkpoints only; ignore links and unrelated files."""
    if keep < 1:
        raise ValueError("At least one checkpoint must be retained")
    if directory.is_symlink():
        raise ValueError("Checkpoint directory must not be a symbolic link")
    numbered = []
    for path in directory.iterdir():
        match = PATTERNS[model].fullmatch(path.name)
        if match and not path.is_symlink():
            numbered.append((int(match[1]), path))
    removed = []
    for _, path in sorted(numbered)[:-keep]:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        removed.append(path)
    return removed


class G05CheckpointWriter:
    """Keep the final optimizer state and native metadata, and publish writes atomically."""

    def __init__(self, save: Callable[..., Path], *, keep: int, weights_only: bool):
        self.save = save
        self.keep = keep
        self.weights_only = weights_only
        self.optimizer: Any = None
        self.scheduler: Any = None
        self.last_step: int | None = None
        self.last_path: Path | None = None

    def __call__(self, output_dir: str | Path, **state: Any) -> Path:
        step = int(state["step"])
        final_call = state.get("optimizer") is None
        # The native loop saves the final step twice, then drops its optimizer
        # and increments epoch on the second call. Keep the complete first save.
        if final_call and step == self.last_step and self.last_path is not None:
            return self.last_path
        if state.get("optimizer") is not None:
            self.optimizer = state["optimizer"]
            self.scheduler = state["scheduler"]
        if self.weights_only:
            state.update(optimizer=None, scheduler=None)
        else:
            if self.optimizer is None or self.scheduler is None:
                raise ValueError("No optimizer state is available for a resumable checkpoint")
            state.update(optimizer=self.optimizer, scheduler=self.scheduler)
        if final_call:
            # NERO uses action-only batches; restore the pre-increment epoch
            # and next action-batch cursor if the final step is between saves.
            state["epoch"] = max(0, int(state["epoch"]) - 1)
            state["action_batch_idx"] = state["batch_idx"]
        output = Path(output_dir)
        (output / "checkpoints").mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=".checkpoint-", dir=output))
        try:
            saved = Path(self.save(temporary, **state))
            target = output / "checkpoints" / f"step_{step}.pt"
            if saved.parent != temporary / "checkpoints" or not saved.is_file():
                raise ValueError("Native saver returned an unexpected checkpoint path")
            saved.replace(target)
            atomic_checkpoint_link(target, output / "last.pt")
            self.last_step, self.last_path = step, target
            prune_checkpoints(output / "checkpoints", "g05", self.keep)
            return target
        finally:
            shutil.rmtree(temporary)


def resolve_cosmos_resume(path: Path) -> Path:
    for marker in (path / "checkpoints/latest_checkpoint.txt", path / "latest_checkpoint.txt"):
        if marker.is_file():
            name = marker.read_text().strip()
            if not PATTERNS["cosmos"].fullmatch(name):
                raise ValueError("Invalid Cosmos checkpoint marker")
            path = marker.parent / name
            break
    if not all((path / key / ".metadata").is_file() for key in ("model", "optim", "scheduler", "trainer")):
        raise ValueError("Cosmos resume needs model, optimizer, scheduler and trainer DCP state")
    return path


def resume_step(model: str, path: Path) -> int:
    if model == "cosmos":
        return int(resolve_cosmos_resume(path).name.removeprefix("iter_"))
    import torch

    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if model == "xiaomi":
        if not state.get("optimizer_states") or "lr_schedulers" not in state:
            raise ValueError("Xiaomi resume needs a checkpoint saved with optimizer and scheduler state")
        return int(state["global_step"])
    if state.get("optimizer_state_dict") is None or state.get("scheduler_state_dict") is None:
        raise ValueError("G0.5 resume needs a checkpoint saved with optimizer and scheduler state")
    return int(state["step"])


def preserve_quantized_optimizer_state(optimizer: Any) -> int:
    """Validate moments without discarding the differently shaped 8-bit metadata."""
    import torch

    moment_keys = {"state1", "state2", "exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer"}
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            state = optimizer.state.get(parameter, {})
            for name in moment_keys & state.keys():
                value = state[name]
                if not isinstance(value, torch.Tensor):
                    continue
                if value.shape != parameter.shape:
                    raise ValueError(f"Optimizer moment {name} shape does not match its parameter")
                if value.is_floating_point() and value.dtype != parameter.dtype:
                    state[name] = value.to(dtype=parameter.dtype)
    # qmap/absmax and scalar step buffers intentionally have different shapes.
    # bitsandbytes.load_state_dict already restores those buffers on the device.
    return 0
