"""Benchmark four bounded XR-1 settings, then continue the fastest verified setting."""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from comparison.dataset import write_json
from comparison.xr_performance import PRESETS

ROOT = Path("/mnt/afs/260010165/leon_lerobot/outputs/model_comparison")
TUNING = ROOT / "speed_tuning_20261111"


def validate_measurement(directory: Path, expected_step: int, run_id: str, effective_batch: int = 8) -> dict:
    reports = [json.loads((directory / f"throughput_rank_{rank}.json").read_text()) for rank in range(4)]
    audits = [json.loads((directory / f"resume_rank_{rank}.json").read_text()) for rank in range(4)]
    for rank, (report, audit) in enumerate(zip(reports, audits, strict=True)):
        if (
            report["rank"] != rank
            or report["world_size"] != 4
            or report["run_id"] != run_id
            or report["started_from_step"] != expected_step
            or report["measured_updates"] != 60
            or report["optimizer_step"] != expected_step + 80
            or audit["optimizer_state_steps"] != [expected_step]
            or audit["scheduler_steps"] != [expected_step]
            or audit["effective_batch"] != effective_batch
            or not math.isfinite(report["loss"])
            or not math.isfinite(report["seconds_per_update"])
            or report["seconds_per_update"] <= 0
        ):
            raise ValueError("Benchmark did not preserve and advance all four training states")
    return {
        "seconds_per_update": max(report["seconds_per_update"] for report in reports),
        "max_memory_reserved": max(report["max_memory_reserved"] for report in reports),
        "parameters": reports[0]["parameters"],
        "ranks": reports,
    }


def choose_preset(results: dict[str, dict]) -> str:
    baseline = results.get("baseline")
    if baseline is None or baseline.get("state") != "passed":
        raise ValueError("A validated baseline is required")
    eligible = {
        name: result
        for name, result in results.items()
        if result.get("state") == "passed"
        and result["parameters"] == baseline["parameters"]
        and result["max_memory_reserved"] < 75 * 2**30
    }
    fastest = min(eligible, key=lambda name: eligible[name]["seconds_per_update"])
    if eligible[fastest]["seconds_per_update"] > 0.95 * baseline["seconds_per_update"]:
        return "baseline"
    return fastest


def main() -> None:
    import torch

    TUNING.mkdir(parents=True, exist_ok=True)
    checkpoint = TUNING / "starting.ckpt"
    record = json.loads((TUNING / "starting_checkpoint.json").read_text())
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    step = int(state["global_step"])
    if step != record["step"]:
        raise ValueError("Pinned checkpoint changed")
    del state
    staging_root = (
        "/dev/shm" if shutil.disk_usage("/dev/shm").free > checkpoint.stat().st_size * 1.5 else "/tmp"
    )
    staging = Path(tempfile.mkdtemp(prefix="nero-xr-speed-", dir=staging_root))
    cached_checkpoint = staging / checkpoint.name
    shutil.copyfile(checkpoint, cached_checkpoint)
    variables = dict(
        os.environ,
        NERO_REPOSITORY_ROOT=str(ROOT.parents[1]),
        HF_HOME=str(ROOT / "hf-cache"),
        HF_HUB_CACHE=str(ROOT / "hf-cache/hub"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        MPLCONFIGDIR=str(ROOT / "matplotlib-cache"),
        SETUPTOOLS_USE_DISTUTILS="local",
        CUDA_CACHE_DISABLE="0",
        CUDA_CACHE_PATH=str(staging / "cuda-cache"),
        PYTORCH_KERNEL_CACHE_PATH=str(staging / "kernel-cache"),
        PYTHONUNBUFFERED="1",
        NERO_XR_BENCHMARK="1",
    )
    for name in ("CUDA_CACHE_PATH", "PYTORCH_KERNEL_CACHE_PATH"):
        Path(variables[name]).mkdir()
    results: dict[str, dict] = {}
    status = {"state": "benchmarking", "checkpoint_step": step, "results": results}
    for preset in ("baseline", "batch2", "no_ffn", "fast"):
        tuning = PRESETS[preset]
        output = TUNING / preset
        if output.exists():
            raise ValueError("Benchmark output already exists; use a new attempt directory")
        output.mkdir()
        run_id = uuid4().hex
        env = dict(variables, NERO_XR_PRESET=preset, NERO_RUN_ID=run_id)
        command = [
            sys.executable,
            str(ROOT / "source_snapshot/run.py"),
            "train",
            "--model",
            "xiaomi",
            "--root",
            str(ROOT),
            "--bundle",
            str(ROOT / "data"),
            "--checkpoint",
            str(cached_checkpoint),
            "--resume",
            str(cached_checkpoint),
            "--output",
            str(output),
            "--steps",
            "100000",
            "--gpus",
            "4",
            "--batch",
            str(tuning.batch),
            "--grad-accumulation",
            str(tuning.accumulation),
        ]
        status.update(preset=preset, updated_at=time.time())
        write_json(TUNING / "optimization_status.json", status)
        with (output / "driver.log").open("ab", buffering=0) as log:
            try:
                process = subprocess.Popen(
                    command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
                try:
                    returncode = process.wait(timeout=1800)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    raise
                if returncode:
                    raise RuntimeError(f"Benchmark process exited {returncode}")
                results[preset] = {"state": "passed", **validate_measurement(output, step, run_id)}
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                results[preset] = {"state": "failed", "error": str(error)}
        status.update(updated_at=time.time())
        write_json(TUNING / "optimization_status.json", status)
        if preset == "baseline" and results[preset]["state"] != "passed":
            raise RuntimeError("Baseline benchmark failed; inspect logs before retrying")
    chosen = choose_preset(results)
    status.update(state="training", chosen_preset=chosen, updated_at=time.time())
    write_json(TUNING / "optimization_status.json", status)
    os.environ.update(variables, NERO_XR_PRESET=chosen)
    os.environ.pop("NERO_XR_BENCHMARK", None)
    os.environ["NERO_RESUME_CHECKPOINT"] = str(checkpoint)
    os.execv(sys.executable, [sys.executable, "-u", str(ROOT / "source_snapshot/train_sco_xiaomi.py")])


if __name__ == "__main__":
    main()
