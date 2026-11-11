"""Run and report the migrated four-GPU Xiaomi training job on persistent AFS."""

from __future__ import annotations

import csv
import gc
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from comparison.xr_budget import resumed_budget
from comparison.xr_performance import PRESETS, selected_performance

ROOT = Path("/mnt/afs/260010165/leon_lerobot/outputs/model_comparison")
RUN = Path(os.environ.get("NERO_SCO_RUN", ROOT / "runs/xiaomi_sco_effective8_100k"))
STATUS = RUN / "runtime_status.json"


def write_status(data: dict) -> None:
    temporary = STATUS.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(STATUS)


def latest_metric() -> dict:
    candidates = sorted(
        (RUN / "metrics").glob("version_*/metrics.csv"),
        key=lambda path: int(path.parent.name.removeprefix("version_")),
    )
    if not candidates:
        return {}
    with candidates[-1].open("rb") as stream:
        header = stream.readline()
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        stream.seek(max(len(header), size - 32768))
        tail = stream.read()
    lines = tail.splitlines()
    # A seek into the middle of a row is safe to discard; keep the next complete row.
    if size - 32768 > len(header):
        lines = lines[1:]
    latest = {}
    for row in csv.DictReader(io.StringIO((header + b"\n".join(lines)).decode())):
        if row.get("train/loss") and row.get("step"):
            try:
                latest = {"optimizer_step": int(float(row["step"])) + 1, "loss": float(row["train/loss"])}
            except ValueError:
                # The CSV writer may still be flushing the final row.
                continue
    return latest


def rank_audit(resume_step: int, run_id: str | None = None, effective_batch: int = 8) -> dict:
    reports = []
    for rank in range(4):
        path = RUN / f"resume_rank_{rank}.json"
        if not path.is_file():
            return {"all_resume_verified": False}
        report = json.loads(path.read_text())
        if run_id is not None and report.get("run_id") != run_id:
            return {"all_resume_verified": False}
        if (
            report.get("rank") != rank
            or report.get("world_size") != 4
            or report.get("resume_step") != resume_step
            or report.get("optimizer_state_steps") != [resume_step]
            or report.get("scheduler_steps") != [resume_step]
            or report.get("effective_batch") != effective_batch
        ):
            raise ValueError("A rank did not restore the requested training state")
        reports.append(report)
    return {
        "all_resume_verified": True,
        "audited_optimizer_step": min(report["optimizer_step"] for report in reports),
        "rank_reports": reports,
    }


def main() -> None:
    import torch

    RUN.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(
        os.environ.get("NERO_RESUME_CHECKPOINT", ROOT / "imported_checkpoint/step-000007000.ckpt")
    )
    if (RUN / "last.ckpt").is_file():
        checkpoint = (RUN / "last.ckpt").resolve()
    count = torch.cuda.device_count()
    if count != 4:
        raise RuntimeError(f"Expected exactly four allocated GPUs, found {count}")
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    step = int(state["global_step"])
    optimizer_steps = {int(s["step"]) for s in state["optimizer_states"][0]["state"].values() if "step" in s}
    if optimizer_steps != {step} or not state["lr_schedulers"]:
        raise ValueError("Checkpoint optimizer and scheduler do not match its global step")
    preset, tuning = selected_performance() or ("baseline", PRESETS["baseline"])
    budget = None
    request = ROOT / "speed_tuning_20261111/capacity_request.json"
    if state.get("nero_sample_budget") or (
        request.is_file() and json.loads(request.read_text()).get("budget_mode") == "samples"
    ):
        budget = resumed_budget(step, 4 * tuning.batch * tuning.accumulation, state.get("nero_sample_budget"))
        os.environ["NERO_XR_SAMPLE_BUDGET"] = json.dumps(budget.metadata())
    del state
    gc.collect()
    target_step = budget.target_step if budget else 100000
    status = {
        "state": "starting",
        "run_id": uuid4().hex,
        "resumed_from": str(checkpoint),
        "resume_step": step,
        "target_step": target_step,
        "sample_budget": budget.metadata() if budget else None,
        "gpus": [torch.cuda.get_device_name(i) for i in range(count)],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "preset": preset,
        "performance_options": tuning.metadata(),
        "batch_per_gpu": tuning.batch,
        "gradient_accumulation": tuning.accumulation,
        "effective_batch": 4 * tuning.batch * tuning.accumulation,
    }
    write_status(status)
    print(json.dumps(status), flush=True)
    kernel_cache = tempfile.mkdtemp(prefix="nero-xiaomi-kernels-")
    variables = dict(
        os.environ,
        NERO_REPOSITORY_ROOT=str(ROOT.parents[1]),
        HF_HOME=str(ROOT / "hf-cache"),
        HF_HUB_CACHE=str(ROOT / "hf-cache/hub"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        MPLCONFIGDIR=str(ROOT / "matplotlib-cache"),
        SETUPTOOLS_USE_DISTUTILS="local",
        PYTHONUNBUFFERED="1",
        NERO_RUN_ID=status["run_id"],
        PYTORCH_KERNEL_CACHE_PATH=kernel_cache,
        NERO_RESET_DATALOADER_ON_RESUME=str(int(checkpoint.parent == ROOT / "imported_checkpoint")),
    )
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
        str(checkpoint),
        "--resume",
        str(checkpoint),
        "--output",
        str(RUN),
        "--steps",
        str(target_step),
        "--gpus",
        "4",
        "--batch",
        str(tuning.batch),
        "--grad-accumulation",
        str(tuning.accumulation),
        "--save-every",
        "500",
        "--keep-checkpoints",
        "2",
    ]
    with (RUN / "driver.log").open("ab", buffering=0) as log:
        process = subprocess.Popen(command, env=variables, stdout=log, stderr=subprocess.STDOUT)
        while process.poll() is None:
            status.update(
                state="training",
                updated_at=time.time(),
                **latest_metric(),
                **rank_audit(step, status["run_id"], status["effective_batch"]),
            )
            last = RUN / "last.ckpt"
            if last.is_file():
                status["complete_checkpoint"] = str(last.resolve())
            if budget and "optimizer_step" in status:
                status["processed_samples"] = budget.samples_at(status["optimizer_step"])
            write_status(status)
            time.sleep(10)
    result_path = RUN / "training_result.json"
    result = json.loads(result_path.read_text()) if result_path.is_file() else {}
    complete = process.returncode == 0 and result.get("global_step") == target_step
    status.update(
        state="complete" if complete else "failed", returncode=process.returncode, **latest_metric()
    )
    write_status(status)
    print(json.dumps(status), flush=True)
    if not complete:
        raise SystemExit(process.returncode or 1)


if __name__ == "__main__":
    request = ROOT / "speed_tuning_20261111/capacity_request.json"
    retry_memory = False
    if request.is_file() and os.environ.get("NERO_XR_CAPACITY_COMPLETED") == "1":
        from extend_sco_xiaomi import needs_memory_fallback

        retry_memory = needs_memory_fallback()
    if request.is_file() and (os.environ.get("NERO_XR_CAPACITY_COMPLETED") != "1" or retry_memory):
        from extend_sco_xiaomi import main as extend

        extend()
    else:
        main()
