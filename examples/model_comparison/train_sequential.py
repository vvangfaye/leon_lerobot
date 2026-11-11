#!/usr/bin/env python
"""Run resumable single-GPU native fine-tuning jobs sequentially, with local status files."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPOSITORY = Path(os.environ.get("NERO_REPOSITORY_ROOT", Path(__file__).resolve().parents[2])).resolve()
DEFAULT_ROOT = REPOSITORY / "outputs/model_comparison"
ORDER = ("xiaomi", "g05", "cosmos")


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def progress_from_log(
    path: Path, model: str, output: Path | None = None, grad_accumulation: int = 1
) -> dict[str, Any]:
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 131072))
        text = stream.read().decode(errors="replace")
    if model == "xiaomi":
        matches = re.findall(r"Epoch \d+:.*?\|\s*(\d+)/(?:\d+|\?)", text)
        progress = {"step": int(matches[-1]) // grad_accumulation} if matches else {}
        if matches and grad_accumulation > 1:
            progress["micro_batches"] = int(matches[-1])
        metrics = list(output.glob("metrics/version_*/metrics.csv")) if output is not None else []
        if metrics:
            with max(metrics, key=lambda p: p.stat().st_mtime).open() as stream:
                rows = deque((r for r in csv.DictReader(stream) if r.get("train/loss")), maxlen=1)
            if rows:
                progress["loss"] = rows[0]["train/loss"]
                if rows[0].get("step"):
                    progress["step"] = int(rows[0]["step"]) + 1
        return progress
    if model == "g05":
        matches = re.findall(r"Step (\d+), Loss: ([^\s:]+)", text)
        return {"step": int(matches[-1][0]) + 1, "loss": matches[-1][1]} if matches else {}
    matches = re.findall(r"(\d+) : iter_speed ([0-9.]+) seconds per iteration \| Loss: ([^\s]+)", text)
    return (
        {"step": int(matches[-1][0]), "seconds_per_step": float(matches[-1][1]), "loss": matches[-1][2]}
        if matches
        else {}
    )


def latest_checkpoint(output: Path, model: str) -> Path | None:
    if model in ("xiaomi", "g05"):
        path = output / ("last.ckpt" if model == "xiaomi" else "last.pt")
        return path.resolve() if path.is_file() else None
    directory = output / f"nero/comparison/{output.name}/checkpoints"
    marker = directory / "latest_checkpoint.txt"
    if not marker.is_file():
        return None
    name = marker.read_text().strip()
    if not re.fullmatch(r"iter_\d+", name):
        raise ValueError("Invalid Cosmos checkpoint marker")
    path = directory / name
    return (
        path
        if all((path / key / ".metadata").is_file() for key in ("model", "optim", "scheduler", "trainer"))
        else None
    )


def training_command(args: argparse.Namespace, model: str, output: Path) -> list[str]:
    weights = args.root / "weights"
    source = {
        "xiaomi": weights / "xiaomi/model_states.pt",
        "g05": weights / "g05/g05-base/checkpoints/model_state_dict.pt",
        "cosmos": weights / "cosmos/Cosmos-Policy-ALOHA-Predict2-2B.pt",
    }[model]
    command = [
        sys.executable,
        str(Path(__file__).with_name("run.py")),
        "train",
        "--model",
        model,
        "--root",
        str(args.root),
        "--bundle",
        str(args.bundle),
        "--checkpoint",
        str(source),
        "--output",
        str(output),
        "--steps",
        str(args.steps),
        "--batch",
        str(args.batch),
        "--grad-accumulation",
        str(getattr(args, "grad_accumulation", 1)),
        "--save-every",
        str(args.save_every),
        "--keep-checkpoints",
        str(args.keep_checkpoints),
    ]
    if model == "g05":
        command += ["--assets", str(weights / "g05")]
    if model == "cosmos":
        command += ["--cosmos-vae", str(weights / "cosmos-assets/tokenizer/tokenizer.pth")]
    checkpoint = latest_checkpoint(output, model) if output.exists() else None
    if checkpoint is not None:
        command += ["--resume", str(checkpoint)]
    elif output.exists():
        raise ValueError(f"Existing run has no complete resumable checkpoint: {output}")
    return command


def execute(
    command: list[str], log: Path, state: dict, job: dict, stage: str, args: argparse.Namespace
) -> None:
    started = time.monotonic()
    record = {"command": command, "log": str(log), "started_at": utc_now(), "stage": stage}
    job.setdefault("attempts", []).append(record)
    job[stage] = record
    state.update(current={"model": job["model"], "stage": stage}, updated_at=utc_now())
    with log.open("a") as stream:
        stream.write(f"\n=== {record['started_at']} ===\n")
        stream.flush()
        process = subprocess.Popen(
            command,
            cwd=REPOSITORY,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONUNBUFFERED="1"),
            start_new_session=True,
        )
        record["pid"] = process.pid
        write_json(args.output / "status.json", state)
        print(f"{utc_now()} START {job['model']} {stage} PID={process.pid}", flush=True)
        last_update = 0.0
        try:
            while process.poll() is None:
                if time.monotonic() - last_update >= 30:
                    free = shutil.disk_usage(args.root).free / 2**30
                    record.update(
                        elapsed_seconds=round(time.monotonic() - started, 1),
                        progress=progress_from_log(
                            log, job["model"], Path(job["output"]), getattr(args, "grad_accumulation", 1)
                        )
                        if stage == "train"
                        else {},
                    )
                    state.update(updated_at=utc_now(), free_disk_gib=round(free, 2))
                    write_json(args.output / "status.json", state)
                    print(
                        f"{utc_now()} {job['model']} {stage}: {record.get('progress', {})}, free={free:.1f}GiB",
                        flush=True,
                    )
                    if free < args.min_free_gib:
                        raise RuntimeError(
                            f"Free space {free:.1f} GiB is below reserve {args.min_free_gib} GiB"
                        )
                    loss = record.get("progress", {}).get("loss")
                    if loss is not None and not math.isfinite(float(loss)):
                        raise RuntimeError("Non-finite training loss")
                    last_update = time.monotonic()
                time.sleep(2)
            if process.returncode != 0:
                raise subprocess.CalledProcessError(process.returncode, command)
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
            raise
        finally:
            record.update(
                returncode=process.returncode,
                ended_at=utc_now(),
                elapsed_seconds=round(time.monotonic() - started, 1),
            )
            write_json(args.output / "status.json", state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--models", nargs="+", choices=ORDER, default=list(ORDER))
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--grad-accumulation", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--keep-checkpoints", type=int, default=2)
    parser.add_argument("--min-free-gib", type=float, default=20)
    parser.add_argument("--resume", action="store_true", help="Continue a previously stopped queue")
    args = parser.parse_args()

    def interrupt(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt(f"Queue interrupted by signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    if (
        min(args.steps, args.batch, args.save_every, args.keep_checkpoints, args.grad_accumulation) < 1
        or args.min_free_gib <= 0
    ):
        parser.error("Training counts and minimum free space must be positive")
    if len(args.models) != len(set(args.models)):
        parser.error("Models must not contain duplicates")
    if args.grad_accumulation != 1 and args.models != ["xiaomi"]:
        parser.error("Non-default gradient accumulation currently requires --models xiaomi")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_name):
        parser.error("run-name must contain only letters, digits, underscore and hyphen")
    for name in ("root", "bundle", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key != "resume"
        }
        config_path = args.output / "queue_config.json"
        status_path = args.output / "status.json"
        if config_path.exists():
            saved = json.loads(config_path.read_text())
            saved.setdefault("models", list(ORDER))
            saved.setdefault("grad_accumulation", 1)
            if not args.resume or saved != config:
                raise ValueError("Existing queue requires --resume with unchanged configuration")
        else:
            write_json(config_path, config)
        state = (
            json.loads(status_path.read_text())
            if status_path.exists()
            else {
                "started_at": utc_now(),
                "status": "running",
                "order": args.models,
                "jobs": [],
                "robot_hardware_used": False,
                "steps_per_model": args.steps,
                "grad_accumulation": args.grad_accumulation,
                "effective_batch_size": args.batch * args.grad_accumulation,
            }
        )
        state.update(status="running", queue_pid=os.getpid())
        (args.output / "queue.pid").write_text(str(os.getpid()) + "\n")
        write_json(status_path, state)
        try:
            for model in args.models:
                output = args.root / "runs" / f"{args.run_name}_{model}"
                job = next((x for x in state["jobs"] if x["model"] == model), None)
                if job is None:
                    job = {"model": model, "output": str(output), "status": "pending"}
                    state["jobs"].append(job)
                if job["status"] == "completed":
                    continue
                result = output / "training_result.json"
                complete = json.loads(result.read_text()) if result.exists() else {}
                if not (complete.get("fit_completed") and complete.get("global_step") == args.steps):
                    job["status"] = "training"
                    execute(
                        training_command(args, model, output),
                        args.output / f"{model}.train.log",
                        state,
                        job,
                        "train",
                        args,
                    )
                job["status"] = "validating"
                checkpoint = (
                    output if model == "xiaomi" else output / ("last.pt" if model == "g05" else "model.pt")
                )
                predict = [
                    sys.executable,
                    str(Path(__file__).with_name("run.py")),
                    "predict",
                    "--model",
                    model,
                    "--root",
                    str(args.root),
                    "--bundle",
                    str(args.bundle),
                    "--checkpoint",
                    str(checkpoint),
                    "--output",
                    str(args.output / f"eval_{model}_{int(time.time())}"),
                    "--episode",
                    "4",
                    "--frame",
                    "100",
                    "--warmup",
                    "1",
                    "--repeats",
                    "3",
                ]
                if model == "xiaomi":
                    predict += ["--processor", str(args.root / "weights/qwen3-vl-processor")]
                if model == "g05":
                    predict += ["--g05-decoder", "fm", "--g05-dtype", "bf16"]
                if model == "cosmos":
                    predict += [
                        "--cosmos-vae",
                        str(args.root / "weights/cosmos-assets/tokenizer/tokenizer.pth"),
                    ]
                execute(predict, args.output / f"{model}.predict.log", state, job, "predict", args)
                job["status"] = "completed"
                write_json(status_path, state)
        except BaseException as error:
            state.update(status="stopped", error=str(error), updated_at=utc_now())
            write_json(status_path, state)
            raise
        state.update(status="completed", current=None, completed_at=utc_now())
        write_json(status_path, state)
        print("All sequential training jobs completed", flush=True)


if __name__ == "__main__":
    main()
