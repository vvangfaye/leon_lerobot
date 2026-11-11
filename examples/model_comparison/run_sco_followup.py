"""Qualify a batch size, then train one of the remaining policies for 800k samples."""

from __future__ import annotations

import argparse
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

from comparison.aoss_transfer import write_json
from comparison.checkpointing import resume_step
from stage_followup_on_sco import environment
from train_sequential import latest_checkpoint, progress_from_log

ROOT = Path("/mnt/afs/260010165/leon_lerobot/outputs/model_comparison")
STAGE = ROOT / "followup_800k_20261111"


def update(output: Path, **values: object) -> dict:
    path = output / "run_status.json"
    current = json.loads(path.read_text()) if path.exists() else {}
    current.update(updated_at=time.time(), **values)
    write_json(path, current)
    print(json.dumps(current), flush=True)
    return current


def predecessor_ready(model: str) -> None:
    path = (
        ROOT / "runs/xiaomi_sco_effective8_100k/runtime_status.json"
        if model == "g05"
        else STAGE / "runs/g05/run_status.json"
    )
    state = json.loads(path.read_text())
    if state.get("state") != "complete":
        raise ValueError("Preceding model did not finish its actual training target")
    if model == "g05" and state.get("optimizer_step", 0) < state["target_step"]:
        raise ValueError("Xiaomi checkpoint has not reached its sample budget")


def command(model: str, output: Path, checkpoint: Path, steps: int, batch: int) -> list[str]:
    result = [
        sys.executable,
        str(STAGE / "source_snapshot/run.py"),
        "train",
        "--model",
        model,
        "--root",
        str(ROOT),
        "--bundle",
        str(ROOT / "data"),
        "--checkpoint",
        str(checkpoint),
        "--output",
        str(output),
        "--gpus",
        "4",
        "--steps",
        str(steps),
        "--batch",
        str(batch),
        "--save-every",
        "1000",
        "--keep-checkpoints",
        "2",
    ]
    if model == "g05":
        result += ["--assets", str(ROOT / "weights/g05")]
    else:
        result += ["--cosmos-vae", str(ROOT / "weights/cosmos-assets/tokenizer/tokenizer.pth")]
    return result


def stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=45)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def qualify(model: str, output: Path, checkpoint: Path, variables: dict[str, str]) -> int:
    path = output / "qualification.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for batch in (8, 4, 2, 1):
        if str(batch) in results:
            continue
        trial = output / f"qualification_batch_{batch}"
        log = output / f"qualification_batch_{batch}.log"
        update(output, state="qualifying", batch_per_gpu=batch)
        with log.open("ab", buffering=0) as stream:
            process = subprocess.Popen(
                command(model, trial, checkpoint, 80, batch),
                env=dict(variables, NERO_SCO_BENCHMARK="1"),
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = process.wait(timeout=1800)
            except subprocess.TimeoutExpired:
                stop(process)
                raise RuntimeError("Qualification timed out") from None
        if code:
            with log.open("rb") as stream:
                stream.seek(0, 2)
                stream.seek(max(0, stream.tell() - 30000))
                text = stream.read().decode(errors="replace").lower()
            if "out of memory" not in text:
                raise RuntimeError(f"{model} batch={batch} failed; inspect {log}")
            results[str(batch)] = {"state": "out_of_memory"}
        else:
            reports = [json.loads((trial / f"rank_progress_{rank}.json").read_text()) for rank in range(4)]
            for rank, report in enumerate(reports):
                if report["rank"] != rank or report["world_size"] != 4 or report["optimizer_step"] != 80:
                    raise ValueError("Qualification did not update all four ranks")
                if report["effective_batch"] != 4 * batch or report["measured_updates"] != 60:
                    raise ValueError("Qualification batch accounting does not match the native updates")
                if not math.isfinite(report.get("loss", report.get("gradient_norm", float("nan")))):
                    raise ValueError("Qualification loss or gradient is non-finite")
            results[str(batch)] = {
                "state": "passed",
                "seconds_per_update": max(x["seconds_per_update"] for x in reports),
                "samples_per_second": min(x["samples_per_second"] for x in reports),
                "max_memory_reserved": max(x["max_memory_reserved"] for x in reports),
                "ranks": reports,
            }
        write_json(path, results)
    eligible = {
        key: value
        for key, value in results.items()
        if value["state"] == "passed" and value["max_memory_reserved"] < 75 * 2**30
    }
    if not eligible:
        raise ValueError("No tested batch fits the allocated four GPUs")
    return int(max(eligible, key=lambda key: eligible[key]["samples_per_second"]))


def main() -> None:
    if (STAGE / "cancelled.json").exists():
        raise RuntimeError("The user cancelled this follow-up run; explicit resumption is required")
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["g05", "cosmos"], required=True)
    args = parser.parse_args()
    started = time.monotonic()
    model = args.model
    output = STAGE / "runs" / model
    output.mkdir(parents=True, exist_ok=True)
    previous = (
        json.loads((output / "run_status.json").read_text()) if (output / "run_status.json").exists() else {}
    )
    if previous.get("state") == "complete":
        return
    if previous.get("state") not in {None, "needs_resume"}:
        raise ValueError("An unfinished attempt must be inspected before reusing its output")
    try:
        predecessor_ready(model)
        if json.loads((STAGE / "stage_status.json").read_text())["phase"] != "ready":
            raise ValueError("Asset and environment staging is not complete")
        if torch.cuda.device_count() != 4:
            raise ValueError("This queue requires exactly four allocated GPUs")
        original = ROOT / (
            "weights/g05/g05-base/checkpoints/model_state_dict.pt"
            if model == "g05"
            else "weights/cosmos/Cosmos-Policy-ALOHA-Predict2-2B.pt"
        )
        cache = Path(tempfile.mkdtemp(prefix=f"nero-{model}-weights-", dir="/dev/shm"))
        checkpoint = cache / original.name
        shutil.copyfile(original, checkpoint)
        variables = dict(
            environment(model), NERO_SCO_MONITOR="1", PYTORCH_KERNEL_CACHE_PATH=str(cache / "kernels")
        )
        (cache / "kernels").mkdir()
        batch = previous.get("batch_per_gpu") or qualify(model, output, checkpoint, variables)
        steps = 800000 // (4 * batch)
        train = output / "train"
        invocation = command(model, train, checkpoint, steps, batch)
        resume = latest_checkpoint(train, model) if train.exists() else None
        if train.exists() and resume is None:
            raise ValueError("Existing training output has no verified complete checkpoint")
        if resume is not None:
            invocation += ["--resume", str(resume)]
        update(
            output,
            state="training",
            model=model,
            target_samples=800000,
            target_step=steps,
            batch_per_gpu=batch,
            effective_batch=4 * batch,
            resumed_from=str(resume) if resume else None,
        )
        with (output / "train.log").open("ab", buffering=0) as log:
            process = subprocess.Popen(
                invocation, env=variables, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            while process.poll() is None:
                progress = progress_from_log(output / "train.log", model, train)
                if progress.get("loss") is not None and not math.isfinite(float(progress["loss"])):
                    stop(process)
                    raise ValueError("Non-finite training loss; queue stopped")
                update(output, progress=progress)
                if time.monotonic() - started > 102000:
                    stop(process)
                    resume = latest_checkpoint(train, model)
                    if resume is None:
                        raise ValueError("Time limit reached without a complete checkpoint")
                    update(output, state="needs_resume", checkpoint=str(resume))
                    raise SystemExit(75)
                time.sleep(15)
            if process.returncode:
                raise RuntimeError(f"Native {model} training exited {process.returncode}")
        result = json.loads((train / "training_result.json").read_text())
        final = latest_checkpoint(train, model)
        if result.get("global_step") != steps or final is None or resume_step(model, final) != steps:
            raise ValueError("Native final checkpoint did not reach the requested sample budget")
        update(
            output,
            state="complete",
            optimizer_step=steps,
            processed_samples=steps * 4 * batch,
            checkpoint=str(final),
            result=result,
        )
    except Exception as error:
        update(output, state="failed", error_type=type(error).__name__, error=str(error)[:250])
        raise


if __name__ == "__main__":
    main()
