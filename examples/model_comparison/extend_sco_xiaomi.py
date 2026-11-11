"""Extend the live, user-authorized speed study to larger global batches."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from comparison.dataset import write_json
from comparison.xr_performance import PRESETS
from optimize_sco_xiaomi import ROOT, TUNING, validate_measurement


def main() -> None:
    status = json.loads((TUNING / "optimization_status.json").read_text())
    results = status["results"]
    checkpoint = TUNING / "starting.ckpt"
    step = json.loads((TUNING / "starting_checkpoint.json").read_text())["step"]
    cache = Path(os.environ["CUDA_CACHE_PATH"]).parent / "starting.ckpt"
    if cache.is_file():
        checkpoint = cache
    for preset in ("capacity4", "capacity8", "capacity8_checkpoint"):
        if preset == "capacity8_checkpoint":
            direct = results.get("capacity8", {})
            if direct.get("state") == "passed" and direct["max_memory_reserved"] < 75 * 2**30:
                continue
        if preset in results:
            continue
        tuning = PRESETS[preset]
        output = TUNING / preset
        output.mkdir(exist_ok=False)
        run_id = uuid4().hex
        variables = dict(
            os.environ,
            NERO_XR_PRESET=preset,
            NERO_XR_BENCHMARK="1",
            NERO_RUN_ID=run_id,
            MAX_LENGTH=str(tuning.batch * 2048),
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
        status.update(state="benchmarking", preset=preset, updated_at=time.time())
        write_json(TUNING / "optimization_status.json", status)
        with (output / "driver.log").open("ab", buffering=0) as log:
            try:
                process = subprocess.Popen(
                    command, env=variables, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
                try:
                    code = process.wait(timeout=1800)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    raise
                if code:
                    raise RuntimeError(f"Benchmark exited {code}")
                results[preset] = {
                    "state": "passed",
                    **validate_measurement(output, step, run_id, 4 * tuning.batch),
                }
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                results[preset] = {"state": "failed", "error": str(error)}
        status.update(updated_at=time.time())
        write_json(TUNING / "optimization_status.json", status)
    eligible = {
        name: result
        for name, result in results.items()
        if result.get("state") == "passed"
        and result["parameters"] == results["baseline"]["parameters"]
        and result["max_memory_reserved"] < 75 * 2**30
    }
    for name, result in eligible.items():
        tuning = PRESETS[name]
        result["samples_per_second"] = 4 * tuning.batch * tuning.accumulation / result["seconds_per_update"]
    chosen = max(eligible, key=lambda name: eligible[name]["samples_per_second"])
    status.update(state="training", chosen_preset=chosen, updated_at=time.time())
    write_json(TUNING / "optimization_status.json", status)
    os.environ.update(
        NERO_XR_PRESET=chosen,
        NERO_XR_CAPACITY_COMPLETED="1",
        MAX_LENGTH=str(max(4096, PRESETS[chosen].batch * 2048)),
    )
    os.environ.pop("NERO_XR_BENCHMARK", None)
    os.execv(sys.executable, [sys.executable, "-u", str(ROOT / "source_snapshot/train_sco_xiaomi.py")])


def needs_memory_fallback() -> bool:
    status_path = TUNING / "optimization_status.json"
    if not status_path.is_file():
        return False
    results = json.loads(status_path.read_text())["results"]
    direct = results.get("capacity8")
    return (
        direct is not None
        and "capacity8_checkpoint" not in results
        and (direct.get("state") != "passed" or direct["max_memory_reserved"] >= 75 * 2**30)
    )


if __name__ == "__main__":
    main()
