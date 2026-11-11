import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest
from comparison.recipes import xr_overrides
from train_sequential import latest_checkpoint, progress_from_log, training_command


def test_queue_builds_full_state_training_and_resumes_only_committed_checkpoint(tmp_path):
    args = Namespace(
        root=tmp_path, bundle=tmp_path / "data", steps=50000, batch=1, save_every=5000, keep_checkpoints=2
    )
    output = tmp_path / "new_run"
    command = training_command(args, "g05", output)
    assert "--weights-only" not in command and "--resume" not in command
    assert command[command.index("--steps") + 1] == "50000"
    assert command[command.index("--keep-checkpoints") + 1] == "2"
    output.mkdir()
    with pytest.raises(ValueError, match="complete resumable"):
        training_command(args, "g05", output)
    checkpoint = output / "checkpoints/step_5000.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"checkpoint")
    (output / "last.pt").symlink_to("checkpoints/step_5000.pt")
    resumed = training_command(args, "g05", output)
    assert resumed[resumed.index("--resume") + 1] == str(checkpoint)


def test_queue_rejects_partial_cosmos_checkpoint(tmp_path):
    directory = tmp_path / f"nero/comparison/{tmp_path.name}/checkpoints"
    directory.mkdir(parents=True)
    (directory / "latest_checkpoint.txt").write_text("iter_000005000")
    part = directory / "iter_000005000/model"
    part.mkdir(parents=True)
    (part / ".metadata").write_bytes(b"partial")
    assert latest_checkpoint(tmp_path, "cosmos") is None
    for kind in ("optim", "scheduler", "trainer"):
        part = directory / "iter_000005000" / kind
        part.mkdir()
        (part / ".metadata").write_bytes(b"complete")
    assert latest_checkpoint(tmp_path, "cosmos") == directory / "iter_000005000"


def test_queue_reads_native_progress_and_xiaomi_loss(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("Epoch 0: 1%| | 100/50000 [time]\rEpoch 0: 2%| | 200/50000 [time]")
    metrics = tmp_path / "metrics/version_0/metrics.csv"
    metrics.parent.mkdir(parents=True)
    metrics.write_text("step,train/loss\n199,nan\n")
    progress = progress_from_log(log, "xiaomi", tmp_path)
    assert progress == {"step": 200, "loss": "nan"}
    log.write_text("Epoch 0, Step 399, Loss: 3.14: 1%")
    assert progress_from_log(log, "g05") == {"step": 400, "loss": "3.14"}
    log.write_text("[time] 800 : iter_speed 0.65 seconds per iteration | Loss: 0.25\n")
    assert progress_from_log(log, "cosmos") == {"step": 800, "seconds_per_step": 0.65, "loss": "0.25"}


def test_xiaomi_accumulation_uses_optimizer_steps_and_full_sample_budget(tmp_path):
    directory = tmp_path / "xiaomi"
    directory.mkdir()
    (directory / "normalization.json").write_text("{}")
    config = xr_overrides(tmp_path, Path("weights.pt"), tmp_path / "out", 100000, 1, 8)
    assert config["trainer"]["max_steps"] == 100000
    assert config["trainer"]["accumulate_grad_batches"] == 8
    assert config["data"]["params"]["max_steps"] == 800000
    with pytest.raises(ValueError, match="positive"):
        xr_overrides(tmp_path, Path("weights.pt"), tmp_path / "out", 100000, 1, 0)


def test_xiaomi_resume_does_not_reload_a_separate_pretrained_model(tmp_path):
    directory = tmp_path / "xiaomi"
    directory.mkdir()
    (directory / "normalization.json").write_text("{}")
    config = xr_overrides(tmp_path, Path("step-7000.ckpt"), tmp_path / "out", 100000, 1, 2, resume=True)
    assert config["model"]["params"]["pretrained"] is None
    assert config["trainer"]["max_steps"] == 100000
    assert config["trainer"]["accumulate_grad_batches"] == 2
    assert config["data"]["params"]["max_steps"] == 200000


def test_accumulation_progress_does_not_report_microbatches_as_optimizer_steps(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("Epoch 0: 1%| | 640/800000 [time]")
    assert progress_from_log(log, "xiaomi", tmp_path, 8) == {"step": 80, "micro_batches": 640}
    log.write_text("Epoch 0: | | 640/? [time]")
    assert progress_from_log(log, "xiaomi", tmp_path, 8) == {"step": 80, "micro_batches": 640}
    metrics = tmp_path / "metrics/version_0/metrics.csv"
    metrics.parent.mkdir(parents=True)
    metrics.write_text("step,train/loss\n79,1.25\n")
    assert progress_from_log(log, "xiaomi", tmp_path, 8) == {
        "step": 80,
        "micro_batches": 640,
        "loss": "1.25",
    }


def test_queue_passes_accumulation_to_native_cli(tmp_path):
    args = Namespace(
        root=tmp_path,
        bundle=tmp_path / "data",
        steps=100000,
        batch=1,
        grad_accumulation=8,
        save_every=1000,
        keep_checkpoints=1,
    )
    command = training_command(args, "xiaomi", tmp_path / "new")
    assert command[command.index("--grad-accumulation") + 1] == "8"
    assert command[command.index("--steps") + 1] == "100000"


def test_native_cli_exposes_accumulation_and_rejects_unsupported_models(tmp_path):
    command = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "run.py"),
        "train",
        "--model",
        "xiaomi",
        "--checkpoint",
        str(tmp_path / "weights.pt"),
        "--output",
        str(tmp_path / "new"),
        "--steps",
        "100000",
        "--batch",
        "1",
        "--grad-accumulation",
        "8",
        "--print-command",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    native = json.loads(result.stdout)
    assert native[native.index("--grad-accumulation") + 1] == "8"
    command[command.index("xiaomi")] = "g05"
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0 and "Xiaomi" in result.stderr
