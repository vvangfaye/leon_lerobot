from pathlib import Path

import pytest
import torch
from comparison.checkpointing import (
    G05CheckpointWriter,
    preserve_quantized_optimizer_state,
    prune_checkpoints,
    resolve_cosmos_resume,
    resume_step,
)


def native_save(output, **state):
    path = Path(output) / "checkpoints" / f"step_{state['step']}.pt"
    path.parent.mkdir(parents=True)
    torch.save(
        {
            "step": state["step"],
            "epoch": state["epoch"],
            "action_batch_idx": state.get("action_batch_idx"),
            "model_state_dict": state["model"].state_dict(),
            "optimizer_state_dict": state["optimizer"].state_dict() if state["optimizer"] else None,
            "scheduler_state_dict": state["scheduler"].state_dict() if state["scheduler"] else None,
        },
        path,
    )
    return path


def test_g05_retains_complete_final_state_and_two_checkpoints(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    writer = G05CheckpointWriter(native_save, keep=2, weights_only=False)
    for step in range(1, 4):
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
        path = writer(
            tmp_path,
            step=step,
            epoch=0,
            batch_idx=step,
            action_batch_idx=step,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
        )
    assert writer(tmp_path, step=3, epoch=1, batch_idx=3, model=model, optimizer=None, scheduler=None) == path
    assert sorted(p.name for p in (tmp_path / "checkpoints").iterdir()) == ["step_2.pt", "step_3.pt"]
    assert (tmp_path / "last.pt").resolve() == path
    assert resume_step("g05", path) == 3
    saved = torch.load(path, weights_only=False)
    assert saved["epoch"] == 0 and saved["action_batch_idx"] == 3
    assert all(int(v["step"]) == 3 for v in saved["optimizer_state_dict"]["state"].values())


def test_failed_g05_save_preserves_latest_checkpoint(tmp_path):
    old = tmp_path / "checkpoints/step_1.pt"
    old.parent.mkdir()
    old.write_bytes(b"previous")
    (tmp_path / "last.pt").symlink_to("checkpoints/step_1.pt")

    def failing_save(output, **state):
        (Path(output) / "partial").write_bytes(b"partial")
        raise OSError("disk write failed")

    writer = G05CheckpointWriter(failing_save, keep=1, weights_only=True)
    with pytest.raises(OSError, match="disk write failed"):
        writer(tmp_path, step=2, epoch=0, batch_idx=2, optimizer=object(), scheduler=object())
    assert old.read_bytes() == b"previous"
    assert (tmp_path / "last.pt").resolve() == old
    assert not list(tmp_path.glob(".checkpoint-*"))


def test_cosmos_resume_requires_all_native_states_and_retention_ignores_other_files(tmp_path):
    directory = tmp_path / "checkpoints"
    for step in (1, 2, 3):
        for key in ("model", "optim", "scheduler", "trainer"):
            part = directory / f"iter_{step:09d}" / key
            part.mkdir(parents=True)
            (part / ".metadata").write_bytes(b"metadata")
    (directory / "latest_checkpoint.txt").write_text("iter_000000003")
    (directory / "notes.txt").write_text("preserve")
    target = resolve_cosmos_resume(tmp_path)
    assert target.name == "iter_000000003"
    assert resume_step("cosmos", tmp_path) == 3
    assert [p.name for p in prune_checkpoints(directory, "cosmos", 2)] == ["iter_000000001"]
    assert (directory / "notes.txt").read_text() == "preserve"
    (target / "optim/.metadata").unlink()
    with pytest.raises(ValueError, match="optimizer"):
        resolve_cosmos_resume(tmp_path)


def test_resume_rejects_weights_only_checkpoints(tmp_path):
    path = tmp_path / "weights.ckpt"
    torch.save({"global_step": 1000, "state_dict": {}}, path)
    with pytest.raises(ValueError, match="optimizer"):
        resume_step("xiaomi", path)
    torch.save({"step": 1000, "optimizer_state_dict": None, "scheduler_state_dict": None}, path)
    with pytest.raises(ValueError, match="optimizer"):
        resume_step("g05", path)


def test_retention_rejects_unsafe_keep_and_preserves_symlinks(tmp_path):
    (tmp_path / "step-000000001.ckpt").write_bytes(b"one")
    (tmp_path / "step-000000002.ckpt").write_bytes(b"two")
    (tmp_path / "last.ckpt").symlink_to("step-000000002.ckpt")
    (tmp_path / "config.py").write_text("keep")
    with pytest.raises(ValueError):
        prune_checkpoints(tmp_path, "xiaomi", 0)
    prune_checkpoints(tmp_path, "xiaomi", 1)
    assert (tmp_path / "last.ckpt").read_bytes() == b"two"
    assert (tmp_path / "config.py").read_text() == "keep"


def test_quantized_optimizer_metadata_survives_resume():
    parameter = torch.nn.Parameter(torch.zeros(4096))
    optimizer = torch.optim.AdamW([parameter])
    moments = torch.arange(4096, dtype=torch.uint8)
    quantization = torch.arange(256, dtype=torch.float32)
    optimizer.state[parameter] = {
        "state1": moments,
        "state2": moments.clone(),
        "qmap1": quantization,
        "absmax1": torch.ones(16),
        "step": 17,
    }
    assert preserve_quantized_optimizer_state(optimizer) == 0
    assert optimizer.state[parameter]["state1"] is moments
    assert optimizer.state[parameter]["qmap1"] is quantization
    assert optimizer.state[parameter]["step"] == 17
    optimizer.state[parameter]["state1"] = torch.zeros(2, dtype=torch.uint8)
    with pytest.raises(ValueError, match="moment"):
        preserve_quantized_optimizer_state(optimizer)
