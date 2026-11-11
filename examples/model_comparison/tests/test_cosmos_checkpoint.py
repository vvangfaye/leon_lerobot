from __future__ import annotations

import pytest
import torch
import torch.distributed.checkpoint as dcp
from comparison.cosmos_checkpoint import (
    export_trained_checkpoint,
    prepare_pretrained_checkpoint,
    retain_model_checkpoint,
)


def test_cosmos_pretrained_dcp_and_export_preserve_weights(tmp_path):
    source = tmp_path / "pretrained.pt"
    expected = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    torch.save({"net.weight": expected, "net.attn._extra_state": None}, source)
    prepared = prepare_pretrained_checkpoint(source, tmp_path / "cache")
    loaded = {"net.weight": torch.zeros_like(expected)}
    dcp.load(loaded, checkpoint_id=prepared / "model")
    torch.testing.assert_close(loaded["net.weight"], expected)
    assert prepare_pretrained_checkpoint(source, tmp_path / "cache") == prepared
    job = tmp_path / "job"
    iteration = job / "checkpoints/iter_000000002"
    iteration.mkdir(parents=True)
    (iteration / "model").symlink_to(prepared / "model", target_is_directory=True)
    (job / "checkpoints/latest_checkpoint.txt").write_text("iter_000000002")
    exported = export_trained_checkpoint(job, tmp_path / "trained.pt")
    state = torch.load(exported, weights_only=True)
    torch.testing.assert_close(state["net.weight"], expected)


def test_weights_only_checkpoint_keeps_model_and_omits_training_state():
    weights = {"net.weight": torch.ones(1)}
    state = {"model": weights, "optim": {"momentum": torch.ones(1)}, "scheduler": {}, "trainer": {}}
    retain_model_checkpoint(state)
    assert state == {"model": weights}
    with pytest.raises(ValueError, match="Model state is missing"):
        retain_model_checkpoint({"optim": {}})
