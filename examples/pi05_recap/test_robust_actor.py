"""Actor uses raw macro targets, immutable reference, and rejects legacy data before model load."""

import json

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from lerobot.utils.recap import RecapPolicyMetadata

from . import robust_actor
from .pipeline import EpisodeReader
from .test_data import CAMERA, checkpoint
from .test_pipeline import Processor, TinyPolicy


def sample(reader, episode, index):
    return {
        "observation.state": torch.tensor([index / 10, 0.0]),
        CAMERA: torch.zeros(3, 8, 8),
        "action": torch.full((reader.horizon, 2), -99.0),
        "action_is_pad": torch.zeros(reader.horizon, dtype=torch.bool),
    }


def test_rollout_training_uses_exact_raw_chunk_instead_of_interpolated_commands(monkeypatch):
    monkeypatch.setattr(EpisodeReader, "sample", sample)
    episode = {"source": "rollout", "outcome": "success", "task": "pick"}
    raw = [[0.1, 0.02], [0.2, 0.03]]
    chunk = {"selected_actor": True, "positive": True, "raw_actions": raw}
    student, teacher, mask = robust_actor.prepare_batches(
        [(episode, 0, chunk)],
        EpisodeReader(2),
        Processor(),
        [CAMERA],
        2,
        RecapPolicyMetadata(base_checkpoint="/base"),
        np.random.default_rng(0),
        dropout=0,
    )
    torch.testing.assert_close(student["action"], torch.tensor([raw]))
    torch.testing.assert_close(teacher["action"], student["action"])
    assert student["task"] == ["Advantage: positive. pick"] and teacher["task"] == ["pick"]
    assert mask.all()


def test_failed_or_uncertain_rollout_cannot_become_an_unconditional_imitation_target(monkeypatch):
    monkeypatch.setattr(EpisodeReader, "sample", sample)
    for outcome, selected, positive in (("failure", True, True), ("success", False, False)):
        with pytest.raises(ValueError, match="confident, successful"):
            robust_actor.prepare_batches(
                [
                    (
                        {"source": "rollout", "outcome": outcome, "task": "pick"},
                        0,
                        {"selected_actor": selected, "positive": positive, "raw_actions": [[0, 0]] * 2},
                    )
                ],
                EpisodeReader(2),
                Processor(),
                [CAMERA],
                2,
                RecapPolicyMetadata("/base"),
                np.random.default_rng(0),
                dropout=0,
            )


@pytest.mark.parametrize("legacy", [False, True])
def test_anchored_actor_loop_exports_only_after_admission_and_preserves_frozen_weights(
    tmp_path, monkeypatch, legacy
):
    from . import robust_labels

    base = checkpoint(tmp_path / "base")
    config = json.loads((base / "config.json").read_text())
    config["chunk_size"] = 2
    (base / "config.json").write_text(json.dumps(config))
    episodes = []
    chunks = []
    for split in ("train", "val"):
        for source in ("demo", "rollout"):
            episode = {
                "episode_id": f"{split}-{source}",
                "source": source,
                "outcome": "success",
                "split": split,
                "task": "pick",
                "frames": 5,
                "policy_frame_indices": list(range(5)),
                "valid_frame_indices": list(range(5)),
                "segment_ids": [0] * 5,
            }
            episodes.append(episode)
            if source == "rollout":
                chunks.append(
                    {
                        "episode_id": episode["episode_id"],
                        "selected_actor": True,
                        "positive": True,
                        "selection_method": "terminal_success_filter",
                        "observation_frame_index": 1,
                        "raw_actions": [[0.1, 0.02], [0.2, 0.03]],
                    }
                )
    manifest = {"base_checkpoint": str(base), "episodes": episodes}
    annotation = {"schema": "lerobot.pi05.recap.chunk_labels.v2", "chunks": chunks}
    monkeypatch.setattr(robust_labels, "load_actor_labels", lambda *a, **k: (manifest, annotation))
    monkeypatch.setattr(
        robust_actor, "load_native_policy", lambda *a, **k: (TinyPolicy(), Processor(), Processor())
    )
    monkeypatch.setattr(EpisodeReader, "sample", sample)
    output = tmp_path / "actor"
    options = {
        "steps": 2,
        "batch_size": 2,
        "grad_accumulation": 1,
        "eval_samples": 2,
        "eval_every": 1,
        "save_every": 1,
        "device": "cpu",
    }
    if legacy:
        report = robust_actor._train_admitted_policy(
            manifest,
            annotation,
            "manifest",
            "labels",
            str(output),
            condition_positive=False,
            **options,
        )
    else:
        report = robust_actor.train_policy("manifest", "labels", str(output), **options)
    assert report["status"] == "completed"
    rows = json.loads((output / "metrics.json").read_text())
    assert rows[0]["step"] == 0 and "validation_reference_velocity_loss" in rows[0]
    assert all("reference_velocity_loss" in row for row in rows[1:])
    weights = load_file(output / "checkpoints/000002/pretrained_model/model.safetensors")
    initial = TinyPolicy().state_dict()
    for name in initial:
        if ".paligemma." in name:
            torch.testing.assert_close(weights[name], initial[name], rtol=0, atol=0)
    assert any(not torch.equal(weights[n], initial[n]) for n in initial if ".gemma_expert." in n)
    metadata_name = "offline_pilot.json" if legacy else "recap_policy.json"
    exported = json.loads((output / "checkpoints/000002/pretrained_model" / metadata_name).read_text())
    assert (
        exported["reference_velocity_anchor_weight"] == 1 and exported["action_domain"] == "raw_policy_chunk"
    )
    assert exported["value_model_used_for_actor"] is (not legacy)
    saved = torch.load(output / "checkpoints/000002/training_state.pt", weights_only=True)
    assert saved["optimizer_step"] == 2
    assert saved["optimizer_state_dict"]["state"]
    assert saved["training_plan"]["eval_samples"] == 2
    assert len(saved["fixed_validation_rows"]) == 2
    assert saved["cuda_rng_state"] is None


def test_training_state_restores_optimizer_and_random_streams(tmp_path):
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([parameter], lr=1e-3)
    parameter.square().sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    rng = np.random.default_rng(42)
    destination = tmp_path / "training_state.pt"
    robust_actor.save_training_state(
        destination,
        step=1,
        optimizer=optimizer,
        rng=rng,
        device="cpu",
        plan={"base_checkpoint": "/base"},
        trainable_parameter_names=["actor"],
        fixed_validation_rows=[],
        history=[],
        best_checkpoint=None,
        best_score=1.0,
    )
    saved = torch.load(destination, weights_only=True)
    expected_torch, expected_numpy = torch.randn(3), rng.random(3)
    restored_parameter = torch.nn.Parameter(parameter.detach().clone())
    restored = torch.optim.AdamW([restored_parameter], lr=1e-3)
    restored.load_state_dict(saved["optimizer_state_dict"])
    torch.set_rng_state(saved["torch_rng_state"])
    restored_rng = np.random.default_rng()
    restored_rng.bit_generator.state = saved["numpy_rng_state"]
    torch.testing.assert_close(torch.randn(3), expected_torch, rtol=0, atol=0)
    np.testing.assert_array_equal(restored_rng.random(3), expected_numpy)
    for value, optim in ((parameter, optimizer), (restored_parameter, restored)):
        value.square().sum().backward()
        optim.step()
    torch.testing.assert_close(parameter, restored_parameter, rtol=0, atol=0)
    assert not destination.with_suffix(".pt.tmp").exists()


def test_reference_anchor_cannot_be_disabled_before_allocating_model(tmp_path, monkeypatch):
    monkeypatch.setattr(robust_actor, "load_native_policy", lambda *a, **k: pytest.fail("allocated model"))
    with pytest.raises(ValueError, match="reference anchor"):
        robust_actor.train_policy("manifest", "labels", str(tmp_path / "output"), anchor_weight=0)


def test_approximate_outcome_pilot_uses_plain_task_and_requires_success_filter(monkeypatch):
    monkeypatch.setattr(EpisodeReader, "sample", sample)
    episode = {"source": "rollout", "outcome": "success", "task": "pick"}
    chunk = {
        "selected_actor": True,
        "selection_method": "terminal_success_filter",
        "raw_actions": [[0.1, 0.02], [0.2, 0.03]],
    }
    args = (
        [(episode, 0, chunk)],
        EpisodeReader(2),
        Processor(),
        [CAMERA],
        2,
        RecapPolicyMetadata(base_checkpoint="/base"),
        np.random.default_rng(0),
    )
    student, teacher, _ = robust_actor.prepare_batches(*args, dropout=0, condition_positive=False)
    assert student["task"] == teacher["task"] == ["pick"]
    torch.testing.assert_close(student["action"], torch.tensor([chunk["raw_actions"]]))
    chunk["selection_method"] = "unverified_value_advantage"
    with pytest.raises(ValueError, match="confident, successful"):
        robust_actor.prepare_batches(*args, dropout=0, condition_positive=False)


def test_legacy_pilot_requires_explicit_opt_in_before_loading_data():
    from .legacy_pilot import train_legacy_pilot

    with pytest.raises(ValueError, match="explicit"):
        train_legacy_pilot("absent", "absent", "absent")


def test_outcome_pilot_export_does_not_implicitly_enable_advantage_prompt(tmp_path):
    from lerobot.utils.recap import load_recap_metadata

    from .pipeline import export_policy

    destination = tmp_path / "pilot"
    export_policy(
        TinyPolicy(),
        Processor(),
        Processor(),
        destination,
        {"schema": "lerobot.pi05.legacy_outcome_pilot.v1"},
        metadata_filename="offline_pilot.json",
    )
    assert (destination / "offline_pilot.json").is_file()
    assert not (destination / "recap_policy.json").exists()
    assert load_recap_metadata(destination) is None
