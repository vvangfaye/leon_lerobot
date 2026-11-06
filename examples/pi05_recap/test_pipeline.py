"""Offline stage integration with simulated observations and a tiny trainable policy."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from . import pipeline
from .__main__ import parser
from .data import compute_n_step_advantages, compute_return_targets, prepare_manifest
from .test_data import CAMERA, checkpoint, dataset, rollout
from .value import ValueConfig


class Processor:
    def __call__(self, batch):
        size = len(batch["observation.state"])
        return {
            **batch,
            "observation.language.tokens": torch.zeros(size, 1, dtype=torch.long),
            "observation.language.attention_mask": torch.ones(size, 1, dtype=torch.bool),
        }

    def save_pretrained(self, path, *, config_filename):
        (Path(path) / config_filename).write_text("{}")


class TinyFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.paligemma_with_expert = nn.Module()
        self.paligemma_with_expert.paligemma = nn.Linear(2, 2)
        self.paligemma_with_expert.gemma_expert = nn.Linear(2, 2)

    @staticmethod
    def sample_noise(shape, device):
        return torch.zeros(shape, device=device)

    @staticmethod
    def sample_time(size, device):
        return torch.full((size,), 0.5, device=device)

    def forward(self, images, image_masks, tokens, masks, actions, noise, times, **kwargs):
        module = self.paligemma_with_expert
        predicted = module.gemma_expert(module.paligemma(actions))
        losses = (predicted - actions).square()
        return (losses, predicted) if kwargs.get("return_velocity") else losses


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(42)
        self.model = TinyFlow()
        self.config = SimpleNamespace(
            image_features={CAMERA: {}}, chunk_size=2, output_features={"action": SimpleNamespace(shape=[2])}
        )

    @staticmethod
    def _preprocess_images(batch):
        return [batch[CAMERA]], []

    @staticmethod
    def _prepare_memory_states(batch):
        return None, None

    @staticmethod
    def prepare_action(batch):
        return batch["action"]

    def save_pretrained(self, path):
        (Path(path) / "config.json").write_text(json.dumps({"type": "pi05", "rtc_training_max_delay": 0}))
        save_file(self.state_dict(), Path(path) / "model.safetensors")


def test_cli_exposes_prepare_and_explicit_reward_units():
    arguments = parser().parse_args(
        [
            "prepare",
            "--demo-root",
            "d",
            "--split-plan",
            "s",
            "--checkpoint",
            "c",
            "--output",
            "m",
            "--rollouts",
            "r",
        ]
    )
    assert arguments.rollouts == ["r"]
    arguments = parser().parse_args(
        [
            "cache-features",
            "--manifest",
            "m",
            "--output",
            "c",
            "--failure-penalty",
            "100",
            "--gamma-per-second",
            "0.9",
        ]
    )
    assert arguments.failure_penalty == 100 and arguments.gamma_per_second == 0.9


def test_source_checkpoint_audit_rejects_mutated_weights(tmp_path):
    model = checkpoint(tmp_path / "base")
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    audit = pipeline.provenance(manifest, str(model))
    pipeline.validate_base_hashes(str(model), audit["base_sha256"])
    (model / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        pipeline.validate_base_hashes(str(model), audit["base_sha256"])


def test_standard_lerobot_reader_does_not_receive_nondefault_decoder_options(monkeypatch):
    import lerobot.datasets

    calls = []

    class Table:
        def select_columns(self, names):
            return self

        def to_dict(self):
            return {"episode_index": [0, 0], "frame_index": [0, 1]}

    class Dataset:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            assert "video_decoder_cache_size" not in kwargs
            self.hf_dataset = Table()

        def __getitem__(self, index):
            return {"episode_index": 0, "frame_index": index}

    monkeypatch.setattr(lerobot.datasets, "LeRobotDataset", Dataset)
    episode = {
        "dataset_root": "/local/standard",
        "episode_index": 0,
        "frames": 2,
        "fps": 30,
        "episode_id": "test",
    }
    assert pipeline.EpisodeReader(horizon=50).sample(episode, 1)["frame_index"] == 1
    assert len(calls[0]["delta_timestamps"]["action"]) == 50


def test_legacy_frame_labels_are_auditable_but_cannot_start_an_actor_update(tmp_path, monkeypatch):
    model = checkpoint(tmp_path / "base")
    demos = dataset(tmp_path / "demos", 2)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train_episodes": [0], "validation_episodes": [1]}))
    roots = [
        rollout(tmp_path / f"rollout-{index}", model, outcome)
        for index, outcome in enumerate(["success", "success", "failure", "failure"])
    ]
    manifest = tmp_path / "manifest.json"
    prepare_manifest(
        demo_root=demos,
        split_plan=split,
        rollout_roots=roots,
        checkpoint=model,
        output=manifest,
        validation_fraction=0.5,
    )
    loaded_policies = []

    def load(*args, **kwargs):
        policy = TinyPolicy()
        loaded_policies.append(policy)
        return policy, Processor(), Processor()

    def sample(reader, episode, index):
        indices = np.minimum(index + np.arange(reader.horizon), episode["frames"] - 1)
        return {
            "observation.state": torch.tensor([index / 10, float(episode["outcome"] == "success")]),
            CAMERA: torch.zeros(3, 8, 8),
            "action": torch.tensor([[float(frame) / 100, 0.03] for frame in indices]),
            "action_is_pad": torch.tensor(index + np.arange(reader.horizon) >= episode["frames"]),
        }

    monkeypatch.setattr(pipeline, "load_native_policy", load)
    monkeypatch.setattr(pipeline.EpisodeReader, "sample", sample)
    monkeypatch.setattr(pipeline, "frozen_visual_features", lambda policy, batch: batch["observation.state"])
    cache, value, labels, actor = [tmp_path / name for name in ("cache", "value", "labels", "actor")]
    cached = pipeline.cache_features(str(manifest), str(cache), device="cpu", failure_penalty=20)
    assert cached["reward_config"]["failure_penalty"] == 20
    pipeline.train_legacy_value_for_diagnostics(
        str(cache), str(value), ValueConfig(steps=20, batch_size=8, hidden_dim=8, eval_every=10)
    )
    annotation = pipeline.label_frame_advantages_for_diagnostics(
        str(manifest), str(cache), str(value), str(labels), n_steps=1, min_rollouts=4
    )
    assert 0 < annotation["train_positive_frames"] < annotation["train_valid_frames"]
    with pytest.raises(ValueError, match="[Ss]chema|[Ll]egacy|[Mm]acro|[Ff]rame"):
        pipeline.train_policy(str(manifest), str(labels), str(actor), steps=2, min_rollouts=4, device="cpu")
    assert not actor.exists()


def test_policy_rl_does_not_silently_train_on_only_demonstrations(tmp_path):
    model = checkpoint(tmp_path / "base")
    demos = dataset(tmp_path / "demos", 2)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train_episodes": [0], "validation_episodes": [1]}))
    manifest = tmp_path / "manifest.json"
    prepare_manifest(
        demo_root=demos,
        split_plan=split,
        rollout_roots=[],
        checkpoint=model,
        output=manifest,
        allow_value_pretrain=True,
    )
    with pytest.raises(ValueError, match="policy RL"):
        pipeline.read_manifest(manifest, policy=True, min_rollouts=4)


def test_advantages_reject_stale_bootstrap_and_intermediate_observations():
    targets = compute_return_targets(
        [0, 0.1, 0.2, 0.3, 0.4], outcome="success", terminated=True, truncated=False
    )
    result = compute_n_step_advantages(
        targets["rewards"], targets["discounts"], np.zeros(6), n_steps=2, terminated=True, truncated=False
    )
    valid = pipeline.fresh_advantage_mask(
        result["valid"],
        result["bootstrap_index"],
        np.array([True, True, False, True, True]),
        n_steps=2,
        terminated=True,
    )
    # t0 bootstraps at stale t2; t1 passes through stale t2; neither is usable.
    np.testing.assert_array_equal(valid, [False, False, False, True, True])


def test_known_terminal_reward_survives_invalid_terminal_observation():
    targets = compute_return_targets(
        [0, 0.1, 0.3], outcome="failure", terminated=True, truncated=False, failure_penalty=7
    )
    result = compute_n_step_advantages(
        targets["rewards"], targets["discounts"], np.zeros(4), n_steps=3, terminated=True, truncated=False
    )
    assert np.all(result["bootstrap_index"] == -1)
    valid = pipeline.fresh_advantage_mask(
        result["valid"], result["bootstrap_index"], np.array([True, True, False]), n_steps=3, terminated=True
    )
    np.testing.assert_array_equal(valid, [True, True, False])
    np.testing.assert_allclose(result["advantages"][:2], [-7.3, -7.2])


def test_n_step_spans_use_actual_seconds_and_short_terminal_windows():
    episode = {"frame_times": [0, 0.05, 0.2, 0.45], "terminated": True}
    spans = pipeline.advantage_spans_seconds(episode, np.ones(4, dtype=bool), np.array([2, 3, -1, -1]), 2)
    np.testing.assert_allclose(spans, [0.2, 0.4, 0.25, 0])


def diagnostic_inputs(tmp_path, monkeypatch, *, no_success_positive=False, stale_bootstrap=False):
    from . import data as data_module

    manifest, cache, value, labels = [
        tmp_path / name for name in ("manifest.json", "cache", "value", "labels")
    ]
    for directory in (cache, value, labels):
        directory.mkdir()
    groups = [
        ("demo", "success", "train", 0.0),
        ("demo", "success", "val", 0.1),
        ("rollout", "success", "train", 0.5),
        ("rollout", "failure", "train", 1.0),
        ("rollout", "success", "val", 0.1),
        ("rollout", "failure", "val", 2.0),
    ]
    episodes = []
    for index, (source, outcome, split, error) in enumerate(groups):
        episode = {
            "episode_id": str(index),
            "source": source,
            "outcome": outcome,
            "split": split,
            "frames": 4,
            "dataset_root": f"/dataset/{index}",
            "episode_index": 0,
            "frame_times": [0, 0.1, 0.2, 0.3],
            "terminated": True,
            "file": f"{index}.npz",
        }
        episodes.append(episode)
        targets = np.array([-0.3, -0.2, -0.1, 0]) - (120 if outcome == "failure" else 0)
        fresh = np.ones(4, dtype=bool)
        if stale_bootstrap and index == 2:
            fresh[2] = False
        np.savez(cache / episode["file"], returns=targets, valid=fresh)
        positive = np.array([True, False, True, False])
        if no_success_positive and (source, outcome, split) == ("rollout", "success", "train"):
            positive[:] = False
        np.savez(
            labels / episode["file"],
            values=np.r_[targets + error, 0],
            valid=np.ones(4, dtype=bool),
            positive=positive,
            advantages=np.array([0.2, -0.1, 0.3, -0.2]),
            bootstrap_index=np.array([2, 3, -1, -1]),
        )
    manifest.write_text(json.dumps({"episodes": episodes}))
    cached = {"episodes": episodes, "manifest_sha256": pipeline.file_hash(manifest)}
    (cache / "cache.json").write_text(json.dumps(cached))
    (value / "value.pt").write_bytes(b"diagnostic-value-checkpoint")
    (value / "value_report.json").write_text(
        json.dumps({"cache_sha256": pipeline.file_hash(cache / "cache.json")})
    )
    (labels / "advantages.json").write_text(
        json.dumps(
            {
                "episodes": episodes,
                "manifest_sha256": pipeline.file_hash(manifest),
                "n_steps": 2,
                "value_sha256": pipeline.file_hash(value / "value.pt"),
            }
        )
    )
    monkeypatch.setattr(data_module, "load_manifest", lambda *args, **kwargs: {"episodes": episodes})
    monkeypatch.setattr(pipeline, "load_cache", lambda path: (cache, cached))
    return manifest, cache, value, labels


def test_training_diagnostics_report_group_mse_and_physical_spans(tmp_path, monkeypatch):
    paths = diagnostic_inputs(tmp_path, monkeypatch)
    report = pipeline.training_diagnostics(*paths, tmp_path / "diagnostics.json")
    assert report["status"] == "passed"
    assert len(report["groups"]) == 6
    success_train = next(
        group
        for group in report["groups"]
        if (group["source"], group["outcome"], group["split"]) == ("rollout", "success", "train")
    )
    assert success_train["value"]["mse"] == pytest.approx(0.25)
    assert report["train_mean_return_baseline"] == pytest.approx(-40.15)
    expected_baseline = np.mean((np.array([-0.3, -0.2, -0.1, 0]) + 40.15) ** 2)
    assert success_train["value"]["train_mean_baseline_mse"] == pytest.approx(expected_baseline)
    assert success_train["advantage"]["positive_fraction"] == 0.5
    assert success_train["advantage"]["n_step_seconds"]["mean"] == pytest.approx(0.125)
    assert success_train["advantage"]["distribution"]["quantiles"]["p50"] == pytest.approx(0.05)


def test_diagnostics_write_blocked_report_before_rejecting_no_successful_positive(tmp_path, monkeypatch):
    paths = diagnostic_inputs(tmp_path, monkeypatch, no_success_positive=True)
    output = tmp_path / "diagnostics.json"
    with pytest.raises(ValueError, match="successful rollouts have no positive"):
        pipeline.training_diagnostics(*paths, output)
    report = json.loads(output.read_text())
    assert report["status"] == "blocked" and report["violations"]


def test_diagnostics_reject_pre_freshness_labels_with_stale_bootstrap(tmp_path, monkeypatch):
    paths = diagnostic_inputs(tmp_path, monkeypatch, stale_bootstrap=True)
    with pytest.raises(ValueError, match="stale"):
        pipeline.training_diagnostics(*paths, tmp_path / "diagnostics.json")
