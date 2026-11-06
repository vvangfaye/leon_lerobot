"""CPU stage checks for immutable cache provenance and recomputed quality."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from . import robust_value_pipeline as stage
from .pipeline import file_hash, provenance
from .test_data import checkpoint
from .test_value_quality import synthetic
from .value_quality import ValueQualityConfig


def make_cache(tmp_path, monkeypatch):
    x, y, valid, spans = synthetic()
    base = checkpoint(tmp_path / "base")
    config = json.loads((base / "config.json").read_text())
    config["input_features"]["observation.state"]["shape"] = [3]
    (base / "config.json").write_text(json.dumps(config))
    directory = tmp_path / "cache"
    directory.mkdir()
    specs = []
    for index, span in enumerate(spans):
        filename = f"episode-{index}.npz"
        selected = slice(span["start"], span["stop"])
        np.savez_compressed(
            directory / filename, features=x[selected], returns=y[selected], valid=valid[selected]
        )
        specs.append(
            {
                **span,
                "frames": span["stop"] - span["start"],
                "file": filename,
                "dataset_root": str(tmp_path / "source"),
                "episode_index": index,
            }
        )
    manifest = tmp_path / "manifest.json"
    source = {"base_checkpoint": str(base), "episodes": specs}
    manifest.write_text(json.dumps(source))
    metadata = {**provenance(manifest, str(base)), "episodes": specs}
    (directory / "cache.json").write_text(json.dumps(metadata))
    (directory / "state.json").write_text(json.dumps({"status": "completed"}))
    monkeypatch.setattr(stage, "load_manifest", lambda path, **kwargs: json.loads(Path(path).read_text()))
    return directory, manifest, base


def config():
    return ValueQualityConfig(folds=2, projection_dim=3, ridge_l2=0.001, ensemble_members=2, state_dim=3)


def test_stage_exports_oof_provenance_and_reload_recomputes_quality(tmp_path, monkeypatch):
    cache, manifest, base = make_cache(tmp_path, monkeypatch)
    report = stage.train_value(str(cache), str(tmp_path / "value"), config())
    assert report["status"] == "completed" and report["quality_status"] == "passed"
    assert report["base_sha256"]["config.json"] == file_hash(base / "config.json")
    assert len(report["episode_spans"]) == 18
    assert report["episode_spans"][1]["start"] == report["episode_spans"][0]["stop"]
    result, reloaded = stage.load_value_artifacts(tmp_path / "value", cache, manifest)
    assert reloaded["actor_training_allowed"]
    assert result.predictions.shape == (216,)
    assert result.members.shape == (4, 216)
    assert reloaded["cross_fitted_training_predictions"]


def test_default_state_dimension_comes_from_native_base_contract(tmp_path, monkeypatch):
    cache, _, _ = make_cache(tmp_path, monkeypatch)
    report = stage.train_value(str(cache), str(tmp_path / "value"))
    assert report["config"]["state_dim"] == 3


def test_blocked_quality_writes_completed_report_then_raises_even_if_json_is_changed(tmp_path, monkeypatch):
    cache, manifest, _ = make_cache(tmp_path, monkeypatch)
    metadata = json.loads((cache / "cache.json").read_text())
    for episode in metadata["episodes"]:
        if episode["split"] == "val" and episode["source"] == "rollout" and episode["outcome"] == "success":
            path = cache / episode["file"]
            with np.load(path) as saved:
                arrays = {name: saved[name].copy() for name in saved.files}
            arrays["returns"][:] = -10.0
            np.savez_compressed(path, **arrays)
    output = tmp_path / "value"
    with pytest.raises(ValueError, match="quality is blocked.*artifacts saved"):
        stage.train_value(str(cache), str(output), config())
    assert json.loads((output / "state.json").read_text())["status"] == "completed"
    assert json.loads((output / "value_report.json").read_text())["quality_status"] == "blocked"
    for name in ("value_report.json", "value_quality.json", "state.json"):
        payload = json.loads((output / name).read_text())
        payload.update(
            quality_status="passed",
            actor_training_allowed=True,
            conservative_candidate_accepted=True,
            violations=[],
        )
        (output / name).write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Recomputed value quality is blocked"):
        stage.load_value_artifacts(output, cache, manifest)


def test_audit_only_returns_blocked_artifact_without_authorizing_actor(tmp_path, monkeypatch):
    cache, _, _ = make_cache(tmp_path, monkeypatch)
    real_fit = stage.fit_cross_fitted_value

    def broken(*args, **kwargs):
        result = real_fit(*args, **kwargs)
        result.members[:, :] -= 100
        result.predictions -= 100
        return result

    monkeypatch.setattr(stage, "fit_cross_fitted_value", broken)
    report = stage.train_value(str(cache), str(tmp_path / "value"), config(), audit_only=True)
    assert report["quality_status"] == "blocked"
    assert not report["actor_training_allowed"]


@pytest.mark.parametrize("mutation", ["cache_json", "cache_episode", "manifest", "base_weight", "ensemble"])
def test_reload_rejects_changed_input_and_saved_artifact(tmp_path, monkeypatch, mutation):
    cache, manifest, base = make_cache(tmp_path, monkeypatch)
    output = tmp_path / "value"
    stage.train_value(str(cache), str(output), config())
    target = {
        "cache_json": cache / "cache.json",
        "cache_episode": cache / "episode-0.npz",
        "manifest": manifest,
        "base_weight": base / "model.safetensors",
        "ensemble": output / "value_ensemble.npz",
    }[mutation]
    with target.open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="changed|provenance"):
        stage.load_value_artifacts(output, cache, manifest)


def test_legacy_mlp_is_rejected(tmp_path):
    directory = tmp_path / "legacy"
    directory.mkdir()
    (directory / "value.pt").write_bytes(b"legacy")
    with pytest.raises(ValueError, match="legacy in-sample MLP"):
        stage.load_value_artifacts(directory, "unused", "unused")


def test_member_mask_or_saved_prediction_cannot_silently_become_in_sample(tmp_path, monkeypatch):
    cache, manifest, _ = make_cache(tmp_path, monkeypatch)
    output = tmp_path / "value"
    stage.train_value(str(cache), str(output), config())
    archive = output / "value_ensemble.npz"
    with np.load(archive) as saved:
        arrays = {name: saved[name].copy() for name in saved.files}
    arrays["members"][:, 0] = 0  # include members trained on this very episode
    np.savez_compressed(archive, **arrays)
    report = json.loads((output / "value_report.json").read_text())
    report["value_ensemble_sha256"] = file_hash(archive)
    (output / "value_report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="fitted-in-sample"):
        stage.load_value_artifacts(output, cache, manifest)


def test_explicit_state_dimension_mismatch_and_overwrite_rejected(tmp_path, monkeypatch):
    cache, _, _ = make_cache(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="state_dim"):
        stage.train_value(str(cache), str(tmp_path / "bad"), ValueQualityConfig(state_dim=2))
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(ValueError, match="already exists"):
        stage.train_value(str(cache), str(output), config())
