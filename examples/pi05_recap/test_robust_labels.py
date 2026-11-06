"""Macro admission, confidence gates and immutable-source actor label loading."""

import json

import numpy as np
import pytest

from . import robust_labels as labels
from .test_action_chunks import fixture as raw_fixture
from .value_quality import ValueQualityConfig, ValueQualityResult


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    episodes, roots = [], []
    for split in ("train", "val"):
        for outcome in ("success", "failure"):
            root = raw_fixture(tmp_path / f"{split}_{outcome}")
            path = root / "rl_episode.json"
            metadata = json.loads(path.read_text())
            identity = f"{split}_{outcome}"
            metadata.update(episode_id=identity, outcome=outcome)
            path.write_text(json.dumps(metadata))
            episodes.append(
                {
                    "episode_id": identity,
                    "source": "rollout",
                    "outcome": outcome,
                    "split": split,
                    "dataset_root": str(root),
                    "source_checkpoint": metadata["checkpoint"],
                    "episode_index": 0,
                    "frames": metadata["frames"],
                }
            )
            roots.append(root)
    for split in ("train", "val"):
        episodes.append(
            {
                "episode_id": f"demo_{split}",
                "source": "demo",
                "outcome": "success",
                "split": split,
                "dataset_root": str(tmp_path / "demos"),
                "episode_index": 0,
                "frames": 65,
            }
        )
    manifest = {"base_checkpoint": episodes[0]["source_checkpoint"], "episodes": episodes}
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps(manifest))
    monkeypatch.setattr(labels, "read_manifest", lambda path, **kwargs: (manifest, manifest_file))
    cache, value = tmp_path / "cache", tmp_path / "value"
    cache.mkdir()
    value.mkdir()
    cached = {
        "manifest_sha256": labels.file_hash(manifest_file),
        "base_sha256": {"config.json": "source"},
        "episodes": [],
    }
    spans = []
    for index, episode in enumerate(episodes):
        name = f"{index}.npz"
        np.savez(cache / name, returns=np.full(65, -1.0), valid=np.ones(65, bool), features=np.zeros((65, 2)))
        cached["episodes"].append({**episode, "file": name})
        spans.append({**episode, "start": index * 65, "stop": (index + 1) * 65})
    (cache / "cache.json").write_text(json.dumps(cached))
    monkeypatch.setattr(labels, "load_cache", lambda path: (cache, cached))
    total = len(episodes) * 65
    members = np.tile(np.array([-4.2, -4.0, -3.8])[:, None], (1, total))
    result = ValueQualityResult(members.mean(0), members.std(0), members, {}, [], ValueQualityConfig())

    def no_in_sample_predict(*args, **kwargs):
        raise AssertionError("Actor labels must use saved OoF values, never result.predict()")

    result.predict = no_in_sample_predict
    report = {
        "episode_spans": spans,
        "train_oof_residual_absolute_p80": 1.0,
        "quality_status": "passed",
        "value_ensemble_sha256": "test-ensemble",
    }
    for name in ("value_ensemble.npz", "value_quality.json", "value_report.json", "state.json"):
        (value / name).write_text("{}")
    monkeypatch.setattr(labels, "load_value_artifacts", lambda *args: (result, report))
    return {
        "manifest": manifest,
        "manifest_file": manifest_file,
        "cache": cache,
        "cached": cached,
        "value": value,
        "result": result,
        "value_report": report,
        "roots": roots,
        "output": tmp_path / "labels",
    }


def run(inputs):
    return labels.label_advantages(
        inputs["manifest_file"], inputs["cache"], inputs["value"], inputs["output"], min_rollouts=4
    )


def test_exact_macro_labels_use_oof_mc_and_keep_failure_out_of_actor(inputs):
    result = run(inputs)
    assert result["schema"] == labels.SCHEMA and result["status"] == "ready"
    assert result["episodes"] == inputs["manifest"]["episodes"]
    assert len(result["chunks"]) == 4
    assert result["stats"]["selected_actor_chunks"] == 2
    for chunk in result["chunks"]:
        assert chunk["positive"] and chunk["advantage"] == pytest.approx(3.0)
        assert chunk["return"] == -1 and chunk["value"] == -4
        assert chunk["selected_actor"] == (chunk["outcome"] == "success")
        assert np.asarray(chunk["raw_actions"]).shape == (50, 2)
    manifest, loaded = labels.load_actor_labels(inputs["manifest_file"], inputs["output"], min_rollouts=4)
    assert manifest == inputs["manifest"] and loaded == result


def test_no_forced_positive_quantile_when_advantages_do_not_clear_uncertainty(inputs):
    inputs["value_report"]["train_oof_residual_absolute_p80"] = 10
    with pytest.raises(ValueError, match="No trustworthy positive"):
        run(inputs)
    report = json.loads((inputs["output"] / "advantages.json").read_text())
    assert report["status"] == "blocked"
    assert report["stats"]["positive_macros"] == 0
    assert (inputs["output"] / "action_chunks.json").is_file()
    assert json.loads((inputs["output"] / "state.json").read_text())["status"] == "blocked"


def test_member_sign_agreement_gate_cannot_be_bypassed_by_large_mean_advantage(inputs):
    result = inputs["result"]
    result.members[:] = np.array([-11.0, -11.0, 0])[:, None]
    result.predictions[:] = result.members.mean(0)
    result.uncertainty[:] = result.members.std(0)
    with pytest.raises(ValueError, match="No trustworthy positive"):
        run(inputs)
    report = json.loads((inputs["output"] / "advantages.json").read_text())
    assert report["chunks"][0]["advantage"] > report["chunks"][0]["confidence_margin"]
    assert report["chunks"][0]["member_agreement"] == pytest.approx(2 / 3)
    assert not any(c["positive"] for c in report["chunks"])


@pytest.mark.parametrize("kind", ["invalid", "nonfinite"])
def test_invalid_or_nonfinite_anchor_is_excluded_even_with_good_other_frames(inputs, kind):
    if kind == "invalid":
        path = inputs["cache"] / "0.npz"
        with np.load(path) as data:
            payload = dict(data)
        payload["valid"][0] = False
        np.savez(path, **payload)
    else:
        inputs["result"].predictions[0] = np.nan
    with pytest.raises(ValueError, match="in train"):
        run(inputs)
    report = json.loads((inputs["output"] / "advantages.json").read_text())
    assert report["stats"]["invalid_value_anchors"] == 1
    anchor = next(c for c in report["chunks"] if c["episode_id"] == "train_success")
    assert not anchor["selected_actor"] and anchor["value"] is None


def test_partial_or_clamped_raw_macro_cannot_be_actor_example(inputs):
    path = inputs["roots"][0] / "inference.json"
    source = json.loads(path.read_text())
    source["chunks"][0]["plan"]["clamped"] = True
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="in train"):
        run(inputs)
    report = json.loads((inputs["output"] / "advantages.json").read_text())
    assert all(c["episode_id"] != "train_success" for c in report["chunks"])


def test_old_recordings_write_audit_and_block_before_any_value_or_cache_load(inputs, monkeypatch):
    for root in inputs["roots"]:
        path = root / "inference.json"
        source = json.loads(path.read_text())
        for key in ("schema_version", "chunk_id", "observation", "plan", "execution"):
            source["chunks"][0].pop(key)
        path.write_text(json.dumps(source))
    monkeypatch.setattr(
        labels, "load_value_artifacts", lambda *args: pytest.fail("Old raw data must block first")
    )
    with pytest.raises(ValueError, match="No strict complete raw policy macros"):
        run(inputs)
    audit = json.loads((inputs["output"] / "action_chunks.json").read_text())
    assert audit["stats"]["chunks"] == 4 and audit["stats"].get("strict_supervision_chunks", 0) == 0
    estimated = labels.audit_action_chunks(
        inputs["manifest_file"], inputs["output"] / "legacy_audit.json", allow_legacy_timestamp_estimate=True
    )
    assert estimated["stats"].get("strict_supervision_chunks", 0) == 0


def test_blocked_value_quality_is_written_before_stage_raises(inputs, monkeypatch):
    def blocked(*args):
        raise ValueError("OoF group quality is blocked")

    monkeypatch.setattr(labels, "load_value_artifacts", blocked)
    with pytest.raises(ValueError, match="OoF group quality is blocked"):
        run(inputs)
    assert json.loads((inputs["output"] / "advantages.json").read_text())["status"] == "blocked"
    assert (inputs["output"] / "action_chunks.json").is_file()


@pytest.mark.parametrize("kind", ["old_schema", "selected_failure", "raw_target", "whole_episode_split"])
def test_loader_rejects_frame_labels_or_modified_macro_selections(inputs, kind):
    run(inputs)
    path = inputs["output"] / "advantages.json"
    value = json.loads(path.read_text())
    if kind == "old_schema":
        value.pop("schema")
        value["schema_version"] = 1
    elif kind == "selected_failure":
        next(c for c in value["chunks"] if c["outcome"] == "failure")["selected_actor"] = True
    elif kind == "raw_target":
        value["chunks"][0]["raw_actions"][0][0] += 0.001
    else:
        value["episodes"][0]["split"] = "val"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        labels.load_actor_labels(inputs["manifest_file"], path, min_rollouts=4)


@pytest.mark.parametrize("kind", ["cache_episode", "value_metadata", "source_raw", "saved_audit"])
def test_loader_rechecks_source_hashes_not_only_status_flag(inputs, kind):
    run(inputs)
    if kind == "cache_episode":
        path = inputs["cache"] / "0.npz"
    elif kind == "value_metadata":
        path = inputs["value"] / "value_quality.json"
    elif kind == "source_raw":
        path = inputs["roots"][0] / "inference.json"
    else:
        path = inputs["output"] / "action_chunks.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed|hashes"):
        labels.load_actor_labels(inputs["manifest_file"], inputs["output"], min_rollouts=4)


def test_cache_order_must_match_oof_global_anchor_indices(inputs):
    inputs["value_report"]["episode_spans"][0]["start"] = 1
    with pytest.raises(ValueError, match="exact original cache order"):
        run(inputs)
