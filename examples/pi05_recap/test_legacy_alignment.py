"""Approximation is explicit; raw tails, geometry, clocks and sources stay audited."""

import json
from dataclasses import fields

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from . import legacy_alignment as legacy
from .action_chunks import reconstruct_action_chunks
from .test_action_chunks import fixture as raw_fixture


def trial(tmp_path, *, stop_step=50):
    return raw_fixture(tmp_path, legacy=True, stop_step=stop_step)


def align(root):
    return legacy.align_legacy_action_chunks(root, allow_approximate_pilot=True)["chunks"][0]


def rewrite(root, transform):
    path = root / "rl_provenance.jsonl"
    records = [json.loads(x) for x in path.read_text().splitlines()]
    rows = pq.read_table(root / "data/chunk-000/file-000.parquet").to_pylist()
    for record, row in zip(records, rows, strict=True):
        transform(record, row)
    path.write_text("".join(json.dumps(v) + "\n" for v in records))
    pq.write_table(pa.Table.from_pylist(rows), root / "data/chunk-000/file-000.parquet")


def test_approximate_pilot_never_changes_strict_default_or_invents_advantage(tmp_path):
    root = trial(tmp_path)
    with pytest.raises(ValueError, match="explicit"):
        legacy.align_legacy_action_chunks(root)
    chunk = align(root)
    assert chunk["alignment_eligible"] and chunk["selected_actor"]
    assert chunk["approximate"] and not chunk["strict_supervision_valid"]
    assert chunk["execution_evidence"]["executed_mask"] == [True] * 50
    assert "positive" not in chunk and "advantage" not in chunk
    assert not reconstruct_action_chunks(root)["chunks"][0]["supervision_valid"]
    # The legitimate initial observation is before the first command.
    assert chunk["observation_frame_index"] == 0
    assert chunk["observation_anchor"]["max_timestamp_error_seconds"] < 0.1


def test_variable_post_send_latency_recovers_same_unchanged_geometric_path(tmp_path):
    root = trial(tmp_path)

    def delayed_first(record, row):
        if record["command"] and record["command"]["id"] == 1:
            record["command"]["sent_at"] += 0.007
        if record["command"] and record["command"]["id"] == 51:
            record["command"]["sent_at"] += 0.01

    rewrite(root, delayed_first)
    chunk = align(root)
    assert chunk["alignment_eligible"]
    assert chunk["execution_evidence"]["started_at_uncertainty_seconds"] <= 0.05
    assert chunk["execution_evidence"]["geometry_joint_tolerance_rad"] == 1e-4


def test_geometric_mismatch_cannot_be_fixed_by_timestamp_estimation(tmp_path):
    root = trial(tmp_path)

    def clamp(record, row):
        if record["command"] and record["command"]["id"] == 20:
            record["command"]["action"][1] += 0.001
            row["action"][1] += 0.001

    rewrite(root, clamp)
    chunk = align(root)
    assert not chunk["selected_actor"]
    assert "geometrically inconsistent" in " ".join(chunk["rejection_reasons"])


def test_late_hold_observation_never_extends_original_send_duration(tmp_path):
    root = trial(tmp_path, stop_step=15)
    # A stationary raw plan ends at the same coordinate as an early stop. The
    # recording then observes a held copy for >1 s; no new send time exists.
    path = root / "inference.json"
    original = json.loads(path.read_text())
    for action in original["chunks"][0]["predicted_actions"]:
        action[0] = 0
    path.write_text(json.dumps(original))

    def stationary(record, row):
        row["action"][0] = 0
        if record["command"]:
            record["command"]["action"][0] = 0

    rewrite(root, stationary)
    chunk = align(root)
    assert not chunk["selected_actor"]
    evidence = chunk["execution_evidence"]
    assert evidence["endpoint_actually_observed"] and not evidence["full_duration_supported"]
    assert evidence["last_observed_sent_at"] < 101
    assert not all(evidence["executed_mask"])


@pytest.mark.parametrize("item", fields(legacy.LegacyAlignmentConfig))
def test_saved_config_cannot_loosen_any_admission_budget(item):
    with pytest.raises(ValueError, match="only tighten"):
        legacy.LegacyAlignmentConfig(**{item.name: item.default + 1})


def test_two_endpoint_commands_do_not_complete_fifty_step_loop():
    points = np.column_stack([np.r_[np.linspace(0, 0.02, 26), np.linspace(0.02, 0, 25)], np.full(51, 0.03)])
    commands = [
        {"id": i + 1, "sent_at": 100.01 + i * 0.03, "source": "policy", "action": np.array([0.0, 0.03])}
        for i in range(2)
    ]
    result = legacy._fit_clock(commands, points, 100, legacy.LegacyAlignmentConfig())
    assert not result["complete"] and not all(result["executed_mask"])
    with pytest.raises(ValueError):
        legacy.LegacyAlignmentConfig(timestamp_tolerance_seconds=999)


def test_input_before_recording_and_stale_feedback_are_rejected(tmp_path):
    root = trial(tmp_path)
    path = root / "inference.json"
    original = json.loads(path.read_text())
    original["chunks"][0]["inference_ms"] = 200
    path.write_text(json.dumps(original))
    assert "predates available" in " ".join(align(root)["rejection_reasons"])
    original["chunks"][0]["inference_ms"] = 10
    path.write_text(json.dumps(original))
    rewrite(root, lambda record, row: record["feedback_timestamps"].update(can1=record["observed_at"] - 0.2))
    assert "stale" in " ".join(align(root)["rejection_reasons"])


def test_other_command_sources_are_rejected(tmp_path):
    root = trial(tmp_path)

    def human(record, row):
        if record["command"]:
            record["command"]["source"] = "human"

    rewrite(root, human)
    with pytest.raises(ValueError, match="takeover"):
        align(root)


def test_prepare_and_loader_recheck_independent_success_only_annotation(tmp_path, monkeypatch):
    episodes = []
    for split in ("train", "val"):
        for outcome in ("success", "failure"):
            root = trial(tmp_path / f"{split}_{outcome}")
            path = root / "rl_episode.json"
            meta = json.loads(path.read_text())
            identity = f"{split}_{outcome}"
            meta.update(episode_id=identity, outcome=outcome)
            path.write_text(json.dumps(meta))
            episodes.append(
                {
                    "episode_id": identity,
                    "source": "rollout",
                    "split": split,
                    "outcome": outcome,
                    "dataset_root": str(root),
                    "source_checkpoint": meta["checkpoint"],
                }
            )
    manifest = {"base_checkpoint": episodes[0]["source_checkpoint"], "episodes": episodes}
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps(manifest))
    monkeypatch.setattr(legacy, "read_manifest", lambda *args: (manifest, manifest_file))
    output = tmp_path / "alignment.json"
    report = legacy.prepare_legacy_alignment(manifest_file, output, allow_approximate_pilot=True)
    assert report["stats"]["selected_actor_chunks"] == 2
    assert report["legacy_producer_contract"]["completion_uses_original_sent_at_not_hold_observation_time"]
    loaded_manifest, annotation = legacy.load_legacy_alignment(
        manifest_file, output, allow_approximate_pilot=True
    )
    assert loaded_manifest == manifest and annotation == report
    annotation["chunks"][0]["raw_actions"][0][0] += 0.001
    output.write_text(json.dumps(annotation))
    with pytest.raises(ValueError, match="changed"):
        legacy.load_legacy_alignment(manifest_file, output, allow_approximate_pilot=True)
