"""Pure CPU tests for outcome provenance, held-out episodes and RL boundaries."""

import json
import struct
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from examples.pi05_recap.data import (
    compute_n_step_advantages,
    compute_return_targets,
    load_manifest,
    prepare_manifest,
)

NAMES = ["joint1.pos", "gripper.pos"]
CAMERA = "observation.images.head"


def checkpoint(root: Path) -> Path:
    root.mkdir(parents=True)
    cfg = {
        "type": "pi05",
        "rtc_training_max_delay": 0,
        "rtc_config": None,
        "action_feature_names": NAMES,
        "input_features": {"observation.state": {"shape": [2]}, CAMERA: {"shape": [3, 8, 8]}},
        "output_features": {"action": {"shape": [2]}},
    }
    (root / "config.json").write_text(json.dumps(cfg))
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        (root / name).write_text("{}")
    header = json.dumps({"probe": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    header += b" " * (-len(header) % 8)
    (root / "model.safetensors").write_bytes(
        len(header).to_bytes(8, "little") + header + struct.pack("<f", 0)
    )
    return root


def dataset(root: Path, count: int, *, rollout: bool = False) -> Path:
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    features = {
        "action": {"shape": [2], "names": NAMES},
        "observation.state": {"shape": [2], "names": NAMES},
        CAMERA: {"shape": [8, 8, 3], "dtype": "video"},
    }
    (root / "meta/info.json").write_text(
        json.dumps({"features": features, "fps": 10, "total_frames": count * 4, "total_episodes": count})
    )
    pq.write_table(pa.Table.from_pylist([{"task": "pack", "task_index": 0}]), root / "meta/tasks.parquet")
    rows = []
    for episode in range(count):
        for frame in range(4):
            row = {
                "episode_index": episode,
                "frame_index": frame,
                "timestamp": frame / 10,
                "observation.state": [0.0, 0.03],
                "action": [frame / 100, 0.03],
            }
            if rollout:
                row.update(
                    {"observation.elapsed": [frame / 10], "action.commanded": [float(frame in (1, 2))]}
                )
            rows.append(row)
    pq.write_table(pa.Table.from_pylist(rows), root / "data/chunk-000/file-000.parquet")
    return root


def rollout(root: Path, model: Path, outcome: str, *, identity: str | None = None) -> Path:
    dataset(root, 1, rollout=True)
    meta = {
        "schema_version": 1,
        "episode_id": identity or root.name,
        "checkpoint": str(model),
        "task": "pack",
        "outcome": outcome,
        "assisted": False,
        "source": "policy",
        "quality": {"valid": True, "error": None},
        "terminated": True,
        "truncated": False,
        "frames": 4,
        "fps": 10,
        "episode_index": 0,
        "dataset_root": str(root),
        "action_names": NAMES,
        "camera_keys": [CAMERA],
        "provenance_file": "rl_provenance.jsonl",
        "arm_channels": ["can1"],
        "arm_roles": {"can1": "right_follower"},
    }
    (root / "rl_episode.json").write_text(json.dumps(meta))
    records = []
    for frame in range(4):
        observed = 100 + frame / 10
        command = (
            None
            if frame == 0
            else {
                "id": frame,
                "sent_at": observed - 0.01,
                "action": [frame / 100, 0.03],
                "source": "hold" if frame == 3 else "policy",
            }
        )
        records.append(
            {
                "frame_index": frame,
                "observed_at": observed,
                "camera_timestamps": {CAMERA: observed - 0.02},
                "feedback_timestamps": {"can1": observed - 0.01},
                "command": command,
            }
        )
    (root / "rl_provenance.jsonl").write_text("\n".join(json.dumps(row) for row in records) + "\n")
    return root


@pytest.fixture
def inputs(tmp_path):
    model = checkpoint(tmp_path / "model")
    demos = dataset(tmp_path / "demos", 2)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train_episodes": [0], "validation_episodes": [1]}))
    return {
        "demo_root": demos,
        "split_plan": split,
        "checkpoint": model,
        "output": tmp_path / "manifest.json",
        "rollout_roots": [],
    }


def test_returns_use_real_elapsed_time_and_only_observed_terminal_reward():
    targets = compute_return_targets(
        [4, 4.1, 4.4], outcome="success", terminated=True, truncated=False, time_cost_per_second=2
    )
    np.testing.assert_allclose(targets["rewards"], [-0.2, -0.6, 0])
    np.testing.assert_allclose(targets["returns"], [-0.8, -0.6, 0])
    assert targets["valid"].all()
    failed = compute_return_targets(
        [0, 0.2, 0.4], outcome="failure", terminated=True, truncated=False, failure_penalty=7
    )
    np.testing.assert_allclose(failed["returns"], [-7.4, -7.2, -7])


def test_discount_uses_seconds_and_internal_segments_do_not_inherit_terminal():
    targets = compute_return_targets(
        [0, 1, 3, 4],
        outcome="failure",
        terminated=True,
        truncated=False,
        failure_penalty=8,
        gamma_per_second=0.5,
        segment_ids=[0, 0, 1, 1],
    )
    np.testing.assert_equal(targets["valid"], [False, False, True, True])
    np.testing.assert_allclose(targets["returns"], [0, 0, -5, -8])
    np.testing.assert_allclose(targets["discounts"], [0.5, 0.25, 0.5, 0])


def test_truncation_is_not_failure_and_has_no_monte_carlo_target():
    targets = compute_return_targets(
        [0, 0.2], outcome="failure", terminated=False, truncated=True, failure_penalty=99
    )
    assert not targets["valid"].any()
    assert targets["rewards"][-1] == 0


def test_n_step_advantage_terminal_and_duration_discount():
    targets = compute_n_step_advantages(
        [1, 2, 3], [0.9, 0.8, 0], [2, 3, 4], n_steps=2, terminated=True, truncated=False
    )
    np.testing.assert_allclose(targets["advantages"], [3.68, 1.4, -1])
    assert targets["valid"].all()
    np.testing.assert_equal(targets["bootstrap_index"], [2, -1, -1])


def test_n_step_never_crosses_segment_or_fabricates_post_truncation_value():
    targets = compute_n_step_advantages(
        [1, 2], [0.8, 0.7], [2, 3], n_steps=2, terminated=False, truncated=True
    )
    assert not targets["valid"].any()
    bootstrapped = compute_n_step_advantages(
        [1, 2], [0.8, 0.7], [2, 3, 4], n_steps=2, terminated=False, truncated=True
    )
    np.testing.assert_allclose(bootstrapped["advantages"], [2.84, 1.8])
    segmented = compute_n_step_advantages(
        [1, 2], [0.8, 0], [2, 3], n_steps=2, terminated=True, truncated=False, segment_ids=[0, 1]
    )
    np.testing.assert_equal(segmented["valid"], [False, True])


@pytest.mark.parametrize("times", [[0, 0], [1, 0], [0, float("nan")]])
def test_invalid_physical_times_are_rejected(times):
    with pytest.raises(ValueError):
        compute_return_targets(times, outcome="success", terminated=True, truncated=False)


def test_demos_only_are_explicit_value_pretraining_not_policy_rl(inputs):
    with pytest.raises(ValueError, match="old demonstrations alone"):
        prepare_manifest(**inputs)
    manifest = prepare_manifest(**inputs, allow_value_pretrain=True)
    assert manifest["phase"] == "value_pretrain"
    assert not manifest["policy_data_ready"]
    assert [episode["split"] for episode in manifest["episodes"]] == ["train", "val"]
    assert load_manifest(inputs["output"], require_policy_data=False)["base_checkpoint"] == str(
        inputs["checkpoint"]
    )
    with pytest.raises(ValueError, match="Formal policy RL"):
        load_manifest(inputs["output"])


def test_manifest_keeps_original_holdout_and_excludes_uncommanded_prefix_and_hold_actor_frames(
    inputs, tmp_path
):
    paths = [
        rollout(tmp_path / name, inputs["checkpoint"], outcome)
        for name, outcome in [("s1", "success"), ("s2", "success"), ("f1", "failure"), ("f2", "failure")]
    ]
    manifest = prepare_manifest(**{**inputs, "rollout_roots": paths})
    assert load_manifest(inputs["output"])["phase"] == "policy_rl"
    demos = [episode for episode in manifest["episodes"] if episode["source"] == "demo"]
    assert [(episode["episode_index"], episode["split"]) for episode in demos] == [(0, "train"), (1, "val")]
    online = [episode for episode in manifest["episodes"] if episode["source"] == "rollout"]
    assert {episode["outcome"] for episode in online if episode["split"] == "train"} == {"success", "failure"}
    assert {episode["outcome"] for episode in online if episode["split"] == "val"} == {"success", "failure"}
    assert all(episode["valid_frame_indices"] == [1, 2, 3] for episode in online)
    assert all(episode["policy_frame_indices"] == [1, 2] for episode in online)
    assert all(episode["segment_ids"] == [-1, 0, 0, 0] for episode in online)
    assert all(len({episode["split"]}) == 1 for episode in online)


@pytest.mark.parametrize("change", ["unlabeled", "quality", "truncated", "action", "camera", "no_command"])
def test_invalid_rollout_is_rejected_instead_of_silently_training(inputs, tmp_path, change):
    root = rollout(tmp_path / "bad", inputs["checkpoint"], "success")
    sidecar = root / "rl_episode.json"
    meta = json.loads(sidecar.read_text())
    if change == "unlabeled":
        meta["outcome"] = "unlabeled"
    elif change == "quality":
        meta["quality"] = {"valid": False, "error": "control fault"}
    elif change == "truncated":
        meta.update(terminated=False, truncated=True)
    elif change == "camera":
        meta["camera_keys"] = []
    else:
        file = root / "rl_provenance.jsonl"
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        if change == "action":
            rows[1]["command"]["action"][0] = 5
        else:
            for row in rows:
                row["command"] = None
        file.write_text("\n".join(json.dumps(row) for row in rows))
    sidecar.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        prepare_manifest(**{**inputs, "rollout_roots": [root]}, allow_value_pretrain=True)


def test_same_contract_prior_policy_rollouts_are_supported(inputs, tmp_path):
    previous = checkpoint(tmp_path / "previous_policy")
    roots = [
        rollout(tmp_path / name, previous, outcome)
        for name, outcome in [("success", "success"), ("failure", "failure")]
    ]
    manifest = prepare_manifest(**{**inputs, "rollout_roots": roots})
    assert {
        episode["source_checkpoint"] for episode in manifest["episodes"] if episode["source"] == "rollout"
    } == {str(previous)}
    load_manifest(inputs["output"])


def test_changed_labels_and_frame_data_are_detected(inputs, tmp_path):
    roots = [
        rollout(tmp_path / name, inputs["checkpoint"], outcome)
        for name, outcome in [("success", "success"), ("failure", "failure")]
    ]
    prepare_manifest(**{**inputs, "rollout_roots": roots})
    sidecar = roots[0] / "rl_episode.json"
    original = sidecar.read_text()
    changed = json.loads(original)
    changed["outcome"] = "failure"
    sidecar.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="provenance or outcome changed"):
        load_manifest(inputs["output"])
    sidecar.write_text(original)
    file = inputs["demo_root"] / "data/chunk-000/file-000.parquet"
    file.write_bytes(file.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="frame data changed"):
        load_manifest(inputs["output"])


def test_manifest_cannot_reassign_original_validation_episode(inputs):
    manifest = prepare_manifest(**inputs, allow_value_pretrain=True)
    manifest["episodes"][1]["split"] = "train"
    inputs["output"].write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="holdout would leak"):
        load_manifest(inputs["output"], require_policy_data=False)


def test_original_split_overlap_is_rejected(inputs):
    inputs["split_plan"].write_text(json.dumps({"train_episodes": [0, 1], "validation_episodes": [1]}))
    with pytest.raises(ValueError, match="overlap"):
        prepare_manifest(**inputs, allow_value_pretrain=True)


@pytest.mark.parametrize("change", ["left_arm", "stale_camera", "nan_feedback", "future_feedback", "human"])
def test_import_checks_actual_right_arm_timing_and_autonomous_source(inputs, tmp_path, change):
    root = rollout(tmp_path / "bad_provenance", inputs["checkpoint"], "success")
    if change == "left_arm":
        path = root / "rl_episode.json"
        meta = json.loads(path.read_text())
        meta.update(arm_channels=["can0"], arm_roles={"can0": "left_follower"})
        path.write_text(json.dumps(meta))
    else:
        path = root / "rl_provenance.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if change == "stale_camera":
            rows[1]["camera_timestamps"][CAMERA] -= 1
        elif change == "nan_feedback":
            rows[1]["feedback_timestamps"]["can1"] = float("nan")
        elif change == "future_feedback":
            rows[1]["feedback_timestamps"]["can1"] += 1
        else:
            rows[1]["command"]["source"] = "human"
        path.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError):
        prepare_manifest(**{**inputs, "rollout_roots": [root]}, allow_value_pretrain=True)


def test_rollout_uses_provenance_time_and_rejects_divergent_clock(inputs, tmp_path):
    roots = [
        rollout(tmp_path / name, inputs["checkpoint"], outcome)
        for name, outcome in [("success", "success"), ("failure", "failure")]
    ]
    path = roots[0] / "rl_provenance.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[2]["observed_at"] += 0.01
    path.write_text("\n".join(json.dumps(row) for row in rows))
    manifest = prepare_manifest(**{**inputs, "rollout_roots": roots})
    online = next(episode for episode in manifest["episodes"] if episode["episode_id"] == "success")
    assert online["frame_times"] == pytest.approx([0, 0.1, 0.21, 0.3])
    inputs["output"].unlink()
    rows[1]["observed_at"] += 0.08
    path.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError, match="diverges"):
        prepare_manifest(**{**inputs, "rollout_roots": roots})


def test_explicit_skip_quarantines_bad_rollout_with_an_auditable_reason(inputs, tmp_path):
    roots = [
        rollout(tmp_path / name, inputs["checkpoint"], outcome)
        for name, outcome in [("success", "success"), ("failure", "failure"), ("unfinished", "unlabeled")]
    ]
    with pytest.raises(ValueError, match="explicitly labelled"):
        prepare_manifest(**{**inputs, "rollout_roots": roots})
    manifest = prepare_manifest(**{**inputs, "rollout_roots": roots}, skip_invalid_rollouts=True)
    assert {episode["episode_id"] for episode in manifest["episodes"] if episode["source"] == "rollout"} == {
        "success",
        "failure",
    }
    assert manifest["skip_invalid_rollouts"] is True
    assert manifest["rejected_rollouts"] == [
        {
            "sidecar": str(roots[2] / "rl_episode.json"),
            "reason": f"Rollout must be explicitly labelled success/failure: {roots[2] / 'rl_episode.json'}",
            "error_type": "ValueError",
        }
    ]
    assert load_manifest(inputs["output"])["policy_data_ready"]


def test_skipping_bad_rollouts_does_not_authorize_policy_rl_without_new_success_and_failure(inputs, tmp_path):
    root = rollout(tmp_path / "invalid", inputs["checkpoint"], "failure")
    path = root / "rl_episode.json"
    meta = json.loads(path.read_text())
    meta["quality"] = {"valid": False, "error": "feedback lost"}
    path.write_text(json.dumps(meta))
    args = {**inputs, "rollout_roots": [root], "skip_invalid_rollouts": True}
    with pytest.raises(ValueError, match="both success and failure"):
        prepare_manifest(**args)
    manifest = prepare_manifest(**args, allow_value_pretrain=True)
    assert not any(episode["source"] == "rollout" for episode in manifest["episodes"])
    assert "Invalid-quality" in manifest["rejected_rollouts"][0]["reason"]
    with pytest.raises(ValueError, match="Formal policy RL"):
        load_manifest(inputs["output"])


def test_training_feedback_filter_excludes_stale_tail_without_changing_episode_or_labels(inputs, tmp_path):
    paths = [
        rollout(tmp_path / name, inputs["checkpoint"], outcome)
        for name, outcome in [("stale_success", "success"), ("fresh_failure", "failure")]
    ]
    provenance = paths[0] / "rl_provenance.jsonl"
    records = [json.loads(line) for line in provenance.read_text().splitlines()]
    records[2]["feedback_timestamps"]["can1"] = records[2]["observed_at"] - 0.2
    records[3]["feedback_timestamps"]["can1"] = records[3]["observed_at"] - 0.45
    provenance.write_text("\n".join(json.dumps(row) for row in records) + "\n")
    before = {path: path.read_bytes() for path in [paths[0] / "rl_episode.json", provenance]}
    manifest = prepare_manifest(**{**inputs, "rollout_roots": paths})
    episode = next(item for item in manifest["episodes"] if item["dataset_root"] == str(paths[0].resolve()))
    assert episode["frames"] == 4
    assert episode["outcome"] == "success" and episode["terminated"] and not episode["truncated"]
    np.testing.assert_allclose(episode["frame_times"], [0, 0.1, 0.2, 0.3])
    assert episode["segment_ids"] == [-1, 0, 0, 0]
    assert episode["valid_frame_indices"] == [1]
    assert episode["policy_frame_indices"] == [1]
    quality = episode["training_quality_filter"]
    assert quality["max_feedback_age_seconds"] == 0.1
    assert quality["excluded_feedback_frame_indices"] == [2, 3]
    assert quality["excluded_valid_frames"] == 2
    assert quality["excluded_policy_frames"] == 1
    # Human terminal reward still propagates through the known physical timeline;
    # only supervised observations/actions, not the episode outcome, are filtered.
    returns = compute_return_targets(
        episode["frame_times"],
        outcome=episode["outcome"],
        terminated=True,
        truncated=False,
        segment_ids=episode["segment_ids"],
    )
    assert returns["valid"][1]
    np.testing.assert_allclose(returns["returns"][1], -0.2)
    assert all(path.read_bytes() == content for path, content in before.items())
    assert load_manifest(inputs["output"])["episodes"] == manifest["episodes"]


def test_filtering_first_actual_command_does_not_move_original_segment_boundary(inputs, tmp_path):
    paths = [
        rollout(tmp_path / name, inputs["checkpoint"], outcome)
        for name, outcome in [("first_stale", "success"), ("other", "failure")]
    ]
    provenance = paths[0] / "rl_provenance.jsonl"
    records = [json.loads(line) for line in provenance.read_text().splitlines()]
    records[1]["feedback_timestamps"]["can1"] = records[1]["observed_at"] - 0.2
    provenance.write_text("\n".join(json.dumps(row) for row in records) + "\n")
    manifest = prepare_manifest(**{**inputs, "rollout_roots": paths})
    episode = next(item for item in manifest["episodes"] if item["dataset_root"] == str(paths[0].resolve()))
    assert episode["valid_frame_indices"] == [2, 3]
    assert episode["policy_frame_indices"] == [2]
    assert episode["segment_ids"] == [-1, 0, 0, 0]
    assert episode["training_quality_filter"]["first_original_command_frame"] == 1


@pytest.mark.parametrize("age, rejected", [(0.1, False), (0.1001, False), (0.5001, True)])
def test_training_filter_does_not_change_half_second_hard_rejection(inputs, tmp_path, age, rejected):
    paths = [
        rollout(tmp_path / name, inputs["checkpoint"], outcome)
        for name, outcome in [("threshold", "success"), ("other", "failure")]
    ]
    provenance = paths[0] / "rl_provenance.jsonl"
    records = [json.loads(line) for line in provenance.read_text().splitlines()]
    records[2]["feedback_timestamps"]["can1"] = records[2]["observed_at"] - age
    provenance.write_text("\n".join(json.dumps(row) for row in records) + "\n")
    if rejected:
        with pytest.raises(ValueError, match="feedback"):
            prepare_manifest(**{**inputs, "rollout_roots": paths})
    else:
        manifest = prepare_manifest(**{**inputs, "rollout_roots": paths})
        episode = next(
            item for item in manifest["episodes"] if item["dataset_root"] == str(paths[0].resolve())
        )
        assert (2 in episode["valid_frame_indices"]) == (age <= 0.1)


@pytest.mark.parametrize("change", ["threshold", "excluded_indices"])
def test_manifest_rechecks_training_quality_filter(inputs, tmp_path, change):
    paths = [
        rollout(tmp_path / name, inputs["checkpoint"], outcome)
        for name, outcome in [("success", "success"), ("failure", "failure")]
    ]
    manifest = prepare_manifest(**{**inputs, "rollout_roots": paths})
    if change == "threshold":
        manifest["training_quality_filter"]["max_feedback_age_seconds"] = 0.2
    else:
        episode = next(item for item in manifest["episodes"] if item["source"] == "rollout")
        episode["training_quality_filter"]["excluded_feedback_frame_indices"] = [2]
    inputs["output"].write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="quality"):
        load_manifest(inputs["output"])
