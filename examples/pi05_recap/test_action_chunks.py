"""Raw macro-action contracts: predictions are not proof of real execution."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from .action_chunks import reconstruct_action_chunks

NAMES = ["joint1.pos", "gripper.pos"]
CAMERA = "observation.images.head"


def _write(path: Path, value) -> None:
    path.write_text(json.dumps(value))


def fixture(tmp_path: Path, *, legacy: bool = False, stop_step: int = 50) -> Path:
    root, checkpoint = tmp_path / "rollout", tmp_path / "model"
    (root / "data/chunk-000").mkdir(parents=True)
    checkpoint.mkdir()
    _write(
        checkpoint / "config.json",
        {
            "type": "pi05",
            "chunk_size": 50,
            "n_action_steps": 50,
            "action_feature_names": NAMES,
            "input_features": {CAMERA: {"shape": [3, 8, 8]}, "observation.state": {"shape": [2]}},
            "rtc_config": None,
            "rtc_training_max_delay": 0,
        },
    )
    points = np.column_stack([np.arange(51) / 1000, np.full(51, 0.03)])
    durations = np.full(50, 1 / 30)
    start = 100.11
    commands = [
        {
            "id": i + 1,
            "sent_at": start + i / 30 + 0.001,
            "action": points[i].tolist(),
            "source": "policy",
            **({} if legacy else {"chunk_id": 1}),
        }
        for i in range(stop_step + 1)
    ]
    rows, records = [], []
    for i in range(65):
        observed = 100 + i / 30
        command = next((dict(c) for c in reversed(commands) if c["sent_at"] <= observed), None)
        if command and observed > commands[-1]["sent_at"] + 0.01:
            command["source"] = "hold"
        state = [0.0, 0.03]
        rows.append(
            {
                "frame_index": i,
                "episode_index": 0,
                "observation.elapsed": i / 30,
                "observation.state": state,
                "action": command["action"] if command else state,
            }
        )
        records.append(
            {
                "frame_index": i,
                "observed_at": observed,
                "camera_timestamps": {CAMERA: observed - 0.01},
                "feedback_timestamps": {"can1": observed - 0.01},
                "command": command,
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), root / "data/chunk-000/file-000.parquet")
    (root / "rl_provenance.jsonl").write_text("".join(json.dumps(v) + "\n" for v in records))
    _write(
        root / "rl_episode.json",
        {
            "episode_id": "one",
            "frames": len(records),
            "checkpoint": str(checkpoint),
            "action_names": NAMES,
            "camera_keys": [CAMERA],
            "arm_channels": ["can1"],
            "config": {"space": "joint"},
            "quality": {"valid": True},
            "assisted": False,
            "outcome": "success",
            "terminated": True,
            "truncated": False,
        },
    )
    chunk = {"at": 0.1, "inference_ms": 10, "predicted_actions": points[1:].tolist()}
    if not legacy:
        chunk.update(
            {
                "schema_version": 1,
                "chunk_id": 1,
                "observation": {
                    **{k: v for k, v in records[0].items() if k != "command"},
                    "state": rows[0]["observation.state"],
                },
                "plan": {
                    "points": points.tolist(),
                    "durations": durations.tolist(),
                    "clamped": False,
                    "action_domain": "velocity_limited_interpolation",
                },
                "execution": {
                    "started_at": start,
                    "ended_at": commands[-1]["sent_at"],
                    "completed": stop_step == 50,
                    "first_command_id": 1,
                    "last_command_id": stop_step + 1,
                    "commands": commands,
                },
            }
        )
    _write(root / "inference.json", {"checkpoint": str(checkpoint), "chunks": [chunk]})
    return root


def _change_chunk(root: Path, change) -> None:
    path = root / "inference.json"
    value = json.loads(path.read_text())
    change(value["chunks"][0])
    _write(path, value)


def _first(root: Path, **kwargs) -> dict:
    return reconstruct_action_chunks(root, **kwargs)["chunks"][0]


def test_complete_unclamped_plan_uses_exact_input_and_preserves_actual_actions(tmp_path):
    root = fixture(tmp_path)
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
    result = reconstruct_action_chunks(root)
    chunk = result["chunks"][0]
    assert chunk["strict_supervision_valid"] and chunk["supervision_valid"]
    assert chunk["complete"] and chunk["executed_mask"].all()
    assert chunk["observation_frame_index"] == 0
    assert chunk["execution_end_frame_index"] == 54
    assert not chunk["audit_only"] and not chunk["observation_anchor"]["estimated"]
    assert chunk["raw_actions"].shape == (50, 2)
    assert result["summary"]["strict_supervision_chunks"] == 1
    assert before == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before}


def test_partial_execution_never_supervises_unexecuted_raw_tail(tmp_path):
    chunk = _first(fixture(tmp_path, stop_step=15))
    assert chunk["execution_valid"] and not chunk["complete"]
    assert 0 < chunk["executed_mask"].sum() < 15
    assert not chunk["executed_mask"][15:].any()
    assert not chunk["supervision_valid"]
    assert "tail" in " ".join(chunk["rejection_reasons"])


def test_legacy_estimation_is_explicit_and_always_audit_only(tmp_path):
    root = fixture(tmp_path, legacy=True)
    conservative = _first(root)
    assert not conservative["supervision_valid"] and not conservative["executed_mask"].any()
    estimated = _first(root, allow_legacy_timestamp_estimate=True, legacy_rpc_overhead_seconds=0)
    assert estimated["complete"] and estimated["executed_mask"].all()
    assert estimated["observation_anchor"]["estimated"]
    assert estimated["audit_only"] and not estimated["strict_supervision_valid"]
    assert not estimated["supervision_valid"]


@pytest.mark.parametrize(
    "mutate,reason",
    [
        (lambda c: c["observation"].update(observed_at=100.03), "input time"),
        (lambda c: c["observation"].update(state=[0.01, 0.03]), "input state"),
        (
            lambda c: c["observation"]["camera_timestamps"].update({CAMERA: 99.98}),
            "camera_timestamps differs",
        ),
        (lambda c: c["plan"].update(clamped=True), "unclamped"),
        (lambda c: c["plan"]["points"][20].__setitem__(0, 0.04), "endpoints differ"),
        (lambda c: c["plan"]["durations"].__setitem__(20, 0.1), "timing differs"),
        (lambda c: c["execution"].update(ended_at=100.5), "outside their claimed"),
        (lambda c: c["execution"].update(last_command_id=1000), "command IDs disagree"),
        (lambda c: c.update(predicted_actions=[]), "finite shape"),
        (lambda c: c["predicted_actions"][0].__setitem__(1, 0.11), "clamping"),
    ],
)
def test_invalid_strict_contracts_are_rejected(tmp_path, mutate, reason):
    root = fixture(tmp_path)
    _change_chunk(root, mutate)
    chunk = _first(root)
    assert not chunk["supervision_valid"]
    assert reason in " ".join(chunk["rejection_reasons"])


def test_truncated_or_unlabeled_episode_cannot_become_actor_data(tmp_path):
    root = fixture(tmp_path)
    path = root / "rl_episode.json"
    episode = json.loads(path.read_text())
    episode.update(outcome="unlabeled", terminated=False, truncated=True)
    _write(path, episode)
    chunk = _first(root)
    assert chunk["complete"] and not chunk["supervision_valid"]


def test_false_completion_of_stationary_tail_requires_full_execution_time(tmp_path):
    root = fixture(tmp_path, stop_step=15)
    _change_chunk(root, lambda c: c["execution"].update(completed=True))
    chunk = _first(root)
    assert not chunk["supervision_valid"]
    assert "full duration" in " ".join(chunk["rejection_reasons"])


def test_actual_commands_cannot_be_silently_clamped(tmp_path):
    root = fixture(tmp_path)
    path = root / "rl_provenance.jsonl"
    records = [json.loads(x) for x in path.read_text().splitlines()]
    rows = pq.read_table(root / "data/chunk-000/file-000.parquet").to_pylist()
    for row, record in zip(rows, records, strict=True):
        if record["command"] and record["command"]["id"] == 20:
            record["command"]["action"][0] = 0.015
            row["action"][0] = 0.015
    path.write_text("".join(json.dumps(v) + "\n" for v in records))
    pq.write_table(pa.Table.from_pylist(rows), root / "data/chunk-000/file-000.parquet")
    _change_chunk(root, lambda c: c["execution"]["commands"][19]["action"].__setitem__(0, 0.015))
    chunk = _first(root)
    assert not chunk["supervision_valid"]
    assert "do not follow" in " ".join(chunk["rejection_reasons"])


def test_different_behavior_checkpoint_or_chunk_size_is_rejected(tmp_path):
    root = fixture(tmp_path)
    with pytest.raises(ValueError, match="different behavior checkpoint"):
        reconstruct_action_chunks(root, expected_checkpoint=tmp_path / "another")
    with pytest.raises(ValueError, match="raw-chunk contract"):
        reconstruct_action_chunks(root, chunk_size=49)


def test_elapsed_and_absolute_clock_drift_is_rejected(tmp_path):
    root = fixture(tmp_path)
    path = root / "data/chunk-000/file-000.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[-1]["observation.elapsed"] += 0.051
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(ValueError, match="clocks disagree"):
        reconstruct_action_chunks(root)


def test_empty_predictions_are_not_zero_action_examples(tmp_path):
    root = fixture(tmp_path)
    path = root / "inference.json"
    value = json.loads(path.read_text())
    value["chunks"] = []
    _write(path, value)
    result = reconstruct_action_chunks(root)
    assert result["chunks"] == [] and result["summary"]["strict_supervision_chunks"] == 0


def test_complete_owner_log_does_not_need_endpoint_in_thirty_hz_frame_sample(tmp_path):
    root = fixture(tmp_path)
    path = root / "rl_provenance.jsonl"
    records = [json.loads(x) for x in path.read_text().splitlines()]
    rows = pq.read_table(root / "data/chunk-000/file-000.parquet").to_pylist()
    # Recording can miss the last SDK update while its exact post-send event
    # still exists in execution.commands. Keep the last real observation only
    # 10 ms before that update; never manufacture a future end-state frame.
    keep = 54
    records, rows = records[:keep], rows[:keep]
    path.write_text("".join(json.dumps(v) + "\n" for v in records))
    pq.write_table(pa.Table.from_pylist(rows), root / "data/chunk-000/file-000.parquet")
    episode = json.loads((root / "rl_episode.json").read_text())
    episode["frames"] = keep
    _write(root / "rl_episode.json", episode)
    chunk = _first(root)
    assert chunk["supervision_valid"] and chunk["complete"]
    assert chunk["execution_end_frame_index"] is None
    assert chunk["command_evidence"] == "complete_post_send_execution_log"


def test_complete_owner_log_must_match_the_frame_sampled_command(tmp_path):
    root = fixture(tmp_path)
    _change_chunk(root, lambda c: c["execution"]["commands"][20]["action"].__setitem__(0, 0.018))
    chunk = _first(root)
    assert not chunk["supervision_valid"]
    assert "provenance disagrees" in " ".join(chunk["rejection_reasons"])


def test_complete_log_cannot_skip_actual_command_ids(tmp_path):
    root = fixture(tmp_path)
    _change_chunk(root, lambda c: c["execution"]["commands"].pop(20))
    chunk = _first(root)
    assert not chunk["supervision_valid"]
    assert "command IDs disagree" in " ".join(chunk["rejection_reasons"])


def test_strict_metadata_without_complete_actual_log_is_rejected(tmp_path):
    root = fixture(tmp_path)
    _change_chunk(root, lambda c: c["execution"].pop("commands"))
    chunk = _first(root)
    assert not chunk["supervision_valid"]
    assert "complete actual command log" in " ".join(chunk["rejection_reasons"])


def test_small_capture_lock_delay_does_not_make_good_clock_alignment_invalid(tmp_path):
    root = fixture(tmp_path)
    path = root / "data/chunk-000/file-000.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[20]["observation.elapsed"] -= 0.02
    pq.write_table(pa.Table.from_pylist(rows), path)
    result = reconstruct_action_chunks(root)
    assert result["chunks"][0]["supervision_valid"]
    assert result["clock_alignment_error_seconds"] == pytest.approx(0.02)


def test_stationary_tail_endpoint_does_not_prove_unexecuted_time_was_covered(tmp_path):
    root = fixture(tmp_path, stop_step=15)
    path = root / "rl_provenance.jsonl"
    records = [json.loads(x) for x in path.read_text().splitlines()]
    rows = pq.read_table(root / "data/chunk-000/file-000.parquet").to_pylist()
    for row, record in zip(rows, records, strict=True):
        row["action"][0] = 0
        if record["command"]:
            record["command"]["action"][0] = 0
    path.write_text("".join(json.dumps(v) + "\n" for v in records))
    pq.write_table(pa.Table.from_pylist(rows), root / "data/chunk-000/file-000.parquet")

    def mutate(chunk):
        for action in chunk["predicted_actions"]:
            action[0] = 0
        for point in chunk["plan"]["points"]:
            point[0] = 0
        for command in chunk["execution"]["commands"]:
            command["action"][0] = 0
        chunk["execution"].update(completed=True, ended_at=100.11 + 50 / 30 + 0.001)

    _change_chunk(root, mutate)
    chunk = _first(root)
    assert not chunk["supervision_valid"]
    assert "full duration" in " ".join(chunk["rejection_reasons"])
