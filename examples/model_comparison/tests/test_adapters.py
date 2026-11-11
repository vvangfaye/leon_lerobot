from __future__ import annotations

import json
import socket
import struct
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from comparison.bootstrap import cosmos_runtime_libraries
from comparison.contracts import (
    Prediction,
    g05_joint_chunk,
    observation,
    require_g05_action_tokens,
    xr_absolute_eef,
    xr_relative_actions,
)
from comparison.dataset import Archive, read_json, source_digest, split_episodes, write_json
from comparison.native_worker import create_run_directory, weights_only_saver
from comparison.offline import RequestKinematics
from comparison.prepare import prepare_bundle, xr_statistics, xr_trajectory
from comparison.recipes import configure_g05_inference, g05_overrides, xr_overrides
from comparison.transport import MAX_BYTES, receive, request, serve


def test_weights_only_saver_retains_model_and_metadata():
    def capture(output, **state):
        return output, state

    model = object()
    output, state = weights_only_saver(capture)(
        "run", model=model, optimizer=object(), scheduler=object(), step=1000
    )
    assert output == "run"
    assert state == {"model": model, "optimizer": None, "scheduler": None, "step": 1000}


def test_g05_native_gripper_noop_holds_measured_width():
    state = np.array([0.1] * 7 + [0.037], dtype=np.float32)
    arm = np.full((32, 7), 0.2, dtype=np.float32)
    parts = {"right_arm": arm, "right_gripper": np.full((32, 1), -100.0)}
    actions = g05_joint_chunk(parts, state, {"right_gripper"}, allow_gripper_hold=True)
    np.testing.assert_array_equal(actions[:, :7], arm)
    np.testing.assert_array_equal(actions[:, 7], np.full(32, state[7]))
    with pytest.raises(ValueError, match="gripper-noop"):
        g05_joint_chunk(parts, state, {"right_gripper"}, allow_gripper_hold=False)
    with pytest.raises(ValueError, match="right arm"):
        g05_joint_chunk(parts, state, {"right_control"}, allow_gripper_hold=True)
    with pytest.raises(ValueError, match="right gripper"):
        g05_joint_chunk({"right_arm": arm}, state, set(), allow_gripper_hold=True)
    parts["right_gripper"] = np.full((32, 1), 0.05)
    predicted = g05_joint_chunk(parts, state, set(), allow_gripper_hold=True)
    np.testing.assert_allclose(predicted[:, 7], 0.05)


def test_xr_pose_round_trip_in_rotated_tool_frame(kinematics):
    state = np.array([0.2, -0.1, 0.3, 0.2, 0.4, -0.3, 0.1, 0.04], dtype=np.float32)
    targets = np.tile(state, (4, 1))
    targets[:, :6] += np.arange(4)[:, None] * 0.01
    targets[:, 7] += 0.005
    packed = xr_relative_actions(state, targets, kinematics)
    restored = xr_absolute_eef(packed, state, kinematics)
    for target, result in zip(targets, restored, strict=True):
        position, rotation = kinematics.pose(target[:7])
        np.testing.assert_allclose(result[:3], position, atol=1e-6)
        actual_rotation = np.column_stack((result[3:6], result[6:9], np.cross(result[3:6], result[6:9])))
        np.testing.assert_allclose(actual_rotation, rotation, atol=1e-6)
        assert result[-1] == pytest.approx(target[-1] * 20 - 1)
    assert not packed[:, :8].any()
    assert not packed[:, 15:].any()


def test_request_fk_rejects_wrong_anchor():
    fk = RequestKinematics()
    state = np.zeros(8, dtype=np.float32)
    fk.set_request(state, np.zeros(3), np.eye(3))
    with pytest.raises(ValueError, match="anchor"):
        fk.pose(np.ones(7))
    with pytest.raises(ValueError, match="proper rotation"):
        fk.set_request(state, np.zeros(3), np.zeros((3, 3)))


def test_split_rejects_leakage():
    with pytest.raises(ValueError, match="disjoint"):
        split_episodes(3, {"train_episodes": [0, 1], "validation_episodes": [1, 2]})
    with pytest.raises(ValueError, match="disjoint"):
        split_episodes(3, {"train_episodes": [0], "validation_episodes": [1]})


def test_export_and_normalization_preserve_split_and_source(dataset, tmp_path, kinematics):
    source = Archive(dataset)
    before = source_digest(source)
    plan = tmp_path / "split.json"
    write_json(plan, {"train_episodes": [0, 2], "validation_episodes": [1]})
    bundle = tmp_path / "bundle"
    manifest = prepare_bundle(dataset, bundle, plan, kinematics)
    assert source_digest(source) == before
    assert manifest["train_frames"] == 72
    assert manifest["validation_frames"] == 36
    train, val = Archive(bundle / "lerobot/train"), Archive(bundle / "lerobot/val")
    assert len(train.rows) == 2 and len(val.rows) == 1
    np.testing.assert_array_equal(train.episode(1).action, source.episode(2).action)
    np.testing.assert_array_equal(val.episode(0).state, source.episode(1).state)
    expected = xr_statistics([xr_trajectory(source.episode(i), kinematics) for i in [0, 2]])
    assert read_json(bundle / "xiaomi/normalization.json") == expected
    trajectory = read_json(bundle / "xiaomi/val/episode_000001.json")
    assert Path(trajectory["observations"]["ego"][0]["path"]).is_file()
    assert np.asarray(trajectory["proprios"]["right_ee_rotm"]).shape == (36, 9)
    with pytest.raises(FileExistsError):
        prepare_bundle(dataset, bundle, plan, kinematics)


def test_explicit_model_recipes(dataset, tmp_path, kinematics):
    plan = tmp_path / "split.json"
    write_json(plan, {"train_episodes": [0, 2], "validation_episodes": [1]})
    bundle = tmp_path / "bundle"
    prepare_bundle(dataset, bundle, plan, kinematics)
    g05 = g05_overrides(bundle, Path("weights.pt"), tmp_path / "train", 2, 1)
    assert list(g05["data"]["processors"]) == ["nero_right"]
    shapes = g05["data"]["processors"]["nero_right"]["shape_meta"]
    assert [(x["key"], x["start_index"], x["raw_shape"]) for x in shapes["action"]] == [
        ("right_arm", 0, 7),
        ("right_gripper", 7, 1),
    ]
    assert g05["data"]["val_set_proportion"] == 0
    assert g05["model"]["max_epochs"] is None
    assert not g05["model"]["model_weights_to_bf16"]
    xr = xr_overrides(bundle, Path("weights.pt"), tmp_path / "train", 2, 1)
    assert xr["data"]["type"] == "NeroDataModule"
    assert xr["trainer"]["scheduler"]["params"]["num_warmup_steps"] == 1
    assert xr["trainer"]["optimizer"]["params"]["lr"] == 1.0
    assert np.asarray(xr["data"]["params"]["train_datasets"]["mean"]).shape == (30, 60)


def test_bad_observation_is_rejected():
    cameras = {name: np.zeros((20, 20, 3), dtype=np.uint8) for name in ("head", "left", "right")}
    with pytest.raises(ValueError, match="non-finite"):
        observation(np.full(8, np.nan), cameras, "task")
    with pytest.raises(ValueError, match="camera roles"):
        observation(np.zeros(8), {"head": cameras["head"]}, "task")


def test_g05_empty_ar_output_cannot_become_a_mean_pose():
    for invalid in (None, [], [np.array([])], [np.array([0])]):
        with pytest.raises(ValueError, match="no decoded action tokens"):
            require_g05_action_tokens(invalid)
    require_g05_action_tokens([np.array([249000, 249001])])


@pytest.mark.parametrize("decoder", ["ar", "fm"])
def test_g05_inference_executes_only_the_selected_action_branch(decoder):
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({"model": {"model_arch": {}}})
    configure_g05_inference(cfg, decoder, "fp32")
    assert cfg.model.model_arch.continuous_action is (decoder == "fm")
    assert cfg.model.model_arch.discrete_action is (decoder == "ar")


def test_oversized_transport_rejected():
    left, right = socket.socketpair()
    try:
        left.sendall(struct.pack("!I", MAX_BYTES + 1))
        with pytest.raises(ValueError, match="size limit"):
            receive(right)
    finally:
        left.close()
        right.close()


def test_live_transport_round_trip():
    stop = threading.Event()
    with socket.socket() as temporary:
        temporary.bind(("127.0.0.1", 0))
        port = temporary.getsockname()[1]
    ready = threading.Event()

    def predict(payload):
        ready.set()
        return Prediction(payload["state"][None], "joint", 0.25, "g05")

    thread = threading.Thread(target=serve, args=(predict, port, stop), daemon=True)
    thread.start()
    import time

    for _ in range(100):
        try:
            result = request(port, {"state": np.arange(8, dtype=np.float32)})
            break
        except ConnectionRefusedError:
            time.sleep(0.01)
    else:
        pytest.fail("Server did not become ready")
    stop.set()
    thread.join(2)
    assert ready.is_set()
    np.testing.assert_array_equal(result.actions, np.arange(8)[None])
    assert result.model == "g05" and result.seconds == 0.25


def test_cli_preserves_virtualenv_python_path(tmp_path):
    executable = tmp_path / "venv/bin/python"
    executable.parent.mkdir(parents=True)
    executable.symlink_to(sys.executable)
    processor = tmp_path / "processor"
    processor.mkdir()
    cli = Path(__file__).resolve().parents[1] / "run.py"
    output = subprocess.check_output(
        [
            sys.executable,
            str(cli),
            "predict",
            "--model",
            "g05",
            "--python",
            str(executable),
            "--checkpoint",
            str(tmp_path / "model.pt"),
            "--processor",
            "processor",
            "--output",
            str(tmp_path / "prediction"),
            "--print-command",
        ],
        text=True,
        cwd=tmp_path,
    )
    command = json.loads(output)
    assert command[0] == str(executable)
    assert command[command.index("--processor") + 1] == str(processor)


def test_training_output_is_shared_only_between_distributed_ranks(tmp_path, monkeypatch):
    output = tmp_path / "run"
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    assert create_run_directory(output)
    monkeypatch.setenv("RANK", "1")
    assert not create_run_directory(output)
    monkeypatch.setenv("WORLD_SIZE", "1")
    with pytest.raises(FileExistsError):
        create_run_directory(output)


@pytest.mark.parametrize("model", ["g05", "cosmos"])
def test_native_training_launcher_initializes_single_rank(tmp_path, model):
    cli = Path(__file__).resolve().parents[1] / "run.py"
    result = subprocess.check_output(
        [
            sys.executable,
            str(cli),
            "train",
            "--model",
            model,
            "--checkpoint",
            str(tmp_path / "weights.pt"),
            "--output",
            str(tmp_path / "run"),
            "--python",
            sys.executable,
            "--print-command",
        ],
        text=True,
    )
    command = json.loads(result)
    assert command[1:5] == ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1"]


def test_cuda_wheel_exposes_the_name_expected_by_native_loader(tmp_path):
    env = tmp_path / "env"
    binary = env / "lib/python3.10/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"fixture")
    folder = cosmos_runtime_libraries(env / "bin/python", tmp_path / "outputs")
    assert (folder / "libcudart.so").resolve() == binary.resolve()
    assert cosmos_runtime_libraries(env / "bin/python", tmp_path / "outputs") == folder
