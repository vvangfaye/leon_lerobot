from __future__ import annotations

import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from comparison.bootstrap import DIRECTORIES
from comparison.contracts import CAMERAS, JOINT_NAMES, NeroKinematics, Prediction
from comparison.deployment import NativePolicyProcess, joint_actions, prepare_deployment, validate_deployment


def make_deployment(tmp_path: Path, model: str) -> Path:
    root = tmp_path / "models"
    (root / "upstream" / DIRECTORIES[model]).mkdir(parents=True)
    executable = root / "envs" / model / "bin/python"
    executable.parent.mkdir(parents=True)
    executable.symlink_to(sys.executable)
    bundle = root / "data"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(
        json.dumps(
            {
                "robot": "nero",
                "side": "right",
                "fps": 30,
                "action_names": JOINT_NAMES,
                "cameras": list(CAMERAS),
                "task_instructions": ["put it in the tray"],
                "source_digest": "fixture",
            }
        )
    )
    run = root / "run"
    run.mkdir()
    if model == "xiaomi":
        weights = run / "last.ckpt"
        (run / "config.py").write_text("fixture = True\n")
        (bundle / "xiaomi").mkdir()
        (bundle / "xiaomi/normalization.json").write_text("{}")
        (root / "weights/qwen3-vl-processor").mkdir(parents=True)
    elif model == "g05":
        (run / "checkpoints").mkdir()
        weights = run / "checkpoints/step_1000.pt"
        (run / ".hydra").mkdir()
        (run / ".hydra/config.yaml").write_text("fixture: true\n")
        (run / "dataset_stats.json").write_text("{}")
        (run / "action_tokenizer.pt").write_bytes(b"fixture")
        (run / "hf_processor").mkdir()
    else:
        weights = run / "model.pt"
        (bundle / "cosmos").mkdir()
        (bundle / "cosmos/dataset_statistics.json").write_text("{}")
        (bundle / "cosmos/t5_embeddings.pkl").write_bytes(b"fixture")
        (root / "weights/cosmos-assets/tokenizer").mkdir(parents=True)
        (root / "weights/cosmos-assets/tokenizer/tokenizer.pth").write_bytes(b"fixture")
    weights.write_bytes(b"test checkpoint; never loaded")
    warmup = tmp_path / "warmup.npz"
    sample = payload()
    np.savez_compressed(
        warmup,
        state=sample["state"],
        task=np.asarray(sample["task"]),
        **{key.removeprefix("observation.images."): value for key, value in sample["images"].items()},
    )
    output = tmp_path / "deployment"
    prepare_deployment(model, weights, output, root, bundle, warmup_request=warmup)
    return output


def fake_server(policy: NativePolicyProcess, delay: float = 0, model: str | None = None) -> None:
    def command() -> tuple[list[str], dict[str, str]]:
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        return [
            sys.executable,
            str(Path(__file__).with_name("native_server_fixture.py")),
            "--model",
            model or policy.model,
            "--port",
            str(policy.port),
            "--delay",
            str(delay),
            "--calls-file",
            str(policy.path / "test_calls.txt"),
        ], environment

    policy.server_command = command


def payload() -> dict:
    return {
        "op": "predict",
        "state": np.array([0.1, -0.2, 0.1, 0.2, 0.1, 0.1, 0, 0.03], dtype=np.float32),
        "task": "put it in the tray",
        "images": {
            f"observation.images.{name}": np.full((48, 64, 3), i * 40, np.uint8)
            for i, name in enumerate(CAMERAS)
        },
        "prediction_steps": 3,
    }


@pytest.mark.parametrize("model", ["xiaomi", "g05", "cosmos"])
def test_manifest_pins_weights_and_rejects_changes(tmp_path, model):
    path = make_deployment(tmp_path, model)
    spec = validate_deployment(path)
    before = Path(spec["weights"]).read_bytes()
    assert before.startswith(b"test checkpoint")
    assert (path / "config.json").stat().st_size < 16384
    Path(spec["weights"]).write_bytes(before + b" changed")
    with pytest.raises(ValueError, match="input changed"):
        validate_deployment(path)


def test_manifest_rejects_wrong_data_contract(tmp_path):
    path = make_deployment(tmp_path, "g05")
    raw = json.loads((path / "config.json").read_text())
    raw["action_feature_names"] = list(reversed(raw["action_feature_names"]))
    with pytest.raises(ValueError, match="names"):
        validate_deployment(path, raw)
    raw["action_feature_names"].reverse()
    raw["native_deployment"]["side"] = "left"
    with pytest.raises(ValueError, match="right arm"):
        validate_deployment(path, raw)


def test_xiaomi_config_link_cannot_silently_change(tmp_path):
    path = make_deployment(tmp_path, "xiaomi")
    replacement = tmp_path / "different.py"
    replacement.write_text("fixture = False\n")
    link = path / "native_checkpoint/config.py"
    link.unlink()
    link.symlink_to(replacement)
    with pytest.raises(ValueError, match="configuration link"):
        validate_deployment(path)


@pytest.mark.parametrize("model", ["xiaomi", "g05", "cosmos"])
def test_real_tcp_lifecycle_and_physical_actions(tmp_path, model):
    policy = NativePolicyProcess(str(make_deployment(tmp_path, model)))
    fake_server(policy)
    try:
        loaded = policy.load(lambda: None, timeout=10)
        assert loaded["model"] == model
        assert loaded["warmup_ms"] >= 0
        assert (policy.path / "test_calls.txt").read_text().splitlines() == ["predict"]
        live = payload()
        live["state"][0] += 0.01
        live["state"][7] = 0.045
        result = policy.call(live, lambda: None)
        assert (policy.path / "test_calls.txt").read_text().splitlines() == ["predict", "predict"]
        np.testing.assert_allclose(result["actions"], np.tile(live["state"], (3, 1)), atol=1e-5)
        assert policy.call({"op": "reset"}, lambda: None) == {"ok": True}
        invalid = payload()
        invalid["images"].pop("observation.images.left")
        with pytest.raises(ValueError, match="camera"):
            policy.call(invalid, lambda: None)
        invalid = payload()
        invalid["task"] = "a different prompt"
        with pytest.raises(ValueError, match="exact task"):
            policy.call(invalid, lambda: None)
    finally:
        policy.close()
    assert policy.process.poll() is not None


def test_cancellation_stops_owned_inference_process(tmp_path):
    policy = NativePolicyProcess(str(make_deployment(tmp_path, "g05")))
    fake_server(policy, delay=5)
    policy.load(lambda: None, timeout=10)
    started = time.monotonic()

    def check():
        if time.monotonic() - started > 0.15:
            raise RuntimeError("test stop")

    with pytest.raises(RuntimeError, match="test stop"):
        policy.call(payload(), check)
    assert time.monotonic() - started < 2
    assert policy.process.poll() is not None
    assert policy.closed


def test_server_identity_mismatch_is_not_accepted(tmp_path):
    policy = NativePolicyProcess(str(make_deployment(tmp_path, "g05")))
    fake_server(policy, model="cosmos")
    with pytest.raises(ValueError, match="identity"):
        policy.load(lambda: None, timeout=10)
    assert policy.process.poll() is not None


def test_cancellation_during_loading_warmup(tmp_path):
    policy = NativePolicyProcess(str(make_deployment(tmp_path, "g05")))
    fake_server(policy, delay=5)
    started = time.monotonic()

    def check():
        if (policy.path / "test_calls.txt").exists():
            raise RuntimeError("cancel warmup")
        if time.monotonic() - started > 5:
            raise AssertionError("The fixture did not start its warmup request")

    with pytest.raises(RuntimeError, match="cancel warmup"):
        policy.load(check, timeout=10)
    assert time.monotonic() - started < 2
    assert policy.process.poll() is not None


def test_xiaomi_ik_rejects_unreachable_and_degenerate_pose():
    state = payload()["state"]
    position, rotation = NeroKinematics().pose(state[:7])
    target = np.r_[position, rotation[:, 0], rotation[:, 1], state[7] * 20 - 1]
    target[0] += 2
    with pytest.raises(ValueError, match="IK rejected"):
        joint_actions(Prediction(target[None], "eef", 0, "xiaomi"), state, "xiaomi")
    target[3:9] = 0
    with pytest.raises(ValueError, match="degenerate"):
        joint_actions(Prediction(target[None], "eef", 0, "xiaomi"), state, "xiaomi")


def test_joint_bridge_rejects_units_and_model_mismatch():
    state = payload()["state"]
    actions = state[None].copy()
    actions[:, 7] = 30  # Millimetres must never be mistaken for metres.
    with pytest.raises(ValueError, match="physical width"):
        joint_actions(Prediction(actions, "joint", 0, "cosmos"), state, "cosmos")
    with pytest.raises(ValueError, match="identity"):
        joint_actions(Prediction(state[None], "joint", 0, "g05"), state, "cosmos")


@pytest.mark.parametrize("model", ["xiaomi", "g05", "cosmos"])
def test_platform_catalog_scope_and_owner_thread_execution(tmp_path, model, monkeypatch):
    platform = Path(__file__).resolve().parents[2] / "inference_platform"
    monkeypatch.syspath_prepend(str(platform))
    monkeypatch.syspath_prepend(str(platform / "tests"))
    baseline = importlib.import_module("test_inference")
    contracts = importlib.import_module("inference_platform.contracts")
    app = importlib.import_module("inference_platform.app")
    deployment = make_deployment(tmp_path, model)
    item = app.inspect_checkpoint(deployment)
    assert item["error"] is None
    assert (item["model"], item["robot"], item["arms"], item["space"]) == (model, "nero", "single", "joint")
    settings = {"robot": "nero", "arms": "single", "space": "joint", "model": model}
    contract = contracts.Contract(str(deployment), settings)
    assert contract.sides == ["right"]
    for wrong in ({"robot": "piper"}, {"arms": "dual"}, {"space": "eef"}):
        with pytest.raises(ValueError, match="NERO"):
            contracts.Contract(str(deployment), {**settings, **wrong})
    rig = baseline.RuntimeTests()
    rig.setUp()
    try:
        rig.settings.update(settings, path=str(deployment), task="put it in the tray")
        for role in ("left", "right"):
            identity = f"{role}_camera"
            with rig.manager.lock:
                rig.manager.devices[identity] = {"id": identity, "kind": "camera"}
            rig.manager.open(identity, rig.manager.revision)
            rig.wait(lambda identity=identity: rig.manager.workers[identity].snapshot()["phase"] == "ready")
            rig.manager.assign(identity, role, rig.manager.revision)
        rig.manager.confirm(rig.manager.revision, True)
        rig.load()
        assert rig.readers["arm"].commands == []
        result = rig.run_once()
        assert result["job"]["phase"] == "done", result
        assert "send" in rig.readers["arm"].commands
        assert rig.readers["arm"].commands[-1] == "hold"
        assert "other" not in rig.readers
    finally:
        rig.doCleanups()
