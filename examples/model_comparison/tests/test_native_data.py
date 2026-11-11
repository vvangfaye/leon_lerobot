"""Optional tests against pinned upstream code, without downloading model weights."""

from __future__ import annotations

import os
import pickle
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
from comparison.dataset import read_json, write_json
from comparison.prepare import prepare_bundle

UPSTREAM = Path(os.environ.get("NERO_TEST_UPSTREAM", "/nonexistent"))
pytestmark = pytest.mark.skipif(not UPSTREAM.is_dir(), reason="Set NERO_TEST_UPSTREAM for native data tests")


@pytest.fixture
def bundle(dataset, tmp_path, kinematics):
    plan = tmp_path / "split.json"
    write_json(plan, {"train_episodes": [0, 2], "validation_episodes": [1]})
    output = tmp_path / "bundle"
    prepare_bundle(dataset, output, plan, kinematics)
    return output


def test_native_xiaomi_dataset(bundle, monkeypatch):
    monkeypatch.syspath_prepend(str(UPSTREAM / "Xiaomi-Robotics-1/xr1"))
    import torch
    from comparison.xr_dataset import NeroXRDataset
    from mibot.utils.io import recover_action

    params = {
        "max_steps": 1,
        "train_datasets": {
            "batch_size": 1,
            "action_length": 30,
            "paths": [str(bundle / "xiaomi/train")],
            **read_json(bundle / "xiaomi/normalization.json"),
        },
    }
    native = NeroXRDataset(params)
    assert len(native) == read_json(bundle / "manifest.json")["train_frames"]
    sample = native[0]
    assert sample["action"].shape == (30, 60)
    assert sample["state"].shape == (1, 60)
    assert not sample["action_mask"][:, :8].any()
    assert sample["action_mask"][:, 8:15].all()
    assert not sample["action_mask"][:, 15:].any()
    assert np.isfinite(sample["action"].numpy()).all()
    trajectory = read_json(bundle / "xiaomi/train/episode_000000.json")
    stats = params["train_datasets"]
    action = sample["action"].numpy() * (np.asarray(stats["std"]) + 1e-6) + stats["mean"]
    anchor = {
        f"{arm}_{key}": np.asarray(trajectory["proprios"][f"{arm}_{key}"][0])
        for arm in ("left", "right")
        for key in ("ee_pos", "ee_rotm", "gripper_pos")
    }
    actual = recover_action(action, anchor)
    np.testing.assert_allclose(actual["right_ee_pos"], trajectory["actions"]["right_ee_pos"][:30], atol=2e-5)
    np.testing.assert_allclose(
        actual["right_gripper_pos"], trajectory["actions"]["right_gripper_pos"][:30], atol=2e-5
    )
    from mibot.utils.cosine_warmup import get_cosine_schedule_with_warmup

    # The upstream LambdaLR returns absolute rates, with optimizer base LR 1.
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=1, num_training_steps=2, max_lr=2e-5, min_lr=5e-6, warmup_lr_start=5e-7
    )
    assert optimizer.param_groups[0]["lr"] == pytest.approx(5e-7)
    optimizer.step()
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(2e-5)


def test_native_cosmos_sampling_contract(bundle, monkeypatch):
    monkeypatch.syspath_prepend(str(UPSTREAM / "cosmos-policy"))
    import torch
    from comparison.cosmos_config import nero_dataloader
    from comparison.cosmos_dataset import NeroCosmosDataset

    loader = nero_dataloader(str(bundle), 1)
    from inspect import signature

    assert set(loader.dataset) - {"_target_"} <= set(signature(NeroCosmosDataset).parameters)
    assert "normalize_images" not in loader.dataset

    task = read_json(bundle / "manifest.json")["task_instructions"][0]
    # This fixture tests the native loader, not semantic T5/model accuracy.
    with (bundle / "cosmos/t5_embeddings.pkl").open("wb") as file:
        pickle.dump({task: torch.zeros((1, 512, 1024))}, file)
    native = NeroCosmosDataset(str(bundle), use_image_aug=False, use_stronger_image_aug=False)
    for index in (0, native.num_steps - 1, native.adjusted_demo_count):
        sample = native[index]
        assert sample["video"].shape == (3, 41, 224, 224)
        assert sample["actions"].shape == (50, 8)
        assert sample["proprio"].shape == (8,)
        assert sample["command"] == task
        assert np.isfinite(sample["actions"]).all()
        assert sample["action_latent_idx"] == 5
        assert sample["current_image_latent_idx"] == 4
        assert sample["future_image_latent_idx"] == 9
        assert sample["value_latent_idx"] == 10
    assert native.adjusted_success_rollout_count > 0


def test_native_g05_configuration_resolves_outside_hydra_launcher(bundle, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(UPSTREAM / "GalaxeaVLA/src"))
    monkeypatch.chdir(UPSTREAM / "GalaxeaVLA")
    from comparison.native_worker import g05_config
    from omegaconf import OmegaConf

    cfg = g05_config(
        Namespace(
            upstream=UPSTREAM / "GalaxeaVLA",
            bundle=bundle,
            checkpoint=tmp_path / "weights.pt",
            output=tmp_path / "run",
            steps=2,
            batch=1,
            g05_decoder="ar",
            assets=tmp_path,
        )
    )
    cfg = OmegaConf.masked_copy(cfg, [name for name in cfg if name != "hydra"])
    OmegaConf.resolve(cfg)
    assert cfg.logger.task == "nero_right"
    assert cfg.model.max_steps == 2
    assert list(cfg.data.processors) == ["nero_right"]
    run_dir = tmp_path / "run"
    (run_dir / ".hydra").mkdir(parents=True)
    (run_dir / "action_tokenizer.pt").touch()
    OmegaConf.save(cfg, run_dir / ".hydra/config.yaml")
    from g05.utils.checkpoint.ckpt_utils import load_config_from_run_dir

    reloaded = load_config_from_run_dir(run_dir, str(run_dir / "checkpoints/step_2.pt"), [])
    assert reloaded.model.tokenizer._target_ == cfg.model.tokenizer._target_
    assert reloaded.model.tokenizer.vq_config.ckpt_dir == str(run_dir / "action_tokenizer.pt")
