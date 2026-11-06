"""CPU checks for matched seeds, held-out boundaries and motion-regression flags."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from . import legacy_pilot_evaluation as evaluation

CAMERA = "observation.images.head"


def episode(index, split):
    return {
        "episode_id": f"demo:{index}",
        "episode_index": index,
        "source": "demo",
        "split": split,
        "outcome": "success",
        "assisted": True,
        "frames": 12,
        "fps": 30,
        "task": "place into the slot",
        "valid_frame_indices": list(range(12)),
        "segment_ids": [0] * 12,
    }


def test_selection_preserves_whole_episode_holdout_and_full_windows():
    manifest = {"episodes": [episode(0, "train"), episode(4, "val"), episode(15, "val")]}
    cases = evaluation.select_heldout_cases(manifest, horizon=4, frames_per_episode=3)
    assert [(c["episode"]["episode_index"], c["frame_index"]) for c in cases] == [
        (4, 0),
        (4, 4),
        (4, 8),
        (15, 0),
        (15, 4),
        (15, 8),
    ]
    manifest["episodes"][-1]["frames"] = 3
    with pytest.raises(ValueError, match="shorter than a full chunk"):
        evaluation.select_heldout_cases(manifest, horizon=4)


def test_metrics_keep_gripper_units_separate_and_detect_40_percent_shrink():
    base = np.column_stack([np.linspace(0, 0.2, 5), np.linspace(0, 0.04, 5)])
    first = evaluation.action_metrics(base, np.zeros(2), [0], 1)
    second = evaluation.action_metrics(base * 0.6, np.zeros(2), [0], 1)
    assert first["gripper_net_motion_mm"] == 40
    assert first["joint_net_motion_l2_deg"] == pytest.approx(np.rad2deg(0.2))
    for metrics in (first, second):
        metrics["flow_validation_loss"] = 0.1
    summary = evaluation.summarize_pairs(
        [
            {
                "prompt": "original_task",
                "base": first,
                "candidate": second,
                "joint_drift_rms_deg": 1,
                "gripper_drift_rms_mm": 2,
            }
        ]
    )["original_task"]
    assert summary["candidate_to_base_ratios"]["joint_net_motion_l2_deg"] == pytest.approx(0.6)
    assert summary["offline_motion_guard"] == "flagged"
    assert any("shrank" in warning for warning in summary["warnings"])


def checkpoint(root):
    root.mkdir()
    (root / "model.safetensors").write_bytes(b"fake checkpoint for CPU integration test")
    (root / "config.json").write_text(
        json.dumps(
            {
                "type": "pi05",
                "chunk_size": 4,
                "n_action_steps": 4,
                "max_action_dim": 3,
                "max_state_dim": 2,
                "input_features": {CAMERA: {"shape": [3, 2, 2]}, "observation.state": {"shape": [2]}},
                "output_features": {"action": {"shape": [2]}},
            }
        )
    )
    for name in ("preprocessor", "postprocessor"):
        (root / f"policy_{name}.json").write_text(json.dumps({"steps": []}))
    return root


class Processor:
    def reset(self):
        pass

    def __call__(self, batch):
        return {
            **batch,
            "observation.language.tokens": torch.tensor([[len(batch["task"][0])]]),
            "observation.language.attention_mask": torch.ones(1, 1, dtype=torch.bool),
        }


class FakePolicy:
    def __init__(self, factor, calls):
        self.factor, self.calls = factor, calls
        self.config = SimpleNamespace(image_features={CAMERA: {}}, chunk_size=4, n_action_steps=4)
        self.model = self

    def reset(self):
        pass

    def predict_action_chunk(self, batch, *, noise):
        self.calls.append((self.factor, batch["task"], noise.clone()))
        result = batch["action"].clone() * self.factor
        result[:, :, 0] += noise[:, :1, 0] * 0.01
        return result

    def prepare_action(self, batch):
        return torch.nn.functional.pad(batch["action"], (0, 1))

    def _preprocess_images(self, batch):
        return [batch[CAMERA]], []

    def _prepare_memory_states(self, batch):
        return None, None

    def forward(self, images, image_masks, tokens, masks, actions, noise, times, **kwargs):
        losses = ((self.factor - 1) * actions + noise * times[:, None, None]).square()
        losses[..., 2] = 99999  # padded latent dimensions must not contaminate flow validation
        return losses


def test_end_to_end_same_original_prompt_noise_and_only_original_val(tmp_path, monkeypatch):
    base, candidate = checkpoint(tmp_path / "base"), checkpoint(tmp_path / "candidate")
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text("{}")
    manifest = {
        "base_checkpoint": str(base),
        "contract": {"action_names": ["joint1.pos", "gripper.pos"], "camera_keys": [CAMERA]},
        "episodes": [episode(0, "train"), episode(4, "val")],
    }
    monkeypatch.setattr(evaluation, "read_manifest", lambda p: (manifest, manifest_file))
    calls, sampled = [], []

    def sample(reader, item, frame):
        sampled.append((item["episode_index"], frame))
        return {
            "observation.state": torch.zeros(2),
            CAMERA: torch.zeros(3, 2, 2),
            "action": torch.tensor([[0.0, 0.0], [0.1, 0.01], [0.2, 0.02], [0.3, 0.03]]),
            "action_is_pad": torch.zeros(4, dtype=torch.bool),
        }

    monkeypatch.setattr(evaluation.EpisodeReader, "sample", sample)
    monkeypatch.setattr(
        evaluation,
        "load_native_policy",
        lambda path, device: (
            FakePolicy(1 if path == base else 0.6, calls),
            Processor(),
            lambda x: x,
        ),
    )
    monkeypatch.setattr(
        evaluation, "ensure_live_idle", lambda url: pytest.fail("CPU test accessed live service")
    )
    report = evaluation.evaluate_candidate(
        str(manifest_file),
        str(candidate),
        str(tmp_path / "evaluation"),
        frames_per_episode=2,
        seeds=(41, 42),
        device="cpu",
    )
    assert sampled == [(4, 0), (4, 8)]
    assert report["prompts"] == ["original_task"]
    assert len(report["records"]) == 4
    assert all(record["split"] == "val" and record["episode_index"] == 4 for record in report["records"])
    assert all(task == ["place into the slot"] for _, task, _ in calls)
    for before, after in zip(calls[:4], calls[4:], strict=True):
        torch.testing.assert_close(before[2], after[2], rtol=0, atol=0)
    result = report["summary"]["original_task"]
    assert result["offline_motion_guard"] == "flagged"
    assert result["base_flow_validation_loss"] < 10
    assert result["candidate_flow_validation_loss"] < 10
    assert (tmp_path / "evaluation" / "matched_actions.npz").is_file()


def test_normalization_contract_drift_is_rejected_before_model_allocation(tmp_path, monkeypatch):
    base, candidate = checkpoint(tmp_path / "base"), checkpoint(tmp_path / "candidate")
    (candidate / "policy_postprocessor.json").write_text(json.dumps({"steps": [{"config": {"eps": 0.01}}]}))
    monkeypatch.setattr(
        evaluation, "read_manifest", lambda p: ({"base_checkpoint": str(base)}, tmp_path / "manifest")
    )
    monkeypatch.setattr(evaluation, "load_native_policy", lambda *a: pytest.fail("allocated model"))
    with pytest.raises(ValueError, match="contracts must match"):
        evaluation.evaluate_candidate("manifest", str(candidate), str(tmp_path / "out"), device="cpu")
    assert not (tmp_path / "out").exists()


def test_processor_device_difference_does_not_change_normalization_contract(tmp_path):
    base, candidate = checkpoint(tmp_path / "base"), checkpoint(tmp_path / "candidate")
    for root, device in ((base, "cuda:0"), (candidate, "cpu")):
        (root / "policy_preprocessor.json").write_text(
            json.dumps(
                {
                    "steps": [
                        {
                            "registry_name": "device_processor",
                            "config": {"device": device, "float_dtype": None},
                        }
                    ],
                }
            )
        )
    assert evaluation._checkpoint_contract(base) == evaluation._checkpoint_contract(candidate)
