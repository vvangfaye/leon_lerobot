"""CPU checks for actual value/actor gradients and local RECAP semantics."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from lerobot.utils.recap import RecapPolicyMetadata

from .conditioning import training_tasks
from .pipeline import action_mask
from .training import (
    FrozenFlowReference,
    actor_flow_loss,
    anchored_actor_loss,
    freeze_for_actor,
    gradient_update,
    masked_mean_flow_loss,
)
from .value import ValueConfig, fit_value


def test_positive_conditioning_and_unconditional_branch() -> None:
    metadata = RecapPolicyMetadata(base_checkpoint="/models/pi05/100000")
    tasks, retained = training_tasks(
        ["pack", "pack"],
        [True, False],
        metadata,
        dropout=0,
        rng=np.random.default_rng(42),
    )
    assert tasks == [metadata.prompt_prefix + "pack", "pack"]
    np.testing.assert_array_equal(retained, [True, False])
    tasks, retained = training_tasks(
        ["pack"] * 100,
        [True] * 100,
        metadata,
        dropout=0.5,
        rng=np.random.default_rng(42),
    )
    assert 0 < retained.sum() < 100
    assert "pack" in tasks and metadata.prompt_prefix + "pack" in tasks


def test_reject_double_condition_and_invalid_labels() -> None:
    metadata = RecapPolicyMetadata(base_checkpoint="/models/pi05/100000")
    with pytest.raises(ValueError, match="already"):
        training_tasks(
            [metadata.prompt_prefix + "pack"], [True], metadata, dropout=0, rng=np.random.default_rng()
        )
    with pytest.raises(ValueError, match="boolean"):
        training_tasks(["pack"], [1], metadata, dropout=0, rng=np.random.default_rng())


def test_value_model_learns_and_statistics_use_only_training_frames() -> None:
    torch.manual_seed(42)
    features = torch.randn(96, 3)
    targets = -2 * features[:, 0] + features[:, 1] - 2
    train = torch.arange(96) < 64
    val = ~train
    config = ValueConfig(steps=100, batch_size=32, hidden_dim=32, learning_rate=0.01, eval_every=10)
    model, report = fit_value(features, targets, train, val, config)
    assert report["history"][-1]["validation_loss"] < report["history"][0]["validation_loss"]
    torch.testing.assert_close(model.feature_mean.cpu(), features[train].mean(0))
    assert not torch.equal(model.network[0].weight.detach(), torch.zeros_like(model.network[0].weight))
    assert torch.isfinite(model.returns(features)).all()


def test_value_masks_require_disjoint_nonempty_splits() -> None:
    features, targets = torch.zeros(4, 2), torch.zeros(4)
    with pytest.raises(ValueError, match="overlap"):
        fit_value(
            features,
            targets,
            torch.ones(4, dtype=torch.bool),
            torch.ones(4, dtype=torch.bool),
            ValueConfig(steps=1),
        )
    with pytest.raises(ValueError, match="nonempty"):
        fit_value(
            features,
            targets,
            torch.ones(4, dtype=torch.bool),
            torch.zeros(4, dtype=torch.bool),
            ValueConfig(steps=1),
        )


class TinyPI05(nn.Module):
    """Use native PI05 parameter prefixes with small real differentiable layers."""

    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.paligemma_with_expert = nn.Module()
        self.model.paligemma_with_expert.paligemma = nn.Linear(2, 2)
        self.model.paligemma_with_expert.gemma_expert = nn.Linear(2, 2)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        module = self.model.paligemma_with_expert
        return module.gemma_expert(module.paligemma(sample))


def test_actor_update_changes_expert_and_preserves_vlm_weights_exactly() -> None:
    policy = TinyPI05()
    before = {key: value.detach().clone() for key, value in policy.named_parameters()}
    parameters = freeze_for_actor(policy)
    optimizer = torch.optim.AdamW(parameters, lr=0.01)
    loss = policy(torch.ones(8, 2)).square().mean()
    assert gradient_update(policy, loss, optimizer) > 0
    changed = []
    for name, parameter in policy.named_parameters():
        if ".paligemma." in name:
            assert not parameter.requires_grad
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
        else:
            changed.append(not torch.equal(parameter, before[name]))
    assert any(changed)


def test_actor_padding_mask_excludes_repeated_endpoints_and_extra_dimensions() -> None:
    losses = torch.tensor([[[1.0, 3.0, 999.0], [100.0, 100.0, 999.0]]], requires_grad=True)
    loss = masked_mean_flow_loss(losses, torch.tensor([[True, False]]), 2)
    assert loss.item() == 2
    loss.backward()
    torch.testing.assert_close(losses.grad[0, 1], torch.zeros(3))
    assert losses.grad[0, 0, 2] == 0


def test_empty_or_nonfinite_action_targets_are_rejected() -> None:
    with pytest.raises(ValueError, match="No real"):
        masked_mean_flow_loss(torch.ones(1, 2, 3), torch.zeros(1, 2, dtype=torch.bool), 3)
    with pytest.raises(RuntimeError, match="Non-finite"):
        masked_mean_flow_loss(torch.full((1, 2, 3), float("nan")), torch.ones(1, 2, dtype=torch.bool), 3)


def test_windows_do_not_cross_uncommanded_frames_or_source_segments() -> None:
    episode = {
        "frames": 5,
        "valid_frame_indices": [0, 1, 2, 3, 4],
        "policy_frame_indices": [0, 1, 3, 4],
        "segment_ids": [0, 0, 0, 1, 1],
    }
    torch.testing.assert_close(
        action_mask(episode, 0, 5, {}), torch.tensor([True, True, False, False, False])
    )
    torch.testing.assert_close(action_mask(episode, 3, 4, {}), torch.tensor([True, True, False, False]))
    torch.testing.assert_close(
        action_mask(episode, 0, 2, {"action_is_pad": torch.tensor([False, True])}),
        torch.tensor([True, False]),
    )


class TinyFlowModel(nn.Module):
    """Exercise real functional parameter substitution with 32 latent dimensions."""

    def __init__(self) -> None:
        super().__init__()
        self.paligemma_with_expert = nn.Module()
        self.paligemma_with_expert.paligemma = nn.Linear(2, 3)
        self.paligemma_with_expert.gemma_expert = nn.Linear(3, 3)
        self.action_in_proj = nn.Linear(32, 3)
        self.action_out_proj = nn.Linear(3, 32)
        self.time_mlp_in = nn.Linear(1, 3)
        self.time_mlp_out = nn.Linear(3, 3)
        self.register_buffer("offset", torch.zeros(32))
        self.calls: list[dict] = []

    @staticmethod
    def sample_noise(shape, device):
        return torch.zeros(shape, device=device)

    @staticmethod
    def sample_time(batch_size, device):
        return torch.full((batch_size,), 0.25, device=device)

    def forward(
        self,
        images,
        image_masks,
        tokens,
        masks,
        actions,
        noise,
        times,
        *,
        prefix_mask=None,
        states=None,
        state_masks=None,
        return_velocity=False,
    ):
        self.calls.append(
            {
                "noise": noise.detach().clone(),
                "times": times.detach().clone(),
                "tokens": tokens.detach().clone(),
                "actions": actions.detach().clone(),
                "grad_enabled": torch.is_grad_enabled(),
                "training": self.training,
            }
        )
        context = self.paligemma_with_expert.paligemma(images[0])
        context = context + tokens.float().mean(1, keepdim=True)
        time = self.time_mlp_out(self.time_mlp_in(times[:, None]))
        noisy = times[:, None, None] * noise + (1 - times[:, None, None]) * actions
        hidden = self.action_in_proj(noisy) + (context + time)[:, None]
        hidden = self.paligemma_with_expert.gemma_expert(hidden)
        velocity = self.action_out_proj(hidden) + self.offset
        if velocity.requires_grad:
            velocity.retain_grad()
        self.latest_velocity = velocity
        losses = (velocity - (noise - actions)).square()
        return (losses, velocity) if return_velocity else losses


class TinyFlowPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = TinyFlowModel()
        self.config = SimpleNamespace(output_features={"action": SimpleNamespace(shape=(8,))})

    @staticmethod
    def _preprocess_images(batch):
        return [batch["observation.images.head"]], [torch.ones(len(batch["action"]), dtype=torch.bool)]

    @staticmethod
    def _prepare_memory_states(batch):
        return None, None

    @staticmethod
    def prepare_action(batch):
        return torch.nn.functional.pad(batch["action"], (0, 24))


def flow_inputs():
    policy = TinyFlowPolicy()
    freeze_for_actor(policy)
    batch = {
        "observation.images.head": torch.tensor([[0.2, 0.4]]),
        "observation.state": torch.tensor([[0.1, 0.3]]),
        "observation.language.tokens": torch.zeros(1, 2, dtype=torch.long),
        "observation.language.attention_mask": torch.ones(1, 2, dtype=torch.bool),
        "action": torch.full((1, 2, 8), 0.2),
    }
    return policy, batch, torch.tensor([[True, False]])


def test_reference_snapshots_only_actor_and_does_not_follow_optimizer_updates():
    torch.manual_seed(5)
    policy, batch, mask = flow_inputs()
    reference = FrozenFlowReference(policy)
    live = dict(policy.model.named_parameters())
    expected_count = sum(parameter.numel() for parameter in live.values() if parameter.requires_grad)
    assert reference.parameter_count == expected_count
    assert reference.snapshot_bytes == expected_count * 4
    for name, parameter in reference._actor_parameters.items():
        assert parameter.data_ptr() != live[name].data_ptr()
        assert not parameter.requires_grad and parameter.grad is None
    assert not any(".paligemma." in name for name in reference._actor_parameters)
    actions = policy.prepare_action(batch)
    noise = torch.zeros_like(actions)
    times = torch.tensor([0.25])
    before = reference.velocity(policy, batch, actions=actions, noise=noise, times=times)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in policy.parameters() if parameter.requires_grad], lr=0.03
    )
    gradient_update(policy, actor_flow_loss(policy, batch, mask), optimizer)
    after = reference.velocity(policy, batch, actions=actions, noise=noise, times=times)
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in reference._actor_parameters.values())
    assert all(
        id(parameter) not in {id(item) for group in optimizer.param_groups for item in group["params"]}
        for parameter in reference._actor_parameters.values()
    )


def test_anchor_uses_original_task_same_noise_time_and_restores_student_modes():
    policy, original, mask = flow_inputs()
    policy.train()
    policy.model.paligemma_with_expert.paligemma.eval()
    student = {**original, "observation.language.tokens": torch.ones(1, 2, dtype=torch.long)}
    reference = FrozenFlowReference(policy)
    noise = torch.arange(64).reshape(1, 2, 32).float() / 100
    times = torch.tensor([0.7])
    loss, metrics = anchored_actor_loss(
        policy, student, mask, reference, reference_batch=original, noise=noise, times=times
    )
    teacher_call, student_call = policy.model.calls[-2:]
    assert not teacher_call["grad_enabled"] and not teacher_call["training"]
    assert student_call["grad_enabled"] and student_call["training"]
    assert not policy.model.paligemma_with_expert.paligemma.training
    torch.testing.assert_close(teacher_call["tokens"], original["observation.language.tokens"])
    torch.testing.assert_close(student_call["tokens"], student["observation.language.tokens"])
    for name in ("noise", "times", "actions"):
        torch.testing.assert_close(teacher_call[name], student_call[name], rtol=0, atol=0)
    assert metrics["reference_velocity_loss"] > 0
    assert metrics["anchor_weight"] == 1
    assert metrics["total_loss"] == pytest.approx(metrics["flow_loss"] + metrics["reference_velocity_loss"])
    loss.backward()
    assert any(parameter.grad is not None for parameter in policy.parameters() if parameter.requires_grad)
    assert all(parameter.grad is None for parameter in reference._actor_parameters.values())


def test_anchor_protects_all_32_latents_but_both_losses_exclude_padded_steps():
    policy, batch, mask = flow_inputs()
    reference = FrozenFlowReference(policy)
    supervised_before = actor_flow_loss(policy, batch, mask).item()
    with torch.no_grad():
        policy.model.action_out_proj.bias[8:].add_(2)
    assert actor_flow_loss(policy, batch, mask).item() == pytest.approx(supervised_before)
    loss, metrics = anchored_actor_loss(policy, batch, mask, reference, reference_batch=batch)
    assert metrics["flow_loss"] == pytest.approx(supervised_before)
    assert metrics["reference_velocity_loss"] == pytest.approx(3.0)
    loss.backward()
    torch.testing.assert_close(policy.model.latest_velocity.grad[0, 1], torch.zeros(32))
    assert torch.all(policy.model.action_out_proj.bias.grad[8:] != 0)


def test_reference_rejects_trainable_or_changed_shared_vlm_and_wrong_policy():
    policy, batch, _ = flow_inputs()
    policy.model.paligemma_with_expert.paligemma.weight.requires_grad_(True)
    with pytest.raises(ValueError, match="trainable non-actor"):
        FrozenFlowReference(policy)
    freeze_for_actor(policy)
    reference = FrozenFlowReference(policy)
    actions = policy.prepare_action(batch)
    with torch.no_grad():
        policy.model.paligemma_with_expert.paligemma.weight.add_(1)
    with pytest.raises(RuntimeError, match="Shared frozen parameter changed"):
        reference.velocity(
            policy, batch, actions=actions, noise=torch.zeros_like(actions), times=torch.zeros(1)
        )
    other, _, _ = flow_inputs()
    with pytest.raises(ValueError, match="different shared policy"):
        reference.velocity(
            other, batch, actions=actions, noise=torch.zeros_like(actions), times=torch.zeros(1)
        )


def test_reference_keeps_buffers_fixed_and_preserves_their_live_storage():
    policy, batch, _ = flow_inputs()
    reference = FrozenFlowReference(policy)
    actions = policy.prepare_action(batch)
    inputs = {"actions": actions, "noise": torch.zeros_like(actions), "times": torch.zeros(1)}
    before = reference.velocity(policy, batch, **inputs)
    with torch.no_grad():
        policy.model.offset.add_(9)
    after = reference.velocity(policy, batch, **inputs)
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    torch.testing.assert_close(policy.model.offset, torch.full((32,), 9.0))


@pytest.mark.parametrize("weight", [0, -1, float("nan"), float("inf")])
def test_original_policy_anchor_cannot_be_silently_disabled(weight):
    policy, batch, mask = flow_inputs()
    with pytest.raises(ValueError, match="finite and positive"):
        anchored_actor_loss(
            policy, batch, mask, FrozenFlowReference(policy), reference_batch=batch, anchor_weight=weight
        )


def test_reference_inputs_must_share_observations_actions_and_valid_flow_shapes():
    policy, batch, mask = flow_inputs()
    reference = FrozenFlowReference(policy)
    altered = {**batch, "observation.state": batch["observation.state"] + 1}
    with pytest.raises(ValueError, match="observations differ"):
        anchored_actor_loss(policy, batch, mask, reference, reference_batch=altered)
    altered = {**batch, "action": batch["action"] + 1}
    with pytest.raises(ValueError, match="identical normalized target"):
        anchored_actor_loss(policy, batch, mask, reference, reference_batch=altered)
    with pytest.raises(ValueError, match="noise/time shapes"):
        anchored_actor_loss(policy, batch, mask, reference, reference_batch=batch, noise=torch.zeros(1))


def test_reference_keeps_bfloat16_actor_snapshot_without_copying_the_frozen_backbone():
    policy, _, _ = flow_inputs()
    policy.to(torch.bfloat16)
    reference = FrozenFlowReference(policy)
    assert reference.snapshot_bytes == 2 * reference.parameter_count
    assert all(value.dtype == torch.bfloat16 for value in reference._actor_parameters.values())
    for name, (parameter, _) in reference._shared_parameters.items():
        assert parameter is dict(policy.model.named_parameters())[name]


def test_native_forward_optional_velocity_preserves_default_loss_without_allocating_a_model():
    pytest.importorskip("transformers")
    from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch

    actions = torch.arange(64).reshape(1, 2, 32).float() / 100
    noise = torch.ones_like(actions)
    times = torch.tensor([0.25])
    # Run the actual native forward method with a tiny deterministic backbone;
    # its output/projection plumbing and flow convention remain the real code.
    dtype_marker = SimpleNamespace(weight=torch.zeros(1))
    layer = SimpleNamespace(self_attn=SimpleNamespace(q_proj=dtype_marker))
    backbone = SimpleNamespace(
        paligemma=SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(layers=[layer]))),
        forward=lambda **kwargs: ((None, kwargs["inputs_embeds"][1]), None),
    )
    core = SimpleNamespace(
        config=SimpleNamespace(chunk_size=2),
        paligemma_with_expert=backbone,
        action_out_proj=nn.Identity(),
        _prepare_attention_masks_4d=lambda mask: mask,
        _apply_checkpoint=lambda function, *args: function(*args),
        embed_prefix=lambda *args: (
            torch.zeros(1, 1, 32),
            torch.ones(1, 1, dtype=torch.bool),
            torch.zeros(1, 1, dtype=torch.bool),
        ),
        embed_suffix=lambda values, time: (
            values,
            torch.ones(1, 2, dtype=torch.bool),
            torch.tensor([[True, False]]),
            None,
        ),
    )
    args = ([], [], torch.zeros(1, 1), torch.ones(1, 1), actions, noise, times)
    default_loss = PI05Pytorch.forward(core, *args)
    losses, velocity = PI05Pytorch.forward(core, *args, return_velocity=True)
    assert isinstance(default_loss, torch.Tensor)
    torch.testing.assert_close(losses, default_loss, rtol=0, atol=0)
    torch.testing.assert_close(velocity, 0.75 * actions + 0.25 * noise)
    torch.testing.assert_close(losses, (velocity - (noise - actions)).square())
