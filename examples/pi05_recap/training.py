"""Strict native loading and masked PI05 flow-matching actor updates."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from lerobot.utils.recap import load_recap_metadata

ACTOR_PREFIXES = (
    "model.paligemma_with_expert.gemma_expert.",
    "model.action_in_proj.",
    "model.action_out_proj.",
    "model.time_mlp_in.",
    "model.time_mlp_out.",
)


def freeze_for_actor(policy: nn.Module) -> list[nn.Parameter]:
    """Allow only the existing action expert/projections; never unfreeze the VLM."""
    parameters = []
    for name, parameter in policy.named_parameters():
        enabled = name.startswith(ACTOR_PREFIXES)
        parameter.requires_grad_(enabled)
        if enabled:
            parameters.append(parameter)
    if not parameters:
        raise ValueError("No native PI05 action-expert parameters found; refusing a no-op update")
    return parameters


def load_native_policy(path: str | Path, device: str, *, training: bool = False) -> tuple[Any, Any, Any]:
    """Load the exact saved weights and normalization; never use conversion fallback."""
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.pretrained import PreTrainedPolicy

    path = Path(path).expanduser().resolve()
    raw = json.loads((path / "config.json").read_text())
    if raw.get("type") != "pi05" or raw.get("rtc_training_max_delay", 0) != 0 or raw.get("rtc_config"):
        raise ValueError("This experiment requires the selected complete non-RTC PI05 checkpoint")
    if raw.get("use_visual_memory") or raw.get("use_proprioceptive_memory") or raw.get("use_peft"):
        raise ValueError(
            "First RECAP release supports native, single-observation, full PI05 checkpoints only"
        )
    # Later iterations may initialize from a compatible earlier RECAP export.
    # Loading does not add its prompt condition: the training dataset owns that.
    load_recap_metadata(path)
    for filename in ("model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
        if not (path / filename).is_file():
            raise ValueError(f"Incomplete native PI05 checkpoint: missing {filename}")
    config = PI05Config.from_pretrained(path, local_files_only=True)
    config.device, config.pretrained_path = device, str(path)
    config.train_expert_only, config.freeze_vision_encoder = True, True
    config.gradient_checkpointing, config.compile_model = training, False
    policy = PreTrainedPolicy.from_pretrained.__func__(
        PI05Policy,
        str(path),
        config=config,
        local_files_only=True,
        strict=True,
    )
    freeze_for_actor(policy)
    preprocessor, postprocessor = make_pre_post_processors(
        config,
        pretrained_path=str(path),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    policy.eval()
    return policy, preprocessor, postprocessor


def masked_mean_flow_loss(losses: Tensor, valid_steps: Tensor, action_dim: int) -> Tensor:
    """Exclude padding, uncommanded frames and takeover/episode boundaries."""
    if losses.ndim != 3 or valid_steps.shape != losses.shape[:2] or valid_steps.dtype != torch.bool:
        raise ValueError("Flow losses need a matching boolean (batch, horizon) action mask")
    if not 1 <= action_dim <= losses.shape[-1] or not valid_steps.any():
        raise ValueError("No real executable action dimensions/steps in this batch")
    selected = losses[..., :action_dim][valid_steps]
    if not torch.isfinite(selected).all():
        raise RuntimeError("Non-finite actor loss on real action targets")
    return selected.mean()


def actor_flow_loss(policy: Any, batch: dict[str, Tensor], valid_steps: Tensor) -> Tensor:
    """Use PI05's native velocity objective while retaining per-action padding masks."""
    images, image_masks = policy._preprocess_images(batch)
    states, state_masks = policy._prepare_memory_states(batch)
    actions = policy.prepare_action(batch)
    noise = policy.model.sample_noise(actions.shape, actions.device)
    times = policy.model.sample_time(actions.shape[0], actions.device)
    losses = policy.model.forward(
        images,
        image_masks,
        batch["observation.language.tokens"],
        batch["observation.language.attention_mask"],
        actions,
        noise,
        times,
        prefix_mask=None,
        states=states,
        state_masks=state_masks,
    )
    return masked_mean_flow_loss(
        losses, valid_steps.to(losses.device), policy.config.output_features["action"].shape[0]
    )


@contextmanager
def _evaluation_mode(module: nn.Module) -> Iterator[None]:
    """Temporarily evaluate the reference without changing student training flags."""
    modes = [(child, child.training) for child in module.modules()]
    try:
        module.eval()
        yield
    finally:
        for child, training in modes:
            child.training = training


class FrozenFlowReference:
    """Snapshot only trainable actor weights and share an unchanged frozen VLM.

    Construct this immediately after loading the original supervised checkpoint
    and freezing its VLM, before the first actor optimizer update. The snapshot
    tensors have no gradient or optimizer state. Partial ``functional_call``
    replaces only those actor tensors (plus tiny model buffers); it does not
    allocate a second VLM. The learner must own the policy exclusively while
    using the reference. This object is not a separately deployable policy.
    """

    def __init__(self, policy: nn.Module) -> None:
        self._model = policy.model
        self._actor_parameters: dict[str, Tensor] = {}
        self._shared_parameters: dict[str, tuple[nn.Parameter, int]] = {}
        for name, parameter in self._model.named_parameters():
            if parameter.requires_grad:
                if not ("model." + name).startswith(ACTOR_PREFIXES):
                    raise ValueError(f"Reference cannot share a trainable non-actor parameter: {name}")
                self._actor_parameters[name] = parameter.detach().clone()
            else:
                self._shared_parameters[name] = (parameter, parameter._version)
        if not self._actor_parameters:
            raise ValueError("Reference requires the frozen VLM and a trainable native action expert")
        self._buffers = {name: buffer.detach().clone() for name, buffer in self._model.named_buffers()}
        self._actor_shapes = {
            name: (tuple(tensor.shape), tensor.dtype, tensor.device)
            for name, tensor in self._actor_parameters.items()
        }

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self._actor_parameters.values())

    @property
    def snapshot_bytes(self) -> int:
        return sum(tensor.numel() * tensor.element_size() for tensor in self._actor_parameters.values())

    def _validate_shared_model(self, policy: nn.Module) -> None:
        if policy.model is not self._model:
            raise ValueError("Reference is bound to a different shared policy model")
        current = dict(self._model.named_parameters())
        if set(current) != set(self._actor_parameters) | set(self._shared_parameters):
            raise RuntimeError("Policy parameters changed after creating the reference")
        for name, (parameter, version) in self._shared_parameters.items():
            if current[name] is not parameter or parameter.requires_grad or parameter._version != version:
                raise RuntimeError(f"Shared frozen parameter changed after creating the reference: {name}")
        for name, (shape, dtype, device) in self._actor_shapes.items():
            parameter = current[name]
            if tuple(parameter.shape) != shape or parameter.dtype != dtype or parameter.device != device:
                raise RuntimeError(f"Actor shape/dtype/device changed after creating the reference: {name}")

    @torch.no_grad()
    def velocity(
        self,
        policy: Any,
        reference_batch: dict[str, Tensor],
        *,
        actions: Tensor,
        noise: Tensor,
        times: Tensor,
    ) -> Tensor:
        """Evaluate the frozen teacher with original-task tokens and shared flow inputs."""
        self._validate_shared_model(policy)
        with _evaluation_mode(self._model):
            images, image_masks = policy._preprocess_images(reference_batch)
            states, state_masks = policy._prepare_memory_states(reference_batch)
            # functional_call can temporarily mutate buffers in place. Give it
            # fresh copies so even a future stateful layer cannot drift teacher
            # buffers between calls or mutate the student's buffers.
            buffers = {name: buffer.clone() for name, buffer in self._buffers.items()}
            result = torch.func.functional_call(
                self._model,
                (self._actor_parameters, buffers),
                (
                    images,
                    image_masks,
                    reference_batch["observation.language.tokens"],
                    reference_batch["observation.language.attention_mask"],
                    actions,
                    noise,
                    times,
                ),
                {
                    "prefix_mask": None,
                    "states": states,
                    "state_masks": state_masks,
                    "return_velocity": True,
                },
                strict=False,
            )
        if not isinstance(result, tuple) or len(result) != 2:
            raise RuntimeError("Reference model must return training losses and native flow velocity")
        return result[1].detach()


def _matching_observations(batch: dict[str, Tensor], reference_batch: dict[str, Tensor]) -> None:
    """Only task tokens may differ between the anchored student/teacher inputs."""
    keys = {key for key in batch if key == "observation.state" or key.startswith("observation.images.")}
    reference_keys = {
        key for key in reference_batch if key == "observation.state" or key.startswith("observation.images.")
    }
    if keys != reference_keys or not keys:
        raise ValueError("Student and reference must receive the same observation fields")
    for key in keys:
        first, second = batch[key], reference_batch[key]
        if first.shape != second.shape or first.dtype != second.dtype or not torch.equal(first, second):
            raise ValueError(f"Student and reference observations differ: {key}")


def anchored_actor_loss(
    policy: Any,
    batch: dict[str, Tensor],
    valid_steps: Tensor,
    reference: FrozenFlowReference,
    *,
    reference_batch: dict[str, Tensor],
    anchor_weight: float = 1.0,
    noise: Tensor | None = None,
    times: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Supervise real action dimensions and distill all latent flow dimensions.

    ``reference_batch`` must be independently preprocessed with the original task
    text, without the positive-advantage prefix. Images, state, normalized target
    actions, noise and flow time are shared; tokenized task context may differ.
    The temporal mask excludes padded/uncommanded/cross-boundary positions from
    both losses. The flow term uses physical action dimensions (8 on NERO), while
    the anchor protects all latent dimensions (32 on native PI05).
    """
    if not math.isfinite(anchor_weight) or anchor_weight <= 0:
        raise ValueError("Original-policy anchor weight must be finite and positive")
    _matching_observations(batch, reference_batch)
    actions = policy.prepare_action(batch)
    reference_actions = policy.prepare_action(reference_batch)
    if actions.shape != reference_actions.shape or not torch.equal(actions, reference_actions):
        raise ValueError("Student and reference need identical normalized target actions")
    noise = policy.model.sample_noise(actions.shape, actions.device) if noise is None else noise
    times = policy.model.sample_time(actions.shape[0], actions.device) if times is None else times
    if noise.shape != actions.shape or times.shape != (actions.shape[0],):
        raise ValueError("Shared flow noise/time shapes do not match the action batch")
    if noise.device != actions.device or times.device != actions.device:
        raise ValueError("Shared flow noise/time must be on the action device")
    if not torch.isfinite(noise).all() or not torch.isfinite(times).all():
        raise ValueError("Shared flow noise/time must be finite")
    teacher_velocity = reference.velocity(policy, reference_batch, actions=actions, noise=noise, times=times)
    images, image_masks = policy._preprocess_images(batch)
    states, state_masks = policy._prepare_memory_states(batch)
    result = policy.model.forward(
        images,
        image_masks,
        batch["observation.language.tokens"],
        batch["observation.language.attention_mask"],
        actions,
        noise,
        times,
        prefix_mask=None,
        states=states,
        state_masks=state_masks,
        return_velocity=True,
    )
    if not isinstance(result, tuple) or len(result) != 2:
        raise RuntimeError("Student model must expose native flow velocity for anchoring")
    losses, student_velocity = result
    if student_velocity.shape != teacher_velocity.shape or student_velocity.shape != losses.shape:
        raise ValueError("Student/reference flow velocity and loss shapes disagree")
    valid_steps = valid_steps.to(losses.device)
    flow_loss = masked_mean_flow_loss(losses, valid_steps, policy.config.output_features["action"].shape[0])
    velocity_error = (student_velocity.float() - teacher_velocity.float()).square()
    anchor_loss = masked_mean_flow_loss(velocity_error, valid_steps, student_velocity.shape[-1])
    total = flow_loss + float(anchor_weight) * anchor_loss
    return total, {
        "flow_loss": float(flow_loss.detach()),
        "reference_velocity_loss": float(anchor_loss.detach()),
        "anchor_weight": float(anchor_weight),
        "total_loss": float(total.detach()),
    }


def gradient_update(
    policy: nn.Module,
    loss: Tensor,
    optimizer: torch.optim.Optimizer,
    *,
    grad_clip: float = 1.0,
) -> float:
    """One finite actor update, useful for small offline smoke checks as well."""
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite actor loss; parameters were not updated")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    parameters = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    norm = nn.utils.clip_grad_norm_(parameters, grad_clip, error_if_nonfinite=True)
    optimizer.step()
    return float(norm)
