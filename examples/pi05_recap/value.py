"""Small value model over cached, frozen PI05 visual and proprioceptive features."""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812


@dataclass(frozen=True)
class ValueConfig:
    steps: int = 2000
    batch_size: int = 256
    hidden_dim: int = 256
    learning_rate: float = 1e-3
    eval_every: int = 100
    seed: int = 42

    def __post_init__(self) -> None:
        if min(self.steps, self.batch_size, self.hidden_dim, self.eval_every) < 1:
            raise ValueError("Value model step, batch, width and evaluation counts must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Value model learning rate must be positive and finite")


class ValueHead(nn.Module):
    """Normalize features with training-only statistics and predict scaled return."""

    def __init__(self, feature_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        if feature_dim < 1 or hidden_dim < 1:
            raise ValueError("Value model dimensions must be positive")
        self.register_buffer("feature_mean", torch.zeros(feature_dim))
        self.register_buffer("feature_std", torch.ones(feature_dim))
        self.register_buffer("return_scale", torch.ones(()))
        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: Tensor) -> Tensor:
        normalized = (features.float() - self.feature_mean) / self.feature_std
        return self.network(normalized).squeeze(-1)

    @torch.no_grad()
    def returns(self, features: Tensor) -> Tensor:
        return self(features) * self.return_scale


def fit_value(
    features: Tensor,
    targets: Tensor,
    train_mask: Tensor,
    val_mask: Tensor,
    config: ValueConfig,
    *,
    device: str = "cpu",
) -> tuple[ValueHead, dict[str, Any]]:
    """Fit a value head; callers must make the masks from whole-episode splits."""
    features, targets = features.detach().float().cpu(), targets.detach().float().cpu()
    train_mask, val_mask = train_mask.bool().cpu(), val_mask.bool().cpu()
    if features.ndim != 2 or targets.shape != (len(features),):
        raise ValueError("Expected feature matrix and one return target per frame")
    if train_mask.shape != targets.shape or val_mask.shape != targets.shape or (train_mask & val_mask).any():
        raise ValueError("Value masks must match frames and cannot overlap")
    if not train_mask.any() or not val_mask.any():
        raise ValueError("Value training requires nonempty episode-held-out training and validation sets")
    eligible = train_mask | val_mask
    if not torch.isfinite(features[eligible]).all() or not torch.isfinite(targets[eligible]).all():
        raise ValueError("Value features and targets must be finite")
    torch.manual_seed(config.seed)
    model = ValueHead(features.shape[1], config.hidden_dim).to(device)
    model.feature_mean.copy_(features[train_mask].mean(0).to(device))
    model.feature_std.copy_(features[train_mask].std(0, unbiased=False).clamp_min(1e-3).to(device))
    model.return_scale.copy_(targets[train_mask].abs().max().clamp_min(1).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(config.seed)
    indices = torch.nonzero(train_mask, as_tuple=True)[0]
    best_state, best_loss, best_step = None, math.inf, 0
    history = []
    for step in range(1, config.steps + 1):
        chosen = indices[torch.randint(len(indices), (config.batch_size,), generator=generator)]
        model.train()
        prediction = model(features[chosen].to(device))
        loss = F.mse_loss(prediction, targets[chosen].to(device) / model.return_scale)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite value loss; training stopped")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        if step % config.eval_every == 0 or step == config.steps:
            model.eval()
            squared_error, count = 0.0, 0
            with torch.inference_mode():
                validation = torch.nonzero(val_mask, as_tuple=True)[0]
                for batch in validation.split(config.batch_size):
                    delta = model(features[batch].to(device)) - targets[batch].to(device) / model.return_scale
                    squared_error += delta.square().sum().item()
                    count += len(batch)
            validation_loss = squared_error / count
            history.append({"step": step, "train_loss": loss.item(), "validation_loss": validation_loss})
            if validation_loss < best_loss:
                best_state = copy.deepcopy({key: value.cpu() for key, value in model.state_dict().items()})
                best_loss, best_step = validation_loss, step
    if best_state is None:
        raise RuntimeError("No finite value checkpoint was produced")
    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "config": asdict(config),
        "feature_dim": features.shape[1],
        "best_step": best_step,
        "validation_mse_normalized": best_loss,
        "return_scale": model.return_scale.item(),
        "training_frames": int(train_mask.sum()),
        "validation_frames": int(val_mask.sum()),
        "history": history,
        "architecture": "frozen_PI05_visual_features_and_state_plus_MLP_not_original_RECAP_value_VLM",
    }
