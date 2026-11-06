"""Conservative raw-macro policy updates with an immutable supervised teacher."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from lerobot.utils.recap import RecapPolicyMetadata, load_recap_metadata

from .conditioning import training_tasks
from .pipeline import (
    EpisodeReader,
    action_mask,
    export_policy,
    file_hash,
    observation_batch,
    stage_directory,
    write_json,
)
from .training import FrozenFlowReference, anchored_actor_loss, freeze_for_actor, load_native_policy


def save_training_state(
    destination: Path,
    *,
    step: int,
    optimizer: torch.optim.Optimizer,
    rng: np.random.Generator,
    device: str,
    plan: dict,
    trainable_parameter_names: list[str],
    fixed_validation_rows: list[dict],
    history: list[dict],
    best_checkpoint: str | None,
    best_score: float,
) -> None:
    """Save local optimizer/RNG evidence alongside the native deployable weights."""
    if destination.exists():
        raise FileExistsError(f"Refusing to replace training state: {destination}")
    cuda_device = torch.device(device)
    state = {
        "schema": "lerobot.pi05.anchored_actor_training_state.v1",
        "optimizer_step": step,
        "optimizer_state_dict": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(cuda_device) if cuda_device.type == "cuda" else None,
        "numpy_rng_state": rng.bit_generator.state,
        "training_plan": plan,
        "trainable_parameter_names": trainable_parameter_names,
        "fixed_validation_rows": fixed_validation_rows,
        "metrics_history": history,
        "best_checkpoint": best_checkpoint,
        "best_validation_total_loss": best_score,
        "reference_reconstruction": "Load original base and snapshot teacher before restoring student",
    }
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(destination)


def prepare_batches(
    rows: list[tuple[dict, int, dict | None]],
    reader: EpisodeReader,
    preprocessor: Callable,
    cameras: list[str],
    horizon: int,
    metadata: RecapPolicyMetadata,
    rng: np.random.Generator,
    *,
    dropout: float,
    condition_positive: bool = True,
) -> tuple[dict, dict, torch.Tensor]:
    samples, masks, tasks = [], [], []
    for episode, frame, chunk in rows:
        sample = dict(reader.sample(episode, frame))
        if chunk is None:
            if episode["source"] != "demo" or episode["outcome"] != "success":
                raise ValueError("Only verified expert demonstrations use recorded frame-action targets")
            mask = action_mask(episode, frame, horizon, sample)
        else:
            selection_valid = (
                chunk.get("positive", False)
                if condition_positive
                else chunk.get("selection_method") == "terminal_success_filter"
            )
            if not chunk["selected_actor"] or not selection_valid or episode["outcome"] != "success":
                raise ValueError("Only confident, successful raw macro-actions can supervise this pilot")
            raw = torch.as_tensor(chunk["raw_actions"], dtype=torch.float32)
            if (
                raw.shape != sample["action"].shape
                or raw.shape[0] != horizon
                or not torch.isfinite(raw).all()
            ):
                raise ValueError("Raw policy action horizon differs from the expert policy contract")
            # These are the original policy's macro targets, never interpolated SDK commands.
            sample["action"] = raw
            sample["action_is_pad"] = torch.zeros(horizon, dtype=torch.bool)
            mask = torch.ones(horizon, dtype=torch.bool)
        if not mask.any():
            raise ValueError("No valid expert/macro action targets in this observation")
        samples.append(sample)
        masks.append(mask)
        tasks.append(episode["task"])
    conditioned = tasks
    if condition_positive:
        conditioned, _ = training_tasks(tasks, [True] * len(rows), metadata, dropout=dropout, rng=rng)
    # The reference always sees the original task; both branches share exact action/noise/time targets.
    reference = preprocessor(observation_batch(samples, cameras, tasks))
    student = preprocessor(observation_batch(samples, cameras, conditioned))
    return student, reference, torch.stack(masks)


def train_policy(
    manifest_path: str,
    labels: str,
    output: str,
    *,
    steps: int = 200,
    batch_size: int = 1,
    grad_accumulation: int = 4,
    learning_rate: float = 2e-7,
    demo_fraction: float = 0.75,
    positive_dropout: float = 0.1,
    anchor_weight: float = 1.0,
    eval_every: int = 50,
    eval_samples: int = 64,
    save_every: int = 100,
    min_rollouts: int = 20,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    from .robust_labels import load_actor_labels

    if not math.isfinite(anchor_weight) or anchor_weight <= 0:
        raise ValueError("The supervised reference anchor must have positive finite weight")
    # The public RL entry point always performs exact-input and value-quality admission.
    manifest, annotation = load_actor_labels(manifest_path, labels, min_rollouts=min_rollouts)
    return _train_admitted_policy(
        manifest,
        annotation,
        manifest_path,
        labels,
        output,
        steps=steps,
        batch_size=batch_size,
        grad_accumulation=grad_accumulation,
        learning_rate=learning_rate,
        demo_fraction=demo_fraction,
        positive_dropout=positive_dropout,
        anchor_weight=anchor_weight,
        eval_every=eval_every,
        eval_samples=eval_samples,
        save_every=save_every,
        seed=seed,
        device=device,
    )


def _train_admitted_policy(
    manifest: dict,
    annotation: dict,
    manifest_path: str,
    labels: str,
    output: str,
    *,
    steps: int = 200,
    batch_size: int = 1,
    grad_accumulation: int = 4,
    learning_rate: float = 2e-7,
    demo_fraction: float = 0.75,
    positive_dropout: float = 0.1,
    anchor_weight: float = 1.0,
    eval_every: int = 50,
    eval_samples: int = 64,
    save_every: int = 100,
    seed: int = 42,
    device: str = "cuda",
    condition_positive: bool = True,
) -> dict:
    """Shared learner; callers own the distinct strict/approximate admission contracts."""
    if min(steps, batch_size, grad_accumulation, eval_every, eval_samples, save_every) < 1:
        raise ValueError("Training counts must be positive")
    if not math.isfinite(learning_rate) or not 0 < learning_rate <= 1e-6:
        raise ValueError("Corrected pilot requires a finite learning rate in (0, 1e-6]")
    if not 0.5 <= demo_fraction < 1 or not 0 <= positive_dropout < 1:
        raise ValueError("Expert prior fraction must be in [0.5,1); dropout in [0,1)")
    if not math.isfinite(anchor_weight) or anchor_weight <= 0:
        raise ValueError("The supervised reference anchor must have positive finite weight")
    base = manifest["base_checkpoint"]
    if load_recap_metadata(base) is not None:
        raise ValueError(
            "Restart this corrected pilot from the original supervised checkpoint, not the degraded RL model"
        )
    horizon = int(json.loads((Path(base) / "config.json").read_text())["chunk_size"])
    episodes = {e["episode_id"]: e for e in manifest["episodes"]}
    demos = {
        split: [e for e in episodes.values() if e["split"] == split and e["source"] == "demo"]
        for split in ("train", "val")
    }
    macros: dict[str, dict[str, list[dict]]] = {"train": {}, "val": {}}
    for chunk in annotation["chunks"]:
        if chunk["selected_actor"]:
            episode = episodes[chunk["episode_id"]]
            macros[episode["split"]].setdefault(episode["episode_id"], []).append(chunk)
    if any(not demos[split] or not macros[split] for split in ("train", "val")):
        raise ValueError(
            "Both held-out splits need expert observations and admitted positive raw macro-actions"
        )
    policy, pre, post = load_native_policy(base, device, training=True)
    parameters = freeze_for_actor(policy)
    reference = FrozenFlowReference(policy)
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, betas=(0.9, 0.95), weight_decay=0.01)
    reader, rng = EpisodeReader(horizon), np.random.default_rng(seed)
    torch.manual_seed(seed)
    metadata = RecapPolicyMetadata(base_checkpoint=base)
    cameras = list(policy.config.image_features)

    def sample_row(split: str, source: str) -> tuple[dict, int, dict | None]:
        if source == "demo":
            episode = demos[split][int(rng.integers(len(demos[split])))]
            return episode, int(rng.integers(episode["frames"])), None
        identities = sorted(macros[split])
        identity = identities[int(rng.integers(len(identities)))]
        candidates = macros[split][identity]
        chunk = candidates[int(rng.integers(len(candidates)))]
        return episodes[identity], chunk["observation_frame_index"], chunk

    fixed = [sample_row("val", "demo" if i % 2 == 0 else "rollout") for i in range(eval_samples)]

    def evaluate() -> dict:
        policy.eval()
        totals = {"flow_loss": 0.0, "reference_velocity_loss": 0.0, "total_loss": 0.0}
        groups = {source: dict.fromkeys(totals, 0.0) for source in ("demo", "rollout")}
        counts = dict.fromkeys(groups, 0)
        devices = [torch.device(device).index or 0] if torch.device(device).type == "cuda" else []
        # Neither validation denoising nor condition dropout changes the training RNG streams.
        validation_rng = np.random.default_rng(seed + 100000)
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.manual_seed(seed + 100000)
            for start in range(len(fixed)):
                # Separate source metrics keep a better rollout fit from hiding expert forgetting.
                rows = fixed[start : start + 1]
                batch, teacher_batch, mask = prepare_batches(
                    rows,
                    reader,
                    pre,
                    cameras,
                    horizon,
                    metadata,
                    validation_rng,
                    dropout=0,
                    condition_positive=condition_positive,
                )
                _, metrics = anchored_actor_loss(
                    policy,
                    batch,
                    mask,
                    reference,
                    reference_batch=teacher_batch,
                    anchor_weight=anchor_weight,
                )
                for key in totals:
                    totals[key] += float(metrics[key]) * len(rows)
                    groups[rows[0][0]["source"]][key] += float(metrics[key])
                counts[rows[0][0]["source"]] += 1
        return {
            **{f"validation_{key}": value / len(fixed) for key, value in totals.items()},
            **{
                f"validation_{source}_{key}": value / counts[source]
                for source, metrics in groups.items()
                for key, value in metrics.items()
                if counts[source]
            },
        }

    target = stage_directory(output)
    reference_files = {
        Path(base) / "config.json",
        Path(base) / "model.safetensors",
        *Path(base).glob("policy_*.json"),
        *Path(base).glob("policy_*_step_*.safetensors"),
        *Path(base).glob("tokenizer/*.json"),
    }
    plan = {
        **(
            metadata.to_dict()
            if condition_positive
            else {
                "schema": "lerobot.pi05.legacy_outcome_pilot.v1",
                "method": "terminal_success_filtered_flow_matching_with_supervised_reference",
                "base_checkpoint": base,
                "scope": "experimental_approximate_alignment_offline_only",
                "prompt_conditioning": "original_task_no_advantage_prefix",
            }
        ),
        "training_data_schema": annotation["schema"],
        "admission_manifest_sha256": annotation.get("manifest_sha256"),
        "admission_artifact_sha256": annotation.get("artifact_sha256"),
        "approximate_alignment": not condition_positive,
        "value_model_used_for_actor": condition_positive,
        "selection_method": annotation.get("selection_method", "confident_positive_MC_advantage"),
        "action_domain": "raw_policy_chunk",
        "advantage_estimator": "episode_cross_fitted_MC_macro" if condition_positive else None,
        "manifest": str(Path(manifest_path).resolve()),
        "labels": str(Path(labels).resolve()),
        "steps": steps,
        "step_unit": "optimizer_updates",
        "batch_size": batch_size,
        "gradient_accumulation": grad_accumulation,
        "learning_rate": learning_rate,
        "demo_fraction": demo_fraction,
        "sampling": "equal_episode_then_equal_macro_within_source",
        "positive_dropout": positive_dropout,
        "eval_every": eval_every,
        "eval_samples": eval_samples,
        "save_every": save_every,
        "reference_velocity_anchor_weight": anchor_weight,
        "reference": "immutable_initial_supervised_actor_shared_frozen_VLM_original_task",
        "reference_checkpoint_sha256": {
            str(path.relative_to(base)): file_hash(path) for path in sorted(reference_files)
        },
        "failed_or_uncertain_rollouts": "not_actor_imitation",
        "seed": seed,
        "rtc_training_max_delay": 0,
        "limitation": "Offline diagnostic selection; autonomous robot improvement still requires evaluation",
    }
    write_json(target / "training_plan.json", plan)
    baseline = evaluate()
    write_json(target / "baseline_validation.json", baseline)
    started, best_score, best_path = time.monotonic(), baseline["validation_total_loss"], None
    history = [{"step": 0, **baseline}]
    for step in range(1, steps + 1):
        policy.train()
        policy.model.paligemma_with_expert.paligemma.eval()
        optimizer.zero_grad(set_to_none=True)
        metrics_sum: dict[str, float] = {}
        for _ in range(grad_accumulation):
            rows = [
                sample_row("train", "demo" if rng.random() < demo_fraction else "rollout")
                for _ in range(batch_size)
            ]
            batch, teacher_batch, mask = prepare_batches(
                rows,
                reader,
                pre,
                cameras,
                horizon,
                metadata,
                rng,
                dropout=positive_dropout,
                condition_positive=condition_positive,
            )
            loss, metrics = anchored_actor_loss(
                policy,
                batch,
                mask,
                reference,
                reference_batch=teacher_batch,
                anchor_weight=anchor_weight,
            )
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite anchored actor objective")
            (loss / grad_accumulation).backward()
            for key, value in metrics.items():
                metrics_sum[key] = metrics_sum.get(key, 0.0) + float(value) / grad_accumulation
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        row = {"step": step, **metrics_sum, "grad_norm": float(norm)}
        saving = step % save_every == 0 or step == steps
        if step % eval_every == 0 or saving:
            row.update(evaluate())
        history.append(row)
        if saving:
            checkpoint = target / "checkpoints" / f"{step:06d}" / "pretrained_model"
            export_policy(
                policy,
                pre,
                post,
                checkpoint,
                {**plan, "training_step": step},
                metadata_filename="recap_policy.json" if condition_positive else "offline_pilot.json",
            )
            expert_no_worse = row["validation_demo_flow_loss"] <= baseline["validation_demo_flow_loss"]
            if row["validation_total_loss"] < best_score and expert_no_worse:
                best_score, best_path = row["validation_total_loss"], str(checkpoint)
            write_json(
                target / "best_checkpoint.json",
                {
                    "path": best_path,
                    "validation_total_loss": best_score,
                    "beats_initial_validation_objective": best_path is not None,
                    "selection_requires_expert_flow_no_worse_than_initial": True,
                    "latest_expert_flow_no_worse_than_initial": expert_no_worse,
                    "limitation": "Flow fit plus reference drift only; not measured robot success",
                },
            )
            save_training_state(
                checkpoint.parent / "training_state.pt",
                step=step,
                optimizer=optimizer,
                rng=rng,
                device=device,
                plan=plan,
                trainable_parameter_names=[
                    name for name, parameter in policy.named_parameters() if parameter.requires_grad
                ],
                fixed_validation_rows=[
                    {
                        "episode_id": episode["episode_id"],
                        "frame_index": frame,
                        "chunk_id": chunk.get("chunk_id") if chunk is not None else None,
                    }
                    for episode, frame, chunk in fixed
                ],
                history=history,
                best_checkpoint=best_path,
                best_score=best_score,
            )
        if step == 1 or step % 10 == 0 or saving:
            write_json(target / "metrics.json", history)
            write_json(
                target / "state.json",
                {"status": "running", **row, "elapsed_seconds": time.monotonic() - started},
            )
            print(json.dumps(row), flush=True)
    result = {
        "status": "completed",
        "steps": steps,
        "best_checkpoint": best_path,
        "beats_initial_validation_objective": best_path is not None,
        "elapsed_seconds": time.monotonic() - started,
    }
    write_json(target / "state.json", result)
    return result
