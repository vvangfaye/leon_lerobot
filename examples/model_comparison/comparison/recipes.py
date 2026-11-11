"""Versioned native recipes; no architecture changes or random-weight fallbacks."""

from __future__ import annotations

from pathlib import Path

from .dataset import read_json

UPSTREAM = {
    "g05": ("OpenGalaxea/GalaxeaVLA", "89f2322b4ad016e192437adc1a2c253b05bab246"),
    "xiaomi": ("XiaomiRobotics/Xiaomi-Robotics-1", "0dd7aef8dc87296246aae812a1f59ccb708e5546"),
    "cosmos": ("NVlabs/cosmos-policy", "18a2accadf4e7a3531e56754102af5a24d2316da"),
}


def configure_g05_inference(cfg, decoder: str, dtype: str) -> None:
    """Select the native execution branch, not just its legacy return flag."""
    cfg.model.model_arch.return_continuous_action = decoder == "fm"
    cfg.model.model_arch.continuous_action = decoder == "fm"
    cfg.model.model_arch.discrete_action = decoder == "ar"
    cfg.model.model_weights_to_bf16 = dtype == "bf16"


def g05_overrides(bundle: Path, checkpoint: Path, output: Path, steps: int, batch: int) -> dict:
    manifest = read_json(bundle / "manifest.json")
    if not manifest["validation_episodes"]:
        raise ValueError("G0.5 native validation requires a nonempty explicit validation split")
    info = read_json(bundle / "lerobot/train/meta/info.json")
    shape = {"action": [], "state": [], "images": []}
    for kind, column in (("action", "action"), ("state", "observation.state")):
        for key, start, size in (("right_arm", 0, 7), ("right_gripper", 7, 1)):
            shape[kind].append(
                {
                    "key": key,
                    "lerobot_key": column,
                    "start_index": start,
                    "raw_shape": size,
                    "shape": size,
                    "time_offset": 0,
                }
            )
    for camera, key, camera_type in (
        ("head", "head_rgb", "exterior"),
        ("left", "left_wrist_rgb", "wrist_left"),
        ("right", "right_wrist_rgb", "wrist_right"),
    ):
        h, w, _ = info["features"][f"observation.images.{camera}"]["shape"]
        shape["images"].append(
            {
                "key": key,
                "camera_type": camera_type,
                "lerobot_key": f"observation.images.{camera}",
                "start_index": 0,
                "raw_shape": [3, h, w],
                "shape": [3, 256, 256],
                "time_offset": 0,
            }
        )
    processor = {
        "shape_meta": shape,
        "action_state_transforms": [
            {
                "_target_": "g05.data_processor.transforms.relative_action.RelativeJointTransform",
                "keys": ["right_arm"],
            }
        ],
        "norm_default_mode": "z-score-tail",
        "norm_exception_mode": {kind: {"right_gripper": "q01/q99"} for kind in ("action", "state")},
        "action_filter": {"_target_": "g05.data_processor.transforms.action_filter.BaseActionFilter"},
        "num_obs_steps": 1,
        "use_stepwise_action_norm": True,
        "drop_high_level_prob": 1.0,
        "use_zh_instruction": False,
    }
    # Preserve upstream image transform recipes and the released 27D grouped codec layout.
    for name, recipe in (("train_transforms", "train"), ("val_transforms", "val")):
        processor[name] = {
            key: "${oc.load:configs/data/_transforms.yaml,"
            + ("val" if recipe == "val" else "train_head" if key == "head_rgb" else "train_wrist")
            + "}"
            for key in ("head_rgb", "left_wrist_rgb", "right_wrist_rgb")
        }
    return {
        "seed": 42,
        "output_dir": str(output),
        "exp_name": output.name,
        "checkpointing_steps": min(steps, 1000),
        "eval_steps": max(steps, 1),
        "batch_size_val": batch,
        "logger": {
            "type": "wandb",
            "mode": "offline",
            "workspace": None,
            "task": "nero_right",
            "experiment_name": output.name,
            "log_steps": 1 if steps <= 10 else 10,
        },
        "data": {
            "_target_": "g05.data.mixture_lerobot_dataset.MixtureLerobotDataset",
            "action_size": 32,
            "past_action_size": 0,
            "obs_size": 1,
            "obs_stride_second": 0.0,
            "use_weight_normalization": True,
            "use_weight_for_sampling": False,
            "val_set_proportion": 0.0,
            "is_training_set": True,
            "processors": {"nero_right": processor},
            "embodiment_datasets": {
                "nero_right": {
                    "type": "comparison.g05_dataset.NeroG05Dataset",
                    "embodiment_type": "nero_right",
                    "lerobot_ds_version": "3.0",
                    "shape_meta": shape,
                    "dataset_groups": [{"weight": 1.0, "dataset_dirs": [str(bundle / "lerobot")]}],
                }
            },
        },
        "model": {
            "pretrained_ckpt": str(checkpoint),
            "use_pretrained_norm_stats": False,
            "batch_size": batch,
            "num_workers": 2,
            "prefetch_factor": 2,
            "max_epochs": None,
            "max_steps": steps,
            "warmup_steps": min(200, max(1, steps // 10)),
            "enable_bf16_training": True,
            # Native fused CE explicitly promotes hidden states to FP32, so its
            # trainable projection weights must keep the native FP32 master copy.
            "model_weights_to_bf16": False,
            "use_8bit_optimizer": True,
            "model_arch": {
                "checkpoint_vision": True,
                "checkpoint_vlm": True,
                "checkpoint_action_expert": True,
                "predict_cot": False,
                "return_continuous_action": False,
            },
        },
    }


def xr_overrides(
    bundle: Path,
    checkpoint: Path,
    output: Path,
    steps: int,
    batch: int,
    grad_accumulation: int = 1,
    *,
    resume: bool = False,
) -> dict:
    if grad_accumulation < 1:
        raise ValueError("Gradient accumulation must be positive")
    return {
        "data": {
            "type": "NeroDataModule",
            "params": {
                "type": "json",
                "max_steps": steps * grad_accumulation,
                "train_datasets": {
                    "batch_size": batch,
                    "action_length": 30,
                    "paths": [str(bundle / "xiaomi/train")],
                    **read_json(bundle / "xiaomi/normalization.json"),
                },
            },
        },
        # Lightning restores the complete model before the first resumed batch.
        # Loading a separate base model first wastes memory and network transfer.
        "model": {"params": {"pretrained": None if resume else str(checkpoint)}},
        "trainer": {
            "num_nodes": 1,
            "max_steps": steps,
            "save_interval": min(steps, 1000),
            "project": "nero-comparison",
            "exp_name": output.name,
            "default_root_dir": str(output.parent),
            "accumulate_grad_batches": grad_accumulation,
            # Upstream LambdaLR returns absolute rates, so optimizer base LR
            # must remain 1.0; the schedule peaks at 2e-5, not at 1.0.
            "optimizer": {"type": "bitsandbytes.optim.AdamW8bit", "params": {"lr": 1.0}},
            "scheduler": {"params": {"num_warmup_steps": min(500, max(1, steps // 10))}},
        },
    }
