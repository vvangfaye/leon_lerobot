"""Run only inside a model's own Python environment; no robot connections."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from collections.abc import Callable
from contextlib import nullcontext
from functools import wraps
from pathlib import Path
from typing import Any

import numpy as np

from .checkpointing import (
    G05CheckpointWriter,
    atomic_checkpoint_link,
    preserve_quantized_optimizer_state,
    prune_checkpoints,
    resume_step,
)
from .contracts import (
    Prediction,
    finite_array,
    g05_joint_chunk,
    joint_chunk,
    observation,
    require_g05_action_tokens,
    xr_absolute_eef,
)
from .dataset import read_json, write_json
from .recipes import configure_g05_inference, g05_overrides, xr_overrides


def create_run_directory(output: Path, resume: bool = False) -> bool:
    """Create once in single-process runs and share across torchrun ranks."""
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    output.mkdir(parents=True, exist_ok=distributed or resume)
    return int(os.environ.get("RANK", "0")) == 0


def record_training_result(args: argparse.Namespace, **details: Any) -> None:
    import torch

    if int(os.environ.get("RANK", "0")) == 0:
        write_json(
            args.output / "training_result.json",
            {
                "model": args.model,
                "requested_steps": args.steps,
                "fit_completed": True,
                "weights_only_requested": getattr(args, "weights_only", False),
                "save_every": args.save_every,
                "keep_checkpoints": args.keep_checkpoints,
                "grad_accumulation": getattr(args, "grad_accumulation", 1),
                "effective_batch_size": args.batch
                * getattr(args, "grad_accumulation", 1)
                * int(os.environ.get("WORLD_SIZE", "1")),
                "resumed_from": str(args.resume) if args.resume else None,
                "cuda_max_memory_bytes": torch.cuda.max_memory_allocated(),
                **details,
            },
        )


def weights_only_saver(save_checkpoint: Callable[..., Any]) -> Callable[..., Any]:
    """Keep native checkpoint metadata and weights while omitting training state."""

    @wraps(save_checkpoint)
    def save(*args: Any, **kwargs: Any) -> Any:
        kwargs.update(optimizer=None, scheduler=None)
        return save_checkpoint(*args, **kwargs)

    return save


def source_module(path: Path, name: str) -> Any:
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def enter_upstream(model: str, upstream: Path) -> None:
    os.chdir(upstream)
    sys.path.insert(0, str(upstream))
    if model == "g05":
        sys.path.insert(0, str(upstream / "src"))
    elif model == "xiaomi":
        os.chdir(upstream / "xr1")
        sys.path.insert(0, str(upstream / "xr1"))
    else:
        import torch

        cuda_wheels = Path(torch.__file__).resolve().parent.parent / "nvidia"
        if not os.environ.get("CUDA_HOME") and list(cuda_wheels.glob("cuda_nvrtc/lib/libnvrtc.so*")):
            # Transformer Engine otherwise only searches a system CUDA installation.
            os.environ["CUDA_HOME"] = str(cuda_wheels)
        # The upstream picks dimensionality from sys.argv. Override it explicitly
        # before any modules import these constants by value.
        import cosmos_policy.constants as constants

        constants.ACTION_DIM = constants.PROPRIO_DIM = 8
        constants.NUM_ACTIONS_CHUNK = 50


def g05_config(args: argparse.Namespace):
    from g05.utils.config.config_resolvers import register_default_resolvers
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    register_default_resolvers()
    with initialize_config_dir(config_dir=str(args.upstream / "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=["task=r1pro"], return_hydra_config=True)
    overrides = g05_overrides(args.bundle, args.checkpoint, args.output, args.steps, args.batch)
    data = overrides.pop("data")
    OmegaConf.set_struct(cfg, False)
    cfg.data = data
    cfg = OmegaConf.merge(cfg, overrides)
    cfg.model.model_arch.return_continuous_action = args.g05_decoder == "fm"
    cfg.checkpointing_steps = min(getattr(args, "save_every", 1000), args.steps)
    cfg.eval_steps = cfg.checkpointing_steps
    if getattr(args, "resume", None):
        cfg.resume_ckpt = str(args.resume)
    # These files are shared assets shipped with the public checkpoint bundle.
    assets = args.assets or args.checkpoint.parents[2]
    cfg.tokenizer.vq_config.ckpt_dir = str(assets / "action_tokenizer.pt")
    cfg.model.model_arch.hf_processor_path = str(assets / "qwen3_5_2b_base_processor")
    cfg.model.model_arch.pretrained_model_path = None
    cfg.model.processor.tokenizer_params.pretrained_model_name_or_path = (
        cfg.model.model_arch.hf_processor_path
    )
    cfg.hydra.runtime.output_dir = str(args.output)
    return cfg


def train_g05(args: argparse.Namespace) -> None:
    from g05.utils.checkpoint.ckpt_utils import copy_hf_processor_files
    from hydra.core.hydra_config import HydraConfig
    from omegaconf import OmegaConf

    cfg = g05_config(args)
    primary = create_run_directory(args.output, resume=bool(args.resume))
    HydraConfig.instance().set_config(cfg)
    # A Hydra-decorated function receives only task config, while its read-only
    # runtime config remains in HydraConfig. Match that when calling __wrapped__.
    cfg = OmegaConf.masked_copy(cfg, [name for name in cfg if name != "hydra"])
    # Materialize tokenizer aliases before the upstream serving loader updates
    # nested sidecar paths; updating an unresolved alias would drop its _target_.
    OmegaConf.resolve(cfg)
    if primary:
        (args.output / ".hydra").mkdir(exist_ok=True)
        OmegaConf.save(cfg, args.output / ".hydra/config.yaml")
    if args.dry_run:
        return
    if primary:
        copy_hf_processor_files(cfg.model.model_arch.hf_processor_path, args.output / "hf_processor")
    module = source_module(args.upstream / "scripts/finetune.py", "nero_g05_finetune")
    if args.resume and cfg.model.use_8bit_optimizer:
        module.fix_optimizer_state_after_resume = preserve_quantized_optimizer_state
    module.save_training_checkpoint = G05CheckpointWriter(
        module.save_training_checkpoint, keep=args.keep_checkpoints, weights_only=args.weights_only
    )
    monitor = None
    benchmark = os.environ.get("NERO_SCO_BENCHMARK") == "1"
    if os.environ.get("NERO_SCO_MONITOR") == "1":
        from .remaining_perf import G05Monitor, benchmark_g05_saver

        monitor = G05Monitor(args.output, args.batch, resume_step("g05", args.resume) if args.resume else 0)
        if benchmark:
            module.save_training_checkpoint = benchmark_g05_saver
    with monitor if monitor else nullcontext():
        module.finetune.__wrapped__(cfg)
    actual_step = (
        monitor.timer.step
        if benchmark and monitor is not None
        else int((args.output / "last.pt").resolve().stem.removeprefix("step_"))
    )
    record_training_result(args, global_step=actual_step, benchmark=benchmark)


def train_xiaomi(args: argparse.Namespace) -> None:
    from hydra import compose, initialize_config_dir
    from lightning import Trainer, seed_everything
    from lightning.pytorch.loggers import CSVLogger
    from mibot.models import MIMODEL
    from mmengine import DATASETS, Config
    from omegaconf import OmegaConf

    from .xr_budget import active_budget
    from .xr_callbacks import ResumeStateAudit, RetainingModelCheckpoint, XRThroughput
    from .xr_dataset import register_datamodule
    from .xr_performance import selected_performance

    register_datamodule()
    with initialize_config_dir(config_dir=str(args.upstream / "xr1/configs"), version_base=None):
        cfg = compose(config_name="config")
    cfg = OmegaConf.merge(
        cfg,
        xr_overrides(
            args.bundle,
            args.checkpoint,
            args.output,
            args.steps,
            args.batch,
            getattr(args, "grad_accumulation", 1),
            resume=bool(args.resume),
        ),
    )
    performance = selected_performance()
    budget = active_budget()
    if budget is not None:
        cfg.trainer.scheduler.params.num_training_steps = budget.original_target_steps
    if performance is not None:
        _, tuning = performance
        if (args.batch, args.grad_accumulation) != (tuning.batch, tuning.accumulation):
            raise ValueError("XR preset and requested batch/accumulation do not match")
        cfg.model.params.model.ffn_gradient_checkpointing = tuning.ffn_checkpointing
    primary = create_run_directory(args.output, resume=bool(args.resume))
    if primary:
        OmegaConf.save(cfg, args.output / "resolved_config.yaml")
    if args.dry_run:
        return
    cfg = Config(OmegaConf.to_container(cfg, resolve=True))
    seed_everything(cfg.trainer.pop("seed", 42), workers=True)
    cfg.model.params.optimizer = cfg.trainer.pop("optimizer")
    cfg.model.params.scheduler = cfg.trainer.pop("scheduler")
    cfg.trainer.strategy = "auto"
    cfg.trainer.default_root_dir = str(args.output)
    if primary:
        cfg.dump(str(args.output / "config.py"))
        cfg.dump(str(args.output / "config.yaml"))
    for key in ("project", "exp_name", "save_interval", "profiler", "ckpt_path"):
        cfg.trainer.pop(key, None)
    datamodule = DATASETS.build(cfg.data)
    model = MIMODEL.build(cfg.model)
    benchmark = os.environ.get("NERO_XR_BENCHMARK") == "1"
    checkpoint = RetainingModelCheckpoint(
        dirpath=str(args.output),
        save_last="link",
        monitor="step",
        mode="max",
        filename="step-{step:09d}",
        auto_insert_metric_name=False,
        save_top_k=args.keep_checkpoints,
        save_weights_only=args.weights_only,
        every_n_train_steps=min(args.steps, args.save_every),
    )
    callbacks = [] if benchmark else [checkpoint]
    if args.resume:
        callbacks.append(
            ResumeStateAudit(
                args.output,
                resume_step("xiaomi", args.resume),
                restart_data_order=os.environ.get("NERO_RESET_DATALOADER_ON_RESUME") == "1",
            )
        )
    if performance is not None:
        callbacks.append(XRThroughput(args.output, performance[0], performance[1], benchmark=benchmark))
        if performance[1].bucket_views:
            from lightning.pytorch.strategies import DDPStrategy

            cfg.trainer.strategy = DDPStrategy(gradient_as_bucket_view=True)
    trainer = Trainer(
        **cfg.trainer,
        callbacks=callbacks,
        logger=CSVLogger(str(args.output), name="metrics"),
        log_every_n_steps=1,
        enable_checkpointing=not benchmark,
    )
    trainer.fit(model=model, datamodule=datamodule, ckpt_path=str(args.resume) if args.resume else None)
    last = args.output / "last.ckpt"
    final = args.output / f"step-{trainer.global_step:09d}.ckpt"
    if not benchmark and not final.is_file():
        trainer.save_checkpoint(final, weights_only=args.weights_only)
        if primary:
            atomic_checkpoint_link(final, last)
    if primary and not benchmark:
        prune_checkpoints(args.output, "xiaomi", args.keep_checkpoints)
    record_training_result(args, global_step=trainer.global_step)


def cosmos_environment(args: argparse.Namespace, operation: str) -> str:
    os.environ.update(
        NERO_OPERATION=operation,
        NERO_BUNDLE=str(args.bundle),
        NERO_CHECKPOINT=str(args.checkpoint),
        NERO_OUTPUT=str(args.output),
        NERO_STEPS=str(args.steps),
        NERO_BATCH=str(args.batch),
        NERO_WEIGHTS_ONLY=str(int(getattr(args, "weights_only", False))),
        NERO_SAVE_EVERY=str(min(args.steps, getattr(args, "save_every", 1000))),
        NERO_CHECKPOINT_KEEP=str(getattr(args, "keep_checkpoints", 2)),
        NERO_RESUME=str(int(bool(getattr(args, "resume", None)))),
        IMAGINAIRE_OUTPUT_ROOT=str(args.output),
    )
    if getattr(args, "cosmos_vae", None):
        os.environ["NERO_VAE"] = str(args.cosmos_vae.resolve())
    return "comparison/cosmos_config.py"


def train_cosmos(args: argparse.Namespace) -> None:
    from cosmos_policy._src.imaginaire.config import load_config
    from cosmos_policy.scripts.train import launch

    from .cosmos_checkpoint import export_trained_checkpoint, prepare_pretrained_checkpoint
    from .cosmos_config import nero_dataloader

    prepared = None
    if args.resume:
        from .checkpointing import resolve_cosmos_resume

        args.checkpoint = resolve_cosmos_resume(args.resume)
    elif not args.dry_run and args.checkpoint.suffix in (".pt", ".pth"):
        # The official DCP checkpointer deliberately ignores .pt warm starts.
        # Convert all learned tensors before launching to avoid random training.
        prepared = prepare_pretrained_checkpoint(args.checkpoint, args.output.parent / ".cosmos_dcp")
        args.checkpoint = prepared
    config_path = cosmos_environment(args, "train")
    cfg = load_config(str(config_path), ["--", "experiment=nero_comparison"], enable_one_logger=False)
    # Hydra recursively merges the source ALOHA/LIBERO loader. Replace the
    # resolved loader so unrelated constructor arguments cannot leak into NERO.
    cfg.dataloader_train = nero_dataloader(str(args.bundle), args.batch)
    if create_run_directory(args.output, resume=bool(args.resume)):
        (args.output / "resolved_config.txt").write_text(cfg.pretty_print(use_color=False))
        if prepared is not None:
            write_json(args.output / "pretrained_source.json", read_json(prepared / "source.json"))
    if not args.dry_run:
        launch(cfg, argparse.Namespace(config=str(config_path), opts=["--", "experiment=nero_comparison"]))
        if os.environ.get("NERO_SCO_BENCHMARK") == "1":
            report = read_json(args.output / "rank_progress_0.json")
            record_training_result(args, global_step=report["optimizer_step"], benchmark=True)
            return
        if int(os.environ.get("RANK", "0")) == 0:
            exported = export_trained_checkpoint(Path(cfg.job.path_local), args.output / "model.pt")
            latest = (Path(cfg.job.path_local) / "checkpoints/latest_checkpoint.txt").read_text().strip()
            record_training_result(
                args,
                global_step=int(latest.removeprefix("iter_")),
                exported_checkpoint=str(exported),
                pretrained_checkpoint=str(args.checkpoint),
            )


def normalize_xiaomi_prefix(
    prefix: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Apply the official server's timestep-specific normalization to a physical prefix."""
    prefix = finite_array(prefix, (None, 60), "Xiaomi tool-frame action prefix")
    if not 1 <= len(prefix) < 30:
        raise ValueError("Xiaomi action prefix must contain 1 to 29 actions")
    mean = finite_array(mean, (30, 60), "Xiaomi action mean")
    std = finite_array(std, (30, 60), "Xiaomi action standard deviation")
    mask = finite_array(mask, (30, 60), "Xiaomi action mask")
    if np.any(std < 0):
        raise ValueError("Xiaomi action standard deviation must be nonnegative")
    normalized = ((prefix - mean[:len(prefix)]) / (std[:len(prefix)] + 1e-6)) * mask[:len(prefix)]
    return finite_array(normalized, prefix.shape, "Xiaomi normalized action prefix")


def load_xiaomi(args: argparse.Namespace):
    import torch
    from mibot.server.deploy import load_model
    from mibot.server.runtime.client import Client
    from mibot.utils.io import build_action_mask, compose_state
    from transformers import AutoProcessor

    from .contracts import xr_state

    if args.checkpoint.is_dir():
        if (args.checkpoint / "last.ckpt").is_file():
            from mibot.models import MIMODEL
            from mmengine import Config

            cfg = Config.fromfile(str(args.checkpoint / "config.py"))
            model = MIMODEL.build(cfg.model.params.model)
            saved = torch.load(
                args.checkpoint / "last.ckpt", map_location="cpu", mmap=True, weights_only=False
            )
            state = {key.removeprefix("model."): value for key, value in saved["state_dict"].items()}
            model.load_state_dict(state, strict=True)
            model = model.eval().to(device="cuda", dtype=torch.bfloat16)
        else:
            _, model = load_model(str(args.checkpoint), "cuda")
    else:
        from mibot.models import MIMODEL

        model = MIMODEL.build({"type": "xr1"})
        checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
        state = checkpoint["module"]
        if all(key.startswith("model.") for key in state):
            state = {key.removeprefix("model."): value for key, value in state.items()}
        model.load_state_dict(state, strict=True)
        model = model.eval().to(device="cuda", dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(args.processor or "Qwen/Qwen3-VL-4B-Instruct")
    processor.tokenizer.padding_side = "right"
    normalization = read_json(args.bundle / "xiaomi/normalization.json")
    stats = {
        key: torch.tensor(value, device="cuda", dtype=torch.float32)
        for key, value in normalization.items()
    }
    mask_array = build_action_mask(30)
    mask_array[:, :8] = 0
    mask_array[:, 15:] = 0
    mask = torch.from_numpy(mask_array).to("cuda")

    def predict(state: np.ndarray, images: dict, task: str, action_prefix: np.ndarray | None = None):
        from mibot.utils.io import resize_image
        from PIL import Image

        robot = xr_state(state, args.kinematics)
        pictures = [
            resize_image(Image.fromarray(images[key]), factor=32, max_pixels=160000)
            for key in ("head", "left", "right")
        ]
        payload = processor.apply_chat_template(
            [Client._messages(task, *pictures)],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            images_kwargs={"do_resize": False},
        )
        packed = compose_state(
            robot["left_gripper_pos"],
            robot["left_arm_joint"],
            robot["right_gripper_pos"],
            robot["right_arm_joint"],
        )
        payload = {key: value.to("cuda") for key, value in payload.items()}
        state_tensor = torch.from_numpy(packed).to("cuda")
        lo, hi = stats["q01"], stats["q99"]
        valid = hi > lo
        payload["state"] = torch.where(valid, 2 * (state_tensor - lo) / (hi - lo + 1e-6) - 1, 0).clamp(-1, 1)[
            None
        ]
        payload["action"] = torch.zeros((1, 30, 60), device="cuda", dtype=torch.bfloat16)
        payload["action_mask"] = mask[None]
        if action_prefix is not None:
            normalized = normalize_xiaomi_prefix(
                action_prefix, normalization["mean"], normalization["std"], mask_array
            )
            payload["action"][0, :len(normalized)] = torch.from_numpy(normalized).to("cuda", dtype=torch.bfloat16)
            payload["prefix_length"] = len(normalized)
        with torch.inference_mode():
            actions = model.generate(payload) * mask
            actions = (actions * (stats["std"] + 1e-6) + stats["mean"]) * mask
        return xr_absolute_eef(actions[0].float().cpu().numpy(), state, args.kinematics), "eef"

    return predict


def load_g05(args: argparse.Namespace):
    from g05.models.g05.inferencer import PolicyInferencer
    from g05.utils.checkpoint.ckpt_utils import find_run_dir, load_config_from_run_dir
    from g05.utils.config.config_resolvers import register_default_resolvers

    register_default_resolvers()
    run_dir = find_run_dir(str(args.checkpoint))
    cfg = load_config_from_run_dir(run_dir, str(args.checkpoint), [])
    configure_g05_inference(cfg, args.g05_decoder, args.g05_dtype)
    if "nero_right" not in cfg.data.processors:
        raise ValueError(
            "G0.5 live NERO inference requires a NERO-finetuned checkpoint with its own processors/statistics"
        )
    module = source_module(args.upstream / "scripts/serve_policy.py", "nero_g05_serve")
    policy, processor = module.setup(cfg, device="cuda")

    class CheckedInferencer(PolicyInferencer):
        def forward_batch(self, batch: dict) -> dict:
            result = super().forward_batch(batch)
            if args.g05_decoder == "ar":
                tokens = result.get("decoded_action_tokens")
                require_g05_action_tokens(
                    [value.detach().cpu().numpy() for value in tokens] if tokens is not None else None
                )
            return result

    inferencer = CheckedInferencer(policy, processor, device="cuda")
    tokenizer_config = cfg.tokenizer.vq_config
    args.g05_allow_gripper_hold = (
        args.g05_decoder == "ar"
        and bool(tokenizer_config.get("dropout_noop_parts", False))
        and any(pattern in "right_gripper" for pattern in tokenizer_config.get("rule_based_key_patterns", []))
    )
    args.g05_gripper_hold_count = 0

    def predict(state: np.ndarray, images: dict, task: str):
        raw = {
            "images": {
                key: images[camera].transpose(2, 0, 1)
                for camera, key in (
                    ("head", "head_rgb"),
                    ("left", "left_wrist_rgb"),
                    ("right", "right_wrist_rgb"),
                )
            },
            "state": {"right_arm": state[:7], "right_gripper": state[7:]},
            "task": task,
            "embodiment_type": "nero_right",
            "frequency": 30,
        }
        result = inferencer.infer_one(module.build_obs_dict(raw, processor))
        absent = set(result.get("_absent_keys", set()))
        parts = {
            key: result[key][0].float().cpu().numpy()
            for key in ("right_arm", "right_gripper")
            if key in result
        }
        actions = g05_joint_chunk(parts, state, absent, allow_gripper_hold=args.g05_allow_gripper_hold)
        if "right_gripper" in absent:
            args.g05_gripper_hold_count += 1
        return actions, "joint"

    return predict


def load_cosmos(args: argparse.Namespace):
    import cv2
    from cosmos_policy._src.predict2.utils.model_loader import load_model_from_checkpoint
    from cosmos_policy.experiments.robot.aloha.deploy import DeployConfig
    from cosmos_policy.experiments.robot.cosmos_utils import (
        get_action,
        init_t5_text_embeddings_cache,
        load_dataset_stats,
    )

    cfg = DeployConfig(
        config="nero_comparison",
        config_file=str(cosmos_environment(args, "predict")),
        ckpt_path=str(args.checkpoint),
        dataset_stats_path=str(args.bundle / "cosmos/dataset_statistics.json"),
        t5_text_embeddings_path=str(args.bundle / "cosmos/t5_embeddings.pkl"),
        chunk_size=50,
        num_open_loop_steps=50,
        use_proprio=True,
        normalize_proprio=True,
        unnormalize_actions=True,
        use_third_person_image=True,
        use_wrist_image=True,
        num_wrist_images=2,
        trained_with_image_aug=True,
        use_jpeg_compression=False,
        flip_images=False,
    )
    stats = load_dataset_stats(str(args.bundle / "cosmos/dataset_statistics.json"))
    init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    overrides = ["model.config.fsdp_shard_size=1"]
    if args.cosmos_vae is not None:
        overrides.append(f"model.config.tokenizer.vae_pth={args.cosmos_vae}")
    # Apply local assets after the inference experiment has been composed;
    # native inference composition can otherwise restore its HF tokenizer URI.
    model, _ = load_model_from_checkpoint(
        experiment_name=cfg.config,
        s3_checkpoint_dir=cfg.ckpt_path,
        config_file=cfg.config_file,
        load_ema_to_reg=False,
        experiment_opts=overrides,
    )
    model = model.eval().to("cuda")

    def predict(state: np.ndarray, images: dict, task: str):
        # Match NeroCosmosDataset's first resize; native preprocessing stacks
        # the views before its crop and therefore requires equal dimensions.
        pictures = {name: cv2.resize(value, (224, 224)) for name, value in images.items()}
        result = get_action(
            cfg,
            model,
            stats,
            {
                "primary_image": pictures["head"],
                "left_wrist_image": pictures["left"],
                "right_wrist_image": pictures["right"],
                "proprio": state,
            },
            task,
        )
        return joint_chunk(result["actions"], 50), "joint"

    return predict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["g05", "xiaomi", "cosmos"], required=True)
    parser.add_argument("--operation", choices=["train", "predict", "serve", "t5"], required=True)
    for name in ("upstream", "bundle", "checkpoint", "output", "input", "assets"):
        parser.add_argument(f"--{name}", type=Path, required=name in ("upstream", "bundle", "output"))
    parser.add_argument("--processor")
    parser.add_argument("--text-encoder")
    parser.add_argument("--cosmos-vae", type=Path)
    parser.add_argument("--g05-decoder", choices=["ar", "fm"], default="ar")
    parser.add_argument("--g05-dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--grad-accumulation", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--keep-checkpoints", type=int, default=2)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--weights-only", action="store_true")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.grad_accumulation < 1:
        parser.error("Gradient accumulation must be positive")
    if args.grad_accumulation != 1 and (args.model != "xiaomi" or args.operation != "train"):
        parser.error("Non-default gradient accumulation is currently supported by Xiaomi training only")
    for name in ("upstream", "bundle", "checkpoint", "output", "input", "assets", "resume"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    enter_upstream(args.model, args.upstream)
    import torch

    torch.set_num_threads(4)
    if args.operation == "train":
        if not args.checkpoint or not args.checkpoint.exists():
            raise FileNotFoundError("A real pretrained checkpoint is required")
        if args.resume:
            completed = resume_step(args.model, args.resume)
            if completed > args.steps:
                raise ValueError("Resume step exceeds the requested total optimizer steps")
            if completed == args.steps:
                if not args.resume.resolve().is_relative_to(args.output):
                    raise ValueError("A completed checkpoint must belong to this output directory")
                details: dict[str, Any] = {}
                if args.model == "cosmos" and int(os.environ.get("RANK", "0")) == 0:
                    from .checkpointing import resolve_cosmos_resume
                    from .cosmos_checkpoint import export_trained_checkpoint

                    source = resolve_cosmos_resume(args.resume)
                    exported = export_trained_checkpoint(source.parent.parent, args.output / "model.pt")
                    details["exported_checkpoint"] = str(exported)
                record_training_result(
                    args, global_step=completed, recovered_completed_checkpoint=True, **details
                )
                return
        {"g05": train_g05, "xiaomi": train_xiaomi, "cosmos": train_cosmos}[args.model](args)
        return
    if args.operation == "t5":
        from cosmos_policy.datasets.t5_embedding_utils import generate_t5_embeddings, save_embeddings

        if (args.bundle / "cosmos/t5_embeddings.pkl").exists():
            raise FileExistsError(
                "This bundle already has T5 embeddings; use a new bundle to regenerate them"
            )
        commands = read_json(args.bundle / "manifest.json")["task_instructions"]
        if args.text_encoder:
            import torch
            from cosmos_policy._src.predict2.inference.get_t5_emb import CosmosT5TextEncoder

            encoder = CosmosT5TextEncoder(model_name=args.text_encoder, local_files_only=True)
            embeddings = {
                task: encoder.encode_prompts([task]).to(dtype=torch.bfloat16).cpu() for task in commands
            }
        else:
            embeddings = generate_t5_embeddings(commands)
        for task, value in embeddings.items():
            if value.shape != (1, 512, 1024) or not torch.isfinite(value).all() or not torch.any(value != 0):
                raise ValueError(f"Invalid T5 embedding for task: {task}")
        saved = save_embeddings(embeddings, str(args.bundle / "cosmos"))
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(
            args.output / "embeddings.json",
            {
                "path": saved,
                "tasks": commands,
                "encoder": args.text_encoder or "google-t5/t5-11b",
                "shape": [1, 512, 1024],
                "dtype": "bfloat16",
                "finite_nonzero": True,
                "cuda_max_memory_bytes": torch.cuda.max_memory_allocated(),
            },
        )
        return
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this environment")
    if args.model == "xiaomi":
        # The requesting host supplies its SDK FK results; the model environment
        # does not need the robot SDK or access to any hardware device.
        from .offline import RequestKinematics

        args.kinematics = RequestKinematics()
    predictor = {"g05": load_g05, "xiaomi": load_xiaomi, "cosmos": load_cosmos}[args.model](args)

    def execute(payload: dict) -> Prediction:
        if "action_prefix" in payload and args.model != "xiaomi":
            raise ValueError("Action prefixes are supported only by Xiaomi")
        state, images = observation(
            payload["state"],
            {name: payload[name] for name in ("head", "left", "right")},
            str(payload["task"]),
        )
        if args.model == "xiaomi":
            args.kinematics.set_request(state, payload["eef_position"], payload["eef_rotation"])
        torch.cuda.synchronize()
        started = time.monotonic()
        if args.model == "xiaomi":
            actions, space = predictor(state, images, str(payload["task"]), action_prefix=payload.get("action_prefix"))
        else:
            actions, space = predictor(state, images, str(payload["task"]))
        torch.cuda.synchronize()
        return Prediction(actions, space, time.monotonic() - started, args.model)

    if args.operation == "serve":
        from .transport import serve

        serve(execute, args.port, metadata={"model": args.model, "pid": os.getpid()})
        return
    if args.input is None:
        raise ValueError("--input is required for offline prediction")
    if args.warmup < 0 or args.repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats must be positive")
    with np.load(args.input, allow_pickle=False) as payload:
        data = dict(payload)
    for _ in range(args.warmup):
        execute(data)
    loading_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    measurements = [execute(data) for _ in range(args.repeats)]
    result = measurements[-1]
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "prediction.npz", actions=result.actions)
    write_json(
        args.output / "prediction.json",
        {
            "model": args.model,
            **(
                {
                    "decoder": args.g05_decoder,
                    "weight_dtype": args.g05_dtype,
                    "native_gripper_hold_enabled": args.g05_allow_gripper_hold,
                    "predictions_using_gripper_hold": args.g05_gripper_hold_count,
                }
                if args.model == "g05"
                else {}
            ),
            "space": result.space,
            "seconds": result.seconds,
            "shape": list(result.actions.shape),
            "cuda_max_memory_bytes": torch.cuda.max_memory_allocated(),
            "cuda_loading_and_warmup_peak_bytes": loading_peak,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "latencies_seconds": [sample.seconds for sample in measurements],
            "median_seconds": float(np.median([sample.seconds for sample in measurements])),
            "checkpoint": str(args.checkpoint),
            "bundle": str(args.bundle),
        },
    )


if __name__ == "__main__":
    main()
