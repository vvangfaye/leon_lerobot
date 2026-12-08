"""An isolated policy process. Loading/predicting never opens hardware."""

from __future__ import annotations

import contextlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from .contracts import LINGBOT_MODEL, action_chunk_settings
from .native_models import NATIVE_MODELS, native_policy


def make_policy_process(path: str) -> object:
    model = json.loads((Path(path) / "config.json").read_text()).get("type")
    if model == LINGBOT_MODEL:
        return LingBotPolicyProcess(path)
    return native_policy(path) if model in NATIVE_MODELS else PolicyProcess(path)


def policy_worker(pipe: Any, path: str) -> None:
    # Everything must be local: the selected checkpoint includes its processors
    # and tokenizer. An incomplete checkpoint fails instead of fetching a model.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        import draccus
        import numpy as np
        import torch

        from lerobot.inference.contracts import ExecutionMode
        from lerobot.inference.prediction import chunk_inference_context
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pretrained import PreTrainedPolicy
        from lerobot.policies.rtc.configuration_rtc import RTCConfig
        from lerobot.policies.rtc.relative import reanchor_relative_rtc_prefix
        from lerobot.processor import (
            NormalizerProcessorStep,
            RelativeActionsProcessorStep,
            TransitionKey,
            create_transition,
        )
        from lerobot.utils.recap import condition_recap_task, load_recap_metadata

        torch.set_num_threads(4)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        saved_config = json.loads((Path(path) / "config.json").read_text())
        model_type = saved_config["type"]
        recap_metadata = load_recap_metadata(path)
        if recap_metadata is not None and model_type != "pi05":
            raise ValueError("RECAP requires a PI05 checkpoint")
        policy_kwargs = {}
        pre_overrides = {}
        if model_type == "pi05":
            from lerobot.policies.pi05.configuration_pi05 import PI05Config
            from lerobot.policies.pi05.modeling_pi05 import PI05Policy

            policy_class = PI05Policy
            # The platform validates camera fallbacks separately from the model schema.
            model_config = {key: value for key, value in saved_config.items() if key not in ("type", "camera_fallbacks")}
            cfg = draccus.decode(PI05Config, model_config)
            cfg.compile_model, cfg.gradient_checkpointing = False, False
        elif model_type == "dm05":
            from lerobot.policies.dm05.configuration_dm05 import DM05Config
            from lerobot.policies.dm05.modeling_dm05 import DM05Policy

            policy_class = DM05Policy
            cfg = DM05Config.from_pretrained(path, local_files_only=True)
            cfg.compile_model = cfg.vlm_gradient_checkpointing = cfg.ae_gradient_checkpointing = False
            processor_dir = Path(path) / "dm05_processor"
            if not (processor_dir / "processor_config.json").is_file():
                raise ValueError("DM0.5 checkpoint 缺少随附的 Gemma 处理器")
            pre_overrides["dm05_tokenizer_processor"] = {"processor_name_or_path": str(processor_dir)}
        elif model_type == "fastwam":
            from lerobot.policies.fastwam.configuration_fastwam import FastWAMConfig
            from lerobot.policies.fastwam.modeling_fastwam import FastWAMPolicy

            policy_class = FastWAMPolicy
            cfg = FastWAMConfig.from_pretrained(path, local_files_only=True)
            cfg.compile_action_infer, cfg.use_gradient_checkpointing = False, False
        elif model_type == "lawam":
            from lerobot.policies.lawam.configuration_lawam import LaWAMConfig
            from lerobot.policies.lawam.modeling_lawam import LaWAMPolicy

            policy_class = LaWAMPolicy
            model_config = {
                key: value for key, value in saved_config.items()
                if key not in ("type", "camera_fallbacks", "action_feature_names")
            }
            cfg = draccus.decode(LaWAMConfig, model_config)
            vlm_config_dir = Path(path) / "base_vlm"
            if not (vlm_config_dir / "config.json").is_file():
                raise ValueError("LaWAM checkpoint 缺少随附的 base_vlm 配置和处理器")
            policy_kwargs["vlm_config_dir"] = str(vlm_config_dir)
            pre_overrides["lawam_qwen_inputs"] = {"model_id": str(vlm_config_dir)}
        else:
            raise ValueError(f"Unsupported policy: {model_type}")
        # Keep DM0.5's full-precision weights in host memory while loading so
        # CUDA only holds the initialized policy, not a second copy of the file.
        cfg.device = "cpu" if model_type == "dm05" else device
        cfg.pretrained_path = path
        # PI05's conversion loader catches weight errors and can return random
        # weights. Native saved checkpoints must use the strict base loader.
        if model_type == "dm05":
            policy = policy_class.from_pretrained(path, config=cfg, local_files_only=True, strict=True).to(device).eval()
        else:
            policy = PreTrainedPolicy.from_pretrained.__func__(
                policy_class, path, config=cfg, local_files_only=True, strict=True, **policy_kwargs,
            ).eval()
        pre, post = make_pre_post_processors(
            cfg,
            pretrained_path=path,
            preprocessor_overrides={**pre_overrides, "device_processor": {"device": device}},
        )
        normalizer = next((s for s in pre.steps if isinstance(s, NormalizerProcessorStep)), None)
        relative = next(
            (s for s in pre.steps if isinstance(s, RelativeActionsProcessorStep) and s.enabled), None
        )
        active_rtc = None
        pipe.send({"ok": True, "device": device})
        while True:
            request = pipe.recv()
            if request["op"] == "close":
                break
            if request["op"] == "reset":
                policy.reset()
                pre.reset()
                post.reset()
                pipe.send({"ok": True})
                continue
            if model_type in ("pi05", "dm05", "lawam"):
                chunk = action_chunk_settings(saved_config, {
                    "predictionSteps": request.get("prediction_steps", 0),
                })
            if model_type == "pi05":
                # Sequence length is dynamic; weights and saved config stay unchanged.
                cfg.chunk_size = chunk["prediction_steps"]
            obs = {
                "observation.state": torch.from_numpy(request["state"]),
                "task": condition_recap_task(request["task"], recap_metadata),
            }
            for key, rgb in request["images"].items():
                obs[key] = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255
            options = request.get("rtc")
            if options and recap_metadata is not None:
                raise ValueError("RECAP 首版请关闭 RTC")
            if options and model_type != "pi05":
                label = {"dm05": "DM0.5", "lawam": "LaWAM", "fastwam": "FastWAM"}[model_type]
                raise ValueError(f"{label} 尚未接入 RTC，请关闭 RTC 后运行")
            if options != active_rtc:
                cfg.rtc_config = RTCConfig(**options) if options else None
                policy.init_rtc_processor()
                active_rtc = options
            mode = (
                ExecutionMode.RTC_TRAINED if options["mode"] == "trained" else ExecutionMode.RTC_GUIDED
            ) if options else ExecutionMode.CHUNK
            started = time.monotonic()
            # Guided RTC needs ordinary tensors: inference_mode would prevent
            # the denoising correction from temporarily enabling autograd.
            with chunk_inference_context(mode):
                batch = pre(obs)
                kwargs = {}
                if options:
                    prefix = request.get("prefix")
                    if prefix is not None:
                        prefix = torch.as_tensor(prefix, dtype=torch.float32)
                        if prefix.ndim != 2 or prefix.shape[1] != cfg.output_features["action"].shape[0] \
                                or not torch.isfinite(prefix).all():
                            raise ValueError("RTC prefix must contain finite canonical actions")
                        # Prefixes are the actual planned (including clipped)
                        # targets, not unexecuted raw model proposals.
                        if relative is not None:
                            prefix = reanchor_relative_rtc_prefix(
                                prefix, relative.get_cached_state(), relative, normalizer, device
                            )
                        elif normalizer is not None:
                            prefix = normalizer(create_transition(action=prefix))[TransitionKey.ACTION]
                        prefix = prefix.to(device)
                    kwargs = {"prev_chunk_left_over": prefix,
                              "inference_delay": int(request.get("inference_delay", 0)),
                              "execution_horizon": options["execution_horizon"]}
                # DM0.5 was trained with BF16 autocast and has mixed-precision
                # VLM and action-expert parameters in its final checkpoint.
                with torch.autocast(device, dtype=torch.bfloat16, enabled=model_type == "dm05" and device == "cuda"):
                    actions = policy.predict_action_chunk(batch, **kwargs)
                if model_type in ("dm05", "lawam"):
                    actions = actions[:, :chunk["prediction_steps"]]
                elif model_type != "pi05" or options:
                    actions = actions[:, : cfg.n_action_steps]
                # Run the saved postprocessor over the full chunk, including its
                # shared relative-action anchor, before returning physical units.
                actions = post(actions).squeeze(0).float().cpu().numpy()
                if not np.isfinite(actions).all():
                    raise ValueError("Policy returned non-finite actions")
            pipe.send(
                {"ok": True, "actions": actions, "inference_ms": round((time.monotonic() - started) * 1000)}
            )
    except EOFError:
        pass
    except BaseException as exc:
        with contextlib.suppress(BrokenPipeError, OSError):
            pipe.send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        pipe.close()


class PolicyProcess:
    def __init__(self, path: str) -> None:
        context = mp.get_context("spawn")
        self.pipe, child = context.Pipe()
        self.process = context.Process(
            target=policy_worker, args=(child, path), daemon=True, name="inference-policy"
        )
        self.process.start()
        child.close()
        self.call_lock = threading.Lock()

    def receive(self, check: Callable, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            check()
            if self.pipe.poll(0.05):
                try:
                    result = self.pipe.recv()
                except EOFError as exc:
                    raise ValueError("模型进程退出，请查看启动终端并重新加载") from exc
                if not result.get("ok"):
                    raise ValueError(result.get("error", "模型进程异常"))
                return result
            if not self.is_alive():
                raise ValueError(f"模型进程退出（{self.exitcode}），请重新加载")
            if time.monotonic() >= deadline:
                raise ValueError("模型操作超时，请重新加载")

    def load(self, check: Callable) -> dict:
        return self.receive(check, 300)

    @property
    def exitcode(self) -> int | None:
        return self.process.exitcode

    def is_alive(self) -> bool:
        return self.process.is_alive()

    def call(self, request: dict, check: Callable) -> dict:
        with self.call_lock:
            check()
            self.pipe.send(request)
            return self.receive(check, 60)

    def close(self) -> None:
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(2)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(1)
        self.pipe.close()


class LingBotPolicyProcess(PolicyProcess):
    """Run the pinned LingBot build in a clean interpreter over the same policy pipe."""

    def __init__(self, path: str) -> None:
        root = Path(__file__).resolve().parents[3] / "outputs/model_comparison"
        training = root / "next_models_nero_20261124"
        runtime = root / "lingbot_vla_v2_eta_50000_20261127"
        source = training / "upstream/lerobot-v070/src"
        settings = runtime / "server.json"
        if not all(entry.exists() for entry in (source / "lerobot", settings, runtime / "serve_lingbot.py")):
            raise ValueError("缺少 LingBot-VLA 2.0 的本机训练源码或部署配置")
        env = dict(os.environ)
        env.update(
            PYTHONPATH=os.pathsep.join(
                map(str, (runtime, runtime / "runtime", training / "runtime/lerobot", source))
            ),
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4",
        )
        session = runtime / "platform_sessions" / uuid4().hex
        session.mkdir(mode=0o700, parents=True)
        self.log_path = session / "worker.log"
        self.call_lock = threading.Lock()
        self.pipe, child = mp.get_context("spawn").Pipe()
        try:
            with self.log_path.open("wb") as log:
                self.process = subprocess.Popen(
                    [sys.executable, "-u", str(Path(__file__).with_name("lingbot_worker.py")),
                     str(child.fileno()), path, str(settings)],
                    pass_fds=(child.fileno(),), env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT,
                )
        except BaseException:
            self.pipe.close()
            raise
        finally:
            child.close()

    @property
    def exitcode(self) -> int | None:
        return self.process.poll()

    def is_alive(self) -> bool:
        return self.exitcode is None

    def close(self) -> None:
        try:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
        finally:
            self.pipe.close()
