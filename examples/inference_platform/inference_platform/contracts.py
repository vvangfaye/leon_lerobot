"""Explicit observation/action contracts; no dimension-only inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lerobot.utils.recap import load_recap_metadata

from .camera_fallbacks import CameraFallbacks
from .native_models import NATIVE_MODELS, validate_native

CAMERAS = {
    "head": "head",
    "base_0_rgb": "head",
    "camera_top": "head",
    "left": "left",
    "left_wrist_0_rgb": "left",
    "camera_wrist_left": "left",
    "right": "right",
    "right_wrist_0_rgb": "right",
    "camera_wrist_right": "right",
}
EEF_NAMES = ["eef_x", "eef_y", "eef_z", *[f"rot6d_col{c}_{a}" for c in (0, 1) for a in "xyz"], "gripper"]
LINGBOT_MODEL = "lingbot_vla_v2"
RIGHT_ARM_MODELS = {"dm05": "DM0.5", "lawam": "LaWAM", LINGBOT_MODEL: "LingBot-VLA 2.0"}
SUPPORTED_MODELS = ("pi05", "fastwam", *RIGHT_ARM_MODELS, *NATIVE_MODELS)
ADJUSTABLE_CHUNK_MODELS = ("pi05", *RIGHT_ARM_MODELS, *NATIVE_MODELS)


def action_chunk_settings(raw: dict, settings: dict) -> dict[str, int]:
    """Keep the checkpoint's training horizon separate from receding-horizon playback."""
    trained_prediction = (
        raw.get("action_horizon") if raw.get("type") in ("fastwam", "lawam") else raw.get("chunk_size", 50)
    )
    trained_execution = raw.get("n_action_steps", 50)
    if (
        type(trained_prediction) is not int or type(trained_execution) is not int
        or not 1 <= trained_execution <= trained_prediction <= 100
    ):
        raise ValueError("动作段长度必须为 1–100")
    prediction, execution = trained_prediction, trained_execution
    # RTC keeps its existing asynchronous queue and scheduling contract.
    if raw.get("type") in ADJUSTABLE_CHUNK_MODELS and not settings.get("rtcEnabled", False):
        prediction = settings.get("predictionSteps", 0)
        execution = settings.get("executionSteps", 0)
        if type(prediction) is not int or type(execution) is not int:
            raise ValueError("预测步数和执行步数必须为整数；0 表示使用模型默认值")
        prediction = prediction or trained_prediction
        execution = execution or min(trained_execution, prediction)
        if not 1 <= execution <= prediction <= trained_prediction:
            raise ValueError(f"需要 1 ≤ 执行步数 ≤ 预测步数 ≤ 模型训练长度 {trained_prediction}")
    return {
        "trained_prediction_steps": trained_prediction,
        "trained_execution_steps": trained_execution,
        "prediction_steps": prediction,
        "execution_steps": execution,
    }


def checkpoint_action_names(path: Path, raw: dict) -> list | None:
    """Recover FastWAM's channel order from its saved training dataset metadata."""
    names = raw.get("action_feature_names")
    if names is not None or raw.get("type") != "fastwam":
        return names
    training = json.loads((path / "train_config.json").read_text())
    root = training.get("dataset", {}).get("root")
    if not isinstance(root, str) or not Path(root).is_absolute():
        raise ValueError("FastWAM 缺少训练数据的绝对路径，无法核对动作名称")
    features = json.loads((Path(root) / "meta/info.json").read_text())["features"]
    names = features["action"].get("names")
    if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
        raise ValueError("FastWAM 训练数据缺少动作名称")
    if features["observation.state"].get("names") != names or any(
        features[key].get("shape") != raw[section][key].get("shape")
        for key, section in (("action", "output_features"), ("observation.state", "input_features"))
    ):
        raise ValueError("FastWAM 训练数据的状态/动作顺序或维数与 checkpoint 不一致")
    return names


class Contract:
    def __init__(self, path: str, config: dict) -> None:
        self.path = Path(path).expanduser().resolve()
        self.config = {key: config[key] for key in ("robot", "arms", "space")}
        self.model_type = config.get("model", "pi05")
        if self.model_type not in SUPPORTED_MODELS:
            raise ValueError("本平台支持 π0.5、DM0.5、FastWAM、LaWAM、LingBot-VLA 2.0、Xiaomi、G0.5 和 Cosmos Policy")
        self.raw = json.loads((self.path / "config.json").read_text())
        if self.raw.get("type") != self.model_type:
            raise ValueError("checkpoint 与所选模型类型不一致")
        self.native_deployment = None
        if self.model_type in NATIVE_MODELS:
            if self.config != {"robot": "nero", "arms": "single", "space": "joint"}:
                raise ValueError("这批原生模型检查点仅适用于 NERO 单右臂、关节空间")
            self.native_deployment = validate_native(self.path, self.raw)
        self.recap_metadata = load_recap_metadata(self.path)
        if self.recap_metadata is not None and (
            self.model_type != "pi05" or self.raw.get("rtc_training_max_delay", 0) != 0
        ):
            raise ValueError("RECAP 首版需要无 RTC 训练的 π0.5 checkpoint")
        self.count = {"nero": 7, "piper": 6}[config["robot"]]
        self.sides = ["left", "right"] if config["arms"] == "dual" else [""]
        base = (
            [*[f"joint{i}.pos" for i in range(1, self.count + 1)], "gripper.pos"]
            if config["space"] == "joint"
            else EEF_NAMES
        )
        self.names = checkpoint_action_names(self.path, self.raw)
        expected = [f"{side}.{name}" if side else name for side in self.sides for name in base]
        if self.names != expected:
            # Explicitly sided single-arm checkpoints retain their side contract.
            matches = [
                side for side in ("left", "right") if self.names == [f"{side}.{name}" for name in base]
            ]
            if config["arms"] != "single" or len(matches) != 1:
                raise ValueError("动作名称/顺序与所选机械臂、单/双臂、关节/EEF 不一致；不按维数猜测")
            self.sides = matches
        self.dim = len(self.names)
        if self.raw.get("input_features", {}).get("observation.state", {}).get("shape") != [
            self.dim
        ] or self.raw.get("output_features", {}).get("action", {}).get("shape") != [self.dim]:
            raise ValueError("状态、动作维数与动作名称不一致")
        if self.raw.get("use_peft") or self.raw.get("rtc_config"):
            raise ValueError("需要完整权重，暂不支持 PEFT / RTC checkpoint")
        if self.model_type == "fastwam":
            if self.raw.get("n_obs_steps", 1) != 1 or self.raw.get("toggle_action_dimensions"):
                raise ValueError("FastWAM 当前仅支持单帧观测与物理单位动作，不支持动作开关转换")
            if self.raw.get("action_dim") != self.dim or self.raw.get("proprio_dim") != self.dim:
                raise ValueError("FastWAM 动作与本体状态维数不一致")
        if self.model_type in RIGHT_ARM_MODELS and (
            self.config != {"robot": "nero", "arms": "single", "space": "joint"}
            or self.sides != ["right"] or self.raw.get("n_obs_steps", 1) != 1
        ):
            label = RIGHT_ARM_MODELS[self.model_type]
            raise ValueError(f"此平台的 {label} 部署要求显式右臂动作名称和 NERO 单臂关节空间")
        self.cameras = {}
        for key, feature in self.raw["input_features"].items():
            if key == "observation.state":
                continue
            if not key.startswith("observation.images.") or feature.get("type") != "VISUAL":
                raise ValueError(f"暂不支持输入 {key}")
            role = CAMERAS.get(key.removeprefix("observation.images."))
            if role is None or role in self.cameras.values():
                raise ValueError(f"无法唯一映射相机 {key}；支持 head/left/right 和 base/wrist_0_rgb")
            if len(feature["shape"]) != 3 or feature["shape"][0] != 3:
                raise ValueError("仅支持三通道 RGB 相机输入")
            self.cameras[key] = role
        if not self.cameras:
            raise ValueError("checkpoint 缺少相机输入")
        self.camera_fallbacks = CameraFallbacks(self.path, self.raw.get("camera_fallbacks", {}), self.cameras)
        if self.model_type == LINGBOT_MODEL and (
            set(self.cameras.values()) != {"head", "left", "right"} or self.camera_fallbacks.roles
        ):
            raise ValueError("LingBot-VLA 2.0 需要三路实时 RGB 相机")
        required = () if self.native_deployment else ("model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json")
        for name in required:
            if not (self.path / name).is_file():
                raise ValueError(f"checkpoint 缺少 {name}")
        self.action_chunk = action_chunk_settings(self.raw, config)
        self.steps = self.action_chunk["execution_steps"]
        self.prediction_steps = self.action_chunk["prediction_steps"]

    def prediction_options(self) -> dict[str, int]:
        return {"prediction_steps": self.prediction_steps} if self.model_type in ADJUSTABLE_CHUNK_MODELS else {}

    def bind(self, status: dict) -> tuple[dict, dict]:
        if not status["confirmed"] or status["config"] != self.config:
            raise ValueError("请先连接设备，按当前机械臂/动作空间确认用途")
        followers = {
            d["role"].removesuffix("_follower"): d["id"]
            for d in status["devices"]
            if d["kind"] == "arm" and d["role"].endswith("_follower")
        }
        if len(followers) != len(self.sides):
            raise ValueError("从臂数量与 checkpoint 不一致")
        sides = list(followers) if self.sides == [""] else self.sides
        if set(sides) != set(followers):
            raise ValueError("checkpoint 左/右臂与所分配从臂不一致")
        cameras = {d["role"]: d["id"] for d in status["devices"] if d["kind"] == "camera" and d["role"]}
        missing = set(self.cameras.values()) - cameras.keys() - self.camera_fallbacks.roles
        if missing:
            raise ValueError(
                "缺少模型需要的相机：" + ", ".join(sorted(missing))
            )
        return {side: followers[side] for side in sides}, {
            key: cameras[role] for key, role in self.cameras.items() if role in cameras
        }

    def state(self, samples: dict, arms: dict) -> np.ndarray:
        result = []
        for side in arms:
            sample = samples[arms[side]]
            q, g = sample["joint_radians"], sample["gripper_m"]
            if len(q) != self.count or not np.isfinite([*q, g]).all() or not -0.002 <= g <= 0.102:
                raise ValueError("机械臂原始反馈无效")
            if self.config["space"] == "joint":
                result.extend([*q, float(np.clip(g, 0, 0.1))])
            else:
                from .kinematics import eef

                result.extend(eef(self.config["robot"], q, g))
        # Xiaomi's EEF predictions are converted back to physical joints using
        # this measured seed. Only its model observation may be rounded to fp32.
        return np.asarray(result, dtype=np.float64 if self.model_type == "xiaomi" else np.float32)

    def actions(self, actions: np.ndarray) -> np.ndarray:
        result = np.asarray(actions, dtype=float)
        if (
            result.ndim != 2
            or result.shape[1] != self.dim
            or not 1 <= len(result) <= self.prediction_steps
            or not np.isfinite(result).all()
        ):
            raise ValueError("模型返回的动作形状或数值无效")
        return result
