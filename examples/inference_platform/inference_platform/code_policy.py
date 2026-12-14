"""Data contract for Python-generated trajectories executed by the existing NERO owner."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .motion import plan

ROOT = Path(__file__).resolve().parents[3]
BODY_PROGRAM = ROOT / "outputs/robot_harness/code_policy/body.json"
CODE_TASKS = frozenset({"body", "ball", "flat", "fork", "bullet"})
BODY_TASK = "Pick up the massage gun body, place it in its matching tray slot, open the gripper and retract."
CONFIG = {"robot": "nero", "arms": "single", "space": "joint"}
CAMERAS = {f"observation.images.{role}": role for role in ("head", "right", "left")}
# A fixed commissioning envelope shared with the direct NERO controller. Runtime
# additionally intersects this with the actual controller's measured limits.
JOINT_LIMITS = np.radians(
    [
        [-155.0, 155.0],
        [-100.0, 100.0],
        [-158.0, 158.0],
        [-58.0, 123.0],
        [-158.0, 158.0],
        [-42.0, 50.0],
        [-90.0, 90.0],
    ]
)
JOINT_SPEED = np.radians(5.0)
ENTRY_TOLERANCE = np.radians(2.0)
MAX_STEP = np.radians(5.0)
GRIPPER_SPEED = 0.01
MAX_WIDTH = 0.07
PHASES = ("approach", "grasp", "lift", "transfer", "place", "release", "retract")
REQUIREMENTS = {
    "approach": {"object_supported": True, "object_held": False, "in_target": False, "pose_acceptable": True},
    "grasp": {"object_supported": True, "object_held": False, "in_target": False, "pose_acceptable": True},
    "lift": {"object_held": True, "gripper_released": False},
    "transfer": {"object_held": True, "gripper_released": False},
    "place": {"object_held": True, "gripper_released": False},
    "release": {"object_supported": True, "in_target": True, "pose_acceptable": True},
    "retract": {"object_held": False, "object_supported": True, "in_target": True, "gripper_released": True},
}


class CodeContract:
    """The code path uses physical joint feedback and camera roles, independent of any checkpoint."""

    config = CONFIG
    cameras = CAMERAS
    sides = ["right"]
    count = 7
    dim = 8
    model_type = "code"

    @staticmethod
    def bind(status: dict) -> tuple[dict[str, str], dict[str, str]]:
        if not status["confirmed"] or status["config"] != CONFIG:
            raise ValueError("请确认 NERO 单右臂关节空间设备用途")
        followers = [
            device
            for device in status["devices"]
            if device["kind"] == "arm" and device["role"].endswith("_follower")
        ]
        if [(device["role"], device["id"], device["phase"]) for device in followers] != [
            ("right_follower", "can1", "ready")
        ]:
            raise ValueError("Code Policy 需要已确认的右从臂 can1")
        cameras = {
            device["role"]: device["id"]
            for device in status["devices"]
            if device["kind"] == "camera" and device["phase"] == "ready"
        }
        if not {"head", "right"} <= cameras.keys():
            raise ValueError("Code Policy 需要实时头部和右腕相机")
        return {"right": "can1"}, {key: cameras[role] for key, role in CAMERAS.items() if role in cameras}

    @staticmethod
    def state(samples: dict, arms: dict) -> np.ndarray:
        sample = samples[arms["right"]]
        point = np.asarray([*sample["joint_radians"], sample["gripper_m"]], dtype=float)
        if point.shape != (8,) or not np.isfinite(point).all() or not -0.002 <= point[-1] <= 0.072:
            raise ValueError("Code Policy 关节或夹爪反馈无效")
        return point

    @staticmethod
    def actions(actions: np.ndarray) -> np.ndarray:
        return actions


@dataclass(frozen=True)
class CodeSegment:
    phase: str
    frames: tuple[int, int]
    points: np.ndarray


@dataclass(frozen=True)
class CodeProgram:
    path: Path
    digest: str
    source: dict
    start: np.ndarray
    segments: tuple[CodeSegment, ...]
    task_id: str = "body"

    @classmethod
    def load(cls, path: Path, *, expected_task: str | None = None) -> CodeProgram:
        if path.stat().st_size > 256 * 1024:
            raise ValueError("Code Policy 轨迹文件超过 256 KB")
        raw = path.read_bytes()
        data = json.loads(raw)
        if (
            not isinstance(data, dict)
            or type(data.get("version")) is not int
            or data["version"] != 1
            or not isinstance(data.get("task_id"), str)
            or data["task_id"] not in CODE_TASKS
            or data.get("units") != "rad,m"
            or not isinstance(data.get("source"), dict)
        ):
            raise ValueError("不支持的 Code Policy 任务或轨迹单位")
        if expected_task is not None and data["task_id"] != expected_task:
            raise ValueError("Code Policy 程序 task_id 与请求不匹配")
        rows = data.get("segments")
        if (
            not isinstance(rows, list)
            or any(not isinstance(row, dict) for row in rows)
            or [row.get("phase") for row in rows] != list(PHASES)
        ):
            raise ValueError("Code Policy 必须包含完整的七个顺序阶段")
        start = numeric_point(data.get("start"))
        segments = []
        anchor = start
        for row in rows:
            values, frames = row.get("points"), row.get("frames")
            if not isinstance(values, list) or not 1 <= len(values) <= 200:
                raise ValueError("Code Policy 每段必须包含 1–200 个八维点")
            if (
                not isinstance(frames, list)
                or len(frames) != 2
                or any(type(f) is not int for f in frames)
                or not 0 <= frames[0] <= frames[1]
            ):
                raise ValueError("Code Policy 需要有效的参考帧范围")
            points = np.stack([numeric_point(value) for value in values])
            validate_path(anchor, points, JOINT_LIMITS)
            if row["phase"] == "release" and (
                np.max(abs(points[:, :-1] - anchor[:-1])) > 1e-8
                or points[-1, -1] <= anchor[-1] + 0.005
                or np.any(np.diff(np.r_[anchor[-1], points[:, -1]]) < 0)
            ):
                raise ValueError("松夹阶段只允许原地张开夹爪")
            if row["phase"] in ("lift", "transfer", "place", "retract") and np.any(
                points[:, -1] != anchor[-1]
            ):
                raise ValueError("抬升、转运、入槽和撤离阶段必须保持夹爪目标")
            points.setflags(write=False)
            segments.append(CodeSegment(row["phase"], (frames[0], frames[1]), points))
            anchor = points[-1]
        start.setflags(write=False)
        return cls(
            path.resolve(),
            hashlib.sha256(raw).hexdigest(),
            data["source"],
            start,
            tuple(segments),
            data["task_id"],
        )

    def describe(self) -> dict:
        return {
            "task_id": self.task_id,
            "path": str(self.path),
            "sha256": self.digest,
            "source": self.source,
            "start": self.start.tolist(),
            "phases": [segment.phase for segment in self.segments],
        }

    def validate_device(self, limits: np.ndarray) -> None:
        limits = checked_limits(limits)
        anchor = self.start
        for segment in self.segments:
            validate_path(anchor, segment.points, limits)
            anchor = segment.points[-1]


def numeric_point(value: object) -> np.ndarray:
    if not isinstance(value, list) or len(value) != 8 or any(type(v) not in (int, float) for v in value):
        raise ValueError("Code Policy 轨迹点需要七个关节数值和一个夹爪开度数值")
    return np.asarray(value, dtype=float)


def validate_path(anchor: np.ndarray, points: np.ndarray, limits: np.ndarray) -> None:
    path = np.vstack([anchor, points])
    if not np.isfinite(path).all():
        raise ValueError("Code Policy 轨迹含有非有限值")
    if np.any((path[:, :-1] < limits[:, 0]) | (path[:, :-1] > limits[:, 1])):
        raise ValueError("Code Policy 轨迹超出关节硬限位")
    if np.any((path[:, -1] < 0) | (path[:, -1] > MAX_WIDTH)):
        raise ValueError("Code Policy 夹爪目标必须在 0–70 mm 范围内")
    if np.max(np.abs(np.diff(path[:, :-1], axis=0))) > MAX_STEP:
        raise ValueError("Code Policy 相邻关节目标跨度超过 5°")


def checked_limits(limits: np.ndarray) -> np.ndarray:
    if limits.shape != (7, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("Code Policy 需要有效的设备关节限位")
    return np.column_stack(
        (np.maximum(limits[:, 0], JOINT_LIMITS[:, 0]), np.minimum(limits[:, 1], JOINT_LIMITS[:, 1]))
    )


def retime(
    segment: CodeSegment, anchor: np.ndarray, measured: np.ndarray, limits: np.ndarray, check
) -> tuple[np.ndarray, np.ndarray]:
    if measured.shape != (8,) or np.max(abs(measured[:-1] - anchor[:-1])) > ENTRY_TOLERANCE:
        raise ValueError("实测关节偏离 Code Policy 的阶段起点，无法安全衔接")
    actual_limits = checked_limits(limits)
    # The physical jaw can remain wider than the requested bite when holding a
    # part. Preserve the last target at the start of a holding segment.
    start = np.r_[measured[:-1], anchor[-1]]
    validate_path(start, segment.points, actual_limits)
    points, duration, warnings = plan(segment.points, CodeContract, start[None], actual_limits[None], check)
    if warnings:
        raise ValueError("Code Policy 轨迹触发限位裁剪")
    delta = np.abs(np.diff(points[:, 0], axis=0))
    duration = np.maximum(
        duration, np.maximum(delta[:, :-1].max(axis=1) / JOINT_SPEED, delta[:, -1] / GRIPPER_SPEED)
    )
    return points, duration
