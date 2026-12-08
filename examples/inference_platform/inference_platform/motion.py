"""SDK operations executed only by each arm's existing device owner thread."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from .jog import ArmJog


class JointStepLimitError(ValueError):
    """A rejected trajectory with JSON-safe joint-level evidence."""

    def __init__(self, details: dict[str, Any], *, fastwam_entry: bool = False) -> None:
        self.motion_details = details
        reason = (
            "FastWAM 首点距当前位置超过 0.50 rad，未执行本段；请核对任务起点"
            if fastwam_entry else "动作相邻关节变化超过 0.20 rad，未执行本段"
        )
        side = {"left": "左臂", "right": "右臂"}.get(details["arm_side"], f"臂{details['arm_index'] + 1}")
        changes = "；".join(
            f"{side} J{item['joint']} Δ={item['delta_rad']:+.12f} rad"
            f"（{item['delta_deg']:+.8f}°），{item['from_rad']:.12f}→{item['target_rad']:.12f} rad"
            for item in details["violations"]
        )
        phase = "段首衔接" if details["transition"] == "segment_entry" else "段内"
        super().__init__(f"{reason}；{phase}第 {details['action_index'] + 1} 个目标；{changes}")


class ArmMotion(ArmJog):
    """Reuse jog's fresh controller/driver checks, enabling and limit queries."""

    def __init__(self, reader: object, home: bool = False, latch_start: bool = False) -> None:
        from .hardware import FreshFeedback

        super().__init__(
            reader.arm, reader.robot, reader.limits, FreshFeedback(),
            label=getattr(reader, "info", {}).get("label"),
        )
        self.gripper = reader.gripper
        self.reader = reader
        self.home_mode = home
        self.latch_start = latch_start
        self.last_target = None

    def _identify_rest_pose(self, pose: list) -> None:
        # The wrist-test exception must never widen inference targets.
        pass

    def _bounded(self, pose: list) -> list:
        if self.latch_start and self.arm.get_joint_limits_enabled() is not False and any(
            not lo <= value <= hi for value, (lo, hi) in zip(pose, self.preset, strict=True)
        ):
            raise ValueError("主臂起点会被 SDK 裁剪，不能安全锁定当前位置")
        if self.home_mode:
            # Match the existing workbench's bounded return from folded feedback.
            if any(
                value < lo - math.radians(10) or value > hi + math.radians(10)
                for value, (lo, hi) in zip(pose, self.limits, strict=True)
            ):
                raise ValueError("回位起点超出限位 10°，请现场检查")
            return list(pose)
        return super()._bounded(pose)

    def _before_enable(self, pose: list[float], check: Callable) -> None:
        if self.latch_start:
            self.reader._request_state_feedback()
            check()
            self.arm.move_js(list(pose))

    def prepare(self, check: Callable) -> dict:
        origin = self._prepare(check, lambda message: None)
        self.arm.set_speed_percent(10)
        self.last_target = np.r_[origin, self.feedback_gripper()]
        return {"point": self.last_target.tolist(), "limits": self.limits}

    def leader_boundary_target(self, pose: list) -> np.ndarray:
        """An inward target for a measured master pose; never widen command limits."""
        if self.robot != "nero" or getattr(self.reader, "info", {}).get("id") != "can3":
            raise ValueError("边界衔接仅用于右主臂")
        point, limits = np.asarray(pose, dtype=float), np.asarray(self.limits, dtype=float).copy()
        if point.shape != (7,) or limits.shape != (7, 2) or not np.isfinite(point).all():
            raise ValueError("主臂边界反馈无效")
        if self.arm.get_joint_limits_enabled() is not False:
            preset = np.asarray(self.preset, dtype=float)
            limits[:, 0] = np.maximum(limits[:, 0], preset[:, 0])
            limits[:, 1] = np.minimum(limits[:, 1], preset[:, 1])
        if not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
            raise ValueError("主臂边界限位无效")
        excess = np.maximum(limits[:, 0] - point, point - limits[:, 1])
        if np.any(excess > math.radians(10)):
            raise ValueError("主臂边界位置超出回位范围 10°，请现场检查")
        target = point.copy()
        # Leave a small inward margin so encoder noise cannot immediately put a
        # recovered pose back across the boundary. Other joints remain untouched.
        margin = np.minimum(math.radians(.1), (limits[:, 1] - limits[:, 0]) / 4)
        low, high = point < limits[:, 0], point > limits[:, 1]
        target[low] = limits[low, 0] + margin[low]
        target[high] = limits[high, 1] - margin[high]
        return target

    def recover_leader_boundary(self, check: Callable, anchor: list | None = None) -> bool:
        """Use a slow planned move from an enabled master's edge pose into its limits."""
        if not self.home_mode or self.latch_start:
            raise ValueError("主臂边界衔接需要回位模式")
        if not self.limits:
            self._read_limits(check)
        observation = self._read_initial(check)
        pose = observation[0]
        if anchor is not None and max(abs(a - b) for a, b in zip(pose, anchor, strict=True)) > math.radians(.5):
            raise ValueError("退出示教时主臂移动，请检查并重新准备")
        target = self.leader_boundary_target(pose)
        if np.array_equal(target, pose):
            return False
        self._ready(observation)  # Recovery never enables a disabled or faulted arm.
        self.last_target = np.r_[target, self.feedback_gripper()]
        check()
        self.touched = True
        self.arm.set_speed_percent(10)
        check()
        self.arm.move_j(target.tolist())
        deadline, stable, stamp, previous = time.monotonic() + 5, 0, None, pose
        while time.monotonic() < deadline:
            check()
            observation = self._read_initial(check)
            current = self._ready(observation)
            if observation[3] != stamp:
                inside = np.array_equal(self.leader_boundary_target(current), current)
                near = np.max(np.abs(np.asarray(current) - target)) <= math.radians(.08)
                still = np.max(np.abs(np.asarray(current) - previous)) <= math.radians(.05)
                stable = stable + 1 if inside and near and still else 0
                if stable >= 3:
                    return True
                stamp, previous = observation[3], current
            time.sleep(.02)
        raise ValueError("主臂低速回到限位范围超时")

    def feedback_gripper(self) -> float:
        # ArmReader has already established fresh gripper feedback. Establish our
        # own timestamp history before using a gripper as a command anchor.
        deadline = time.monotonic() + 0.55
        while True:
            try:
                grip = self.fresh.read("gripper", self.gripper.get_gripper_status(), time.monotonic())
                break
            except ValueError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
        if (
            not math.isfinite(grip.value)
            or not -0.002 <= grip.value <= 0.102
            or getattr(getattr(grip, "foc_status", None), "driver_error_status", False)
        ):
            raise ValueError("夹爪反馈异常")
        return float(np.clip(grip.value, 0, 0.1))

    def read(self) -> dict:
        observation = self._observe()
        pose = self._ready(observation)
        return {"point": [*pose, self.feedback_gripper()], "stamp": observation[3]}

    def send(self, point: list, check: Callable) -> None:
        point = np.asarray(point, dtype=float)
        if point.shape != (self.count + 1,) or not np.isfinite(point).all() or not 0 <= point[-1] <= 0.1:
            raise ValueError("控制目标维度/数值无效")
        # 与 LeRobot 的 send_action 一致：目标已在 plan() 内钳制到限位、并按 0.25 rad/s /
        # 0.02 m/s 限速插值（等价于 ActionInterpolator），此处只发平滑目标，不再做限位/跳变检查。
        check()
        self.arm.move_js(point[:-1].tolist())
        check()
        self.gripper.move_gripper_m(value=float(point[-1]), force=1.0)
        self.last_target = point

    def send_code(self, point: list, check: Callable) -> None:
        """Check live tracking on the hardware owner before the next code target."""
        check()
        measured = np.asarray(self.read()["point"], dtype=float)
        reference = measured if self.last_target is None else self.last_target
        if np.max(np.abs(measured[:-1] - reference[:-1])) > math.radians(3):
            raise ValueError("Code Policy 实测关节偏离上一控制目标超过 3°")
        self.send(point, check)

    def home(self, target: list, check: Callable) -> None:
        if len(target) != self.count or any(
            not lo <= q <= hi for q, (lo, hi) in zip(target, self.limits, strict=True)
        ):
            raise ValueError("初始位置超出本机限位")
        self.read()
        check()
        self.arm.set_speed_percent(10)
        check()
        self.arm.move_j(target)

    def move_gripper(self, value: float, check: Callable) -> None:
        if not math.isfinite(value) or not 0 <= value <= 0.1:
            raise ValueError("任务起点夹爪开度无效")
        self.read()
        check()
        self.gripper.move_gripper_m(value=value, force=1.0)

    def hold(self, preserve_gripper: bool = False) -> dict | None:
        if not self.touched:
            return
        try:
            observation = self._observe()
            previous = observation[3]
            deadline = time.monotonic() + 0.3
            while observation[3] == previous:
                if time.monotonic() >= deadline:
                    raise ValueError("停止时关节反馈未更新")
                time.sleep(0.01)
                observation = self._observe()
            pose = self._ready(observation)
            # A folded home origin cannot be emitted as a general target.
            if any(
                not lo - math.radians(0.15) <= q <= hi + math.radians(0.15)
                for q, (lo, hi) in zip(pose, self.limits, strict=True)
            ):
                raise ValueError("停止位置超限，使用电子急停")
            target = [max(lo, min(hi, q)) for q, (lo, hi) in zip(pose, self.limits, strict=True)]
            self.arm.move_j(target)
            grip = self.feedback_gripper()
            if preserve_gripper and self.last_target is not None:
                grip = float(self.last_target[-1])
            if not self.home_mode:
                self.gripper.move_gripper_m(value=grip, force=1.0)
            deadline, stamp, stable, last = time.monotonic() + 1, observation[3], 0, pose
            while time.monotonic() < deadline:
                observation = self._observe()
                pose = self._ready(observation)
                if observation[3] != stamp:
                    stable = (
                        stable + 1
                        if max(abs(a - b) for a, b in zip(pose, last, strict=True)) < math.radians(0.05)
                        and max(abs(a - b) for a, b in zip(pose, target, strict=True)) < math.radians(0.8)
                        else 0
                    )
                    if stable >= 3:
                        return {"point": [*target, grip], "stamp": observation[3]}
                    stamp, last = observation[3], pose
                time.sleep(0.02)
            raise ValueError("未确认停止后关节稳定")
        except Exception:
            self.arm.electronic_emergency_stop()
            raise


def home_target(robot: str) -> list:
    if robot == "nero":
        from .hardware import camera_module

        return list(camera_module("devices").HOME_POS)
    return [0.0] * 6


def plan(
    actions: np.ndarray, contract: object, initial: np.ndarray, limits: np.ndarray, check: Callable
) -> tuple:
    from .kinematics import solve

    points = [np.asarray(initial, dtype=np.float64).copy()]
    width = contract.count + 1 if contract.config["space"] == "joint" else 10
    warnings: list[str] = []
    for action_index, action in enumerate(np.asarray(contract.actions(actions), dtype=np.float64)):
        check()
        targets = []
        for index, target in enumerate(action.reshape(-1, width)):
            if contract.config["space"] == "joint":
                q, grip = target[:-1], target[-1]
            else:
                q = solve(contract.config["robot"], target, points[-1][index, :-1], limits[index])
                grip = (target[-1] + 1) / 20
            raw_q = q.copy()
            if not -0.0001 <= grip <= 0.1001:
                clamped = float(np.clip(grip, 0, 0.1))
                warnings.append(f"夹爪 {grip:.4f} m 越界，钳制到 {clamped:.4f} m")
                grip = clamped
            # 模型外推越界：像 pyAgxArm SDK 的 clamp_joints 一样逐关节钳制到限位，而不是报错拒绝。
            # 钳制只作用在越界关节；下方分别检查段首衔接和段内跳变，执行时仍限速。
            overflow = (q < limits[index, :, 0]) | (q > limits[index, :, 1])
            if np.any(overflow):
                for j in np.flatnonzero(overflow):
                    bound = limits[index, j, 0] if q[j] < limits[index, j, 0] else limits[index, j, 1]
                    warnings.append(f"J{j + 1} {math.degrees(q[j]):.2f}° 越界，钳制到 {math.degrees(bound):.2f}°")
                q = np.clip(q, limits[index, :, 0], limits[index, :, 1])
            # FastWAM's first prediction can be offset from the current feedback.
            # Connect that endpoint using the same velocity-limited interpolation,
            # allowing at most 2 s of joint travel at 0.25 rad/s. Do not relax
            # the check between predicted points or alter PI05's existing bound.
            entry = len(points) == 1 and getattr(contract, "model_type", "pi05") == "fastwam"
            max_delta = 0.50 if entry else 0.20
            previous = points[-1][index, :-1]
            changes = q - previous
            violations = np.flatnonzero(np.abs(changes) > max_delta)
            if len(violations):
                sides = getattr(contract, "sides", [])
                details = {
                    "kind": "joint_step_limit",
                    "model": getattr(contract, "model_type", "pi05"),
                    "arm_index": index,
                    "arm_side": sides[index] if index < len(sides) else "",
                    "action_index": action_index,
                    "transition": "segment_entry" if action_index == 0 else "within_segment",
                    "limit_rad": max_delta,
                    "limit_deg": math.degrees(max_delta),
                    "from_joints_rad": previous.tolist(),
                    "raw_target_joints_rad": raw_q.tolist(),
                    "target_joints_rad": q.tolist(),
                    "violations": [
                        {
                            "joint": int(j + 1), "from_rad": float(previous[j]),
                            "target_rad": float(q[j]), "delta_rad": float(changes[j]),
                            "abs_delta_rad": float(abs(changes[j])),
                            "delta_deg": math.degrees(float(changes[j])),
                            "excess_rad": float(abs(changes[j]) - max_delta),
                        }
                        for j in violations
                    ],
                }
                raise JointStepLimitError(details, fastwam_entry=entry)
            targets.append(np.r_[q, np.clip(grip, 0, 0.1)])
        points.append(np.asarray(targets))
    points = np.asarray(points)
    # Retain every prediction, slow down only segments exceeding conservative
    # physical rates: 0.25 rad/s and 0.02 m/s. 30 Hz nominal action timing.
    delta = np.abs(np.diff(points, axis=0))
    durations = np.maximum(
        1 / 30, np.maximum(delta[..., :-1].max(axis=(1, 2)) / 0.25, delta[..., -1].max(axis=1) / 0.02)
    )
    return points, durations, warnings
