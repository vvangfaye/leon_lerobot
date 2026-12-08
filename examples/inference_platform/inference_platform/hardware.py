"""Arm feedback, explicit identification jog and collection camera adapters.

Driver imports happen only after an explicit device operation. Importing the web
application neither imports model runtimes nor opens hardware.
"""

from __future__ import annotations

import importlib
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .discovery import camera_attachment, can_inventory, rgb_inventory
from .jog import ArmJog


def camera_module(name: str) -> Any:
    collection = Path(__file__).resolve().parents[2] / "nero_to_nero"
    if str(collection) not in sys.path:
        sys.path.insert(0, str(collection))
    return importlib.import_module(f"nero_platform.{name}")


def discover() -> tuple[dict, dict]:
    devices = {**can_inventory(), **rgb_inventory()}
    try:
        depth, detection = camera_module("depth_discovery").detect()
        serials = {info["serial"] for info in depth.values()}
        devices = {
            key: info for key, info in devices.items()
            if info["kind"] == "arm" or (
                info.get("serial") not in serials and not any(serial and serial in key for serial in serials)
            )
        }
        for identity, info in depth.items():
            entry = {"id": identity, "kind": "camera", **info}
            entry["attachment"] = camera_attachment(entry)
            devices[identity] = entry
    except Exception as exc:
        detection = {"rgbd": {"label": "深度相机", "state": "error", "message": str(exc)}}
    return devices, detection


class FreshFeedback:
    """Require advancing device timestamps, using host time only for expiry."""

    def __init__(self) -> None:
        self.seen: dict[str, tuple[float, float, bool]] = {}

    def read(self, name: str, sample: Any, now: float) -> Any:
        stamp = float(getattr(sample, "timestamp", 0))
        if not math.isfinite(stamp) or stamp <= 0 or sample.msg is None:
            raise ValueError(f"{name} 尚无有效反馈")
        previous = self.seen.get(name)
        if previous is None or stamp < previous[0]:
            self.seen[name] = (stamp, now, False)
            raise ValueError(f"{name} 等待连续更新")
        if stamp > previous[0]:
            self.seen[name] = (stamp, now, True)
        current = self.seen[name]
        if not current[2] or now - current[1] >= 0.5:
            raise ValueError(f"{name} 超过 0.5 秒未更新")
        return sample.msg


class ArmReader:
    def __init__(self, info: dict, robot: str) -> None:
        sdk = importlib.import_module("pyAgxArm")
        self.robot = robot
        self.info = info
        self.motion = None
        self.count = {"nero": 7, "piper": 6}[robot]
        self.fresh = FreshFeedback()
        config = sdk.create_agx_arm_config(
            robot=robot,
            firmeware_version=sdk.NeroFW.V121 if robot == "nero" else sdk.PiperFW.DEFAULT,
            channel=info["id"],
        )
        self.limits = [config.get("joint_limits", {}).get(f"joint{i}") for i in range(1, self.count + 1)]
        self.arm = sdk.AgxArmFactory.create_arm(config)
        self.gripper = None
        self.teaching = False
        self.leader_reader = None
        self.leader_latest = None

    def connect(self) -> None:
        self.gripper = self.arm.init_effector(self.arm.OPTIONS.EFFECTOR.AGX_GRIPPER)
        self.arm.connect()

    def sample(self) -> tuple[dict, bytes | None]:
        if getattr(self, "teaching", False):
            latest = self._leader_sample()
            return {"ready": True, "joint_radians": latest["point"][:7],
                    "joint_degrees": [round(math.degrees(q), 1) for q in latest["point"][:7]],
                    "gripper_m": latest["point"][-1], "leader_timestamp": latest["stamp"],
                    "source": "示教关节",
                    "message": "右主臂示教反馈正常；仅在人工接管时控制从臂"}, None
        now = time.monotonic()
        result: dict = {"ready": False, "joint_degrees": None, "gripper_m": None, "source": None}
        errors = []
        for name, method in (("普通关节", self.arm.get_joint_angles),
                             ("示教关节", self.arm.get_leader_joint_angles)):
            try:
                values = [float(value) for value in self.fresh.read(name, method(), now)]
                if len(values) != self.count or not all(math.isfinite(value) for value in values):
                    raise ValueError("关节维数或数值无效")
                if result["joint_degrees"] is None:
                    result.update(joint_radians=values, joint_degrees=[round(math.degrees(value), 1) for value in values], source=name)
            except (ValueError, TypeError, AttributeError) as exc:
                if name == "普通关节":
                    errors.append(str(exc))
        try:
            grip = self.fresh.read("夹爪", self.gripper.get_gripper_status(), now)
            value = float(grip.value)
            if not math.isfinite(value) or not -0.002 <= value <= 0.102:
                raise ValueError("夹爪开度无效")
            result["gripper_m"] = value
            if getattr(getattr(grip, "foc_status", None), "driver_error_status", False):
                errors.append("夹爪驱动报告错误")
        except (ValueError, TypeError, AttributeError) as exc:
            errors.append(str(exc))
        result["ready"] = result["source"] == "普通关节" and not errors
        result["message"] = "普通关节与夹爪反馈正常" if result["ready"] else "；".join(errors)
        health = self._controller_status(now)
        result["controller"] = health
        result["message"] += "；" + health["message"]
        return result, None

    def _controller_status(self, now: float) -> dict:
        """Expose controller health separately from position-stream freshness."""
        health: dict = {"state": "unknown", "message": "控制器状态未完整确认"}
        feedback = {}
        pending = []
        readers = [("controller", self.arm.get_arm_status, ())] if hasattr(self.arm, "get_arm_status") else []
        if hasattr(self.arm, "get_driver_states"):
            readers.extend((f"driver{index}", self.arm.get_driver_states, (index,))
                           for index in range(1, self.count + 1))
        for name, method, args in readers:
            try:
                feedback[name] = self.fresh.read(name, method(*args), now)
            except (ValueError, TypeError, AttributeError) as exc:
                pending.append(str(exc))
        if pending or len(feedback) != self.count + 1:
            health["detail"] = "；".join(pending) or "控制器或驱动反馈缺失"
            return health
        try:
            controller = feedback["controller"]
            enabled = []
            driver_faults = []
            for index in range(1, self.count + 1):
                driver = feedback[f"driver{index}"]
                enabled.append(driver.foc_status.driver_enable_status)
                if driver.foc_status.driver_error_status:
                    driver_faults.append(index)
            health.update(
                code=int(controller.arm_status), error_code=int(controller.err_code),
                mode=int(controller.ctrl_mode), joint_enabled=enabled, driver_faults=driver_faults,
            )
            if driver_faults or controller.err_code or controller.arm_status not in (0, 6):
                health.update(state="fault", message=(
                    f"控制器异常：状态 {controller.arm_status} / 错误 {controller.err_code}"
                    + (f"；驱动故障关节 {driver_faults}" if driver_faults else "")
                ))
            elif not all(value is True for value in enabled) or controller.arm_status != 0:
                health.update(state="not_ready", message="控制器未就绪／关节未全部使能")
            else:
                health.update(state="normal", message="控制器正常；关节已使能")
        except (ValueError, TypeError, AttributeError) as exc:
            health["detail"] = str(exc)
        return health

    def close(self) -> None:
        self.arm.disconnect()

    def control(self, operation: str, value: Any, check: Any) -> Any:
        from .motion import ArmMotion
        if operation == "leader_prepare":
            if self.robot != "nero" or self.info["id"] != "can3":
                raise ValueError("人工接管仅支持右主臂 can3")
            devices = camera_module("devices")
            runtime = camera_module("runtime").Runtime()
            runtime.channels["can3"].update(arm=self.arm, gripper=self.gripper, label="主右")
            check()
            self._request_state_feedback()
            devices._exit_teaching_before_enable(runtime, "can3")
            self._request_state_feedback()
            deadline = time.monotonic() + 3
            while not self.arm.enable(timeout=0.05):
                check()
                if time.monotonic() >= deadline:
                    raise ValueError("右主臂使能超时")
            check()
            devices._prepare_leader_gripper(runtime, "can3")
            check()
            self.arm.set_leader_mode()
            self.teaching = True
            self.leader_reader = camera_module("joint_limits").AngleReader(self.arm)
            self.leader_latest = None
            self.fresh.seen.clear()
            return self._wait_leader(check)
        if operation == "leader_read":
            return self._wait_leader(check)
        if operation == "leader_hold":
            if not self.teaching:
                return self.motion.hold(preserve_gripper=True) if self.motion is not None else None
            point = self._wait_leader(check)["point"]
            self.motion = ArmMotion(self, home=True)
            self.motion._read_limits(check)
            self.motion.leader_boundary_target(point[:7])  # Reject invalid anchors before switching mode.
            check()
            self.arm.set_speed_percent(10)
            check()
            self.arm.set_follower_mode()
            self.teaching = False
            self.motion.following = True
            self.motion.touched = True
            self._request_state_feedback()
            # A valid teaching pose can be slightly outside SDK command limits.
            # Bring only those joints inward with planned low-speed motion before
            # applying the normal strict feedback checks again.
            self.motion.recover_leader_boundary(check, anchor=point[:7])
            self.motion.home_mode = False
            self.motion.touched = True
            return self.motion.hold()
        if operation == "mirror_prepare":
            if self.robot != "nero" or self.info["id"] != "can3":
                raise ValueError("主动同步仅支持右主臂 can3")
            if self.teaching:
                raise ValueError("请先结束主臂示教再开启主动同步")
            self._request_state_feedback()
            self.motion = ArmMotion(self, home=True)
            self.motion.recover_leader_boundary(check)
            self.motion.limits.clear()
            self.motion.latch_start = True
            prepared = self.motion.prepare(check)
            check()
            # Joint targets are rate/lead limited by MirrorTracker before reaching this owner.
            self.arm.set_speed_percent(100)
            return prepared
        if operation == "park_disable":
            confirm = camera_module("devices")._disable_and_confirm
            if self.gripper is not None:
                confirm(self.gripper.disable_gripper, lambda: [self.gripper.get_gripper_status()])
            confirm(self.arm.disable, lambda: [self.arm.get_driver_states(i) for i in range(1, self.count + 1)])
            if self.gripper is not None:
                confirm(None, lambda: [self.gripper.get_gripper_status()])
            self.motion = None
            return {"disabled": True}
        if operation == "disable":
            self.motion = None
            deadline = time.monotonic() + 3
            while not self.arm.disable():
                if time.monotonic() >= deadline:
                    raise ValueError("失能超时，未确认关节已失能")
                time.sleep(0.02)
            if self.gripper is not None:
                self.gripper.disable_gripper()
            return {"disabled": True}
        if operation == "prepare":
            if value and self.robot == "nero":
                if self.teaching:
                    self.control("leader_hold", None, check)
                self._request_state_feedback()
            self.motion = ArmMotion(self, home=bool(value))
            return self.motion.prepare(check)
        if self.motion is None:
            if operation == "hold":
                return None
            raise ValueError("机械臂未准备")
        if operation == "read":
            return self.motion.read()
        if operation == "send":
            return self.motion.send(value, check)
        if operation == "code_send":
            return self.motion.send_code(value, check)
        if operation == "manual_send":
            self.motion.read()
            return self.motion.send(value, check)
        if operation == "mirror_send":
            point = np.asarray(value, dtype=float)
            if point.shape != (8,) or not np.isfinite(point).all() or not 0 <= point[-1] <= .1:
                raise ValueError("主臂同步目标无效")
            if any(not lo <= q <= hi for q, (lo, hi) in zip(point[:7], self.motion.limits, strict=True)):
                raise ValueError("主臂同步目标超出限位")
            self.motion.read()
            return self.motion.send(point.tolist(), check)
        if operation == "pause":
            return self.motion.hold(preserve_gripper=True)
        if operation == "home":
            return self.motion.home(value, check)
        if operation == "gripper":
            return self.motion.move_gripper(value, check)
        if operation == "hold":
            try:
                return self.motion.hold(preserve_gripper=value is True)
            finally:
                self.motion = None
        raise ValueError("未知机械臂控制操作")

    def _request_state_feedback(self) -> None:
        """Reuse the native collector's MOVE=INVALID, CAN-push restore; no position target."""
        mode = self.arm._msg_mode
        previous = mode.enable_can_push, mode.move_mode
        try:
            mode.enable_can_push = mode.Enums.CanActiveMsgReporting.ENABLE
            mode.move_mode = 255
            self.arm._set_mode()
        finally:
            mode.enable_can_push, mode.move_mode = previous

    def _leader_sample(self) -> dict:
        now = time.monotonic()
        sample = self.leader_reader.read(now)
        if sample is not None and sample[1] == "拖动反馈":
            grip = self.fresh.read("leader_gripper", self.gripper.get_gripper_ctrl_states(), now)
            point = [*sample[0], float(grip.value)]
            if not all(math.isfinite(v) for v in point) or not -.002 <= point[-1] <= .102:
                raise ValueError("右主臂示教反馈无效")
            self.leader_latest = {"point": point, "stamp": now}
        if self.leader_latest is None or now - self.leader_latest["stamp"] > .5:
            raise ValueError("右主臂示教反馈过期")
        return self.leader_latest

    def _wait_leader(self, check: Any) -> dict:
        if not self.teaching:
            raise ValueError("右主臂尚未进入示教模式")
        deadline = time.monotonic() + .6
        while True:
            check()
            try:
                return self._leader_sample()
            except ValueError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.005)

    def measure_limits(self, stop: threading.Event, progress: Any) -> dict:
        jl = camera_module("joint_limits")
        deadline = time.monotonic() + 3
        while not self.arm.enable():
            if time.monotonic() >= deadline:
                raise ValueError("使能超时，未开始测量")
            time.sleep(0.02)
        if self.gripper is not None:
            try:
                self.gripper.disable_gripper()
            except Exception:
                pass
        time.sleep(0.3)
        self.arm.set_leader_mode()
        time.sleep(0.3)
        setattr(self.arm, "_channel", self.info["id"])
        try:
            return jl.measure(self.arm, stop, progress)
        finally:
            try:
                time.sleep(0.1)
                self.arm.set_follower_mode()
                time.sleep(0.3)
            except Exception:
                pass

    def jog(self, check: Any, progress: Any) -> tuple[str, str, bool]:
        if any(limit is None for limit in self.limits):
            return "error", "SDK 未提供完整关节限位，未执行微动", False
        return ArmJog(
            self.arm, self.robot, self.limits, FreshFeedback(), label=self.info.get("label")
        ).run(check, progress)


class CameraReader:
    def __init__(self, info: dict, robot: str) -> None:
        self.info = info
        self.backend = camera_module("camera_io").backend(info)
        self.preview = camera_module("camera_preview")
        self.focus_setting = None
        if info["backend"] == "opencv":
            runtime_module = camera_module("runtime")
            settings = runtime_module.Runtime()
            camera_module("config").load_saved(
                settings, legacy_path=runtime_module.EXAMPLE_DIR / "collect_config.json",
            )
            if settings.state["config_error"]:
                raise ValueError(settings.state["config_error"])
            self.focus_setting = settings.state["camera_focus_settings"].get(info["id"])
            self.camera = camera_module("cameras").create_preview_camera(info["path"])
        else:
            self.camera = self.preview.FACTORIES[info["backend"]](info)
        self.last_stamp: float | None = None
        self.jpeg: bytes | None = None
        self.rgb = None
        self.captured = 0.0
        self.frames = 0
        self.started = time.monotonic()
        self.fps = 0.0

    def connect(self) -> None:
        self.backend.connect(self.camera, self.info, self.focus_setting)

    def sample(self) -> tuple[dict, bytes | None]:
        images, timing = self.backend.snapshot(self.camera)
        frame = images["rgb"]
        stamp = float(timing["capture_timestamp"])
        age = float(timing["age_ms"])
        if not math.isfinite(stamp) or not math.isfinite(age) or not 0 <= age < 500:
            raise ValueError("相机画面已过期")
        if frame.ndim != 3 or frame.shape[2] != 3 or str(frame.dtype) != "uint8":
            raise ValueError("相机未返回 RGB uint8 图像")
        if stamp != self.last_stamp:
            self.jpeg = self.preview.encode_jpeg(frame)
            self.last_stamp = stamp
            self.frames += 1
        elapsed = time.monotonic() - self.started
        if elapsed >= 1:
            self.fps, self.frames, self.started = round(self.frames / elapsed, 1), 0, time.monotonic()
        self.rgb = frame.copy()
        self.captured = time.monotonic() - age / 1000
        metadata = getattr(self.camera, "metadata", {})
        details = [metadata[key]["message"] for key in ("white_balance", "focus")
                   if metadata.get(key, {}).get("state") in ("verified", "warning")]
        return {
            "ready": True, "message": " · ".join(["画面正常", *details]), "age_ms": round(age),
            "width": frame.shape[1], "height": frame.shape[0], "preview_fps": self.fps,
        }, self.jpeg

    def close(self) -> None:
        self.camera.disconnect()


def make_reader(info: dict, robot: str) -> ArmReader | CameraReader:
    return (ArmReader if info["kind"] == "arm" else CameraReader)(info, robot)
