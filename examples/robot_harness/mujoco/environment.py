"""MuJoCo implementation of NERO observations and joint-position commands."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 8))
CAMERAS = ("head", "right")


class NeroSim:
    """Single right arm, with joint radians and total jaw opening in metres."""

    def __init__(self, scene: Path) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        self.arm_joints = [self.model.joint(name).id for name in JOINT_NAMES]
        self.arm_positions = self.model.jnt_qposadr[self.arm_joints]
        self.finger_joints = [self.model.joint(f"gripper_joint{i}").id for i in (1, 2)]
        self.finger_positions = self.model.jnt_qposadr[self.finger_joints]
        self.motors = [self.model.actuator(name).id for name in (*JOINT_NAMES, "gripper")]
        self.limits = self.model.jnt_range[self.arm_joints].copy()
        self.max_width = 2 * float(self.model.jnt_range[self.finger_joints[0], 1])
        self.dt = float(self.model.opt.timestep)
        self.renderer: mujoco.Renderer | None = None
        self.render_size: tuple[int, int] | None = None
        self.link7 = self.model.body("link7").id
        self.gun = self.model.body("gun").id
        self.tray = self.model.body("tray").id
        self.tool_center = self.model.site("tool_center").id
        self.slot_center = self.model.site("slot_center").id
        self.table = self.model.geom("table_top").id
        self.jaw_bodies = {self.model.body(f"gripper_link{i}").id for i in (1, 2)}
        self.fixture_bodies = {self.gun, self.tray}
        self._geom_labels = [self._geom_label(index) for index in range(self.model.ngeom)]

    def _geom_label(self, index: int) -> str:
        if index == self.table:
            return "table"
        body = int(self.model.geom_bodyid[index])
        if body in self.fixture_bodies:
            return "gun" if body == self.gun else "tray"
        if body in self.jaw_bodies:
            return self.model.body(body).name
        return "arm" if body else "world"

    def _checked_target(self, values: np.ndarray) -> np.ndarray:
        target = np.asarray(values, dtype=float)
        if target.shape != (8,) or not np.isfinite(target).all():
            raise ValueError("Expected seven finite joint angles and one jaw opening")
        if np.any((target[:7] < self.limits[:, 0]) | (target[:7] > self.limits[:, 1])):
            raise ValueError("Joint target outside official model limits")
        if not 0 <= target[7] <= self.max_width:
            raise ValueError(f"Jaw opening must be between 0 and {self.max_width:g} m")
        return target

    def reset(self, positions: np.ndarray, *, settle: float = 0.25) -> None:
        target = self._checked_target(positions)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_positions] = target[:7]
        self.data.qpos[self.finger_positions] = [target[7] / 2, -target[7] / 2]
        mujoco.mj_forward(self.model, self.data)
        if settle:
            self.step(target, settle)

    def step(self, positions: np.ndarray, seconds: float = 1 / 30) -> np.ndarray:
        """Advance physics under the supplied position target and return measured state."""
        target = self._checked_target(positions)
        if not math.isfinite(seconds) or not 0 < seconds <= 5:
            raise ValueError("Simulation step duration must be in (0, 5] seconds")
        self.data.ctrl[self.motors] = np.r_[target[:7], target[7] / 2]
        mujoco.mj_step(self.model, self.data, nstep=max(1, round(seconds / self.dt)))
        return self.state()

    def state(self) -> np.ndarray:
        left, right = self.data.qpos[self.finger_positions]
        return np.r_[self.data.qpos[self.arm_positions], max(0.0, left - right)]

    def contacts(self) -> dict[str, int]:
        result: dict[str, int] = {}
        for contact in self.data.contact:
            if contact.dist > 0:
                continue
            labels = sorted(self._geom_labels[index] for index in (contact.geom1, contact.geom2))
            pair = ":".join(labels)
            result[pair] = result.get(pair, 0) + 1
        return result

    def snapshot(self) -> dict:
        """Diagnostic truth for scoring. Keep this separate from agent RGB-D input."""
        rotation = self.data.xmat[self.gun].reshape(3, 3)
        competing_rotation = self.data.xmat[self.tray].reshape(3, 3)
        # The shape is not symmetric end-for-end. The barrel end must also match.
        gun_yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        tray_yaw = math.atan2(competing_rotation[1, 0], competing_rotation[0, 0])
        yaw_delta = math.degrees(math.atan2(math.sin(gun_yaw - tray_yaw), math.cos(gun_yaw - tray_yaw)))
        gun = self.data.xpos[self.gun].copy()
        slot = self.data.site_xpos[self.slot_center].copy()
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.gun, velocity, 0)
        return {
            "time": float(self.data.time),
            "state": self.state().tolist(),
            "tool_m": self.data.site_xpos[self.tool_center].tolist(),
            "gun_m": gun.tolist(),
            "slot_m": slot.tolist(),
            "gun_yaw_deg": math.degrees(gun_yaw),
            "slot_yaw_deg": math.degrees(tray_yaw),
            "yaw_error_deg": yaw_delta,
            "slot_xy_error_m": float(np.linalg.norm((gun - slot)[:2])),
            "slot_z_error_m": float(gun[2] - slot[2]),
            "gun_tilt_deg": math.degrees(math.acos(float(np.clip(rotation[2, 2], -1, 1)))),
            "gun_speed_m_s": float(np.linalg.norm(velocity[3:])),
            "contacts": self.contacts(),
        }

    def observe(
        self, camera: str, width: int = 640, height: int = 480
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Return RGB, optical-axis depth in metres, and camera calibration."""
        rgb = self.render(camera, width, height)
        assert self.renderer is not None
        self.renderer.enable_depth_rendering()
        try:
            depth = self.renderer.render().copy()
        finally:
            self.renderer.disable_depth_rendering()
        camera_id = self.model.camera(camera).id
        focal = height / (2 * math.tan(math.radians(float(self.model.cam_fovy[camera_id])) / 2))
        rotation = self.data.cam_xmat[camera_id].reshape(3, 3).copy()
        # MuJoCo cameras look down -Z, with +Y up. Expose optical axes x-right,
        # y-down and z-forward so depth can be back-projected with ordinary K.
        rotation[:, 1:] *= -1
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = self.data.cam_xpos[camera_id]
        meta = {
            "camera": camera,
            "time": float(self.data.time),
            "size": [width, height],
            "intrinsics": [[focal, 0.0, (width - 1) / 2], [0.0, focal, (height - 1) / 2], [0.0, 0.0, 1.0]],
            "camera_to_base": transform.tolist(),
            "state": self.state().tolist(),
            "depth_convention": "positive optical-axis depth, metres",
        }
        return rgb, depth, meta

    def render(self, camera: str, width: int = 640, height: int = 480) -> np.ndarray:
        if camera not in CAMERAS:
            raise ValueError(f"Expected one of {CAMERAS}")
        if self.render_size != (width, height):
            self.close()
            self.renderer = mujoco.Renderer(self.model, height=height, width=width)
            self.render_size = width, height
        assert self.renderer is not None
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render().copy()

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
            self.render_size = None


def pixel_to_base(
    u: int, v: int, depth: np.ndarray, intrinsics: np.ndarray, camera_to_base: np.ndarray
) -> np.ndarray:
    """Back-project the centre of one RGB-D pixel to the robot base frame."""
    if not 0 <= v < depth.shape[0] or not 0 <= u < depth.shape[1]:
        raise ValueError("Pixel lies outside the frame")
    distance = float(depth[v, u])
    if not math.isfinite(distance) or distance <= 0:
        raise ValueError("Pixel has no valid depth")
    camera_point = distance * np.linalg.solve(intrinsics, [u, v, 1.0])
    return (camera_to_base @ np.r_[camera_point, 1.0])[:3]
