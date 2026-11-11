"""Physical units and action conversions shared by offline and live inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

CAMERAS = ("head", "left", "right")
JOINT_NAMES = [*[f"joint{i}.pos" for i in range(1, 8)], "gripper.pos"]
MODELS = ("g05", "xiaomi", "cosmos")


def finite_array(value: Any, shape: tuple[int | None, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32)
    if result.ndim != len(shape) or any(
        n is not None and n != s for n, s in zip(shape, result.shape, strict=False)
    ):
        raise ValueError(f"{name}: expected {shape}, got {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError(f"{name}: non-finite values")
    return result


def observation(state: Any, images: dict, task: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    state = finite_array(state, (8,), "state")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("A nonempty task instruction is required")
    if set(images) != set(CAMERAS):
        raise ValueError(f"Expected exactly these camera roles: {CAMERAS}")
    checked = {}
    for name, value in images.items():
        image = np.asarray(value)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) < 1:
            raise ValueError(f"{name}: expected nonempty HWC uint8 RGB")
        checked[name] = np.ascontiguousarray(image)
    return state, checked


def joint_chunk(value: Any, horizon: int) -> np.ndarray:
    actions = finite_array(value, (None, 8), "actions")
    if not 1 <= len(actions) <= horizon:
        raise ValueError(f"Expected 1..{horizon} actions, got {len(actions)}")
    return actions


def require_g05_action_tokens(chunks: Any) -> None:
    # Upstream decoders represent an empty/invalid action string by one zero
    # token and zero actions. Those zeros must not become a plausible mean pose.
    if chunks is None or len(chunks) == 0:
        raise ValueError("G0.5 returned no decoded action tokens")
    for chunk in chunks:
        tokens = np.asarray(chunk)
        if tokens.ndim != 1 or tokens.size == 0 or not np.any(tokens != 0):
            raise ValueError("G0.5 returned no decoded action tokens")


def g05_joint_chunk(
    parts: dict[str, Any],
    state: np.ndarray,
    absent_keys: set[str],
    *,
    allow_gripper_hold: bool,
) -> np.ndarray:
    """Honor the native AR gripper-noop convention without accepting missing arm actions."""
    state = finite_array(state, (8,), "state")
    if "right_arm" not in parts or absent_keys & {"right_arm", "right_control"}:
        raise ValueError("G0.5 did not predict the required right arm action")
    arm = finite_array(parts["right_arm"], (None, 7), "right arm actions")
    if "right_gripper" in absent_keys:
        if not allow_gripper_hold:
            raise ValueError("G0.5 omitted right gripper without the native gripper-noop convention")
        gripper = np.full((len(arm), 1), state[7], dtype=np.float32)
    else:
        if "right_gripper" not in parts:
            raise ValueError("G0.5 did not predict the required right gripper action")
        gripper = finite_array(parts["right_gripper"], (len(arm), 1), "right gripper actions")
    return joint_chunk(np.concatenate([arm, gripper], axis=-1), 32)


class NeroKinematics:
    """Use the installed robot SDK's MDH chain, without opening a CAN device."""

    def __init__(self) -> None:
        from pyAgxArm.utiles.mdh_kinematics import fk_from_mdh, get_mdh
        from pyAgxArm.utiles.tf import rpy_to_rot

        self._mdh = get_mdh("nero")
        self._fk = fk_from_mdh
        self._rotation = rpy_to_rot

    def pose(self, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        joints = finite_array(joints, (7,), "NERO joints")
        x, y, z, roll, pitch, yaw = self._fk(self._mdh, joints.tolist())
        return np.asarray([x, y, z], dtype=np.float32), np.asarray(
            self._rotation(roll, pitch, yaw), dtype=np.float32
        )


def xr_state(state: np.ndarray, kinematics: Any) -> dict[str, np.ndarray]:
    state = finite_array(state, (8,), "state")
    position, rotation = kinematics.pose(state[:7])
    # A single right arm is represented explicitly; inactive channels stay masked.
    return {
        "left_arm_joint": np.zeros(7, dtype=np.float32),
        "left_gripper_pos": np.zeros(1, dtype=np.float32),
        "left_ee_pos": np.zeros(3, dtype=np.float32),
        "left_ee_rotm": np.eye(3, dtype=np.float32),
        "right_arm_joint": state[:7].copy(),
        "right_gripper_pos": state[7:].copy(),
        "right_ee_pos": position,
        "right_ee_rotm": rotation,
        "waist_pos": np.zeros(1, dtype=np.float32),
    }


def xr_relative_actions(state: np.ndarray, targets: np.ndarray, kinematics: Any) -> np.ndarray:
    """XR-1 uses current-tool-frame deltas, including a relative gripper width."""
    anchor = xr_state(state, kinematics)
    result = np.zeros((len(targets), 60), dtype=np.float32)
    position, rotation = anchor["right_ee_pos"], anchor["right_ee_rotm"]
    for i, target in enumerate(finite_array(targets, (None, 8), "targets")):
        target_position, target_rotation = kinematics.pose(target[:7])
        result[i, 8:11] = rotation.T @ (target_position - position)
        result[i, 11:14] = Rotation.from_matrix(rotation.T @ target_rotation).as_rotvec()
        result[i, 14] = target[7] - state[7]
    return result


def xr_absolute_eef(actions: np.ndarray, state: np.ndarray, kinematics: Any) -> np.ndarray:
    """Return the existing NERO EEF10 convention, before the robot's checked IK."""
    actions = finite_array(actions, (None, 60), "XR-1 actions")
    anchor = xr_state(state, kinematics)
    rotation = anchor["right_ee_rotm"]
    result = np.empty((len(actions), 10), dtype=np.float32)
    result[:, :3] = anchor["right_ee_pos"] + actions[:, 8:11] @ rotation.T
    rotations = rotation @ Rotation.from_rotvec(actions[:, 11:14]).as_matrix()
    result[:, 3:6] = rotations[:, :, 0]
    result[:, 6:9] = rotations[:, :, 1]
    # Reject impossible widths instead of silently hiding adapter/model errors.
    widths = state[7] + actions[:, 14]
    if np.any((widths < -0.002) | (widths > 0.102)):
        raise ValueError("XR-1 gripper target exceeds NERO physical width range")
    result[:, 9] = np.clip(widths, 0, 0.1) * 20 - 1
    return result


@dataclass(frozen=True)
class Prediction:
    actions: np.ndarray
    space: str
    seconds: float
    model: str

    def __post_init__(self) -> None:
        dim = {"joint": 8, "eef": 10}.get(self.space)
        if dim is None:
            raise ValueError(f"Unknown action space: {self.space}")
        finite_array(self.actions, (None, dim), "prediction")
        if len(self.actions) < 1 or not np.isfinite(self.seconds) or self.seconds < 0:
            raise ValueError("Invalid prediction length or duration")
