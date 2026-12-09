#!/usr/bin/env python
"""Adapt the fixed-layout massage gun program to a new gun pose.

Every stage that moves the held gun is warped in task space by the rigid
transform that carries the demonstration gun pose to the requested one, then
solved point by point with a differential NERO IK whose null space stays on the
measured EP81 joints. The transform is reached at the end of the approach and
released during the transfer, so the gun arrives in the fixed tray on the
measured place, release and retract joints.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from inference_platform.code_policy import BODY_PROGRAM, JOINT_LIMITS, CodeProgram, checked_limits, retime
from scipy.spatial.transform import Rotation

from lerobot.robots.nero_dual_eef.nero_dual_eef import joints_to_eef10, rot6d_to_matrix

# Gun pose the EP81 program was recorded for, in the right arm base frame
# (metres, degrees). Matches the MuJoCo SceneLayout default and the EP81
# reference frames in outputs/robot_harness/code_policy/reference.
DEMO_GUN = (-0.494, -0.011, -17.0)
WARPED_PHASES = ("approach", "grasp", "lift", "transfer", "place")
# Fraction of the transfer spent returning to the measured tray-relative path.
TRANSFER_BLEND = 0.6
IK_ITERATIONS = 60
IK_JOINT_STEP = np.radians(20)
# A pose that needs a joint beyond its limit stops with a small residual. These
# tolerances are far below the servo tracking error of the replay (about 1 deg).
IK_POSITION_TOL = 1e-4
IK_ROTATION_TOL = np.radians(0.1)
IK_DAMPING = 1e-8
JACOBIAN_EPS = 1e-6


def smoothstep(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def gun_weight(phase: str, fraction: float, transfer_blend: float) -> float:
    """Fraction of the gun transform applied at a point of a stage."""
    if phase == "approach":
        # Leave the measured home pose gradually and land fully warped.
        return smoothstep(fraction)
    if phase in ("grasp", "lift"):
        return 1.0
    if phase == "transfer":
        return 1.0 - smoothstep(min(1.0, fraction / transfer_blend))
    return 0.0


def warp_pose(
    position: np.ndarray,
    rotation: np.ndarray,
    demo_xy: tuple[float, float],
    delta_xy: np.ndarray,
    delta_yaw: float,
    weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate and shift a flange pose about the gun, by a fraction of the change."""
    angle = weight * delta_yaw
    turn = np.array(
        [[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    pivot = np.array([*demo_xy, 0.0])
    moved = pivot + weight * np.array([*delta_xy, 0.0])
    return turn @ (position - pivot) + moved, turn @ rotation


def flange_pose(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eef = np.asarray(joints_to_eef10(joints, 0.0))
    return eef[:3], rot6d_to_matrix(eef[3:9])


def jacobian(joints: np.ndarray) -> np.ndarray:
    position, rotation = flange_pose(joints)
    result = np.zeros((6, 7))
    for index in range(7):
        moved = joints.copy()
        moved[index] += JACOBIAN_EPS
        moved_position, moved_rotation = flange_pose(moved)
        result[:3, index] = (moved_position - position) / JACOBIAN_EPS
        result[3:, index] = Rotation.from_matrix(moved_rotation @ rotation.T).as_rotvec() / JACOBIAN_EPS
    return result


def solve_near(
    reference: np.ndarray,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    limits: np.ndarray,
    start: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """Reach a flange pose while keeping the redundant joint motion off the reference.

    ``start`` is the initial guess; it defaults to the reference. Continuation solves pass the
    previous solution so that neighbouring points stay on one IK branch.
    """
    joints = (reference if start is None else np.asarray(start, dtype=float)).copy()
    for _ in range(IK_ITERATIONS):
        position, rotation = flange_pose(joints)
        error = np.r_[
            target_position - position,
            Rotation.from_matrix(target_rotation @ rotation.T).as_rotvec(),
        ]
        position_error = float(np.linalg.norm(error[:3]))
        rotation_error = float(np.linalg.norm(error[3:]))
        if position_error <= IK_POSITION_TOL and rotation_error <= IK_ROTATION_TOL:
            return joints, position_error, rotation_error
        jac = jacobian(joints)
        pseudo = jac.T @ np.linalg.inv(jac @ jac.T + IK_DAMPING * np.eye(6))
        delta = pseudo @ error + (np.eye(7) - pseudo @ jac) @ (reference - joints)
        scale = min(1.0, IK_JOINT_STEP / float(np.max(np.abs(delta))))
        joints = np.clip(joints + scale * delta, limits[:, 0], limits[:, 1])
    raise ValueError(
        f"IK did not converge from the EP81 joints: {position_error * 1000:.3f} mm / "
        f"{math.degrees(rotation_error):.3f} deg left"
    )


TOOL_CENTER = np.array([0.160, 0.0, -0.0235])  # working point between the fingers, in link7
PHASES = ("approach", "grasp", "lift", "transfer", "place", "release", "retract")


def tool_to_flange(position: np.ndarray, rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flange (link7) pose for a tool-centre pose; both frames share their axes."""
    return position + rotation @ (-TOOL_CENTER), rotation


def blend(rotation: np.ndarray, translation: np.ndarray, weight: float) -> tuple[np.ndarray, np.ndarray]:
    """Rigid transform applied at a fraction ``weight``: rotation vector and offset scale linearly."""
    turn = Rotation.from_rotvec(Rotation.from_matrix(rotation).as_rotvec() * weight).as_matrix()
    return turn, translation * weight


def compose(
    rotation_a: np.ndarray, translation_a: np.ndarray, rotation_b: np.ndarray, translation_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Apply transform b first, then transform a."""
    return rotation_a @ rotation_b, translation_a + rotation_a @ translation_b


def yaw_frame(xy_yaw_deg: tuple[float, float, float], z: float) -> tuple[np.ndarray, np.ndarray]:
    """Gun frame on the horizontal plane at height ``z``; +x points along the yaw."""
    yaw = math.radians(xy_yaw_deg[2])
    rotation = np.array(
        [[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
    )
    return rotation, np.array([xy_yaw_deg[0], xy_yaw_deg[1], z])


def warp_targets(
    program: CodeProgram,
    grasp_position: np.ndarray,
    grasp_rotation: np.ndarray,
    gun_demo: tuple[float, float, float],
    gun_target: tuple[float, float, float],
    *,
    gun_z: float = 0.0,
    transfer_blend: float = TRANSFER_BLEND,
) -> tuple[dict[str, list[tuple[np.ndarray, np.ndarray, float]]], dict]:
    """Warped flange pose and jaw target for every point of the program.

    Unlike :func:`build`, the grasp itself may be re-posed: ``grasp_position`` and
    ``grasp_rotation`` are the flange pose the tool should have when it holds the gun. The
    grasp-side warp carries the EP81 grasp flange pose onto that pose. The place-side warp keeps
    the gun's pose relative to the tool, so the gun lands in the tray as in EP81 whatever the
    grasp. The transfer blends from the grasp warp to the place warp.
    """
    grasp = next(s for s in program.segments if s.phase == "grasp")
    place = next(s for s in program.segments if s.phase == "place")
    p_g, R_g0 = flange_pose(grasp.points[-1, :7])
    p_p, R_p0 = flange_pose(place.points[-1, :7])
    Rg = grasp_rotation @ R_g0.T
    tg = grasp_position - Rg @ p_g
    R_d, g_d = yaw_frame(gun_demo, gun_z)
    R_t, g_t = yaw_frame(gun_target, gun_z)
    R_u = R_d @ R_t.T
    u_t = g_d - R_u @ g_t  # live gun frame -> demo gun frame
    R_delta = R_g0.T @ R_u @ grasp_rotation  # demo tool frame -> new tool frame, in the demo tool frame
    t_delta = R_g0.T @ (R_u @ grasp_position + u_t - p_g)
    Rp = R_p0 @ R_delta @ R_p0.T
    tp = p_p + R_p0 @ t_delta - Rp @ p_p
    Rr, tr = compose(Rg, tg, Rp.T, -Rp.T @ tp)  # grasp warp relative to the place warp
    targets: dict[str, list[tuple[np.ndarray, np.ndarray, float]]] = {}
    for segment in program.segments:
        rows = []
        for index, point in enumerate(segment.points):
            fraction = index / max(len(segment.points) - 1, 1)
            position, rotation = flange_pose(point[:7])
            if segment.phase == "approach":
                R, t = blend(Rg, tg, smoothstep(fraction))
            elif segment.phase in ("grasp", "lift"):
                R, t = Rg, tg
            elif segment.phase == "transfer":
                R, t = compose(*blend(Rr, tr, 1.0 - smoothstep(min(1.0, fraction / transfer_blend))), Rp, tp)
            else:
                R, t = Rp, tp
            rows.append((R @ position + t, R @ rotation, float(point[7])))
        targets[segment.phase] = rows
    info = {
        "grasp_warp_rotation_deg": math.degrees(np.linalg.norm(Rotation.from_matrix(Rg).as_rotvec())),
        "place_warp_rotation_deg": math.degrees(np.linalg.norm(Rotation.from_matrix(Rp).as_rotvec())),
    }
    return targets, info


def solve_targets(
    targets: dict[str, list[tuple[np.ndarray, np.ndarray, float]]],
    limits: np.ndarray,
    previous: np.ndarray,
    phases: tuple[str, ...] = PHASES,
) -> tuple[dict[str, np.ndarray], dict]:
    """Solve the warped poses by continuation from ``previous`` (7 joints)."""
    actual = checked_limits(np.asarray(limits, dtype=float))
    previous = np.asarray(previous, dtype=float)[:7].copy()
    worst_position = worst_rotation = 0.0
    segments = {}
    for phase in phases:
        rows = []
        for position, rotation, jaw in targets[phase]:
            previous, position_error, rotation_error = solve_near(previous, position, rotation, actual, start=previous)
            worst_position = max(worst_position, position_error)
            worst_rotation = max(worst_rotation, rotation_error)
            rows.append(np.r_[previous, jaw])
        segments[phase] = np.array(rows)
    return segments, {
        "worst_ik_position_mm": worst_position * 1000,
        "worst_ik_rotation_deg": math.degrees(worst_rotation),
    }


def assemble(segments: dict[str, np.ndarray], start: np.ndarray, source: dict) -> tuple[dict, dict]:
    """Pack solved phases into a Code Policy document and measure the largest joint step."""
    anchor = np.asarray(start, dtype=float)[:7].copy()
    largest = 0.0
    out = []
    for phase in PHASES:
        rows = segments[phase]
        steps = np.diff(np.vstack([anchor, rows[:, :7]]), axis=0)
        largest = max(largest, float(np.max(np.abs(steps))))
        anchor = rows[-1, :7]
        out.append({"phase": phase, "frames": [0, len(rows) - 1], "points": rows.tolist()})
    jaw = float(segments["approach"][0, 7]) if len(segments["approach"]) else 0.04
    document = {
        "version": 1,
        "task_id": "body",
        "units": "rad,m",
        "start": np.r_[np.asarray(start, dtype=float)[:7], jaw].tolist(),
        "source": source,
        "segments": out,
    }
    summary = {
        "largest_joint_step_deg": math.degrees(largest),
        "points": int(sum(len(segment["points"]) for segment in out)),
    }
    return document, summary


def adapt_segment(
    segment,
    demo_xy: tuple[float, float],
    delta_xy: np.ndarray,
    delta_yaw: float,
    transfer_blend: float,
    limits: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Return warped joint points plus the worst position and rotation residuals."""
    rows = []
    worst_position = 0.0
    worst_rotation = 0.0
    for index, point in enumerate(segment.points):
        eef = np.asarray(joints_to_eef10(point[:7], point[7]))
        weight = gun_weight(segment.phase, (index + 1) / len(segment.points), transfer_blend)
        position, rotation = warp_pose(
            eef[:3], rot6d_to_matrix(eef[3:9]), demo_xy, delta_xy, delta_yaw, weight
        )
        solved, position_error, rotation_error = solve_near(point[:7], position, rotation, limits)
        worst_position = max(worst_position, position_error)
        worst_rotation = max(worst_rotation, rotation_error)
        rows.append([*solved.tolist(), point[7]])
    return np.asarray(rows), worst_position, worst_rotation


def build(
    program: CodeProgram,
    target_gun: tuple[float, float, float],
    demo_gun: tuple[float, float, float],
    transfer_blend: float = TRANSFER_BLEND,
    limits: np.ndarray | None = None,
) -> tuple[dict, dict]:
    """Return the adapted program document and a summary of the solve.

    ``limits`` are the device joint limits in radians; they are intersected with
    the commissioning envelope so the program is accepted by the runtime.
    """
    actual_limits = JOINT_LIMITS if limits is None else checked_limits(np.asarray(limits, dtype=float))
    delta_xy = np.array([target_gun[0] - demo_gun[0], target_gun[1] - demo_gun[1]])
    delta_yaw = math.radians(target_gun[2] - demo_gun[2])
    segments = []
    worst_position = 0.0
    worst_rotation = 0.0
    largest_step = 0.0
    anchor = program.start[:7]
    for segment in program.segments:
        if segment.phase in WARPED_PHASES:
            points, position_error, rotation_error = adapt_segment(
                segment, demo_gun[:2], delta_xy, delta_yaw, transfer_blend, actual_limits
            )
            worst_position = max(worst_position, position_error)
            worst_rotation = max(worst_rotation, rotation_error)
            steps = np.diff(np.vstack([anchor, points[:, :7]]), axis=0)
            largest_step = max(largest_step, float(np.max(np.abs(steps))))
        else:
            points = segment.points
        anchor = points[-1, :7]
        segments.append({"phase": segment.phase, "frames": list(segment.frames), "points": points.tolist()})
    document = {
        "version": 1,
        "task_id": "body",
        "units": "rad,m",
        "start": program.start.tolist(),
        "source": {
            **program.source,
            "layout": "adapted",
            "adapted_from": {"path": str(program.path), "sha256": program.digest},
            "demo_gun_xy_yaw_deg": list(demo_gun),
            "target_gun_xy_yaw_deg": list(target_gun),
            "method": (
                "task-space warp about the gun pose with a null-space-anchored differential NERO IK; "
                "the warp is released during the transfer so place/release/retract keep the measured "
                "EP81 joints for the fixed tray"
            ),
            "transfer_blend": transfer_blend,
        },
        "segments": segments,
    }
    summary = {
        "worst_ik_position_mm": worst_position * 1000,
        "worst_ik_rotation_deg": math.degrees(worst_rotation),
        "largest_joint_step_deg": math.degrees(largest_step),
    }
    return document, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", type=Path, default=BODY_PROGRAM)
    parser.add_argument("--demo-gun", nargs=3, type=float, default=DEMO_GUN, metavar=("X", "Y", "YAW_DEG"))
    parser.add_argument("--gun-offset", nargs=2, type=float, default=(0.0, 0.0), metavar=("DX", "DY"))
    parser.add_argument("--gun-yaw-offset", type=float, default=0.0, help="Additional yaw in degrees")
    parser.add_argument(
        "--target-gun",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "YAW_DEG"),
        help="Absolute gun pose; overrides --gun-offset and --gun-yaw-offset",
    )
    parser.add_argument("--transfer-blend", type=float, default=TRANSFER_BLEND)
    parser.add_argument(
        "--device-limits",
        type=Path,
        default=None,
        help="JSON file with the device's 7x2 joint limits in radians; intersected with the envelope",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if not 0 < args.transfer_blend <= 1:
        raise SystemExit("--transfer-blend must be in (0, 1]")
    device_limits = None
    if args.device_limits is not None:
        device_limits = np.asarray(json.loads(args.device_limits.read_text()), dtype=float)

    program = CodeProgram.load(args.program)
    demo_gun = tuple(args.demo_gun)
    if args.target_gun is not None:
        target_gun = tuple(args.target_gun)
    else:
        target_gun = (
            demo_gun[0] + args.gun_offset[0],
            demo_gun[1] + args.gun_offset[1],
            demo_gun[2] + args.gun_yaw_offset,
        )
    document, summary = build(program, target_gun, demo_gun, args.transfer_blend, device_limits)
    if args.output is None:
        slug = f"dx{target_gun[0] - demo_gun[0]:+.3f}_dy{target_gun[1] - demo_gun[1]:+.3f}_yaw{target_gun[2] - demo_gun[2]:+.0f}"
        output = program.path.parent / "adapted" / f"body_{slug}.json"
    else:
        output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(document, indent=2, allow_nan=False))
    try:
        adapted = CodeProgram.load(tmp)
        anchor = adapted.start
        durations = {}
        for segment in adapted.segments:
            _, time_s = retime(segment, anchor, anchor, JOINT_LIMITS, lambda: None)
            durations[segment.phase] = round(float(time_s.sum()), 2)
            anchor = segment.points[-1]
        if device_limits is not None:
            adapted.validate_device(device_limits)
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                "program": str(output.resolve()),
                "sha256": adapted.digest,
                "target_gun_xy_yaw_deg": list(target_gun),
                "stage_seconds": durations,
                **summary,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
