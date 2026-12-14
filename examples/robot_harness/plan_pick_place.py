"""Plan a pick-and-place for a gun that lies where the head camera sees it.

The approach is planned from above the perceived gun with the tool vertical and the jaws across the
handle, instead of warping the demonstrated approach. Lift, transfer, place, release and retract
are warped from EP81 (``adapt_code_policy.warp_targets``), so the gun lands in the tray as in the
demonstration whatever the grasp.

Two programs are used on the robot. A survey program stops 4 cm above the grasp, where the fingers
are checked against the handle in the wrist camera. A second program continues from that pose with
the measured lateral correction, descends with the jaws opened, closes in place and then follows
the warped tail.

Run with ``PYTHONPATH=examples/inference_platform``; see ``drive_harness.py`` for the robot side.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from inference_platform.code_policy import BODY_PROGRAM, JOINT_LIMITS, CodeProgram, checked_limits
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

HARNESS = Path(__file__).resolve().parent
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from adapt_code_policy import (  # noqa: E402
    TOOL_CENTER,
    assemble,
    flange_pose,
    smoothstep,
    solve_near,
    solve_targets,
    tool_to_flange,
    warp_targets,
)
from part_spec import PART_SPECS, VERTICAL_BODY
from stage_program import check
from tray_scene import TrayScene
from residual_model import ShapingOptions, shape_transfer  # noqa: E402
from gun_pose import GUN_POSES, ORIGIN_FROM_FREE, gun_frame, load_gun_poses  # noqa: E402

TAIL = ("lift", "transfer", "place", "release", "retract")
TABLE_Z = -0.003  # tabletop in the base frame, as in the MuJoCo SceneLayout
RADIUS = 0.020  # handle radius at the grasp point; the jaws closed to 39.9 mm on it
GRASP_FROM_FREE = 0.075  # tool centre to the handle's free end, measured on EP81
ABOVE = 0.12  # height the approach passes above the grasp
SURVEY = 0.04  # height above the grasp where the fingers are checked
OPEN = 0.065  # jaw while approaching
SURVEY_JAW = 0.064  # jaw at the survey pose, so that the dummy release can open by 6 mm
SURVEY_RELEASE = 0.070
MAX_JAW = 0.07  # the widest opening the Code Policy accepts
CLOSING_POINTS = 24


def grasp_frame(
    gun: tuple[float, float, float],
    *,
    table_z: float = TABLE_Z,
    radius: float = RADIUS,
    grasp_from_free: float = GRASP_FROM_FREE,
    origin_from_free: float = ORIGIN_FROM_FREE,
) -> tuple[np.ndarray, np.ndarray]:
    """Flange pose that holds the gun: tool vertical, jaws across the handle, tool +y towards the free end."""
    axis = np.array([math.cos(math.radians(gun[2])), math.sin(math.radians(gun[2])), 0.0])  # towards the free end
    x_t = np.array([0.0, 0.0, -1.0])
    z_t = np.cross(x_t, axis)
    grasp_xy = np.array([gun[0], gun[1], 0.0]) + (origin_from_free - grasp_from_free) * axis
    tool = np.array([grasp_xy[0], grasp_xy[1], table_z + radius])
    return tool_to_flange(tool, np.column_stack([x_t, axis, z_t]))


def cartesian(
    q_start: np.ndarray,
    p0: np.ndarray,
    R0: np.ndarray,
    p1: np.ndarray,
    R1: np.ndarray,
    limits: np.ndarray,
    *,
    step: float = 0.002,
    jaw: float = OPEN,
) -> np.ndarray:
    """Follow a straight tool path between two flange poses; joint rows with the jaw held."""
    count = max(2, int(math.ceil(float(np.linalg.norm(p1 - p0)) / step)) + 1)
    rows = []
    q = np.asarray(q_start, dtype=float).copy()
    for index in range(1, count + 1):
        fraction = index / count
        position = p0 + (p1 - p0) * fraction
        rotation = Rotation.from_rotvec(Rotation.from_matrix(R1 @ R0.T).as_rotvec() * fraction).as_matrix() @ R0
        q, _, _ = solve_near(q, position, rotation, limits, start=q)
        rows.append(np.r_[q, jaw])
    return np.array(rows)


def joint_path(q0: np.ndarray, q1: np.ndarray, jaw0: float, jaw1: float, *, max_step: float = 1.5) -> np.ndarray:
    """Smooth joint-space move with a jaw change, subdivided to ``max_step`` degrees."""
    count = max(2, int(math.ceil(float(np.degrees(np.max(np.abs(q1 - q0)))) / max_step)))
    return np.array(
        [np.r_[q0 + (q1 - q0) * smoothstep(i / count), jaw0 + (jaw1 - jaw0) * smoothstep(i / count)] for i in range(1, count + 1)]
    )


def closing(joints: np.ndarray, jaw_from: float, jaw_to: float, points: int = CLOSING_POINTS) -> np.ndarray:
    """Move the jaws in place along a smoothstep ramp."""
    return np.array(
        [np.r_[joints, jaw_from + (jaw_to - jaw_from) * smoothstep(i / points)] for i in range(1, points + 1)]
    )


def above_seed(
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    limits: np.ndarray,
    base: np.ndarray,
    *,
    margin: float = 8.0,
    wrist: float = 10.0,
) -> np.ndarray:
    """Pick the IK branch for a pose above the gun: off the wrist singularity, away from limits, near the start."""
    candidates: list[tuple[np.ndarray, float]] = []
    for joint in (2, 4):
        for offset in range(-150, 151, 15):
            seed = np.clip(base.copy(), limits[:, 0], limits[:, 1])
            seed[joint] = np.clip(seed[joint] + math.radians(offset), limits[joint, 0], limits[joint, 1])
            try:
                q, _, _ = solve_near(seed, target_position, target_rotation, limits, start=seed)
            except ValueError:
                continue
            if any(np.degrees(np.max(np.abs(q - c[0]))) < 1.0 for c in candidates):
                continue
            candidates.append((q, float(np.min(np.minimum(q - limits[:, 0], limits[:, 1] - q)))))
    if not candidates:
        raise ValueError("no IK solution above the gun")
    good = [(q, m) for q, m in candidates if m >= math.radians(margin) and abs(math.degrees(q[5])) >= wrist]
    pool = good or sorted(candidates, key=lambda c: -c[1])[:3]
    return min(pool, key=lambda c: float(np.max(np.abs(c[0] - base))))[0]


def _bridge_column(seed: np.ndarray, xyz: np.ndarray, orientation: np.ndarray, limits: np.ndarray,
                   jaw: float, *, high_z: float = .230) -> np.ndarray:
    """Bottom to top, fixed TCP XY. Relax rotation at altitude, never the bottom target."""
    bounds = limits + np.deg2rad([3.05, -3.05])
    if np.any(bounds[:, 0] >= bounds[:, 1]) or xyz[2] >= high_z:
        raise ValueError("invalid bridge bounds or height")

    def residual(q: np.ndarray, point: np.ndarray, rot: np.ndarray, prior: np.ndarray,
                 weight: float) -> np.ndarray:
        p, r = flange_pose(q)
        return np.r_[p + r @ TOOL_CENTER - point, weight * Rotation.from_matrix(r @ rot.T).as_rotvec(),
                     .0001 * (q - prior)]

    high = np.r_[xyz[:2], high_z]
    anchor = least_squares(residual, np.clip(seed, *bounds.T), bounds=bounds.T, gtol=1e-11,
                           args=(high, orientation, seed, .001)).x
    change = Rotation.from_matrix(flange_pose(anchor)[1] @ orientation.T).as_rotvec()
    if np.linalg.norm(change) > np.deg2rad(15):
        raise ValueError("bridge requires over 15 degrees of orientation relaxation")
    soft = limits + np.deg2rad([2.1, -2.1])
    rows = []
    prev = seed
    n = math.ceil((high_z - xyz[2]) / .003)
    for f in np.linspace(0, 1, n + 1):
        point = xyz + f * (high - xyz)
        rot = Rotation.from_rotvec(change * f).as_matrix() @ orientation
        # Regularize the redundant axis toward a continuous joint branch.
        prior = prev + (anchor - prev) / (n + 1 - len(rows))
        q = least_squares(residual, np.clip(prev, *soft.T), bounds=soft.T, gtol=1e-11,
                          args=(point, rot, prior, .25), max_nfev=80).x
        error = residual(q, point, rot, prior, 1.)
        if np.linalg.norm(error[:3]) > .0001 or np.linalg.norm(error[3:6]) > np.deg2rad(.1):
            raise ValueError(f"bridge column IK residual at TCP Z={point[2]*1000:.1f} mm")
        rows.append(np.r_[q, jaw])
        prev = q
    return np.array(rows)


def _registered_tail(program: CodeProgram, q_grasp: np.ndarray, target: tuple, limits: np.ndarray,
                     scene: TrayScene) -> dict:
    if scene.held_part != PART_SPECS["body"].grasp.payload_envelope:
        raise ValueError("registered bridge requires the measured body payload")
    bite = program.segments[1].points[-1, 7]
    opened = program.segments[5].points[-1, 7]
    p, r = flange_pose(q_grasp)
    up = _bridge_column(q_grasp, p + r @ TOOL_CENTER, r, limits, bite)
    p, r, _ = target
    xyz = p + r @ TOOL_CENTER
    xyz[:2] = scene.registered_xy(xyz[:2])
    above_slot = _bridge_column(program.segments[4].points[-1, :7], xyz, scene.tray_rotation @ r,
                                limits, bite)
    transfer = joint_path(up[-1, :7], above_slot[-1, :7], bite, bite, max_step=1.)
    retract = above_slot[1:].copy()
    retract[:, 7] = opened
    return dict(lift=up[1:], transfer=transfer, place=above_slot[-2::-1],
                release=closing(above_slot[0, :7], bite, opened), retract=retract)


def _finish(document: dict, limits: np.ndarray, shaping: ShapingOptions | None, scene: TrayScene | None) -> dict:
    if scene is None:
        return shape_transfer(document, limits, shaping)
    document["source"].update(vertical_body=True, scene_sha256=scene.fingerprint,
                              method="registered vertical TCP columns and high transfer")
    if shaping is not None:
        geometry = replace(scene.to_geometry(), payload_spheres=VERTICAL_BODY.spheres)
        document = shape_transfer(document, limits, replace(shaping, geometry=geometry))
    program = check(document, limits)
    scene.validate_program(program, limits)
    return document


def _tail(program: CodeProgram, p_f: np.ndarray, R_f: np.ndarray, gun_demo, gun_live, q_grasp: np.ndarray, limits: np.ndarray, table_z: float, radius: float, scene: TrayScene | None):
    # A survey or hold program installed as body.json has one-point stages; warping it would give a
    # tail that only holds still, with the survey jaw as the bite.
    for phase in ("grasp", "lift", "transfer", "place"):
        if len(next(s for s in program.segments if s.phase == phase).points) < 2:
            raise ValueError(f"the reference program's {phase} stage is a hold; pass the EP81 program with --program")
    targets, info = warp_targets(program, p_f, R_f, gun_demo, gun_live, gun_z=table_z + radius)
    if scene is not None:
        # EP81 starts its lateral move below the registered 115 mm transit floor.
        # Do not issue that unregistered tail even if its IK happens to converge.
        if abs(table_z - scene.table_z) > 1e-6 or radius != RADIUS or abs(table_z - TABLE_Z) > 1e-6:
            raise ValueError("unmodelled registered grasp geometry")
        return _registered_tail(program, q_grasp, targets["place"][-1], limits, scene), {}, info
    segments, ik = solve_targets(targets, limits, q_grasp, TAIL)
    return segments, ik, info


def _summary(document: dict, summary: dict, ik: dict, info: dict, segments: dict[str, np.ndarray], **extra) -> dict:
    summary.update(ik)
    summary.update(info)
    summary.update(extra)
    summary["grasp_joints_deg"] = np.degrees(segments["grasp"][-1, :7]).round(2).tolist()
    summary["place_joints_deg"] = np.degrees(segments["place"][-1, :7]).round(2).tolist()
    return summary


def plan(
    program: CodeProgram,
    gun_demo: tuple[float, float, float],
    gun_live: tuple[float, float, float],
    *,
    start: np.ndarray,
    limits: np.ndarray | None = None,
    table_z: float = TABLE_Z,
    radius: float = RADIUS,
    grasp_from_free: float = GRASP_FROM_FREE,
    above: float = ABOVE,
    survey: float = SURVEY,
    source: dict | None = None,
    shaping: ShapingOptions | None = None,
    scene: TrayScene | None = None,
) -> tuple[dict, dict]:
    """Full program for the live gun pose, starting at ``start`` (7 joints)."""
    actual = checked_limits(JOINT_LIMITS if limits is None else np.asarray(limits, dtype=float))
    start = np.asarray(start, dtype=float)[:7]
    bite = float(next(s for s in program.segments if s.phase == "grasp").points[-1, 7])
    jaw_start = float(program.start[7])
    p_f, R_f = grasp_frame(gun_live, table_z=table_z, radius=radius, grasp_from_free=grasp_from_free)
    up = np.array([0.0, 0.0, 1.0])
    q_above = above_seed(p_f + above * up, R_f, actual, start)
    approach = np.vstack(
        [
            joint_path(start, q_above, jaw_start, OPEN),
            cartesian(q_above, p_f + above * up, R_f, p_f + survey * up, R_f, actual),
        ]
    )
    q_survey = approach[-1, :7]
    descent = cartesian(q_survey, p_f + survey * up, R_f, p_f, R_f, actual)
    q_grasp = descent[-1, :7]
    segments, ik, info = _tail(program, p_f, R_f, gun_demo, gun_live, q_grasp, actual, table_z, radius, scene)
    segments["approach"] = approach
    segments["grasp"] = np.vstack([descent, closing(q_grasp, OPEN, bite)])
    document, summary = assemble(
        segments,
        start,
        {
            **(source or {}),
            "layout": "planned",
            "grasp_flange_position": p_f.tolist(),
            "grasp_flange_rotation": R_f.tolist(),
            "gun_demo_xy_yaw_deg": list(gun_demo),
            "gun_live_xy_yaw_deg": list(gun_live),
            "survey_height_m": survey,
            "method": (
                "approach planned from above the perceived gun (vertical tool, jaws across the handle); "
                "lift/transfer/place/release/retract warped from EP81 so the gun lands as demonstrated"
            ),
        },
    )
    if scene is not None:
        document["start"][7] = jaw_start
    document = _finish(document, actual, shaping, scene)
    return document, _summary(
        document, summary, ik, info, segments,
        above_joints_deg=np.degrees(q_above).round(2).tolist(),
        survey_joints_deg=np.degrees(q_survey).round(2).tolist(),
    )


def plan_from_survey(
    program: CodeProgram,
    gun_demo: tuple[float, float, float],
    gun_live: tuple[float, float, float],
    *,
    current: np.ndarray,
    jaw_now: float,
    open_jaw: float = 0.070,
    limits: np.ndarray | None = None,
    table_z: float = TABLE_Z,
    radius: float = RADIUS,
    grasp_from_free: float = GRASP_FROM_FREE,
    survey: float = SURVEY,
    source: dict | None = None,
    shaping: ShapingOptions | None = None,
    scene: TrayScene | None = None,
) -> tuple[dict, dict]:
    """Program that continues from the survey pose.

    The approach shifts sideways to the corrected gun pose at the survey height, descends to the
    grasp while the jaws open to ``open_jaw``, and the grasp closes in place. ``current`` is the
    measured joint state at the survey pose and ``jaw_now`` the measured jaw.
    """
    actual = checked_limits(JOINT_LIMITS if limits is None else np.asarray(limits, dtype=float))
    current = np.asarray(current, dtype=float)[:7]
    bite = float(next(s for s in program.segments if s.phase == "grasp").points[-1, 7])
    p_f, R_f = grasp_frame(gun_live, table_z=table_z, radius=radius, grasp_from_free=grasp_from_free)
    up = np.array([0.0, 0.0, 1.0])
    p_now, R_now = flange_pose(current)
    lateral = cartesian(current, p_now, R_now, p_f + survey * up, R_f, actual, jaw=jaw_now)
    q_survey = lateral[-1, :7]
    descent = cartesian(q_survey, p_f + survey * up, R_f, p_f, R_f, actual, jaw=jaw_now)
    ramp = smoothstep(np.arange(1, len(descent) + 1) / len(descent))
    descent[:, 7] = jaw_now + (open_jaw - jaw_now) * ramp
    q_grasp = descent[-1, :7]
    segments, ik, info = _tail(program, p_f, R_f, gun_demo, gun_live, q_grasp, actual, table_z, radius, scene)
    segments["approach"] = np.vstack([lateral, descent])
    segments["grasp"] = closing(q_grasp, open_jaw, bite)
    document, summary = assemble(
        segments,
        current,
        {
            **(source or {}),
            "layout": "planned",
            "resumed_from_survey": True,
            "grasp_flange_position": p_f.tolist(),
            "grasp_flange_rotation": R_f.tolist(),
            "gun_demo_xy_yaw_deg": list(gun_demo),
            "gun_live_xy_yaw_deg": list(gun_live),
            "survey_height_m": survey,
            "open_jaw_m": open_jaw,
            "bite_m": bite,
            "method": (
                "resumed at the survey pose: lateral correction, descent with the jaws opened, closing in place, "
                "then the EP81-warped lift/transfer/place/release/retract"
            ),
        },
    )
    document = _finish(document, actual, shaping, scene)
    return document, _summary(
        document, summary, ik, info, segments,
        survey_joints_deg=np.degrees(q_survey).round(2).tolist(),
        lateral_mm=float(np.linalg.norm((p_f + survey * up - p_now)[:2]) * 1000),
        lateral_points=len(lateral),
    )


def survey_program(document: dict, *, jaw: float = SURVEY_JAW, release: float = SURVEY_RELEASE) -> dict:
    """Keep only the approach of a planned program and hold still afterwards.

    The jaws stay at ``jaw`` through the hold and open once to ``release`` in the dummy release.
    """
    approach = np.array(document["segments"][0]["points"], dtype=float)
    approach[:, 7] = np.minimum(approach[:, 7], jaw)
    hold = approach[-1].copy()
    released = hold.copy()
    released[7] = release
    segments = [{**document["segments"][0], "points": approach.tolist()}]
    for phase in ("grasp", "lift", "transfer", "place", "release", "retract"):
        row = released if phase in ("release", "retract") else hold
        segments.append({"phase": phase, "frames": [0, 0], "points": [row.tolist()]})
    return {**document, "source": {**document["source"], "survey_only": True}, "segments": segments}


def shift_gun(gun_live: tuple[float, float, float], measured: np.ndarray, lateral_mm: float) -> np.ndarray:
    """The gun pose whose planned grasp point lies ``lateral_mm`` from the measured tool position.

    The wrist measurement is taken from the fingertips, so the shift is applied from where the tool
    actually is. The arm tracks a planned pose to within a millimetre or two, and that error would
    otherwise be added to the correction. Positive is towards the tool's +z finger, the left finger
    in the wrist image.
    """
    gun = np.array(gun_live, dtype=float)
    p_now, r_now = flange_pose(np.asarray(measured, dtype=float)[:7])
    z7 = r_now[:2, 2] / np.linalg.norm(r_now[:2, 2])
    p_f, r_f = grasp_frame(tuple(gun))
    tool_now = p_now + r_now @ TOOL_CENTER
    tool_f = p_f + r_f @ TOOL_CENTER
    gun[:2] += lateral_mm / 1000.0 * z7 - (tool_f[:2] - tool_now[:2])
    return gun


def lateral_program(
    program: CodeProgram,
    gun_demo: tuple[float, float, float],
    gun_live: tuple[float, float, float],
    *,
    current: np.ndarray,
    jaw_now: float,
    survey: float = SURVEY,
    limits: np.ndarray | None = None,
    table_z: float = TABLE_Z,
    radius: float = RADIUS,
    grasp_from_free: float = GRASP_FROM_FREE,
) -> tuple[dict, dict]:
    """Only the sideways correction at the survey height; every later phase holds still.

    The approach of ``plan_from_survey`` is cut before its descent, so the arm stays where the
    handle can be measured against the table on both sides. The sideways move also makes up the
    small height error the arm stops with.
    """
    document, summary = plan_from_survey(
        program, gun_demo, gun_live, current=current, jaw_now=jaw_now, open_jaw=jaw_now, survey=survey,
        limits=limits, table_z=table_z, radius=radius, grasp_from_free=grasp_from_free,
    )
    approach = np.array(document["segments"][0]["points"], dtype=float)
    lateral = approach[: summary["lateral_points"]]
    release = min(MAX_JAW, jaw_now + 0.006)
    if release - jaw_now <= 0.005:
        raise ValueError("the jaws are too open for a dummy release")
    document["segments"][0]["points"] = lateral.tolist()
    held = survey_program(document, jaw=jaw_now, release=release)
    summary["points"] = int(sum(len(segment["points"]) for segment in held["segments"]))
    return held, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", type=Path, default=BODY_PROGRAM)
    parser.add_argument("--gun-poses", type=Path, default=GUN_POSES)
    parser.add_argument("--live", default="live", help="key of the measured gun pose in --gun-poses")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--survey-output", type=Path, default=None, help="also write the survey-only program")
    parser.add_argument("--start", nargs=7, type=float, default=None, metavar="J", help="start joints in radians")
    parser.add_argument(
        "--from-survey", nargs=8, type=float, default=None, metavar="J", help="measured state at the survey pose (7 joints, jaw)"
    )
    parser.add_argument(
        "--lateral-mm", type=float, default=0.0,
        help="with --from-survey: shift towards the tool's +z finger (the left finger in the wrist image), "
        "that is minus the handle offset measured by wrist_alignment",
    )
    parser.add_argument("--open-jaw", type=float, default=0.070)
    parser.add_argument(
        "--survey-height", type=float, default=SURVEY,
        help="with --from-survey: height of the measured state above the grasp; 0 corrects sideways at the grasp height",
    )
    args = parser.parse_args()
    program = CodeProgram.load(args.program)
    poses = load_gun_poses(args.gun_poses)
    gun_demo = gun_frame(poses["ep81"])
    gun_live = np.array(gun_frame(poses[args.live]))
    limits = checked_limits(JOINT_LIMITS)
    if args.from_survey is not None:
        measured = np.array(args.from_survey, dtype=float)
        gun_live = shift_gun(gun_live, measured, args.lateral_mm)
        document, summary = plan_from_survey(
            program, gun_demo, tuple(gun_live), current=measured[:7], jaw_now=measured[7], open_jaw=args.open_jaw, limits=limits,
            survey=args.survey_height,
        )
    else:
        start = program.start[:7] if args.start is None else np.array(args.start, dtype=float)
        document, summary = plan(program, gun_demo, tuple(gun_live), start=start, limits=limits)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=1, allow_nan=False))
    CodeProgram.load(args.output).validate_device(limits)
    print(json.dumps({"program": str(args.output), **summary}, indent=1))
    if args.survey_output is not None:
        survey = survey_program(document)
        args.survey_output.write_text(json.dumps(survey, indent=1, allow_nan=False))
        CodeProgram.load(args.survey_output).validate_device(limits)
        print("survey program:", args.survey_output)


if __name__ == "__main__":
    main()
