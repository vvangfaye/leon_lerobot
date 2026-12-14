"""Offline EP8 ball planning. No device I/O and no installation into the live program slot."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from adapt_code_policy import TOOL_CENTER, flange_pose, solve_near, tool_to_flange
from inference_platform.code_policy import (
    JOINT_LIMITS,
    PHASES,
    CodeProgram,
    checked_limits,
    validate_path,
)
from part_spec import PART_SPECS, PartEstimate, SeatingLevel
from plan_pick_place import cartesian, closing, joint_path
from prepare_demos import DATASETS, ROOT, episode_metadata
from residual_model import PALM_END, TIP_EXTENSION, tool
from seating import lowest_tip
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from stage_program import check
from tray_scene import SlotStatus, TrayScene

BALL = PART_SPECS["ball"]
DATASET = ROOT / DATASETS["ball"]
# f184: stable grasp; f224: clear of the table; f296: before release.
# f320+ is a separate pressing operation and is never replayed.
PICK, VIA, PLACE = 184, 224, 296
REFERENCE_YAW_DEG = -52.4


def validate_ball_episode(
    dataset: Path = DATASET, episode: int = 8, *, limits: np.ndarray = JOINT_LIMITS
) -> np.ndarray:
    """Screen every measured state, including frames not used for the compiled path."""
    path = Path(dataset)
    length = None
    if path.is_dir():
        info = json.loads((path / "meta/info.json").read_text())
        names = [*[f"joint{i}.pos" for i in range(1, 8)], "gripper.pos"]
        if info["fps"] != 30 or info["features"]["observation.state"]["names"] != names:
            raise ValueError("unexpected ball demonstration convention")
        meta = episode_metadata(path, episode)
        length = meta["length"]
        path = path / info["data_path"].format(
            chunk_index=meta["data/chunk_index"], file_index=meta["data/file_index"]
        )
    table = pq.read_table(
        path, columns=["frame_index", "observation.state"], filters=[("episode_index", "=", episode)]
    ).sort_by("frame_index")
    states = np.asarray(table["observation.state"].to_pylist(), dtype=float)
    if (
        len(states) < 2
        or states.shape != (len(states), 8)
        or not np.isfinite(states).all()
        or table["frame_index"].to_pylist() != list(range(length if length is not None else len(states)))
    ):
        raise ValueError("incomplete ball episode")
    bounds = checked_limits(np.asarray(limits))
    margins = np.degrees(np.minimum(states[:, :7] - bounds[:, 0], bounds[:, 1] - states[:, :7]))
    frame, axis = np.unravel_index(margins.argmin(), margins.shape)
    if margins[frame, axis] < 2:
        raise ValueError(
            f"EP{episode} f{frame} J{axis + 1} margin {margins[frame, axis]:.2f} deg below 2 deg"
        )
    validate_path(states[0], states[1:], bounds)
    lo, hi = BALL.grasp.observed_width_range_m
    if episode == BALL.episode and (
        len(states) != 440
        or abs(np.median(states[120:156, 7]) - BALL.grasp.open_width_m) > 0.001
        or not lo <= np.median(states[202:258, 7]) <= hi
    ):
        raise ValueError("unexpected EP8 grasp sequence")
    return states


def _raised_pose(q: np.ndarray, z: float, bounds: np.ndarray) -> np.ndarray:
    """Find a redundant high seed within soft limits; verify the actual flange residual by IK."""
    # Avoid riding the 2 degree boundary at J6. Reserve an extra degree at the high anchors.
    bounds = bounds + np.radians([1.0, -1.0])
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("empty high transit limits")
    p, r = flange_pose(q)
    target = p + [0.0, 0.0, z - tool(q)[2]]

    def error(x: np.ndarray) -> np.ndarray:
        pos, rot = flange_pose(x)
        return np.r_[pos - target, 0.25 * Rotation.from_matrix(rot @ r.T).as_rotvec(), 0.001 * (x - q)]

    seed = least_squares(error, np.clip(q, *bounds.T), bounds=bounds.T).x
    return solve_near(seed, target, r, bounds)[0]


def _stem_gap(rotation: np.ndarray, yaw_deg: float, pad: float) -> float:
    """Distance from the projecting stem to both swept pad prisms, in the TCP frame.

    Stem begins outside the ball. Bound the full closing stroke by its union in Z.
    The radii are the same conservative estimates as the payload envelope.
    """
    yaw = math.radians(yaw_deg)
    axis = rotation.T @ [math.cos(yaw), math.sin(yaw), 0]
    grip = BALL.grasp
    lo = np.array([PALM_END[0] - TOOL_CENTER[0], -pad, grip.bite_command_m / 2 - pad])
    hi = np.array([TIP_EXTENSION, pad, grip.open_width_m / 2 + pad])
    axis[2] = abs(axis[2])
    # Enclose the segment from the first stem sphere through the end cap.
    offsets = np.asarray(grip.payload_envelope.spheres[1:])
    ends = np.outer(np.linalg.norm(offsets[[0, -1], :3], axis=1), axis)
    gap = np.maximum(ends.min(0) - hi, lo - ends.max(0))
    return float(np.linalg.norm(np.maximum(gap, 0)) - offsets[:, 3].max())


def _ball_grasp(q: np.ndarray, target: np.ndarray, reference: np.ndarray, yaw: float,
                bounds: np.ndarray, scene: TrayScene) -> tuple[np.ndarray, float]:
    """Keep reachable EP8 demonstrations unchanged. On fallback close normal to the stem."""
    down = np.array([0., 0., -1.])
    tilt = np.cross(reference[:, 0], down)
    angle = math.acos(np.clip(-reference[2, 0], -1., 1.))
    tilt *= angle / max(np.linalg.norm(tilt), 1e-12)
    stem = np.r_[np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0.]
    fixture = scene.to_geometry(loaded=False)
    reason = "no feasible orientation"
    for scale in (1., .75, .5, .25, 0.):
        r = reference
        if scale < 1:
            x = Rotation.from_rotvec((1 - scale) * tilt).as_matrix() @ reference[:, 0]
            z = np.cross(x, stem)
            z /= np.linalg.norm(z)
            r = np.column_stack([x, np.cross(z, x), z])
        try:
            pick = solve_near(q, *tool_to_flange(target, r), bounds)[0]
        except ValueError as exc:
            reason = str(exc)
            continue
        actual = flange_pose(pick)[1]
        if lowest_tip(pick, BALL.grasp.open_width_m, fixture) < scene.table_z + .003:
            reason = "less than 3 mm table clearance"
            continue
        if _stem_gap(actual, yaw, scene.pad_half_width) <= scene.clearance_m:
            reason = "stem intersects closing pads"
            continue
        return pick, scale
    raise ValueError(f"no safe ball grasp: {reason}")


def _compile(scene: TrayScene, states: np.ndarray, estimate: PartEstimate, limits: np.ndarray,
             start_state: np.ndarray | None = None) -> CodeProgram:
    if estimate.part_id != BALL.part_id or estimate.ambiguous or estimate.yaw_deg is None:
        raise ValueError("ball stem ambiguous: visual disambiguation required")
    # P1 slot order is body, ball. The seated body must have a surveyed occupancy AABB.
    if (
        len(scene.slots) < 2
        or scene.slots[0][0] != SlotStatus.SEATED_VERIFIED
        or scene.slots[1] != (SlotStatus.EMPTY_VERIFIED, None)
    ):
        raise ValueError("require seated body obstacle and verified empty ball slot")
    grip = BALL.grasp
    if scene.held_part != grip.payload_envelope:
        raise ValueError("missing or mismatched ball payload")
    bounds = checked_limits(np.asarray(limits)) + np.radians([2.0, -2.0])
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("empty soft limits")
    q = states[PICK, :7]
    demo = tool(q)
    if abs(estimate.z_m - demo[2]) > 0.005 or abs(scene.table_z + 0.003) > 0.005:
        raise ValueError("ball height outside EP8 tabletop range")
    # Directed stem reference from EP8 f0 (1005,121) -> (950,156) projected on the table.
    yaw = estimate.yaw_deg
    turn = Rotation.from_euler("z", yaw - REFERENCE_YAW_DEG, degrees=True).as_matrix()
    reference = turn @ flange_pose(q)[1]
    target = np.r_[estimate.center_base_xy, estimate.z_m]
    pick, scale = _ball_grasp(q, target, reference, yaw, bounds, scene)
    p, r = flange_pose(pick)
    # C maps the original payload into the new grasp frame. Apply C^-1 to the
    # placement tool rotation so the object (including its stem) lands unchanged.
    correction = r.T @ reference
    slot = scene.slot_target(BALL.slot)
    release_r = scene.tray_rotation @ flange_pose(states[PLACE, :7])[1] @ correction.T
    place_p, _ = tool_to_flange(slot, release_r)
    place_seed = solve_near(states[PLACE, :7], place_p, release_r, bounds)[0]

    opened, bite = grip.open_width_m, grip.bite_command_m
    start = states[0] if start_state is None else np.asarray(start_state, dtype=float)
    if start.shape != (8,) or not np.isfinite(start).all():
        raise ValueError("invalid eight-axis initial state")
    lift = cartesian(pick, p, r, p + [0.0, 0.0, 0.175 - tool(pick)[2]], r, bounds, step=0.003, jaw=bite)
    above = lift[-1, :7]
    via = _raised_pose(states[VIA, :7], 0.19, bounds)
    high = _raised_pose(place_seed, 0.175, bounds)
    descent = cartesian(high, *flange_pose(high), place_p, release_r, bounds, step=0.003, jaw=bite)
    # Reverse the validated vertical paths for approach and retreat. Never replay EP8's secondary press.
    approach = np.vstack((joint_path(start[:7], above, start[7], opened), lift[-2::-1], np.r_[pick, opened]))
    approach[-len(lift) :, 7] = opened
    transfer = np.vstack((joint_path(above, via, bite, bite), joint_path(via, high, bite, bite)))
    retract = np.vstack((descent[-2::-1], np.r_[high, opened]))
    retract[:, 7] = opened
    paths = (
        approach,
        closing(pick, opened, bite),
        lift,
        transfer,
        descent,
        closing(descent[-1, :7], bite, opened),
        retract,
    )
    frames = (0, 168, PICK, 202, 256, PLACE, 312, 320)
    document = {
        "version": 1,
        "task_id": "ball",
        "units": "rad,m",
        "start": start.tolist(),
        "source": {
            "episode": BALL.episode,
            "tilt_scale": scale,
            "stem_yaw_deg": yaw,
            "payload_rotation": correction.tolist(),
            "reference_states_sha256": hashlib.sha256(states.astype("<f8").tobytes()).hexdigest(),
            "estimate_source": estimate.source,
            "observation_id": estimate.observation_id,
            "scene_sha256": scene.fingerprint,
            "layout": "EP8 anchors; regenerated transit; no press",
        },
        "segments": [
            {"phase": phase, "frames": [frames[i], frames[i + 1]], "points": rows.tolist()}
            for i, (phase, rows) in enumerate(zip(PHASES, paths, strict=True))
        ],
    }
    program = check(document, limits)
    scene.validate_program(program, limits)
    return program


def compile_ball_ep8(
    scene: TrayScene, *, dataset: Path = DATASET, limits: np.ndarray = JOINT_LIMITS
) -> CodeProgram:
    """Use the recorded pick on a registered tray. Returns an in-memory v1 program."""
    states = validate_ball_episode(dataset, BALL.episode, limits=limits)
    centre = tool(states[PICK])
    reference = PartEstimate(
        "ball",
        tuple(centre[:2]),
        centre[2],
        REFERENCE_YAW_DEG,
        (REFERENCE_YAW_DEG,),
        False,
        "ep8-f184",
        "EP8",
    )
    return _compile(scene, states, reference, limits)


def plan_ball_pick_place(
    estimate: PartEstimate, scene: TrayScene, *, dataset: Path = DATASET, limits: np.ndarray = JOINT_LIMITS,
    start_state: np.ndarray | None = None,
) -> CodeProgram:
    """Use a visually resolved base-frame ball centre and directed stem angle."""
    return _compile(scene, validate_ball_episode(dataset, BALL.episode, limits=limits), estimate, limits, start_state)


@dataclass(frozen=True)
class BallCandidate:
    center_px: tuple[int, int]
    radius_px: float
    circularity: float
    # Image-space degrees, +u towards +v. Never pass directly as base-frame yaw.
    stem_hypotheses_deg: tuple[float, ...]
    ambiguous: bool


def detect_ball_candidates(
    image: np.ndarray, exclude_mask: np.ndarray, *, radius_range_px: tuple[float, float] | None = None
) -> list[BallCandidate]:
    """Find dark circular cores in a white tabletop ROI. True mask excludes tray, edges and fixtures."""
    if image.dtype != np.uint8 or image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
        raise ValueError("expected grayscale or BGR frame")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if exclude_mask.shape != gray.shape:
        raise ValueError("exclusion mask does not match frame")
    lo, hi = radius_range_px or (0.014 * gray.shape[1], 0.03 * gray.shape[1])
    if not 0 < lo < hi or not math.isfinite(hi):
        raise ValueError("invalid ball radius range")
    excluded = exclude_mask.astype(bool)
    foreground = ((gray < 100) & ~excluded).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground)
    candidates = []
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area < 0.8 * math.pi * lo**2:
            continue
        component = np.pad((labels[y : y + h, x : x + w] == label).astype(np.uint8), 1)
        distance = cv2.distanceTransform(component, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        _, radius, _, (u, v) = cv2.minMaxLoc(distance)
        if not lo <= radius <= hi:
            continue
        contour = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * math.pi * cv2.contourArea(contour) / perimeter**2
        yy, xx = np.nonzero(component)
        delta = np.column_stack((xx - u, yy - v)) / radius
        extent = np.linalg.norm(delta, axis=1)
        outer = delta[extent > 1.25]
        # Only a single narrow appendage with a credible length can resolve the directed stem.
        hypotheses = ()
        ambiguous = True
        if len(outer) > 0.12 * radius**2:
            axis = outer.mean(axis=0)
            norm = np.linalg.norm(axis)
            if norm > 0.5:
                axis /= norm
                angle = math.degrees(math.atan2(axis[1], axis[0]))
                hypotheses = (angle,)
                transverse = outer @ [-axis[1], axis[0]]
                ambiguous = not (
                    1.65 <= extent.max() <= 2.9
                    and (outer @ axis).min() > 0.95
                    and 0.35 <= np.ptp(transverse) <= 1.12
                    and 0.42 < circularity < 0.92
                )
        clipped = x == 0 or y == 0 or x + w == gray.shape[1] or y + h == gray.shape[0]
        if not clipped:
            clipped = np.any(
                excluded[y - 1 : y + h + 1, x - 1 : x + w + 1]
                & (cv2.dilate(component, np.ones((3, 3), np.uint8)) > 0)
            )
        candidates.append(
            BallCandidate(
                (int(x + u - 1), int(y + v - 1)), radius, circularity, hypotheses, bool(ambiguous or clipped)
            )
        )
    return candidates


def verify_ball_grip(
    width_m: float,
    lifted_width_m: float,
    *,
    wrist_held: bool,
    source_clear: bool,
    stem_drift_deg: float | None,
) -> bool:
    """Compare before/after lift in the same tool frame. Reject missing or conflicting evidence."""
    grip = BALL.grasp
    lo, hi = grip.observed_width_range_m
    return bool(
        wrist_held is True
        and source_clear is True
        and stem_drift_deg is not None
        and lo <= width_m <= hi
        and lo <= lifted_width_m <= hi
        and abs(width_m - lifted_width_m) <= grip.max_width_drift_m
        and math.isfinite(stem_drift_deg)
        and abs(stem_drift_deg) <= 5.0
    )


def assess_ball_seating(
    *,
    stage_verified: bool,
    released: bool = False,
    in_recess: bool = False,
    stem_aligned: bool = False,
    stable_after_retract: bool = False,
    height_supported: bool = False,
    independently_confirmed: bool = False,
) -> SeatingLevel | None:
    """in_recess requires a localized outline. L3 needs independent depth or on-site confirmation."""
    if stage_verified is not True:
        return None
    if released is not True or in_recess is not True:
        return SeatingLevel.L0_STAGE_VERIFIED
    if stem_aligned is not True or stable_after_retract is not True or height_supported is not True:
        return SeatingLevel.L1_PLACED
    if independently_confirmed is not True:
        return SeatingLevel.L2_SEATING_LIKELY
    return SeatingLevel.L3_SEATED_VERIFIED
