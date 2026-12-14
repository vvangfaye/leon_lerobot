"""Offline, directed stem picks. Never replay the recorded squeeze, extra press or retreat."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from adapt_code_policy import flange_pose, jacobian, solve_near, tool_to_flange, warp_pose
from inference_platform.code_policy import (
    JOINT_LIMITS,
    PHASES,
    CodeProgram,
    checked_limits,
    retime,
    validate_path,
)
from part_spec import KIT_PART_SPECS, PartEstimate, SeatingLevel
from plan_pick_place import cartesian, closing, joint_path
from prepare_demos import DATASETS, ROOT, episode_metadata
from residual_model import tool, vector
from scipy.spatial.transform import Rotation
from stage_program import check
from tray_scene import SlotStatus, TrayScene

from skills.ball import _raised_pose


@dataclass(frozen=True)
class _Recipe:
    length: int
    pick: int
    via: int
    place: int
    yaw_deg: float
    pick_z: float
    release_width: float
    lift_z: float = 0.175
    bridge_raise_rad: float = 0.0


# Directed from socket to working end, projected from f0 head pixels. Reference
# positions use stable closure, then a reconstructed Z and stationary closure.
_RECIPES = {
    "flat": _Recipe(372, 182, 207, 255, 84.17, 0.021, 0.021),
    "fork": _Recipe(495, 148, 174, 290, -79.93, 0.018, 0.021, 0.155, 0.27),
    "bullet": _Recipe(335, 155, 181, 254, 45.26, 0.018, 0.026),
}


def validate_stem_episode(
    part_id: str,
    dataset: Path | None = None,
    episode: int | None = None,
    *,
    limits: np.ndarray = JOINT_LIMITS,
) -> np.ndarray:
    if part_id not in _RECIPES:
        raise ValueError("unsupported stem part")
    spec = KIT_PART_SPECS[part_id]
    episode = spec.episode if episode is None else episode
    path = ROOT / DATASETS[part_id] if dataset is None else Path(dataset)
    length = None
    if path.is_dir():
        info = json.loads((path / "meta/info.json").read_text())
        if info["fps"] != 30 or info["features"]["observation.state"]["names"] != [
            *[f"joint{i}.pos" for i in range(1, 8)],
            "gripper.pos",
        ]:
            raise ValueError("unexpected joint convention")
        meta = episode_metadata(path, episode)
        length = meta["length"]
        path = path / info["data_path"].format(
            chunk_index=meta["data/chunk_index"], file_index=meta["data/file_index"]
        )
    data = pq.read_table(
        path, columns=["frame_index", "observation.state"], filters=[("episode_index", "=", episode)]
    ).sort_by("frame_index")
    states = np.asarray(data["observation.state"].to_pylist(), dtype=float)
    if (
        len(states) < 2
        or states.shape != (len(states), 8)
        or not np.isfinite(states).all()
        or data["frame_index"].to_pylist() != list(range(length or len(states)))
    ):
        raise ValueError("incomplete episode")
    bounds = checked_limits(np.asarray(limits))
    margins = np.degrees(np.minimum(states[:, :7] - bounds[:, 0], bounds[:, 1] - states[:, :7]))
    frame, axis = np.unravel_index(margins.argmin(), margins.shape)
    if margins[frame, axis] < 2:
        raise ValueError(
            f"{part_id} EP{episode} f{frame} J{axis + 1} margin {margins[frame, axis]:.3f} deg below 2"
        )
    validate_path(states[0], states[1:], bounds)
    if episode == spec.episode:
        recipe = _RECIPES[part_id]
        lo, hi = spec.grasp.observed_width_range_m
        widths = states[recipe.pick : recipe.place + 1, 7]
        if len(states) != recipe.length or np.any((widths < lo) | (widths > hi)):
            raise ValueError("reference grasp sequence mismatch")
    return states


def _vertical_descent(
    high: np.ndarray, target: np.ndarray, rotation: np.ndarray, bounds: np.ndarray, jaw: float
) -> np.ndarray:
    """Converge each Cartesian sample to the same XY and orientation as the high anchor."""
    p, r = flange_pose(high)
    if np.linalg.norm(p[:2] - target[:2]) > 0.0003 or np.linalg.norm(r - rotation) > 0.003:
        raise ValueError("high anchor drift")
    end = p.copy()
    end[2] = target[2]
    rows = cartesian(high, p, r, end, r, bounds, step=0.003, jaw=jaw)
    for row, z in zip(rows, np.linspace(p[2], end[2], len(rows) + 1)[1:], strict=True):
        q = row[:7]
        for _ in range(5):
            actual, rot = flange_pose(q)
            error = np.r_[np.r_[p[:2], z] - actual, Rotation.from_matrix(r @ rot.T).as_rotvec()]
            if np.linalg.norm(error) < 1e-11:
                break
            q += np.linalg.lstsq(jacobian(q), error, rcond=None)[0]
        else:
            raise ValueError("vertical IK residual")
    return rows


def _compile(
    part_id: str,
    scene: TrayScene,
    states: np.ndarray,
    estimate: PartEstimate,
    limits: np.ndarray,
    posture: str,
) -> CodeProgram:
    spec, recipe = KIT_PART_SPECS[part_id], _RECIPES[part_id]
    grip = spec.grasp
    if posture != "side":
        raise ValueError("unsupported upright or unknown posture")
    if estimate.part_id != part_id or estimate.ambiguous or estimate.yaw_deg is None:
        raise ValueError("socket/working end ambiguous: require visual disambiguation")
    turn = (estimate.yaw_deg - recipe.yaw_deg + 180) % 360 - 180
    if abs(turn) > 30:
        raise ValueError("reversed or unsupported directed orientation")
    if abs(estimate.z_m - recipe.pick_z) > 0.003 or abs(scene.table_z + 0.003) > 0.003:
        raise ValueError("unsupported tabletop height")
    index = tuple(KIT_PART_SPECS).index(part_id)
    if (
        len(scene.slots) <= index
        or scene.slots[index] != (SlotStatus.EMPTY_VERIFIED, None)
        or any(status != SlotStatus.SEATED_VERIFIED for status, _ in scene.slots[:index])
    ):
        raise ValueError("require prior occupied slots and verified empty target")
    if scene.held_part != grip.payload_envelope or scene.clearance_m < 0.001:
        raise ValueError("require matching payload and 1 mm clearance")
    bounds = checked_limits(np.asarray(limits)) + np.radians([2.0, -2.0])
    pick_ref = states[recipe.pick, :7]
    centre = tool(pick_ref)
    p, r = warp_pose(
        *flange_pose(pick_ref),
        centre[:2],
        np.asarray(estimate.center_base_xy) - centre[:2],
        math.radians(turn),
        1.0,
    )
    p[2] += estimate.z_m - centre[2]
    pick = solve_near(pick_ref, p, r, bounds)[0]
    offset = scene.registration.offset
    rot = Rotation.from_euler("z", offset.dyaw_deg, degrees=True).as_matrix()
    xy = np.asarray(offset.pivot_xy_m) + [offset.dx_m, offset.dy_m] + rot[:2, :2] @ spec.slot.tray_offset_xy_m
    place_ref = states[recipe.place, :7]
    target, release_rot = tool_to_flange(np.r_[xy, spec.slot.slot_z_m], rot @ flange_pose(place_ref)[1])
    place = solve_near(place_ref, target, release_rot, bounds)[0]
    opened, bite = grip.open_width_m, grip.bite_command_m
    start = states[0]
    above = _raised_pose(pick, recipe.lift_z, bounds)
    via = _raised_pose(states[recipe.via, :7], 0.190, bounds)
    high = _raised_pose(place, 0.175, bounds)
    down = _vertical_descent(above, *flange_pose(pick), bounds, opened)
    approach = np.vstack((joint_path(start[:7], above, start[7], opened), down))
    lift = np.vstack((down[-2::-1], np.r_[above, bite]))
    lift[:, 7] = bite
    bridge = joint_path(above, via, bite, bite)
    if recipe.bridge_raise_rad:
        # A redundant branch change sags during naive joint interpolation.
        mid = bridge[len(bridge) // 2, :7].copy()
        mid[1] -= recipe.bridge_raise_rad
        bridge = np.vstack((joint_path(above, mid, bite, bite), joint_path(mid, via, bite, bite)))
    transfer = np.vstack((bridge, joint_path(via, high, bite, bite)))
    descent = _vertical_descent(high, target, release_rot, bounds, bite)
    retract = np.vstack((descent[-2::-1], np.r_[high, recipe.release_width]))
    retract[:, 7] = recipe.release_width
    paths = (
        approach,
        closing(down[-1, :7], opened, bite),
        lift,
        transfer,
        descent,
        closing(descent[-1, :7], bite, recipe.release_width),
        retract,
    )
    paths[1][-1, 7] = bite
    paths[5][-1, 7] = recipe.release_width
    frames = (
        0,
        recipe.pick - 14,
        recipe.pick,
        recipe.via - 8,
        recipe.via + 8,
        recipe.place,
        recipe.place + 14,
        recipe.place + 14,
    )
    doc = {
        "version": 1,
        "task_id": part_id,
        "units": "rad,m",
        "start": start.tolist(),
        "source": {
            "episode": spec.episode,
            "scene_sha256": scene.fingerprint,
            "observation_id": estimate.observation_id,
            "reference_states_sha256": hashlib.sha256(states.astype("<f8").tobytes()).hexdigest(),
            "layout": "reconstructed vertical pick/placement; no contact search",
        },
        "segments": [
            {"phase": phase, "frames": [frames[i], frames[i + 1]], "points": rows.tolist()}
            for i, (phase, rows) in enumerate(zip(PHASES, paths, strict=True))
        ],
    }
    program = check(doc, limits)
    anchor = program.start
    for segment in program.segments:
        measured = anchor.copy()
        if segment.phase in ("lift", "transfer", "place", "release"):
            measured[7] = grip.observed_width_range_m[1]
        retime(segment, anchor, measured, limits, lambda: None)
        margins = scene.validate_stage(program, segment.phase, measured, limits)
        if segment.phase == "transfer" and margins["joint_rad"] < math.radians(3):
            raise ValueError("transfer joint margin below 3 degrees")
        anchor = segment.points[-1]
    return program


def compile_stem_part(
    part_id: str, scene: TrayScene, *, dataset: Path | None = None, limits: np.ndarray = JOINT_LIMITS
) -> CodeProgram:
    states = validate_stem_episode(part_id, dataset, limits=limits)
    recipe = _RECIPES[part_id]
    estimate = PartEstimate(
        part_id,
        tuple(tool(states[recipe.pick])[:2]),
        recipe.pick_z,
        recipe.yaw_deg,
        (recipe.yaw_deg,),
        False,
        f"ep{KIT_PART_SPECS[part_id].episode}",
        "recorded side pose",
    )
    return _compile(part_id, scene, states, estimate, limits, "side")


def plan_stem_pick_place(
    part_id: str,
    estimate: PartEstimate,
    scene: TrayScene,
    *,
    posture: str,
    dataset: Path | None = None,
    limits: np.ndarray = JOINT_LIMITS,
) -> CodeProgram:
    """Estimate denotes the grasp TCP, with directed socket-to-end yaw in base XY."""
    return _compile(
        part_id, scene, validate_stem_episode(part_id, dataset, limits=limits), estimate, limits, posture
    )


def verify_stem_grip(
    part_id: str,
    width_m: float,
    lifted_width_m: float,
    *,
    wrist_held: bool,
    source_clear: bool,
    drift_deg: float,
    timed_out: bool = False,
) -> bool:
    if part_id not in _RECIPES:
        return False
    grip = KIT_PART_SPECS[part_id].grasp
    lo, hi = grip.observed_width_range_m
    return bool(
        timed_out is False
        and wrist_held is True
        and source_clear is True
        and lo <= width_m <= hi
        and lo <= lifted_width_m <= hi
        and abs(width_m - lifted_width_m) <= grip.max_width_drift_m
        and abs(drift_deg) <= 5.0
    )


@dataclass(frozen=True)
class StemDecision:
    observation_id: str
    reason: str
    allow_release: bool = False
    level: SeatingLevel | None = None
    lateral_drift_m: float = 0.0


def assess_stem_seating(
    part_id: str,
    observation_id: str,
    *,
    stage_verified: bool,
    released: bool,
    grip_verified: bool,
    supported: bool,
    aligned: bool,
    lateral_drift_m: float,
    single_tine: bool = False,
    timed_out: bool = False,
    retract_failed: bool = False,
    stable_after_retract: bool = False,
    height_verified: bool = False,
    independently_confirmed: bool = False,
) -> StemDecision:
    """Preserve observation identity on every stop. Only the pre-release boundary can authorize opening."""
    if part_id not in _RECIPES or not observation_id:
        raise ValueError("missing stem identity")
    stop = StemDecision(observation_id, "unverified", lateral_drift_m=lateral_drift_m)
    if timed_out is not False:
        return replace(stop, reason="timeout")
    if retract_failed is not False:
        return replace(stop, reason="retract_failed")
    if single_tine is not False:
        return replace(stop, reason="single_tine_blocked")
    if not abs(lateral_drift_m) <= 0.002:
        return replace(stop, reason="pose_drift")
    if stage_verified is not True or grip_verified is not True or type(released) is not bool:
        return stop
    if supported is not True or aligned is not True:
        return replace(stop, reason="need_support", level=SeatingLevel.L0_STAGE_VERIFIED)
    if not released:
        return replace(stop, reason="supported", allow_release=True, level=SeatingLevel.L0_STAGE_VERIFIED)
    level = SeatingLevel.L1_PLACED
    if stable_after_retract is True and height_verified is True:
        level = (
            SeatingLevel.L3_SEATED_VERIFIED
            if independently_confirmed is True
            else SeatingLevel.L2_SEATING_LIKELY
        )
    return replace(stop, reason="released", level=level)


@dataclass(frozen=True)
class ContactBudgetLedger:
    """One durable journal per assembly. Charge commanded travel before a step, even on lost receipts."""

    path: Path
    part_id: str
    slot_id: str
    anchor: tuple[float, float, float]
    max_travel_m: float

    def __post_init__(self) -> None:
        if (
            self.part_id not in _RECIPES
            or self.slot_id != KIT_PART_SPECS[self.part_id].slot.slot_id
            or not 0 < self.max_travel_m < math.inf
        ):
            raise ValueError("invalid contact budget")
        object.__setattr__(self, "anchor", tuple(vector(self.anchor, 3).tolist()))
        self._access(0.0)

    def _access(self, step: float) -> float:
        identity = [self.part_id, self.slot_id, list(self.anchor), self.max_travel_m]
        with self.path.open("a+") as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            file.seek(0)
            lines = file.readlines()
            if not lines:
                file.write(json.dumps(identity) + "\n")
            elif json.loads(lines[0]) != identity:
                raise ValueError("contact anchor or budget mismatch")
            charges = [float(line) for line in lines[1:]]
            if any(not 0 < x < math.inf for x in charges) or math.fsum([*charges, step]) > self.max_travel_m:
                raise ValueError("contact budget exhausted")
            if step:
                file.write(f"{step!r}\n")
            file.flush()
            os.fsync(file.fileno())
            return self.max_travel_m - math.fsum([*charges, step])

    def reserve(self, travel_m: float) -> float:
        if not 0 < travel_m < math.inf:
            raise ValueError("invalid contact step")
        return self._access(float(travel_m))

    @property
    def remaining_m(self) -> float:
        return self._access(0.0)
