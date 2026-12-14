"""Immutable tray snapshots and per-observation motion certificates. SI units throughout."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from enum import StrEnum

import numpy as np
from adapt_code_policy import TOOL_CENTER, flange_pose
from inference_platform.code_policy import PHASES, CodeProgram, retime
from live_registration import (
    TRAY_TOP_Z_M,
    TransitClearance,
    TrayRegistration as RegistrationBundle,
    check_high_transit,
    transform_tray_obstacles,
)
from residual_model import MDH_LENGTHS, Budget, Geometry, PayloadEnvelope, fingertip_offsets, validate_candidate, vector
from seating import lowest_tip
from part_spec import PART_SPECS, TOP_RIM_XY_M, VERTICAL_BODY, SlotSpec
from scipy.spatial.transform import Rotation


class PreflightError(ValueError):
    """All independent stage failures. No candidate program is released on failure."""

    def __init__(self, task: str, failures: dict[str, str], margins: dict[str, dict[str, float]]):
        self.failures = failures
        self.margins = margins
        detail = "; ".join(f"{phase}: {reason}" for phase, reason in failures.items())
        super().__init__(f"{task} preflight rejected: {detail}")


class SlotStatus(StrEnum):
    UNKNOWN = "UNKNOWN"
    EMPTY_VERIFIED = "EMPTY_VERIFIED"
    RESERVED = "RESERVED"
    HELD_ABOVE = "HELD_ABOVE"
    PLACED_UNVERIFIED = "PLACED_UNVERIFIED"
    SEATED_VERIFIED = "SEATED_VERIFIED"
    BLOCKED = "BLOCKED"


def check_payload_high_transit(
    planned: np.ndarray,
    geometry: Geometry,
    *,
    measured: np.ndarray | None = None,
) -> TransitClearance:
    """Check supplied N×8 states, using actual jaw widths for feedback samples."""
    payload = PayloadEnvelope(geometry.payload_spheres) if geometry.payload_spheres else None

    def heights(states: np.ndarray) -> np.ndarray:
        rows = np.asarray(states, dtype=float)
        if (
            rows.ndim != 2
            or rows.shape[1] != 8
            or not len(rows)
            or not np.isfinite(rows).all()
            or np.any((rows[:, 7] < 0) | (rows[:, 7] > 0.070))
        ):
            raise ValueError("invalid high transit states")
        z = np.array([lowest_tip(row, row[7], geometry) for row in rows])
        if payload:
            z = np.minimum(z, [payload.lowest_z(row[:7]) for row in rows])
        return z

    top = max([TRAY_TOP_Z_M, *(vector(hi, 3)[2] for _, hi in geometry.boxes)])
    return check_high_transit(
        heights(planned),
        obstacle_top_z_m=top,
        measured_tip_z_m=None if measured is None else heights(measured),
    )


def _supported_lift(path: np.ndarray, geometry: Geometry) -> np.ndarray | None:
    """Prove lift-off against the table only. Bound deviation from each joint chord by M/8."""
    spheres = np.asarray(geometry.payload_spheres).reshape(-1, 4)
    pads = fingertip_offsets(path[:, 7].max(), geometry.pad_half_width)
    local = TOOL_CENTER + np.vstack((pads, spheres[:, :3]))
    radii = np.r_[np.zeros(len(pads)), spheres[:, 3]]
    z = np.array([p[2] + local @ r[2] - radii - geometry.table_z
                  for p, r in (flange_pose(row[:7]) for row in path)])
    if z[0].min() > .004:
        return None
    if z[0].min() < -.001 or z[-1].min() <= geometry.clearance_m:
        raise ValueError("invalid table support or incomplete lift-off")
    # For linear q interpolation each link's second derivative is bounded by
    # its length times the squared sum of upstream angular increments.
    sweep = np.abs(np.diff(path[:, :7], axis=0)).sum(axis=1)
    error = (MDH_LENGTHS.sum() + np.linalg.norm(local, axis=1).max()) * sweep**2 / 8
    lower = np.minimum(z[1:], z[:-1]) - error[:, None]
    peak = np.maximum.accumulate(z[:-1], axis=0)
    if np.any(peak - lower + error[:, None] > .0005):
        raise ValueError("downward dip during supported lift")
    # Restore ordinary clearance as soon as the load has left the support.
    return lower.min(axis=1) - np.where(z[:-1].min(axis=1) < .004, -.001, geometry.clearance_m)


@dataclass(frozen=True)
class TrayScene:
    """All fixture inputs are nominal base-frame AABBs. Transform exactly once per snapshot.

    Each slot pairs a status with a conservative occupancy box (including protrusions).
    The payload describes the grasp for loaded phases only.
    """

    registration: RegistrationBundle
    table_z: float
    walls: tuple
    partitions: tuple = ()
    slots: tuple = ()
    held_part: PayloadEnvelope | None = None
    revision: int = 0
    link_radius: float = 0.035
    pad_half_width: float = 0.005
    clearance_m: float = 0.001
    near_contact: bool = False

    def __post_init__(self) -> None:
        reg = self.registration
        if (
            not reg.accepted
            or reg.live_camera is None
            or not reg.observation_id
            or not reg.calibration_sha256
            or any(x is None or not 0 <= x <= 2.0 for x in (reg.camera_rms_px, reg.box_rms_mm))
        ):
            raise ValueError(f"tray registration rejected: {reg.reason}")
        if type(self.revision) is not int or self.revision < 0 or not math.isfinite(self.table_z):
            raise ValueError("invalid tray revision or table height")
        if len(self.walls) != 4:
            raise ValueError("four surveyed tray walls required")

        def box(bounds: tuple) -> tuple:
            lo, hi = (vector(v, 3) for v in bounds)
            if np.any(lo >= hi):
                raise ValueError("empty tray obstacle")
            return tuple(lo.tolist()), tuple(hi.tolist())

        object.__setattr__(self, "walls", tuple(map(box, self.walls)))
        object.__setattr__(self, "partitions", tuple(map(box, self.partitions)))
        slots = []
        for status, bounds in self.slots:
            status = SlotStatus(status)
            if bounds is None and status not in (
                SlotStatus.EMPTY_VERIFIED,
                SlotStatus.RESERVED,
                SlotStatus.HELD_ABOVE,
            ):
                raise ValueError("missing conservative slot occupancy")
            slots.append((status, None if bounds is None else box(bounds)))
        object.__setattr__(self, "slots", tuple(slots))

    def bump_revision(self, **changes: object) -> TrayScene:
        return replace(self, revision=self.revision + 1, **changes)

    @property
    def fingerprint(self) -> str:
        data = json.dumps(asdict(self), sort_keys=True, allow_nan=False, default=lambda a: a.tolist())
        return hashlib.sha256(data.encode()).hexdigest()

    @property
    def tray_rotation(self) -> np.ndarray:
        return Rotation.from_euler("z", self.registration.offset.dyaw_deg, degrees=True).as_matrix()

    def registered_xy(self, reference_xy: np.ndarray) -> np.ndarray:
        offset = self.registration.offset
        pivot = np.asarray(offset.pivot_xy_m)
        return pivot + [offset.dx_m, offset.dy_m] + self.tray_rotation[:2, :2] @ (reference_xy - pivot)

    def slot_target(self, slot: SlotSpec) -> np.ndarray:
        reference = np.add(TOP_RIM_XY_M, slot.tray_offset_xy_m)
        return np.r_[self.registered_xy(reference), slot.slot_z_m]

    def to_geometry(self, *, loaded: bool = True) -> Geometry:
        occupied = [box for _, box in self.slots if box is not None]
        boxes = transform_tray_obstacles(self.registration, self.walls, (*self.partitions, *occupied))
        spheres = self.held_part.spheres if loaded and self.held_part else ()
        return Geometry(
            self.table_z,
            tuple(boxes),
            self.link_radius,
            self.pad_half_width,
            self.clearance_m,
            self.near_contact,
            spheres,
        )

    def program_geometry(self, program: CodeProgram, *, loaded: bool) -> Geometry:
        """Reconstruct the same grasp-relative load during preflight and re-certification."""
        geometry = self.to_geometry(loaded=loaded)
        if not loaded:
            return geometry
        if program.task_id == "body" and program.source.get("vertical_body"):
            if self.held_part != PART_SPECS["body"].grasp.payload_envelope:
                raise ValueError("registered body requires reference payload")
            return replace(geometry, payload_spheres=VERTICAL_BODY.spheres)
        if program.task_id == "ball" and "payload_rotation" in program.source:
            if self.held_part != PART_SPECS["ball"].grasp.payload_envelope:
                raise ValueError("missing or mismatched ball payload")
            rot = np.asarray(program.source["payload_rotation"], dtype=float)
            if (rot.shape != (3, 3) or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-7)
                    or not np.isclose(np.linalg.det(rot), 1)):
                raise ValueError("invalid payload rotation")
            spheres = np.array(geometry.payload_spheres)
            spheres[:, :3] = spheres[:, :3] @ rot.T
            return replace(geometry, payload_spheres=tuple(map(tuple, spheres)))
        return geometry

    def validate_program(self, program: CodeProgram, limits: np.ndarray) -> dict[str, dict[str, float]]:
        """Offline only. Check all seven stages from their nominal entries, including after a failure."""
        if program.source.get("scene_sha256") != self.fingerprint:
            raise ValueError("program requires its original scene")
        grip = PART_SPECS[program.task_id].grasp
        failures = {}
        margins = {}
        anchor = program.start
        for segment in program.segments:
            phase = segment.phase
            measured = anchor.copy()
            if phase in ("lift", "transfer", "place", "release"):
                measured[7] = grip.observed_width_range_m[1]
            try:
                retime(segment, anchor, measured, limits, lambda: None)
                result = self.validate_stage(program, phase, measured, limits)
                if program.task_id == "ball" and phase == "transfer" and result["joint_rad"] < math.radians(3):
                    raise ValueError("ball transfer joint margin below 3 degrees")
                margins[phase] = result
            except ValueError as exc:
                failures[phase] = str(exc)
            anchor = segment.points[-1]
        if failures:
            raise PreflightError(program.task_id, failures, margins)
        return margins

    def validate_stage(
        self, program: CodeProgram, phase: str, measured: np.ndarray, limits: np.ndarray
    ) -> dict[str, float]:
        """Preflight and execution share the same swept checks, including the measured entry."""
        i = PHASES.index(phase)
        anchor = program.segments[i - 1].points[-1] if i else program.start
        rows = program.segments[i].points.copy()
        start = vector(measured, 8)
        if np.max(abs(start[:7] - anchor[:7])) > math.radians(2) or not 0 <= start[7] <= 0.070:
            raise ValueError("invalid stage entry")
        if phase == "release":  # The server opens at the measured joints.
            anchor = np.r_[start[:7], anchor[7]]
            rows[:, :7] = start[:7]
        loaded = phase in ("lift", "transfer", "place")
        geometry = self.program_geometry(program, loaded=loaded)
        if loaded and self.held_part is None and np.any(rows[:, :7] != start[:7]):
            raise ValueError("missing held payload for loaded motion")
        budget = Budget(anchor, start, phase, margin_rad=math.radians(2))
        margins: dict[str, float] = {}
        path = np.vstack((start, rows))
        # Include the distal pads and load overhang even when the TCP misses a wall.
        # Use the widest jaw throughout so opening in place isn't lateral transit.
        pads = fingertip_offsets(path[:, 7].max(), geometry.pad_half_width)
        spheres = np.asarray(geometry.payload_spheres).reshape(-1, 4)
        local = TOOL_CENTER + np.vstack((np.zeros(3), pads, spheres[:, :3]))
        radius = np.r_[np.zeros(1 + len(pads)), spheres[:, 3]][:, None]
        xy = np.array([p[:2] + local @ r[:2].T for p, r in (flange_pose(row[:7]) for row in path)])
        lateral = np.any(abs(np.diff(xy, axis=0)) > 1e-9, axis=(1, 2))
        if phase != "transfer":
            lo = (xy - radius).min(axis=1)
            hi = (xy + radius).max(axis=1)
            crossing = np.zeros(len(rows), dtype=bool)
            for low, high in geometry.boxes:
                crossing |= np.all(
                    (np.maximum(hi[1:], hi[:-1]) >= low[:2]) & (np.minimum(lo[1:], lo[:-1]) <= high[:2]),
                    axis=1,
                )
            lateral &= crossing
            if phase in ("place", "retract"):
                # A vertical column must remain within one 3 mm footprint. Do not
                # allow many small steps to accumulate into an unguarded traverse.
                tcp = xy[:, 0]
                step_xy = np.linalg.norm(np.diff(xy, axis=0), axis=2).max(axis=1)
                if np.linalg.norm(np.ptp(tcp, axis=0)) <= .003:
                    lateral &= step_xy > .003
        if lateral.any():
            indices = np.flatnonzero(lateral)
            samples = path[np.union1d(indices, indices + 1)]
            transit = check_payload_high_transit(samples, geometry)
            if not transit.accepted:
                raise ValueError("insufficient planned high transit height")
            margins["planned_high_m"] = transit.planned_margin_m
            if lateral[-1]:
                margins["end_high_floor_m"] = transit.required_measured_z_m
            geometry = replace(geometry, transit_floor_m=transit.required_measured_z_m + 0.015)
        support = _supported_lift(path, geometry) if phase == "lift" and len(spheres) and np.any(np.diff(path[:, :7], axis=0)) else None
        validate_candidate(rows, rows, limits, geometry, budget, min_margins=margins,
                           transit_edges=lateral, support_margins=support)
        return margins

    def certify(
        self,
        program: CodeProgram,
        phase: str,
        measured: np.ndarray,
        limits: np.ndarray,
        *,
        run_id: str,
        observation_id: str,
        part_id: str = "body",
    ) -> SafetyCertificate:
        if not (run_id and observation_id and part_id):
            raise ValueError("missing motion identity")
        if program.task_id != part_id:
            raise ValueError("program task_id does not match part")
        if (part_id == "ball" or program.source.get("vertical_body")) and program.source.get("scene_sha256") != self.fingerprint:
            raise ValueError("program requires its original certified scene")
        margins = self.validate_stage(program, phase, measured, limits)
        return SafetyCertificate(
            program.digest,
            part_id,
            self.revision,
            self.registration.calibration_sha256,
            tuple(measured),
            tuple(margins.items()),
            phase,
            run_id,
            observation_id,
            self.fingerprint,
        )


@dataclass(frozen=True)
class SafetyCertificate:
    program_sha256: str
    part_id: str
    scene_revision: int
    calibration_sha256: str
    start_state: tuple[float, ...]
    min_margins: tuple[tuple[str, float], ...]
    phase: str
    run_id: str
    observation_id: str
    scene_sha256: str

    def assert_valid(
        self,
        scene: TrayScene,
        *,
        program_sha256: str,
        part_id: str,
        phase: str,
        run_id: str,
        observation_id: str,
        start_state: np.ndarray,
    ) -> None:
        if (
            (program_sha256, part_id, phase, run_id, observation_id)
            != (self.program_sha256, self.part_id, self.phase, self.run_id, self.observation_id)
            or scene.revision != self.scene_revision
            or scene.registration.calibration_sha256 != self.calibration_sha256
            or scene.fingerprint != self.scene_sha256
            or not np.array_equal(vector(start_state, 8), self.start_state)
        ):
            raise ValueError("stale safety certificate")
        margins = dict(self.min_margins)
        if (
            not all(math.isfinite(x) and x >= 0 for x in margins.values())
            or margins.get("clearance_m", 0) <= 0
            or margins.get("joint_rad", 0) < math.radians(2)
        ):
            raise ValueError("invalid safety margins")
