"""Evidence at a phase boundary; lengths in metres, angles in radians."""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation

from adapt_code_policy import flange_pose, solve_near
from residual_model import Budget, Geometry, ResidualEstimate, fingertip_offsets, tcp_jacobian, tool, validate_candidate, vector

WINDOWS = {"handle_held": (.036, .046), "press_pad": (.017, .023)}


@dataclass(frozen=True)
class Observation:
    state: np.ndarray
    run_id: str
    digest: str
    observation_id: str
    stamp: float
    verified: bool = True


@dataclass(frozen=True)
class VisualCue:
    observation_id: str
    supported: bool = False
    in_target: bool = False
    object_moved: bool | None = None
    lateral_m: float = 0.
    yaw_rad: float = 0.


@dataclass(frozen=True)
class ContactAssessment:
    status: str
    travel_m: float | None
    reason: str
    object_insertion_m: float | None = None  # TCP travel alone never measures object insertion.


def grip_ok(width: float, mode: str) -> bool:
    if mode not in WINDOWS:
        raise ValueError("unknown gripper mode")
    lo, hi = WINDOWS[mode]
    return lo <= width <= hi


def classify_progress(before_obs: Observation, after_obs: Observation, nominal_target: np.ndarray,
                      free_estimate: ResidualEstimate, gripper_mode: str,
                      visual_cue: VisualCue | None = None) -> ContactAssessment:
    a, b = before_obs, after_obs
    if (not a.verified or not b.verified or not a.run_id or not a.digest or not a.observation_id
            or not b.observation_id or a.run_id != b.run_id or a.digest != b.digest
            or a.observation_id == b.observation_id or not np.isfinite([a.stamp,b.stamp]).all() or b.stamp <= a.stamp):
        return ContactAssessment("unverified_timeout", None, "missing or stale stage evidence")
    q0, q1, goal = vector(a.state,8), vector(b.state,8), vector(nominal_target,8)
    travel = float(tool(q0)[2] - tool(q1)[2])
    if not grip_ok(q0[7],gripper_mode) or not grip_ok(q1[7],gripper_mode) or abs(q1[7]-q0[7]) > .003:
        return ContactAssessment("grip_lost",travel,"jaw left the verified grasp/pad window")
    sideways = np.linalg.norm((tool(q1)-tool(goal))[:2])
    turn = Rotation.from_matrix(flange_pose(q1[:7])[1] @ flange_pose(goal[:7])[1].T).magnitude()
    if visual_cue and (visual_cue.observation_id != b.observation_id
                       or not np.isfinite([visual_cue.lateral_m,visual_cue.yaw_rad]).all()):
        return ContactAssessment("unverified_timeout",travel,"visual evidence is not bound to this observation")
    if sideways > .004 or turn > math.radians(3) or (visual_cue and (
            abs(visual_cue.lateral_m) > .003 or abs(visual_cue.yaw_rad) > math.radians(3))):
        return ContactAssessment("pose_drift",travel,"lateral or angular displacement")
    if not free_estimate.valid:
        return ContactAssessment("contact_unconfirmed",travel,"no free tracking estimate")
    bias, radius = vector(free_estimate.predicted_delta_rad,7), vector(free_estimate.uncertainty_rad,7)
    if np.any(radius < 0):
        raise ValueError("negative tracking uncertainty")
    residual = q1[:7] - goal[:7] - bias
    z_ref = tool(goal[:7]+bias)[2]
    z_radius = abs(tcp_jacobian(goal[:7]+bias)[2]) @ radius
    short = tool(q1)[2]-z_ref
    # Strong task-space shortfall is itself evidence even if each axis passed the gate.
    if short > max(.004, z_radius+.0005) or (
            short > .001 and np.count_nonzero(abs(residual) > radius+math.radians(.10)) >= 2):
        return ContactAssessment("suspected_resistance",travel,"vertical shortfall or coupled joint residuals")
    if travel <= .00025 or visual_cue is None or visual_cue.object_moved is not True:
        return ContactAssessment("contact_unconfirmed",travel,"no independent evidence of surface engagement")
    return ContactAssessment("free_advance",travel,"progress within the free-motion interval")


@dataclass(frozen=True)
class SlotAnchor:
    xyz: np.ndarray  # desired TCP at the original slot, base frame
    orientation: np.ndarray
    surface_z: float  # expected surface at the pad
    max_intrusion_m: float


@dataclass(frozen=True)
class TravelBudget:
    requested_m: float
    spent_m: float
    maximum_m: float
    microstep_m: float = .002


@dataclass(frozen=True)
class StepPlan:
    rows: np.ndarray
    reserved_m: float
    spent_after_m: float


def lowest_tip(q: np.ndarray, jaw: float, geometry: Geometry) -> float:
    r = flange_pose(q[:7])[1]
    return float(tool(q)[2] + min((fingertip_offsets(jaw,geometry.pad_half_width) @ r.T)[:,2]))


def plan_seating_step(measured_state: np.ndarray, slot_anchor: SlotAnchor, limits: np.ndarray,
                      geometry: Geometry, budget: TravelBudget, gripper_mode: str) -> StepPlan:
    s = vector(measured_state,8)
    xyz = vector(slot_anchor.xyz,3)
    r = np.asarray(slot_anchor.orientation,dtype=float)
    vals = [budget.requested_m,budget.spent_m,budget.maximum_m,budget.microstep_m,
            slot_anchor.surface_z,slot_anchor.max_intrusion_m]
    if (not np.isfinite(vals).all() or not 0 < budget.requested_m <= .05 or
            not 0 <= budget.spent_m < budget.maximum_m <= .05 or not 0 < budget.microstep_m <= .002
            or not 0 <= slot_anchor.max_intrusion_m <= .05):
        raise ValueError("invalid or exhausted seating budget")
    if budget.requested_m + budget.spent_m > budget.maximum_m + 1e-12:
        raise ValueError("cumulative seating budget exceeded")
    if r.shape != (3,3) or not np.isfinite(r).all() or not np.allclose(r.T @ r,np.eye(3)) or np.linalg.det(r)<.999:
        raise ValueError("invalid anchor orientation")
    if not grip_ok(s[7],gripper_mode):
        raise ValueError("jaw outside mode window")
    p,rot = flange_pose(s[:7])
    if np.linalg.norm((tool(s)-xyz)[:2]) > .004 or Rotation.from_matrix(rot @ r.T).magnitude() > math.radians(3):
        raise ValueError("tool is outside the seating corridor")
    q = s[:7].copy()
    count = math.ceil(budget.requested_m / budget.microstep_m)
    rows = []
    for z in np.linspace(0.,budget.requested_m,count+1)[1:]:
        q,_,_ = solve_near(q,p-[0.,0.,z],rot,limits,start=q)
        if np.linalg.norm(tool(q)-(tool(s)-[0.,0.,z]))>.00025 or Rotation.from_matrix(flange_pose(q)[1]@rot.T).magnitude()>math.radians(.1):
            raise ValueError("microstep failed fixed XY/orientation FK check")
        if lowest_tip(q,s[7],geometry) < slot_anchor.surface_z-slot_anchor.max_intrusion_m:
            raise ValueError("lowest tilted fingertip exceeds permitted intrusion")
        rows.append(np.r_[q,s[7]])
    path = np.asarray(rows)
    validate_candidate(path,path,limits,geometry,Budget(s,s,"place"))
    return StepPlan(path,budget.requested_m,budget.spent_m+budget.requested_m)


@dataclass(frozen=True)
class ReleaseEvidence:
    observation: Observation
    anchor: SlotAnchor
    visual: VisualCue | None = None
    unloaded: bool = False
    unload_start: np.ndarray | None = None
    clearance_z: float | None = None
    geometry: Geometry | None = None
    # Actual unloaded stage passed both FK and swept-path checks.
    unload_path_verified: bool = False


@dataclass(frozen=True)
class ReleaseDecision:
    allowed: bool
    reason: str


def authorize_release(evidence: ReleaseEvidence, gripper_mode: str) -> ReleaseDecision:
    o=evidence.observation
    s=vector(o.state,8)
    if not o.verified or not o.observation_id or not o.run_id or not o.digest or not math.isfinite(o.stamp) or not grip_ok(s[7],gripper_mode):
        return ReleaseDecision(False,"unverified pose or jaw")
    if gripper_mode=="press_pad":
        if (not evidence.unloaded or not evidence.unload_path_verified or evidence.unload_start is None
                or evidence.clearance_z is None or not math.isfinite(evidence.clearance_z) or evidence.geometry is None):
            return ReleaseDecision(False,"unload the pad with closed jaws first")
        start=vector(evidence.unload_start,8)
        d=tool(s)-tool(start)
        ok=(d[2] > .001 and np.linalg.norm(d[:2]) <= .002 and
            lowest_tip(s,s[7],evidence.geometry) >= evidence.clearance_z and evidence.geometry.clearance(s[:7],s[7])>0)
        return ReleaseDecision(bool(ok),"measured pad clearance" if ok else "insufficient unload clearance")
    cue=evidence.visual
    err=tool(s)-vector(evidence.anchor.xyz,3)
    rot=flange_pose(s[:7])[1]
    orient=np.asarray(evidence.anchor.orientation,dtype=float)
    if orient.shape!=(3,3) or not np.isfinite(orient).all() or not np.allclose(orient.T@orient,np.eye(3)) or np.linalg.det(orient)<.999:
        return ReleaseDecision(False,"invalid anchor orientation")
    ok=(cue is not None and cue.observation_id==o.observation_id and cue.supported is True and cue.in_target is True
        and abs(cue.lateral_m)<=.003 and abs(cue.yaw_rad)<=math.radians(3)
        and abs(err[2])<=.003 and np.linalg.norm(err[:2])<=.003 and
        Rotation.from_matrix(rot @ orient.T).magnitude()<=math.radians(3))
    return ReleaseDecision(bool(ok),"supported in slot" if ok else "height, alignment or support not verified")
