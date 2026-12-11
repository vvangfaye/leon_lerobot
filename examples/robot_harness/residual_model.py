"""Offline joint tracking estimates and bounded free-space command generation (rad, m)."""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np
from inference_platform.code_policy import JOINT_LIMITS, PHASES, checked_limits, validate_path
from pyAgxArm.utiles.mdh_kinematics import fk_from_mdh, get_mdh
from scipy.spatial.transform import Rotation

from adapt_code_policy import TOOL_CENTER, flange_pose

DEADBAND = math.radians(0.1)
TIP_EXTENSION = 0.0133
MDH = get_mdh("nero")
# Triangle inequality bound on the distance from any joint axis to any modeled point.
REACH = sum(abs(d) + abs(a) for d, a, _, _ in MDH) + np.linalg.norm(TOOL_CENTER) + 0.1


def vector(value: object, n: int) -> np.ndarray:
    a = np.asarray(value, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"expected {n} finite values")
    return a


def tool(q: np.ndarray) -> np.ndarray:
    p, r = flange_pose(q[:7])
    return p + r @ TOOL_CENTER


def tcp_jacobian(q: np.ndarray) -> np.ndarray:
    q = vector(q, 7)
    return np.column_stack([(tool(q + step) - tool(q - step)) / 2e-6 for step in np.eye(7) * 1e-6])


def terminal_direction(path: np.ndarray) -> np.ndarray:
    """Terminal travel in radians. Suppress an unresolved reversal inside the deadband."""
    rows = np.asarray(path, dtype=float)[:, :7]
    direction = np.zeros(7)
    for j in range(7):
        steps = np.diff(rows[:, j])
        steps = steps[abs(steps) > 1e-10]
        if len(steps):
            sign = np.sign(steps[-1])
            turns = np.flatnonzero(np.sign(steps) != sign)
            travel = steps[(turns[-1] + 1 if len(turns) else 0):].sum()
            if abs(travel) >= DEADBAND:
                direction[j] = travel
    return direction


@dataclass(frozen=True)
class Sample:
    run_id: str
    observation_id: str
    phase: str
    q_nom: np.ndarray
    q_cmd: np.ndarray
    q_obs: np.ndarray
    terminal_direction: np.ndarray
    load_state: str
    quality: str  # only "fresh_free_motion" is eligible


@dataclass(frozen=True)
class Coefficients:
    bias: np.ndarray
    lag: np.ndarray
    radius: np.ndarray


@dataclass(frozen=True)
class Profile:
    groups: dict[tuple[int, str], Coefficients]
    fallback: Coefficients


# Dec 8-11, 2026. Audit population: 56 matched moving endpoints, including three
# pad pushes. Absolute peaks in degrees: [.204, .714, .336, .882, .336, .290, .619].
# Refit a conservative prior using directly archived program digests only: first
# observation after verification, approach/transfer/retract, movement >= 0.5 deg,
# omit push/regrasp programs. 21 candidates (11/4/6), no contact-phase endpoints.
# Per-axis signed terminal-travel medians; interval radius = max model miss + .05 deg.
# Rounded radii are expanded outward. Neither population establishes a hardware bound.
_POS = np.radians([-.0671,.1393,-.1572,-.1389,-.1189,-.1391,-.0943])
_NEG = np.radians([.1473,.5058,.1900,.5666,.1718,.0969,.2855])
_RADIUS = np.radians([.3382,.3702,.3693,.3939,.4763,.1522,.3401])
DEFAULT = Profile({}, Coefficients((_NEG + _POS) / 2, np.maximum(0.,(_NEG - _POS) / 2), _RADIUS))


def pose_group(q: np.ndarray) -> int:
    return math.floor(float(q[1]) / math.radians(20))


def fit_residual_profile(samples: Iterable[Sample]) -> Profile:
    groups: dict[tuple[int, str], list[tuple[np.ndarray, np.ndarray]]] = {}
    seen = set()
    for sample in samples:
        if (sample.quality != "fresh_free_motion" or sample.phase in ("release", "grasp", "hold")
                or sample.load_state not in ("empty", "held") or not sample.run_id or not sample.observation_id):
            continue
        key = (sample.run_id, sample.observation_id)
        if key in seen:
            continue
        q = vector(sample.q_nom, 7)
        delta = vector(sample.q_obs, 7) - vector(sample.q_cmd, 7)
        travel = vector(sample.terminal_direction, 7)
        sign = np.where(abs(travel) >= DEADBAND, np.sign(travel), 0)
        if np.any(sign):
            groups.setdefault((pose_group(q), sample.load_state), []).append((sign, delta))
            seen.add(key)
    fitted = {}
    prior = DEFAULT.fallback
    for key, values in groups.items():
        signs, errors = np.moveaxis(np.asarray(values), 1, 0)
        bias, lag, radius = prior.bias.copy(), prior.lag.copy(), prior.radius.copy()
        for j in range(7):
            pos, neg = errors[signs[:, j] > 0, j], errors[signs[:, j] < 0, j]
            pairs = min(len(pos), len(neg))
            if pairs:
                w = pairs / (pairs + 2)
                b, h = (np.median(neg) + np.median(pos)) / 2, (np.median(neg) - np.median(pos)) / 2
                bias[j] += w * (b - bias[j])
                lag[j] += w * (max(0., h) - lag[j])
                miss = abs(errors[:, j] - (bias[j] - lag[j] * signs[:, j]))
                radius[j] = max(np.max(miss) + math.radians(.05), (1 - w) * radius[j])
        fitted[key] = Coefficients(bias, lag, radius)
    return Profile(fitted, prior)


@dataclass(frozen=True)
class ResidualEstimate:
    bias_rad: np.ndarray
    directional_rad: np.ndarray
    predicted_delta_rad: np.ndarray
    uncertainty_rad: np.ndarray
    valid: bool
    reason: str
    lag_rad: np.ndarray | None = None


def predict_residual(q_nom: np.ndarray, terminal_direction: np.ndarray, load_state: str,
                     profile: Profile | None = None) -> ResidualEstimate:
    profile = DEFAULT if profile is None else profile
    q, travel = vector(q_nom, 7), vector(terminal_direction, 7)
    coeff = profile.groups.get((pose_group(q), load_state), profile.fallback)
    bias, lag, radius = (vector(x, 7) for x in (coeff.bias, coeff.lag, coeff.radius))
    direction = -lag * np.where(abs(travel) >= DEADBAND, np.sign(travel), 0)
    valid = load_state in ("empty", "held") and np.all(lag >= 0) and np.all(radius >= 0)
    return ResidualEstimate(bias, direction, bias + direction, radius, bool(valid),
                            "empirical tracking interval" if valid else "invalid load or profile",lag.copy())


def fingertip_offsets(jaw: float, half_pad: float) -> np.ndarray:
    # All distal face corners, including finger thickness. Coordinates in link7.
    return np.array([[TIP_EXTENSION, y, side * jaw / 2 + z]
                     for y in (-half_pad, half_pad) for side in (-1, 1) for z in (-half_pad, half_pad)])


@dataclass(frozen=True)
class Geometry:
    table_z: float
    # Fixture boxes in the arm base frame, (low XYZ, high XYZ); model the rails, not the open slot.
    boxes: tuple = ()
    link_radius: float = .035
    pad_half_width: float = .005
    clearance_m: float = .001
    near_contact: bool = False

    def clearance(self, q: np.ndarray, jaw: float) -> float:
        params = [self.table_z, self.link_radius, self.pad_half_width, self.clearance_m]
        if not np.isfinite(params).all() or min(params[1:]) < 0 or self.pad_half_width > .025:
            raise ValueError("invalid fixture geometry")
        p, r = flange_pose(q)
        tcp = p + r @ TOOL_CENTER
        corners = tcp + fingertip_offsets(jaw, self.pad_half_width) @ r.T
        # First fixed pedestal stands on the table. Moving links start at the first MDH origin.
        origins = [np.asarray(fk_from_mdh(MDH[:i], q[:i])[:3]) for i in range(1, 8)]
        spans = [(a, b, self.link_radius) for a, b in zip(origins, origins[1:])]
        spans += [(p, tcp, self.link_radius), (np.minimum(tcp,corners.min(0)), np.maximum(tcp,corners.max(0)), 0.)]
        gap = math.inf
        for a, b, radius in spans:
            lo, hi = np.minimum(a, b) - radius, np.maximum(a, b) + radius
            gap = min(gap, lo[2] - self.table_z)
            for low, high in self.boxes:
                low, high = vector(low, 3), vector(high, 3)
                if np.any(high <= low):
                    raise ValueError("invalid fixture box")
                gap = min(gap, float(np.max(np.maximum(low - hi, lo - high))))
        return float(gap - self.clearance_m)


@dataclass(frozen=True)
class Budget:
    anchor: np.ndarray  # previous commanded endpoint, including jaw
    measured_start: np.ndarray
    phase: str
    joint_cap_rad: float = math.radians(.20)
    tcp_cap_m: float = .002
    visual_lead_m: float = 0.
    margin_rad: float = math.radians(.2)
    eps_rad: float = math.radians(.05)
    rotation_cap_rad: float = math.radians(.5)


def validate_candidate(nominal: np.ndarray, commanded: np.ndarray, limits: np.ndarray,
                       geometry: Geometry, budget: Budget, error_box: np.ndarray | None = None) -> None:
    """Reject the whole path. Interval/sweep inflation uses a global chain-length bound."""
    limits = checked_limits(np.asarray(limits, dtype=float))
    anchor, measured = vector(budget.anchor, 8), vector(budget.measured_start, 8)
    nominal, commanded = np.asarray(nominal, dtype=float), np.asarray(commanded, dtype=float)
    bounds = [budget.joint_cap_rad, budget.tcp_cap_m, budget.visual_lead_m, budget.margin_rad,
              budget.eps_rad, budget.rotation_cap_rad]
    if (not np.isfinite(bounds).all() or min(bounds) < 0 or budget.phase not in PHASES
            or budget.eps_rad >= math.radians(.8) or budget.visual_lead_m > budget.tcp_cap_m):
        raise ValueError("invalid or exhausted budget")
    if nominal.shape != commanded.shape or nominal.ndim != 2 or nominal.shape[1] != 8 or not 1 <= len(nominal) <= 200:
        raise ValueError("invalid stage dimensions")
    if np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("empty device/envelope intersection")
    if np.max(abs(measured[:7] - anchor[:7])) > math.radians(2) or (error_box is not None and np.max(abs(commanded[0,:7]-measured[:7])) > math.radians(2)):
        raise ValueError("stage entry exceeds 2 degrees")
    validate_path(anchor, nominal, limits)
    validate_path(anchor, commanded, limits)
    validate_path(np.r_[measured[:7], anchor[7]], commanded, limits)
    if not np.array_equal(commanded[:, 7], nominal[:, 7]):
        raise ValueError("compensation changed jaw")
    widths = np.r_[anchor[7], commanded[:, 7]]
    if budget.phase in ("lift", "transfer", "place", "retract") and np.any(np.diff(widths)):
        raise ValueError("holding phase changed jaw")
    if budget.phase == "release" and (np.any(np.diff(widths) < 0) or widths[-1] <= widths[0] + .005
                                      or np.max(abs(commanded[:, :7] - anchor[:7])) > 1e-8):
        raise ValueError("release must open in place")
    if budget.phase == "grasp" and np.any(np.diff(widths) > 0):
        raise ValueError("grasp must not open")
    box = np.zeros(7) if error_box is None else vector(error_box, 7)
    if np.any(box < 0):
        raise ValueError("negative uncertainty")
    previous = measured[:7]
    previous_jaw = measured[7]
    for nom, cmd in zip(nominal, commanded, strict=True):
        q = cmd[:7]
        for endpoint in (previous, q):
            if np.any(endpoint - box < limits[:, 0] + budget.margin_rad) or np.any(endpoint + box > limits[:, 1] - budget.margin_rad):
                raise ValueError("joint soft margin or tracking interval")
        displacement = tool(q) - tool(nom[:7])
        angle = Rotation.from_matrix(flange_pose(q)[1] @ flange_pose(nom[:7])[1].T).magnitude()
        if (np.max(abs(q - nom[:7])) > min(budget.joint_cap_rad, math.radians(.20)) + 1e-12
                or np.linalg.norm(displacement) + budget.visual_lead_m > min(.002, budget.tcp_cap_m) + 1e-12
                or angle > budget.rotation_cap_rad or geometry.near_contact and abs(displacement[2]) > 1e-7):
            raise ValueError("compensation exceeds joint/TCP/orientation/normal budget")
        # Cover continuous joint interpolation and the stipulated tracking tube.
        n = max(1, math.ceil(np.max(abs(q - previous)) / math.radians(.5)))
        inflate = REACH * (box.sum() + abs(q - previous).sum() / (2*n)) + abs(cmd[7] - previous_jaw) / (4*n)
        for f in np.linspace(0, 1, n+1):
            if geometry.clearance(previous + f*(q-previous), previous_jaw + f*(cmd[7]-previous_jaw)) <= inflate:
                raise ValueError("insufficient swept link/fingertip clearance")
        previous, previous_jaw = q, cmd[7]


@dataclass(frozen=True)
class CompensationResult:
    accepted: bool
    rows: np.ndarray | None
    reason: str
    scale: float = 0.


def shape_free_path(rows: np.ndarray, estimate: ResidualEstimate, limits: np.ndarray, geometry: Geometry,
                    budget: Budget, mode: str = "preload_return") -> CompensationResult:
    """Certificate conditional on the supplied tracking interval, never on a presumed preload gain."""
    try:
        nominal = np.asarray(rows, dtype=float)
        delta, radius = vector(estimate.predicted_delta_rad, 7), vector(estimate.uncertainty_rad, 7)
        worst = abs(delta) + radius
        if not estimate.valid or np.any(radius < 0) or np.any(worst > math.radians(.8) - budget.eps_rad):
            raise ValueError("tracking interval cannot certify 0.8 degree gate")
        if mode not in ("preload_return", "endpoint_offset"):
            raise ValueError("unknown compensation mode")
        validate_candidate(nominal, nominal, limits, geometry, budget, worst)
        lead = -delta
        jac = tcp_jacobian(nominal[-1, :7])
        if geometry.near_contact:
            normal = jac[2]
            lead = lead - normal * (normal @ lead) / max(1e-20, normal @ normal)
        scale = min(1., max(0., min(budget.joint_cap_rad,math.radians(.20))-1e-14)/max(1e-15, np.max(abs(lead))),
                    (budget.tcp_cap_m-budget.visual_lead_m)/max(1e-15, np.linalg.norm(jac @ lead)))
        t = np.clip(2*np.arange(1, len(rows)+1)/len(rows)-1, 0, 1)
        weights = t*t*(3-2*t) if mode == "endpoint_offset" else 16*t*t*(1-t)*(1-t)
        reason = "no feasible nonzero compensation"
        for factor in (1., .5, .25, .125):
            candidate = nominal.copy()
            candidate[:, :7] += weights[:, None] * lead * scale * factor
            try:
                changed = np.sign(terminal_direction(np.vstack([budget.anchor, candidate]))) != np.sign(terminal_direction(np.vstack([budget.anchor, nominal])))
                # A reversal can flip rather than erase a directional lag. Cover both signs.
                lag=estimate.lag_rad if estimate.lag_rad is not None else abs(estimate.directional_rad)
                alternate = abs(vector(estimate.bias_rad,7)) + vector(lag,7) + radius
                interval = np.where(changed, np.maximum(alternate,worst),worst)
                if np.any(interval > math.radians(.8)-budget.eps_rad):
                    raise ValueError("changed terminal direction cannot certify 0.8 degree gate")
                validate_candidate(nominal, candidate, limits, geometry, budget, interval)
                return CompensationResult(True, candidate, "within supplied tracking interval", scale * factor)
            except ValueError as exc:
                reason = str(exc)
        return CompensationResult(False, None, reason)
    except (ValueError, IndexError) as exc:
        return CompensationResult(False, None, str(exc))


@dataclass(frozen=True)
class ShapingOptions:
    geometry: Geometry
    mode: str = "preload_return"
    profile: Profile | None = None
    visual_lead_m: float = 0.


def shape_transfer(document: dict, limits: np.ndarray, options: ShapingOptions | None) -> dict:
    """Shape the loaded, free-space transfer only. Preserve the nominal slot and release pose."""
    if options is None:
        return document
    segments = list(document["segments"])
    nominal = np.asarray(segments[3]["points"])
    anchor = np.asarray(segments[2]["points"][-1])
    direction = terminal_direction(np.vstack([anchor, nominal]))
    budget = Budget(anchor, anchor, "transfer", visual_lead_m=options.visual_lead_m)
    est = predict_residual(nominal[-1,:7], direction, "held", options.profile)
    result = shape_free_path(nominal, est, limits, options.geometry, budget, options.mode)
    if result.rows is None:
        raise ValueError(result.reason)
    segments[3] = {**segments[3], "points": result.rows.tolist()}
    following = np.asarray(segments[4]["points"])
    validate_candidate(following, following, limits, options.geometry,
                       replace(budget, anchor=result.rows[-1], measured_start=result.rows[-1], phase="place"))
    return {**document, "segments": segments, "source": {**document["source"], "feedforward": options.mode}}
