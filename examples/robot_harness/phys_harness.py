"""Offline admission of bounded motion proposals. No actuation or outcome inference."""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum, auto
from graphlib import TopologicalSorter
from types import MappingProxyType

import numpy as np
from inference_platform.code_policy import checked_limits, validate_path
from part_spec import GraspSpec, SeatingLevel
from residual_model import PayloadEnvelope, vector


class FragilityClass(StrEnum):
    RIGID_TOLERANT = auto()
    RIGID_TIGHT = auto()
    FRAGILE_BRITTLE = auto()


class MaterialOptical(StrEnum):
    MATTE = auto()
    SPECULAR = auto()
    LOW_CONTRAST = auto()
    TRANSPARENT = auto()


class MateKind(StrEnum):
    GRASP = auto()
    PLACE = auto()
    INSERT = auto()
    COAXIAL_LID = auto()
    TWIST = auto()
    BRACE = auto()


class PrimitiveKind(StrEnum):
    OBSERVE = auto()
    MOVE_FREE = auto()
    GRASP = auto()
    GUARDED_MOVE = auto()
    COMPLIANT_FIT = auto()
    RELEASE = auto()
    STABILIZE = auto()


def _digest(data: object) -> str:
    raw = json.dumps(data, sort_keys=True, allow_nan=False, default=lambda a: a.tolist())
    return hashlib.sha256(raw.encode()).hexdigest()


def _snapshot(data: np.ndarray) -> np.ndarray:
    a = np.asarray(data, dtype=float)
    return np.frombuffer(a.tobytes(), dtype=float).reshape(a.shape)


@dataclass(frozen=True, eq=False)
class Transform3D:
    matrix: np.ndarray

    def __post_init__(self) -> None:
        m = _snapshot(self.matrix)
        r = m[:3, :3] if m.shape == (4, 4) else None
        if (r is None or not np.isfinite(m).all() or not np.array_equal(m[3], [0, 0, 0, 1])
                or not np.allclose(r.T @ r, np.eye(3), atol=1e-8, rtol=0) or np.linalg.det(r) <= 0):
            raise ValueError("invalid SE(3)")
        object.__setattr__(self, "matrix", m)

    @classmethod
    def from_xyz_yaw(cls, x: float, y: float, z: float, yaw_deg: float = 0.) -> Transform3D:
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        return cls(np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]))

    def __matmul__(self, other: Transform3D) -> Transform3D:
        return Transform3D(self.matrix @ other.matrix)

    def inverse(self) -> Transform3D:
        m = np.eye(4)
        m[:3, :3] = self.matrix[:3, :3].T
        m[:3, 3] = -m[:3, :3] @ self.matrix[:3, 3]
        return Transform3D(m)

    def transform_point(self, point: np.ndarray) -> np.ndarray:
        return self.matrix[:3, :3] @ vector(point, 3) + self.matrix[:3, 3]


@dataclass(frozen=True)
class ObjectCard:
    card_id: str
    fragility: FragilityClass
    optical: MaterialOptical
    symmetry_group: str
    grasps: tuple[GraspSpec, ...]
    interfaces: Mapping[str, Transform3D]
    collision_hull: PayloadEnvelope

    def __post_init__(self) -> None:
        if (not self.card_id or not self.symmetry_group or not isinstance(self.fragility, FragilityClass)
                or not isinstance(self.optical, MaterialOptical) or not isinstance(self.collision_hull, PayloadEnvelope)
                or any(not isinstance(g, GraspSpec) for g in self.grasps)
                or any(not k or not isinstance(v, Transform3D) for k, v in self.interfaces.items())):
            raise ValueError("invalid card")
        object.__setattr__(self, "grasps", tuple(self.grasps))
        object.__setattr__(self, "interfaces", MappingProxyType(dict(self.interfaces)))


@dataclass(frozen=True)
class MatingEdge:
    edge_id: str
    child_id: str
    parent_id: str
    kind: MateKind
    target_in_parent: Transform3D
    tolerance_pos_m: float
    tolerance_yaw_deg: float
    max_speed_mps: float
    max_force_n: float
    interference: bool = False
    prerequisites: tuple[str, ...] = ()
    target_level: SeatingLevel = SeatingLevel.L1_PLACED

    def __post_init__(self) -> None:
        bounds = (self.tolerance_pos_m, self.tolerance_yaw_deg, self.max_speed_mps, self.max_force_n)
        if (not isinstance(self.edge_id, str) or not self.edge_id.strip() or self.child_id == self.parent_id or not isinstance(self.kind, MateKind)
                or not isinstance(self.target_in_parent, Transform3D) or type(self.interference) is not bool
                or not isinstance(self.target_level, SeatingLevel) or not np.isfinite(bounds).all()
                or min(bounds[:3]) <= 0 or self.max_force_n < 0):
            raise ValueError("invalid mating edge")
        object.__setattr__(self, "prerequisites", tuple(self.prerequisites))


class MatingGraph:
    def __init__(self, nodes: tuple[str, ...], edges: tuple[MatingEdge, ...]):
        self.nodes = frozenset(nodes)
        self.edges = MappingProxyType({e.edge_id: e for e in edges})
        if not self.nodes or not all(isinstance(n, str) and n.strip() for n in nodes) or len(self.nodes) != len(nodes) or len(self.edges) != len(edges):
            raise ValueError("invalid or duplicate graph id")
        for e in edges:
            if not {e.child_id, e.parent_id} <= self.nodes or not set(e.prerequisites) <= self.edges.keys():
                raise ValueError("unknown node or dependency")
        self._order = tuple(TopologicalSorter({e.edge_id: e.prerequisites for e in edges}).static_order())

    def topological_order(self) -> tuple[str, ...]:
        return self._order

    def runnable_edges(self, completed: frozenset[str]) -> tuple[MatingEdge, ...]:
        if not completed <= self.edges.keys() or any(not set(self.edges[k].prerequisites) <= completed for k in completed):
            raise ValueError("invalid completion history")
        return tuple(self.edges[k] for k in self._order if k not in completed and set(self.edges[k].prerequisites) <= completed)


@dataclass(frozen=True)
class CapabilityProfile:
    tier_name: str
    has_wrist_rgbd: bool
    has_soft_pads: bool
    has_current_observer: bool
    has_wrist_ft: bool
    bimanual_sync: bool
    max_fragile_speed_mps: float

    def __post_init__(self) -> None:
        flags = (self.has_wrist_rgbd, self.has_soft_pads, self.has_current_observer, self.has_wrist_ft, self.bimanual_sync)
        if any(type(f) is not bool for f in flags) or not 0 < self.max_fragile_speed_mps < math.inf:
            raise ValueError("invalid capability profile")

    def check_mate_allowed(self, edge: MatingEdge, child_card: ObjectCard, parent_card: ObjectCard,
                           *, primitive: PrimitiveKind | None = None, paired: bool = False) -> bool:
        if (paired or edge.kind == MateKind.BRACE or primitive == PrimitiveKind.STABILIZE) and not self.bimanual_sync:
            return False
        brittle = any(c.fragility == FragilityClass.FRAGILE_BRITTLE for c in (child_card, parent_card))
        if brittle and not self.has_wrist_ft:
            if edge.kind in (MateKind.COAXIAL_LID, MateKind.TWIST) or edge.interference:
                return False
            if primitive in (PrimitiveKind.GUARDED_MOVE, PrimitiveKind.COMPLIANT_FIT, PrimitiveKind.STABILIZE):
                return self.has_soft_pads and self.has_current_observer
        return True


# Offline policy caps, not measured hardware ratings.
TIER0_RGB_POSITION = CapabilityProfile("T0", False, False, False, False, False, .02)
TIER1_RGBD_SOFT = CapabilityProfile("T1", True, True, True, False, False, .025)
TIER2_FT_BIMANUAL = CapabilityProfile("T2", True, True, True, True, True, .03)


@dataclass(frozen=True)
class PoseEstimate:
    transform: Transform3D
    parent_id: str
    pos_std_m: float
    rot_std_rad: float
    observation_id: str
    independent_height: bool = False
    human_confirmed: bool = False

    def __post_init__(self) -> None:
        if (not isinstance(self.transform, Transform3D) or not self.parent_id or not self.observation_id
                or not 0 <= self.pos_std_m < math.inf or not 0 <= self.rot_std_rad < math.inf):
            raise ValueError("invalid pose estimate")


@dataclass(frozen=True)
class ErrorBudget:
    cal_m: float
    pose_m: float
    shape_m: float
    track_m: float
    slip_m: float
    stop_m: float
    rot_std_rad: float = 0.
    lever_arm_m: float = 0.


def safe_distance_m(geom_distance_m: float, budget: ErrorBudget, *, pose_floor_m: float = 0.) -> float:
    terms = asdict(budget)
    rotation = terms.pop("rot_std_rad")
    lever = terms.pop("lever_arm_m")
    if not math.isfinite(geom_distance_m) or not all(0 <= v < math.inf for v in (*terms.values(), rotation, lever, pose_floor_m)):
        raise ValueError("invalid error budget")
    terms["pose_m"] = max(terms["pose_m"], pose_floor_m)
    return geom_distance_m - math.fsum((*terms.values(), rotation * lever))


class WorldState:
    """Relative poses rooted at 'base'. A new observation invalidates outstanding tickets."""
    def __init__(self, poses: Mapping[str, PoseEstimate], capabilities: CapabilityProfile,
                 revision: int = 0, completed: frozenset[str] = frozenset(), *, observation_id: str = ""):
        if type(revision) is not int or revision < 0 or "base" in poses:
            raise ValueError("invalid world")
        self.capabilities, self.revision, self.completed = capabilities, revision, frozenset(completed)
        self.poses = MappingProxyType(dict(poses))
        ids = {pose.observation_id for pose in poses.values()}
        self.observation_id = observation_id or (ids.pop() if len(ids) == 1 else "")
        for node in poses:
            self.world_pose(node)

    @property
    def fingerprint(self) -> str:
        return _digest([self.revision, self.observation_id, asdict(self.capabilities), sorted(self.completed),
                        {k: asdict(v) for k, v in self.poses.items()}])

    def _chain(self, node: str, lever: float = 0.) -> tuple[Transform3D, float, float]:
        pose, pos, rot, seen = Transform3D(np.eye(4)), 0., 0., set()
        while node != "base":
            if node in seen or node not in self.poses:
                raise ValueError("cycle or missing pose")
            seen.add(node)
            estimate = self.poses[node]
            rot += estimate.rot_std_rad
            pos += estimate.pos_std_m + estimate.rot_std_rad * lever
            lever += np.linalg.norm(estimate.transform.matrix[:3, 3])
            pose, node = estimate.transform @ pose, estimate.parent_id
        return pose, pos, rot

    def world_pose(self, node_id: str) -> Transform3D:
        return self._chain(node_id)[0]

    def update_pose(self, node_id: str, estimate: PoseEstimate) -> None:
        updated = WorldState({**self.poses, node_id: estimate}, self.capabilities, self.revision + 1, self.completed)
        self.poses, self.revision, self.observation_id = updated.poses, updated.revision, estimate.observation_id

    def resolve_mate_target(self, edge: MatingEdge) -> Transform3D:
        return self.world_pose(edge.parent_id) @ edge.target_in_parent


@dataclass(frozen=True)
class SkillProposal:
    proposal_id: str
    source: str
    primitive: PrimitiveKind
    edge_id: str
    joint_path: np.ndarray
    max_tcp_speed_mps: float
    min_geom_distance_m: float
    error_budget: ErrorBudget
    world_revision: int
    observation_id: str
    expected_level: SeatingLevel

    def __post_init__(self) -> None:
        object.__setattr__(self, "joint_path", _snapshot(self.joint_path))


@dataclass(frozen=True)
class FunnelCertificate:
    world_fingerprint: str
    proposal_sha256: str
    observation_id: str
    safe_distance_m: float

    def assert_valid(self, world: WorldState, observation_id: str, proposal: SkillProposal | None = None) -> None:
        if (world.fingerprint != self.world_fingerprint or observation_id != self.observation_id
                or (proposal is not None and _digest(asdict(proposal)) != self.proposal_sha256)):
            raise ValueError("stale certificate")


@dataclass(frozen=True)
class FunnelDecision:
    reason: str
    certificate: FunnelCertificate | None = None

    @property
    def accepted(self) -> bool:
        return self.certificate is not None


def certify_proposal(proposal: SkillProposal, world: WorldState, graph: MatingGraph,
                     cards: Mapping[str, ObjectCard], limits: np.ndarray) -> FunnelDecision:
    """One gate for both sources. Speed and swept distance are upstream bounds, not actuator telemetry."""
    return CertifiedFunnel(graph, cards, limits).certify(proposal, world)


class CertifiedFunnel:
    def __init__(self, graph: MatingGraph, cards: Mapping[str, ObjectCard], limits: np.ndarray):
        self.graph, self.cards, self.limits = graph, MappingProxyType(dict(cards)), _snapshot(limits)

    def certify(self, proposal: SkillProposal, world: WorldState) -> FunnelDecision:
        try:
            return self._check(proposal, world, world.fingerprint)
        except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
            return FunnelDecision(f"INVALID_INPUT: {exc}")

    def _check(self, p: SkillProposal, world: WorldState, fingerprint: str) -> FunnelDecision:
        graph, cards, limits, cap = self.graph, self.cards, self.limits, world.capabilities
        if (not p.proposal_id or p.source not in ("code_policy", "vla") or not isinstance(p.primitive, PrimitiveKind)
                or not isinstance(p.expected_level, SeatingLevel) or p.edge_id not in graph.edges):
            return FunnelDecision("INVALID_PROPOSAL")
        if type(p.world_revision) is not int or p.world_revision != world.revision or not p.observation_id or p.observation_id != world.observation_id:
            return FunnelDecision("STALE_OBSERVATION")
        edge = graph.edges[p.edge_id]
        pair = [cards[k] for k in (edge.child_id, edge.parent_id)]
        if [c.card_id for c in pair] != [edge.child_id, edge.parent_id]:
            return FunnelDecision("CARD_MISMATCH")
        path = p.joint_path
        paired = path.ndim == 3
        if not cap.check_mate_allowed(edge, *pair, primitive=p.primitive, paired=paired):
            return FunnelDecision("CAPABILITY_REQUIRED")
        if edge not in graph.runnable_edges(world.completed):
            return FunnelDecision("PREREQUISITES")
        if not cap.bimanual_sync and any(graph.edges[k].kind == MateKind.BRACE for k in world.completed):
            return FunnelDecision("CAPABILITY_REQUIRED")
        if (edge.kind == MateKind.BRACE or p.primitive == PrimitiveKind.STABILIZE) and not paired:
            return FunnelDecision("PAIRED_PATH_REQUIRED")
        if p.primitive in (PrimitiveKind.GUARDED_MOVE, PrimitiveKind.COMPLIANT_FIT, PrimitiveKind.STABILIZE) and not edge.max_force_n:
            return FunnelDecision("FORCE_BOUND_REQUIRED")
        if p.expected_level < edge.target_level:
            return FunnelDecision("LEVEL_MISMATCH")
        if any(c.fragility == FragilityClass.FRAGILE_BRITTLE for c in pair) and p.max_tcp_speed_mps > cap.max_fragile_speed_mps:
            return FunnelDecision("FRAGILE_SPEED")
        if not 0 < p.max_tcp_speed_mps <= edge.max_speed_mps:
            return FunnelDecision("EDGE_SPEED")
        radius = max(np.linalg.norm(s[:3]) + s[3] for s in pair[0].collision_hull.spheres)
        pos = rot = 0.
        for card, lever in zip(pair, (radius, radius + np.linalg.norm(edge.target_in_parent.matrix[:3, 3])), strict=True):
            if card.card_id not in world.poses:
                return FunnelDecision("NEED_OBSERVE")
            observation = world.poses[card.card_id]
            if (p.expected_level == SeatingLevel.L3_SEATED_VERIFIED and card.optical != MaterialOptical.MATTE
                    and not cap.has_wrist_rgbd and not (observation.observation_id == p.observation_id
                    and (observation.independent_height is True or observation.human_confirmed is True))):
                return FunnelDecision("NEED_OBSERVE")
            _, linear, angular = world._chain(card.card_id, lever)
            pos, rot = pos + linear, rot + angular
        if pos > edge.tolerance_pos_m or math.degrees(rot) > edge.tolerance_yaw_deg:
            return FunnelDecision("NEED_OBSERVE")
        gap = safe_distance_m(p.min_geom_distance_m, p.error_budget, pose_floor_m=pos)
        if gap <= 0:
            return FunnelDecision("UNSAFE_DISTANCE")
        if path.ndim not in (2, 3) or limits.shape not in ((7, 2), (2 if paired else 1, 7, 2)):
            return FunnelDecision("INVALID_PATH")
        paths = path if paired else path[:, None, :]
        if paths.shape[1] != (2 if paired else 1) or paths.shape[2] not in (7, 8) or not len(path):
            return FunnelDecision("INVALID_PATH")
        bounds = np.broadcast_to(limits, (paths.shape[1], 7, 2))
        for rows, device in zip(paths.transpose(1, 0, 2), bounds, strict=True):
            q = rows if rows.shape[1] == 8 else np.column_stack((rows, np.zeros(len(rows))))
            validate_path(q[0], q, checked_limits(device))
        if fingerprint != world.fingerprint:
            return FunnelDecision("STALE_OBSERVATION")
        return FunnelDecision("ACCEPTED", FunnelCertificate(fingerprint, _digest(asdict(p)), p.observation_id, gap))
