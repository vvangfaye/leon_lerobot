"""Offline physics contracts. No runtime transport or device fixtures."""

# ruff: noqa: E402
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from inference_platform.code_policy import JOINT_LIMITS

HARNESS = Path(__file__).resolve().parents[2] / "robot_harness"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from phys_harness import (
    TIER0_RGB_POSITION,
    TIER1_RGBD_SOFT,
    TIER2_FT_BIMANUAL,
    CertifiedFunnel,
    ErrorBudget,
    FragilityClass,
    MateKind,
    MaterialOptical,
    MatingEdge,
    MatingGraph,
    ObjectCard,
    PoseEstimate,
    PrimitiveKind,
    SeatingLevel,
    SkillProposal,
    Transform3D,
    WorldState,
    certify_proposal,
    safe_distance_m,
)
from residual_model import PayloadEnvelope

xyz = Transform3D.from_xyz_yaw
L1 = SeatingLevel.L1_PLACED
L3 = SeatingLevel.L3_SEATED_VERIFIED
BUDGET = ErrorBudget(0.001, 0.002, 0.001, 0.002, 0.001, 0.003)


def test_kernel_has_no_task_vocabulary():
    source = (HARNESS / "phys_harness.py").read_text().casefold()
    for word in (
        "teapot",
        "teacup",
        "tea",
        "fascia",
        "gun",
        "massage",
        "ball",
        "fork",
        "bullet",
        "body",
        "tray",
        "ceramic",
        "part_specs",
        "tasks.",
        "skills.",
    ):
        assert word not in source


def test_rigid_transforms_are_immutable_and_ordered():
    matrix = np.eye(4)
    origin = Transform3D(matrix)
    matrix[0, 0] = 2
    assert origin.matrix[0, 0] == 1
    with pytest.raises(ValueError):
        origin.matrix.setflags(write=True)
    move = xyz(1, 2, 3, 90) @ xyz(1, 0, 0, -45)
    np.testing.assert_allclose(move.transform_point([0, 0, 0]), [1, 3, 3])
    np.testing.assert_allclose((move.inverse() @ move).matrix, np.eye(4), atol=1e-12)
    for bad in (matrix, np.eye(3), np.diag([-1, 1, 1, 1]), np.diag([1, 1, 1, 2]), np.full((4, 4), np.nan)):
        with pytest.raises(ValueError):
            Transform3D(bad)


def test_budget_includes_rotation_and_all_six_terms():
    assert safe_distance_m(0.01, BUDGET) == pytest.approx(0)
    rotating = replace(BUDGET, rot_std_rad=0.02, lever_arm_m=0.20)
    assert safe_distance_m(0.012, rotating) == pytest.approx(-0.002)
    for field in vars(rotating):
        for value in (-0.001, np.nan, np.inf):
            with pytest.raises(ValueError):
                safe_distance_m(0.1, replace(rotating, **{field: value}))


@pytest.fixture
def setup():
    cards = {
        name: ObjectCard(
            name,
            FragilityClass.RIGID_TOLERANT,
            MaterialOptical.MATTE,
            "C1",
            (),
            {},
            PayloadEnvelope(((0.0, 0.0, 0.0, 0.03),)),
        )
        for name in ("fixed", "moving", "part")
    }
    poses = {
        "fixed": PoseEstimate(xyz(0.2, 0.0, 0.0), "base", 0, 0, "obs"),
        "moving": PoseEstimate(xyz(0.1, 0.0, 0.0, 90), "fixed", 0.0001, 0.001, "obs"),
        "part": PoseEstimate(xyz(0.02, 0.0, 0.0), "moving", 0.0001, 0.001, "obs"),
    }
    world = WorldState(poses, TIER0_RGB_POSITION)
    edge = MatingEdge("fit", "part", "moving", MateKind.INSERT, xyz(0.04, 0, 0.01), 0.005, 2, 0.05, 1.0)
    proposal = SkillProposal(
        "p", "code_policy", PrimitiveKind.MOVE_FREE, "fit", np.zeros((3, 7)), 0.01, 0.02, BUDGET, 0, "obs", L1
    )
    return cards, world, edge, proposal


def gate(setup, **kwargs):
    cards, world, edge, proposal = setup
    return certify_proposal(
        replace(proposal, **kwargs), world, MatingGraph(tuple(cards), (edge,)), cards, JOINT_LIMITS
    )


def test_dependency_order_and_validation(setup):
    cards, _, edge, _ = setup
    first = replace(edge, edge_id="first")
    second = replace(edge, edge_id="second", prerequisites=("first",))
    third = replace(edge, prerequisites=("first", "second"))
    graph = MatingGraph(tuple(cards), (third, second, first))
    assert graph.topological_order() == ("first", "second", "fit")
    assert graph.runnable_edges(set()) == (first,)
    assert graph.runnable_edges({"first"}) == (second,)
    assert graph.runnable_edges({"first", "second"}) == (third,)
    for invalid in ({"absent"}, {"second"}):
        with pytest.raises(ValueError):
            graph.runnable_edges(invalid)
    for edges in (
        (first, first),
        (second,),
        (replace(first, child_id="absent"),),
        (replace(first, prerequisites=("second",)), second),
    ):
        with pytest.raises(ValueError):
            MatingGraph(tuple(cards), edges)
    for changes in ({"child_id": "moving"}, {"max_speed_mps": np.nan}, {"tolerance_pos_m": -1}):
        with pytest.raises(ValueError):
            replace(edge, **changes)


def test_relative_tree_and_stale_ticket(setup):
    cards, world, edge, p = setup
    ticket = gate(setup).certificate
    ticket.assert_valid(world, "obs", p)
    assert len(ticket.proposal_sha256) == 64
    with pytest.raises(ValueError):
        ticket.assert_valid(world, "new")
    with pytest.raises(ValueError):
        ticket.assert_valid(world, "obs", replace(p, source="vla"))
    np.testing.assert_allclose(world.world_pose("part").matrix[:3, 3], [0.3, 0.02, 0], atol=1e-10)
    np.testing.assert_allclose(world.resolve_mate_target(edge).matrix[:3, 3], [0.3, 0.04, 0.01])
    for bad in ("part", "absent"):
        with pytest.raises(ValueError):
            world.update_pose("fixed", replace(world.poses["fixed"], parent_id=bad))
    assert world.revision == 0
    world.update_pose("moving", PoseEstimate(xyz(0.2, 0.1, 0.0, 180), "fixed", 0.0, 0.0, "next"))
    assert world.revision == 1
    np.testing.assert_allclose(world.world_pose("part").matrix[:3, 3], [0.38, 0.1, 0])
    with pytest.raises(ValueError):
        ticket.assert_valid(world, "obs")
    assert gate(setup, world_revision=1, observation_id="next").accepted


@pytest.mark.parametrize("source", ["code_policy", "vla"])
def test_funnel_enforces_same_contract(setup, source):
    cards, world, edge, p = setup
    path = np.zeros((4, 8))
    p = replace(p, source=source, joint_path=path)
    path[1, 0] = np.inf
    funnel = CertifiedFunnel(MatingGraph(tuple(cards), (edge,)), cards, JOINT_LIMITS)
    result = funnel.certify(p, world)
    assert result.accepted and result.certificate.safe_distance_m == pytest.approx(0.01)
    for field, value, reason in (
        ("max_tcp_speed_mps", 0.051, "EDGE_SPEED"),
        ("max_tcp_speed_mps", np.nan, "EDGE_SPEED"),
        ("world_revision", 1, "STALE_OBSERVATION"),
        ("observation_id", "old", "STALE_OBSERVATION"),
        ("min_geom_distance_m", 0.01, "UNSAFE_DISTANCE"),
        ("min_geom_distance_m", 0.009, "UNSAFE_DISTANCE"),
        ("expected_level", SeatingLevel.L0_STAGE_VERIFIED, "LEVEL_MISMATCH"),
        ("joint_path", np.zeros((3, 2, 7)), "CAPABILITY_REQUIRED"),
        ("joint_path", np.zeros((0, 7)), "INVALID_PATH"),
    ):
        denied = gate(setup, source=source, **{field: value})
        assert denied.reason == reason and not denied.accepted and denied.certificate is None
    for bad in (
        np.full((1, 7), np.nan),
        np.full((2, 7), 4.0),
        np.zeros((1, 6)),
        np.ones((3, 8)),
        np.vstack((np.zeros(7), np.full(7, math.radians(5.01)))),
    ):
        assert not gate(setup, source=source, joint_path=bad).accepted
    bounds = JOINT_LIMITS.copy()
    bounds[0] = [0.1, 0.2]
    assert not certify_proposal(p, world, funnel.graph, cards, bounds).accepted


@pytest.mark.parametrize("node", ["fixed", "moving", "part"])
def test_uncertainty_requires_reobservation(setup, node):
    _, world, _, _ = setup
    world.update_pose(node, replace(world.poses[node], pos_std_m=0.006))
    assert gate(setup, world_revision=1).reason == "NEED_OBSERVE"
    world.update_pose(node, replace(world.poses[node], pos_std_m=0.0, rot_std_rad=0.05))
    assert gate(setup, world_revision=2).reason == "NEED_OBSERVE"


def test_rotation_on_ancestor_inflates_clearance_even_with_zero_declared_pose_error(setup):
    _, world, _, _ = setup
    world.update_pose("fixed", replace(world.poses["fixed"], rot_std_rad=0.01))
    result = gate(
        setup, world_revision=1, error_budget=replace(BUDGET, pose_m=0.0), min_geom_distance_m=0.010
    )
    assert result.reason == "UNSAFE_DISTANCE"


@pytest.mark.parametrize(
    "optical", [MaterialOptical.SPECULAR, MaterialOptical.TRANSPARENT, MaterialOptical.LOW_CONTRAST]
)
def test_l3_needs_independent_evidence(setup, optical):
    cards, world, _, _ = setup
    cards["part"] = replace(cards["part"], optical=optical)
    assert gate(setup, expected_level=L3).reason == "NEED_OBSERVE"
    for key in ("human_confirmed", "independent_height"):
        world.update_pose(
            "part", replace(setup[1].poses["part"], human_confirmed=False, independent_height=False)
        )
        world.update_pose("part", replace(world.poses["part"], **{key: True}))
        assert gate(setup, expected_level=L3, world_revision=world.revision).accepted


def test_fragile_insert_and_light_contact_require_sensors(setup):
    cards, world, edge, p = setup
    cards["moving"] = replace(cards["moving"], fragility=FragilityClass.FRAGILE_BRITTLE)
    assert gate(setup, max_tcp_speed_mps=0.021).reason == "FRAGILE_SPEED"
    contact = replace(p, primitive=PrimitiveKind.GUARDED_MOVE)
    for profile in (
        TIER0_RGB_POSITION,
        replace(TIER1_RGBD_SOFT, has_current_observer=False),
        replace(TIER1_RGBD_SOFT, has_soft_pads=False),
        TIER1_RGBD_SOFT,
        TIER2_FT_BIMANUAL,
    ):
        state = WorldState(world.poses, profile)
        assert gate((cards, state, edge, contact)).accepted == (
            profile.has_soft_pads and profile.has_current_observer
        )
        assert (
            gate((cards, state, replace(edge, interference=True), contact)).accepted == profile.has_wrist_ft
        )


def test_instance_rejects_invalid_path_and_mid_check_scene_change(setup, monkeypatch):
    import phys_harness

    cards, world, edge, proposal = setup
    funnel = CertifiedFunnel(MatingGraph(tuple(cards), (edge,)), cards, JOINT_LIMITS)
    unsafe = replace(proposal, joint_path=np.full((1, 7), 4.0))
    assert funnel.certify(unsafe, world) == gate(setup, joint_path=unsafe.joint_path)
    assert not funnel.certify(unsafe, world).accepted
    original = phys_harness.validate_path

    def update_during_check(*args):
        original(*args)
        world.update_pose("moving", replace(world.poses["moving"], observation_id="changed"))

    monkeypatch.setattr(phys_harness, "validate_path", update_during_check)
    assert funnel.certify(proposal, world).reason == "STALE_OBSERVATION"
