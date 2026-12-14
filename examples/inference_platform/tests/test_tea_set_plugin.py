"""Declarative cross-domain tasks, independent of the physical platform."""

# ruff: noqa: E402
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
    ErrorBudget,
    MateKind,
    PoseEstimate,
    PrimitiveKind,
    SeatingLevel,
    SkillProposal,
    Transform3D,
    WorldState,
    certify_proposal,
)
from tasks.tea_set import build_full_tea_set_task, build_teacup_staging_task

xyz = Transform3D.from_xyz_yaw


def scene(cards, profile, completed=()):
    poses = {k: PoseEstimate(xyz(0.15, 0.1, 0.02), "base", 0.00005, 0.0001, "frame") for k in cards}
    if "teapot" in poses:
        poses["teapot"] = replace(poses["teapot"], transform=xyz(0.1, 0.3, 0.015), parent_id="tea_tray")
    return WorldState(poses, profile, completed=frozenset(completed))


def propose(edge, world):
    primitive = {MateKind.BRACE: PrimitiveKind.STABILIZE, MateKind.PLACE: PrimitiveKind.MOVE_FREE}.get(
        edge.kind, PrimitiveKind.COMPLIANT_FIT
    )
    path = np.zeros((2, 2, 7) if edge.kind == MateKind.BRACE else (3, 7))
    return SkillProposal(
        "plan",
        "code_policy",
        primitive,
        edge.edge_id,
        path,
        edge.max_speed_mps,
        0.025,
        ErrorBudget(0.001, 0.001, 0.001, 0.001, 0.001, 0.001),
        world.revision,
        world.observation_id,
        edge.target_level,
    )


def test_single_arm_staging_without_contact_or_l3():
    cards, graph = build_teacup_staging_task()
    assert set(cards) == {"tea_tray", "teacup_1", "teacup_2"}
    world = scene(cards, TIER0_RGB_POSITION)
    assert len(graph.runnable_edges(set())) == 2
    for edge in graph.runnable_edges(set()):
        p = propose(edge, world)
        assert edge.kind == MateKind.PLACE and p.expected_level == SeatingLevel.L1_PLACED
        for source in ("code_policy", "vla"):
            assert certify_proposal(replace(p, source=source), world, graph, cards, JOINT_LIMITS).accepted
        for changes in (
            {"expected_level": SeatingLevel.L3_SEATED_VERIFIED},
            {"primitive": PrimitiveKind.GUARDED_MOVE},
            {"joint_path": np.zeros((2, 2, 7))},
        ):
            assert not certify_proposal(replace(p, **changes), world, graph, cards, JOINT_LIMITS).accepted


@pytest.mark.parametrize("profile", [TIER0_RGB_POSITION, TIER1_RGBD_SOFT])
def test_reject_unavailable_contact_and_bracing(profile):
    cards, graph = build_full_tea_set_task()
    assert set(cards) == {"tea_tray", "teapot", "teapot_lid", "teacup_1", "teacup_2"}
    assert cards["teapot_lid"].grasps[0].grasp_id == "knob"
    for key, completed in (("brace", ()), ("align", ("brace",)), ("twist", ("brace", "align"))):
        edge = graph.edges[key]
        world = scene(cards, profile, completed)
        assert not profile.check_mate_allowed(edge, cards[edge.child_id], cards[edge.parent_id])
        assert (
            certify_proposal(propose(edge, world), world, graph, cards, JOINT_LIMITS).reason
            == "CAPABILITY_REQUIRED"
        )


def test_synchronized_support_checks_both_arms_and_dependency_order():
    cards, graph = build_full_tea_set_task()
    world = scene(cards, TIER2_FT_BIMANUAL)
    align = propose(graph.edges["align"], world)
    assert certify_proposal(align, world, graph, cards, JOINT_LIMITS).reason == "PREREQUISITES"
    p = propose(graph.edges["brace"], world)
    limits = np.stack([JOINT_LIMITS, JOINT_LIMITS])
    assert certify_proposal(p, world, graph, cards, limits).accepted
    assert not certify_proposal(replace(p, joint_path=np.zeros((3, 7))), world, graph, cards, limits).accepted
    limits[1, 3] = [0.1, 0.3]
    assert not certify_proposal(p, world, graph, cards, limits).accepted


def test_mobile_parent_and_unsafe_vla_lid():
    cards, graph = build_full_tea_set_task()
    world = scene(cards, TIER2_FT_BIMANUAL, ("brace",))
    edge = graph.edges["align"]
    p = propose(edge, world)
    ticket = certify_proposal(p, world, graph, cards, JOINT_LIMITS).certificate
    ticket.assert_valid(world, "frame", p)
    before = world.resolve_mate_target(edge)
    np.testing.assert_allclose(before.matrix[:3, 3], [0.258, 0.4, 0.14])
    world.update_pose("teapot", PoseEstimate(xyz(0.11, 0.28, 0.015, 90), "tea_tray", 0.00005, 0.0001, "new"))
    target = world.resolve_mate_target(edge)
    np.testing.assert_allclose(target.matrix, xyz(0.26, 0.388, 0.14, 90).matrix, atol=1e-10)
    with pytest.raises(ValueError, match="stale"):
        ticket.assert_valid(world, "frame")
    assert certify_proposal(p, world, graph, cards, JOINT_LIMITS).reason == "STALE_OBSERVATION"
    new = replace(propose(edge, world), source="vla")
    assert certify_proposal(new, world, graph, cards, JOINT_LIMITS).accepted
    for change in (
        {"max_tcp_speed_mps": 0.007},
        {"min_geom_distance_m": 0.005},
        {"joint_path": np.full((1, 7), 4.0)},
    ):
        assert not certify_proposal(replace(new, **change), world, graph, cards, JOINT_LIMITS).accepted
    world = scene(cards, TIER2_FT_BIMANUAL, ("brace", "align"))
    twist = graph.edges["twist"]
    assert certify_proposal(propose(twist, world), world, graph, cards, JOINT_LIMITS).accepted


def test_loss_of_synchronization_invalidates_continuing_support():
    cards, graph = build_full_tea_set_task()
    world = scene(cards, replace(TIER2_FT_BIMANUAL, bimanual_sync=False), ("brace",))
    p = propose(graph.edges["align"], world)
    assert certify_proposal(p, world, graph, cards, JOINT_LIMITS).reason == "CAPABILITY_REQUIRED"
