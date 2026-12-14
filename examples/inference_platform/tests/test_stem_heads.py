"""Real episodes, projected EP81 rim and synthetic occupied AABBs, no transport."""

# ruff: noqa: E402
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from inference_platform.code_policy import JOINT_LIMITS, PHASES

HARNESS = Path(__file__).resolve().parents[2] / "robot_harness"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))
from dataclasses import replace

from head_camera import load
from live_registration import TRAY_REF, TrayOffset, TrayRegistration
from part_spec import KIT_PART_SPECS, PartEstimate, SeatingLevel
from phys_harness import (
    TIER0_RGB_POSITION,
    TIER2_FT_BIMANUAL,
    ErrorBudget,
    PoseEstimate,
    PrimitiveKind,
    SkillProposal,
    Transform3D,
    WorldState,
)
from residual_model import Geometry, tool
from skills.stem_heads import (
    ContactBudgetLedger,
    assess_stem_seating,
    compile_stem_part,
    plan_stem_pick_place,
    validate_stem_episode,
    verify_stem_grip,
)
from tasks.fascia_gun_kit import build_fascia_gun_kit_task, certify_kit_proposal
from tray_scene import TrayScene

cam = load()
rim = np.array([cam.pixel_to_plane(*p, 0.058)[:2] for p in TRAY_REF])


def mkbox(a, b):
    return (np.r_[np.minimum(a, b) - 0.003, 0], np.r_[np.maximum(a, b) + 0.003, 0.058])


walls = tuple(mkbox(a, b) for a, b in zip(rim, np.roll(rim, 1, axis=0), strict=True))
reg = TrayRegistration(
    "accepted",
    0.4,
    3.76,
    0.2,
    TrayOffset(tuple(rim.mean(axis=0)), -0.007, -0.0096, 1.0),
    cam,
    "survey",
    "a" * 64,
)
boxes = (
    ((-0.436, -0.421, 0), (-0.392, -0.260, 0.060)),
    ((-0.374, -0.366, 0), (-0.320, -0.312, 0.057)),
    ((-0.330, -0.323, 0), (-0.286, -0.269, 0.054)),
    ((-0.332, -0.411, 0), (-0.288, -0.346, 0.054)),
)


def scene(k):
    n = tuple(KIT_PART_SPECS).index(k)
    return TrayScene(
        reg,
        -0.003,
        walls,
        partitions=(
            ((-0.46, -0.439, 0), (-0.38, -0.401, 0.060)),
            ((-0.357, -0.322, 0), (-0.335, -0.280, 0.050)),
        ),
        slots=tuple(("SEATED_VERIFIED", b) for b in boxes[:n]) + (("EMPTY_VERIFIED", None),),
        held_part=KIT_PART_SPECS[k].grasp.payload_envelope,
    )


@pytest.mark.parametrize(
    "part,ep,frame,mm", [("flat", 28, 170, -0.71), ("fork", 22, 138, -2.39), ("bullet", 11, 150, 5.795)]
)
def test_real_stem_program(part, ep, frame, mm):
    with pytest.raises(ValueError, match="EP0 .*J6 margin -"):
        validate_stem_episode(part, episode=0)
    states = validate_stem_episode(part, episode=ep)
    row = states[frame]
    assert Geometry(-0.003).clearance(row[:7], row[7]) * 1000 == pytest.approx(mm, abs=0.01)
    sc = scene(part)
    prog = compile_stem_part(part, sc)
    assert (
        prog.task_id == part
        and prog.source["episode"] == ep
        and prog.source["scene_sha256"] == sc.fingerprint
    )
    assert tuple(seg.phase for seg in prog.segments) == PHASES
    assert sc.to_geometry().payload_spheres and all(box[1][2] >= 0.058 for box in sc.to_geometry().boxes[:4])
    anchor = prog.start
    for seg in prog.segments:
        measured = anchor.copy()
        if seg.phase in ("lift", "place", "transfer", "release"):
            measured[7] = KIT_PART_SPECS[part].grasp.observed_width_range_m[1]
        m = sc.validate_stage(prog, seg.phase, measured, JOINT_LIMITS)
        assert m["clearance_m"] > 0
        if seg.phase == "transfer":
            assert m["joint_rad"] >= math.radians(3) and m["planned_high_m"] >= 0
        anchor = seg.points[-1]
    if part == "bullet":
        # A narrow strip is clear of the closed fingers but obstructs the opening sweep.
        release = prog.segments[5]
        start = prog.segments[4].points[-1]
        from adapt_code_policy import flange_pose
        from residual_model import fingertip_offsets

        r = flange_pose(start[:7])[1]
        corner = tool(start) + r @ fingertip_offsets(release.points[-1, 7], 0.005)[-1]
        offset = sc.registration.offset
        from scipy.spatial.transform import Rotation

        xy = offset.pivot_xy_m + Rotation.from_euler("z", -offset.dyaw_deg, degrees=True).as_matrix()[
            :2, :2
        ] @ (corner[:2] - offset.pivot_xy_m - [offset.dx_m, offset.dy_m])
        center = np.r_[xy, corner[2]]
        wall = sc.bump_revision(partitions=(*sc.partitions, (center - 0.0005, center + 0.0005)))
        assert wall.to_geometry(loaded=False).clearance(start[:7], start[7]) > 0
        with pytest.raises(ValueError, match="swept"):
            wall.validate_stage(prog, "release", start, JOINT_LIMITS)


@pytest.mark.parametrize(
    "part,yaw,posture,ambiguous",
    [
        ("flat", 84, "upright", False),
        ("fork", 100, "side", False),
        ("bullet", 45, "side", True),
        ("bullet", -135, "side", False),
    ],
)
def test_orientation_faults(part, yaw, posture, ambiguous):
    est = PartEstimate(part, (-0.34, 0.0), 0.018, yaw, (yaw,), ambiguous, "frame", "wrist")
    with pytest.raises(ValueError, match="orientation|posture|ambiguous"):
        plan_stem_pick_place(part, est, scene(part), posture=posture)


def test_grip_seating_and_recovery_faults():
    assert not verify_stem_grip("fork", 0.0038, 0.0038, wrist_held=True, source_clear=True, drift_deg=0.0)
    assert not verify_stem_grip("fork", 0.010, 0.010, wrist_held=False, source_clear=True, drift_deg=0.0)
    assert verify_stem_grip("fork", 0.010, 0.010, wrist_held=True, source_clear=True, drift_deg=1.0)
    ok = {
        "stage_verified": True,
        "released": False,
        "grip_verified": True,
        "aligned": True,
        "supported": True,
        "lateral_drift_m": 0.0,
    }
    assert assess_stem_seating("fork", "obs", **ok).allow_release
    for changes in (
        {"single_tine": True},
        {"timed_out": True},
        {"released": True, "retract_failed": True},
        {"grip_verified": False},
        {"lateral_drift_m": 0.007},
    ):
        result = assess_stem_seating("fork", "obs", **{**ok, **changes})
        assert not result.allow_release and result.level is None and result.observation_id == "obs"
        assert result.lateral_drift_m == changes.get("lateral_drift_m", 0.0)
    for i, kwargs in enumerate(
        (
            {"aligned": False},
            {"released": True},
            {"released": True, "stable_after_retract": True, "height_verified": True},
            {
                "released": True,
                "stable_after_retract": True,
                "height_verified": True,
                "independently_confirmed": True,
            },
        )
    ):
        result = assess_stem_seating("flat", "obs", **{**ok, **kwargs})
        assert not result.allow_release and result.level == SeatingLevel(i)


def test_contact_ledger(tmp_path):
    ledger = ContactBudgetLedger(tmp_path / "budget", "fork", "fork", (0.1, 0.2, 0.03), 0.005)
    ledger.reserve(0.003)
    restored = replace(ledger)
    assert restored.remaining_m == pytest.approx(0.002)
    for changes in (
        {"part_id": "flat", "slot_id": "flat"},
        {"anchor": (0.1, 0.2, 0.02)},
        {"max_travel_m": 0.1},
    ):
        with pytest.raises(ValueError):
            replace(ledger, **changes)
    with pytest.raises(ValueError):
        restored.reserve(0.003)
    restored.reserve(0.002)
    assert ledger.remaining_m == 0


def test_shared_kernel_and_stale_occupancy():
    cards, graph = build_fascia_gun_kit_task()
    assert graph.topological_order() == (
        "place_body",
        "place_ball",
        "place_flat",
        "place_fork",
        "place_bullet",
    )
    poses = {k: PoseEstimate(Transform3D.from_xyz_yaw(0, 0, 0), "base", 0.0001, 0.0001, "obs") for k in cards}
    for i, key in enumerate(graph.topological_order()):
        world = WorldState(poses, TIER0_RGB_POSITION, completed=frozenset(graph.topological_order()[:i]))
        p = SkillProposal(
            "id",
            "code_policy",
            PrimitiveKind.MOVE_FREE,
            key,
            np.zeros((2, 7)),
            0.01,
            0.03,
            ErrorBudget(0.001, 0.001, 0.001, 0.001, 0.001, 0.001),
            0,
            "obs",
            SeatingLevel.L1_PLACED,
        )
        cert = certify_kit_proposal(p, world, graph, cards, JOINT_LIMITS).certificate
        cert.assert_valid(world, "obs", p)
        world.update_pose("body", replace(poses["body"], transform=Transform3D.from_xyz_yaw(0.01, 0, 0)))
        with pytest.raises(ValueError):
            cert.assert_valid(world, "obs")
    with pytest.raises(ValueError):
        build_fascia_gun_kit_task(include_press=True)
    cards, graph = build_fascia_gun_kit_task(include_press=True, capabilities=TIER2_FT_BIMANUAL)
    fit = replace(
        p,
        edge_id="press_body",
        primitive=PrimitiveKind.COMPLIANT_FIT,
        max_tcp_speed_mps=0.002,
        expected_level=SeatingLevel.L2_SEATING_LIKELY,
    )
    for tier in (TIER0_RGB_POSITION, TIER2_FT_BIMANUAL):
        world = WorldState(poses, tier, completed=frozenset({"place_body"}))
        assert certify_kit_proposal(fit, world, graph, cards, JOINT_LIMITS).accepted == tier.has_wrist_ft
