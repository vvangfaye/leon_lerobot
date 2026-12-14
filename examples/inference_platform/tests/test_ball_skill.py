"""P1 offline contracts with real EP8 feedback and synthetic fixture perturbations."""

# ruff: noqa: E402
import math
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from inference_platform.code_policy import BODY_PROGRAM, JOINT_LIMITS, PHASES, CodeProgram, retime
from scipy.spatial.transform import Rotation

HARNESS = Path(__file__).resolve().parents[2] / "robot_harness"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from adapt_code_policy import flange_pose
from head_camera import load
from live_registration import TRAY_REF, TrayOffset, TrayRegistration
from part_spec import PART_SPECS, PartEstimate, SeatingLevel
from residual_model import tool
from skills.ball import (
    BALL,
    DATASET,
    PICK,
    REFERENCE_YAW_DEG,
    assess_ball_seating,
    compile_ball_ep8,
    detect_ball_candidates,
    plan_ball_pick_place,
    validate_ball_episode,
    verify_ball_grip,
)
from tray_scene import TrayScene, check_payload_high_transit


@pytest.fixture(scope="module")
def scene():
    cam = load()
    rim = np.array([cam.pixel_to_plane(*uv, 0.058)[:2] for uv in TRAY_REF])
    # EP81 projected corners and a conservative 4 mm strip around each edge.
    walls = tuple(
        (np.r_[np.minimum(a, b) - 0.004, 0], np.r_[np.maximum(a, b) + 0.004, 0.058])
        for a, b in zip(rim, np.roll(rim, 1, axis=0), strict=True)
    )
    offset = TrayOffset(tuple(rim.mean(axis=0)), -0.007, -0.0096, 1.0)
    reg = TrayRegistration("accepted", 0.4, 3.76, 0.2, offset, cam, "survey", "a" * 64)
    handle = ((-0.435, -0.421, 0), (-0.392, -0.260, 0.060))
    shoulder = ((-0.46, -0.443, 0), (-0.38, -0.401, 0.060))
    return TrayScene(
        reg,
        -0.003,
        walls,
        slots=(("SEATED_VERIFIED", handle), ("EMPTY_VERIFIED", None), ("SEATED_VERIFIED", shoulder)),
        held_part=BALL.grasp.payload_envelope,
    )


@pytest.fixture
def estimate():
    return PartEstimate("ball", (-0.497, 0.010), 0.0276, -49.0, (-49.0,), False, "frame1", "wrist")


def test_part_registry_and_invalid_dimensions(estimate):
    assert set(PART_SPECS) == {"body", "ball"}
    body = PART_SPECS["body"]
    ref = CodeProgram.load(BODY_PROGRAM.with_name("body.ep81.json"))
    assert body.episode == 81 and body.grasp.bite_command_m == ref.segments[1].points[-1, 7]
    assert BALL.episode == 8 and BALL.slot.requires_orientation
    assert BALL.grasp.open_width_m == 0.0576
    assert BALL.grasp.payload_envelope.spheres[0][3] >= 0.025
    for field, value in (
        ("open_width_m", 0.08),
        ("observed_width_range_m", (0.044, 0.041)),
        ("max_width_drift_m", np.nan),
        ("bite_command_m", 0.044),
    ):
        with pytest.raises(ValueError):
            replace(BALL.grasp, **{field: value})
    for field, value in (
        ("observation_id", ""),
        ("center_base_xy", (0, np.nan)),
        ("yaw_deg", None),
        ("orientation_hypotheses", (-49, 131)),
    ):
        with pytest.raises(ValueError):
            replace(estimate, **{field: value})
    with pytest.raises(ValueError):
        replace(BALL.slot, slot_z_m=np.inf)
    with pytest.raises(ValueError):
        replace(BALL, part_id="body")


@pytest.mark.parametrize("shape", ["stem", "hidden", "merged", "clipped"])
def test_black_ball_and_stem(shape):
    image = np.full((480, 640, 3), 240, np.uint8)
    cv2.rectangle(image, (15, 10), (250, 210), (0, 0, 0), -1)
    mask = np.zeros(image.shape[:2], bool)
    mask[:230, :270] = True
    cv2.circle(image, (400, 160), 16, (15, 15, 15), -1)
    if shape != "hidden":
        cv2.rectangle(image, (412, 154), (435, 166), (18, 18, 18), -1)
    if shape == "merged":
        cv2.circle(image, (380, 150), 14, (16, 16, 16), -1)
    if shape == "clipped":
        mask[:, 432:] = True
    (candidate,) = detect_ball_candidates(image, mask)
    assert candidate.center_px == pytest.approx((400, 160), abs=1)
    assert candidate.ambiguous == (shape != "stem")
    assert 0 < candidate.circularity <= 1
    if shape == "stem":
        assert candidate.stem_hypotheses_deg == pytest.approx((0,), abs=1)
    if shape == "hidden":
        assert not candidate.stem_hypotheses_deg
    mask[:] = True
    assert detect_ball_candidates(image, mask) == []


def test_grip_and_honest_seating_levels():
    evidence = {"source_clear": True, "wrist_held": True, "stem_drift_deg": 2.0}
    assert verify_ball_grip(0.0435, 0.0434, **evidence)
    for key, value in (
        ("wrist_held", False),
        ("source_clear", False),
        ("stem_drift_deg", None),
        ("stem_drift_deg", 6.0),
        ("stem_drift_deg", float("nan")),
    ):
        assert not verify_ball_grip(0.0435, 0.0434, **{**evidence, key: value})
    assert not verify_ball_grip(0.0435, 0.0411, **evidence)
    assert not verify_ball_grip(0.032, 0.032, **evidence)
    assert assess_ball_seating(stage_verified=False) is None
    assert (
        assess_ball_seating(stage_verified=True, released=True, independently_confirmed=True)
        == SeatingLevel.L0_STAGE_VERIFIED
    )
    placed = {"stage_verified": True, "released": True, "in_recess": True}
    assert assess_ball_seating(**placed) == SeatingLevel.L1_PLACED
    supported = dict(placed, stem_aligned=True, stable_after_retract=True, height_supported=True)
    assert assess_ball_seating(**supported) == SeatingLevel.L2_SEATING_LIKELY
    assert assess_ball_seating(**supported, independently_confirmed=True) == SeatingLevel.L3_SEATED_VERIFIED
    for key in ("stem_aligned", "stable_after_retract", "height_supported"):
        assert (
            assess_ball_seating(**{**supported, key: False}, independently_confirmed=True)
            == SeatingLevel.L1_PLACED
        )


def test_real_ball_demonstrations():
    with pytest.raises(ValueError, match=r"EP0 f150 J4 margin -1\.84"):
        validate_ball_episode(episode=0)
    states = validate_ball_episode()
    assert states.shape == (440, 8)
    assert np.degrees(states[262, 5] - JOINT_LIMITS[5, 0]) == pytest.approx(2.90, abs=0.01)
    assert np.median(states[202:258, 7]) == pytest.approx(0.04343, abs=1e-5)
    assert np.median(states[120:156, 7]) == pytest.approx(0.05756, abs=1e-5)


def test_ep8_compilation_and_placement_adaptation(scene, estimate):
    states = validate_ball_episode()
    nominal = compile_ball_ep8(scene)
    path = next((DATASET / "data").rglob("*.parquet"))
    adapted = plan_ball_pick_place(estimate, scene, dataset=path)
    np.testing.assert_allclose(nominal.segments[1].points[-1, :7], states[PICK, :7], atol=1e-8)
    picked = adapted.segments[1].points[-1]
    np.testing.assert_allclose(tool(picked), [*estimate.center_base_xy, estimate.z_m], atol=0.00035)
    rotation = flange_pose(picked[:7])[1] @ flange_pose(states[PICK, :7])[1].T
    assert np.degrees(Rotation.from_matrix(rotation).as_rotvec()[2]) == pytest.approx(
        estimate.yaw_deg - REFERENCE_YAW_DEG, abs=0.1
    )
    assert nominal.digest != adapted.digest
    for prog in (nominal, adapted):
        assert prog.task_id == "ball" and prog.source["episode"] == 8
        assert tuple(seg.phase for seg in prog.segments) == PHASES
        assert prog.source["scene_sha256"] == scene.fingerprint
        anchor = prog.start
        for seg in prog.segments:
            _, duration = retime(seg, anchor, anchor, JOINT_LIMITS, lambda: None)
            assert np.isfinite(duration).all()
            margins = scene.validate_stage(prog, seg.phase, anchor, JOINT_LIMITS)
            assert margins["joint_rad"] >= math.radians(2) and margins["clearance_m"] > 0
            if seg.phase == "transfer":
                assert margins["joint_rad"] >= math.radians(3)
                transit = check_payload_high_transit(np.vstack((anchor, seg.points)), scene.to_geometry())
                assert transit.accepted and transit.planned_margin_m > 0
            anchor = seg.points[-1]
        place = tool(prog.segments[4].points[-1])
        np.testing.assert_allclose(place, [-0.35367, -0.34891, 0.06561], atol=0.0002)
        assert prog.segments[5].points[-1, 7] == BALL.grasp.open_width_m
        assert tool(anchor)[2] > 0.17
    args = {"run_id": "run1", "observation_id": "obs1", "part_id": "ball"}
    cert = scene.certify(adapted, "approach", adapted.start, JOINT_LIMITS, **args)
    assert cert.part_id == "ball"
    with pytest.raises(ValueError, match="scene"):
        scene.bump_revision().certify(adapted, "approach", adapted.start, JOINT_LIMITS, **args)
    with pytest.raises(ValueError, match="task_id"):
        scene.certify(adapted, "approach", adapted.start, JOINT_LIMITS, **dict(args, part_id="body"))


def test_reject_previous_two_degree_transfer(scene, monkeypatch):
    from skills import ball

    raised = ball._raised_pose

    def prior_seed(q, z, bounds):
        # Reproduce the original EP8 high solution with only the shared 2 degree margin.
        return raised(q, z, bounds + np.radians([-1.0, 1.0]))

    monkeypatch.setattr(ball, "_raised_pose", prior_seed)
    with pytest.raises(ValueError, match="ball transfer joint margin below 3 degrees"):
        compile_ball_ep8(scene)


def test_refuse_ambiguous_missing_or_obstructed_scene(scene, estimate):
    with pytest.raises(ValueError, match="visual disambiguation"):
        plan_ball_pick_place(replace(estimate, ambiguous=True), scene)
    with pytest.raises(ValueError, match="payload"):
        compile_ball_ep8(scene.bump_revision(held_part=None))
    with pytest.raises(ValueError, match="seated body"):
        compile_ball_ep8(scene.bump_revision(slots=()))
    blocked = scene.bump_revision(
        slots=(("SEATED_VERIFIED", ((-0.40, -0.40, 0.01), (-0.34, -0.31, 0.09))), scene.slots[1])
    )
    with pytest.raises(ValueError, match="high transit|swept"):
        compile_ball_ep8(blocked)


def test_ep8_head_frame_with_other_parts_and_tray_mask():
    import json

    import av
    from prepare_demos import episode_metadata

    meta = episode_metadata(DATASET, BALL.episode)
    info = json.loads((DATASET / "meta/info.json").read_text())
    camera = "observation.images.head"
    key = "videos/" + camera
    path = DATASET / info["video_path"].format(
        video_key=camera, chunk_index=meta[key + "/chunk_index"], file_index=meta[key + "/file_index"]
    )
    t = meta[key + "/from_timestamp"]
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        container.seek(int(t / stream.time_base), stream=stream, backward=True)
        frame = next(f for f in container.decode(stream) if float(f.time) + 0.5 / info["fps"] >= t)
        image = frame.to_ndarray(format="bgr24")
    mask = np.ones(image.shape[:2], bool)
    mask[60:295, 730:1090] = False  # all four black heads, excluding the packaging and arm
    (candidate,) = detect_ball_candidates(image, mask)
    assert candidate.center_px == pytest.approx((1005, 121), abs=2)
    assert candidate.stem_hypotheses_deg == pytest.approx((148,), abs=3)
    assert not candidate.ambiguous
