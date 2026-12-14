"""Offline 58 mm fixture, archived can1 endpoints, and immutable ticket bindings."""

# ruff: noqa: E402  (standalone harness modules require the path setup below)
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from inference_platform.code_policy import JOINT_LIMITS
from scipy.spatial.transform import Rotation

HARNESS = Path(__file__).resolve().parents[2] / "robot_harness"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from head_camera import load
from live_registration import CROP_X, SCALE, TRAY_REF, TrayOffset, register_tray
from residual_model import Budget, Geometry, validate_candidate
from seating import lowest_tip
from stage_program import check, hold_program
from tray_scene import PayloadEnvelope, RegistrationBundle, SlotStatus, TrayScene, check_payload_high_transit

# safety_config_20261211.json and c8b3bd9a session.history[1], back_high_1_telemetry.end.
WALLS = (
    ((-0.50228, -0.47134, 0.022), (-0.48363, -0.22314, 0.034)),
    ((-0.34437, -0.47686, 0.022), (-0.32572, -0.22866, 0.034)),
    ((-0.48398, -0.23865, 0.022), (-0.33572, -0.22349, 0.034)),
    ((-0.49228, -0.47651, 0.022), (-0.34402, -0.46135, 0.034)),
)
TRANSFER = np.array(
    [0.875038274, 0.901008773, -0.122085781, 0.920922980, -0.402263486, -0.423155077, 1.200367646, 0.039096]
)
RETURN = np.array(
    [0.651147437, 1.095124292, 0.196628794, 0.531923996, -0.240000225, -0.214500965, 1.253931801, 0.018034]
)
HIGH = np.r_[np.zeros(7), 0.04]


@pytest.fixture
def tray():
    camera = load()
    pivot = np.mean([camera.pixel_to_plane(*uv, 0.058)[:2] for uv in TRAY_REF], axis=0)
    offset = TrayOffset(tuple(pivot), -0.007, -0.0096, 1.0)
    reg = RegistrationBundle("accepted", 0.5, 3.76, 0.3, offset, camera, "survey", "a" * 64)
    return TrayScene(reg, -0.003, WALLS)


def test_native_live_projection_and_bundle():
    camera = load()
    fixed = np.array([[x, y] for x in (275, 380, 835, 990) for y in (180, 445, 595)])
    turn = Rotation.from_euler("x", 3.76, degrees=True).as_matrix()
    moved = replace(
        camera, rotation=turn @ camera.rotation, position=camera.position + [0.004, -0.003, 0.006]
    )

    def observed(uv, z):
        return (moved.project(camera.pixel_to_plane(*uv, z)) - [CROP_X, 0]) / SCALE

    z = np.resize([-0.003, 0.019, 0.025], len(fixed))
    data = {
        "fixed_ref_px": fixed,
        "fixed_z_m": z,
        "tray_ref_px": TRAY_REF,
        "fixed_live_px": [observed(p, h) for p, h in zip(fixed, z, strict=True)],
        "tray_live_px": [observed(p, 0.058) for p in TRAY_REF],
    }
    reg = register_tray(camera, observation_id="frame-1", **data)
    assert reg.accepted and reg.observation_id == "frame-1" and len(reg.calibration_sha256) == 64
    assert reg.camera_turn_deg == pytest.approx(3.76, abs=1e-6)
    for h in (-0.003, 0.022, 0.058):
        xyz = camera.pixel_to_plane(770, 222, h)
        uv = observed((770, 222), h)
        np.testing.assert_allclose(reg.live_camera.pixel_to_plane(*uv, h), xyz, atol=1e-8)
        np.testing.assert_allclose(reg.live_camera.project(xyz), uv, atol=1e-6)
    data["tray_live_px"][0] += [20, 0]
    rejected = register_tray(camera, **data)
    assert rejected.live_camera is None and not rejected.accepted
    with pytest.raises(ValueError, match="registration rejected"):
        TrayScene(rejected, -0.003, WALLS)


def test_transformed_scene_occupancy_and_payload(tray):
    foam = ((-0.42, -0.405, 0.008), (-0.401, -0.395, 0.052))
    high = ((-0.38, -0.36, 0.01), (-0.37, -0.34, 0.112))
    seated = ((-0.40, -0.32, 0.02), (-0.38, -0.31, 0.055))
    part = PayloadEnvelope(((0, 0.04, 0, 0.009), (0, -0.07, 0.03, 0.015)))
    updated = tray.bump_revision(
        partitions=[foam],
        held_part=part,
        slots=[("PLACED_UNVERIFIED", high), (SlotStatus.SEATED_VERIFIED, seated), ("EMPTY_VERIFIED", None)],
    )
    g = updated.to_geometry()
    assert tray.revision == 0 and updated.revision == 1 and len(tray.to_geometry().boxes) == 4
    assert [hi[2] for _, hi in g.boxes] == [0.058] * 4 + [0.052, 0.112, 0.055]
    assert g.payload_spheres == part.spheres and not updated.to_geometry(loaded=False).payload_spheres
    pivot = np.array(tray.registration.offset.pivot_xy_m)
    rot = Rotation.from_euler("z", 1, degrees=True).as_matrix()[:2, :2]
    for nominal, actual in zip((*WALLS, foam, high, seated), g.boxes, strict=True):
        expected = rot @ (np.mean(nominal, axis=0)[:2] - pivot) + pivot + [-0.007, -0.0096]
        np.testing.assert_allclose(np.mean(actual, axis=0)[:2], expected)
    assert check_payload_high_transit(HIGH[None], g).required_measured_z_m == pytest.approx(0.127)
    for status in (SlotStatus.UNKNOWN, SlotStatus.BLOCKED, SlotStatus.PLACED_UNVERIFIED):
        with pytest.raises(ValueError, match="occupancy"):
            tray.bump_revision(slots=[(status, None)])


@pytest.mark.parametrize(("sample", "mm"), [(TRANSFER, 92.89), (RETURN, 97.72)])
def test_trial1_and_return_violations(tray, sample, mm):
    g = tray.to_geometry()
    assert lowest_tip(sample, sample[7], g) * 1000 == pytest.approx(mm, abs=0.01)
    result = check_payload_high_transit(HIGH[None], g, measured=sample[None])
    assert not result.accepted and result.measured_margin_m * 1000 == pytest.approx(mm - 100, abs=0.01)
    assert not check_payload_high_transit(sample[None], g).accepted


def test_only_payload_breaches_high_transit(tray):
    # At zero joints +X of the tool points up. Construct two payloads of known bottom height.
    from residual_model import tool

    for bottom, planned_ok, measured_ok in ((0.116, True, True), (0.114, False, True), (0.099, False, False)):
        payload = PayloadEnvelope(((bottom + 0.01 - tool(HIGH)[2], 0, 0, 0.01),))
        assert payload.lowest_z(HIGH[:7]) == pytest.approx(bottom)
        result = check_payload_high_transit(
            HIGH[None], tray.bump_revision(held_part=payload).to_geometry(), measured=HIGH[None]
        )
        assert result.accepted == planned_ok
        assert (result.measured_margin_m >= 0) == measured_ok


def test_shifted_58mm_release_and_retract_rejected(tray):
    # c8b3bd9a descent.json, original place, release, first retract edge.
    place = np.array(
        [0.824897296, 1.041702440, -0.106961355, 0.842535126, -0.358816434, -0.433423150, 1.243650785, 0.0315]
    )
    opened = np.r_[place[:7], 0.060]
    retract = np.array(
        [0.826731762, 1.038481933, -0.104176658, 0.830888317, -0.353277195, -0.435336916, 1.260533533, 0.060]
    )
    for phase, start, end in (("release", place, opened), ("retract", opened, retract)):
        budget = Budget(start, start, phase)
        validate_candidate(end[None], end[None], JOINT_LIMITS, Geometry(-0.003, WALLS), budget)
        with pytest.raises(ValueError, match="swept"):
            validate_candidate(end[None], end[None], JOINT_LIMITS, tray.to_geometry(), budget)


def test_certificate_binds_all_inputs(tray, tmp_path):
    document, _ = hold_program(HIGH, hold_jaw=0.04, release_jaw=0.06)
    program = check(document, path=tmp_path / "test.json")
    args = {"run_id": "r1", "observation_id": "o1", "part_id": "body"}
    cert = tray.certify(program, "approach", HIGH, JOINT_LIMITS, **args)
    args.update(phase="approach", program_sha256=program.digest, start_state=HIGH)
    cert.assert_valid(tray, **args)
    assert dict(cert.min_margins)["joint_rad"] > math.radians(2)
    for field in args:
        with pytest.raises(ValueError, match="stale"):
            cert.assert_valid(tray, **{**args, field: HIGH + 1e-6 if field == "start_state" else "other"})
    for changed in (
        tray.bump_revision(),
        replace(tray, registration=replace(tray.registration, calibration_sha256="f" * 64)),
        replace(tray, clearance_m=0.003),
    ):
        with pytest.raises(ValueError, match="stale"):
            cert.assert_valid(changed, **args)
    with pytest.raises(ValueError, match="margins"):
        replace(cert, min_margins=()).assert_valid(tray, **args)


def test_payload_overhang_triggers_height_check_when_tcp_misses_wall(tray, tmp_path):
    from adapt_code_policy import flange_pose
    from residual_model import tool

    start = np.array([0.67, 1.10, 0.21, 0.61, -0.27, -0.51, 1.43, 0.04])
    doc, _ = hold_program(start, hold_jaw=0.04, release_jaw=0.06)
    for stage in doc["segments"][2:]:
        stage["points"][0][0] += 0.01
    prog = check(doc, path=tmp_path / "lift.json")
    with pytest.raises(ValueError, match="missing held payload"):
        tray.validate_stage(prog, "lift", start, JOINT_LIMITS)
    # TCP stays between the rails. A laterally projecting payload sweeps over the first wall.
    offset = flange_pose(start[:7])[1].T @ (np.array([-0.50, -0.36, 0.088]) - tool(start))
    loaded = tray.bump_revision(held_part=PayloadEnvelope(((*offset, 0.005),)))
    with pytest.raises(ValueError, match="high transit"):
        loaded.validate_stage(prog, "lift", start, JOINT_LIMITS)
