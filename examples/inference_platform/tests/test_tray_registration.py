"""Analytic EP81/live pinhole views and independent bounds on the transformed fixture."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

HARNESS = Path(__file__).resolve().parents[2] / "robot_harness"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

import live_registration as reg  # noqa: E402
from head_camera import HeadCamera, load  # noqa: E402


@pytest.fixture
def scene():
    camera = load()
    axis = np.array([1., -2., .5])
    turn = Rotation.from_rotvec(np.deg2rad(3.76) * axis / np.linalg.norm(axis)).as_matrix()
    live_camera = HeadCamera(turn @ camera.rotation, camera.position + [.004, -.003, .006], camera.focal)

    def live_pixels(points):
        return (np.array([live_camera.project(p) for p in points]) - [reg.CROP_X, 0]) / reg.SCALE

    # Same physical fasteners in each view. Include both table and raised mounting plates.
    fixed = np.array([[u, v] for u in [270, 370, 780, 990] for v in [150, 450, 605]])
    z = np.resize([-.003, .019, .025], len(fixed))
    anchors = [camera.pixel_to_plane(*uv, h) for uv, h in zip(fixed, z, strict=True)]
    centre = np.array([-.380, -.350, .058])
    corners = centre + [[-.07, -.11, 0], [.07, -.11, 0], [.07, .11, 0], [-.07, .11, 0]]
    yaw = Rotation.from_euler("z", 1., degrees=True)

    def moved(points):
        return yaw.apply(points - centre) + centre + [-.007, -.0096, 0]

    measurements = dict(fixed_ref_px=fixed, fixed_live_px=live_pixels(anchors), fixed_z_m=z,
                        tray_ref_px=np.array([camera.project(p) for p in corners]), tray_live_px=live_pixels(moved(corners)))
    return camera, measurements, centre, moved, live_pixels


def test_camera_pose_and_tray_motion_recovered_independently(scene):
    cam, data, pivot, _, _ = scene
    result = reg.register_tray(cam, **data)
    assert result.accepted, result.reason
    assert result.camera_rms_px < 1e-6 and result.box_rms_mm < 1e-6
    assert result.camera_turn_deg == pytest.approx(3.76, abs=1e-6)
    o = result.offset
    np.testing.assert_allclose(o.pivot_xy_m, pivot[:2], atol=1e-8)
    np.testing.assert_allclose([o.dx_m, o.dy_m, o.dyaw_deg], [-.007, -.0096, 1.], atol=1e-7)

    # Change only the box observations. The estimated camera remains identical.
    still = [cam.pixel_to_plane(*uv, .058) for uv in data["tray_ref_px"]]
    stationary = reg.register_tray(cam, **{**data, "tray_live_px": scene[4](still)})
    assert stationary.accepted and stationary.camera_rms_px == result.camera_rms_px
    assert stationary.camera_turn_deg == result.camera_turn_deg
    np.testing.assert_allclose([stationary.offset.dx_m, stationary.offset.dy_m, stationary.offset.dyaw_deg], 0, atol=1e-7)


def test_measured_rms_uses_all_pairs_and_native_pixel_units(scene):
    cam, data, _, _, _ = scene
    data["fixed_live_px"][0] += [3, -4]
    data["tray_live_px"][1] += [.5, .25]
    result = reg.register_tray(cam, **data)
    assert result.accepted, result.reason
    assert .5 < result.camera_rms_px < 1.5
    assert 0 < result.box_rms_mm < 2
    strict = reg.register_tray(cam, **data, max_camera_rms_px=result.camera_rms_px / 2)
    assert not strict.accepted and strict.offset is None
    assert strict.camera_rms_px == result.camera_rms_px and strict.box_rms_mm is None


def test_fixture_dominated_legacy_fit_hides_motion(scene):
    cam, data, centre, moved, live_pixels = scene
    surface = np.array([centre + [x, y, 0] for x in np.linspace(-.07, .07, 9) for y in np.linspace(-.11, .11, 9)])
    ref = np.vstack((data["fixed_ref_px"], [cam.project(p) for p in surface], data["tray_ref_px"]))
    live = np.vstack((data["fixed_live_px"], live_pixels(moved(surface)), data["tray_live_px"]))
    mixed, _, _ = reg.fit(live * reg.SCALE + [reg.CROP_X, 0], ref, cam.focal)
    mapped = reg.live_to_ep81(data["tray_live_px"], mixed)
    apparent = [cam.pixel_to_plane(*a, .058) - cam.pixel_to_plane(*b, .058)
                for a, b in zip(mapped, data["tray_ref_px"], strict=True)]
    assert np.linalg.norm(np.mean(apparent, axis=0)) < .002
    offset = reg.register_tray(cam, **data).offset
    assert np.hypot(offset.dx_m, offset.dy_m) > .011


@pytest.mark.parametrize(("fault", "reason"), [
    ("few", "at least six"), ("line", "spread"), ("duplicate", "duplicate"),
    ("mixed", "overlaps"), ("bad_anchor", "camera reprojection"), ("bad_corner", "rigid-fit"),
    ("missing_corner", "four distinct"), ("reversed", "corner order"), ("tiny", "corner spread"),
    ("nan", "invalid fixed"), ("height", "height"), ("infinite_gate", "RMS gate"),
])
def test_rejection_never_exposes_an_applicable_offset(scene, fault, reason):
    cam, data, _, _, _ = scene
    if fault == "few":
        for key in ("fixed_ref_px", "fixed_live_px", "fixed_z_m"):
            data[key] = data[key][:5]
    elif fault == "line":
        data["fixed_ref_px"] = np.column_stack((np.linspace(250, 1050, 12), np.full(12, 500)))
    elif fault == "duplicate":
        data["fixed_live_px"][1] = data["fixed_live_px"][0]
    elif fault == "mixed":
        data["fixed_live_px"][0] = data["tray_live_px"].mean(0)
    elif fault == "bad_anchor":
        data["fixed_live_px"][0] += [28, -8]
    elif fault == "bad_corner":
        data["tray_live_px"][1] += [14, 0]
    elif fault == "missing_corner":
        data["tray_ref_px"] = data["tray_ref_px"][:3]
    elif fault == "reversed":
        data["tray_live_px"] = data["tray_live_px"][::-1]
    elif fault == "tiny":
        data["tray_ref_px"] = data["tray_ref_px"].mean(0) + .01 * data["tray_ref_px"]
    elif fault == "nan":
        data["fixed_live_px"][0, 1] = np.nan
    elif fault == "height":
        data["fixed_z_m"][0] = 1.
    else:
        data["max_box_rms_mm"] = np.inf
    result = reg.register_tray(cam, **data)
    assert not result.accepted and result.offset is None
    assert reason in result.reason
    if fault == "bad_corner":
        assert result.camera_rms_px < 1e-6 and result.box_rms_mm > 2
    with pytest.raises(ValueError, match="registration rejected"):
        reg.transform_tray_obstacles(result, np.zeros((4, 2, 3)))


def test_rotated_bounds_enclose_all_wall_and_foam_vertices(scene):
    cam, data, _, moved, _ = scene
    registration = reg.register_tray(cam, **data)
    walls = np.array([[[-.50, -.47, .022], [-.48, -.22, .034]], [[-.35, -.47, .022], [-.33, -.22, .060]],
                      [[-.48, -.24, .022], [-.35, -.22, .034]], [[-.48, -.47, .022], [-.35, -.45, .034]]])
    foam = np.array([[[-.42, -.42, .018], [-.39, -.39, .052]]])
    original = walls.copy()
    result = reg.transform_tray_obstacles(registration, walls, foam)
    assert len(result) == 5 and np.array_equal(walls, original)
    for idx, (lo, hi) in enumerate(np.concatenate((walls, foam))):
        hi = hi.copy()
        if idx < 4:
            hi[2] = max(.058, hi[2])
        vertices = np.array(list(itertools.product(*zip(lo, hi, strict=True))))
        transformed = moved(vertices)
        np.testing.assert_allclose(result[idx], [transformed.min(0), transformed.max(0)], atol=1e-9)
    assert reg.transform_tray_obstacles(registration, walls) == result[:4]
    with pytest.raises(ValueError, match="empty obstacle"):
        reg.transform_tray_obstacles(registration, walls[:, ::-1])


def test_transit_sag_and_measured_floor_are_separate():
    check = reg.check_high_transit([.130, .115], measured_tip_z_m=[.108, .100])
    assert check.accepted and check.planned_margin_m == pytest.approx(0) and check.measured_margin_m == 0
    old = reg.check_high_transit([.10479])
    assert not old.accepted and old.measured_margin_m is None
    breach = reg.check_high_transit([.130, .120], measured_tip_z_m=[.107, .09772, .105])
    assert not breach.accepted and breach.measured_margin_m == pytest.approx(-.00228)
    assert not reg.check_high_transit([.135], obstacle_top_z_m=.115).accepted
    for invalid in ([], [np.nan], [np.inf], [[.130, .120]]):
        with pytest.raises(ValueError):
            reg.check_high_transit(invalid)
    with pytest.raises(ValueError):
        reg.check_high_transit([.12], sag_allowance_m=-.02)


def test_offline_cli_report_and_failure_exit(scene, tmp_path, monkeypatch, capsys):
    _, data, _, _, _ = scene
    path = tmp_path / "landmarks.json"
    monkeypatch.setattr(sys, "argv", ["live_registration.py", "--tray-landmarks", str(path)])
    for good in (True, False):
        if not good:
            data["tray_live_px"][0, 0] += 25
        path.write_text(json.dumps({k: v.tolist() for k, v in data.items()}))
        if good:
            reg.main()
        else:
            with pytest.raises(SystemExit) as exc:
                reg.main()
            assert exc.value.code == 1
        report = json.loads(capsys.readouterr().out)
        assert report["accepted"] is good and (report["offset"] is not None) is good
