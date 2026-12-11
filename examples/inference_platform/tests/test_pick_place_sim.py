"""Replay the planned pick-and-place in MuJoCo with the measured gun at the live pose.

Needs MuJoCo and the official NERO model under ``outputs/``; both are outside the repository.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from inference_platform.code_policy import BODY_PROGRAM, CodeProgram

mujoco = pytest.importorskip("mujoco", reason="MuJoCo is not installed")
if not hasattr(mujoco, "MjModel"):
    # ``examples/robot_harness/mujoco`` is a namespace package once the harness is on sys.path.
    pytest.skip("the importable 'mujoco' module is not the MuJoCo package", allow_module_level=True)

HARNESS = Path(__file__).resolve().parents[2] / "robot_harness"
MUJOCO = HARNESS / "mujoco"
for directory in (HARNESS, MUJOCO):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from environment import NeroSim  # noqa: E402
from fetch_assets import DEFAULT_OUTPUT  # noqa: E402
from gun_pose import GUN_POSES, ORIGIN_FROM_FREE, gun_frame, load_gun_poses  # noqa: E402
from plan_pick_place import GRASP_FROM_FREE, plan  # noqa: E402
from scene import GUN_HANDLE_SEGMENTS, SceneLayout, build_scene  # noqa: E402
from simulate import replay  # noqa: E402

MODEL = DEFAULT_OUTPUT / "nero.xml"
REFERENCE = BODY_PROGRAM.with_name("body.ep81.json")
pytestmark = pytest.mark.skipif(
    not MODEL.exists() or not REFERENCE.exists() or not GUN_POSES.exists(),
    reason="the NERO model, the EP81 program or the measured gun poses are missing",
)


def live_layout() -> SceneLayout:
    """The measured gun lying where the head camera saw it, origin at the grasp point."""
    gun = gun_frame(load_gun_poses()["live"])
    axis = np.array([math.cos(math.radians(gun[2])), math.sin(math.radians(gun[2]))])
    grasp = np.array(gun[:2]) + (ORIGIN_FROM_FREE - GRASP_FROM_FREE) * axis
    return replace(
        SceneLayout(),
        gun_xy=(float(grasp[0]), float(grasp[1])),
        gun_yaw=math.radians(gun[2]),
        gun_model="measured",
        exclude_link5_link7=True,
    )


@pytest.fixture(scope="module")
def planned(tmp_path_factory) -> CodeProgram:
    program = CodeProgram.load(REFERENCE)
    poses = load_gun_poses()
    document, _ = plan(program, gun_frame(poses["ep81"]), gun_frame(poses["live"]), start=program.start[:7])
    path = tmp_path_factory.mktemp('planned') / 'planned_pick_place.json'
    path.write_text(json.dumps(document, allow_nan=False))
    return CodeProgram.load(path)


def test_measured_gun_tapers_and_reaches_the_free_end(tmp_path) -> None:
    layout = live_layout()
    assert layout.gun_model == "measured" and layout.exclude_link5_link7
    sim = NeroSim(build_scene(MODEL, tmp_path / "scene.xml", layout=layout))
    try:
        radii = [sim.model.geom(f"gun_handle_{index}").size[0] for index in range(len(GUN_HANDLE_SEGMENTS))]
        assert radii == sorted(radii, reverse=True)  # thick at the body, thin at the free end
        assert GUN_HANDLE_SEGMENTS[-1][1] == pytest.approx(GRASP_FROM_FREE)  # the origin is the grasp point
        # The gun rests on the tabletop. Its centre of mass lies beyond the body, so it tips onto
        # the handle and the grasp point settles a few millimetres below the body's mid-height.
        sim.reset(np.r_[CodeProgram.load(REFERENCE).start[:7], 0.04], settle=1.0)
        snapshot = sim.snapshot()
        assert "gun:table" in snapshot["contacts"]
        assert snapshot["gun_tilt_deg"] < 5.0
        assert layout.table_z + 0.018 < snapshot["gun_m"][2] < layout.table_z + 0.026
    finally:
        sim.close()


def test_excluding_link5_link7_removes_the_permanent_contact(tmp_path) -> None:
    program = CodeProgram.load(REFERENCE)
    contacts = []
    for exclude in (False, True):
        sim = NeroSim(build_scene(MODEL, tmp_path / f"scene_{exclude}.xml", layout=replace(live_layout(), exclude_link5_link7=exclude)))
        try:
            sim.reset(program.start, settle=0)
            contacts.append("arm:arm" in sim.contacts())
        finally:
            sim.close()
    assert contacts == [True, False]


def test_planned_program_picks_and_places_the_box_gun_at_the_live_pose(planned, tmp_path) -> None:
    layout = replace(live_layout(), gun_model="box")
    sim = NeroSim(build_scene(MODEL, tmp_path / "scene.xml", layout=layout))
    try:
        report = replay(sim, planned, tmp_path, images=False, movie=False)
    finally:
        sim.close()
    assert report["error"] is None
    assert report["fk"]["max_flange_position_error_m"] < 0.001
    assert report["first_fixture_collision"] is None
    assert all(report["checks"].values()), report["checks"]
    assert report["success"]
    assert report["simulated_lift_m"] > 0.05


@pytest.mark.xfail(
    strict=True,
    reason=(
        "the measured gun droops in the jaws: its handle is modelled as round cylinders and its centre "
        "of mass lies 37 mm behind the grasp point, so it tilts from 6 to 53 degrees during the transfer "
        "and is levered out on the tray rail (2026-12-09; the real robot placed the gun with this program)"
    ),
)
def test_planned_program_picks_and_places_the_measured_gun(planned, tmp_path) -> None:
    layout = live_layout()
    sim = NeroSim(build_scene(MODEL, tmp_path / "scene.xml", layout=layout))
    try:
        report = replay(sim, planned, tmp_path, images=False, movie=False)
    finally:
        sim.close()
    assert report["error"] is None
    assert report["fk"]["max_flange_position_error_m"] < 0.001
    assert report["first_fixture_collision"] is None
    assert all(report["checks"].values()), report["checks"]
    assert report["success"]
