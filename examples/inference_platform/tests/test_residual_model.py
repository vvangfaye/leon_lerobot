"""Free-space estimates, conditional interval certificates and sweep checks."""
import json
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from inference_platform.code_policy import BODY_PROGRAM, JOINT_LIMITS, CodeProgram
from scipy.spatial.transform import Rotation

HARNESS = Path(__file__).resolve().parents[2] / "robot_harness"
for directory in (HARNESS, HARNESS / "mujoco"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
from adapt_code_policy import flange_pose, solve_near
from gun_pose import gun_frame, load_gun_poses
from plan_pick_place import plan
from residual_model import (Budget, Geometry, Sample, ShapingOptions, fingertip_offsets, fit_residual_profile,
                            predict_residual, shape_free_path, shape_transfer, tcp_jacobian, terminal_direction,
                            tool, validate_candidate)
from scene import SceneLayout, _tray

Q=np.array([.67,1.10,.21,.61,-.27,-.51,1.43])
G=Geometry(-.5)
START=np.r_[Q,.04]
B=Budget(START,START,"transfer")
ROWS=np.tile(START,(9,1))
ROWS[:,0]+=np.linspace(0,.04,9)
D=np.radians(np.full(7,1.))


def estimate():
    e=predict_residual(Q,D,"held")
    return replace(e,predicted_delta_rad=np.radians([.1,.05,0.,.2,0.,0.,.1]),uncertainty_rad=np.radians(np.full(7,.04)))


def test_fit_separates_load_bias_and_hysteresis():
    samples=[]
    for load,bias in [("held",.4),("empty",.1)]:
        for i in range(40):
            direction=D*(-1 if i%2 else 1)
            r=np.zeros(7);r[1]=bias;r[3]=-.3*np.sign(direction[3])
            samples.append(Sample(load,str(i),"transfer",Q,Q+.01,Q+.01+np.radians(r),direction,load,"fresh_free_motion"))
    baseline=fit_residual_profile(samples)
    for quality in ("stale","contact","grip_lost","recovery_proxy","hold"):
        samples.append(replace(samples[0],observation_id=quality,q_obs=Q+1,quality=quality))
    samples.extend([replace(samples[0],q_obs=Q+1),replace(samples[0],observation_id="release",phase="release",q_obs=Q+1)])
    fitted=fit_residual_profile(samples)
    held=predict_residual(Q,D,"held",fitted)
    reverse=predict_residual(Q,-D,"held",fitted)
    assert np.allclose(held.bias_rad,predict_residual(Q,D,"held",baseline).bias_rad)
    assert held.predicted_delta_rad[1]>0 and reverse.predicted_delta_rad[1]>0
    assert np.degrees(held.bias_rad[1]-predict_residual(Q,D,"empty",fitted).bias_rad[1])>.25
    assert held.directional_rad[3]<0<reverse.directional_rad[3]
    assert predict_residual(Q,np.zeros(7),"held",fitted).directional_rad.tolist()==[0.]*7
    assert terminal_direction(np.array([Q,Q+D,Q+D-.02*D])).tolist()==[0.]*7


@pytest.mark.parametrize("mode",["preload_return","endpoint_offset"])
def test_shaping_contract_and_fk(mode):
    est=estimate()
    out=shape_free_path(ROWS,est,JOINT_LIMITS,G,B,mode)
    assert out.accepted,out.reason
    assert np.any(out.rows!=ROWS) and np.max(abs(out.rows[:,:7]-ROWS[:,:7]))<=math.radians(.2)
    assert np.array_equal(out.rows[:,7],ROWS[:,7])
    assert np.array_equal(out.rows[-1],ROWS[-1])==(mode=="preload_return")
    assert max(np.linalg.norm(tool(a)-tool(b)) for a,b in zip(out.rows,ROWS))<=.002
    q=ROWS[-1,:7]; d=np.linspace(-1,1,7)*1e-5
    assert np.allclose(tool(q+d)-tool(q),tcp_jacobian(q)@d,atol=1e-9)
    near=shape_free_path(ROWS,est,JOINT_LIMITS,replace(G,near_contact=True),B,mode)
    if near.accepted:
        assert max(abs(tool(a)[2]-tool(b)[2]) for a,b in zip(near.rows,ROWS))<=1e-7
    used=shape_free_path(ROWS,est,JOINT_LIMITS,G,replace(B,visual_lead_m=.0019),mode)
    assert used.accepted and max(np.linalg.norm(tool(a)-tool(b)) for a,b in zip(used.rows,ROWS))<=.0001+1e-12


@pytest.mark.parametrize("failure",["empty","hard","soft","entry","step","hold","release","table","fixture","nan","interval"])
def test_unsafe_candidates_rejected(failure):
    rows=ROWS.copy(); limits=JOINT_LIMITS.copy(); b=B; g=G; est=estimate()
    if failure=="empty":limits[0]=[3,4]
    if failure=="hard":limits[0,1]=Q[0]-.001
    if failure=="soft":limits[0,1]=rows[-1,0]+.0001
    if failure=="entry":b=replace(b,measured_start=START+np.r_[.04,np.zeros(7)])
    if failure=="step":rows[-1,1]+=.089
    if failure=="hold":rows[-1,7]=.041
    if failure=="release":b=replace(b,phase="release")
    if failure=="table":g=Geometry(.10)
    if failure=="fixture":
        p=tool(Q);g=replace(g,boxes=((p-.001,p+.001),))
    if failure=="nan":rows[-1,1]=np.nan
    if failure=="interval":est=replace(est,uncertainty_rad=np.full(7,math.radians(.8)))
    out=shape_free_path(rows,est,limits,g,b)
    assert not out.accepted and out.rows is None and out.reason


def test_return_mode_does_not_claim_to_cancel_constant_deadband():
    q=Q.copy();est=estimate()
    err=np.zeros(7);err[3]=math.radians(.871)
    out=shape_free_path(ROWS,replace(est,predicted_delta_rad=err),JOINT_LIMITS,G,B,"preload_return")
    assert not out.accepted and "0.8" in out.reason
    release=np.tile(START,(3,1));release[:,7]=[.04,.047,.046]
    with pytest.raises(ValueError,match="release"):
        validate_candidate(release,release,JOINT_LIMITS,G,replace(B,phase="release"))


@pytest.fixture(scope="module")
def desktop():
    """Use the four exterior scene rails, transformed into base-frame AABBs."""
    layout = SceneLayout()
    world = ET.Element("worldbody")
    _tray(world, layout)
    rotation = Rotation.from_euler("z", layout.tray_yaw).as_matrix()
    boxes = []
    for rail in world.findall("./body/geom"):
        if rail.attrib["name"].startswith(("tray_end_", "tray_side_")):
            center = np.r_[layout.tray_xy, layout.tray_floor_z] + rotation @ np.fromstring(rail.attrib["pos"], sep=" ")
            extent = abs(rotation) @ np.fromstring(rail.attrib["size"], sep=" ")
            boxes.append((center - extent, center + extent))
    assert len(boxes) == 4
    return Geometry(layout.table_z, tuple(boxes))


@pytest.fixture(scope="module")
def desktop_programs():
    path = BODY_PROGRAM.with_name("body.ep81.json")
    reference = CodeProgram.load(path)
    document, _ = plan(reference, gun_frame(load_gun_poses()["ep81"]), (-.3629, -.0947, 23.9),
                       start=reference.start[:7])
    return {"ep81": json.loads(path.read_bytes()), "live_pose": document}


@pytest.mark.parametrize("program_name", ["ep81", "live_pose"])
def test_desktop_nominal_phases_and_per_axis_preload(program_name, desktop_programs, desktop):
    document = desktop_programs[program_name]
    anchor = np.array(document["start"])
    for segment in document["segments"]:
        rows = np.array(segment["points"])
        validate_candidate(rows, rows, JOINT_LIMITS, desktop, Budget(anchor, anchor, segment["phase"]))
        anchor = rows[-1]
    if program_name == "live_pose":
        grasp = np.array(document["segments"][1]["points"][-1])
        assert desktop.clearance(grasp[:7], grasp[7]) + desktop.clearance_m == pytest.approx(.0067, abs=.0001)

    anchor = np.array(document["segments"][2]["points"][-1])
    nominal = np.array(document["segments"][3]["points"])
    direction = terminal_direction(np.vstack((anchor, nominal)))
    if program_name == "live_pose":
        assert np.degrees(direction[3]) == pytest.approx(-50.8, abs=.1)
    estimate = predict_residual(nominal[-1, :7], direction, "held")
    worst = abs(estimate.predicted_delta_rad) + estimate.uncertainty_rad
    assert np.degrees(worst[3]) == pytest.approx(.9605)
    assert np.all(np.delete(worst, 3) <= math.radians(.75))

    shaped = shape_transfer(document, JOINT_LIMITS, ShapingOptions(desktop, "preload_return"))
    assert shaped["source"]["feedforward_reason"] == "certified axes only; nominal held on uncertified axes [J4]"
    rows = np.array(shaped["segments"][3]["points"])
    # The optional bridge stays on the original entry line.
    assert np.max(abs(rows[0, :7] - anchor[:7])) <= math.radians(2)
    shaped_nominal_rows = rows[-len(nominal):]
    np.testing.assert_array_equal(shaped_nominal_rows[:, 3], nominal[:, 3])
    np.testing.assert_array_equal(rows[-1], nominal[-1])
    assert np.all(np.max(abs(shaped_nominal_rows[:, [0, 1, 2, 4, 5, 6]] - nominal[:, [0, 1, 2, 4, 5, 6]]), axis=0) > 0)
    with pytest.raises(ValueError, match="cannot certify 0.8 degree gate"):
        shape_transfer(document, JOINT_LIMITS, ShapingOptions(desktop, "endpoint_offset"))


def test_desktop_rejects_actual_table_and_rail_incursions(desktop_programs, desktop):
    segments = desktop_programs["live_pose"]["segments"]
    grasp = np.array(segments[1]["points"][-1])
    p, r = flange_pose(grasp[:7])
    below_table, *_ = solve_near(grasp[:7], p - [0., 0., .008], r, JOINT_LIMITS)
    rows = np.array([np.r_[below_table, grasp[7]]])
    with pytest.raises(ValueError, match="swept link/fingertip clearance"):
        validate_candidate(rows, rows, JOINT_LIMITS, desktop, Budget(grasp, grasp, "grasp"))

    place = np.array(segments[4]["points"][-1])
    p, r = flange_pose(place[:7])
    corners = tool(place) + fingertip_offsets(place[7], desktop.pad_half_width) @ r.T
    low, high = desktop.boxes[0]
    tip = corners[:4].mean(axis=0)
    into_rail, *_ = solve_near(place[:7], p + (low + high) / 2 - tip, r, JOINT_LIMITS)
    colliding = np.r_[into_rail, place[7]]
    rows = colliding[None, :]
    budget = Budget(colliding, colliding, "place")
    validate_candidate(rows, rows, JOINT_LIMITS, replace(desktop, boxes=()), budget)
    with pytest.raises(ValueError, match="swept link/fingertip clearance"):
        validate_candidate(rows, rows, JOINT_LIMITS, desktop, budget)


def test_desktop_local_tracking_bound_contains_perturbed_poses(desktop_programs, desktop):
    segments = desktop_programs["live_pose"]["segments"]
    transfer = np.array(segments[3]["points"])
    anchor = np.array(segments[2]["points"][-1])
    direction = terminal_direction(np.vstack((anchor, transfer)))
    estimate = predict_residual(transfer[-1, :7], direction, "held")
    delta = abs(estimate.predicted_delta_rad) + estimate.uncertainty_rad
    for state in (np.array(segments[1]["points"][-1]), transfer[0], transfer[len(transfer) // 2]):
        q, jaw = state[:7], state[7]
        lower = desktop.clearance(q, jaw, joint_radius=delta, jaw_radius=.002)
        for signs in product((-1, 1), repeat=7):
            for actual_jaw in (jaw - .002, jaw + .002):
                assert lower <= desktop.clearance(q + delta * signs, actual_jaw) + 1e-12


def test_desktop_checks_uncertified_axis_for_clearance(desktop_programs, desktop):
    grasp = np.array(desktop_programs["live_pose"]["segments"][1]["points"][-1])
    rows = np.tile(grasp, (9, 1))
    rows[:, 0] += np.linspace(0., .04, len(rows))
    budget = Budget(grasp, grasp, "transfer")
    est = replace(estimate(), predicted_delta_rad=np.radians([.1, 0., 0., 0., 0., 0., 0.]))
    assert shape_free_path(rows, est, JOINT_LIMITS, desktop, budget).accepted
    uncertain = replace(est, predicted_delta_rad=np.radians([.1, 0., 0., 2., 0., 0., 0.]))
    blocked = shape_free_path(rows, uncertain, JOINT_LIMITS, desktop, budget)
    assert not blocked.accepted
    assert "swept link/fingertip clearance" in blocked.reason
