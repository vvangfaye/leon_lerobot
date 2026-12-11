"""Small historical endpoint regressions and seating/clearance gates. No device clients."""
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from inference_platform.code_policy import JOINT_LIMITS

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"robot_harness"))
from adapt_code_policy import flange_pose
from residual_model import Geometry, predict_residual, tool
from seating import (Observation, ReleaseEvidence, SlotAnchor, TravelBudget, VisualCue,
                     authorize_release, classify_progress, lowest_tip, plan_seating_step)

DATA=json.loads((Path(__file__).parent/"fixtures/harness_endpoints_20261211.json").read_text())
G=Geometry(-.4)


def observation(q,i=1,verified=True):
    return Observation(np.asarray(q),"r","digest",str(i),float(i),verified)


@pytest.mark.parametrize("run,z_mm",[
    ("359e1811",3.137),("7167c0f8",-7.65),("be33d153",9.524),("f2eb600e",5.554),
    ("b9e8f670",-1.726),("3070be58",-2.425),("d7ecf93d",-2.58)])
def test_logged_tcp_error(run,z_mm):
    row=DATA[run]
    assert 1000*(tool(np.array(row["observed"]))[2]-tool(np.array(row["target"]))[2])==pytest.approx(z_mm,abs=.006)
    if run=="7167c0f8":
        assert row["proxy"] and np.degrees(row["observed"][3]-row["target"][3])==pytest.approx(.871,abs=.002)


@pytest.mark.parametrize("run,status,moved_mm",[
    ("49b665a4","contact_unconfirmed",21.535),("ca92b0da","contact_unconfirmed",30.728),
    ("001ea5b0","suspected_resistance",40.903),("d4986039","unverified_timeout",None)])
def test_recorded_press_outcomes(run,status,moved_mm):
    row=DATA[run];target=np.array(row["target"])
    before=observation(row["before"]);after=observation(row["observed"],2,not row["proxy"])
    estimate=predict_residual(target[:7],target[:7]-before.state[:7],"empty")
    result=classify_progress(before,after,target,estimate,"press_pad",VisualCue("2",object_moved=False))
    assert result.status==status and result.object_insertion_m is None
    if moved_mm is None:
        assert result.travel_m is None
        assert 1000*(tool(before.state)[2]-tool(after.state)[2])==pytest.approx(9.83,abs=.01)
    else:
        assert 1000*result.travel_m==pytest.approx(moved_mm,abs=.01)


def test_lost_handle_or_lateral_slip_never_proves_support():
    a=observation(DATA["aeb0a3c2"]["observed"])
    b=observation(DATA["37822621"]["observed"],2)
    e=predict_residual(b.state[:7],np.zeros(7),"held")
    assert classify_progress(a,b,b.state,e,"handle_held").status=="grip_lost"
    assert classify_progress(a,replace(b,state=a.state),a.state,e,"handle_held",VisualCue("2",yaw_rad=.18)).status=="pose_drift"


def test_release_requires_bound_support_height_and_yaw():
    a=observation(DATA["aeb0a3c2"]["observed"])
    slot=SlotAnchor(tool(a.state),flange_pose(a.state[:7])[1],0.,.002)
    evidence=ReleaseEvidence(a,slot,VisualCue("1",True,True))
    assert authorize_release(evidence,"handle_held").allowed
    for bad in (replace(evidence,visual=None),replace(evidence,visual=VisualCue("old",True,True)),
                replace(evidence,visual=VisualCue("1",False,True)),
                replace(evidence,anchor=replace(slot,xyz=slot.xyz+[0,0,.006])),
                replace(evidence,visual=VisualCue("1",True,True,yaw_rad=.1))):
        assert not authorize_release(bad,"handle_held").allowed


def test_microstep_is_vertical_and_budget_survives_new_run():
    s=np.array(DATA["49b665a4"]["before"]);r=flange_pose(s[:7])[1]
    slot=SlotAnchor(tool(s),r,lowest_tip(s,s[7],G)-.003,.001)
    budget=TravelBudget(.002,0.,.003)
    step=plan_seating_step(s,slot,JOINT_LIMITS,G,budget,"press_pad")
    assert np.allclose(tool(step.rows[-1])-tool(s),[0,0,-.002],atol=1e-4)
    assert np.allclose(flange_pose(step.rows[-1,:7])[1],r,atol=.001)
    with pytest.raises(ValueError,match="cumulative"):
        plan_seating_step(step.rows[-1],slot,JOINT_LIMITS,G,replace(budget,spent_m=step.spent_after_m),"press_pad")
    for bad in (replace(budget,requested_m=float("nan")),replace(budget,requested_m=-.001)):
        with pytest.raises(ValueError):
            plan_seating_step(s,slot,JOINT_LIMITS,G,bad,"press_pad")
    with pytest.raises(ValueError,match="intrusion"):
        plan_seating_step(s,replace(slot,surface_z=lowest_tip(s,s[7],G),max_intrusion_m=0.),JOINT_LIMITS,G,budget,"press_pad")
    o=observation(s);down=step.rows[-1]
    evidence=ReleaseEvidence(o,slot,None,True,down,lowest_tip(s,s[7],G)-.0001,G,True)
    assert authorize_release(evidence,"press_pad").allowed
    assert not authorize_release(replace(evidence,unloaded=False),"press_pad").allowed
    assert not authorize_release(replace(evidence,unload_start=s),"press_pad").allowed


def test_normal_progress_or_observation_discontinuity():
    row=DATA["49b665a4"];a=observation(row["before"]);b=observation(row["observed"],2)
    goal=np.array(row["target"]);e=predict_residual(goal[:7],goal[:7]-a.state[:7],"empty")
    assert classify_progress(a,b,goal,e,"press_pad",VisualCue("2",object_moved=True)).status=="free_advance"
    for stale in (replace(b,run_id="another"),replace(b,stamp=a.stamp),replace(b,observation_id=a.observation_id)):
        assert classify_progress(a,stale,goal,e,"press_pad").status=="unverified_timeout"
