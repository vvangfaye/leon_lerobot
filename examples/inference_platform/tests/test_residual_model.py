"""Free-space estimates, conditional interval certificates and sweep checks."""
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from inference_platform.code_policy import JOINT_LIMITS

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"robot_harness"))
from residual_model import (Budget, Geometry, Sample, fit_residual_profile, predict_residual,
                            shape_free_path, tcp_jacobian, terminal_direction, tool, validate_candidate)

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
