"""Reject bad actions without unloading a healthy completed model RPC."""

import pytest
from comparison.deployment import NativeActionValidationError
from test_deployment import payload
from test_xiaomi_prefix import physical_prefix

pytest_plugins = ("test_xiaomi_prefix",)


def test_prefix_rejection_retains_model_for_a_corrected_request(bridge):
    policy, captured = bridge
    sample = {**payload(), "action_prefix": physical_prefix()}
    captured["corrupt"] = "position"
    with pytest.raises(NativeActionValidationError) as error:
        policy.call(sample, lambda: None)
    assert error.value.rpc_complete
    assert policy.is_alive() and not policy.closed
    captured.pop("corrupt")
    result = policy.call(sample, lambda: None)
    assert result["ok"] and policy.is_alive()


def test_ik_rejection_does_not_kill_completed_predictor(bridge, monkeypatch):
    policy, _ = bridge

    def reject(*args, **kwargs):
        raise ValueError("Xiaomi IK rejected step 14: 6.0 mm / 0.8 deg")

    monkeypatch.setattr("comparison.deployment.joint_actions", reject)
    with pytest.raises(NativeActionValidationError, match="IK rejected step 14"):
        policy.call(payload(), lambda: None)
    assert policy.is_alive() and not policy.closed
