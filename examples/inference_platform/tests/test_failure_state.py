"""Preserve the first policy failure and reject dead-model runs before hardware preparation."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_inference as baseline
from inference_platform.native_models import deployment_module
from inference_platform.policy import PolicyProcess


class FailingAsyncPolicy(baseline.SimPolicy):
    close_on_failure = True
    failure_message = "original async prefix failure"

    def __init__(self, path):
        super().__init__(path)
        self.log_path = Path(path).parent / "fake_worker.log"

    def is_alive(self):
        return not self.closed

    def call(self, request, check):
        self.calls.append(request["op"])
        if self.closed:
            raise ValueError("model is already closed")
        if request["op"] == "reset":
            return {"ok": True}
        self.predicts += 1
        check()
        if self.predicts == 2:
            self.closed = self.close_on_failure
            raise ValueError(self.failure_message)
        actions = np.tile(request["state"], (30, 1))
        actions[:, 0] += np.arange(1, 31) * 0.001
        return {"actions": actions, "inference_ms": 5}


class RejectingAsyncPolicy(FailingAsyncPolicy):
    close_on_failure = False
    failure_message = "IK target rejected"


class FailingResetPolicy(FailingAsyncPolicy):
    def call(self, request, check):
        if request["op"] == "reset":
            self.closed = True
            raise ValueError("original reset failure")
        return super().call(request, check)


class FailureStateTests(unittest.TestCase):
    checkpoint = baseline.RuntimeTests.checkpoint
    wait = baseline.RuntimeTests.wait
    load = baseline.RuntimeTests.load

    def setUp(self):
        baseline.RuntimeTests.setUp(self)
        config_path = self.root / "checkpoint/config.json"
        config = json.loads(config_path.read_text())
        config.update(type="xiaomi", chunk_size=30, n_action_steps=5)
        config_path.write_text(json.dumps(config))
        self.settings.update(model="xiaomi", asyncEnabled=True)
        self.runtime.policy_factory = FailingAsyncPolicy
        self.runtime.diagnostics_root = self.root / "diagnostics"
        validator = patch("inference_platform.contracts.validate_native", return_value={"simulated": True})
        validator.start()
        self.addCleanup(validator.stop)

    def test_async_failure_marks_model_unavailable_and_preserves_first_error(self):
        self.load()
        self.runtime.start("continuous", self.settings, self.runtime.revision)
        self.wait(lambda: not self.runtime.thread.is_alive())
        state = self.runtime.status()

        self.assertEqual(state["model_state"], "empty")
        self.assertIsNone(self.runtime.policy)
        self.assertEqual(state["job"]["phase"], "error")
        self.assertIn("original async prefix failure", state["job"]["message"])
        self.assertEqual(self.readers["arm"].commands[-1], "hold")
        original = state["last_failure"]
        self.assertIn("original async prefix failure", original["message"])
        self.assertIn("ValueError", original["traceback"])
        self.assertEqual(original["model_log"], str(self.root / "fake_worker.log"))
        with np.load(original["observation"], allow_pickle=False) as observation:
            self.assertEqual(observation["state"].shape, (8,))
            self.assertEqual(observation["observation.images.head"].shape, (32, 48, 3))
            self.assertIn("action_prefix", observation.files)

        commands = list(self.readers["arm"].commands)
        with self.assertRaises(ValueError):
            self.runtime.start("continuous", self.settings, self.runtime.revision)
        self.assertEqual(self.readers["arm"].commands, commands)
        self.assertEqual(self.runtime.status()["last_failure"], original)

        reports = [json.loads(path.read_text()) for path in self.runtime.diagnostics_root.rglob("*.json")]
        self.assertTrue(any("original async prefix failure" in report.get("message", "") for report in reports))
        self.load()
        self.assertEqual(self.runtime.status()["last_failure"], original)

    def test_dead_model_preflight_never_prepares_or_moves_hardware(self):
        self.load()
        self.runtime.policy.closed = True
        commands = list(self.readers["arm"].commands)

        with self.assertRaises(ValueError):
            self.runtime.start("continuous", self.settings, self.runtime.revision)

        self.assertEqual(self.readers["arm"].commands, commands)
        self.assertNotIn("prepare", commands)
        self.assertEqual(self.runtime.status()["model_state"], "empty")

    def test_joint_jump_details_are_written_only_after_hold(self):
        class JumpingPolicy(baseline.SimPolicy):
            def call(self, request, check):
                result = super().call(request, check)
                if request["op"] == "predict":
                    result["actions"][:, 1] += .21
                return result

        self.runtime.policy_factory = JumpingPolicy
        remember = self.runtime._remember_failure

        def checked_remember(message, trace, details=None):
            self.assertEqual(self.readers["arm"].commands[-1], "hold")
            remember(message, trace, details)

        self.runtime._remember_failure = checked_remember
        self.load()
        self.runtime.start("continuous", self.settings, self.runtime.revision)
        self.wait(lambda: not self.runtime.thread.is_alive())
        failure = self.runtime.status()["last_failure"]
        saved = json.loads(Path(failure["path"]).read_text())
        self.assertEqual(saved["motion_violation"], failure["motion_violation"])
        details = saved["motion_violation"]
        self.assertEqual(details["arm_channel"], "arm")
        self.assertEqual(details["arm_side"], "right")
        self.assertEqual(details["violations"][0]["joint"], 2)
        self.assertAlmostEqual(details["violations"][0]["abs_delta_rad"], .21)
        self.assertIn("J2", failure["message"])
        self.assertNotIn("send", self.readers["arm"].commands)

    def test_unexpected_process_exit_is_rejected_before_hardware_preparation(self):
        self.load()
        self.runtime.policy.is_alive = lambda: False
        self.assertFalse(self.runtime.policy.closed)
        commands = list(self.readers["arm"].commands)

        with self.assertRaises(ValueError):
            self.runtime.start("continuous", self.settings, self.runtime.revision)

        self.assertEqual(self.readers["arm"].commands, commands)
        self.assertEqual(self.runtime.status()["model_state"], "empty")

    def test_postprocessing_rejection_preserves_healthy_worker_for_next_run(self):
        self.runtime.policy_factory = RejectingAsyncPolicy
        self.load()
        policy = self.runtime.policy
        self.runtime.start("continuous", self.settings, self.runtime.revision)
        self.wait(lambda: not self.runtime.thread.is_alive())
        state = self.runtime.status()

        self.assertEqual(state["job"]["phase"], "error")
        self.assertIn("IK target rejected", state["job"]["message"])
        self.assertEqual(state["model_state"], "ready")
        self.assertIs(self.runtime.policy, policy)
        self.assertTrue(policy.is_alive())
        self.assertEqual(self.readers["arm"].commands[-1], "hold")
        self.assertIn("IK target rejected", state["last_failure"]["message"])

        self.runtime.start("continuous", self.settings, self.runtime.revision)
        self.wait(lambda: self.runtime.chunks >= 1)
        self.runtime.stop()
        self.wait(lambda: not self.runtime.thread.is_alive())
        self.assertEqual(self.runtime.status()["model_state"], "ready")
        self.assertIs(self.runtime.policy, policy)
        self.assertTrue(policy.is_alive())
        self.assertEqual(self.readers["arm"].commands[-1], "hold")

    def test_failure_before_async_loop_does_not_reuse_previous_run_statistics(self):
        self.runtime.policy_factory = FailingResetPolicy
        self.load()
        self.runtime.async_stats.update(updates=130, starvations=92, skipped_actions=696)
        self.runtime.start("continuous", self.settings, self.runtime.revision)
        self.wait(lambda: not self.runtime.thread.is_alive())
        state = self.runtime.status()

        self.assertEqual(state["model_state"], "empty")
        self.assertIn("original reset failure", state["job"]["message"])
        for key in ("updates", "starvations", "skipped_actions"):
            self.assertEqual(state["async"].get(key, 0), 0)
        self.assertIn("original reset failure", state["last_failure"]["message"])
        self.assertEqual(self.readers["arm"].commands[-1], "hold")


class ProcessLivenessTests(unittest.TestCase):
    def test_native_process_health_includes_closed_missing_and_exited_states(self):
        policy_class = deployment_module().NativePolicyProcess
        policy = policy_class.__new__(policy_class)
        policy.closed = False
        policy.process = SimpleNamespace(poll=lambda: None)
        self.assertTrue(policy.is_alive())
        policy.process = SimpleNamespace(poll=lambda: 0)
        self.assertFalse(policy.is_alive())
        policy.process = None
        self.assertFalse(policy.is_alive())
        policy.process = SimpleNamespace(poll=lambda: None)
        policy.closed = True
        self.assertFalse(policy.is_alive())

    def test_standard_process_health_uses_process_state(self):
        policy = PolicyProcess.__new__(PolicyProcess)
        policy.process = SimpleNamespace(is_alive=lambda: True)
        self.assertTrue(policy.is_alive())
        policy.process = SimpleNamespace(is_alive=lambda: False)
        self.assertFalse(policy.is_alive())


if __name__ == "__main__":
    unittest.main()
