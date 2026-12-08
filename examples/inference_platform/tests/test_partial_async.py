"""Partial IK recovery through the real scheduler with simulated hardware."""

import time
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import test_async_policy as baseline
from inference_platform.async_policy import AsyncBuffer, AsyncOptions, checked_partial_actions


class RecoveryPolicy(baseline.ControlledPolicy):
    def __init__(self, path):
        super().__init__(path)
        self.reject_calls = {2}
        self.partial_calls = set()

    def call(self, request, check):
        self.calls.append(request["op"])
        if request["op"] == "reset":
            return {"ok": True}
        self.requests.append(request)
        self.predicts += 1
        deadline = time.monotonic() + self.delay
        while time.monotonic() < deadline:
            check()
            time.sleep(0.005)
        check()
        prefix = request.get("action_prefix", np.empty((0, 8)))
        count = 0 if self.predicts in self.reject_calls else (3 if self.predicts in self.partial_calls else 30 - len(prefix))
        anchor = prefix[-1] if len(prefix) else request["state"]
        tail = np.tile(anchor, (count, 1))
        tail[:, 0] += np.arange(1, count + 1) * 0.001
        result = {"actions": np.concatenate((prefix, tail)), "inference_ms": round(self.delay * 1000),
                  "prefix_steps": len(prefix)}
        if count < 30 - len(prefix):
            result["action_rejection"] = {
                "reason": "ik_rejected", "tail_step": count, "prediction_step": len(prefix) + count,
                "valid_tail_steps": count, "position_mm": 5.01, "rotation_deg": 0.2,
            }
        return result


class PartialBufferTests(unittest.TestCase):
    initial = staticmethod(baseline.AsyncBufferTests.initial)
    actions = staticmethod(baseline.AsyncBufferTests.actions)
    planner = staticmethod(baseline.AsyncBufferTests.planner)

    def test_empty_tail_mid_prefix_preserves_only_committed_prefix(self):
        buffer = AsyncBuffer(self.initial())
        buffer.merge(self.actions([0.01, 0.02, 0.03, 0.04, 0.05]), 0, self.planner)
        buffer.reserve_prefix(3, 10)
        buffer.pop()
        buffer.complete()
        active = buffer.pop()
        buffer.discard_uncommitted(0)
        self.assertIsNone(buffer.reserved_until)
        np.testing.assert_allclose(buffer.anchor, active[1])
        self.assertEqual(len(buffer.future), 1)
        buffer.complete()
        self.assertAlmostEqual(buffer.pop()[1][0, 0], 0.03)
        buffer.complete()
        self.assertIsNone(buffer.pop())  # Neither old 0.04 nor 0.05 is unlocked.

    def test_empty_tail_after_prefix_end_never_unlocks_old_suffix(self):
        buffer = AsyncBuffer(self.initial())
        buffer.merge(self.actions([0.01, 0.02, 0.03]), 0, self.planner)
        buffer.reserve_prefix(1, 10)
        buffer.pop()
        buffer.complete()
        buffer.discard_uncommitted(0)
        self.assertFalse(buffer.future)
        self.assertIsNone(buffer.pop())

    def test_wrong_cursor_cannot_discard_or_unlock_prefix(self):
        buffer = AsyncBuffer(self.initial())
        buffer.merge(self.actions([0.01, 0.02]), 0, self.planner)
        buffer.reserve_prefix(1, 10)
        with self.assertRaises(ValueError):
            buffer.discard_uncommitted(1)
        self.assertEqual(buffer.reserved_until, 1)


class PartialAsyncRuntimeTests(unittest.TestCase):
    checkpoint = baseline.AsyncRuntimeTests.checkpoint
    load = baseline.AsyncRuntimeTests.load
    wait = baseline.AsyncRuntimeTests.wait

    def setUp(self):
        baseline.AsyncRuntimeTests.setUp(self)
        self.runtime.policy_factory = RecoveryPolicy
        self.sent = []
        control = self.readers["arm"].control

        def record(operation, value, check):
            if operation == "send":
                self.sent.append(np.asarray(value).copy())
            return control(operation, value, check)

        self.readers["arm"].control = record

    def start(self, reject_calls, partial_calls=(), delay=0):
        self.load()
        policy = self.runtime.policy
        policy.reject_calls = set(reject_calls)
        policy.partial_calls = set(partial_calls)
        policy.delay = delay
        self.runtime.start("continuous", self.settings, self.runtime.revision)
        return policy

    def stop(self):
        self.runtime.stop()
        self.wait(lambda: not self.runtime.thread.is_alive())

    def test_initial_empty_predictions_are_bounded_and_only_hold(self):
        policy = self.start({1, 2, 3, 4})
        self.wait(lambda: not self.runtime.thread.is_alive())
        self.assertEqual(policy.predicts, 3)
        self.assertEqual(self.runtime.async_stats["recovery_attempts"], 2)
        self.assertEqual(self.runtime.async_stats["empty_predictions"], 3)
        self.assertIn("重试次数已用完", self.runtime.status()["job"]["message"])
        self.assertTrue(self.sent)
        np.testing.assert_allclose(np.asarray(self.sent)[:, :7], 0)
        self.assertEqual(self.readers["arm"].commands[-1], "hold")

    def test_first_tail_failure_finishes_prefix_and_retries_from_fresh_feedback(self):
        policy = self.start({2}, delay=0.01)
        try:
            self.wait(lambda: policy.predicts >= 4)
            failed, retry = policy.requests[1:3]
            self.assertIn("action_prefix", failed)
            self.assertNotIn("action_prefix", retry)
            # Capture uses measured feedback; the last interpolation tick can
            # be slightly before the ideal endpoint, but not past the prefix.
            endpoint = failed["action_prefix"][-1]
            self.assertLessEqual(retry["state"][0], endpoint[0] + 1e-6)
            np.testing.assert_allclose(retry["state"], endpoint, atol=0.001)
            self.assertEqual(self.runtime.async_stats["empty_predictions"], 1)
            self.assertEqual(self.runtime.async_stats["consecutive_failed_predictions"], 0)
            self.assertGreaterEqual(self.runtime.chunks, 2)
            self.assertTrue(all(request["allow_partial_actions"] for request in policy.requests))
        finally:
            self.stop()

    def test_nonempty_truncation_merges_then_replans_without_stopping(self):
        policy = self.start(set(), partial_calls={1, 2}, delay=0.01)
        try:
            self.wait(lambda: self.runtime.chunks >= 3)
            self.assertEqual(self.runtime.async_stats["truncations"], 2)
            self.assertEqual(self.runtime.async_stats["empty_predictions"], 0)
            self.assertEqual(self.runtime.status()["job"]["phase"], "running")
            self.assertGreaterEqual(policy.predicts, 3)
        finally:
            self.stop()

    def test_retries_do_not_reset_existing_half_second_starvation_limit(self):
        make_options = AsyncOptions.from_settings
        with patch.object(AsyncOptions, "from_settings", side_effect=lambda settings, contract: replace(
            make_options(settings, contract), max_recovery_retries=10,
        )):
            policy = self.start(range(1, 20), delay=0.30)
            self.wait(lambda: not self.runtime.thread.is_alive(), timeout=3)
        self.assertLessEqual(policy.predicts, 3)
        self.assertIn("缓冲区持续为空", self.runtime.status()["job"]["message"])
        self.assertEqual(self.readers["arm"].commands[-1], "hold")

    def test_expired_initial_results_also_have_bounded_recovery(self):
        make_options = AsyncOptions.from_settings
        with patch.object(AsyncOptions, "from_settings", side_effect=lambda settings, contract: replace(
            make_options(settings, contract), max_age_s=0.01,
        )):
            policy = self.start(set(), delay=0.04)
            self.wait(lambda: not self.runtime.thread.is_alive())
        self.assertEqual(policy.predicts, 3)
        self.assertEqual(self.runtime.chunks, 0)
        self.assertIn("预测过期", self.runtime.status()["job"]["message"])
        np.testing.assert_allclose(np.asarray(self.sent)[:, :7], 0)

    def test_cancel_during_retry_does_not_send_late_response(self):
        policy = self.start({1}, delay=0.10)
        self.wait(lambda: policy.predicts == 2)
        self.stop()
        count = len(self.sent)
        time.sleep(0.15)
        self.assertEqual(len(self.sent), count)
        np.testing.assert_allclose(np.asarray(self.sent)[:, :7], 0)
        self.assertEqual(self.readers["arm"].commands[-1], "hold")

    def test_malformed_partial_response_remains_fatal(self):
        self.load()
        contract = self.runtime.contract
        result = {"actions": np.empty((0, 8)), "prefix_steps": 0, "action_rejection": {
            "reason": "ik_rejected", "tail_step": 0, "prediction_step": 0,
            "valid_tail_steps": 0, "position_mm": 5.01, "rotation_deg": 0.2,
        }}
        self.assertEqual(checked_partial_actions(result, contract, 0)[0].shape, (0, 8))
        for key, value in (("reason", "unsafe_gripper"), ("valid_tail_steps", 1),
                           ("prediction_step", 2), ("position_mm", float("nan"))):
            bad = {**result, "action_rejection": {**result["action_rejection"], key: value}}
            with self.subTest(key=key), self.assertRaises(ValueError):
                checked_partial_actions(bad, contract, 0)
        with self.assertRaises(ValueError):
            checked_partial_actions({"actions": np.empty((0, 8))}, contract, 0)


if __name__ == "__main__":
    unittest.main()
