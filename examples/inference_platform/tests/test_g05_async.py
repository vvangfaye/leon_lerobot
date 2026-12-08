"""G0.5 prefetch through the real scheduler, with no physical device access."""

import json
import time
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import test_async_policy as baseline
from inference_platform.async_policy import AsyncOptions


class G05Policy(baseline.ControlledPolicy):
    failure = None

    def call(self, request, check):
        result = super().call(request, check)
        if request["op"] == "predict" and self.predicts == 2:
            if self.failure == "jump":
                result["actions"][:, 0] = request["state"][0] + 0.5
            elif self.failure == "nan":
                result["actions"][0, 0] = np.nan
            elif self.failure == "partial":
                result.update(actions=np.empty((0, 8)), action_rejection={"reason": "ik_rejected"})
        return result


class G05AsyncRuntimeTests(unittest.TestCase):
    checkpoint = baseline.AsyncRuntimeTests.checkpoint
    load = baseline.AsyncRuntimeTests.load
    wait = baseline.AsyncRuntimeTests.wait
    start_pending_prediction = baseline.AsyncRuntimeTests.start_pending_prediction

    def setUp(self):
        baseline.AsyncRuntimeTests.setUp(self)
        path = self.root / "checkpoint/config.json"
        config = json.loads(path.read_text())
        config.update(type="g05", chunk_size=32)
        path.write_text(json.dumps(config))
        self.settings.update(model="g05")
        self.runtime.policy_factory = G05Policy
        self.sent = []
        original = self.readers["arm"].control

        def control(operation, value, check):
            if operation == "send":
                self.sent.append(np.asarray(value).copy())
            return original(operation, value, check)

        self.readers["arm"].control = control

    def stop(self):
        self.runtime.stop()
        self.wait(lambda: not self.runtime.thread.is_alive())

    def test_prefetch_overlaps_motion_and_merges_without_sending_a_prefix(self):
        policy = self.start_pending_prediction()
        try:
            before = len(self.send_times)
            time.sleep(0.12)
            self.assertGreaterEqual(len(self.send_times), before + 2)
            self.assertFalse(policy.second_finished.is_set())
            self.assertEqual(self.runtime.status()["async"]["mode"], "replan")
            policy.release_second.set()
            self.wait(lambda: self.runtime.chunks >= 3)
            self.assertGreater(self.runtime.async_stats["last_merge"]["blended"], 0)
            self.assertGreater(self.runtime.async_stats["skipped_actions"], 0)
            for request in policy.requests:
                self.assertFalse({"action_prefix", "prefix", "rtc", "allow_partial_actions"} & request.keys())
        finally:
            self.stop()
        self.assertEqual(self.readers["arm"].commands[-1], "hold")

    def test_stop_during_prediction_drops_late_reply(self):
        policy = self.start_pending_prediction()
        self.stop()
        sends = len(self.sent)
        policy.release_second.set()
        time.sleep(0.08)
        self.assertEqual(len(self.sent), sends)
        self.assertIsNone(self.runtime._async_future)
        self.assertEqual(self.readers["arm"].commands[-1], "hold")

    def test_camera_loss_still_stops_and_holds(self):
        policy = self.start_pending_prediction()
        self.readers["cam"].fail = True
        try:
            self.wait(lambda: not self.runtime.thread.is_alive())
        finally:
            policy.release_second.set()
        self.assertEqual(self.runtime.status()["job"]["phase"], "error")
        self.assertEqual(self.readers["arm"].commands[-1], "hold")

    def test_stalled_prediction_exhausts_buffer_and_stops(self):
        policy = self.start_pending_prediction()
        try:
            self.wait(lambda: not self.runtime.thread.is_alive(), timeout=4)
        finally:
            policy.release_second.set()
        self.assertEqual(self.runtime.status()["job"]["phase"], "error")
        self.assertEqual(self.readers["arm"].commands[-1], "hold")
        self.assertEqual(self.runtime.async_stats["starvations"], 1)

    def test_unsafe_raw_reply_cannot_be_hidden_by_blending(self):
        policy = self.start_pending_prediction()
        policy.failure = "jump"
        policy.release_second.set()
        self.wait(lambda: not self.runtime.thread.is_alive())
        self.assertEqual(self.runtime.status()["job"]["phase"], "error")
        self.assertIn("0.20 rad", self.runtime.status()["job"]["message"])
        self.assertEqual(self.readers["arm"].commands[-1], "hold")
        self.assertLess(np.max(np.asarray(self.sent)[:, 0]), 0.1)

    def test_nonfinite_reply_stops_without_dispatching_it(self):
        policy = self.start_pending_prediction()
        policy.failure = "nan"
        policy.release_second.set()
        self.wait(lambda: not self.runtime.thread.is_alive())
        self.assertEqual(self.runtime.status()["job"]["phase"], "error")
        self.assertTrue(np.isfinite(self.sent).all())
        self.assertEqual(self.readers["arm"].commands[-1], "hold")

    def test_g05_cannot_request_xiaomi_partial_ik_recovery(self):
        policy = self.start_pending_prediction()
        policy.failure = "partial"
        policy.release_second.set()
        self.wait(lambda: not self.runtime.thread.is_alive())
        self.assertIn("不支持 IK 截断", self.runtime.status()["job"]["message"])
        self.assertEqual(self.runtime.async_stats["recovery_attempts"], 0)
        self.assertEqual(self.readers["arm"].commands[-1], "hold")

    def test_expired_reply_is_discarded_and_fresh_observation_recovers(self):
        factory = AsyncOptions.from_settings
        with patch.object(
            AsyncOptions,
            "from_settings",
            side_effect=lambda settings, contract: replace(
                factory(settings, contract),
                max_age_s=0.09,
            ),
        ):
            policy = self.start_pending_prediction()
            try:
                time.sleep(0.15)
                policy.release_second.set()
                self.wait(lambda: self.runtime.async_stats["recovery_attempts"] >= 1)
                self.wait(lambda: self.runtime.chunks >= 2)
                self.assertGreaterEqual(self.runtime.async_stats["discarded"], 1)
                self.assertEqual(self.runtime.status()["job"]["phase"], "running")
                self.assertGreater(len(policy.requests), 2)
            finally:
                self.stop()


if __name__ == "__main__":
    unittest.main()
