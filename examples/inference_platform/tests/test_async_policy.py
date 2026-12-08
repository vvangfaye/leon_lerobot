"""Asynchronous inference scheduling, using simulated devices only."""

import json
import threading
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_inference as baseline
from inference_platform.async_policy import AsyncBuffer, AsyncOptions


class AsyncOptionsTests(unittest.TestCase):
    def contract(self, **updates):
        return SimpleNamespace(model_type="xiaomi", prediction_steps=30, steps=5, **updates)

    def test_default_disabled_and_xiaomi_explicitly_enabled(self):
        contract = self.contract()
        self.assertFalse(AsyncOptions.from_settings({}, contract).enabled)
        options = AsyncOptions.from_settings({"asyncEnabled": True}, contract)
        self.assertTrue(options.enabled)
        self.assertEqual(options.prediction_steps, 30)
        self.assertEqual(options.refresh_steps, 5)

    def test_enabled_requires_a_supported_model_and_spare_future_actions(self):
        for model in ("pi05", "fastwam", "cosmos"):
            contract = SimpleNamespace(model_type=model, prediction_steps=30, steps=5)
            with self.subTest(model=model), self.assertRaises(ValueError):
                AsyncOptions.from_settings({"asyncEnabled": True}, contract)

        for model, horizon in (("xiaomi", 30), ("g05", 32)):
            for refresh in (0, horizon, horizon + 1):
                contract = SimpleNamespace(model_type=model, prediction_steps=horizon, steps=refresh)
                with self.subTest(model=model, refresh=refresh), self.assertRaises(ValueError):
                    AsyncOptions.from_settings({"asyncEnabled": True}, contract)

    def test_g05_prefetch_does_not_use_an_action_prefix(self):
        contract = SimpleNamespace(model_type="g05", prediction_steps=32, steps=5)
        options = AsyncOptions.from_settings({"asyncEnabled": True}, contract)
        self.assertTrue(options.enabled)
        self.assertEqual(options.mode, "replan")
        self.assertEqual(options.max_prefix_steps, 0)
        self.assertEqual(options.prediction_steps, 32)
        self.assertEqual(options.refresh_steps, 5)

    def test_short_horizon_leaves_room_after_official_prefix(self):
        contract = SimpleNamespace(model_type="xiaomi", prediction_steps=6, steps=5)
        options = AsyncOptions.from_settings({"asyncEnabled": True}, contract)
        self.assertEqual(options.max_prefix_steps, 5)

    def test_rejects_ambiguous_or_incompatible_execution_modes(self):
        for invalid in (1, "true", None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                AsyncOptions.from_settings({"asyncEnabled": invalid}, self.contract())
        for model in ("xiaomi", "g05"):
            contract = SimpleNamespace(model_type=model, prediction_steps=32, steps=5)
            for flag in ("rtcEnabled", "rlEnabled", "interventionEnabled", "masterSyncEnabled", "record"):
                with self.subTest(model=model, flag=flag), self.assertRaises(ValueError):
                    AsyncOptions.from_settings({"asyncEnabled": True, flag: True}, contract)


class AsyncBufferTests(unittest.TestCase):
    @staticmethod
    def initial():
        return np.array([[0.0] * 7 + [0.02]])

    @staticmethod
    def actions(values):
        actions = np.tile(AsyncBufferTests.initial().reshape(-1), (len(values), 1))
        actions[:, 0] = values
        return actions

    @staticmethod
    def planner(values, anchor):
        values = np.asarray(values)
        points = np.concatenate([anchor[None], values.reshape(-1, *anchor.shape)])
        changes = np.abs(np.diff(points, axis=0))
        if changes[..., :-1].max() > 0.20:
            raise ValueError("raw action jump exceeds 0.20")
        durations = np.maximum(1 / 30, changes[..., :-1].max(axis=(1, 2)) / 0.25)
        return points, durations, []

    def test_result_skips_committed_motion_and_never_replaces_active_endpoint(self):
        buffer = AsyncBuffer(self.initial(), blend_steps=0)
        buffer.merge(self.actions([0.01, 0.02, 0.03, 0.04]), 0, self.planner)
        first = buffer.pop()
        self.assertEqual(buffer.committed_cursor, 1)
        self.assertEqual(buffer.completed_cursor, 0)
        buffer.complete()
        requested_cursor = buffer.completed_cursor
        active = buffer.pop()
        active_copy = tuple(item.copy() if isinstance(item, np.ndarray) else item for item in active)

        merged, skipped, _ = buffer.merge(
            self.actions([0.015, 0.025, 0.035, 0.045]), requested_cursor, self.planner
        )

        self.assertTrue(merged)
        self.assertEqual(skipped, 1)
        self.assertEqual(buffer.committed_cursor, 2)
        self.assertEqual(buffer.completed_cursor, 1)
        np.testing.assert_array_equal(active[0], active_copy[0])
        np.testing.assert_array_equal(active[1], active_copy[1])
        np.testing.assert_allclose(buffer.anchor, active_copy[1])
        np.testing.assert_allclose(buffer.future[0][0][0, 0], 0.025)
        np.testing.assert_allclose(first[1][0, 0], 0.01)

    def test_blend_preserves_next_existing_endpoint_and_its_duration(self):
        buffer = AsyncBuffer(self.initial(), blend_steps=4)
        buffer.merge(self.actions([0.01, 0.02, 0.03, 0.04, 0.05]), 0, self.planner)
        buffer.pop()
        old_target, _ = buffer.future[0]
        old_target = old_target.copy()
        # A pre-existing, already validated segment may have been slowed down.
        buffer.future[0] = (buffer.future[0][0], 0.23)
        buffer.merge(self.actions([0.011, 0.03, 0.045, 0.06, 0.075]), 0, self.planner)

        np.testing.assert_array_equal(buffer.future[0][0], old_target)
        self.assertEqual(buffer.future[0][1], 0.23)
        self.assertGreater(buffer.future[1][0][0, 0], 0.03)
        self.assertLess(buffer.future[1][0][0, 0], 0.045)
        np.testing.assert_allclose(buffer.future[-1][0][0, 0], 0.075)

    def test_raw_unsafe_prediction_is_rejected_before_crossfade(self):
        buffer = AsyncBuffer(self.initial(), blend_steps=5)
        buffer.merge(self.actions([0.01, 0.02, 0.03, 0.04, 0.05]), 0, self.planner)
        old_future = [(target.copy(), duration) for target, duration in buffer.future]
        with self.assertRaisesRegex(ValueError, "raw action jump"):
            buffer.merge(self.actions([0.25, 0.25, 0.25, 0.25, 0.25]), 0, self.planner)
        for (target, duration), (old, old_duration) in zip(buffer.future, old_future, strict=True):
            np.testing.assert_array_equal(target, old)
            self.assertEqual(duration, old_duration)

    def test_fully_elapsed_result_is_discarded_without_changing_tail(self):
        buffer = AsyncBuffer(self.initial(), blend_steps=0)
        buffer.merge(self.actions([0.01, 0.02, 0.03, 0.04]), 0, self.planner)
        for _ in range(3):
            buffer.pop()
            buffer.complete()
        old_target, old_duration = buffer.future[0]
        merged, skipped, warnings = buffer.merge(self.actions([0.01, 0.02]), 0, self.planner)
        self.assertFalse(merged)
        self.assertEqual(skipped, 3)
        self.assertEqual(warnings, [])
        np.testing.assert_array_equal(buffer.future[0][0], old_target)
        self.assertEqual(buffer.future[0][1], old_duration)

    def test_prefix_uses_actual_segment_durations_and_is_an_independent_copy(self):
        buffer = AsyncBuffer(self.initial(), blend_steps=0)
        buffer.merge(self.actions(np.arange(1, 9) * 0.01), 0, self.planner)
        durations = [0.10, 0.25, 0.40, 0.10, 0.10, 0.10, 0.10, 0.10]
        for index, duration in enumerate(durations):
            buffer.future[index] = (buffer.future[index][0], duration)

        prefix = buffer.reserve_prefix(max_steps=6, seconds=0.30)

        self.assertEqual(prefix.shape, (2, 8))
        self.assertEqual(buffer.reserved_until, 2)
        np.testing.assert_allclose(prefix[:, 0], [0.01, 0.02])
        prefix[0, 0] = 99
        self.assertAlmostEqual(buffer.future[0][0][0, 0], 0.01)
        buffer.release_prefix()
        capped = buffer.reserve_prefix(max_steps=6, seconds=100)
        self.assertEqual(len(capped), 6)
        self.assertEqual(buffer.reserved_until, 6)

    def test_reply_mid_prefix_preserves_unfinished_prefix_then_uses_new_suffix(self):
        buffer = AsyncBuffer(self.initial(), blend_steps=5)
        buffer.merge(self.actions(np.arange(1, 9) * 0.01), 0, self.planner)
        for index in range(len(buffer.future)):
            buffer.future[index] = (buffer.future[index][0], 0.10 + index * 0.01)
        prefix = buffer.reserve_prefix(max_steps=6, seconds=0.30)
        self.assertEqual(len(prefix), 3)
        buffer.pop()
        buffer.complete()
        active = buffer.pop()
        old_remaining, old_duration = buffer.future[0]
        old_remaining = old_remaining.copy()
        returned = np.concatenate([prefix, self.actions([0.045, 0.056, 0.067])])

        merged, skipped, _ = buffer.merge(returned, requested_cursor=0, planner=self.planner)

        self.assertTrue(merged)
        self.assertEqual(skipped, 2)
        self.assertEqual(len(buffer.future), 4)
        np.testing.assert_array_equal(buffer.future[0][0], old_remaining)
        self.assertEqual(buffer.future[0][1], old_duration)
        np.testing.assert_allclose([target[0, 0] for target, _ in buffer.future], [0.03, 0.045, 0.056, 0.067])
        np.testing.assert_allclose(buffer.anchor, active[1])

    def test_locked_prefix_end_blocks_old_unconditioned_suffix_until_reply(self):
        buffer = AsyncBuffer(self.initial(), blend_steps=0)
        buffer.merge(self.actions([0.01, 0.02, 0.03, 0.04]), 0, self.planner)
        prefix = buffer.reserve_prefix(max_steps=2, seconds=10)
        self.assertEqual(len(prefix), 2)
        for _ in range(2):
            self.assertIsNotNone(buffer.pop())
            buffer.complete()

        self.assertIsNone(buffer.pop())
        self.assertEqual(len(buffer.future), 2)
        self.assertEqual(buffer.committed_cursor, 2)
        buffer.release_prefix()
        resumed = buffer.pop()
        np.testing.assert_allclose(resumed[1][0, 0], 0.03)

    def test_reply_after_prefix_end_does_not_replay_consumed_prefix(self):
        buffer = AsyncBuffer(self.initial(), blend_steps=5)
        buffer.merge(self.actions(np.arange(1, 8) * 0.01), 0, self.planner)
        prefix = buffer.reserve_prefix(max_steps=3, seconds=10)
        for _ in range(3):
            buffer.pop()
            buffer.complete()
        self.assertIsNone(buffer.pop())
        returned = np.concatenate([prefix, self.actions([0.045, 0.060])])

        merged, skipped, _ = buffer.merge(returned, 0, self.planner)

        self.assertTrue(merged)
        self.assertEqual(skipped, 3)
        self.assertEqual(len(buffer.future), 2)
        self.assertAlmostEqual(buffer.pop()[1][0, 0], 0.045)

    def test_prefix_cursor_is_relative_to_its_request_not_the_first_chunk(self):
        buffer = AsyncBuffer(self.initial(), blend_steps=5)
        buffer.merge(self.actions(np.arange(1, 9) * 0.01), 0, self.planner)
        for _ in range(2):
            buffer.pop()
            buffer.complete()
        requested = buffer.completed_cursor
        prefix = buffer.reserve_prefix(max_steps=2, seconds=10)
        self.assertEqual(buffer.reserved_until, 4)
        buffer.pop()
        buffer.complete()
        returned = np.concatenate([prefix, self.actions([0.055, 0.065])])

        merged, skipped, _ = buffer.merge(returned, requested, self.planner)

        self.assertTrue(merged)
        self.assertEqual(skipped, 1)
        np.testing.assert_allclose([target[0, 0] for target, _ in buffer.future], [0.04, 0.055, 0.065])

    def test_reserved_prefix_does_not_hide_an_unsafe_new_suffix(self):
        buffer = AsyncBuffer(self.initial(), blend_steps=5)
        buffer.merge(self.actions([0.01, 0.02, 0.03, 0.04]), 0, self.planner)
        prefix = buffer.reserve_prefix(max_steps=2, seconds=10)
        old_tail = [(target.copy(), duration) for target, duration in buffer.future]
        with self.assertRaisesRegex(ValueError, "raw action jump"):
            buffer.merge(np.concatenate([prefix, self.actions([0.50])]), 0, self.planner)
        self.assertEqual(buffer.reserved_until, 2)
        for (target, duration), (old, old_duration) in zip(buffer.future, old_tail, strict=True):
            np.testing.assert_array_equal(target, old)
            self.assertEqual(duration, old_duration)


class ControlledPolicy(baseline.SimPolicy):
    """Pause only the second prediction while the control thread keeps running."""

    def __init__(self, path):
        super().__init__(path)
        self.second_started = threading.Event()
        self.second_finished = threading.Event()
        self.release_second = threading.Event()
        self.requests = []

    def call(self, request, check):
        self.calls.append(request["op"])
        if request["op"] == "reset":
            return {"ok": True}
        self.requests.append(request)
        self.predicts += 1
        if self.predicts == 2:
            self.second_started.set()
            while not self.release_second.wait(0.005):
                check()
                if self.closed:
                    raise ValueError("simulated policy closed")
            self.second_finished.set()
        check()
        horizon = request.get("prediction_steps", 30)
        actions = np.tile(request["state"], (horizon, 1))
        actions[:, 0] += np.arange(1, horizon + 1) * 0.001
        return {"actions": actions, "inference_ms": 5}

    def close(self):
        self.closed = True
        self.release_second.set()


class AsyncRuntimeTests(unittest.TestCase):
    checkpoint = baseline.RuntimeTests.checkpoint
    wait = baseline.RuntimeTests.wait
    load = baseline.RuntimeTests.load

    def setUp(self):
        baseline.RuntimeTests.setUp(self)
        path = self.root / "checkpoint/config.json"
        config = json.loads(path.read_text())
        config.update(type="xiaomi", chunk_size=30, n_action_steps=5)
        path.write_text(json.dumps(config))
        self.settings.update(model="xiaomi", asyncEnabled=True)
        self.runtime.policy_factory = ControlledPolicy
        validator = patch("inference_platform.contracts.validate_native", return_value={"simulated": True})
        validator.start()
        self.addCleanup(validator.stop)
        self.send_times = []
        original = self.readers["arm"].control

        def control(operation, value, check):
            if operation == "send":
                self.send_times.append(time.monotonic())
            return original(operation, value, check)

        self.readers["arm"].control = control

    def start_pending_prediction(self):
        self.load()
        self.assertTrue(self.runtime.status()["async"]["enabled"])
        self.runtime.start("continuous", self.settings, self.runtime.revision)
        self.wait(lambda: self.runtime.policy.second_started.is_set())
        return self.runtime.policy

    def test_control_continues_during_pending_prediction_without_rtc_payload(self):
        policy = self.start_pending_prediction()
        try:
            before = len(self.send_times)
            time.sleep(0.12)
            self.assertGreaterEqual(len(self.send_times), before + 2)
            self.assertFalse(policy.second_finished.is_set())
            self.assertTrue(all("rtc" not in req and "prefix" not in req for req in policy.requests))
            prefix = policy.requests[1]["action_prefix"]
            self.assertGreaterEqual(len(prefix), 1)
            self.assertLessEqual(len(prefix), 6)
        finally:
            policy.release_second.set()
            self.runtime.stop()
            self.wait(lambda: not self.runtime.thread.is_alive())
        self.assertEqual(self.readers["arm"].commands[-1], "hold")

    def test_stop_during_pending_prediction_never_sends_late_actions(self):
        policy = self.start_pending_prediction()
        self.runtime.stop()
        self.wait(lambda: not self.runtime.thread.is_alive())
        self.assertEqual(self.readers["arm"].commands[-1], "hold")
        sends = len(self.send_times)
        policy.release_second.set()
        time.sleep(0.08)
        self.assertEqual(len(self.send_times), sends)
        self.assertFalse(self.runtime.status()["job"]["active"])

    def test_live_camera_loss_still_stops_prefetch_execution(self):
        policy = self.start_pending_prediction()
        self.readers["cam"].fail = True
        try:
            self.wait(lambda: not self.runtime.thread.is_alive())
        finally:
            policy.release_second.set()
        self.assertEqual(self.readers["arm"].commands[-1], "hold")
        self.assertEqual(self.runtime.status()["job"]["phase"], "error")

    def test_stalled_prediction_exhausts_finite_buffer_and_stops(self):
        policy = self.start_pending_prediction()
        try:
            self.wait(lambda: not self.runtime.thread.is_alive(), timeout=5)
        finally:
            policy.release_second.set()
        self.assertEqual(self.readers["arm"].commands[-1], "hold")
        self.assertEqual(self.runtime.status()["job"]["phase"], "error")
        sent_after_stop = len(self.send_times)
        time.sleep(0.08)
        self.assertEqual(len(self.send_times), sent_after_stop)

    def test_exhausted_reserved_prefix_starts_one_starvation_timer_despite_old_tail(self):
        make_options = AsyncOptions.from_settings
        held = threading.Event()
        held_at = []
        original = self.readers["arm"].control

        def control(operation, value, check):
            result = original(operation, value, check)
            if operation == "hold":
                held_at.append(time.monotonic())
                held.set()
            return result

        self.readers["arm"].control = control
        with patch.object(
            AsyncOptions, "from_settings",
            side_effect=lambda settings, contract: replace(
                make_options(settings, contract), max_prefix_steps=1,
            ),
        ):
            policy = self.start_pending_prediction()
            started = time.monotonic()
            try:
                self.assertEqual(len(policy.requests[1]["action_prefix"]), 1)
                # A 1-frame prefix ends after ~33 ms. Its unconditioned old
                # suffix must not reset the 0.5 s starvation timer each tick.
                self.assertTrue(held.wait(1.3), "starvation hold did not occur before the 2 s RPC timeout")
                delay = held_at[0] - started
                self.assertGreater(delay, 0.4)
                self.assertLess(delay, 1.3)
                self.assertEqual(self.runtime.async_stats["starvations"], 1)
                self.assertGreater(self.runtime.async_stats["buffer_steps"], 1)
            finally:
                policy.release_second.set()
                if not held.is_set():
                    self.runtime.stop()
                self.wait(lambda: not self.runtime.thread.is_alive())
        self.assertEqual(self.runtime.status()["job"]["phase"], "error")
        self.assertIn("缓冲区", self.runtime.status()["job"]["message"])

    def test_reload_after_cancel_starts_a_new_prediction_lifecycle(self):
        old_policy = self.start_pending_prediction()
        self.runtime.stop()
        self.wait(lambda: not self.runtime.thread.is_alive())
        self.assertIsNone(self.runtime._async_future)
        old_count = old_policy.predicts
        self.load()
        new_policy = self.runtime.policy
        self.assertIsNot(new_policy, old_policy)
        new_policy.release_second.set()
        self.runtime.start("continuous", self.settings, self.runtime.revision)
        try:
            self.wait(lambda: new_policy.predicts >= 2)
        finally:
            self.runtime.stop()
            self.wait(lambda: not self.runtime.thread.is_alive())
        self.assertEqual(old_policy.predicts, old_count)
        self.assertEqual(self.readers["arm"].commands[-1], "hold")
        self.assertIsNone(self.runtime._async_future)


if __name__ == "__main__":
    unittest.main()
