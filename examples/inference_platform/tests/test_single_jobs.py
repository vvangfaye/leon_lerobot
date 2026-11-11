"""Server-owned single trials remain bounded without browser heartbeats."""

import threading
import time
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_inference as baseline
from inference_platform.jobs import SingleDeadlineReached, SingleInferenceJob
from inference_platform.jog import JogJob, JogStopped


class SingleJobTests(unittest.TestCase):
    def test_single_has_no_browser_lease_and_heartbeats_never_extend_deadline(self):
        job = SingleInferenceJob(10)
        deadline = job.deadline
        job.created -= 20
        job.wait_for_browser()
        job.heartbeat()
        self.assertEqual(job.deadline, deadline)
        self.assertFalse(job.snapshot()["browser_supervised"])
        job.deadline = time.monotonic() - 1
        job.heartbeat()
        with self.assertRaises(SingleDeadlineReached):
            job.check()

    def test_expired_browser_heartbeat_cannot_revive_continuous_job(self):
        job = JogJob("continuous")
        job.created -= 2
        job.heartbeat_at = job.created
        before = job.heartbeat_at
        job.heartbeat()
        self.assertEqual(job.heartbeat_at, before)
        with self.assertRaisesRegex(JogStopped, "心跳"):
            job.check()

    def test_manual_cancel_and_monitor_shutdown_are_explicit(self):
        job = SingleInferenceJob(10)
        called = threading.Event()
        reasons = []
        job.start_monitor(lambda reason: (reasons.append(reason), called.set()))
        job.cancel.set()
        self.assertTrue(called.wait(0.5))
        self.assertEqual(reasons, ["stop"])
        job.stop_monitor()
        self.assertTrue(job.join_monitor())
        with self.assertRaisesRegex(JogStopped, "已请求停止"):
            job.check()


class SingleRuntimeTests(unittest.TestCase):
    checkpoint = baseline.RuntimeTests.checkpoint
    wait = baseline.RuntimeTests.wait
    load = baseline.RuntimeTests.load
    run_once = baseline.RuntimeTests.run_once

    def setUp(self):
        baseline.RuntimeTests.setUp(self)
        self.heartbeat_stop.set()
        self.renew.join()

    def test_single_runs_and_holds_at_duration_without_any_heartbeat(self):
        self.load()
        started = time.monotonic()
        result = self.run_once()
        self.assertEqual(result["job"]["phase"], "done", result)
        self.assertFalse(result["job"]["browser_supervised"])
        self.assertGreaterEqual(time.monotonic() - started, 0.9)
        self.assertLess(time.monotonic() - started, 1.8)
        self.assertIn("prepare", self.readers["arm"].commands)
        self.assertIn("send", self.readers["arm"].commands)
        self.assertEqual(self.readers["arm"].commands[-1], "hold")

    def test_deadline_interrupts_a_long_action_segment_before_its_end(self):
        self.load()
        sent = []
        reader = self.readers["arm"]
        original = reader.control

        def control(operation, value, check):
            if operation == "send":
                sent.append(time.monotonic())
            return original(operation, value, check)

        reader.control = control
        with patch(
            "inference_platform.runtime.plan",
            side_effect=lambda actions, contract, initial, limits, check: (
                np.stack([initial, initial]),
                np.array([10.0]),
                [],
            ),
        ):
            started = time.monotonic()
            result = self.run_once()
        self.assertEqual(result["job"]["phase"], "done", result)
        self.assertEqual(result["chunks"], 0)
        self.assertTrue(sent)
        self.assertLessEqual(max(sent), self.runtime.job.deadline + 0.05)
        self.assertLess(time.monotonic() - started, 1.8)
        self.assertEqual(reader.commands[-1], "hold")

    def test_deadline_holds_while_prediction_is_pending_and_keeps_loaded_model(self):
        self.load()
        policy = self.runtime.policy
        policy.delay = 1.8
        self.runtime.start("single", self.settings, self.runtime.revision)
        self.wait(lambda: policy.predicts > 0)
        self.wait(lambda: "hold" in self.readers["arm"].commands, timeout=1.4)
        self.assertTrue(self.runtime.thread.is_alive(), "read-only prediction should still be draining")
        self.assertNotIn("send", self.readers["arm"].commands)
        self.wait(lambda: not self.runtime.thread.is_alive(), timeout=2)
        self.assertEqual(self.runtime.status()["job"]["phase"], "done")
        self.assertIs(self.runtime.policy, policy)
        self.assertFalse(policy.closed)

    def test_manual_stop_during_prediction_holds_without_waiting_for_prediction(self):
        self.load()
        self.settings["duration"] = 10
        policy = self.runtime.policy
        policy.delay = 1.0
        self.runtime.start("single", self.settings, self.runtime.revision)
        self.wait(lambda: policy.predicts > 0)
        started = time.monotonic()
        self.runtime.stop()
        self.wait(lambda: "hold" in self.readers["arm"].commands, timeout=0.5)
        self.assertLess(time.monotonic() - started, 0.5)
        self.wait(lambda: not self.runtime.thread.is_alive(), timeout=2)
        self.assertEqual(self.runtime.status()["job"]["phase"], "stopped")
        self.assertNotIn("send", self.readers["arm"].commands)
        self.assertFalse(policy.closed)

    def test_continuous_still_expires_after_initial_heartbeat_is_not_renewed(self):
        self.load()
        self.runtime.start("continuous", self.settings, self.runtime.revision)
        self.runtime.heartbeat(self.runtime.job.id)
        self.wait(lambda: "send" in self.readers["arm"].commands)
        self.wait(lambda: not self.runtime.thread.is_alive(), timeout=2.5)
        result = self.runtime.status()
        self.assertEqual(result["job"]["phase"], "stopped", result)
        self.assertIn("心跳中断", result["message"])
        self.assertEqual(self.readers["arm"].commands[-1], "hold")

    def test_rtc_pending_prediction_is_drained_after_deadline_without_model_reload(self):
        self.settings.update(rtcEnabled=True, rtcHorizon=1)
        self.load()
        policy = self.runtime.policy
        policy.delay = 0.75
        result = self.run_once()
        self.assertEqual(result["job"]["phase"], "done", result)
        self.assertGreaterEqual(result["rtc"]["updates"], 1)
        self.assertIs(self.runtime.policy, policy)
        self.assertFalse(policy.closed)
        self.assertEqual(self.readers["arm"].commands[-1], "hold")

    def test_old_monitor_guard_cannot_hold_new_job_or_stop_new_recording(self):
        self.load()
        old = SingleInferenceJob(10)
        self.runtime.job = old
        queued, received = [], threading.Event()

        class QueuedWorker:
            def command(self, operation, value, check):
                future = Future()
                queued.append((operation, check, future))
                received.set()
                return future

        old_recorder = SimpleNamespace(stop=threading.Event())
        self.runtime.recorder = old_recorder
        monitor = threading.Thread(
            target=self.runtime._single_monitor_hold, args=(old, {"right": QueuedWorker()}, "deadline")
        )
        monitor.start()
        self.assertTrue(received.wait(1))
        self.runtime.job = SingleInferenceJob(10)
        new_recorder = SimpleNamespace(stop=threading.Event())
        self.runtime.recorder = new_recorder
        operation, check, future = queued[0]
        self.assertEqual(operation, "hold")
        with self.assertRaises(JogStopped) as stopped:
            check()
        future.set_exception(stopped.exception)
        monitor.join(1)
        self.assertFalse(monitor.is_alive())
        self.assertTrue(old_recorder.stop.is_set())
        self.assertFalse(new_recorder.stop.is_set())
        self.runtime.recorder = None

    def test_unconfirmed_monitor_shutdown_locks_subsequent_motion(self):
        self.load()
        with patch.object(SingleInferenceJob, "join_monitor", return_value=False):
            result = self.run_once()
        self.assertTrue(result["job"]["recovery"], result)
        self.assertTrue(self.runtime.job.join_monitor())
        with self.assertRaisesRegex(ValueError, "停止未确认"):
            self.runtime.start("single", self.settings, self.runtime.revision)

    def test_monitor_timeout_is_not_lost_when_exception_has_no_message(self):
        self.load()
        job = SingleInferenceJob(10)
        self.runtime.job = job

        class TimedOutFuture:
            def result(self, timeout):
                raise TimeoutError

        worker = SimpleNamespace(command=lambda *args: TimedOutFuture())
        self.runtime._single_monitor_hold(job, {"right": worker}, "deadline")
        self.assertEqual(job.hold_error, "TimeoutError")


if __name__ == "__main__":
    unittest.main()
