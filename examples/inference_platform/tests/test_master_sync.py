"""Master tracking is bounded and cancellable; no hardware is opened."""

import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from inference_platform.hardware import ArmReader
from inference_platform.jog import JogStopped
from inference_platform.master_sync import MasterMirror, MirrorStoppedError, MirrorTracker, policy_speed_scale
from inference_platform.motion import ArmMotion


class MasterSyncTests(unittest.TestCase):
    def simulated_reader(self) -> ArmReader:
        from test_jog import SimulatedArm

        arm = SimulatedArm(7)
        arm.pose = [.1] * 7
        arm.move_js = arm.move_j
        grip_state = SimpleNamespace(value=.02, foc_status=None)

        def move_gripper(*, value: float, force: float) -> None:
            grip_state.value = value

        reader = object.__new__(ArmReader)
        reader.arm, reader.robot = arm, "nero"
        reader.info = {"id": "can3"}
        reader.limits = [(-1, 1)] * 7
        reader.gripper = SimpleNamespace(
            get_gripper_status=lambda: arm.reply(grip_state), move_gripper_m=move_gripper,
        )
        reader.teaching, reader.motion = False, None
        reader._request_state_feedback = lambda: None
        return reader

    def test_hardware_adapter_prepares_and_sends_first_master_target(self) -> None:
        reader = self.simulated_reader()
        prepared = reader.control("mirror_prepare", None, lambda: None)
        np.testing.assert_allclose(prepared["point"], [.1] * 7 + [.02])
        self.assertTrue(reader.arm.enabled)
        target = [.104] * 7 + [.0205]
        reader.control("mirror_send", target, lambda: None)
        np.testing.assert_allclose(reader.arm.pose, target[:7])
        self.assertAlmostEqual(reader.gripper.get_gripper_status().msg.value, target[-1])

    def test_hardware_adapter_rejects_invalid_master_targets_without_motion(self) -> None:
        reader = self.simulated_reader()
        reader.control("mirror_prepare", None, lambda: None)
        moves = list(reader.arm.moves)
        for target in ([0.] * 7, [float("nan")] + [0.] * 7,
                       [0.] * 7 + [.11], [2.] + [0.] * 6 + [.02]):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "同步目标"):
                reader.control("mirror_send", target, lambda: None)
            self.assertEqual(reader.arm.moves, moves)

    def test_teaching_preview_publishes_original_feedback_timestamp(self) -> None:
        reader = self.simulated_reader()
        reader.teaching = True
        stamp = time.monotonic()
        reader._leader_sample = lambda: {"point": [.1] * 7 + [.02], "stamp": stamp}
        sample, _ = reader.sample()
        self.assertEqual(sample["leader_timestamp"], stamp)
        self.assertEqual(sample["joint_radians"], [.1] * 7)
        self.assertEqual(sample["gripper_m"], .02)

    def edge_reader(self, *, teaching: bool = True, enabled: bool = True) -> ArmReader:
        reader = self.simulated_reader()
        reader.arm.pose[5] = np.deg2rad(-42.71)
        reader.limits[5] = (np.deg2rad(-42), np.deg2rad(50))
        reader.arm.enabled = enabled
        reader.arm.clipping = True
        reader.teaching = teaching
        reader._wait_leader = lambda check: {"point": [*reader.arm.pose, .02]}
        send = reader.arm.move_j

        def bounded_send(pose: list[float]) -> None:
            # Model SDK clipping as a hard assertion: no caller may rely on it
            # to silently jump an out-of-range target to the boundary.
            self.assertTrue(all(lo <= q <= hi for q, (lo, hi) in zip(pose, reader.limits, strict=True)))
            self.assertTrue(any(call == ("speed", 10) for call in reader.arm.calls))
            send(pose)

        reader.arm.move_j = reader.arm.move_js = bounded_send
        return reader

    def test_p_handoff_recovers_j6_edge_at_low_speed_without_enabling(self) -> None:
        reader = self.edge_reader()
        original = list(reader.arm.pose)
        held = reader.control("leader_hold", None, lambda: None)
        self.assertFalse(reader.teaching)
        self.assertTrue(reader.arm.clipping)
        self.assertAlmostEqual(np.rad2deg(held["point"][5]), -41.9)
        for sent in reader.arm.moves:
            self.assertEqual(sent[:5] + sent[6:], original[:5] + original[6:])
        self.assertFalse(any(isinstance(call, tuple) and call[0] == "enable" for call in reader.arm.calls))
        self.assertNotIn("estop", reader.arm.calls)

    def test_initial_master_alignment_also_recovers_existing_edge_pose(self) -> None:
        reader = self.edge_reader(teaching=False)
        prepared = reader.control("mirror_prepare", None, lambda: None)
        self.assertAlmostEqual(np.rad2deg(prepared["point"][5]), -41.9)
        self.assertTrue(reader.arm.clipping)
        self.assertNotIn("estop", reader.arm.calls)

    def test_invalid_or_disabled_edge_is_rejected_before_any_motion(self) -> None:
        for enabled, degrees in ((False, -42.71), (True, -53.)):
            with self.subTest(enabled=enabled, degrees=degrees):
                reader = self.edge_reader(enabled=enabled, teaching=False)
                reader.arm.pose[5] = np.deg2rad(degrees)
                with self.assertRaises(ValueError):
                    reader.control("mirror_prepare", None, lambda: None)
                self.assertEqual(reader.arm.moves, [])
                self.assertFalse(any(isinstance(call, tuple) and call[0] == "enable" for call in reader.arm.calls))

    def test_cancel_boundary_recovery_does_not_continue_to_alignment(self) -> None:
        reader = self.edge_reader()

        def stop_after_first_move() -> None:
            if reader.arm.moves:
                raise JogStopped("cancel")

        with self.assertRaises(JogStopped):
            reader.control("leader_hold", None, stop_after_first_move)
        self.assertEqual(len(reader.arm.moves), 1)
        self.assertTrue(reader.motion.touched)
        self.assertNotIn(("speed", 100), reader.arm.calls)

    def test_park_preparation_exits_master_teaching_before_return(self) -> None:
        reader = self.edge_reader()
        prepared = reader.control("prepare", True, lambda: None)
        self.assertFalse(reader.teaching)
        self.assertAlmostEqual(np.rad2deg(prepared["point"][5]), -41.9)
        self.assertTrue(reader.arm.enabled)
        self.assertEqual(reader.arm.calls[-1], ("speed", 10))

    def test_master_latches_measured_pose_before_enable(self):
        from test_jog import SimulatedArm

        arm = SimulatedArm(7)
        arm.pose = [.1] * 7
        events = []
        enable = arm.enable
        arm.move_js = lambda pose: events.append(("latch", list(pose), arm.enabled))
        arm.enable = lambda **kwargs: (events.append(("enable",)), enable(**kwargs))[-1]
        grip = SimpleNamespace(get_gripper_status=lambda: arm.reply(SimpleNamespace(value=.02, foc_status=None)))
        reader = SimpleNamespace(arm=arm, robot="nero", limits=[(-1, 1)] * 7, gripper=grip,
                                 _request_state_feedback=lambda: None)
        motion = ArmMotion(reader, home=True, latch_start=True)
        motion.prepare(lambda: None)
        self.assertEqual(events[0], ("latch", [.1] * 7, False))
        self.assertEqual(events[1][0], "enable")
        self.assertEqual(arm.moves, [])

    def test_alignment_is_slow_and_tracker_follows_measured_motion(self):
        tracker = MirrorTracker([0.] * 7 + [.02], np.array([[-2., 2.]] * 7), now=0)
        target = [.5] + [0.] * 6 + [.03]
        next_point, status = tracker.step(target, [0.] * 7 + [.02], .02, aligning=True)
        self.assertAlmostEqual(next_point[0], .004)
        self.assertAlmostEqual(next_point[-1], .0205)
        self.assertGreater(status["gap_deg"], 20)
        with self.assertRaisesRegex(ValueError, "同步误差"):
            tracker.step(target, next_point, .04)

    def test_late_loop_stalled_master_and_unreachable_pose_are_rejected(self):
        limits = np.array([[-2., 2.]] * 7)
        tracker = MirrorTracker([0.] * 8, limits, now=0)
        with self.assertRaisesRegex(ValueError, "250 ms"):
            tracker.step([0.] * 8, [0.] * 8, .3)
        tracker.reference[0] = .1
        with self.assertRaisesRegex(ValueError, "未跟上"):
            tracker.step([.1] + [0.] * 7, [0.] * 8, .02)
        with self.assertRaisesRegex(ValueError, "可同步范围"):
            tracker.step([2.1] + [0.] * 7, [0.] * 8, .02)

    def test_pacing_prevents_a_slow_master_accumulating_a_six_degree_gap(self) -> None:
        def simulate(paced: bool) -> tuple[list[float], list[float], float]:
            tracker = MirrorTracker([0.] * 8, np.array([[-2., 2.]] * 7), now=0)
            follower, master = 0., 0.
            gaps, scales = [], []
            for step in range(1, 301):
                gap = abs(np.degrees(follower - master))
                scale = policy_speed_scale(gap) if paced else 1.
                follower += .25 * .02 * scale
                command, status = tracker.step([follower] + [0.] * 7, [master] + [0.] * 7, step * .02)
                master += .035 * (command[0] - master)
                gaps.append(status["gap_deg"])
                scales.append(scale)
            return gaps, scales, follower

        with self.assertRaisesRegex(ValueError, "同步误差"):
            simulate(False)
        gaps, scales, progress = simulate(True)
        self.assertLess(max(gaps), 3.)
        self.assertLess(min(scales), .5)
        self.assertGreater(progress, .2)

    def virtual_mirror(self, *, work_seconds: float = .012, stuck: bool = False,
                       moving: bool = False) -> tuple[list[float], list[str]]:
        now, reports, errors = [0.], [], []

        class VirtualCancel:
            cancelled = False

            def wait(self, delay: float) -> bool:
                now[0] += delay
                return self.cancelled

            def is_set(self) -> bool:
                return self.cancelled

            def set(self) -> None:
                self.cancelled = True

        def read_master(check):
            now[0] += work_seconds / 2
            return ([now[0] * .05] if moving else [0.]) + [0.] * 7

        def send(target, check):
            now[0] += work_seconds / 2

        def report(status):
            reports.append(now[0])
            if len(reports) >= (400 if stuck else 8):
                mirror.cancel()

        with patch("inference_platform.master_sync.time.monotonic", side_effect=lambda: now[0]):
            mirror = MasterMirror([0.] * 8, np.array([[-2., 2.]] * 7),
                                  read_follower=lambda check: [(.06 if stuck else 0.) + (now[0] * .05 if moving else 0.)] + [0.] * 7,
                                  read_master=read_master, send=send, check=lambda: None,
                                  report=report, failed=errors.append)
            mirror.cancelled = VirtualCancel()
            mirror._run()
        return reports, errors

    def test_mirror_period_includes_work_and_does_not_replay_overruns(self) -> None:
        for work in (.012, .040):
            with self.subTest(work=work):
                reports, errors = self.virtual_mirror(work_seconds=work)
                self.assertEqual(errors, [])
                np.testing.assert_allclose(np.diff(reports), max(.02, work))

    def test_a_physically_stuck_master_still_stops(self) -> None:
        reports, errors = self.virtual_mirror(stuck=True)
        self.assertGreater(reports[-1], 5.)
        self.assertEqual(len(errors), 1)
        self.assertIn("连续 5 秒", errors[0])

    def test_master_making_progress_is_not_mistaken_for_a_stall(self) -> None:
        reports, errors = self.virtual_mirror(stuck=True, moving=True)
        self.assertGreater(reports[-1], 7.)
        self.assertEqual(errors, [])

    def test_canceled_owner_callback_cannot_send_a_late_target(self):
        ready = threading.Event()
        callbacks = []
        errors = []

        def delayed_send(target, check):
            callbacks.append(check)
            ready.set()

        mirror = MasterMirror([0.] * 8, np.array([[-2., 2.]] * 7),
                              read_follower=lambda check: [0.] * 8,
                              read_master=lambda check: [0.] * 8,
                              send=delayed_send, check=lambda: None,
                              report=lambda result: None, failed=errors.append)
        mirror.start()
        self.assertTrue(ready.wait(1))
        mirror.stop()
        count = len(callbacks)
        time.sleep(.03)
        self.assertEqual(len(callbacks), count)
        with self.assertRaises(MirrorStoppedError):
            callbacks[0]()
        self.assertFalse(errors)


if __name__ == "__main__":
    unittest.main()
