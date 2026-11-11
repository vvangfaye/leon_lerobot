"""Human takeover, fresh resumption and data provenance without physical devices."""

import json
import threading
import time
import unittest
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_inference as baseline
from inference_platform.hardware import ArmReader, FreshFeedback
from inference_platform.intervention import InterventionRequestedError, InterventionSession, RelativeTakeover


class SessionTests(unittest.TestCase):
    def test_leader_exit_holds_current_pose_without_enabling_or_homing(self):
        from test_jog import SimulatedArm

        arm = SimulatedArm(7)
        arm.enabled = True
        arm.pose = [.1] * 7
        arm._msg_mode = SimpleNamespace(enable_can_push=0, move_mode=1,
            Enums=SimpleNamespace(CanActiveMsgReporting=SimpleNamespace(ENABLE=1)))
        arm._set_mode = lambda: arm.calls.append("feedback")
        reader = ArmReader.__new__(ArmReader)
        reader.arm, reader.robot, reader.info = arm, "nero", {"id": "can3"}
        reader.limits, reader.teaching, reader.fresh = [(-1, 1)] * 7, True, FreshFeedback()
        reader.gripper = SimpleNamespace(
            get_gripper_status=lambda: arm.reply(SimpleNamespace(value=.04, foc_status=None)),
            move_gripper_m=lambda **kwargs: None,
        )
        reader._wait_leader = lambda check: {"point": [.1] * 7 + [.04]}
        reader.control("leader_hold", None, lambda: None)
        self.assertEqual(arm.moves, [[.1] * 7])
        self.assertFalse(any(isinstance(call, tuple) and call[0] == "enable" for call in arm.calls))
        self.assertFalse(reader.teaching)

    def test_relative_takeover_keeps_current_grasp_and_has_no_alignment_jump(self):
        leader = np.r_[np.arange(7) * .1, .07]
        follower = np.r_[np.ones(7) * -.1, .015]
        mapping = RelativeTakeover(leader, follower, np.array([[-3, 3]] * 7))
        result, clipped = mapping.target(leader)
        np.testing.assert_allclose(result, follower)
        self.assertFalse(clipped)
        leader[0] += .02
        result, _ = mapping.target(leader)
        self.assertAlmostEqual(result[0], -.08)
        self.assertAlmostEqual(result[-1], .015)

    def test_request_invalidates_policy_and_human_requires_heartbeat(self):
        session = InterventionSession()
        session.check_policy()
        session.request("human")
        with self.assertRaises(InterventionRequestedError):
            session.check_policy()
        session.heartbeat_at -= 2
        with self.assertRaisesRegex(Exception, "心跳"):
            session.check_human_lease()


class HumanReader(baseline.SimReader):
    def sample(self):
        sample, jpeg = super().sample()
        if getattr(self, "teaching", False):
            sample["leader_timestamp"] = self.captured - (1 if getattr(self, "stale_teaching", False) else 0)
        return sample, jpeg

    def control(self, operation, value, check):
        if operation in ("pause", "leader_prepare", "leader_read", "leader_hold", "manual_send", "mirror_prepare", "mirror_send"):
            assert self.owner == __import__("threading").get_ident()
            check()
            self.commands.append(operation)
            if operation in ("leader_prepare", "leader_hold"):
                time.sleep(.06)
            if operation == "leader_prepare":
                self.teaching = True
            elif operation in ("leader_hold", "mirror_prepare"):
                self.teaching = False
            if operation == "leader_read":
                self.q[0] += .001
            elif operation in ("manual_send", "mirror_send"):
                response = getattr(self, "mirror_response", 1.) if operation == "mirror_send" else 1.
                self.q = self.q + response * (np.asarray(value[:-1]) - self.q)
                self.grip += response * (value[-1] - self.grip)
            if operation == "mirror_prepare":
                return {"point": [*self.q, self.grip], "limits": [[-3.2, 3.2]] * 7}
            return {"point": [*self.q, self.grip], "stamp": time.monotonic()}
        return super().control(operation, value, check)


class RuntimeInterventionTests(unittest.TestCase):
    checkpoint = baseline.RuntimeTests.checkpoint
    wait = baseline.RuntimeTests.wait
    load = baseline.RuntimeTests.load

    def setUp(self):
        with patch.object(baseline, "SimReader", HumanReader):
            baseline.RuntimeTests.setUp(self)
            self.manager.open("other", self.manager.revision)
        self.wait(lambda: self.manager.workers["other"].snapshot()["phase"] == "ready")
        for old, new in (("arm", "can1"), ("other", "can3")):
            self.manager.workers[new] = self.manager.workers.pop(old)
            self.manager.devices[new] = self.manager.devices.pop(old)
            self.manager.devices[new]["id"] = new
            if old in self.manager.roles:
                self.manager.roles[new] = self.manager.roles.pop(old)
        self.manager.assign("can3", "right_leader", self.manager.revision)
        self.manager.confirm(self.manager.revision, True)
        self.settings.update(rlEnabled=True, interventionEnabled=True, record=True, rtcEnabled=False,
                             datasetName="nero/hil_test", outputDir=str(self.root / "recordings"), duration=8)
        self.load()

    def request(self, target):
        self.runtime.request_intervention(target, self.runtime.job.id, self.runtime.revision)

    def test_home_aligns_master_after_follower_without_loading_or_running_policy(self) -> None:
        policy = self.runtime.policy
        self.runtime.unload(self.runtime.revision)
        self.settings.update(masterSyncEnabled=True, interventionEnabled=False, rlEnabled=False)
        target = np.r_[np.full(7, .08), .035]
        self.runtime.task_start = {"robot": "nero", "right": {
            "joint_radians": target[:-1].tolist(), "gripper_m": target[-1],
        }}
        follower_at_alignment = []
        control = self.readers["other"].control

        def check_order(operation: str, value: object, check: Callable) -> dict | None:
            if operation == "mirror_prepare":
                follower_at_alignment.append([*self.readers["arm"].q, self.readers["arm"].grip])
            return control(operation, value, check)

        self.readers["other"].control = check_order
        result = baseline.RuntimeTests.run_once(self, "home")
        self.assertEqual(result["job"]["phase"], "done", result)
        self.assertFalse(result["job"]["recovery"], result)
        np.testing.assert_allclose(follower_at_alignment, [target])
        np.testing.assert_allclose(self.readers["other"].q, target[:-1], atol=np.deg2rad(.8))
        self.assertAlmostEqual(self.readers["other"].grip, target[-1], delta=.002)
        self.assertEqual(policy.calls, [])
        self.assertIsNone(self.runtime.contract)
        self.assertIsNone(self.runtime.recorder)
        self.assertIsNone(self.runtime.experience)
        self.assertIsNone(self.runtime.master_sync)
        self.assertFalse((self.root / "recordings").exists())
        self.assertEqual(self.readers["arm"].commands[-1], "hold")
        self.assertEqual(self.readers["other"].commands[-1], "leader_hold")
        self.assertIn("两臂保持使能，未启动策略", result["message"])
        for reader in self.readers.values():
            self.assertNotIn("send", reader.commands)
            self.assertNotIn("park_disable", reader.commands)

    def test_home_master_assignment_checked_before_follower_moves(self) -> None:
        self.settings["masterSyncEnabled"] = True
        self.runtime.task_start = {"robot": "nero", "right": {"joint_radians": [.08] * 7, "gripper_m": .035}}
        for role in ("", "left_leader"):
            with self.subTest(role=role):
                self.manager.assign("can3", role, self.manager.revision)
                self.manager.confirm(self.manager.revision, True)
                with self.assertRaisesRegex(ValueError, "连接右主臂 can3"):
                    self.runtime.start("home", self.settings, self.runtime.revision)
                self.assertEqual(self.readers["arm"].commands, [])
                self.assertEqual(self.readers["other"].commands, [])

    def test_cancel_home_alignment_holds_both_without_disabling_or_policy(self) -> None:
        self.settings["masterSyncEnabled"] = True
        self.runtime.task_start = {"robot": "nero", "right": {"joint_radians": [.4] * 7, "gripper_m": .035}}
        self.runtime.start("home", self.settings, self.runtime.revision)
        self.wait(lambda: "mirror_send" in self.readers["other"].commands)
        self.runtime.stop()
        self.wait(lambda: not self.runtime.thread.is_alive())
        state = self.runtime.status()
        self.assertEqual(state["job"]["phase"], "stopped", state)
        self.assertFalse(state["job"]["recovery"], state)
        self.assertEqual(self.readers["arm"].commands[-1], "hold")
        self.assertEqual(self.readers["other"].commands[-1], "leader_hold")
        self.assertEqual(self.runtime.policy.calls, [])
        self.assertIsNone(self.runtime.recorder)
        for reader in self.readers.values():
            self.assertNotIn("park_disable", reader.commands)

    def test_park_includes_master_and_holds_both_before_disabling(self) -> None:
        self.settings["masterSyncEnabled"] = False
        events = []
        for name in ("arm", "other"):
            reader = self.readers[name]
            control = reader.control

            def observed(operation, value, check, *, name=name, control=control):
                events.append((name, operation))
                return control(operation, value, check)

            reader.control = observed
        from inference_platform.app import create_platform_app
        client = create_platform_app(devices=self.manager, runtime=self.runtime).test_client()
        response = client.post("/api/inference/park", json={
            "revision": self.runtime.revision, "settings": self.settings, "return_ui_version": 3,
            "park_arms": {"can1": "right_follower", "can3": "right_leader"},
        }, headers={"X-Platform-Request": "1"})
        self.assertEqual(response.status_code, 200, response.get_json())
        self.wait(lambda: not self.runtime.thread.is_alive(), 15)
        result = self.runtime.status()
        self.assertEqual(result["job"]["phase"], "done", result)
        first_disable = next(index for index, event in enumerate(events) if event[1] == "park_disable")
        for name in ("arm", "other"):
            np.testing.assert_allclose(np.degrees(self.readers[name].q), [0, -100, 0, 120, 0, 0, 90])
            self.assertEqual(self.readers[name].commands[-2:], ["hold", "park_disable"])
            self.assertLess(events.index((name, "home")), first_disable)
            self.assertLess(events.index((name, "hold")), first_disable)
            self.assertNotIn("mirror_send", self.readers[name].commands)
        self.assertEqual(self.runtime.policy.calls, [])
        self.assertIsNone(self.runtime.intervention)

    def test_park_master_failure_does_not_disable_either_arm(self) -> None:
        control = self.readers["other"].control

        def failed_home(operation, value, check):
            if operation == "home":
                raise ValueError("master return failed")
            return control(operation, value, check)

        self.readers["other"].control = failed_home
        result = baseline.RuntimeTests.run_once(self, "park")
        self.assertEqual(result["job"]["phase"], "error", result)
        for name in ("arm", "other"):
            self.assertNotIn("park_disable", self.readers[name].commands)
            self.assertEqual(self.readers[name].commands[-1], "hold")

    def test_changed_park_scope_and_old_ui_are_rejected_before_motion(self) -> None:
        with self.assertRaisesRegex(ValueError, "范围已变化"):
            self.runtime.start("park", {**self.settings, "_park_arms": {"can1": "right_follower"}}, self.runtime.revision)
        from inference_platform.app import create_platform_app
        client = create_platform_app(devices=self.manager, runtime=self.runtime).test_client()
        response = client.post("/api/inference/park", json={
            "revision": self.runtime.revision, "settings": self.settings, "return_ui_version": 2,
        }, headers={"X-Platform-Request": "1"})
        self.assertEqual(response.status_code, 409)
        self.assertIn("刷新", response.get_json()["error"])
        for name in ("arm", "other"):
            self.assertEqual(self.readers[name].commands, [])

    def test_cancel_pair_parking_never_disables_either_arm(self) -> None:
        entered = threading.Event()
        control = self.readers["arm"].control

        def waiting_home(operation, value, check):
            if operation == "home":
                entered.set()
                while True:
                    check()
                    time.sleep(.005)
            return control(operation, value, check)

        self.readers["arm"].control = waiting_home
        self.runtime.start("park", self.settings, self.runtime.revision)
        self.assertTrue(entered.wait(3))
        self.runtime.stop()
        self.wait(lambda: not self.runtime.thread.is_alive(), 10)
        self.assertEqual(self.runtime.status()["job"]["phase"], "stopped")
        for name in ("arm", "other"):
            self.assertNotIn("park_disable", self.readers[name].commands)

    def test_dual_pair_parking_includes_all_four_assigned_arms(self) -> None:
        self.manager.configure({**self.config, "arms": "dual"}, self.manager.revision)
        for identity, role in (("can0", "left_follower"), ("can2", "left_leader")):
            self.manager.devices[identity] = {"id": identity, "kind": "arm"}
            self.manager.open(identity, self.manager.revision)
            self.wait(lambda identity=identity: self.manager.workers[identity].snapshot()["phase"] == "ready")
            self.manager.assign(identity, role, self.manager.revision)
        self.manager.confirm(self.manager.revision, True)
        result = baseline.RuntimeTests.run_once(self, "park")
        self.assertEqual(result["job"]["phase"], "done", result)
        for name in ("arm", "other", "can0", "can2"):
            np.testing.assert_allclose(np.degrees(self.readers[name].q), [0, -100, 0, 120, 0, 0, 90])
            self.assertEqual(self.readers[name].commands[-1], "park_disable")

    def test_stale_or_other_episode_request_cannot_take_control(self):
        self.runtime.start("single", self.settings, self.runtime.revision)
        self.wait(lambda: self.runtime.recorder is not None)
        for identity, revision in (("old-episode", self.runtime.revision), (self.runtime.job.id, "old-revision")):
            with self.assertRaisesRegex(ValueError, "本集已变化"):
                self.runtime.request_intervention("human", identity, revision)
        self.assertNotIn("pause", self.readers["arm"].commands)
        self.runtime.stop()
        self.wait(lambda: not self.runtime.thread.is_alive(), 10)

    def test_takeover_resume_records_human_segments_and_resets_policy(self):
        self.runtime.start("single", self.settings, self.runtime.revision)
        self.wait(lambda: self.runtime.recorder is not None and self.runtime.chunks >= 1)
        self.request("human")
        self.wait(lambda: self.runtime.intervention.phase == "human")
        self.wait(lambda: self.readers["arm"].commands.count("manual_send") >= 10)
        self.request("policy")
        self.wait(lambda: self.runtime.intervention.phase == "policy")
        self.wait(lambda: self.runtime.chunks >= 2)
        self.runtime.stop()
        self.wait(lambda: not self.runtime.thread.is_alive(), 10)
        state = self.runtime.status()
        self.assertFalse(state["job"]["recovery"], state)
        experience = state["experience"]
        self.assertTrue(experience["quality"]["valid"], experience)
        self.assertTrue(experience["assisted"])
        self.assertGreater(experience["human_frames"], 0)
        self.assertEqual(experience["intervention_count"], 1)
        self.assertGreaterEqual(self.runtime.policy.calls.count("reset"), 2)
        path = Path(experience["dataset_root"])
        rows = [json.loads(line) for line in (path / "rl_provenance.jsonl").read_text().splitlines()]
        self.assertTrue(any(row["command"] and row["command"]["source"] == "human" for row in rows))
        self.assertTrue(any(row["control"]["source"] == "transition" for row in rows))
        self.runtime.label_experience("success", experience["episode_id"], self.runtime.revision)
        self.assertTrue(self.runtime.experience.snapshot()["assisted"])
        from examples.pi05_recap.intervention_data import export_interventions
        contract = {"action_names": self.runtime.contract.names, "action_dim": 8,
                    "camera_keys": list(self.runtime.contract.cameras),
                    "image_shapes": {"observation.images.head": [3, 32, 48]}}
        with patch("examples.pi05_recap.intervention_data._contract", return_value=contract):
            exported = export_interventions(path, horizon=2)
        self.assertTrue(exported["assisted"])
        self.assertFalse(exported["autonomous_success"])
        self.assertFalse(exported["on_policy_actor_eligible"])
        self.assertTrue(exported["human_bc_window_starts"])
        first_human = min(exported["human_frame_indices"])
        self.assertTrue(all(index > first_human for index in exported["policy_terminal_return_frame_indices"]))

    def test_takeover_holds_while_policy_prediction_is_still_pending(self):
        self.runtime.policy.delay = .7
        self.runtime.start("single", self.settings, self.runtime.revision)
        self.wait(lambda: self.runtime._predicting)
        self.request("human")
        self.wait(lambda: "pause" in self.readers["arm"].commands, .4)
        self.assertTrue(self.runtime._predicting)
        self.wait(lambda: self.runtime.intervention.phase == "human")
        self.assertNotIn("send", self.readers["arm"].commands)
        self.runtime.stop()
        self.wait(lambda: not self.runtime.thread.is_alive(), 10)

    def test_human_lease_stops_server_owned_single_trial(self):
        self.runtime.start("single", self.settings, self.runtime.revision)
        self.wait(lambda: self.runtime.recorder is not None)
        self.request("human")
        self.wait(lambda: self.runtime.intervention.phase == "human")
        self.heartbeat_stop.set()
        self.wait(lambda: not self.runtime.thread.is_alive(), 6)
        self.assertIn("心跳", self.runtime.status()["job"]["message"])
        self.assertIn("leader_hold", self.readers["other"].commands)

    def test_human_follow_uses_published_master_feedback_without_read_rpc(self) -> None:
        self.runtime.start("single", self.settings, self.runtime.revision)
        self.wait(lambda: self.runtime.chunks >= 1)
        self.request("human")
        self.wait(lambda: self.runtime.intervention.phase == "human")
        self.wait(lambda: "manual_send" in self.readers["arm"].commands)
        origin = self.readers["arm"].q.copy()
        self.readers["other"].q[0] += .04
        self.wait(lambda: self.readers["arm"].q[0] > origin[0] + .035)
        self.assertNotIn("leader_read", self.readers["other"].commands)
        self.runtime.stop()
        self.wait(lambda: not self.runtime.thread.is_alive(), 10)
        self.assertFalse(self.runtime.status()["job"]["recovery"])

    def test_stale_cached_master_stops_human_follow(self) -> None:
        self.runtime.start("single", self.settings, self.runtime.revision)
        self.wait(lambda: self.runtime.chunks >= 1)
        self.request("human")
        self.wait(lambda: self.runtime.intervention.phase == "human")
        self.readers["other"].stale_teaching = True
        self.wait(lambda: not self.runtime.thread.is_alive(), 10)
        state = self.runtime.status()
        self.assertEqual(state["job"]["phase"], "error", state)
        self.assertIn("示教反馈过期", state["job"]["message"])
        self.assertEqual(self.readers["arm"].commands[-1], "hold")
        self.assertEqual(self.readers["other"].commands[-1], "leader_hold")

    def test_motorized_master_aligns_then_mirrors_and_yields_to_human(self):
        self.settings["masterSyncEnabled"] = True
        self.readers["other"].q[0] = .08
        predict = self.runtime.policy.call

        def moving_policy(request, check):
            result = predict(request, check)
            if request["op"] == "predict":
                result["actions"][:, 0] += .02
            return result

        self.runtime.policy.call = moving_policy
        self.runtime.start("single", self.settings, self.runtime.revision)
        self.wait(lambda: self.runtime.intervention.phase == "synchronizing")
        self.assertEqual(self.runtime.policy.predicts, 0)
        self.assertTrue(np.allclose(self.readers["arm"].q, 0))
        self.wait(lambda: self.runtime.chunks >= 2)
        self.assertGreater(self.readers["other"].commands.count("mirror_send"), 4)
        self.assertLess(np.max(np.abs(self.readers["other"].q - self.readers["arm"].q)), np.deg2rad(6))
        self.request("human")
        self.wait(lambda: self.runtime.intervention.phase == "human")
        last_prepare = len(self.readers["other"].commands) - 1
        self.wait(lambda: self.readers["arm"].commands.count("manual_send") >= 5)
        self.assertNotIn("mirror_send", self.readers["other"].commands[last_prepare + 1:])
        self.request("policy")
        self.wait(lambda: self.runtime.intervention.phase == "policy")
        self.assertEqual(self.runtime.intervention.snapshot()["master_sync"]["enabled"], True)
        self.runtime.stop()
        self.wait(lambda: not self.runtime.thread.is_alive(), 10)
        self.assertIsNone(self.runtime.master_sync)
        self.assertFalse(self.runtime.status()["job"]["recovery"], self.runtime.status())
        self.assertTrue(self.runtime.experience.snapshot()["master_sync_enabled"])

    def test_master_disconnect_stops_policy_and_mirror(self):
        self.settings["masterSyncEnabled"] = True
        self.runtime.start("single", self.settings, self.runtime.revision)
        self.wait(lambda: self.runtime.chunks >= 1)
        self.manager.workers["can3"].stop.set()
        self.wait(lambda: not self.runtime.thread.is_alive(), 10)
        self.assertEqual(self.runtime.status()["job"]["phase"], "error")
        self.assertIn("主臂同步", self.runtime.status()["job"]["message"])
        self.assertFalse(self.runtime.experience.snapshot()["quality"]["valid"])

    def test_policy_slows_for_a_lagging_master_and_finishes_without_sync_error(self) -> None:
        self.settings.update(masterSyncEnabled=True, duration=4)
        self.readers["other"].mirror_response = .035
        predict = self.runtime.policy.call

        def moving_policy(request, check):
            result = predict(request, check)
            if request["op"] == "predict":
                result["actions"][:, 0] += .15
            return result

        self.runtime.policy.call = moving_policy
        self.runtime.start("single", self.settings, self.runtime.revision)
        self.wait(lambda: not self.runtime.thread.is_alive(), 15)
        state = self.runtime.status()
        self.assertEqual(state["job"]["phase"], "done", state)
        self.assertFalse(state["job"]["recovery"], state)
        scales = [row["sync_speed_scale"] for row in self.runtime.command_history if "sync_speed_scale" in row]
        self.assertLess(min(scales), .5)
        self.assertGreater(self.readers["arm"].q[0], .1)
        self.assertLess(state["intervention"]["master_sync"]["gap_deg"], 6.)

    def test_human_can_take_over_while_policy_waits_for_master(self) -> None:
        self.settings.update(masterSyncEnabled=True, duration=10)
        self.readers["other"].mirror_response = 0.
        predict = self.runtime.policy.call

        def moving_policy(request, check):
            result = predict(request, check)
            if request["op"] == "predict":
                result["actions"][:, 0] += .15
            return result

        self.runtime.policy.call = moving_policy
        self.runtime.start("single", self.settings, self.runtime.revision)
        self.wait(lambda: self.runtime.intervention.snapshot()["master_sync"].get("policy_speed_scale", 1) < .1)
        self.request("human")
        self.wait(lambda: self.runtime.intervention.phase == "human")
        self.runtime.stop()
        self.wait(lambda: not self.runtime.thread.is_alive(), 10)
        self.assertFalse(self.runtime.status()["job"]["recovery"])

    def test_policy_resumes_waited_segment_without_skipping_ahead(self) -> None:
        self.settings.update(masterSyncEnabled=True, duration=3)
        self.readers["other"].mirror_response = 0.
        predict = self.runtime.policy.call

        def moving_policy(request, check):
            result = predict(request, check)
            if request["op"] == "predict":
                result["actions"][:, 0] += .15
            return result

        self.runtime.policy.call = moving_policy
        self.runtime.start("single", self.settings, self.runtime.revision)
        self.wait(lambda: self.runtime.intervention.snapshot()["master_sync"].get("policy_speed_scale", 1) < .01)
        time.sleep(.35)
        self.readers["other"].mirror_response = 1.
        self.wait(lambda: not self.runtime.thread.is_alive(), 12)
        state = self.runtime.status()
        self.assertEqual(state["job"]["phase"], "done", state)
        actions = np.array([row["action"] for row in self.runtime.command_history if row["source"] == "policy"])
        self.assertGreater(actions[-1, 0], .2)
        self.assertLess(np.max(np.abs(np.diff(actions[:, 0]))), .03)


if __name__ == "__main__":
    unittest.main()
