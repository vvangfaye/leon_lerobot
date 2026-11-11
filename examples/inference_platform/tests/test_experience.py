"""RL task labels and real command provenance with simulated I/O only."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_inference as baseline
from inference_platform.app import create_platform_app
from inference_platform.experience import Experience, validate_experience_settings
from inference_platform.jobs import SingleInferenceJob


class ExperienceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)
        self.contract = SimpleNamespace(
            path=self.path / "checkpoint",
            names=[*[f"joint{i}.pos" for i in range(1, 8)], "gripper.pos"],
            cameras={"observation.images.head": "head"},
            config={"robot": "nero", "arms": "single", "space": "joint"},
            model_type="pi05",
        )
        self.experience = Experience(
            self.path,
            self.contract,
            "pack",
            {"arm_channels": ["can1"], "arm_roles": {"can1": "right_follower"}},
        )
        self.addCleanup(self.experience.provenance.close)

    @staticmethod
    def observation(index=0, source="policy"):
        stamp = 100.0 + index / 30
        command = (
            None
            if source is None
            else {"id": index + 1, "sent_at": stamp - 0.01, "action": [0.0] * 8, "source": source}
        )
        return {
            "captured": stamp,
            "camera_timestamps": {"observation.images.head": stamp - 0.02},
            "feedback_timestamps": {"can1": stamp - 0.01},
            "command_snapshot": command,
        }

    def finish(self, phase="stopped", error=None):
        self.experience.frame(0, self.observation(), np.zeros(8, dtype=np.float32))
        self.experience.finish(phase, "user stop", 1, error)

    def test_stop_is_unlabeled_and_human_label_does_not_erase_end_reason(self):
        self.finish()
        before = self.experience.snapshot()
        self.assertTrue(before["quality"]["valid"])
        self.assertEqual(before["outcome"], "unlabeled")
        self.assertTrue(before["truncated"])
        self.assertFalse(before["terminated"])
        self.experience.label("success", before["episode_id"])
        after = json.loads((self.path / "rl_episode.json").read_text())
        self.assertEqual(after["outcome"], "success")
        self.assertEqual(after["end_reason"], "user stop")
        self.assertTrue(after["terminated"])
        self.assertFalse(after["truncated"])
        self.assertFalse(after["assisted"])

    def test_system_fault_cannot_be_labeled_into_valid_training_data(self):
        self.finish("error", "camera failed")
        state = self.experience.snapshot()
        self.assertFalse(state["quality"]["valid"])
        with self.assertRaises(ValueError):
            self.experience.label("success", state["episode_id"])

    def test_recording_stale_episode_and_overwrite_labels_are_rejected(self):
        identity = self.experience.snapshot()["episode_id"]
        with self.assertRaises(ValueError):
            self.experience.label("success", identity)
        self.finish()
        with self.assertRaises(ValueError):
            self.experience.label("success", "another-episode")
        with self.assertRaises(ValueError):
            self.experience.label("unknown", identity)
        self.experience.label("failure", identity)
        with self.assertRaises(ValueError):
            self.experience.label("success", identity)

    def test_uncommanded_prefix_is_preserved_and_policy_command_is_required(self):
        self.experience.frame(0, self.observation(source=None), np.zeros(8, dtype=np.float32))
        self.experience.frame(1, self.observation(1, "hold"), np.zeros(8, dtype=np.float32))
        self.experience.finish("done", "timeout", 2, None)
        rows = [json.loads(line) for line in (self.path / "rl_provenance.jsonl").read_text().splitlines()]
        self.assertIsNone(rows[0]["command"])
        self.assertEqual([row["frame_index"] for row in rows], [0, 1])
        self.assertFalse(self.experience.snapshot()["quality"]["valid"])

    def test_future_command_nonmonotonic_time_and_wrong_actions_are_rejected(self):
        observation = self.observation()
        observation["command_snapshot"]["sent_at"] += 1
        with self.assertRaises(ValueError):
            self.experience.frame(0, observation, np.zeros(8, dtype=np.float32))
        with self.assertRaises(ValueError):
            self.experience.frame(0, self.observation(), np.ones(8, dtype=np.float32))
        self.experience.frame(0, self.observation(), np.zeros(8, dtype=np.float32))
        with self.assertRaises(ValueError):
            self.experience.frame(1, self.observation(), np.zeros(8, dtype=np.float32))

    def test_rl_requires_saved_single_arm_pi05_without_rtc(self):
        settings = {"rlEnabled": True, "record": True, "rtcEnabled": False}
        self.assertTrue(validate_experience_settings(settings, self.contract))
        for updates in ({"record": False}, {"rtcEnabled": True}, {"rlEnabled": "true"}):
            with self.assertRaises(ValueError):
                validate_experience_settings({**settings, **updates}, self.contract)
        self.assertFalse(validate_experience_settings({}, self.contract))
        self.contract.model_type = "fastwam"
        with self.assertRaises(ValueError):
            validate_experience_settings(settings, self.contract)


class ExperienceRuntimeTests(unittest.TestCase):
    def setUp(self):
        baseline.RuntimeTests.setUp(self)
        with self.manager.lock:
            self.manager.workers["can1"] = self.manager.workers.pop("arm")
            self.manager.devices["can1"] = self.manager.devices.pop("arm")
            self.manager.devices["can1"]["id"] = "can1"
            self.manager.roles["can1"] = self.manager.roles.pop("arm")
            self.manager.confirmed_faults["can1"] = self.manager.confirmed_faults.pop("arm")

    checkpoint = baseline.RuntimeTests.checkpoint
    wait = baseline.RuntimeTests.wait
    load = baseline.RuntimeTests.load
    run_once = baseline.RuntimeTests.run_once

    def enable(self):
        self.settings.update(
            rlEnabled=True,
            record=True,
            rtcEnabled=False,
            datasetName="nero/rl_test",
            outputDir=str(self.root / "recordings"),
        )
        self.load()

    def test_saved_trial_requires_explicit_label_and_contains_actual_commands(self):
        self.heartbeat_stop.set()
        self.renew.join()
        self.enable()
        result = self.run_once()
        experience = result["experience"]
        self.assertEqual(experience["outcome"], "unlabeled")
        self.assertTrue(experience["quality"]["valid"], experience)
        self.assertTrue(experience["truncated"])
        path = Path(experience["dataset_root"])
        rows = [json.loads(line) for line in (path / "rl_provenance.jsonl").read_text().splitlines()]
        sent = [row for row in rows if row["command"] is not None]
        self.assertGreater(len(sent), 0)
        self.assertTrue(all(row["command"]["sent_at"] <= row["observed_at"] for row in sent))
        self.assertEqual([row["frame_index"] for row in rows], list(range(experience["frames"])))
        chunks = json.loads((path / "inference.json").read_text())["chunks"]
        completed = [chunk for chunk in chunks if chunk["execution"]["completed"]]
        self.assertGreater(len(completed), 0)
        for chunk in completed:
            observation = chunk["observation"]
            recorded = rows[observation["frame_index"]]
            self.assertEqual(observation["observed_at"], recorded["observed_at"])
            self.assertEqual(observation["camera_timestamps"], recorded["camera_timestamps"])
            self.assertEqual(observation["feedback_timestamps"], recorded["feedback_timestamps"])
            np.testing.assert_allclose(chunk["predicted_actions"], np.asarray(chunk["plan"]["points"])[1:])
            execution = chunk["execution"]
            self.assertTrue(execution["commands"])
            self.assertEqual(execution["first_command_id"], execution["commands"][0]["id"])
            self.assertEqual(execution["last_command_id"], execution["commands"][-1]["id"])
            self.assertTrue(
                all(command["chunk_id"] == chunk["chunk_id"] for command in execution["commands"])
            )
        self.assertIsNone(self.runtime.active_chunk_id)
        self.runtime.label_experience("success", experience["episode_id"], self.runtime.revision)
        self.assertEqual(self.runtime.status()["experience"]["outcome"], "success")

    def test_label_api_rejects_running_wrong_episode_and_stale_revision(self):
        self.enable()
        self.runtime.start("continuous", self.settings, self.runtime.revision)
        self.wait(lambda: self.runtime.experience is not None)
        identity = self.runtime.status()["experience"]["episode_id"]
        client = create_platform_app(devices=self.manager, runtime=self.runtime, candidates=[]).test_client()

        def label(episode_id, revision):
            return client.post(
                "/api/inference/label",
                json={"outcome": "failure", "episode_id": episode_id, "revision": revision},
                headers={"X-Platform-Request": "1"},
            )

        self.assertEqual(label(identity, self.runtime.revision).status_code, 409)
        self.wait(lambda: self.runtime.chunks > 0)
        self.runtime.stop()
        self.wait(lambda: not self.runtime.thread.is_alive())
        self.assertEqual(label("wrong", self.runtime.revision).status_code, 409)
        self.assertEqual(label(identity, "stale").status_code, 409)
        self.assertEqual(label(identity, self.runtime.revision).status_code, 200)
        self.assertEqual(label(identity, self.runtime.revision).status_code, 409)

    def test_rl_without_save_sends_no_motor_commands(self):
        self.load()
        with self.assertRaises(ValueError):
            self.runtime.start("single", {**self.settings, "rlEnabled": True}, self.runtime.revision)
        self.assertEqual(self.readers["arm"].commands, [])

    def test_normal_recording_does_not_create_rl_sidecar(self):
        self.load()
        self.settings.update(record=True, datasetName="nero/plain", outputDir=str(self.root / "recordings"))
        result = self.run_once()
        self.assertIsNone(result["experience"])
        self.assertFalse((Path(result["record_path"]) / "rl_episode.json").exists())

    def test_rl_rejects_left_follower_even_with_matching_single_arm_dimensions(self):
        self.enable()
        self.manager.assign("can1", "left_follower", self.manager.revision)
        self.manager.confirm(self.manager.revision, True)
        with self.assertRaisesRegex(ValueError, "右从臂"):
            self.runtime.start("single", self.settings, self.runtime.revision)
        self.assertEqual(self.readers["arm"].commands, [])

    def test_unlabeled_saved_trial_cannot_be_replaced_by_next_rl_trial(self):
        self.enable()
        result = self.run_once()
        identity = result["experience"]["episode_id"]
        self.runtime.task_start = {"robot": "nero", "right": {"joint_radians": [0.] * 7, "gripper_m": .02}}
        self.run_once("home")
        self.assertEqual(self.runtime.status()["experience"]["episode_id"], identity)
        with self.assertRaisesRegex(ValueError, "上一集"):
            self.runtime.start("single", self.settings, self.runtime.revision)
        self.assertEqual(self.runtime.status()["experience"]["episode_id"], identity)
        self.runtime.label_experience("failure", identity, self.runtime.revision)
        result = self.run_once()
        self.assertNotEqual(result["experience"]["episode_id"], identity)

    def _slow_hold_trial(self):
        self.heartbeat_stop.set()
        self.renew.join()
        self.enable()
        reader = self.readers["arm"]
        control = reader.control
        events = []

        def slow_hold(operation, value, check):
            if operation == "hold":
                self.assertTrue(self.runtime.recorder.stop.is_set())
                events.append("hold")
                time.sleep(0.65)
            return control(operation, value, check)

        reader.control = slow_hold
        result = self.run_once()
        self.assertEqual(result["job"]["phase"], "done", result)
        self.assertTrue(events)
        self.assertTrue(result["experience"]["quality"]["valid"], result)
        self.assertEqual(result["experience"]["outcome"], "unlabeled")
        self.assertTrue(result["experience"]["truncated"])

    def test_slow_hold_does_not_turn_a_normal_server_deadline_into_bad_experience(self):
        self._slow_hold_trial()

    def test_main_thread_deadline_also_stops_sampling_before_slow_hold(self):
        with patch.object(SingleInferenceJob, "start_monitor", return_value=None):
            self._slow_hold_trial()


if __name__ == "__main__":
    unittest.main()
