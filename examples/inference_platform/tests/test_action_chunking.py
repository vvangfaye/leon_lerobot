"""Shorter inference horizons and prefix playback, without real hardware."""

import copy
import unittest

import numpy as np
import test_inference as baseline
from inference_platform.contracts import action_chunk_settings


class ChunkSettingsTests(unittest.TestCase):
    def test_runtime_overrides_leave_training_contract_unchanged(self):
        raw = {"type": "pi05", "chunk_size": 50, "n_action_steps": 50}
        before = copy.deepcopy(raw)
        result = action_chunk_settings(raw, {"predictionSteps": 32, "executionSteps": 16})
        self.assertEqual(result, {
            "trained_prediction_steps": 50, "trained_execution_steps": 50,
            "prediction_steps": 32, "execution_steps": 16,
        })
        self.assertEqual(raw, before)
        self.assertEqual(action_chunk_settings(raw, {"executionSteps": 16})["prediction_steps"], 50)

    def test_invalid_lengths_fail_before_loading_or_motion(self):
        raw = {"type": "pi05", "chunk_size": 50, "n_action_steps": 50}
        for options in (
            {"predictionSteps": 51}, {"predictionSteps": -1}, {"predictionSteps": 3.5},
            {"predictionSteps": True}, {"executionSteps": "16"}, {"executionSteps": -1},
            {"predictionSteps": 16, "executionSteps": 32},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                action_chunk_settings(raw, options)

    def test_rtc_and_fastwam_preserve_existing_scheduling(self):
        for raw, options in (
            ({"type": "pi05", "chunk_size": 50, "n_action_steps": 50}, {"rtcEnabled": True}),
            ({"type": "fastwam", "action_horizon": 50, "n_action_steps": 50}, {}),
        ):
            result = action_chunk_settings(raw, {"predictionSteps": 32, "executionSteps": 16, **options})
            self.assertEqual((result["prediction_steps"], result["execution_steps"]), (50, 50))


class PrefixPlaybackTests(unittest.TestCase):
    setUp = baseline.RuntimeTests.setUp
    checkpoint = baseline.RuntimeTests.checkpoint
    wait = baseline.RuntimeTests.wait
    load = baseline.RuntimeTests.load
    run_once = baseline.RuntimeTests.run_once

    def test_discards_tail_and_replans_from_updated_observation(self):
        self.settings.update(predictionSteps=3, executionSteps=2)
        self.load()
        captured_states = []
        original = self.runtime.policy.call

        def predict(request, check):
            result = original(request, check)
            if request["op"] == "predict":
                self.assertEqual(request["prediction_steps"], 3)
                captured_states.append(request["state"].copy())
                result["actions"][:, 0] += np.array([0.002, 0.004, 1.0])
            return result

        self.runtime.policy.call = predict
        result = self.run_once()
        self.assertEqual(result["job"]["phase"], "done", result)
        self.assertGreaterEqual(result["chunks"], 2)
        self.assertGreater(captured_states[1][0], captured_states[0][0])
        self.assertLess(self.readers["arm"].q[0], 0.2)
        self.assertEqual(result["action_chunk"]["execution_steps"], 2)

    def test_changing_lengths_requires_reload_before_any_motion(self):
        self.load()
        self.settings["executionSteps"] = 2
        with self.assertRaisesRegex(ValueError, "步数.*重新加载"):
            self.runtime.start("single", self.settings, self.runtime.revision)
        self.assertEqual(self.readers["arm"].commands, [])
