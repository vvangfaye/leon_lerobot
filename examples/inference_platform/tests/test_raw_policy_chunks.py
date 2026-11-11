"""Real recorder / simulated runtime to the CPU raw-plan training consumer."""

import json
import unittest
from pathlib import Path

import numpy as np
import test_experience as experience_tests

from examples.pi05_recap.action_chunks import reconstruct_action_chunks


class RawPolicyChunkRuntimeTests(unittest.TestCase):
    # Reuse the exact owner-thread simulated devices, without collecting all of
    # the parent test class a second time or importing any real SDK backend.
    setUp = experience_tests.ExperienceRuntimeTests.setUp
    checkpoint = experience_tests.ExperienceRuntimeTests.checkpoint
    wait = experience_tests.ExperienceRuntimeTests.wait
    load = experience_tests.ExperienceRuntimeTests.load
    run_once = experience_tests.ExperienceRuntimeTests.run_once
    enable = experience_tests.ExperienceRuntimeTests.enable

    def test_prefix_playback_saves_raw_tail_but_excludes_it_from_full_actor_training(self):
        self.enable()
        self.settings["executionSteps"] = 2
        self.load()
        status = self.run_once()
        episode = status["experience"]
        self.assertTrue(episode["quality"]["valid"], episode)
        root = Path(episode["dataset_root"])
        manifest = json.loads((root / "inference.json").read_text())
        self.assertEqual(manifest["action_chunk"]["execution_steps"], 2)
        self.assertEqual(json.loads((root / "rl_episode.json").read_text())["action_chunk"], manifest["action_chunk"])
        for chunk in manifest["chunks"]:
            self.assertEqual(len(chunk["predicted_actions"]), 3)
            self.assertEqual(len(chunk["plan"]["durations"]), 2)
            self.assertFalse(chunk["full_prediction_execution"])
        self.runtime.label_experience("success", episode["episode_id"], self.runtime.revision)
        result = reconstruct_action_chunks(root, chunk_size=3)
        self.assertEqual(result["summary"]["strict_supervision_chunks"], 0)
        self.assertTrue(all(any("intentionally not executed" in reason for reason in c["rejection_reasons"]) for c in result["chunks"]))

    def test_saved_runtime_plans_match_training_consumer_without_estimated_inputs(self):
        # Warm the writer import before the intentionally short server deadline.
        from lerobot.datasets import LeRobotDataset

        self.assertIsNotNone(LeRobotDataset)
        self.heartbeat_stop.set()
        self.renew.join()
        self.enable()
        original_call = self.runtime.policy.call

        def predict(request, check):
            result = original_call(request, check)
            if request["op"] == "predict" and self.runtime.policy.predicts >= 2:
                # First macro completes in 100 ms. The next requires 1.2 s and
                # must be cut off by this one-second test's server deadline.
                result["actions"][:, 0] += np.arange(1, 4) * 0.1
            return result

        self.runtime.policy.call = predict
        status = self.run_once()
        episode = status["experience"]
        self.assertEqual(status["job"]["phase"], "done", status)
        self.assertTrue(episode["quality"]["valid"], episode)
        self.assertEqual(episode["outcome"], "unlabeled")
        root = Path(episode["dataset_root"])
        unlabeled = reconstruct_action_chunks(root, chunk_size=3)
        self.assertEqual(unlabeled["summary"]["strict_supervision_chunks"], 0)
        self.runtime.label_experience("success", episode["episode_id"], self.runtime.revision)
        result = reconstruct_action_chunks(root, chunk_size=3)
        accepted = [c for c in result["chunks"] if c["supervision_valid"]]
        self.assertGreaterEqual(len(accepted), 1, result)
        self.assertTrue(all(not c["observation_anchor"]["estimated"] for c in accepted))
        self.assertTrue(all(c["executed_mask"].all() for c in accepted))
        self.assertTrue(all(c["command_evidence"] == "complete_post_send_execution_log" for c in accepted))
        tail = result["chunks"][-1]
        self.assertFalse(tail["complete"], result)
        self.assertFalse(tail["supervision_valid"], result)
        self.assertLess(tail["executed_mask"].sum(), 3)
