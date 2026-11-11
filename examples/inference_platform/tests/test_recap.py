"""RECAP checkpoint compatibility without opening cameras or motor drivers."""

import json
import unittest

import test_inference as baseline
from inference_platform.contracts import Contract

from lerobot.utils.recap import (
    RecapPolicyMetadata,
    condition_recap_task,
    load_recap_metadata,
)


class RecapContractTests(unittest.TestCase):
    setUp = baseline.RuntimeTests.setUp
    checkpoint = baseline.RuntimeTests.checkpoint
    wait = baseline.RuntimeTests.wait

    def test_ordinary_checkpoint_task_is_unchanged(self):
        path = self.root / "checkpoint"
        metadata = load_recap_metadata(path)
        self.assertIsNone(metadata)
        self.assertEqual(condition_recap_task("Pack the body.", metadata), "Pack the body.")

    def test_saved_condition_is_used_consistently(self):
        path = self.root / "checkpoint"
        expected = RecapPolicyMetadata(base_checkpoint="/original/pi05")
        (path / "recap_policy.json").write_text(json.dumps(expected.to_dict()))
        metadata = Contract(str(path), self.settings).recap_metadata
        self.assertEqual(metadata, expected)
        task = condition_recap_task("Pack the body.", metadata)
        self.assertEqual(task, "Advantage: positive. Pack the body.")
        with self.assertRaises(ValueError):
            condition_recap_task(task, metadata)

    def test_rejects_unsupported_guidance_instead_of_mixing_final_actions(self):
        for scale in (0, 2, float("nan"), True):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                RecapPolicyMetadata(base_checkpoint="/original/pi05", guidance_scale=scale)

    def test_incomplete_or_unknown_metadata_is_rejected(self):
        expected = RecapPolicyMetadata(base_checkpoint="/original/pi05").to_dict()
        for key in expected:
            with self.subTest(key=key), self.assertRaises(ValueError):
                RecapPolicyMetadata.from_dict({k: v for k, v in expected.items() if k != key})

    def test_trained_rtc_checkpoint_cannot_be_mislabeled_recap(self):
        path = self.root / "checkpoint"
        config = json.loads((path / "config.json").read_text())
        config["rtc_training_max_delay"] = 10
        (path / "config.json").write_text(json.dumps(config))
        (path / "recap_policy.json").write_text(
            json.dumps(RecapPolicyMetadata(base_checkpoint="/original/pi05").to_dict())
        )
        with self.assertRaises(ValueError):
            Contract(str(path), self.settings)


if __name__ == "__main__":
    unittest.main()
