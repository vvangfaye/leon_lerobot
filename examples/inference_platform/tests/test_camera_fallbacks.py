"""Static images fill only explicitly configured, unassigned camera inputs."""

import hashlib
import json
import unittest

import numpy as np
import test_inference as baseline
from inference_platform.contracts import Contract
from PIL import Image


class CameraFallbackTests(unittest.TestCase):
    setUp = baseline.RuntimeTests.setUp
    checkpoint = baseline.RuntimeTests.checkpoint
    wait = baseline.RuntimeTests.wait
    load = baseline.RuntimeTests.load

    def configure_left(self) -> None:
        path = self.root / "checkpoint"
        self.fixed = np.full((32, 48, 3), [201, 51, 12], dtype=np.uint8)
        image = path / "left.png"
        Image.fromarray(self.fixed).save(image)
        config = json.loads((path / "config.json").read_text())
        config["input_features"]["observation.images.left"] = {"type": "VISUAL", "shape": [3, 32, 48]}
        config["camera_fallbacks"] = {
            "left": {
                "image": image.name,
                "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                "source": {"kind": "training_dataset", "split": "train", "dataset": "/training", "episode": 0, "frame": 0},
            },
        }
        (path / "config.json").write_text(json.dumps(config))

    def test_fixed_left_and_live_head_are_captured_with_distinct_provenance(self):
        self.configure_left()
        self.load()
        self.runtime.arms, self.runtime.cameras = self.runtime.contract.bind(self.manager.status())
        first = self.runtime._capture()
        self.readers["cam"].rgb[:] = 45
        second = self.runtime._capture()
        left, head = "observation.images.left", "observation.images.head"
        for observation in (first, second):
            np.testing.assert_array_equal(observation["images"][left], self.fixed)
            self.assertIsNone(observation["camera_timestamps"][left])
            self.assertEqual(observation["camera_sources"][left]["kind"], "fixed_training_frame")
            self.assertEqual(observation["camera_sources"][head]["kind"], "live")
            self.assertIsNotNone(observation["camera_timestamps"][head])
        np.testing.assert_array_equal(second["images"][head], self.readers["cam"].rgb)
        self.assertEqual(self.readers["arm"].commands, [])
        self.assertEqual(self.runtime.status()["camera_fallbacks"][left]["source"]["split"], "train")

    def test_missing_unconfigured_camera_is_still_rejected(self):
        self.configure_left()
        contract = Contract(self.settings["path"], self.settings)
        status = self.manager.status()
        status["devices"] = [d for d in status["devices"] if d["id"] != "cam"]
        with self.assertRaisesRegex(ValueError, "缺少.*head"):
            contract.bind(status)

    def test_real_left_camera_overrides_the_fixed_input(self):
        self.configure_left()
        self.load()
        self.manager.assign("cam", "left", self.manager.revision)
        self.manager.confirm(self.manager.revision, True)
        # Supply the head role in the binding snapshot without opening another device.
        status = self.manager.status()
        status["devices"].append({"kind": "camera", "id": "head_camera", "role": "head"})
        arms, cameras = self.runtime.contract.bind(status)
        self.assertEqual(cameras["observation.images.left"], "cam")
        real = np.full_like(self.fixed, 19)
        images = {"observation.images.left": real}
        self.assertEqual(self.runtime.contract.camera_fallbacks.fill(images), {})
        self.assertIs(images["observation.images.left"], real)
        self.runtime.arms = arms
        self.runtime.cameras = {"observation.images.left": "cam"}
        self.manager.workers["cam"].stop.set()
        with self.assertRaisesRegex(ValueError, "无新反馈"):
            self.runtime._capture()

    def test_modified_fixed_image_fails_validation(self):
        self.configure_left()
        Image.fromarray(np.zeros_like(self.fixed)).save(self.root / "checkpoint/left.png")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            Contract(self.settings["path"], self.settings)

    def test_unconfigured_checkpoint_keeps_all_cameras_required(self):
        self.configure_left()
        path = self.root / "checkpoint/config.json"
        config = json.loads(path.read_text())
        config.pop("camera_fallbacks")
        path.write_text(json.dumps(config))
        contract = Contract(self.settings["path"], self.settings)
        with self.assertRaisesRegex(ValueError, "缺少.*left"):
            contract.bind(self.manager.status())


if __name__ == "__main__":
    unittest.main()
