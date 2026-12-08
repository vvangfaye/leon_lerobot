"""Load and run LingBot using its pinned LeRobot runtime, without accessing devices."""

from __future__ import annotations

import contextlib
import json
import sys
import time
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

import draccus
import numpy as np
import torch
from torchvision.transforms.functional import resize

from lerobot.inference import ObservationSnapshot, PolicyRunner
from lerobot.remote_inference import ServerConfig, deployment


def load(checkpoint: Path, server_config: Path) -> PolicyRunner:
    from serve_lingbot import select_policy

    if not torch.cuda.is_available():
        raise RuntimeError("LingBot-VLA 2.0 需要本机 CUDA")
    torch.set_num_threads(4)
    raw = json.loads((checkpoint / "config.json").read_text())
    server = json.loads(server_config.read_text())
    server["model"]["repo_or_path"] = str(checkpoint)
    server["execution"]["n_action_steps"] = raw["chunk_size"]
    server["action_feature"]["names"] = raw["action_feature_names"]
    for feature in server["features"]:
        if feature["name"] == "observation.state":
            feature["names"] = raw["action_feature_names"]
    deployment.get_policy_class = select_policy
    runner, identity = deployment.load_deployment(draccus.decode(ServerConfig, server))
    print(f"LingBot ready on CUDA, artifact {identity}", flush=True)
    return runner


def observation(runner: PolicyRunner, request: dict) -> ObservationSnapshot:
    state = np.asarray(request["state"], dtype=np.float32)
    images = request["images"]
    expected = {feature.name: feature for feature in runner.capabilities.features if feature.kind == "rgb"}
    if images.keys() != expected.keys():
        raise ValueError("LingBot 需要头部、左腕和右腕图像")
    features = {"observation.state": state}
    for key, feature in expected.items():
        frame = images[key]
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3:
            raise ValueError(f"无效的 RGB 图像 {key}")
        if frame.shape != feature.shape:
            image = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1)
            image = resize(image, list(feature.shape[:2]), antialias=True)
            frame = image.permute(1, 2, 0).contiguous().numpy()
        features[key] = frame
    return ObservationSnapshot(features, time.monotonic(), request["task"])


def serve(pipe: Connection, checkpoint: Path, server_config: Path) -> None:
    try:
        runner = load(checkpoint, server_config)
        pipe.send({"ok": True, "device": "cuda"})
        horizon = runner.capabilities.prediction_steps
        while True:
            request = pipe.recv()
            operation = request["op"]
            if operation == "close":
                break
            if operation == "reset":
                runner.reset(full=True)
                pipe.send({"ok": True})
                continue
            if operation != "predict" or request.get("rtc"):
                raise ValueError("LingBot 在此界面使用同步动作段预测")
            steps = request.get("prediction_steps", horizon)
            if type(steps) is not int or not 1 <= steps <= horizon:
                raise ValueError("LingBot 的预测步数超出 checkpoint 范围")
            started = time.monotonic()
            actions = runner.predict(observation(runner, request)).canonical_actions.numpy()
            if actions.shape != (horizon, 8) or not np.isfinite(actions).all():
                raise ValueError("LingBot 返回了无效的关节动作")
            pipe.send({
                "ok": True, "actions": actions[:steps],
                "inference_ms": round(1000 * (time.monotonic() - started)),
            })
    except EOFError:
        pass
    except Exception as error:
        traceback.print_exc()
        with contextlib.suppress(BrokenPipeError, OSError):
            pipe.send({"ok": False, "error": f"{type(error).__name__}: {error}"})
    finally:
        pipe.close()


if __name__ == "__main__":
    serve(Connection(int(sys.argv[1])), Path(sys.argv[2]), Path(sys.argv[3]))
