"""Record with the same LeRobotDataset writer used by the collection platform."""

from __future__ import annotations

import copy
import json
import re
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from .experience import Experience

DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "outputs" / "inference"


def output_path(settings: dict) -> tuple[str, Path]:
    name = settings.get("datasetName", "").strip() or "nero/inference"
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", name):
        raise ValueError("数据集名称请填写 owner/name，只使用字母、数字、下划线或连字符")
    root = Path(settings.get("outputDir", "").strip() or DEFAULT_ROOT).expanduser().resolve()
    return name, root.joinpath(name, datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8])


class Recording:
    def __init__(self, settings: dict, contract: object, capture: object, command: object) -> None:
        from lerobot.datasets import LeRobotDataset

        self.repo, self.path = output_path(settings)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.contract, self.capture, self.command = contract, capture, command
        first = capture()
        features = {
            "observation.state": {"dtype": "float32", "shape": (contract.dim,), "names": contract.names},
            "action": {"dtype": "float32", "shape": (contract.dim,), "names": contract.names},
            "action.commanded": {"dtype": "float32", "shape": (1,), "names": ["command_sent"]},
            "observation.elapsed": {"dtype": "float32", "shape": (1,), "names": ["seconds"]},
        }
        if settings.get("interventionEnabled"):
            features.update({
                "action.intervention": {"dtype": "float32", "shape": (1,), "names": ["human_command"]},
                "control.source": {"dtype": "int64", "shape": (1,), "names": ["policy_0_human_1_transition_2"]},
                "control.segment_id": {"dtype": "int64", "shape": (1,), "names": ["segment"]},
            })
        self.interventions = bool(settings.get("interventionEnabled"))
        for key, image in first["images"].items():
            features[key] = {"dtype": "video", "shape": image.shape, "names": ["height", "width", "channels"]}
        self.dataset = LeRobotDataset.create(
            repo_id=self.repo,
            root=self.path,
            fps=30,
            features=features,
            robot_type=f"{contract.config['robot']}_{contract.config['arms']}_{contract.config['space']}",
            use_videos=True,
            image_writer_threads=4,
            concatenate_videos=False,
        )
        self.task = settings["task"]
        self.stop = threading.Event()
        self.error = None
        self.frames = 0
        self.started = time.monotonic()
        self.observation_lock = threading.Lock()
        self.latest_observation: dict | None = None
        self.experience = (
            Experience(self.path, contract, self.task, {
                **settings.get("_rl_context", {}),
                **({"initial_control": first["control"]} if self.interventions else {}),
            })
            if settings.get("rlEnabled")
            else None
        )
        self.thread = threading.Thread(target=self._run, daemon=True, name="inference-recorder")
        self.manifest = {
            "checkpoint": str(contract.path),
            "config": contract.config,
            "action_chunk": dict(getattr(contract, "action_chunk", {})),
            "camera_sources": copy.deepcopy(first.get("camera_sources", {})),
            "task": self.task,
            "fps": 30,
            "status": "recording",
            "chunks": [],
            "action": "实际发送的关节/EEF目标；action.commanded=0 表示尚未发送或暂停保持",
        }
        self._manifest()
        self.thread.start()

    def _manifest(self) -> None:
        tmp = self.path / "inference.json.tmp"
        tmp.write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2))
        tmp.replace(self.path / "inference.json")

    def chunk(self, actions: np.ndarray, elapsed_ms: float) -> None:
        self.manifest["chunks"].append(
            {
                "at": time.monotonic() - self.started,
                "inference_ms": elapsed_ms,
                "predicted_actions": actions.tolist(),
            }
        )
        self._manifest()

    def policy_observation(self, check: Callable[[], None]) -> dict:
        """Use an actually recorded observation as the policy input, without guessing timestamps."""
        deadline = time.monotonic() + 1
        while True:
            check()
            if self.error:
                raise ValueError(f"录制异常：{self.error}")
            with self.observation_lock:
                observation = self.latest_observation
            if observation is not None and time.monotonic() - observation["captured"] < 0.5:
                return copy.deepcopy(observation)
            if self.stop.is_set() or time.monotonic() >= deadline:
                raise ValueError("没有可用于策略输入的已保存新观测")
            self.stop.wait(0.005)

    def begin_policy_chunk(
        self,
        actions: np.ndarray,
        elapsed_ms: float,
        observation: dict,
        points: np.ndarray,
        durations: np.ndarray,
        clamped: bool,
    ) -> int:
        chunk_id = len(self.manifest["chunks"]) + 1
        planned_at = time.monotonic()
        self.manifest["chunks"].append(
            {
                "at": planned_at - self.started,
                "planned_at": planned_at,
                "inference_ms": elapsed_ms,
                "predicted_actions": actions.tolist(),
                "execution_steps": len(durations),
                "full_prediction_execution": len(durations) == len(actions),
                "schema_version": 1,
                "chunk_id": chunk_id,
                "observation": {
                    "frame_index": observation["recorded_frame_index"],
                    "observed_at": observation["captured"],
                    "camera_timestamps": dict(observation["camera_timestamps"]),
                    "camera_sources": copy.deepcopy(observation.get("camera_sources", {})),
                    "feedback_timestamps": dict(observation["feedback_timestamps"]),
                    "state": observation["state"].tolist(),
                },
                "plan": {
                    "points": points.reshape(len(points), -1).tolist(),
                    "durations": durations.tolist(),
                    "action_domain": "velocity_limited_interpolation",
                    "clamped": bool(clamped),
                },
                "execution": {
                    "started_at": None,
                    "ended_at": None,
                    "completed": False,
                    "first_command_id": None,
                    "last_command_id": None,
                    "commands": [],
                },
            }
        )
        self._manifest()
        return chunk_id

    def finish_policy_chunk(
        self,
        chunk_id: int,
        started_at: float,
        completed: bool,
        commands: list[dict],
    ) -> None:
        chunk = self.manifest["chunks"][chunk_id - 1]
        if chunk.get("chunk_id") != chunk_id:
            raise ValueError("策略动作段编号不一致")
        chunk["execution"] = {
            "started_at": started_at,
            "ended_at": time.monotonic(),
            "completed": bool(completed),
            "first_command_id": commands[0]["id"] if commands else None,
            "last_command_id": commands[-1]["id"] if commands else None,
            "commands": copy.deepcopy(commands),
        }
        self._manifest()

    def _run(self) -> None:
        due = time.monotonic()
        try:
            while not self.stop.is_set():
                now = time.monotonic()
                if now - due > 0.5:
                    raise ValueError("录制写入超过 0.5 秒未跟上，已停止执行")
                obs = self.capture()
                if self.experience:
                    sent = obs.get("command_snapshot")
                    action = None if sent is None else np.asarray(sent["action"], dtype=np.float32)
                    commanded = sent is not None and sent["source"] in ("policy", "human")
                else:
                    action, commanded = self.command()
                actual = obs["state"].copy() if action is None else action.copy()
                frame = {
                    "observation.state": obs["state"].copy(),
                    "action": actual,
                    "action.commanded": np.asarray([float(commanded)], dtype=np.float32),
                    "observation.elapsed": np.asarray([now - self.started], dtype=np.float32),
                    "task": self.task,
                    **{key: image.copy() for key, image in obs["images"].items()},
                }
                if self.interventions:
                    control = obs["control"]
                    frame.update({
                        "action.intervention": np.asarray([float(sent is not None and sent["source"] == "human")], dtype=np.float32),
                        "control.source": np.asarray([{"policy": 0, "human": 1, "transition": 2}[control["source"]]], dtype=np.int64),
                        "control.segment_id": np.asarray([control["id"]], dtype=np.int64),
                    })
                self.dataset.add_frame(frame)
                if self.experience:
                    self.experience.frame(self.frames, obs, actual)
                with self.observation_lock:
                    self.latest_observation = {**obs, "recorded_frame_index": self.frames}
                self.frames += 1
                due += 1 / 30
                self.stop.wait(max(0, due - time.monotonic()))
        except Exception as exc:
            self.error = str(exc)

    def finish(self, status: str, message: str) -> None:
        self.stop.set()
        self.thread.join(5)
        if self.thread.is_alive():
            if self.experience:
                self.experience.invalidate("录制线程未能完成保存")
            raise ValueError(f"录制线程未退出，原始数据保留在 {self.path}")
        errors = []
        try:
            if self.frames:
                self.dataset.save_episode()
        except Exception as exc:
            errors.append(str(exc))
        finally:
            try:
                self.dataset.finalize()
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            self.manifest.update(status="save_error", message="；".join(errors), frames=self.frames)
            self._manifest()
            if self.experience:
                self.experience.finish("error", message, self.frames, "；".join(errors))
            raise ValueError("；".join(errors))
        self.manifest.update(status=status, message=message, frames=self.frames, recording_error=self.error)
        self._manifest()
        if self.experience:
            self.experience.finish(status, message, self.frames, self.error)
