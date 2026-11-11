"""Explicit task labels and timestamped provenance for one recorded RL episode."""

from __future__ import annotations

import copy
import json
import math
import threading
import time
from pathlib import Path
from uuid import uuid4

import numpy as np


def validate_experience_settings(settings: dict, contract: object) -> bool:
    enabled = settings.get("rlEnabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("RL 经验采集开关无效")
    if not enabled:
        return False
    if settings.get("record") is not True:
        raise ValueError("RL 经验采集必须开启保存本次运行")
    if contract.model_type != "pi05" or contract.config != {
        "robot": "nero",
        "arms": "single",
        "space": "joint",
    }:
        raise ValueError("RL 经验采集首版仅支持 NERO 单臂关节空间 π0.5")
    if settings.get("rtcEnabled"):
        raise ValueError("RL 经验采集首版请关闭 RTC")
    return True


class Experience:
    """Sidecar ownership stays with the recorder; labeling never sends robot commands."""

    def __init__(self, path: Path, contract: object, task: str, context: dict) -> None:
        expected = {"arm_channels": ["can1"], "arm_roles": {"can1": "right_follower"}}
        if {key: context.get(key) for key in expected} != expected or set(context) - {*expected, "leader_channel", "initial_control", "master_sync"}:
            raise ValueError("RL 经验采集需要确认右从臂 can1 的实际设备映射")
        self.interventions = "leader_channel" in context
        if self.interventions and context["leader_channel"] != "can3":
            raise ValueError("人工干预采集仅支持右主臂 can3")
        self.path = path
        self.lock = threading.RLock()
        self.provenance = (path / "rl_provenance.jsonl").open("w", buffering=1)
        self.last_observed_at = -math.inf
        self.command_seen = False
        self.commands: list[dict] = []
        self.data = {
            "schema_version": 2 if self.interventions else 1,
            "episode_id": uuid4().hex,
            "episode_index": 0,
            "checkpoint": str(contract.path),
            "config": dict(contract.config),
            "action_chunk": dict(getattr(contract, "action_chunk", {})),
            "task": task,
            "outcome": "unlabeled",
            "assisted": False,
            "source": "policy",
            "quality": {"valid": False, "error": "recording"},
            "terminated": False,
            "truncated": False,
            "end_reason": "recording",
            "frames": 0,
            "fps": 30,
            "dataset_root": str(path),
            "action_names": list(contract.names),
            "camera_keys": list(contract.cameras),
            "arm_channels": list(context["arm_channels"]),
            "arm_roles": dict(context["arm_roles"]),
            "provenance_file": "rl_provenance.jsonl",
            "clock": "monotonic_seconds",
            "started_at_epoch": time.time(),
            "status": "recording",
        }
        if self.interventions:
            initial = context.get("initial_control")
            if not isinstance(initial, dict) or initial.get("id") != 0 or initial.get("source") != "policy":
                raise ValueError("人工干预采集缺少初始控制分段")
            self.data.update(leader_channel="can3", control_segments=[copy.deepcopy(initial)], intervention_count=0,
                             human_frames=0, policy_frames=0, transition_frames=0,
                             command_file="rl_commands.jsonl", master_sync_enabled=bool(context.get("master_sync", False)))
        self._write()

    def transition(self, event: dict) -> None:
        with self.lock:
            if not self.interventions or event["source"] not in ("policy", "human", "transition"):
                raise ValueError("人工干预分段信息无效")
            segments = self.data["control_segments"]
            if segments and (event["id"] <= segments[-1]["id"] or event["at"] <= segments[-1]["at"]):
                raise ValueError("人工干预分段编号和时间必须递增")
            segments.append(copy.deepcopy(event))
            if event["source"] == "human":
                self.data["assisted"] = True
                self.data["intervention_count"] += 1
            self._write()

    def command(self, command: dict) -> None:
        """Retain every sent command without synchronous per-command disk writes."""
        with self.lock:
            if not self.interventions:
                return
            if len(self.commands) >= 100000:
                raise ValueError("人工干预命令记录已达到单集上限，请结束本集")
            if self.commands and command["id"] <= self.commands[-1]["id"]:
                raise ValueError("实际控制命令编号必须递增")
            self.commands.append(copy.deepcopy(command))

    def _write(self) -> None:
        target = self.path / "rl_episode.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        temporary.replace(target)

    def snapshot(self) -> dict:
        with self.lock:
            return copy.deepcopy(self.data)

    def frame(self, frame_index: int, observation: dict, action: np.ndarray) -> None:
        with self.lock:
            if frame_index != self.data["frames"]:
                raise ValueError("RL 帧编号必须从零连续递增")
            if action.shape != (len(self.data["action_names"]),) or not np.isfinite(action).all():
                raise ValueError("RL 实际动作维数或数值无效")
            observed_at = float(observation["captured"])
            if not math.isfinite(observed_at) or observed_at <= self.last_observed_at:
                raise ValueError("RL 观测时间必须严格递增")
            cameras = observation["camera_timestamps"]
            feedback = observation["feedback_timestamps"]
            if set(cameras) != set(self.data["camera_keys"]) or not feedback:
                raise ValueError("RL 观测缺少采集时间")
            if any(
                not math.isfinite(float(stamp)) or not -0.01 <= observed_at - stamp <= 0.5
                for stamp in [*cameras.values(), *feedback.values()]
            ):
                raise ValueError("RL 图像或关节反馈时间无效")
            command = observation.get("command_snapshot")
            if command is not None:
                allowed = ("policy", "hold", "human") if self.interventions else ("policy", "hold")
                if command["source"] not in allowed or not 0 <= command["sent_at"] <= observed_at:
                    raise ValueError("RL 命令来源或发送时间无效")
                if not np.array_equal(np.asarray(command["action"], dtype=np.float32), action):
                    raise ValueError("RL 已发送命令与录制动作不一致")
                self.command_seen |= command["source"] in ("policy", "human")
            row = {
                "frame_index": frame_index,
                "observed_at": observed_at,
                "camera_timestamps": cameras,
                "feedback_timestamps": feedback,
                "command": command,
            }
            if self.interventions:
                control = observation.get("control")
                if not isinstance(control, dict) or control.get("source") not in ("policy", "human", "transition"):
                    raise ValueError("人工干预帧缺少控制权与分段标记")
                if type(control.get("id")) is not int or control["id"] < 0 or control["at"] > observed_at:
                    raise ValueError("人工干预帧分段标记无效")
                row["control"] = copy.deepcopy(control)
                if command and command["source"] == "human" and control["source"] == "human":
                    self.data["human_frames"] += 1
                    self.data["assisted"] = True
                elif command and command["source"] == "policy" and control["source"] == "policy":
                    self.data["policy_frames"] += 1
                else:
                    self.data["transition_frames"] += 1
            self.provenance.write(json.dumps(row, allow_nan=False) + "\n")
            self.last_observed_at = observed_at
            self.data["frames"] = frame_index + 1

    def finish(self, phase: str, reason: str, frames: int, error: str | None) -> None:
        with self.lock:
            self.provenance.close()
            if self.interventions:
                with (self.path / self.data["command_file"]).open("w") as stream:
                    for command in self.commands:
                        stream.write(json.dumps(command, allow_nan=False) + "\n")
                self.data["command_count"] = len(self.commands)
            if phase == "error" and error is None:
                error = reason
            if frames <= 0:
                error = error or "本集没有录制帧"
            if not self.command_seen:
                error = error or "本集没有实际发送的策略或人工命令"
            self.data.update(
                status="saved" if error is None else "invalid",
                quality={"valid": error is None, "error": error},
                frames=frames,
                end_reason=reason,
                terminated=False,
                truncated=True,
                finished_at_epoch=time.time(),
            )
            self._write()

    def invalidate(self, error: str) -> None:
        with self.lock:
            self.data.update(
                status="invalid",
                quality={"valid": False, "error": error},
                terminated=False,
                truncated=True,
                end_reason=error,
            )
            self._write()

    def label(self, outcome: str, episode_id: str) -> None:
        with self.lock:
            if episode_id != self.data["episode_id"]:
                raise ValueError("RL 本集编号已变化，请刷新后重试")
            if outcome not in ("success", "failure"):
                raise ValueError("RL 本集结果必须为成功或失败")
            if self.data["status"] != "saved" or not self.data["quality"]["valid"]:
                raise ValueError("RL 数据未完整保存或质量无效，不能标注")
            if self.data["outcome"] != "unlabeled":
                raise ValueError("RL 本集已有结果，不允许覆盖标签")
            self.data.update(
                outcome=outcome,
                terminated=True,
                truncated=False,
                labeled_at_epoch=time.time(),
                labeled_by="human",
            )
            self._write()
