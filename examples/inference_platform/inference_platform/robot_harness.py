"""Bounded external-agent supervision of the existing single-owner policy runtime.

This module never imports a robot SDK. Agent replies select registered operations;
they cannot contain joint targets, Cartesian coordinates, code, or new task text.
"""

from __future__ import annotations

import copy
import json
import math
import threading
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import cv2
import numpy as np

from .code_policy import REQUIREMENTS, CodeProgram, retime

if TYPE_CHECKING:
    from .runtime import InferenceRuntime

ROOT = Path(__file__).resolve().parents[3]
TASK_CONFIG = ROOT / "examples/robot_harness/fascia_gun.json"
STAGES = ("locating", "grasping", "transporting", "placing", "verifying", "complete", "unknown")
FAILURES = ("none", "empty_grasp", "slip", "misaligned", "stuck", "occluded", "unknown")
ACTIONS = ("run_policy", "run_code", "observe", "retry_policy", "request_human", "finish")
FACTS = (
    "object_held",
    "object_supported",
    "in_target",
    "pose_acceptable",
    "gripper_released",
    "gripper_clear",
)


@dataclass(frozen=True)
class HarnessOptions:
    mode: str = "agent"
    chunks_per_step: int = 5
    max_policy_chunks: int = 150
    decision_timeout_s: float = 60.0
    success_confirmations: int = 2
    allow_policy_retry: bool = False
    max_retries: int = 1
    required_live_roles: tuple[str, ...] = ("head", "right")

    @classmethod
    def parse(cls, value: dict) -> HarnessOptions:
        if not isinstance(value, dict) or set(value) - {f.name for f in fields(cls)}:
            raise ValueError("Harness 配置包含未知字段")
        roles = value.get("required_live_roles", ("head", "right"))
        if not isinstance(roles, (list, tuple)) or any(not isinstance(role, str) for role in roles):
            raise ValueError("required_live_roles 必须为相机用途列表")
        options = cls(**{**value, "required_live_roles": tuple(roles)})
        if options.mode not in ("agent", "shadow"):
            raise ValueError("Harness mode 必须为 agent 或 shadow")
        for name, low, high in (
            ("chunks_per_step", 1, 10),
            ("max_policy_chunks", 1, 1000),
            ("success_confirmations", 2, 5),
            ("max_retries", 0, 3),
        ):
            number = getattr(options, name)
            if type(number) is not int or not low <= number <= high:
                raise ValueError(f"Harness {name} 必须为 {low}–{high} 的整数")
        timeout = options.decision_timeout_s
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 1 <= timeout <= 120:
            raise ValueError("Harness 决策超时需为 1–120 秒")
        if type(options.allow_policy_retry) is not bool:
            raise ValueError("allow_policy_retry 必须为布尔值")
        if (
            not options.required_live_roles
            or len(set(options.required_live_roles)) != len(options.required_live_roles)
            or any(role not in ("head", "left", "right") for role in options.required_live_roles)
        ):
            raise ValueError("需要明确且不重复的实时相机用途")
        return options


def validate_decision(value: dict) -> dict:
    if not isinstance(value, dict) or set(value) - {
        "run_id",
        "observation_id",
        "action",
        "chunks",
        "evaluation",
    }:
        raise ValueError("决策必须只包含 run_id、observation_id、action、chunks 和 evaluation")
    if any(not isinstance(value.get(key), str) or not value[key] for key in ("run_id", "observation_id")):
        raise ValueError("决策缺少运行和观测编号")
    if value.get("action") not in ACTIONS:
        raise ValueError(f"action 必须为 {ACTIONS}")
    chunks = value.get("chunks", 1)
    if type(chunks) is not int or not 1 <= chunks <= 10:
        raise ValueError("chunks 必须为 1–10 的整数")
    evaluation = value.get("evaluation")
    expected = {*FACTS, "stage", "failure", "confidence", "reason"}
    if not isinstance(evaluation, dict) or set(evaluation) != expected:
        raise ValueError(f"evaluation 必须且只能包含 {sorted(expected)}")
    if evaluation["stage"] not in STAGES or evaluation["failure"] not in FAILURES:
        raise ValueError("未知阶段或失败类型")
    if any(type(evaluation[key]) is not bool for key in FACTS):
        raise ValueError("视觉事实必须为布尔值；不能用字符串或数字代替")
    confidence = evaluation["confidence"]
    if type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("confidence 必须为 0–1 的有限数")
    if not isinstance(evaluation["reason"], str) or not 1 <= len(evaluation["reason"]) <= 2000:
        raise ValueError("请提供 1–2000 字的可观察依据")
    return copy.deepcopy({**value, "chunks": chunks})


def decision_schema() -> dict:
    return {
        "actions": list(ACTIONS),
        "stages": list(STAGES),
        "failures": list(FAILURES),
        "evaluation_fields": [*FACTS, "stage", "failure", "confidence", "reason"],
        "success_requires": "Two or more fresh observations: supported in target, correct pose, released, clear, not held; confidence >= .85",
        "authority": "run_policy uses the loaded model; run_code uses the registered trajectory stage. The device owner applies its motion limits.",
    }


class HarnessSession:
    def __init__(
        self,
        options: HarnessOptions,
        run_id: str,
        task: str,
        camera_roles: dict,
        *,
        output_root: Path | None = None,
        program: CodeProgram | None = None,
    ) -> None:
        self.options, self.run_id, self.task = options, run_id, task
        self.program = program
        self.required = [key for key, role in camera_roles.items() if role in options.required_live_roles]
        if {camera_roles[key] for key in self.required} != set(options.required_live_roles):
            raise ValueError("已加载模型没有 Harness 要求的实时相机")
        self.path = (output_root or ROOT / "outputs/robot_harness/runs") / run_id
        self.lock = threading.RLock()
        self.pending: dict | None = None
        self.reply: dict | None = None
        self.observation: dict | None = None
        self.jpegs: dict[str, bytes] = {}
        self.phase, self.outcome = "starting", "unverified"
        self.reason = "等待运行"
        self.steps = self.retries = self.confirmations = 0
        self.policy_chunks = 0
        self.last_evaluation: dict | None = None
        self.history: list[dict] = []
        self.closed = False

    def _event(self, kind: str, **details: object) -> None:
        event = {
            "event": kind,
            "run_id": self.run_id,
            "wall_time": time.time(),
            "monotonic": time.monotonic(),
            **details,
        }
        with self.lock:
            self.path.mkdir(parents=True, exist_ok=True)
            with (self.path / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
            self.history.append(event)
            self.history = self.history[-20:]

    def snapshot(self) -> dict:
        with self.lock:
            return copy.deepcopy(
                {
                    "run_id": self.run_id,
                    "mode": self.options.mode,
                    "task": self.task,
                    "phase": self.phase,
                    "task_outcome": self.outcome,
                    "reason": self.reason,
                    "steps": self.steps,
                    "policy_chunks": self.policy_chunks,
                    "retries": self.retries,
                    "success_confirmations": self.confirmations,
                    "options": asdict(self.options),
                    "pending": self.pending,
                    "last_evaluation": self.last_evaluation,
                    "log_path": str(self.path),
                    "closed": self.closed,
                    "events": self.history[-5:],
                    "executor": "code" if self.program else "vla",
                    "program": self.program.describe() if self.program else None,
                    "next_stage": self._next_stage(),
                }
            )

    def frame(self, observation_id: str, camera: str) -> bytes:
        with self.lock:
            if (
                not self.pending
                or self.pending["observation_id"] != observation_id
                or camera not in self.jpegs
            ):
                raise ValueError("观测已变化，请重新获取当前观测")
            return self.jpegs[camera]

    def submit(self, value: dict) -> dict:
        decision = validate_decision(value)
        with self.lock:
            action = decision["action"]
            if self.program and (action in ("run_policy", "retry_policy") or decision["chunks"] != 1):
                raise ValueError("Code Policy 每次只接受一个 run_code 阶段或观察决策")
            if not self.program and action == "run_code":
                raise ValueError("当前运行使用的是 VLA 策略")
            if self.closed or not self.pending or self.reply is not None:
                raise ValueError("当前没有等待中的决策，或此观测已提交")
            if (
                decision["run_id"] != self.run_id
                or decision["observation_id"] != self.pending["observation_id"]
            ):
                raise ValueError("拒绝其他运行或旧观测的决策")
            if time.monotonic() > self.pending["expires_at"]:
                raise ValueError("观测已过期，请等待新的观测")
            if decision["chunks"] > self.options.chunks_per_step:
                raise ValueError("请求的动作段数超过本次 Harness 上限")
            self.reply = decision
            return {
                "accepted": True,
                "run_id": self.run_id,
                "observation_id": decision["observation_id"],
                "execution_confirmed": False,
            }

    def _validate_observation(self, observation: dict) -> None:
        now = time.monotonic()
        state = np.asarray(observation["state"])
        points = np.asarray(observation["points"])
        if not np.isfinite(state).all() or points.ndim != 2 or not np.isfinite(points).all():
            raise ValueError("Harness 观测中的关节/夹爪状态无效")
        stamps = []
        for key in self.required:
            source = observation.get("camera_sources", {}).get(key, {})
            stamp = observation.get("camera_timestamps", {}).get(key)
            if source.get("kind") != "live" or type(stamp) not in (int, float):
                raise ValueError(f"Harness 验收需要实时相机 {key}，不能使用静态替代图")
            if not math.isfinite(stamp) or not -0.05 <= now - stamp <= 0.5:
                raise ValueError(f"Harness 相机 {key} 观测过期")
            stamps.append(stamp)
        feedback = observation.get("feedback_timestamps", {})
        if not feedback or any(
            type(stamp) not in (int, float) or not math.isfinite(stamp) or not -0.05 <= now - stamp <= 0.5
            for stamp in feedback.values()
        ):
            raise ValueError("Harness 需要新鲜的机械臂反馈")
        if max(stamps) - min(stamps) > 0.5:
            raise ValueError("Harness 相机时间差过大")

    def _publish(self, observation: dict) -> None:
        self._validate_observation(observation)
        identity = uuid4().hex
        images = {}
        for key in self.required:
            rgb = observation["images"][key]
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError("Harness 相机必须提供 uint8 RGB 图像")
            scale = min(1.0, 960 / max(rgb.shape[:2]))
            rgb = cv2.resize(rgb, (round(rgb.shape[1] * scale), round(rgb.shape[0] * scale)))
            ok, jpeg = cv2.imencode(
                ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90]
            )
            if not ok:
                raise ValueError("Harness 图像编码失败")
            images[key] = jpeg.tobytes()
        pending = {
            "run_id": self.run_id,
            "observation_id": identity,
            "task": self.task,
            "captured": observation["captured"],
            "published_at": time.monotonic(),
            "expires_at": time.monotonic() + self.options.decision_timeout_s,
            "state": np.asarray(observation["state"]).tolist(),
            "points": np.asarray(observation["points"]).tolist(),
            "camera_timestamps": {key: observation["camera_timestamps"][key] for key in self.required},
            "feedback_timestamps": observation["feedback_timestamps"],
            "camera_sources": {key: observation["camera_sources"][key] for key in self.required},
            "frames": {key: f"/api/harness/frame?observation_id={identity}&camera={key}" for key in images},
            "next_stage": self._next_stage(),
        }
        self.path.mkdir(parents=True, exist_ok=True)
        for key, jpeg in images.items():
            (self.path / f"{identity}_{key}.jpg").write_bytes(jpeg)
        with self.lock:
            self.observation, self.jpegs, self.pending, self.reply = observation, images, pending, None
            self.phase, self.reason = "awaiting_decision", "等待当前 Agent 会话查看图像并提交决策"
        self._event("observation", **pending)

    def _take_reply(self) -> dict | None:
        with self.lock:
            if self.reply is None:
                return None
            if self.pending is None or time.monotonic() >= self.pending["expires_at"]:
                self.reply = None
                self._event("decision_discarded", reason="expired_before_consumption")
                return None
            decision, self.reply = self.reply, None
            self.pending = None
            return decision

    def _unchanged(self, current: dict) -> bool:
        self._validate_observation(current)
        previous = self.observation
        if np.max(np.abs(current["points"][:, :-1] - previous["points"][:, :-1])) > np.radians(1.5):
            return False
        if np.max(np.abs(current["points"][:, -1] - previous["points"][:, -1])) > 0.003:
            return False
        for key in self.required:
            # This is a freshness heuristic, not an object-pose or success detector.
            # Local checks keep small heads moving in/out of a slot from being
            # diluted by an otherwise unchanged tabletop.
            before = cv2.GaussianBlur(cv2.resize(previous["images"][key], (320, 192)), (3, 3), 0)
            after = cv2.GaussianBlur(cv2.resize(current["images"][key], (320, 192)), (3, 3), 0)
            difference = np.mean(np.abs(after.astype(np.float32) - before.astype(np.float32)), axis=2) / 255
            blocks = difference.reshape(12, 16, 20, 16).transpose(0, 2, 1, 3)
            if (
                difference.mean() > 0.04
                or blocks.mean(axis=(2, 3)).max() > 0.08
                or (blocks > 0.18).mean(axis=(2, 3)).max() > 0.08
            ):
                return False
            if current["camera_timestamps"][key] - previous["camera_timestamps"][key] < 1 / 60:
                return False
        return True

    def _admit(self, decision: dict) -> str:
        evaluation, action = decision["evaluation"], decision["action"]
        with self.lock:
            self.steps += 1
            self.last_evaluation = evaluation
        self._event("decision", decision=decision)
        if self.program and action == "run_code":
            self.confirmations = 0
            if evaluation["failure"] in ("slip", "stuck"):
                self.outcome, self.reason = "needs_human", "滑落或卡住后需要现场检查"
                return "stop"
            stage = self._next_stage()
            if not stage:
                self.reason = "全部轨迹已执行，请检查放置结果"
                return "observe"
            if self.policy_chunks >= self.options.max_policy_chunks:
                self.outcome, self.reason = "needs_human", "已达到本次 Code Policy 阶段预算"
                return "stop"
            if (
                evaluation["confidence"] < 0.85
                or evaluation["failure"] != "none"
                or any(evaluation[key] != expected for key, expected in stage["requires"].items())
            ):
                self.reason = f"尚未满足 {stage['phase']} 的视觉前置条件"
                return "observe"
            return "run_code"
        if action in ("run_policy", "retry_policy") and (
            evaluation["confidence"] < 0.5
            or evaluation["stage"] == "unknown"
            or evaluation["failure"] in ("occluded", "unknown")
        ):
            self.confirmations = 0
            self.reason = "视觉依据不足，继续保持并重新观察"
            return "observe"
        if evaluation["failure"] in ("slip", "stuck") and action in ("run_policy", "retry_policy"):
            self.outcome, self.reason = "needs_human", "滑落或卡住后需要现场检查"
            return "stop"
        if action == "finish":
            success = (
                evaluation["stage"] == "complete"
                and evaluation["failure"] == "none"
                and evaluation["confidence"] >= 0.85
                and not evaluation["object_held"]
                and all(evaluation[key] for key in FACTS if key != "object_held")
                and (self.program is None or self._next_stage() is None)
            )
            self.confirmations = self.confirmations + 1 if success else 0
            if self.confirmations >= self.options.success_confirmations:
                self.outcome, self.reason = "success", "多次新鲜观测确认放置、松夹和撤离"
                return "stop"
            self.reason = "需要新的独立观测再次确认完成" if success else "完成条件不足，继续观察"
            return "observe"
        self.confirmations = 0
        if action == "request_human":
            self.outcome, self.reason = "needs_human", evaluation["reason"]
            return "stop"
        if action == "retry_policy":
            allowed = (
                self.options.allow_policy_retry
                and self.retries < self.options.max_retries
                and evaluation["confidence"] >= 0.85
                and evaluation["object_supported"]
                and evaluation["gripper_released"]
                and evaluation["gripper_clear"]
                and not evaluation["object_held"]
            )
            if not allowed:
                self.outcome, self.reason = "needs_human", "当前状态不满足已配置的策略重试条件"
                return "stop"
            self.retries += 1
        return action

    def run(self, runtime: InferenceRuntime, settings: dict, limits: np.ndarray, clamped: list[str]) -> str:
        execution = (
            {"program": self.program.describe()}
            if self.program
            else {
                "checkpoint": str(runtime.contract.path),
                "action_chunk": dict(runtime.contract.action_chunk),
            }
        )
        self._event("start", task=self.task, options=asdict(self.options), **execution)
        if self.options.mode == "shadow":
            return self._run_shadow(runtime, settings, limits, clamped)
        while True:
            runtime._check()
            runtime._commands("pause")  # Preserve grasp and the existing motion owner for continuation.
            with runtime.lock:
                runtime.commanded = False
            runtime.job.cancel.wait(0.2)
            runtime._check()
            observation = runtime._capture()
            self._validate_observation(observation)
            if self.observation and any(
                observation["camera_timestamps"][key] - self.observation["camera_timestamps"][key] < 1 / 60
                for key in self.required
            ):
                continue
            self._publish(observation)
            while True:
                runtime._check()
                decision = self._take_reply()
                if decision is not None:
                    break
                with self.lock:
                    expired = time.monotonic() >= self.pending["expires_at"]
                if expired:
                    self.outcome, self.reason = "needs_human", "Agent 决策超时，未执行下一段动作"
                    return self.reason
                runtime.job.cancel.wait(0.02)
            runtime._check()
            if not self._unchanged(runtime._capture()):
                self.confirmations = 0
                self._event(
                    "decision_discarded", observation_id=decision["observation_id"], reason="scene_changed"
                )
                continue
            action = self._admit(decision)
            if action == "stop":
                runtime._check()
                return self.reason
            if action == "observe":
                continue
            if action == "run_code":
                self._execute_code(runtime, limits)
                continue
            if action == "retry_policy":
                runtime.policy.call({"op": "reset"}, runtime._check_policy)
                runtime._check()
            with self.lock:
                self.phase = "executing"
            for _ in range(decision["chunks"]):
                runtime._check()
                if self.policy_chunks >= self.options.max_policy_chunks:
                    self.outcome, self.reason = "needs_human", "已达到策略动作段预算"
                    return self.reason
                runtime._policy_cycle(settings, limits, clamped)
                with self.lock:
                    self.policy_chunks += 1
                self._event("policy_chunk", chunk=runtime.chunks)

    def _next_stage(self) -> dict | None:
        if self.program is None or self.policy_chunks >= len(self.program.segments):
            return None
        segment = self.program.segments[self.policy_chunks]
        return {"phase": segment.phase, "frames": segment.frames, "requires": REQUIREMENTS[segment.phase]}

    def _execute_code(self, runtime: InferenceRuntime, limits: np.ndarray) -> None:
        assert self.program is not None
        index = self.policy_chunks
        segment = self.program.segments[index]
        anchor = self.program.segments[index - 1].points[-1] if index else self.program.start
        current = np.asarray(runtime._commands("read")["right"]["point"], dtype=float)
        points, durations = retime(segment, anchor, current, limits[0], runtime._check)
        if segment.phase == "release":
            points[:, 0, :-1] = current[:-1]  # Open in place at the verified pose.
        with self.lock:
            self.phase = "executing"
        self._event(
            "code_stage_start", phase=segment.phase, frames=segment.frames, seconds=float(sum(durations))
        )
        runtime.job.progress(f"正在执行代码轨迹 · {segment.phase}")
        runtime._execute(points, durations, source="code")
        runtime._wait_target(
            points[-1],
            3,
            stream=True,
            gripper=segment.phase in ("approach", "release", "retract"),
            send_operation="code_send",
        )
        with self.lock:
            self.policy_chunks += 1
            runtime.chunks += 1
        self._event("code_stage_verified_position", phase=segment.phase)

    def _run_shadow(
        self, runtime: InferenceRuntime, settings: dict, limits: np.ndarray, clamped: list[str]
    ) -> str:
        while self.policy_chunks < self.options.max_policy_chunks:
            runtime._check()
            decision = self._take_reply()
            if decision is not None:
                self.last_evaluation = decision["evaluation"]
                self.steps += 1
                self._event("shadow_decision", decision=decision, applied=False)
            if self.pending is None and self.policy_chunks % self.options.chunks_per_step == 0:
                self._publish(runtime._capture())
            with self.lock:
                if self.pending and time.monotonic() >= self.pending["expires_at"]:
                    self.pending = None
            runtime._policy_cycle(settings, limits, clamped)
            self.policy_chunks += 1
        self.reason = "旁路观察达到动作段预算；没有进行物理成功验收"
        return self.reason

    def finish(self, phase: str, message: str) -> None:
        with self.lock:
            self.closed, self.phase = True, "finished"
            self.pending, self.reply = None, None
            if phase == "error":
                self.outcome = "runtime_error"
            elif phase != "done" and self.outcome == "success":
                self.outcome = "unverified"
            if self.options.mode == "shadow":
                self.outcome = "unverified"
            self.reason = message
        self._event("finish", phase=phase, task_outcome=self.outcome, reason=message)
        (self.path / "result.json").write_text(json.dumps(self.snapshot(), ensure_ascii=False, indent=2))
