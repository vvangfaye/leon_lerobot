"""Bounded prefetch with Xiaomi prefixes or G0.5 trajectory replanning."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from .motion import JointStepLimitError, plan


@dataclass(frozen=True)
class AsyncOptions:
    enabled: bool = False
    prediction_steps: int = 30
    refresh_steps: int = 5
    blend_steps: int = 5
    max_age_s: float = 1.0
    starvation_timeout: float = 0.5
    max_prefix_steps: int = 6  # Matches this checkpoint's asynchronous training.
    max_recovery_retries: int = 2
    mode: str = "prefix"

    @classmethod
    def from_settings(cls, settings: dict, contract: Any) -> AsyncOptions:
        enabled = settings.get("asyncEnabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("异步预取开关必须为布尔值")
        if enabled:
            if contract.model_type not in ("xiaomi", "g05"):
                raise ValueError("异步预取当前仅支持 Xiaomi-Robotics-1 和 G0.5")
            if any(settings.get(key) for key in (
                "rtcEnabled", "record", "rlEnabled", "interventionEnabled", "masterSyncEnabled",
            )):
                raise ValueError("异步预取请关闭 RTC、运行数据保存、RL 采集、人工接管和主臂同步")
            if not 1 <= contract.steps < contract.prediction_steps:
                raise ValueError("异步预取需要 1 ≤ 预测刷新间隔 < 预测步数")
        return cls(
            enabled=enabled,
            prediction_steps=contract.prediction_steps,
            refresh_steps=contract.steps,
            max_age_s=contract.prediction_steps / 30,
            max_prefix_steps=0 if contract.model_type == "g05" else max(0, min(6, contract.prediction_steps - 1)),
            mode="replan" if contract.model_type == "g05" else "prefix",
        )


class AsyncBuffer:
    """A committed segment remains immutable until its endpoint is reached."""

    def __init__(self, initial: np.ndarray, blend_steps: int = 5) -> None:
        self.anchor = initial.copy()
        self.future: deque[tuple[np.ndarray, float]] = deque()
        self.completed_cursor = 0
        self.committed_cursor = 0
        self.blend_steps = blend_steps
        self.last_merge: dict[str, int] = {}
        self.reserved_until: int | None = None
        self._prefix: list[tuple[np.ndarray, float]] = []
        self._prefix_cursor = 0

    def reserve_prefix(self, max_steps: int, seconds: float) -> np.ndarray | None:
        if self.completed_cursor != self.committed_cursor:
            return None
        if self.reserved_until is not None:
            raise ValueError("上一段异步动作前缀尚未释放")
        prefix, duration = [], 0.
        for target, step_duration in list(self.future)[:max_steps]:
            prefix.append((target.copy(), step_duration))
            duration += step_duration
            if duration >= seconds:
                break
        if not prefix:
            return None
        self._prefix = prefix
        self._prefix_cursor = self.completed_cursor
        self.reserved_until = self._prefix_cursor + len(prefix)
        return np.stack([target.reshape(-1) for target, _ in prefix])

    def release_prefix(self) -> None:
        self.reserved_until = None
        self._prefix = []

    def discard_uncommitted(self, requested_cursor: int) -> None:
        """Keep the active segment and reserved prefix, never unlock the old tail."""
        if self.reserved_until is not None:
            if requested_cursor != self._prefix_cursor or self.committed_cursor > self.reserved_until:
                raise ValueError("异步预测与已承诺动作前缀不匹配")
            skipped = self.committed_cursor - requested_cursor
            self.future = deque((point.copy(), duration) for point, duration in self._prefix[skipped:])
        else:
            self.future.clear()
        self.release_prefix()

    def pop(self) -> tuple[np.ndarray, np.ndarray, float] | None:
        if self.committed_cursor != self.completed_cursor:
            raise ValueError("异步轨迹的当前段尚未完成")
        if not self.future:
            return None
        if self.reserved_until is not None and self.committed_cursor >= self.reserved_until:
            return None
        previous = self.anchor.copy()
        target, duration = self.future.popleft()
        self.anchor = target.copy()
        self.committed_cursor += 1
        return previous, target, duration

    def complete(self) -> None:
        self.completed_cursor = self.committed_cursor

    def merge(self, actions: np.ndarray, requested_cursor: int, planner: Callable) -> tuple[bool, int, list]:
        skipped = self.committed_cursor - requested_cursor
        if skipped < 0:
            raise ValueError("异步预测动作游标倒退")

        def checked_plan(values: np.ndarray, anchor: np.ndarray, offset: int, phase: str) -> tuple:
            try:
                return planner(values, anchor)
            except JointStepLimitError as exc:
                exc.motion_details["async_merge"] = {
                    "phase": phase,
                    "requested_cursor": requested_cursor,
                    "committed_cursor": self.committed_cursor,
                    "prefix_steps": len(self._prefix),
                    "skipped_steps": skipped,
                    "prediction_action_index": offset + exc.motion_details["action_index"],
                }
                raise

        if self.reserved_until is not None:
            if requested_cursor != self._prefix_cursor:
                raise ValueError("异步预测与已承诺动作前缀不匹配")
            if self.committed_cursor > self.reserved_until or len(actions) <= len(self._prefix):
                self.discard_uncommitted(requested_cursor)
                return False, skipped, []
            remaining = self.reserved_until - self.committed_cursor
            prefix = self._prefix
            # The model is conditioned on this exact prefix. Preserve queued
            # endpoints/durations; solve and splice only its newly generated tail.
            points, durations, warnings = checked_plan(actions[len(prefix):], prefix[-1][0], len(prefix), "prefix_tail")
            kept = [(target.copy(), duration) for target, duration in prefix[skipped:]]
            tail = [
                (point.copy(), float(duration))
                for point, duration in zip(points[1:], durations, strict=True)
            ]
            self.future = deque([*kept, *tail])
            self.last_merge = {
                "skipped": skipped, "blended": 0, "remaining": len(self.future),
                "prefix_steps": len(prefix), "preserved_prefix_steps": remaining,
            }
            self.release_prefix()
            return True, skipped, warnings
        if skipped >= len(actions):
            return False, skipped, []
        # Reject jumps in the original prediction before blending could conceal
        # them. This also retains the normal joint, gripper and speed limits.
        points, durations, warnings = checked_plan(actions[skipped:], self.anchor, skipped, "replan")
        old = list(self.future)
        count = min(self.blend_steps, len(old), len(durations))
        if count:
            targets = points[1:].copy()
            for index in range(count):
                t = index / (count - 1) if count > 1 else 0.
                weight = t * t * (3 - 2 * t)
                targets[index] = old[index][0] * (1 - weight) + targets[index] * weight
            points, durations, notes = checked_plan(targets.reshape(len(targets), -1), self.anchor, skipped, "blended_replan")
            warnings.extend(notes)
            # Same anchor, endpoint and duration preserve the next old segment.
            durations[0] = max(durations[0], old[0][1])
        self.future = deque(
            (point.copy(), float(duration)) for point, duration in zip(points[1:], durations, strict=True)
        )
        self.last_merge = {"skipped": skipped, "blended": count, "remaining": len(self.future)}
        return True, skipped, warnings


def checked_partial_actions(result: dict, contract: Any, prefix_steps: int) -> tuple[np.ndarray, dict | None]:
    """Only a typed IK rejection may carry an empty (or prefix-only) response."""
    rejection = result.get("action_rejection")
    if rejection is None:
        return contract.actions(result["actions"]), None
    if getattr(contract, "model_type", "xiaomi") != "xiaomi":
        raise ValueError("当前模型不支持 IK 截断结果")
    if not isinstance(rejection, dict):
        raise ValueError("无效的 IK 截断结果")
    count = rejection.get("valid_tail_steps")
    if (
        rejection.get("reason") != "ik_rejected"
        or type(count) is not int or count < 0
        or type(rejection.get("tail_step")) is not int or rejection["tail_step"] != count
        or type(rejection.get("prediction_step")) is not int
        or rejection["prediction_step"] != prefix_steps + count
        or prefix_steps + count >= contract.prediction_steps
        or result.get("prefix_steps") != prefix_steps
    ):
        raise ValueError("无效的 IK 截断范围")
    for key in ("position_mm", "rotation_deg"):
        value = rejection.get(key)
        if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
            raise ValueError("无效的 IK 截断误差")
    actions = np.asarray(result["actions"], dtype=float)
    if actions.shape != (prefix_steps + count, contract.dim) or not np.isfinite(actions).all():
        raise ValueError("IK 截断动作形状或数值无效")
    if len(actions):
        actions = contract.actions(actions)
    return actions, rejection


def run_async(runtime: Any, kind: str, settings: dict, limits: np.ndarray, options: AsyncOptions) -> list[str]:
    """Only the policy RPC runs in a worker; motor control stays on its owner."""
    initial = np.asarray([value["point"] for value in runtime._commands("read").values()])
    buffer = AsyncBuffer(initial, options.blend_steps)
    runtime._async_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-prefetch")
    runtime._async_future = None
    runtime.async_stats = {
        "enabled": True, "mode": options.mode, "updates": 0, "discarded": 0,
        "skipped_actions": 0, "starvations": 0, "buffer_steps": 0,
        "in_flight": False, "inference_overlap_ms": 0,
        "truncations": 0, "empty_predictions": 0, "recovery_attempts": 0,
        "consecutive_failed_predictions": 0, "max_recovery_retries": options.max_recovery_retries,
    }
    requested_cursor = 0
    requested_prefix_steps = 0
    requested_at = 0.
    latency = max(0.1, (runtime.inference_ms or 250) / 1000)
    segment = None
    segment_start = 0.
    next_start = None
    last_send = None
    starving_since = None
    overlap_intervals: list[tuple[float, float]] = []
    previous_motion_at = None
    warnings: list[str] = []
    failed_predictions = 0
    recovering = False
    replan_soon = False

    def update_stats(**changes: Any) -> None:
        with runtime.lock:
            runtime.async_stats.update(changes)

    def increment_stat(key: str, amount: int = 1) -> None:
        with runtime.lock:
            runtime.async_stats[key] += amount

    def predict(payload: dict) -> tuple[dict, float, float]:
        started = time.monotonic()
        result = runtime.policy.call(payload, runtime._check_policy)
        return result, started, time.monotonic()

    def recover(reason: str) -> None:
        nonlocal failed_predictions, recovering
        buffer.discard_uncommitted(requested_cursor)
        failed_predictions += 1
        recovering = True
        update_stats(consecutive_failed_predictions=failed_predictions, recovery_reason=reason)
        if failed_predictions > options.max_recovery_retries:
            raise ValueError(f"{reason}；连续未获得安全新动作，重试次数已用完，已停止并保持当前位置")
        runtime.job.progress(
            f"{reason} · 保持位置并重新观测 · 重试 {failed_predictions}/{options.max_recovery_retries}"
        )

    while True:
        runtime._check()
        now = time.monotonic()
        if last_send is not None and now - last_send > 0.15:
            raise ValueError("异步控制循环超过 150 ms 未更新")
        if previous_motion_at is not None and runtime._async_future is not None:
            overlap_intervals.append((previous_motion_at, now))
        previous_motion_at = None

        boundary = segment is None
        if segment is not None and now >= segment_start + segment[2]:
            next_start = segment_start + segment[2]
            buffer.complete()
            segment = None
            boundary = True

        pending = runtime._async_future
        if pending is not None and pending.done():
            result, started, finished = pending.result()
            runtime._async_future = None
            update_stats(in_flight=False)
            latency = 0.8 * latency + 0.2 * (finished - started)
            runtime.inference_ms = result["inference_ms"]
            update_stats(inference_overlap_ms=round(1000 * sum(
                max(0., min(end, finished) - max(begin, started)) for begin, end in overlap_intervals
            )))
            age = now - requested_at
            update_stats(prediction_age_ms=round(age * 1000))
            if age > options.max_age_s:
                increment_stat("discarded")
                update_stats(last_discard_reason="prediction_expired")
                recover("异步预测过期")
            else:
                actions, rejection = checked_partial_actions(result, runtime.contract, requested_prefix_steps)
                if rejection is not None:
                    increment_stat("truncations")
                    update_stats(last_rejection=dict(rejection))
                if rejection is not None and rejection["valid_tail_steps"] == 0:
                    increment_stat("empty_predictions")
                    recover("IK 无安全新动作")
                    merged, skipped, notes = False, 0, []
                else:
                    merged, skipped, notes = buffer.merge(
                        actions, requested_cursor,
                        lambda values, anchor: plan(values, runtime.contract, anchor, limits, runtime._check),
                    )
                warnings.extend(notes)
                increment_stat("skipped_actions", skipped)
                if merged:
                    failed_predictions = 0
                    recovering = False
                    replan_soon = rejection is not None
                    update_stats(consecutive_failed_predictions=0, recovery_reason=None)
                    runtime.chunks += 1
                    increment_stat("updates")
                    update_stats(last_merge=dict(buffer.last_merge))
                    note = " · IK 已截断，提前重新预测" if rejection is not None else " · 预测与运动重叠"
                    runtime.job.progress(f"异步执行 · 已更新 {runtime.chunks} 段{note}")
                elif not recovering:
                    increment_stat("discarded")
                    update_stats(last_discard_reason="prediction_consumed")
                    if options.mode == "replan":
                        recover("异步预测已过时")

        # Capture only at completed-segment boundaries. Counting actual committed
        # endpoints, rather than wall-time * 30, respects stretched slow segments.
        reserve = sum(duration for _, duration in buffer.future)
        should_predict = (
            not runtime.chunks
            or replan_soon
            or recovering
            or buffer.completed_cursor - requested_cursor >= options.refresh_steps
            or reserve <= latency + 2 / 30
        )
        # Finish the reserved prefix before recapturing a failed first-tail
        # prediction. It must not be used repeatedly as a stale retry anchor.
        retry_ready = not recovering or not buffer.future
        if boundary and retry_ready and runtime._async_future is None and should_predict:
            observation = runtime._capture()
            requested_cursor = buffer.completed_cursor
            requested_at = observation["captured"]
            overlap_intervals = []
            payload = {
                "op": "predict", "state": observation["state"], "images": observation["images"],
                "task": settings["task"], **runtime.contract.prediction_options(),
            }
            # G0.5 has no action-prefix input. Its ordinary prediction is
            # validated and crossfaded by merge(), without changing the active
            # endpoint or representing old actions as model conditioning.
            prefix = None
            if options.mode == "prefix":
                payload["allow_partial_actions"] = True
                prefix = buffer.reserve_prefix(options.max_prefix_steps, latency + 2 / 30)
            if prefix is not None:
                payload["action_prefix"] = prefix
            requested_prefix_steps = len(prefix) if prefix is not None else 0
            replan_soon = False
            if recovering:
                increment_stat("recovery_attempts")
            runtime._last_policy_request = payload
            update_stats(prefix_steps=len(prefix) if prefix is not None else 0)
            runtime._async_future = runtime._async_executor.submit(predict, payload)
            update_stats(in_flight=True)
        if runtime._async_future is not None and now - requested_at > max(2., options.max_age_s * 2):
            raise ValueError("异步预测超时，已停止控制")

        if segment is None and buffer.future:
            next_segment = buffer.pop()
            if next_segment is not None:
                segment = next_segment
                segment_start = next_start if next_start is not None else time.monotonic()
                next_start = None
                starving_since = None
        if runtime.chunks or recovering:
            if segment is None:
                target = buffer.anchor
                next_start = None  # Never fast-forward a segment after starvation.
                if starving_since is None:
                    starving_since = now
                    increment_stat("starvations")
                elif now - starving_since > options.starvation_timeout:
                    raise ValueError("异步动作缓冲区持续为空，已停止并保持当前位置")
            else:
                alpha = np.clip((now - segment_start) / segment[2], 0., 1.)
                target = segment[0] + (segment[1] - segment[0]) * alpha
            runtime._commands("send", dict(zip(runtime.arms, target.tolist(), strict=True)))
            runtime._set_command(target)
            last_send = time.monotonic()
            if segment is not None:
                previous_motion_at = last_send
        update_stats(buffer_steps=len(buffer.future) + int(segment is not None), buffer_ms=round(reserve * 1000))
        if kind == "single" and now - runtime.started >= settings.get("duration", 60):
            return warnings
        runtime.job.cancel.wait(max(0., 1 / 30 - (time.monotonic() - now)))
