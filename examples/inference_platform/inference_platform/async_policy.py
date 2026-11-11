"""Xiaomi prefix-conditioned prefetch with a bounded action reserve."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from .motion import plan


@dataclass(frozen=True)
class AsyncOptions:
    enabled: bool = False
    prediction_steps: int = 30
    refresh_steps: int = 5
    blend_steps: int = 5
    max_age_s: float = 1.0
    starvation_timeout: float = 0.5
    max_prefix_steps: int = 6  # Matches this checkpoint's asynchronous training.

    @classmethod
    def from_settings(cls, settings: dict, contract: Any) -> AsyncOptions:
        enabled = settings.get("asyncEnabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("异步预取开关必须为布尔值")
        if enabled:
            if contract.model_type != "xiaomi":
                raise ValueError("异步预取当前仅支持 Xiaomi-Robotics-1")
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
            max_prefix_steps=max(0, min(6, contract.prediction_steps - 1)),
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
        if self.reserved_until is not None:
            if requested_cursor != self._prefix_cursor:
                raise ValueError("异步预测与已承诺动作前缀不匹配")
            if self.committed_cursor > self.reserved_until or len(actions) <= len(self._prefix):
                self.release_prefix()
                return False, skipped, []
            remaining = self.reserved_until - self.committed_cursor
            prefix = self._prefix
            # The model is conditioned on this exact prefix. Preserve queued
            # endpoints/durations; solve and splice only its newly generated tail.
            points, durations, warnings = planner(actions[len(prefix):], prefix[-1][0])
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
        points, durations, warnings = planner(actions[skipped:], self.anchor)
        old = list(self.future)
        count = min(self.blend_steps, len(old), len(durations))
        if count:
            targets = points[1:].copy()
            for index in range(count):
                t = index / (count - 1) if count > 1 else 0.
                weight = t * t * (3 - 2 * t)
                targets[index] = old[index][0] * (1 - weight) + targets[index] * weight
            points, durations, notes = planner(targets.reshape(len(targets), -1), self.anchor)
            warnings.extend(notes)
            # Same anchor, endpoint and duration preserve the next old segment.
            durations[0] = max(durations[0], old[0][1])
        self.future = deque(
            (point.copy(), float(duration)) for point, duration in zip(points[1:], durations, strict=True)
        )
        self.last_merge = {"skipped": skipped, "blended": count, "remaining": len(self.future)}
        return True, skipped, warnings


def run_async(runtime: Any, kind: str, settings: dict, limits: np.ndarray, options: AsyncOptions) -> list[str]:
    """Only the policy RPC runs in a worker; motor control stays on its owner."""
    initial = np.asarray([value["point"] for value in runtime._commands("read").values()])
    buffer = AsyncBuffer(initial, options.blend_steps)
    runtime._async_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="xiaomi-prefetch")
    runtime._async_future = None
    runtime.async_stats = {
        "enabled": True, "mode": "prefix", "updates": 0, "discarded": 0,
        "skipped_actions": 0, "starvations": 0, "buffer_steps": 0,
        "in_flight": False, "inference_overlap_ms": 0,
    }
    requested_cursor = 0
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
                buffer.release_prefix()
            else:
                actions = runtime.contract.actions(result["actions"])
                merged, skipped, notes = buffer.merge(
                    actions, requested_cursor,
                    lambda values, anchor: plan(values, runtime.contract, anchor, limits, runtime._check),
                )
                warnings.extend(notes)
                increment_stat("skipped_actions", skipped)
                if merged:
                    runtime.chunks += 1
                    increment_stat("updates")
                    update_stats(last_merge=dict(buffer.last_merge))
                    runtime.job.progress(f"异步执行 · 已更新 {runtime.chunks} 段 · 预测与运动重叠")
                else:
                    increment_stat("discarded")
                    update_stats(last_discard_reason="prediction_consumed")

        # Capture only at completed-segment boundaries. Counting actual committed
        # endpoints, rather than wall-time * 30, respects stretched slow segments.
        reserve = sum(duration for _, duration in buffer.future)
        should_predict = (
            not runtime.chunks
            or buffer.completed_cursor - requested_cursor >= options.refresh_steps
            or reserve <= latency + 2 / 30
        )
        if boundary and runtime._async_future is None and should_predict:
            observation = runtime._capture()
            requested_cursor = buffer.completed_cursor
            requested_at = observation["captured"]
            overlap_intervals = []
            payload = {
                "op": "predict", "state": observation["state"], "images": observation["images"],
                "task": settings["task"], **runtime.contract.prediction_options(),
            }
            prefix = buffer.reserve_prefix(options.max_prefix_steps, latency + 2 / 30)
            if prefix is not None:
                payload["action_prefix"] = prefix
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
        if runtime.chunks:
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
