"""Bounded master mirroring of measured follower feedback, using existing SDK owners."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import numpy as np

from .intervention import InterventionRequestedError
from .jog import JogStopped

SYNC_SLOW_DEG = 1.5
SYNC_WAIT_DEG = 3.0


def policy_speed_scale(gap_deg: float) -> float:
    """Slow the follower early enough that the master can catch up within its guard."""
    if not np.isfinite(gap_deg) or gap_deg < 0:
        raise ValueError("主从同步误差无效")
    return float(np.clip((SYNC_WAIT_DEG - gap_deg) / (SYNC_WAIT_DEG - SYNC_SLOW_DEG), 0, 1))


class MirrorStoppedError(Exception):
    """A canceled mirror must not enqueue another master target."""


class MirrorTracker:
    """One bounded step; reference and tracking errors never accumulate an unbounded backlog."""

    def __init__(self, initial: list | np.ndarray, limits: np.ndarray, now: float | None = None) -> None:
        self.reference = self.point(initial)
        self.limits = np.asarray(limits, dtype=float).copy()
        if self.limits.shape != (7, 2) or not np.isfinite(self.limits).all() or np.any(self.limits[:, 0] >= self.limits[:, 1]):
            raise ValueError("主臂同步限位无效")
        self.allowed_low = np.minimum(self.limits[:, 0], self.reference[:7])
        self.allowed_high = np.maximum(self.limits[:, 1], self.reference[:7])
        if np.max(np.maximum(self.limits[:, 0] - self.reference[:7], self.reference[:7] - self.limits[:, 1])) > np.deg2rad(10):
            raise ValueError("主臂起点超出限位 10°，不能自动对齐")
        self.last_time = time.monotonic() if now is None else now

    @staticmethod
    def point(value: list | np.ndarray) -> np.ndarray:
        point = np.asarray(value, dtype=float).copy()
        if point.shape != (8,) or not np.isfinite(point).all() or not -.002 <= point[-1] <= .102:
            raise ValueError("主从同步需要有效的七关节和夹爪反馈")
        point[-1] = np.clip(point[-1], 0, .1)
        return point

    def step(self, follower: list | np.ndarray, master: list | np.ndarray, now: float,
             *, aligning: bool = False) -> tuple[np.ndarray, dict]:
        target, current = self.point(follower), self.point(master)
        if np.any(target[:7] < self.limits[:, 0]) or np.any(target[:7] > self.limits[:, 1]):
            raise ValueError("从臂实际姿态超出主臂可同步范围")
        if np.any(current[:7] < self.allowed_low - np.deg2rad(.1)) or np.any(current[:7] > self.allowed_high + np.deg2rad(.1)):
            raise ValueError("主臂偏出同步范围")
        elapsed = now - self.last_time
        if not np.isfinite(elapsed) or elapsed <= 0 or elapsed > .25:
            raise ValueError("主臂同步控制循环超过 250 ms 未更新")
        tracking = float(np.max(np.abs(self.reference[:7] - current[:7])))
        gap = float(np.max(np.abs(target[:7] - current[:7])))
        if tracking > np.deg2rad(3):
            raise ValueError("主臂未跟上同步指令，已暂停两臂")
        if not aligning and gap > np.deg2rad(6):
            raise ValueError("主从同步误差超过 6°，已暂停两臂")
        dt = min(elapsed, .04)
        delta = target[:7] - self.reference[:7]
        # Follow normal policy speed (0.25 rad/s) with catch-up headroom, without a jump.
        speed = .2 if aligning else .5
        fraction = min(1., speed * dt / max(float(np.max(np.abs(delta))), 1e-12))
        joints = self.reference[:7] + delta * fraction
        lead = np.deg2rad(1.5 if aligning else 2.5)
        joints = np.clip(joints, current[:7] - lead, current[:7] + lead)
        lower = self.reference[:7] < self.limits[:, 0]
        upper = self.reference[:7] > self.limits[:, 1]
        if np.any(joints[lower] < self.reference[:7][lower] - 1e-9) or np.any(joints[upper] > self.reference[:7][upper] + 1e-9):
            raise ValueError("主臂初始超限位置只允许向内恢复")
        grip = self.reference[-1] + float(np.clip(target[-1] - self.reference[-1], -.025 * dt, .025 * dt))
        self.reference = np.r_[joints, grip]
        self.last_time = now
        return self.reference.copy(), {"gap_deg": float(np.rad2deg(gap)),
                                       "tracking_deg": float(np.rad2deg(tracking))}


class MasterMirror:
    """A single 50 Hz producer; cancellation is checked again by the SDK owner."""

    def __init__(self, initial: list | np.ndarray, limits: np.ndarray, *,
                 read_follower: Callable, read_master: Callable, send: Callable,
                 check: Callable, report: Callable, failed: Callable) -> None:
        self.tracker = MirrorTracker(initial, limits)
        self.read_follower, self.read_master, self.send = read_follower, read_master, send
        self.guard, self.report, self.failed = check, report, failed
        self.cancelled = threading.Event()
        self.thread = threading.Thread(target=self._run, name="right-master-mirror", daemon=True)

    def check(self) -> None:
        if self.cancelled.is_set():
            raise MirrorStoppedError()
        self.guard()

    def start(self) -> None:
        self.thread.start()

    def cancel(self) -> None:
        self.cancelled.set()

    def stop(self) -> None:
        self.cancel()
        self.thread.join(1)
        if self.thread.is_alive():
            raise ValueError("主臂同步线程未停止")

    def _run(self) -> None:
        next_tick = time.monotonic() + .02
        waiting_since, best_gap = None, float("inf")
        waiting_axis, waiting_position = None, None
        try:
            while not self.cancelled.wait(max(0., next_tick - time.monotonic())):
                started = time.monotonic()
                self.check()
                follower = self.read_follower(self.check)
                master = self.read_master(self.check)
                target, status = self.tracker.step(follower, master, time.monotonic())
                gap = status["gap_deg"]
                if gap >= SYNC_WAIT_DEG - .25:
                    axis = int(np.argmax(np.abs(np.asarray(follower)[:7] - np.asarray(master)[:7])))
                    position = master[axis]
                    direction = np.sign(follower[axis] - position)
                    progressing = waiting_axis != axis or (
                        waiting_position is not None and direction * (position - waiting_position) > np.deg2rad(.2)
                    )
                    if waiting_since is None or gap < best_gap - .2 or progressing:
                        waiting_since, best_gap = started, gap
                        waiting_axis, waiting_position = axis, position
                    elif started - waiting_since > 5:
                        raise ValueError("主臂连续 5 秒无法缩小同步误差，请检查是否被阻挡")
                else:
                    waiting_since, best_gap = None, float("inf")
                    waiting_axis, waiting_position = None, None
                self.check()
                self.send(target.tolist(), self.check)
                self.report({"phase": "tracking", **status,
                             "policy_speed_scale": policy_speed_scale(gap), "updated_at": started})
                if time.monotonic() - started > .25:
                    raise ValueError("主臂同步更新超时")
                # Work consumes the current 20 ms slot; never add another full period
                # after I/O or burst-replay missed slots.
                next_tick = max(next_tick + .02, time.monotonic())
        except (MirrorStoppedError, JogStopped, InterventionRequestedError):
            pass
        except Exception as exc:
            self.cancel()
            self.failed(str(exc) or type(exc).__name__)
