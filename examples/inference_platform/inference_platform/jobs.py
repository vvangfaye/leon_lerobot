"""A bounded server-owned single trial, separate from browser-supervised jobs."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable

from .jog import JogJob, JogStopped


class SingleDeadlineReached(JogStopped):
    """Normal completion of a server-timed single trial, never a task-success label."""


class SingleInferenceJob(JogJob):
    """The server owns this duration; browser visibility/heartbeats do not extend it."""

    def __init__(self, duration: float) -> None:
        if not math.isfinite(duration) or not 0 < duration <= 600:
            raise ValueError("Single trial duration must be positive and at most 600 seconds")
        super().__init__("single")
        self.duration = float(duration)
        self.deadline = self.created + self.duration
        self.monitor_stop = threading.Event()
        self.monitor_thread: threading.Thread | None = None
        self.hold_error: str | None = None

    def heartbeat(self) -> None:
        # Heartbeats neither admit nor extend a server-owned trial.
        pass

    def check(self) -> None:
        with self.lock:
            if self.cancel.is_set():
                raise JogStopped("已请求停止")
            if time.monotonic() >= self.deadline:
                raise SingleDeadlineReached("单集运行时长已到，机械臂保持当前位置")

    def wait_for_browser(self) -> None:
        self.check()

    def start_monitor(self, stop_motion: Callable[[str], None]) -> None:
        """Hold independently while the execution thread may await read-only prediction."""
        if self.monitor_thread is not None:
            raise RuntimeError("Single trial deadline monitor already started")

        def monitor() -> None:
            while not self.monitor_stop.is_set():
                remaining = self.deadline - time.monotonic()
                if self.cancel.is_set() or remaining <= 0:
                    if not self.monitor_stop.is_set():
                        stop_motion("stop" if self.cancel.is_set() else "deadline")
                    return
                self.monitor_stop.wait(min(0.02, remaining))

        self.monitor_thread = threading.Thread(
            target=monitor, name=f"single-deadline-{self.id[:8]}", daemon=True
        )
        self.monitor_thread.start()

    def stop_monitor(self) -> None:
        self.monitor_stop.set()

    def join_monitor(self, timeout: float = 4.0) -> bool:
        thread = self.monitor_thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def snapshot(self) -> dict:
        result = super().snapshot()
        result.update(
            browser_supervised=False,
            duration=self.duration,
            remaining_seconds=round(max(0.0, self.deadline - time.monotonic()), 2),
        )
        return result
