"""Explicit, interruptible policy/human ownership for a single right arm."""

from __future__ import annotations

import copy
import threading
import time

import numpy as np

from .jog import JogStopped


class InterventionRequestedError(Exception):
    """Discard a policy result or unexecuted chunk after a takeover request."""


class InterventionSession:
    def __init__(self, leader: str = "can3", *, master_sync: bool = False) -> None:
        self.lock = threading.RLock()
        self.leader = leader
        self.source = self.requested = "policy"
        self.phase = "starting" if master_sync else "policy"
        self.master_sync = master_sync
        self.sync_status = {"enabled": master_sync, "phase": "waiting" if master_sync else "off"}
        self.generation = 0
        self.heartbeat_at = time.monotonic()
        self.events = [{"id": 0, "source": "policy", "at": time.monotonic(), "reason": "episode_start"}]
        self.leader_touched = False

    def request(self, source: str) -> bool:
        if source not in ("human", "policy"):
            raise ValueError("接管目标必须为 human 或 policy")
        with self.lock:
            if source == self.requested:
                return False
            if self.phase not in ("policy", "human"):
                raise ValueError("正在切换控制，请等待完成或停止")
            self.requested = source
            self.generation += 1
            self.heartbeat_at = time.monotonic()
            return True

    def heartbeat(self) -> None:
        with self.lock:
            self.heartbeat_at = time.monotonic()

    def check_human_lease(self) -> None:
        with self.lock:
            if time.monotonic() - self.heartbeat_at > 1.5:
                raise JogStopped("人工接管页面心跳中断，已停止本集")

    def check_policy(self) -> None:
        with self.lock:
            if self.requested != "policy" or self.source != "policy":
                raise InterventionRequestedError()

    def transition(self, source: str, phase: str, reason: str, **details: object) -> dict:
        with self.lock:
            self.source, self.phase = source, phase
            event = {"id": len(self.events), "source": source, "at": time.monotonic(), "reason": reason, **details}
            self.events.append(event)
            return copy.deepcopy(event)

    def control_at(self, at: float) -> dict:
        with self.lock:
            return copy.deepcopy(next((event for event in reversed(self.events) if event["at"] <= at), self.events[0]))

    def snapshot(self) -> dict:
        with self.lock:
            return {"enabled": True, "leader": self.leader, "phase": self.phase,
                    "requested": self.requested, "segment_id": self.events[-1]["id"],
                    "interventions": sum(event["source"] == "human" for event in self.events),
                    "master_sync": copy.deepcopy(self.sync_status)}

    def update_sync(self, status: dict) -> None:
        with self.lock:
            self.sync_status = {"enabled": self.master_sync, **status}


class RelativeTakeover:
    """Keep the first human target at the held follower pose, including grip force target."""

    def __init__(self, leader: list, follower: list, limits: np.ndarray) -> None:
        self.leader = np.asarray(leader, dtype=float).copy()
        self.follower = np.asarray(follower, dtype=float).copy()
        self.limits = np.asarray(limits, dtype=float).copy()
        if self.leader.shape != (8,) or self.follower.shape != (8,) or self.limits.shape != (7, 2):
            raise ValueError("人工接管需要七关节与夹爪的完整反馈")
        if not np.isfinite(self.leader).all() or not np.isfinite(self.follower).all():
            raise ValueError("人工接管反馈含无效数值")

    def target(self, leader: list) -> tuple[np.ndarray, bool]:
        point = np.asarray(leader, dtype=float)
        if point.shape != (8,) or not np.isfinite(point).all():
            raise ValueError("主臂反馈无效")
        requested = self.follower + point - self.leader
        result = np.r_[np.clip(requested[:7], self.limits[:, 0], self.limits[:, 1]), np.clip(requested[7], 0, .09)]
        return result, bool(np.any(result != requested))
