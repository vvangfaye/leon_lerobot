"""Drive the Code Policy harness on the real robot from the command line.

The service (``examples/inference_platform/run.py --code-origin``) owns the robot. This script is
the operator side: it installs a program, starts a run, saves the observation frames, submits the
decisions and confirms completion. Nothing moves without a ``run_code`` decision.

A decision belongs to one observation and expires with it (120 s at most). The runtime also takes
a fresh capture before acting and discards a decision when the wrist image changed, so ``run``
submits each phase as soon as an observation is published and retries against the newest one.
``wait --reason`` asks for a fresh observation instead of acting, which restarts the window while
the operator is still measuring; a run that is left alone for 120 s ends as a timeout.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from tray_scene import SafetyCertificate, TrayScene

BASE = "http://127.0.0.1:7862"
ROOT = Path(__file__).resolve().parents[2]
PROGRAM = ROOT / "outputs/robot_harness/code_policy/body.json"
BACKUP = ROOT / "outputs/robot_harness/code_policy/body.ep81.json"
PHASES = ("approach", "grasp", "lift", "transfer", "place", "release", "retract")
# The harness only accepts its own stage names (inference_platform.robot_harness.STAGES).
STAGE_OF = {
    "approach": "locating",
    "grasp": "grasping",
    "lift": "transporting",
    "transfer": "transporting",
    "place": "placing",
    "release": "placing",
    "retract": "verifying",
}
FACTS = ("object_held", "object_supported", "in_target", "pose_acceptable", "gripper_released", "gripper_clear")
# The facts the runtime requires before it runs each phase, with the remaining facts as observed.
EVALUATION = {
    "approach": {"object_held": False, "object_supported": True, "in_target": False, "pose_acceptable": True, "gripper_released": True, "gripper_clear": True},
    "grasp": {"object_held": False, "object_supported": True, "in_target": False, "pose_acceptable": True, "gripper_released": True, "gripper_clear": True},
    "lift": {"object_held": True, "object_supported": False, "in_target": False, "pose_acceptable": True, "gripper_released": False, "gripper_clear": False},
    "transfer": {"object_held": True, "object_supported": False, "in_target": False, "pose_acceptable": True, "gripper_released": False, "gripper_clear": False},
    "place": {"object_held": True, "object_supported": False, "in_target": False, "pose_acceptable": True, "gripper_released": False, "gripper_clear": False},
    "release": {"object_held": False, "object_supported": True, "in_target": True, "pose_acceptable": True, "gripper_released": False, "gripper_clear": False},
    "retract": {"object_held": False, "object_supported": True, "in_target": True, "pose_acceptable": True, "gripper_released": True, "gripper_clear": True},
}
FINISH = {"object_held": False, "object_supported": True, "in_target": True, "pose_acceptable": True, "gripper_released": True, "gripper_clear": True}


def next_phase(policy_chunks: int) -> str | None:
    """The phase the harness will run next, or None once the program is exhausted."""
    return PHASES[policy_chunks] if 0 <= policy_chunks < len(PHASES) else None


def evaluation_for(phase: str, reason: str, confidence: float = 0.9) -> dict:
    """The evaluation a ``run_code`` decision carries for a phase."""
    if phase not in EVALUATION:
        raise ValueError(f"unknown phase {phase}")
    return {**EVALUATION[phase], "stage": STAGE_OF[phase], "failure": "none", "confidence": confidence, "reason": reason}


def finish_evaluation(reason: str, confidence: float = 0.88) -> dict:
    return {**FINISH, "stage": "complete", "failure": "none", "confidence": confidence, "reason": reason}


def decision_body(run_id: str, observation_id: str, action: str, evaluation: dict, chunks: int = 1) -> dict:
    return {"run_id": run_id, "observation_id": observation_id, "action": action, "chunks": chunks, "evaluation": evaluation}


def start_body(revision: str, digest: str, *, timeout: float = 120.0, duration: float = 600.0) -> dict:
    return {
        "revision": revision,
        "task_id": "body",
        "duration": duration,
        "record": False,
        "executor": "code",
        "program_sha256": digest,
        "options": {"mode": "agent", "chunks_per_step": 1, "decision_timeout_s": timeout},
    }


@dataclass(frozen=True)
class Reconciliation:
    status: str
    verified: tuple[str, ...]
    observation: dict | None = None


class StageError(RuntimeError):
    def __init__(self, phase: str, status: str):
        self.phase, self.status = phase, status
        super().__init__(f"{phase}: {status}")


def reconcile(run_id: str, digest: str, events: list[dict], phase: str) -> Reconciliation:
    if not events or any(e.get("run_id") != run_id for e in events):
        return Reconciliation("unknown_run", ())
    start = events[0]
    if start.get("event") != "start" or start.get("program", {}).get("sha256") != digest:
        return Reconciliation("unknown_program", ())
    verified: list[str] = []
    active = None
    observation = None
    discarded = False
    finished = None
    for e in events[1:]:
        kind = e["event"]
        if kind == "code_stage_start":
            if active is not None or e["phase"] != next_phase(len(verified)):
                return Reconciliation("unknown_sequence", tuple(verified))
            active = e["phase"]
            discarded = False
        elif kind == "code_stage_verified_position":
            if active != e["phase"]:
                return Reconciliation("unknown_sequence",tuple(verified))
            verified.append(active)
            active = None
        elif kind == "observation" and observation is None and verified and verified[-1] == phase and active is None:
            observation = e
        elif kind == "decision_discarded":
            discarded = e.get("reason") == "scene_changed"
        elif kind == "finish":
            finished = e
    if phase in verified:
        status = "verified" if observation else "verified_no_observation"
    elif finished and active:
        status = ("retract_failed" if active == "retract" else
                  "stage_timeout" if "到位超时" in finished.get("reason","") else "stage_aborted")
    elif finished:
        status = "closed_before_stage"
    else:
        status = "executing" if active else "scene_changed" if discarded else "not_started"
    return Reconciliation(status, tuple(verified), observation)


class Client:
    """Thin JSON client for the local service."""


    def __init__(self, base: str = BASE) -> None:
        self.base = base

    def call(self, method: str, path: str, body: dict | None = None, *, raw: bool = False):
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            self.base + path, data=data, method=method,
            headers={"Content-Type": "application/json", "X-Platform-Request": "1"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
        return payload if raw else json.loads(payload)

    def post(self, path: str, body: dict):
        """POST, returning None and printing the server's message on an HTTP error."""
        try:
            return self.call("POST", path, body)
        except urllib.error.HTTPError as exc:
            print("HTTP", exc.code, exc.read().decode()[:300])
            return None

    def harness(self) -> dict | None:
        return self.call("GET", "/api/harness").get("harness")

    def wait_pending(self, timeout: float = 90.0) -> dict | None:
        """The harness state once it awaits a decision, or None when the run ended or timed out."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.harness()
            if state is None or state.get("closed"):
                return None
            if state.get("pending") and state.get("phase") != "executing":
                return state
            time.sleep(0.3)
        return None

    def save_frames(self, state: dict, directory: Path) -> None:
        pending = state["pending"]
        directory.mkdir(parents=True, exist_ok=True)
        roles = {item["id"]: item.get("role", item["id"]) for item in self.call("GET", "/api/devices")["devices"]}
        for key, url in (pending.get("frames") or {}).items():
            (directory / f"{roles.get(key, key)}.jpg").write_bytes(self.call("GET", url, raw=True))
        (directory / "observation.json").write_text(json.dumps(pending, ensure_ascii=False, indent=1))
        print("frames", pending["observation_id"], "->", directory, "state", [round(v, 5) for v in pending["state"]],
              "next", (pending.get("next_stage") or {}).get("phase"))

    def arm_state(self, arm: str = "can1") -> np.ndarray:
        """Measured joints and jaw opening of an arm, read from the device list."""
        for item in self.call("GET", "/api/devices")["devices"]:
            if item["id"] == arm:
                sample = item["sample"]
                return np.array(sample["joint_radians"] + [sample["gripper_m"]], dtype=float)
        raise ValueError(f"arm {arm} is not in the device list")

    def camera_frame(self, role: str, path: Path) -> Path:
        """Save the current preview frame of the camera with this role."""
        devices = self.call("GET", "/api/devices")
        for item in devices["devices"]:
            if item["kind"] == "camera" and item.get("role") == role:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(self.call("GET", f"/api/devices/frame?id={item['id']}&revision={devices['revision']}", raw=True))
                return path
        raise ValueError(f"camera {role} is not in the device list")

    def start(self, *, timeout: float = 120.0, duration: float = 600.0) -> bool:
        revision = self.call("GET", "/api/harness")["inference"]["revision"]
        digest = hashlib.sha256(PROGRAM.read_bytes()).hexdigest()
        return self.post("/api/harness/start", start_body(revision, digest, timeout=timeout, duration=duration)) is not None

    def start_owned(self, digest: str, *, timeout: float, duration: float) -> str:
        revision = self.call("GET", "/api/harness")["inference"]["revision"]
        status = self.post("/api/harness/start", start_body(revision,digest,timeout=timeout,duration=duration)) or {}
        harness = status.get("harness") or {}
        if not harness.get("run_id") or (harness.get("program") or {}).get("sha256") != digest:
            raise StageError("start", "unverified_start_receipt")
        return harness["run_id"]

    def events_for(self, run_id: str) -> list[dict]:
        if not run_id.isalnum():
            raise StageError("read", "invalid_run_id")
        path = ROOT / "outputs/robot_harness/runs" / run_id / "events.jsonl"
        try:
            # A concurrently appended partial line is not evidence.
            raw = path.read_bytes().split(b"\n")[:-1]
            return [json.loads(line) for line in raw]
        except (OSError, ValueError) as exc:
            raise StageError("read","unknown_event_history") from exc

    def owned(self, run_id: str, digest: str) -> dict:
        state = self.harness() or {}
        if state.get("run_id") != run_id or (state.get("program") or {}).get("sha256") != digest:
            raise StageError("identity","unknown_run_or_program")
        return state

    def execute_verified(self, phase: str, expected_run: str, digest: str, *, observation_id: str,
                         facts: dict | None, certificate: SafetyCertificate, scene: TrayScene,
                         part_id: str = "body", timeout: float = 65.) -> dict:
        """Strict v1 entry. Recheck the exact ticket after any startup/event-log wait."""
        from inference_platform.code_policy import CODE_TASKS, REQUIREMENTS
        from tray_scene import SafetyCertificate

        if (not observation_id or not isinstance(facts, dict) or set(facts) != set(FACTS)
                or any(type(v) is not bool for v in facts.values())
                or any(facts[k] is not v for k, v in REQUIREMENTS[phase].items())):
            raise StageError(phase, "missing or incompatible bound visual facts")
        if not isinstance(certificate, SafetyCertificate) or not isinstance(part_id, str) or part_id not in CODE_TASKS:
            raise StageError(phase, "missing safety certificate or unsupported part")

        def verify(pending: dict) -> None:
            if (pending.get("run_id") != expected_run or pending.get("observation_id") != observation_id
                    or (pending.get("next_stage") or {}).get("phase") != phase):
                raise StageError(phase, "stale observation")
            try:
                certificate.assert_valid(scene, program_sha256=digest, part_id=part_id, phase=phase,
                                         run_id=expected_run, observation_id=observation_id,
                                         start_state=pending.get("state"))
            except ValueError as exc:
                raise StageError(phase, str(exc)) from exc

        state = self.owned(expected_run, digest)
        if state["program"].get("task_id", "body") != part_id:
            raise StageError(phase, "task_id does not match certified part")
        verify(state.get("pending") or {})
        return self.execute_until(phase, expected_run, digest, timeout=timeout, facts=dict(facts),
                                  expected_observation=observation_id, before_submit=verify)

    def execute_until(self, phase: str, expected_run: str, digest: str, *, timeout: float = 65.,
                      expected_observation: str | None = None, reason: str | None = None, facts: dict | None = None,
                      before_submit: Callable[[dict], None] | None = None) -> dict:
        """One submission per observation. Only an explicit discard permits a new submission."""
        now = time.monotonic()
        deadline = now + timeout
        start_grace = now + min(2.0, timeout)
        submitted = None
        while time.monotonic() < deadline:
            state = self.owned(expected_run,digest)
            try:
                events = self.events_for(expected_run)
            except StageError as exc:
                if (exc.status == "unknown_event_history" and submitted is None
                        and not state.get("closed") and time.monotonic() < start_grace):
                    time.sleep(.05)
                    continue
                raise
            if not events and submitted is None and not state.get("closed") and time.monotonic() < start_grace:
                time.sleep(.05)
                continue
            result = reconcile(expected_run,digest,events,phase)
            if result.status == "verified":
                return result.observation
            if result.status not in ("not_started","executing","scene_changed","verified_no_observation"):
                raise StageError(phase,result.status)
            if state.get("closed"):
                raise StageError(phase,result.status)
            pending = state.get("pending") or {}
            obs = pending.get("observation_id")
            if submitted and any(e.get("event")=="decision_discarded" and e.get("reason")=="scene_changed"
                                 and e.get("observation_id")==submitted for e in events):
                if expected_observation:
                    raise StageError(phase,"scene_changed")
                if obs and obs != submitted:
                    submitted = None
            if submitted is None and obs and result.status in ("not_started","scene_changed"):
                if (next_phase(len(result.verified)) != phase or (pending.get("next_stage") or {}).get("phase") != phase
                    or pending.get("run_id") != expected_run):
                    raise StageError(phase,"unexpected_phase")
                if expected_observation and obs != expected_observation:
                    raise StageError(phase,"scene_changed")
                submitted = obs
                if any(e.get("event")=="decision" and e.get("decision",{}).get("observation_id")==obs
                       for e in events):
                    continue
                if facts is None:
                    evaluation=evaluation_for(phase,reason or f"checked {phase}")
                else:
                    if not expected_observation or set(facts)!=set(FACTS) or any(type(v) is not bool for v in facts.values()):
                        raise StageError(phase,"missing bound visual facts")
                    evaluation = dict(facts, stage=STAGE_OF[phase], failure="none", confidence=.9,
                                      reason=reason or f"checked {phase}")
                if before_submit is not None:
                    before_submit(pending)
                body = decision_body(expected_run,obs,"run_code",evaluation)
                try:
                    self.post("/api/harness/decision",body)
                except (OSError,TimeoutError):
                    pass  # Resolve the receipt from the event log, never blindly replay.
            time.sleep(.025)
        raise StageError(phase,"unverified_receipt" if submitted else "not_started")

    def run_phase(self, phase: str, reason: str, attempts: int = 6, settle: float = 4.0) -> bool:
        """Drive an explicitly requested phase, requiring a verified endpoint observation."""
        state=self.wait_pending()
        if not state or next_phase(state.get("policy_chunks",-1))!=phase:
            return False
        digest=(state.get("program") or {}).get("sha256")
        if not digest:
            return False
        try:
            self.execute_until(phase,state["run_id"],digest,timeout=max(65.,attempts*settle),reason=reason)
        except StageError as exc:
            print(exc)
            return False
        return True

    def confirm(self, reason: str, attempts: int = 8, *, expected_run: str | None = None, digest: str | None = None,
                observed_facts: Callable[[dict], dict | None] | None = None) -> dict | None:
        """Submit one completion confirmation against a fresh observation."""
        for attempt in range(1, attempts + 1):
            state = self.wait_pending()
            if state is None:
                print("no pending observation")
                return None
            if expected_run and (state.get("run_id") != expected_run or (state.get("program") or {}).get("sha256") != digest):
                raise StageError("finish","unknown_run")
            observation_id = state["pending"]["observation_id"]
            if observed_facts is not None:
                facts = observed_facts(state["pending"])
                if not isinstance(facts, dict) or set(facts) != set(FACTS) or any(facts[k] is not v for k, v in FINISH.items()):
                    raise StageError("finish", "missing bound completion facts")
                evaluation = dict(facts, stage="complete", failure="none", confidence=.88, reason=reason)
            else:
                evaluation = finish_evaluation(reason)
            body = decision_body(state["run_id"], observation_id, "finish", evaluation)
            if self.post("/api/harness/decision", body) is None:
                return None
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                time.sleep(0.3)
                now = self.harness() or {}
                if expected_run and (now.get("run_id")!=expected_run or (now.get("program") or {}).get("sha256")!=digest):
                    raise StageError("finish","unknown_run")
                if now.get("closed") or (now.get("pending") or {}).get("observation_id") != observation_id:
                    print("finish accepted on attempt", attempt, "closed" if now.get("closed") else "new observation")
                    return now
            print("finish not acknowledged after attempt", attempt)
        return None

    def observe(self, reason: str, attempts: int = 6) -> dict | None:
        """Ask for a fresh observation instead of acting, which restarts the decision window.

        The evaluation repeats what the driver reported for the phase the harness has reached; it is
        not a new visual judgement, and nothing moves.
        """
        for attempt in range(1, attempts + 1):
            state = self.wait_pending()
            if state is None:
                print("no pending observation")
                return None
            observation_id = state["pending"]["observation_id"]
            index = state.get("policy_chunks", 0)
            reached = PHASES[index - 1] if index else PHASES[0]
            body = decision_body(state["run_id"], observation_id, "observe", evaluation_for(reached, reason))
            if self.post("/api/harness/decision", body) is None:
                return None
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                time.sleep(0.3)
                now = self.harness() or {}
                if now.get("closed") or (now.get("pending") or {}).get("observation_id") != observation_id:
                    print("observation refreshed on attempt", attempt)
                    return now
            print("observe not acknowledged after attempt", attempt)
        return None

    def move_home(self, kind: str = "park", *, timeout: float = 180.0) -> bool:
        """Fold the arm with the service's park (or send it home) while renewing the job's lease.

        The arm has no holding torque once its joints are disabled, so ``park`` (fold, then disable)
        is the way to leave it. ``home`` keeps the arm enabled.
        """
        status = self.call("GET", "/api/inference")
        body = {"revision": status["revision"], "return_ui_version": 3 if kind == "park" else 2, "settings": {}}
        if kind == "park":
            body["park_arms"] = {"can1": "right_follower"}
        status = self.post(f"/api/inference/{kind}", body)
        if status is None:
            return False
        job = status["job"]
        last, deadline = None, time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.post("/api/inference/heartbeat", {"job": job["id"]})
            time.sleep(0.4)
            job = self.call("GET", "/api/inference")["job"]
            if job["message"] != last:
                print(job["phase"], job["message"], flush=True)
                last = job["message"]
            if not job.get("active") or job["phase"] in ("done", "error", "stopped"):
                break
        print("finished:", job["phase"], job["message"])
        return job["phase"] == "done"


def install(path: Path) -> None:
    if not BACKUP.exists():
        shutil.copy2(PROGRAM, BACKUP)
        print("backed up", PROGRAM.name, "->", BACKUP.name)
    shutil.copy2(path, PROGRAM)
    print("installed", path, "digest", hashlib.sha256(PROGRAM.read_bytes()).hexdigest())


def restore() -> None:
    if BACKUP.exists():
        shutil.copy2(BACKUP, PROGRAM)
        print("restored", PROGRAM.name, "digest", hashlib.sha256(PROGRAM.read_bytes()).hexdigest())
    else:
        print("no backup to restore")


def status(client: Client) -> None:
    state = client.harness()
    if state is None:
        inference = client.call("GET", "/api/harness")["inference"]
        print("no harness running; inference", {k: inference.get(k) for k in ("phase", "job", "revision") if k in inference})
        return
    print(json.dumps({k: state.get(k) for k in ("run_id", "phase", "outcome", "reason", "policy_chunks", "steps", "closed")}, ensure_ascii=False))
    pending = state.get("pending") or {}
    print("pending", pending.get("observation_id"), "next", (pending.get("next_stage") or {}).get("phase"),
          "state deg", [round(v, 2) for v in (pending.get("state") or [])[:7]], "jaw", round((pending.get("state") or [0] * 8)[7], 4))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("install").add_argument("path", type=Path)
    sub.add_parser("restore")
    sub.add_parser("status")
    sub.add_parser("stop")
    sub.add_parser("park", help="fold the arm and disable its joints and gripper")
    sub.add_parser("home", help="return to the task start and stay enabled")
    p = sub.add_parser("frames"); p.add_argument("directory", type=Path)
    p = sub.add_parser("start"); p.add_argument("--timeout", type=float, default=120.0); p.add_argument("--duration", type=float, default=600.0)
    p = sub.add_parser("wait"); p.add_argument("--seconds", type=float, default=120.0)
    p.add_argument("--reason", default=None, help="keep the run alive this long by asking for fresh observations")
    for name in ("run", "finish"):
        p = sub.add_parser(name)
        p.add_argument("--reason", required=True)
        p.add_argument("--frames", type=Path, default=None)
        if name == "run":
            p.add_argument("phases", nargs="+", choices=PHASES)
    args = parser.parse_args()
    client = Client(args.base)
    if args.command == "install":
        install(args.path)
        return
    if args.command == "restore":
        restore()
        return
    if args.command == "status":
        status(client)
    elif args.command == "frames":
        state = client.harness() or {}
        if state.get("pending"):
            client.save_frames(state, args.directory)
        else:
            print("no pending observation")
    elif args.command == "start":
        print("started" if client.start(timeout=args.timeout, duration=args.duration) else "start failed")
    elif args.command == "wait":
        if args.reason is None:
            state = client.wait_pending(args.seconds)
            print("pending" if state else "no pending observation")
        else:
            # The decision window is 120 s at most; a refresh every minute keeps the run open.
            deadline = time.monotonic() + args.seconds
            while time.monotonic() < deadline:
                state = client.observe(args.reason)
                if state is None or state.get("closed"):
                    break
                time.sleep(min(60.0, max(0.0, deadline - time.monotonic())))
            status(client)
    elif args.command == "stop":
        state = client.harness()
        print(client.post("/api/harness/stop", {"run_id": state["run_id"]}) if state else "no harness running")
    elif args.command in ("park", "home"):
        if not client.move_home(args.command):
            sys.exit(1)
    elif args.command == "run":
        state = client.harness()
        if state is None or state.get("closed"):
            client.start()
            print("started a new run")
        for phase in args.phases:
            if not client.run_phase(phase, args.reason):
                break
        state = client.wait_pending()
        if state is not None:
            if args.frames is not None:
                client.save_frames(state, args.frames)
            status(client)
        else:
            print("no pending observation at the end")
    elif args.command == "finish":
        for _ in range(4):
            state = client.confirm(args.reason)
            if state is None or state.get("closed"):
                break
        state = client.harness()
        if state is not None:
            print("phase", state.get("phase"), "outcome", state.get("outcome"), "reason", state.get("reason"), "steps", state.get("steps"))
            if args.frames is not None and state.get("pending"):
                client.save_frames(state, args.frames)


if __name__ == "__main__":
    main()
