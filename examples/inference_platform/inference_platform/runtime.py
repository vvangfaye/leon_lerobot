"""Policy lifecycle, closed-loop execution and cancellation, independent of HTTP."""

from __future__ import annotations

import copy
import json
import logging
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from uuid import uuid4

import numpy as np

from .async_policy import AsyncOptions, run_async
from .code_policy import ENTRY_TOLERANCE, CodeContract, CodeProgram
from .contracts import Contract, action_chunk_settings
from .experience import validate_experience_settings
from .intervention import InterventionRequestedError, InterventionSession, RelativeTakeover
from .jobs import SingleDeadlineReached, SingleInferenceJob
from .jog import JogJob, JogStopped
from .master_sync import MasterMirror, MirrorStoppedError, MirrorTracker
from .motion import home_target, plan
from .policy import make_policy_process
from .recording import Recording, output_path
from .robot_harness import HarnessOptions, HarnessSession
from .rtc import RTCOptions, run_rtc


class InferenceRuntime:
    def __init__(
        self,
        manager: object,
        policy_factory: Callable = make_policy_process,
        recorder_factory: Callable = Recording,
        task_start: dict | None = None,
    ) -> None:
        self.manager, self.policy_factory, self.recorder_factory = manager, policy_factory, recorder_factory
        self.task_start = copy.deepcopy(task_start)
        self.return_points: dict[str, list[float]] = {}
        self.lock = threading.RLock()
        self.revision = uuid4().hex
        self.policy = None
        self.contract = None
        self.job = None
        self.thread = None
        self.load_cancel = threading.Event()
        self.model_state, self.message = "empty", "选择 checkpoint 后即可加载模型；执行前确认本次使用的设备"
        self.device, self.record_path = "", ""
        self.model_log = ""
        self.inference_ms, self.chunks, self.started = None, 0, 0.0
        self.elapsed = 0.0
        self.last_action, self.commanded = None, False
        self.command_history = deque(maxlen=512)
        self.command_sequence = 0
        self.active_chunk_id: int | None = None
        self.active_chunk_commands: list[dict] = []
        self.recorder = None
        self.experience = None
        self.arms, self.cameras = {}, {}
        self.closed = False
        self.rtc_stats = {"enabled": False}
        self._rtc_executor = None
        self._rtc_future = None
        self.rtc_warmup_ms = []
        self._load_rtc_options = RTCOptions()
        self._load_async_options = AsyncOptions()
        self.async_stats = {"enabled": False}
        self._async_executor = None
        self._async_future = None
        self._load_task = ""
        self.intervention: InterventionSession | None = None
        self.intervention_pause = None
        self._predicting = False
        self.minimum_policy_observed_at = 0.
        self.master_sync: MasterMirror | None = None
        self.master_sync_error: str | None = None
        self.master_pause = None
        self.last_failure: dict | None = None
        self.failure_history: deque[dict] = deque(maxlen=10)
        self.diagnostics_root = Path(__file__).resolve().parents[3] / "outputs/inference_diagnostics"
        self._last_policy_request: dict | None = None
        self.harness: HarnessSession | None = None
        self.harness_output_root: Path | None = None

    def status(self) -> dict:
        with self.lock:
            job = self.job.snapshot() if self.job else None
            return {
                "version": 1,
                "revision": self.revision,
                "model_state": self.model_state,
                "checkpoint": str(self.contract.path) if self.contract else "",
                "model": self.contract.model_type if self.contract else None,
                "config": self.contract.config if self.contract else None,
                "action_chunk": dict(self.contract.action_chunk) if self.contract else None,
                "camera_fallbacks": copy.deepcopy(self.contract.camera_fallbacks.sources) if self.contract else {},
                "device": self.device,
                "message": job["message"] if job and job["active"] else self.message,
                "job": job,
                "chunks": self.chunks,
                "inference_ms": self.inference_ms,
                "elapsed": round(time.monotonic() - self.started, 1)
                if job and job["active"]
                else self.elapsed,
                "record_path": self.record_path,
                "record_frames": self.recorder.frames if self.recorder else 0,
                "rtc": dict(self.rtc_stats),
                "async": copy.deepcopy(self.async_stats),
                "rtc_warmup_ms": list(self.rtc_warmup_ms),
                "experience": self.experience.snapshot() if self.experience else None,
                "intervention": self.intervention.snapshot() if self.intervention else None,
                "last_failure": copy.deepcopy(self.last_failure),
                "failure_history": copy.deepcopy(list(self.failure_history)),
                "harness": self.harness.snapshot() if self.harness else None,
            }

    def _policy_available(self) -> bool:
        if self.policy is None or getattr(self.policy, "closed", False):
            return False
        alive = getattr(self.policy, "is_alive", None)
        return bool(alive()) if callable(alive) else True

    def _remember_failure(self, message: str, trace: str, motion_violation: dict | None = None) -> None:
        """Persist only after motor hold, so diagnostics cannot delay stopping."""
        failure = {
            "time": time.time(), "job_id": self.job.id, "operation": self.job.identity,
            "message": message, "traceback": trace,
            "checkpoint": str(self.contract.path) if self.contract else None,
            "model_log": self.model_log,
            "async": copy.deepcopy(self.async_stats),
        }
        if motion_violation is not None:
            details = copy.deepcopy(motion_violation)
            index = details.get("arm_index")
            if type(index) is int and 0 <= index < len(self.arms):
                details["arm_side"], details["arm_channel"] = list(self.arms.items())[index]
            failure["motion_violation"] = details
        try:
            self.diagnostics_root.mkdir(parents=True, exist_ok=True)
            path = self.diagnostics_root / f"{self.job.id}.json"
            if self._last_policy_request is not None:
                request = self._last_policy_request
                arrays = {"state": request["state"], "task": np.asarray(request["task"])}
                arrays.update(request["images"])
                if request.get("action_prefix") is not None:
                    arrays["action_prefix"] = request["action_prefix"]
                observation = path.with_suffix(".npz")
                with observation.open("wb") as stream:
                    np.savez_compressed(stream, **arrays)
                failure["observation"] = str(observation)
            failure["path"] = str(path)
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(failure, ensure_ascii=False, indent=2) + "\n")
            temporary.replace(path)
        except Exception as exc:
            failure["diagnostic_error"] = str(exc)
        with self.lock:
            self.last_failure = failure
            self.failure_history.append(copy.deepcopy(failure))
        if "motion_violation" in failure:
            logging.getLogger(__name__).error(
                "Rejected joint motion: %s", json.dumps(failure["motion_violation"], ensure_ascii=False)
            )
        logging.getLogger(__name__).error("Inference job %s failed: %s\n%s", self.job.id, message, trace)

    def _idle(self, revision: str) -> None:
        if self.closed or revision != self.revision:
            raise ValueError("运行状态已变化，请刷新后重试")
        if self.thread and self.thread.is_alive():
            raise ValueError("正在加载、执行或保存，请等待完成或停止")
        if self.job and self.job.snapshot()["recovery"]:
            raise ValueError("上次停止未确认，请现场处理后重启平台")

    def load(self, settings: dict, revision: str) -> None:
        with self.lock:
            self._idle(revision)
            contract = Contract(settings["path"], settings)
            rtc_options = self._rtc_options(settings, contract)
            async_options = AsyncOptions.from_settings(settings, contract)
            with self.manager.lock:
                self.manager._jog_idle()
            # Loading weights neither opens hardware nor sends commands.
            # Bind only at execution, where the current roles and feedback matter.
            self.contract = contract
            self._load_rtc_options = rtc_options
            self._load_async_options = async_options
            self.async_stats = {"enabled": async_options.enabled, "mode": async_options.mode}
            self._load_task = settings.get("task", "warmup")
            self.rtc_warmup_ms = []
            self.revision, self.model_state = uuid4().hex, "loading"
            self.message = f"正在本机加载 {contract.model_type} 权重与 checkpoint 预处理器…"
            self.load_cancel.clear()
            self.thread = threading.Thread(target=self._load, daemon=True, name="policy-load")
            self.thread.start()

    def _load(self) -> None:
        def check() -> None:
            if self.load_cancel.is_set():
                raise JogStopped("模型加载已取消")

        try:
            if self.policy:
                self.policy.close()
            self.policy = self.policy_factory(str(self.contract.path))
            result = self.policy.load(check)
            self.model_log = str(result.get("log") or getattr(self.policy, "log_path", "") or "")
            if self._load_rtc_options.enabled or self.contract.model_type == "fastwam":
                # Warm both the ordinary first chunk and the guided continuation
                # without connecting or sending anything to hardware.
                self.message = "正在预热模型，不向机械臂发送动作…"
                images = {
                    key: np.zeros((*self.contract.raw["input_features"][key]["shape"][1:], 3), dtype=np.uint8)
                    for key in self.contract.cameras
                }
                request = {
                    "op": "predict",
                    "state": np.zeros(self.contract.dim, dtype=np.float32),
                    "images": images,
                    "task": self._load_task,
                    **self.contract.prediction_options(),
                }
                if self._load_rtc_options.enabled:
                    request.update(rtc=self._load_rtc_options.policy_config(), prefix=None, inference_delay=0)
                first = self.policy.call(request, check)
                actions = self.contract.actions(first["actions"])
                if self._load_rtc_options.enabled:
                    prefix = actions[: self._load_rtc_options.horizon]
                    second = self.policy.call(
                        {**request, "prefix": prefix, "inference_delay": min(3, len(prefix))}, check
                    )
                    self.contract.actions(second["actions"])
                    self.rtc_warmup_ms = [first["inference_ms"], second["inference_ms"]]
                else:
                    self.inference_ms = first["inference_ms"]
                self.policy.call({"op": "reset"}, check)
            check()
            with self.lock:
                self.model_state, self.device = "ready", result["device"]
                self.message = f"{self.contract.model_type} 已加载；单集测试按时长运行，持续执行直到手动停止"
        except Exception as exc:
            if self.policy:
                self.policy.close()
                self.policy = None
            with self.lock:
                self.model_state, self.message = "error", str(exc)
        finally:
            with self.lock:
                self.revision = uuid4().hex

    def unload(self, revision: str) -> None:
        with self.lock:
            self._idle(revision)
            if self.policy:
                self.policy.close()
            self.policy, self.contract = None, None
            self.async_stats = {"enabled": False}
            self.model_state, self.message = "empty", "模型已卸载，显存已释放"
            self.revision = uuid4().hex

    @staticmethod
    def _rtc_options(settings: dict, contract: Contract) -> RTCOptions:
        if getattr(contract, "recap_metadata", None) is not None and settings.get("rtcEnabled"):
            raise ValueError("RECAP 首版请关闭 RTC")
        if contract.model_type != "pi05" and settings.get("rtcEnabled"):
            raise ValueError(f"{contract.model_type if contract.model_type != 'fastwam' else 'FastWAM'} 尚未接入 RTC，请关闭 RTC 后运行")
        return RTCOptions.from_settings(
            settings, contract.steps, int(contract.raw.get("rtc_training_max_delay", 0))
        )

    def start(self, kind: str, settings: dict, revision: str, *, program: CodeProgram | None = None) -> None:
        if kind not in ("single", "continuous", "home", "park", "harness", "code_harness"):
            raise ValueError("未知执行模式")
        if (kind == "code_harness") != (program is not None):
            raise ValueError("Code Policy 缺少已编译程序")
        with self.lock:
            self._idle(revision)
            harness_options = (
                HarnessOptions.parse(settings.get("harness", {})) if kind in ("harness", "code_harness") else None
            )
            if program and (harness_options.mode != "agent" or harness_options.allow_policy_retry
                            or settings.get("record")):
                raise ValueError("Code Policy 仅支持分段验收模式与内置日志")
            if program and not {"head", "right"} <= set(harness_options.required_live_roles):
                raise ValueError("Code Policy 需要头部与右腕同时作为验收证据")
            if harness_options and any(settings.get(key) for key in (
                "rtcEnabled", "asyncEnabled", "interventionEnabled", "masterSyncEnabled", "rlEnabled"
            )):
                raise ValueError("Harness 首版请关闭 RTC、异步、主臂同步、人工干预和 RL 采集")
            with self.manager.lock:
                self.manager._jog_idle()
                if self.manager.jog_job and self.manager.jog_job.snapshot()["recovery"]:
                    raise ValueError("微动异常未恢复，请检查实物后重启")
                status = self.manager.status()
                if not status["confirmed"]:
                    raise ValueError("请先核对并确认设备用途")
                master_sync_enabled = settings.get("masterSyncEnabled", False)
                if kind != "park" and not isinstance(master_sync_enabled, bool):
                    raise ValueError("主臂同步开关无效")
                align_master_on_home = kind == "home" and master_sync_enabled
                if program:
                    self.arms, self.cameras = CodeContract.bind(status)
                    intervention_enabled = False
                elif kind not in ("home", "park"):
                    if self.model_state != "ready" or self.policy is None:
                        raise ValueError("请先加载模型")
                    if not self._policy_available():
                        self.policy.close()
                        self.policy = None
                        self.model_state, self.message = "empty", "模型进程已退出，请重新加载模型"
                        self.revision = uuid4().hex
                        raise ValueError(self.message)
                    self._rtc_options(settings, self.contract)
                    async_options = AsyncOptions.from_settings(settings, self.contract)
                    if async_options != self._load_async_options:
                        raise ValueError("异步预取配置已变化，请重新加载模型")
                    if harness_options and async_options.enabled:
                        raise ValueError("Harness 首版需要重新加载同步推理模式")
                    rl_enabled = validate_experience_settings(settings, self.contract)
                    intervention_enabled = settings.get("interventionEnabled", False)
                    if not isinstance(intervention_enabled, bool):
                        raise ValueError("人工干预开关无效")
                    if intervention_enabled:
                        if not rl_enabled:
                            raise ValueError("人工干预采集需要开启 RL 经验保存")
                        leader = next((d for d in status["devices"] if d["id"] == "can3"), None)
                        if not leader or leader.get("role") != "right_leader" or leader.get("phase") != "ready":
                            raise ValueError("请连接右主臂 can3 并确认为右主臂，再开始人工干预采集")
                    previous_experience = self.experience
                    if rl_enabled and previous_experience:
                        previous = previous_experience.snapshot()
                        if previous["status"] == "saved" and previous["outcome"] == "unlabeled":
                            raise ValueError("请先标注上一集 RL 经验为成功或失败，再开始下一集")
                    if settings.get("path") != str(self.contract.path) or any(
                        settings.get(k) != v for k, v in self.contract.config.items()
                    ):
                        raise ValueError("页面配置与已加载模型不一致，请重新加载")
                    if settings.get("model", "pi05") != self.contract.model_type:
                        raise ValueError("页面模型类型已变化，请重新加载")
                    if action_chunk_settings(self.contract.raw, settings) != self.contract.action_chunk:
                        raise ValueError("预测或执行步数已变化，请重新加载模型后再执行")
                    if not isinstance(settings.get("task"), str) or not settings["task"].strip():
                        raise ValueError("请填写任务指令")
                    self.arms, self.cameras = self.contract.bind(status)
                    if rl_enabled:
                        if self.arms != {"right": "can1"}:
                            raise ValueError("RL 经验采集首版仅使用右从臂 can1")
                        settings = copy.deepcopy(settings)
                        settings["_rl_context"] = {
                            "arm_channels": list(self.arms.values()),
                            "arm_roles": {
                                d["id"]: d["role"] for d in status["devices"] if d["id"] in self.arms.values()
                            },
                        }
                        if intervention_enabled:
                            settings["_rl_context"]["leader_channel"] = "can3"
                            settings["_rl_context"]["master_sync"] = settings.get("masterSyncEnabled", False)
                    if settings.get("record"):
                        output_path(settings)
                else:
                    intervention_enabled = False
                    if kind == "park":
                        self.arms = {
                            d["role"]: d["id"] for d in status["devices"]
                            if d["kind"] == "arm" and d["role"].endswith(("_follower", "_leader"))
                        }
                        selected = {identity: role for role, identity in self.arms.items()}
                        if "_park_arms" in settings and settings["_park_arms"] != selected:
                            raise ValueError("收起的机械臂范围已变化，请刷新后重新确认")
                    else:
                        self.arms = {
                            d["role"].removesuffix("_follower"): d["id"]
                            for d in status["devices"]
                            if d["kind"] == "arm" and d["role"].endswith("_follower")
                        }
                    self.cameras = {}
                    self.return_points = {}
                    if kind == "home":
                        if not self.task_start or self.task_start.get("robot") != status["config"]["robot"]:
                            raise ValueError("未配置本任务的执行起点；不会改用收起位置")
                        count = {"nero": 7, "piper": 6}[status["config"]["robot"]]
                        for side in self.arms:
                            saved = self.task_start.get(side, {})
                            point = [*saved.get("joint_radians", []), saved.get("gripper_m")]
                            try:
                                point = np.asarray(point, dtype=float)
                            except (TypeError, ValueError):
                                raise ValueError(f"{side} 任务起点配置无效") from None
                            if point.shape != (count + 1,) or not np.isfinite(point).all() or not 0 <= point[-1] <= 0.1:
                                raise ValueError(f"{side} 任务起点配置无效")
                            self.return_points[side] = point.tolist()
                        if align_master_on_home:
                            if status["config"]["robot"] != "nero" or self.arms != {"right": "can1"}:
                                raise ValueError("回到起点时同步主臂仅支持 NERO 右从臂 can1")
                            leader = next((d for d in status["devices"] if d["id"] == "can3"), None)
                            if not leader or leader.get("role") != "right_leader" or leader.get("phase") != "ready":
                                raise ValueError("请连接右主臂 can3 并确认为右主臂，再回到起点并同步")
                self.intervention = (
                    InterventionSession(master_sync=master_sync_enabled)
                    if intervention_enabled or align_master_on_home else None
                )
                self.intervention_pause = None
                self.master_pause = None
                self.master_sync = None
                self.master_sync_error = None
                self._predicting = False
                self._last_policy_request = None
                self.minimum_policy_observed_at = 0.
                contract = CodeContract if program else self.contract
                if harness_options and contract.config != {"robot": "nero", "arms": "single", "space": "joint"}:
                    raise ValueError("Harness 首版仅支持 NERO 单臂关节空间")
                if harness_options and not set(harness_options.required_live_roles) <= {
                    contract.cameras[key] for key in self.cameras
                }:
                    raise ValueError("请连接 Harness 要求的实时相机；静态替代图不能用于验收")
                if kind in ("single", "harness", "code_harness"):
                    try:
                        duration = float(settings.get("duration", 60.0))
                    except (TypeError, ValueError):
                        duration = 60.0
                    if not 1.0 <= duration <= 600.0:
                        raise ValueError("运行时长需在 1-600 秒之间")
                    next_job = SingleInferenceJob(duration)
                else:
                    next_job = JogJob(kind)
                next_harness = (
                    HarnessSession(harness_options, next_job.id, settings["task"], contract.cameras,
                                   output_root=self.harness_output_root, program=program)
                    if harness_options else None
                )
                self.job, self.harness = next_job, next_harness
                self.job.message = "单集由服务器按时长执行…" if kind == "single" else "等待页面确认执行请求…"
                self.manager.motion_job = self.job
                self.revision = uuid4().hex
                self.inference_ms, self.chunks, self.started = None, 0, time.monotonic()
                self.last_action, self.commanded = None, False
                self.command_history.clear()
                self.command_sequence = 0
                self.active_chunk_id, self.active_chunk_commands = None, []
                self.recorder, self.record_path = None, ""
                self.rtc_stats = {"enabled": False}
                self.async_stats = {"enabled": self._load_async_options.enabled, "mode": self._load_async_options.mode}
                self.message = "等待页面确认执行请求…"
                self.thread = threading.Thread(
                    target=self._run,
                    args=(kind, copy.deepcopy(settings), status["config"]["robot"]),
                    daemon=True,
                    name="policy-execution",
                )
                if isinstance(self.job, SingleInferenceJob):
                    job = self.job
                    workers = {side: self.manager.workers[identity] for side, identity in self.arms.items()}
                    job.start_monitor(lambda reason: self._single_monitor_hold(job, workers, reason))
                self.thread.start()

    def _single_monitor_hold(self, job: SingleInferenceJob, workers: dict, reason: str) -> None:
        """Use the existing SDK owners; never hold a later execution session."""

        def guard() -> None:
            if self.job is not job or job.monitor_stop.is_set() or not job.snapshot()["active"]:
                raise JogStopped("单集结束监护请求已过期")

        try:
            guard()
            if self.master_sync:
                self.master_sync.cancel()
            # The SDK hold uses current feedback, not a policy target. End
            # sampling before that unrecorded control transition; save only
            # after the owner has confirmed the robot is held.
            with self.lock:
                recorder = self.recorder if self.job is job else None
            if recorder:
                recorder.stop.set()
            job.progress(
                "单集到时，正在保持机械臂…" if reason == "deadline" else "已请求停止，正在保持机械臂…"
            )
            preserve_grip = bool(self.harness and self.harness.program)
            pending = [worker.command("hold", preserve_grip if preserve_grip else None, guard)
                       for worker in workers.values()]
            if self.intervention and self.intervention.master_sync and self.intervention.leader_touched:
                pending.append(self.manager.workers[self.intervention.leader].command("leader_hold", None, guard))
            deadline = time.monotonic() + 3
            for future in pending:
                future.result(timeout=max(0.01, deadline - time.monotonic()))
        except JogStopped:
            # A canceled/old monitor must not become a fault of a newer session.
            pass
        except Exception as exc:
            job.hold_error = str(exc) or type(exc).__name__

    def label_experience(self, outcome: str, episode_id: str, revision: str) -> None:
        with self.lock:
            self._idle(revision)
            experience = self.experience
            if experience is None:
                raise ValueError("本次运行没有 RL 经验可标注")
            experience.label(outcome, episode_id)
            self.revision = uuid4().hex
            self.message = "RL 本集已标为成功" if outcome == "success" else "RL 本集已标为失败"

    def heartbeat(self, identity: str) -> None:
        with self.lock:
            if self.job and self.job.id == identity:
                self.job.heartbeat()
                if self.intervention:
                    self.intervention.heartbeat()

    def request_intervention(self, target: str, identity: str, revision: str) -> None:
        with self.lock:
            if revision != self.revision or not self.job or identity != self.job.id:
                raise ValueError("本集已变化，请刷新后重试")
            if not self.job.snapshot()["active"] or not self.intervention or not self.recorder:
                raise ValueError("当前没有运行中的人工干预采集")
            if self.intervention.request(target) and target == "human":
                self._intervention_transition("transition", "pausing", "human_request")
                if self.master_sync:
                    self.master_sync.cancel()
                    self.master_pause = self.manager.workers[self.intervention.leader].command("pause", None, self._check_base)
                # Queue the hold immediately, even if the execution thread is waiting for inference.
                worker = self.manager.workers[self.arms["right"]]
                self.intervention_pause = worker.command("pause", None, self._check_base)

    def stop(self) -> None:
        with self.lock:
            self.revision = uuid4().hex  # Reject delayed requests submitted before Stop.
            self.load_cancel.set()
            if self.job and self.job.snapshot()["active"]:
                self.job.cancel.set()
                if self.master_sync:
                    self.master_sync.cancel()
                    self.manager.workers[self.intervention.leader].command("leader_hold", None, lambda: None)
                self.message = "已请求停止，正在等待机械臂停稳并保存数据…"

    def _check(self) -> None:
        self._check_base()
        if self.intervention:
            self.intervention.check_policy()

    def _check_base(self) -> None:
        if self.master_sync_error:
            raise ValueError(f"主臂同步失败：{self.master_sync_error}")
        self.job.check()
        if self.recorder and self.recorder.error:
            raise ValueError(f"录制异常：{self.recorder.error}")
        for identity in [*self.arms.values(), *self.cameras.values()]:
            worker = self.manager.workers[identity]
            if worker.stop.is_set() or not self.manager.present(worker.info):
                raise ValueError("设备已断开或拔插")
        for identity in self.cameras.values():
            self.manager.workers[identity].capture()
        if self.intervention and self.intervention.source != "policy":
            self.intervention.check_human_lease()

    def _check_policy(self) -> None:
        # 预测期间不响应取消（让 RPC 跑完，避免残留响应与半截状态），只检测设备/录制异常。
        # 取消会在预测之后由 _check 捕获，模型因此始终保留，停止后可再次运行。
        if self.master_sync_error:
            raise ValueError(f"主臂同步失败：{self.master_sync_error}")
        if self.recorder and self.recorder.error:
            raise ValueError(f"录制异常：{self.recorder.error}")
        for identity in [*self.arms.values(), *self.cameras.values()]:
            worker = self.manager.workers[identity]
            if worker.stop.is_set() or not self.manager.present(worker.info):
                raise ValueError("设备已断开或拔插")
        for identity in self.cameras.values():
            self.manager.workers[identity].capture()

    def _commands(self, operation: str, values: dict | None = None, stopping: bool = False) -> dict:
        check = (lambda: None) if stopping else self._check
        futures = {
            side: self.manager.workers[identity].command(operation, (values or {}).get(side), check)
            for side, identity in self.arms.items()
        }
        result, errors = {}, []
        deadline = time.monotonic() + (8 if operation in ("prepare", "park_disable") else 3)
        for side, future in futures.items():
            try:
                while True:
                    if not stopping:
                        check()
                    try:
                        result[side] = future.result(timeout=0.02)
                        break
                    except FutureTimeout:
                        if time.monotonic() >= deadline:
                            raise ValueError(f"{side} 控制线程响应超时") from None
            except InterventionRequestedError:
                raise
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            if not stopping:
                self.job.check()
            raise ValueError("；".join(errors))
        return result

    def _capture(self) -> dict:
        captured = time.monotonic()
        with self.lock:
            command = next(
                (
                    copy.deepcopy(event)
                    for event in reversed(self.command_history)
                    if event["sent_at"] <= captured
                ),
                None,
            )
            if command is not None and not self.commanded:
                command["source"] = "hold"
        samples, images, camera_timestamps, feedback_timestamps = {}, {}, {}, {}
        for identity in self.arms.values():
            sample, _, _, updated = self.manager.workers[identity].capture_with_provenance()
            samples[identity] = sample
            feedback_timestamps[identity] = updated
        for key, identity in self.cameras.items():
            _, rgb, stamp, _ = self.manager.workers[identity].capture_with_provenance()
            images[key], camera_timestamps[key] = rgb, stamp
        camera_sources = {key: {"kind": "live", "device": identity} for key, identity in self.cameras.items()}
        code_mode = bool(self.harness and self.harness.program)
        contract = CodeContract if code_mode else self.contract
        if not code_mode and contract is not None:
            fixed = contract.camera_fallbacks.fill(images)
            camera_sources.update(copy.deepcopy(fixed))
            # A still image has no live acquisition timestamp.
            camera_timestamps.update(dict.fromkeys(fixed))
        return {
            "state": contract.state(samples, self.arms),
            "images": images,
            "captured": captured,
            "camera_timestamps": camera_timestamps,
            "camera_sources": camera_sources,
            "feedback_timestamps": feedback_timestamps,
            "command_snapshot": command,
            "points": np.asarray(
                [[*samples[i]["joint_radians"], samples[i]["gripper_m"]] for i in self.arms.values()]
            ),
            **({"control": self.intervention.control_at(captured)} if self.intervention else {}),
        }

    def _record_command(self) -> tuple:
        with self.lock:
            return self.last_action, self.commanded

    def _set_command(self, points: np.ndarray, source: str = "policy", **metadata: object) -> None:
        samples = {
            identity: {"joint_radians": point[:-1].tolist(), "gripper_m": float(point[-1])}
            for identity, point in zip(self.arms.values(), points, strict=True)
        }
        contract = CodeContract if source == "code" else self.contract
        action = contract.state(samples, self.arms)
        with self.lock:
            self.last_action, self.commanded = action, True
            self.command_sequence += 1
            self.command_history.append(
                {
                    "id": self.command_sequence,
                    "sent_at": time.monotonic(),
                    "action": action.astype(np.float32).tolist(),
                    "source": source,
                    **({"segment_id": self.intervention.control_at(time.monotonic())["id"]}
                       if self.intervention else {}),
                    **metadata,
                    **({"chunk_id": self.active_chunk_id} if self.active_chunk_id is not None else {}),
                }
            )
            if self.active_chunk_id is not None:
                self.active_chunk_commands.append(copy.deepcopy(self.command_history[-1]))
            if self.intervention and self.recorder and self.recorder.experience:
                self.recorder.experience.command(self.command_history[-1])

    def _intervention_transition(self, source: str, phase: str, reason: str, **details: object) -> None:
        event = self.intervention.transition(source, phase, reason, **details)
        if self.recorder and self.recorder.experience:
            self.recorder.experience.transition(event)

    def _owner_result(self, worker: object, operation: str, value: object = None, check: Callable | None = None) -> dict:
        guard = check or self._check_base
        future = worker.command(operation, value, guard)
        return self._await_owner(future, guard)

    @staticmethod
    def _await_owner(future: object, check: Callable) -> dict:
        deadline = time.monotonic() + 8
        while True:
            check()
            try:
                return future.result(timeout=.02)
            except FutureTimeout:
                if time.monotonic() >= deadline:
                    raise ValueError("人工接管控制线程响应超时") from None

    def _sync_follower_point(self, check: Callable) -> np.ndarray:
        check()
        sample, _, _, updated = self.manager.workers[self.arms["right"]].capture_with_provenance()
        if time.monotonic() - updated > .15:
            raise ValueError("从臂同步反馈超过 150 ms 未更新")
        return np.asarray([*sample["joint_radians"], sample["gripper_m"]], dtype=float)

    def _sync_master_point(self, check: Callable) -> np.ndarray:
        check()
        sample, _, _, updated = self.manager.workers[self.intervention.leader].capture_with_provenance()
        if time.monotonic() - updated > .15:
            raise ValueError("主臂同步反馈超过 150 ms 未更新")
        return np.asarray([*sample["joint_radians"], sample["gripper_m"]], dtype=float)

    def _align_master(self, *, record_hold: bool = True) -> tuple[list, np.ndarray]:
        """Keep the follower still and align only the master, without starting a policy."""
        session = self.intervention
        leader = self.manager.workers[session.leader]
        follower = self.manager.workers[self.arms["right"]]
        held = self._owner_result(follower, "pause")
        if record_hold:
            self._set_command(np.asarray([held["point"]]), source="hold")
        fixed = self._sync_follower_point(self._check_base)
        session.leader_touched = True
        session.update_sync({"phase": "aligning"})
        self.job.progress("从臂保持当前位置；右主臂正在低速对齐，请勿扶住主臂…")
        prepared = self._owner_result(leader, "mirror_prepare")
        limits = np.asarray(prepared["limits"], dtype=float)
        tracker = MirrorTracker(prepared["point"], limits)
        gap = float(np.max(np.abs(fixed[:7] - np.asarray(prepared["point"][:7]))))
        deadline = time.monotonic() + max(8, gap / .2 + 5, abs(fixed[-1] - prepared["point"][-1]) / .025 + 5)
        stable, last_stamp = 0, None
        while time.monotonic() < deadline:
            self._check_base()
            observed = self._sync_follower_point(self._check_base)
            if np.max(np.abs(observed[:7] - fixed[:7])) > np.deg2rad(.5):
                raise ValueError("对齐主臂时从臂发生移动，已停止同步")
            current = self._owner_result(leader, "read")
            target, status = tracker.step(fixed, current["point"], time.monotonic(), aligning=True)
            self._owner_result(leader, "mirror_send", target.tolist())
            session.update_sync({"phase": "aligning", **status})
            close = status["gap_deg"] <= .8 and abs(current["point"][-1] - fixed[-1]) <= .002
            if current["stamp"] != last_stamp:
                stable = stable + 1 if close else 0
                last_stamp = current["stamp"]
            if stable >= 3:
                session.update_sync({"phase": "aligned", **status})
                return current["point"], limits
            self.job.cancel.wait(.02)
        raise ValueError("主臂同步对齐超时")

    def _start_master_sync(self, initial: list, limits: np.ndarray) -> None:
        session, job = self.intervention, self.job
        generation = session.generation
        leader = self.manager.workers[session.leader]

        def guard() -> None:
            if self.intervention is not session or self.job is not job or session.generation != generation \
                    or session.source != "policy" or session.requested != "policy":
                raise MirrorStoppedError()
            self._check_base()
            if leader.stop.is_set() or not self.manager.present(leader.info):
                raise ValueError("右主臂同步连接中断")

        def failed(error: str) -> None:
            with self.lock:
                if self.job is not job or not job.snapshot()["active"]:
                    return
                self.master_sync_error = error
                session.update_sync({"phase": "error", "error": error})
                job.cancel.set()
                # Independent of an outstanding inference RPC, stop both device owners.
                self.manager.workers[self.arms["right"]].command("pause", None, lambda: None)
                leader.command("leader_hold", None, lambda: None)

        self.master_sync = MasterMirror(
            initial, limits,
            read_follower=self._sync_follower_point,
            read_master=self._sync_master_point,
            send=lambda target, check: self._owner_result(leader, "mirror_send", target, check),
            check=guard, report=session.update_sync, failed=failed,
        )
        self.master_sync.start()

    def _stop_master_sync(self) -> None:
        mirror = self.master_sync
        if mirror:
            mirror.stop()
            self.master_sync = None

    def _cached_master(self, check: Callable) -> dict:
        """Use the owner's published teaching sample without another queue round trip."""
        check()
        sample, _, _, _ = self.manager.workers[self.intervention.leader].capture_with_provenance()
        stamp = sample.get("leader_timestamp")
        if not isinstance(stamp, (float, int)) or not np.isfinite(stamp) \
                or not 0 <= time.monotonic() - stamp < .5:
            raise ValueError("右主臂示教反馈过期")
        point = np.asarray([*sample["joint_radians"], sample["gripper_m"]], dtype=float)
        if point.shape != (8,) or not np.isfinite(point).all():
            raise ValueError("右主臂示教反馈无效")
        return {"point": point, "stamp": stamp}

    def _run_human(self, limits: np.ndarray) -> None:
        session = self.intervention
        follower = self.manager.workers[self.arms["right"]]
        leader = self.manager.workers[session.leader]
        # The request publishes ownership and the queued hold under the same lock.
        with self.lock:
            pause = self.intervention_pause
        held = self._await_owner(pause, self._check_base)
        self._stop_master_sync()
        if self.master_pause is not None:
            self._await_owner(self.master_pause, self._check_base)
            self.master_pause = None
        self._set_command(np.asarray([held["point"]]), source="hold")
        session.leader_touched = True
        self.job.progress("从臂已保持，正在准备右主臂；请保持主臂静止…")
        master = self._owner_result(leader, "leader_prepare")
        mapping = RelativeTakeover(master["point"], held["point"], limits[0])
        self._intervention_transition(
            "human", "human", "takeover_ready", leader_anchor=master["point"],
            follower_anchor=held["point"], leader_timestamp=master["stamp"],
        )
        session.update_sync({"phase": "human" if session.master_sync else "off"})
        self.job.progress("人工接管已就绪：移动右主臂纠正，完成后点“交还策略”")
        generation = session.generation

        def manual_check() -> None:
            self._check_base()
            if session.generation != generation or session.requested != "human":
                raise InterventionRequestedError()
            if leader.stop.is_set() or not self.manager.present(leader.info):
                raise ValueError("右主臂连接中断")

        while session.requested == "human":
            tick = time.monotonic()
            try:
                master = self._cached_master(manual_check)
                target, clipped = mapping.target(master["point"])
                self._owner_result(follower, "manual_send", target.tolist(), manual_check)
                self._set_command(np.asarray([target]), source="human",
                                  leader_timestamp=master["stamp"], clipped=clipped)
            except InterventionRequestedError:
                break
            self.job.cancel.wait(max(0, .01 - (time.monotonic() - tick)))
        self._intervention_transition("transition", "resuming", "return_to_policy")
        held = self._owner_result(follower, "pause")
        self._set_command(np.asarray([held["point"]]), source="hold")
        self.job.progress("从臂已保持；主臂正在退出示教并回到可控范围…")
        self._owner_result(leader, "leader_hold")
        session.leader_touched = False
        aligned = self._align_master() if session.master_sync else None
        # Discard every old policy queue/prefix; the next chunk uses a newly recorded observation.
        self._predicting = True
        self.policy.call({"op": "reset"}, self._check_policy)
        self._predicting = False
        self.active_chunk_id, self.active_chunk_commands = None, []
        self.intervention_pause = None
        self._intervention_transition("policy", "policy", "fresh_policy_observation")
        self.minimum_policy_observed_at = self.intervention.events[-1]["at"]
        if aligned:
            self._start_master_sync(*aligned)

    def _wait_target(self, targets: np.ndarray, timeout: float, stream: bool = False, gripper: bool = False,
                     *, send_operation: str = "send") -> None:
        deadline, stable, previous, stamps = time.monotonic() + timeout, 0, None, None
        while time.monotonic() < deadline:
            self._check()
            if stream:
                self._commands(send_operation, dict(zip(self.arms, targets.tolist(), strict=True)))
            values = self._commands("read")
            points = np.asarray([value["point"] for value in values.values()])
            current = [value["stamp"] for value in values.values()]
            near = np.max(np.abs(points[..., :-1] - targets[..., :-1])) <= np.radians(0.8)
            if gripper:
                near = near and np.max(np.abs(points[..., -1] - targets[..., -1])) <= 0.002
            if stamps is None or all(a != b for a, b in zip(stamps, current, strict=True)):
                still = previous is not None and np.max(
                    np.abs(points[..., :-1] - previous[..., :-1])
                ) <= np.radians(0.05)
                stable = stable + 1 if near and still else 0
                if stable >= 3:
                    return
                previous, stamps = points, current
            self.job.cancel.wait(0.025)
        raise ValueError("目标位置到位超时，已中止")

    def _execute(self, points: np.ndarray, durations: np.ndarray, *, source: str = "policy") -> None:
        bounds = np.r_[0, np.cumsum(durations)]
        send_operation = "code_send" if source == "code" else "send"
        previous = time.monotonic()
        elapsed = 0.
        while True:
            self._check()
            now = time.monotonic()
            if now - previous > 0.15:
                raise ValueError("控制循环超过 150 ms 未更新")
            scale = 1.
            if self.master_sync:
                sync = self.intervention.snapshot()["master_sync"]
                # A late sync report holds the current policy target until its owner
                # catches up or reports a real fault; never fast-forward on recovery.
                scale = sync.get("policy_speed_scale", 0.)
                if now - sync.get("updated_at", 0.) > .15:
                    scale = 0.
            elapsed = min(elapsed + (now - previous) * scale, bounds[-1])
            index = min(int(np.searchsorted(bounds, elapsed, side="right") - 1), len(durations) - 1)
            alpha = (elapsed - bounds[index]) / durations[index]
            target = points[index] + alpha * (points[index + 1] - points[index])
            self._commands(send_operation, dict(zip(self.arms, target.tolist(), strict=True)))
            self._set_command(target, source=source, **({"sync_speed_scale": scale} if self.master_sync else {}))
            previous = now
            if elapsed >= bounds[-1]:
                break
            self.job.cancel.wait(max(0, 1 / 30 - (time.monotonic() - now)))
        with self.lock:
            self.commanded = False

    def _policy_cycle(self, settings: dict, limits: np.ndarray, clamped: list[str]) -> None:
        self._check()
        self.job.progress(f"正在读取观测并运行 {self.contract.model_type} 预测…")
        recorded_capture = getattr(self.recorder, "policy_observation", None)
        observation = (
            recorded_capture(self._check) if callable(recorded_capture) else self._capture()
        )
        deadline = time.monotonic() + 1
        while observation["captured"] < self.minimum_policy_observed_at:
            self._check()
            if time.monotonic() >= deadline:
                raise ValueError("交还策略后没有新的观测")
            self.job.cancel.wait(.005)
            observation = recorded_capture(self._check) if callable(recorded_capture) else self._capture()
        self._predicting = True
        self._last_policy_request = {
            "op": "predict", "state": observation["state"], "images": observation["images"],
            "task": settings["task"], **self.contract.prediction_options(),
        }
        try:
            result = self.policy.call(self._last_policy_request, self._check_policy)
        except Exception as exc:
            if getattr(exc, "rpc_complete", False):
                self._predicting = False
            raise
        self._predicting = False
        self._check()
        self.inference_ms = result["inference_ms"]
        current = np.asarray([v["point"] for v in self._commands("read").values()])
        if time.monotonic() - observation["captured"] > 10:
            raise ValueError("预测耗时过长，观测已过期")
        actions = self.contract.actions(result["actions"])
        points, durations, warnings = plan(
            actions[: self.contract.steps], self.contract, current, limits, self._check
        )
        if warnings:
            clamped.extend(warnings)
        if time.monotonic() - observation["captured"] > 10:
            raise ValueError("规划耗时过长，观测已过期")
        begin_chunk = getattr(self.recorder, "begin_policy_chunk", None)
        if callable(begin_chunk):
            self.active_chunk_id = begin_chunk(
                actions, self.inference_ms, observation, points, durations, bool(warnings)
            )
            self.active_chunk_commands = []
        elif self.recorder:
            self.recorder.chunk(actions, self.inference_ms)
        self.job.progress(
            f"正在低速执行第 {self.chunks + 1} 段 · 预测 {len(actions)} 步，执行 {len(durations)} 步"
        )
        chunk_started, completed = time.monotonic(), False
        try:
            self._execute(points, durations)
            completed = True
        finally:
            if self.active_chunk_id is not None:
                self.recorder.finish_policy_chunk(
                    self.active_chunk_id, chunk_started, completed, self.active_chunk_commands
                )
            self.active_chunk_id, self.active_chunk_commands = None, []
        self.chunks += 1

    def _run(self, kind: str, settings: dict, robot: str) -> None:
        attempted, predicting, recovery = False, False, False
        clamped: list[str] = []
        phase, message = "done", "执行完成，机械臂保持当前位置"
        failure_trace, failure_reason = "", ""
        motion_violation = None
        try:
            self.job.wait_for_browser()
            self._check()
            if kind == "code_harness":
                origin = self.harness.program.start
                measured = self._capture()["state"]
                if (np.max(np.abs(measured[:-1] - origin[:-1])) > ENTRY_TOLERANCE
                        or abs(measured[-1] - origin[-1]) > .005):
                    raise ValueError("右臂未在此 Code Policy 的示教起点，请先现场对照起点")
            self.job.progress("正在核对机械臂状态与限位…")
            attempted = True  # prepare can partially enable before raising.
            returning = kind in ("home", "park")
            prepared = self._commands("prepare", dict.fromkeys(self.arms, returning))
            limits = np.asarray([value["limits"] for value in prepared.values()])
            if returning:
                destination = "任务起点" if kind == "home" else "收起位置"
                planned = {
                    side: np.asarray(self.return_points[side][:-1] if kind == "home" else home_target(robot))
                    for side in self.arms
                }
                for index, target in enumerate(planned.values()):
                    if np.any(target < limits[index, :, 0]) or np.any(target > limits[index, :, 1]):
                        raise ValueError(f"{destination}超出控制器共同限位")
                for side, target in planned.items():
                    label = {"left": "左从臂", "right": "右从臂", "left_follower": "左从臂",
                             "right_follower": "右从臂", "left_leader": "左主臂", "right_leader": "右主臂"}[side]
                    self.job.progress(f"{label}（{self.arms[side]}）以 10% 速度回到{destination}…")
                    worker = self.manager.workers[self.arms[side]]
                    future = worker.command("home", target.tolist(), self._check)
                    while not future.done():
                        self._check()
                        self.job.cancel.wait(0.02)
                    future.result()
                    targets = np.asarray([v["point"] for v in self._commands("read").values()])
                    targets[list(self.arms).index(side), :-1] = target
                    self._wait_target(targets, 30)
                    if kind == "home":
                        future = worker.command("gripper", self.return_points[side][-1], self._check)
                        while not future.done():
                            self._check()
                            self.job.cancel.wait(0.02)
                        future.result()
                        targets[list(self.arms).index(side), -1] = self.return_points[side][-1]
                        self._wait_target(targets, 5, gripper=True)
                if kind == "home" and self.intervention:
                    self._intervention_transition("transition", "synchronizing", "task_start_master_alignment")
                    self._align_master(record_hold=False)
                    message = "从臂已回到任务起点，右主臂已对齐；两臂保持使能，未启动策略"
                else:
                    message = f"从臂已回到{destination}，保持使能；主臂未动作"
            elif kind == "code_harness":
                self.harness.program.validate_device(limits[0])
                message = self.harness.run(self, settings, limits, clamped)
            else:
                predicting = True
                self.policy.call({"op": "reset"}, self._check_policy)
                predicting = False
                if settings.get("record"):
                    self.job.progress("正在建立本次 LeRobot 数据集…")
                    self.recorder = self.recorder_factory(
                        settings, self.contract, self._capture, self._record_command
                    )
                    if settings.get("rlEnabled"):
                        self.experience = self.recorder.experience
                    self.record_path = str(self.recorder.path)
                if self.intervention and self.intervention.master_sync:
                    self._intervention_transition("transition", "synchronizing", "initial_master_alignment")
                    aligned = self._align_master()
                    self._intervention_transition("policy", "policy", "master_alignment_ready")
                    self.minimum_policy_observed_at = self.intervention.events[-1]["at"]
                    self._start_master_sync(*aligned)
                rtc_options = self._rtc_options(settings, self.contract)
                async_options = AsyncOptions.from_settings(settings, self.contract)
                if self.harness:
                    message = self.harness.run(self, settings, limits, clamped)
                elif async_options.enabled:
                    clamped.extend(run_async(self, kind, settings, limits, async_options))
                    message = f"异步测试完成，共更新 {self.chunks} 段，机械臂保持当前位置"
                elif rtc_options.enabled:
                    clamped.extend(run_rtc(self, kind, settings, limits, rtc_options))
                    message = f"RTC 测试完成，共更新 {self.chunks} 段，机械臂保持当前位置"
                else:
                    while True:
                        try:
                            self._policy_cycle(settings, limits, clamped)
                        except InterventionRequestedError:
                            self._run_human(limits)
                            continue
                        if kind == "single" and time.monotonic() - self.started >= self.job.duration:
                            message = f"单集测试完成，共执行 {self.chunks} 段，机械臂保持当前位置"
                            break
        except SingleDeadlineReached as exc:
            phase, message = "done", str(exc)
        except JogStopped as exc:
            phase, message = "stopped", str(exc)
        except Exception as exc:
            phase, message = "error", str(exc)
            failure_reason, failure_trace = str(exc), traceback.format_exc()
            motion_violation = getattr(exc, "motion_details", None)
        finally:
            # Invalidate every queued control RPC before adding stop commands.
            # A late owner-thread wakeup must never replay a timed-out action.
            single_job = self.job if isinstance(self.job, SingleInferenceJob) else None
            if single_job:
                if self.recorder:
                    self.recorder.stop.set()
                single_job.stop_monitor()
            self.job.cancel.set()
            try:
                self._stop_master_sync()
            except Exception as exc:
                recovery = True
                phase, message = "error", f"{message}；主臂同步停止未确认：{exc}"
            if single_job and not single_job.join_monitor():
                recovery = True
                phase, message = "error", f"{message}；单集停止监护未退出，请现场检查后重启平台"
            if single_job and single_job.hold_error:
                recovery = True
                phase, message = "error", f"{message}；单集停止未确认：{single_job.hold_error}"
            if attempted:
                self.job.progress("正在确认机械臂停稳…")
                try:
                    preserve = dict.fromkeys(self.arms, True) if kind == "code_harness" else None
                    self._commands("hold", preserve, stopping=True)
                except Exception as exc:
                    recovery = True
                    phase, message = "error", f"{message}；停止未确认：{exc}；请现场检查后重启平台"
            if self.intervention and self.intervention.leader_touched:
                try:
                    worker = self.manager.workers[self.intervention.leader]
                    worker.command("leader_hold", None, lambda: None).result(timeout=8)
                    self.intervention.leader_touched = False
                except Exception as exc:
                    recovery = True
                    phase, message = "error", f"{message}；右主臂模式恢复未确认：{exc}"
            if self.intervention:
                self.intervention.update_sync({**self.intervention.snapshot()["master_sync"], "phase": "stopped"})
                self._intervention_transition("transition", "stopped", "episode_end")
            if kind == "park" and phase == "done" and not recovery:
                self.job.progress("收起位置已到位并停稳，正在失能关节与夹爪…")
                try:
                    self._commands("park_disable", stopping=True)
                    with self.manager.lock:
                        self.manager.confirmed = False
                        self.manager.revision = uuid4().hex
                    scope = "、".join(self.arms.values())
                    message = f"已选机械臂（{scope}）均已收起；新反馈已确认关节与夹爪失能"
                except Exception as exc:
                    recovery = True
                    phase, message = "error", f"收起后失能未完整确认：{exc}；请现场检查"
            # Stop hardware before waiting for an outstanding background RPC.
            # No late response can be consumed by a later execution session.
            if self._async_future is not None:
                try:
                    self._async_future.result(timeout=1.0)
                except FutureTimeout:
                    self.policy.close()
                    self.policy = None
                    self.model_state = "empty"
                    message += "；未完成的异步预测已终止，请重新加载模型"
                except Exception as exc:
                    if not failure_trace:
                        failure_reason, failure_trace = str(exc), traceback.format_exc()
                        motion_violation = getattr(exc, "motion_details", None)
                    if not self._policy_available():
                        if self.policy:
                            self.policy.close()
                        self.policy = None
                        self.model_state = "empty"
                        message += "；异步模型进程已退出，需重新加载"
                self._async_future = None
            if self._async_executor is not None:
                self._async_executor.shutdown(wait=False, cancel_futures=True)
                self._async_executor = None
            with self.lock:
                self.async_stats["in_flight"] = False
            if self._rtc_future is not None:
                try:
                    self._rtc_future.result(timeout=60 if single_job else 0.25)
                except FutureTimeout:
                    self.policy.close()
                    self.policy = None
                    self.model_state = "empty"
                    message += "；未完成的 RTC 预测已终止，请重新加载模型"
                except Exception:
                    pass
                self._rtc_future = None
            if self._rtc_executor is not None:
                self._rtc_executor.shutdown(wait=False, cancel_futures=True)
                self._rtc_executor = None
            if predicting or self._predicting:
                if self.policy:
                    self.policy.close()
                self.policy = None
                self.model_state = "empty"
                message += "；已终止未完成预测，下次执行需重新加载模型"
            if self.policy is not None and not self._policy_available():
                self.policy.close()
                self.policy = None
                self.model_state = "empty"
                message += "；模型进程已退出，请重新加载"
            with self.lock:
                self.commanded = False
            if self.harness:
                try:
                    self.harness.finish(phase, message)
                    if self.recorder:
                        self.recorder.manifest["harness"] = self.harness.snapshot()
                except Exception as exc:
                    phase, message = "error", f"{message}；Harness 日志保存失败：{exc}"
            if self.recorder:
                self.recorder.manifest["rtc"] = dict(self.rtc_stats)
                self.job.progress("机械臂已停止，正在保存本次视频与数据…")
                try:
                    self.recorder.finish(phase, message)
                except Exception as exc:
                    phase, message = "error", f"{message}；保存失败：{exc}（原始数据保留）"
            if clamped:
                message += f"；已将 {len(clamped)} 处模型越界目标钳制到限位"
            with self.lock:
                self.elapsed = round(time.monotonic() - self.started, 1)
                self.message = message
                self.job.finish(phase, message, recovery)
                self.revision = uuid4().hex
            if phase == "error" or failure_reason:
                self._remember_failure(failure_reason or message, failure_trace, motion_violation)
            self._last_policy_request = None

    def close(self) -> None:
        self.closed = True
        self.stop()
        if self.thread and self.thread.is_alive():
            self.thread.join(8)
        if self.policy:
            self.policy.close()
            self.policy = None
