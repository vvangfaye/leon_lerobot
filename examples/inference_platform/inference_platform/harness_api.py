"""Local HTTP adapter for an external Codex agent; all motion stays in the runtime."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from flask import Flask, Response, jsonify, render_template, request

from .code_policy import BODY_PROGRAM, BODY_TASK, CODE_TASKS, CodeProgram
from .robot_harness import ROOT, TASK_CONFIG, decision_schema

if TYPE_CHECKING:
    from .runtime import InferenceRuntime


def _registered_program(task_id: str) -> CodeProgram:
    if not isinstance(task_id, str) or task_id not in CODE_TASKS:
        raise ValueError("未登记的 Code Policy 任务")
    path = BODY_PROGRAM.with_name(f"{task_id}.json")
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError("缺少受控目录内的 Code Policy 轨迹文件")
    return CodeProgram.load(path, expected_task=task_id)


def catalog() -> dict:
    config = json.loads(TASK_CONFIG.read_text())
    try:
        program = _registered_program("body").describe()
    except (OSError, KeyError, ValueError, TypeError):
        program = None
    return {
        **config,
        "checkpoint": str((ROOT / config["checkpoint"]).resolve()),
        "references": str((ROOT / config["references"]).resolve()),
        "code_program": program,
    }


def register_harness_routes(app: Flask, engine: InferenceRuntime) -> None:
    @app.get("/harness")
    def harness_page() -> str:
        return render_template("harness.html")

    @app.get("/api/harness")
    def harness_status() -> Response:
        return jsonify(
            harness=engine.harness.snapshot() if engine.harness else None,
            inference=engine.status(),
            catalog=catalog(),
            schema=decision_schema(),
            agent="external Codex/MCP/HTTP session; no background LLM is started",
        )

    @app.get("/api/harness/observation")
    def harness_observation() -> Response | tuple[Response, int]:
        session = engine.harness
        if session is None:
            return jsonify(error="尚未启动 Harness"), 409
        return jsonify(session.snapshot())

    @app.get("/api/harness/frame")
    def harness_frame() -> Response | tuple[Response, int]:
        try:
            if engine.harness is None:
                raise ValueError("尚未启动 Harness")
            frame = engine.harness.frame(
                request.args.get("observation_id", ""), request.args.get("camera", "")
            )
            return Response(frame, mimetype="image/jpeg")
        except ValueError as exc:
            return jsonify(error=str(exc)), 409

    @app.post("/api/harness/start")
    def harness_start() -> Response | tuple[Response, int]:
        data = request.get_json()
        try:
            if not isinstance(data, dict) or set(data) - {
                "revision",
                "task_id",
                "duration",
                "options",
                "record",
                "executor",
                "program_sha256",
            }:
                raise ValueError("未知 Harness 启动参数")
            config = catalog()
            task = config["tasks"].get(data.get("task_id"))
            if task is None:
                raise ValueError("请选择已登记的筋膜枪部件任务")
            executor = data.get("executor", "vla")
            if executor not in ("vla", "code"):
                raise ValueError("未知动作执行方式")
            defaults = config["defaults"]
            options = {key: value for key, value in defaults.items() if key != "duration"}
            extra = data.get("options", {})
            if not isinstance(extra, dict):
                raise ValueError("options 必须为对象")
            options.update(extra)
            record = data.get("record", False)
            if type(record) is not bool:
                raise ValueError("record 必须为布尔值")
            if executor == "code":
                program = _registered_program(data["task_id"])
                if data.get("program_sha256") != program.digest:
                    raise ValueError("请重新检查当前 Code Policy 轨迹版本")
                settings = {
                    "task": BODY_TASK if program.task_id == "body" else task,
                    "duration": data.get("duration", 300),
                    "record": record,
                    "harness": options,
                }
                engine.start("code_harness", settings, data["revision"], program=program)
                return jsonify(engine.status())
            with engine.lock:
                engine._idle(data.get("revision"))
                contract = engine.contract
                if contract is None or engine.model_state != "ready":
                    raise ValueError("请先在现有平台加载模型并确认设备")
                registered = (contract.native_deployment or {}).get("tasks", [])
                if task not in registered:
                    raise ValueError("当前 checkpoint 没有登记此原始训练任务；请加载对应部署目录")
                settings = {
                    **contract.config,
                    "model": contract.model_type,
                    "path": str(contract.path),
                    "task": task,
                    "duration": data.get("duration", defaults["duration"]),
                    "predictionSteps": contract.action_chunk["prediction_steps"],
                    "executionSteps": contract.action_chunk["execution_steps"],
                    "record": record,
                    "datasetName": "nero/agentic_fascia_gun",
                    "harness": options,
                }
                engine.start("harness", settings, data["revision"])
            return jsonify(engine.status())
        except (ValueError, KeyError, TypeError, OSError) as exc:
            return jsonify(error=str(exc)), 409

    @app.post("/api/harness/decision")
    def harness_decision() -> Response | tuple[Response, int]:
        try:
            if engine.harness is None:
                raise ValueError("尚未启动 Harness")
            return jsonify(engine.harness.submit(request.get_json()))
        except (ValueError, TypeError) as exc:
            return jsonify(error=str(exc)), 409

    @app.post("/api/harness/stop")
    def harness_stop() -> Response | tuple[Response, int]:
        data = request.get_json()
        with engine.lock:
            session = engine.harness
            if (
                not isinstance(data, dict)
                or session is None
                or session.closed
                or data.get("run_id") != session.run_id
            ):
                return jsonify(error="当前运行已变化，请刷新 Harness 状态"), 409
            engine.stop()
            return jsonify(engine.status())

    @app.get("/api/harness/references")
    def harness_references() -> Response | tuple[Response, int]:
        path = Path(catalog()["references"])
        if not path.is_file():
            return jsonify(error="请先运行 prepare_demos.py 生成演示参考"), 409
        return jsonify(json.loads(path.read_text()))
