"""Local native-model bridge for the existing NERO inference platform.

Only the platform's device owner can send motor commands. This module handles
immutable deployment metadata, isolated model processes and physical actions.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import numpy as np

from .bootstrap import DIRECTORIES, cosmos_runtime_libraries
from .contracts import (
    CAMERAS,
    JOINT_NAMES,
    MODELS,
    NeroKinematics,
    Prediction,
    finite_array,
    observation,
    xr_relative_actions,
)
from .transport import exchange, request

HORIZONS = {"xiaomi": 30, "g05": 32, "cosmos": 50}
ACTION_NAMES = [f"right.{name}" for name in JOINT_NAMES]
NERO_LIMITS = np.array(
    [
        [-2.705261, 2.705261],
        [-1.74533, 1.74533],
        [-2.757621, 2.757621],
        [-1.012291, 2.146755],
        [-2.757621, 2.757621],
        [-0.733039, 0.959932],
        [-1.570797, 1.570797],
    ],
    dtype=float,
)
# Same SDK envelope as nero_dual_eef.solve_ik. The platform subsequently applies
# the controller's current (possibly tighter) limits and its velocity planner.


def read_json(path: Path) -> dict:
    if path.stat().st_size > 256 * 1024:
        raise ValueError(f"Metadata exceeds 256 KiB: {path}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a metadata object: {path}")
    return value


def fingerprint(path: Path) -> dict:
    stat = path.stat()
    result = {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if stat.st_size <= 1024 * 1024:
        result["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def prepare_deployment(
    model: str,
    checkpoint: Path,
    output: Path,
    root: Path,
    bundle: Path,
    *,
    execution_steps: int = 5,
    decoder: str = "fm",
    dtype: str = "bf16",
    warmup_request: Path | None = None,
) -> dict:
    if model not in MODELS or type(execution_steps) is not int or not 1 <= execution_steps <= HORIZONS[model]:
        raise ValueError("Invalid model or execution horizon")
    if decoder not in ("ar", "fm") or dtype not in ("fp32", "bf16"):
        raise ValueError("Invalid G0.5 decoder or weight dtype")
    root, bundle, output = root.resolve(), bundle.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new deployment directory: {output}")
    data = read_json(bundle / "manifest.json")
    if (
        data.get("robot") != "nero"
        or data.get("side") != "right"
        or data.get("fps") != 30
        or data.get("action_names") != JOINT_NAMES
        or data.get("cameras") != list(CAMERAS)
    ):
        raise ValueError("Deployment requires the recorded NERO right-arm, 30 Hz, three-camera contract")
    tasks = data.get("task_instructions")
    if not isinstance(tasks, list) or not tasks or not all(isinstance(t, str) and t.strip() for t in tasks):
        raise ValueError("Bundle has no valid task instructions")
    checkpoint = checkpoint.expanduser().absolute()
    metadata = [bundle / "manifest.json"]
    if model == "xiaomi":
        source = checkpoint if checkpoint.is_dir() else checkpoint.parent
        weights = (source / "last.ckpt" if checkpoint.is_dir() else checkpoint).resolve(strict=True)
        metadata += [source / "config.py", bundle / "xiaomi/normalization.json"]
        processor = root / "weights/qwen3-vl-processor"
        if not processor.is_dir():
            raise FileNotFoundError(processor)
    else:
        weights = (
            checkpoint / ("last.pt" if model == "g05" else "model.pt") if checkpoint.is_dir() else checkpoint
        ).resolve(strict=True)
        if model == "g05":
            source = weights.parent.parent if weights.parent.name == "checkpoints" else weights.parent
            metadata += [source / ".hydra/config.yaml", source / "dataset_stats.json"]
            if not (source / "action_tokenizer.pt").is_file() or not (source / "hf_processor").is_dir():
                raise ValueError("G0.5 deployment requires its finetuned tokenizer and processor")
        else:
            metadata += [bundle / "cosmos/dataset_statistics.json", bundle / "cosmos/t5_embeddings.pkl"]
    if not weights.is_file() or weights.stat().st_size == 0:
        raise ValueError("An existing finetuned checkpoint is required")
    files = [fingerprint(path) for path in [weights, *metadata]]
    python = root / "envs" / model / "bin/python"
    if not python.is_file() or not (root / "upstream" / DIRECTORIES[model]).is_dir():
        raise ValueError("The model's isolated environment and pinned upstream must exist")
    if model == "cosmos" and not (root / "weights/cosmos-assets/tokenizer/tokenizer.pth").is_file():
        raise ValueError("Cosmos VAE is missing")
    raw = {
        "type": model,
        "action_feature_names": ACTION_NAMES,
        "chunk_size": HORIZONS[model],
        "n_action_steps": execution_steps,
        "input_features": {
            "observation.state": {"type": "STATE", "shape": [8]},
            **{
                f"observation.images.{camera}": {"type": "VISUAL", "shape": [3, 224, 224]}
                for camera in CAMERAS
            },
        },
        "output_features": {"action": {"type": "ACTION", "shape": [8]}},
        "native_deployment": {
            "version": 1,
            "root": str(root),
            "bundle": str(bundle),
            "checkpoint": str(output / "native_checkpoint") if model == "xiaomi" else str(weights),
            "weights": str(weights),
            "files": files,
            "tasks": tasks,
            "source_digest": data["source_digest"],
            "robot": "nero",
            "side": "right",
            "fps": 30,
            "decoder": decoder,
            "dtype": dtype,
            "native_space": "eef" if model == "xiaomi" else "joint",
            "warmup_request": str(output / "warmup.request.npz"),
        },
    }
    output.mkdir(parents=True)
    try:
        if model == "xiaomi":
            wrapper = output / "native_checkpoint"
            wrapper.mkdir()
            (wrapper / "last.ckpt").symlink_to(weights)
            (wrapper / "config.py").symlink_to((source / "config.py").resolve())
        warmup = output / "warmup.request.npz"
        if warmup_request is None:
            from .dataset import Archive
            from .offline import make_request

            source_data = Path(data["source"])
            episode = data["validation_episodes"][0]
            length = len(Archive(source_data).episode(episode).state)
            make_request(source_data, episode, min(100, length - 1), warmup)
        else:
            shutil.copyfile(warmup_request, warmup)
        files.append(fingerprint(warmup))
        (output / "config.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n")
        validate_deployment(output, raw)
    except BaseException:
        # Keep evidence of an incomplete setup, but never expose a valid manifest.
        (output / "config.json").unlink(missing_ok=True)
        raise
    return raw


def validate_deployment(path: Path, raw: dict | None = None) -> dict:
    raw = read_json(path / "config.json") if raw is None else raw
    spec = raw.get("native_deployment", {})
    model = raw.get("type")
    if model not in MODELS or spec.get("version") != 1:
        raise ValueError("Not a supported native deployment manifest")
    if (spec.get("robot"), spec.get("side"), spec.get("fps")) != ("nero", "right", 30):
        raise ValueError("Native checkpoints are for the NERO right arm at 30 Hz")
    if raw.get("action_feature_names") != ACTION_NAMES or raw.get("chunk_size") != HORIZONS[model]:
        raise ValueError("Native action names or horizon were changed")
    if raw.get("input_features", {}).get("observation.state", {}).get("shape") != [8] or raw.get(
        "output_features", {}
    ).get("action", {}).get("shape") != [8]:
        raise ValueError("Native deployment requires eight physical joint/gripper channels")
    if set(raw["input_features"]) != {"observation.state", *[f"observation.images.{c}" for c in CAMERAS]}:
        raise ValueError("Native deployment requires all three camera roles")
    if type(raw.get("n_action_steps")) is not int or not 1 <= raw["n_action_steps"] <= HORIZONS[model]:
        raise ValueError("Invalid deployment execution horizon")
    if spec.get("decoder") not in ("ar", "fm") or spec.get("dtype") not in ("fp32", "bf16"):
        raise ValueError("Invalid G0.5 deployment options")
    if spec.get("native_space") != ("eef" if model == "xiaomi" else "joint"):
        raise ValueError("Native action space does not match the selected model")
    for name in ("root", "bundle", "checkpoint", "weights", "warmup_request"):
        if not isinstance(spec.get(name), str) or not Path(spec[name]).is_absolute():
            raise ValueError(f"Deployment {name} must be an absolute path")
    if not isinstance(spec.get("files"), list) or len(spec["files"]) < 3:
        raise ValueError("Deployment is missing checkpoint and normalization fingerprints")
    for entry in spec["files"]:
        if fingerprint(Path(entry["path"])) != entry:
            raise ValueError(f"Deployment input changed: {entry['path']}")
    if str(Path(spec["weights"]).resolve(strict=True)) != spec["files"][0]["path"]:
        raise ValueError("Deployment weights do not match the pinned file")
    if str(Path(spec["warmup_request"]).resolve(strict=True)) != spec["files"][-1]["path"]:
        raise ValueError("Deployment warmup observation does not match its pinned file")
    checkpoint = Path(spec["checkpoint"])
    if model == "xiaomi":
        if (checkpoint / "last.ckpt").resolve(strict=True) != Path(spec["weights"]):
            raise ValueError("Xiaomi checkpoint link changed")
        if (checkpoint / "config.py").resolve(strict=True) != Path(spec["files"][2]["path"]):
            raise ValueError("Xiaomi model configuration link changed")
    elif checkpoint.resolve(strict=True) != Path(spec["weights"]):
        raise ValueError("Deployment checkpoint changed")
    data = read_json(Path(spec["bundle"]) / "manifest.json")
    if data.get("source_digest") != spec.get("source_digest") or data.get("task_instructions") != spec.get(
        "tasks"
    ):
        raise ValueError("Deployment bundle or task changed")
    return spec


def joint_actions(
    prediction: Prediction, state: np.ndarray, model: str, check: Callable = lambda: None
) -> np.ndarray:
    """Convert XR's tool poses through bounded IK; never access a robot device."""
    state = finite_array(state, (8,), "measured NERO state")
    expected_space = "eef" if model == "xiaomi" else "joint"
    if (
        prediction.model != model
        or prediction.space != expected_space
        or len(prediction.actions) > HORIZONS[model]
    ):
        raise ValueError("Native model identity, action space or horizon mismatch")
    if model != "xiaomi":
        actions = finite_array(prediction.actions, (None, 8), "native joint actions").copy()
    else:
        from lerobot.robots.nero_dual_eef.nero_dual_eef import solve_ik

        actions = np.empty((len(prediction.actions), 8), dtype=np.float32)
        seed = state[:7].astype(float)
        if np.any(seed < NERO_LIMITS[:, 0]) or np.any(seed > NERO_LIMITS[:, 1]):
            raise ValueError("Measured NERO joints are outside the SDK limits")
        for index, target in enumerate(prediction.actions):
            check()
            a, b = target[3:6], target[6:9]
            if np.linalg.norm(a) < 1e-6 or np.linalg.norm(np.cross(a, b)) < 1e-6:
                raise ValueError("Xiaomi returned a degenerate EEF rotation")
            joints, ok, position_mm, rotation_deg = solve_ik(
                target,
                seed,
                NERO_LIMITS,
                0.20,
                pos_tol_mm=5,
                rot_tol_deg=3,
            )
            if not ok:
                raise ValueError(
                    f"Xiaomi IK rejected step {index}: {position_mm:.1f} mm / {rotation_deg:.1f} deg"
                )
            actions[index, :7] = joints
            actions[index, 7] = (target[9] + 1) / 20
            seed = joints
    if np.any((actions[:, 7] < -0.002) | (actions[:, 7] > 0.102)):
        raise ValueError("Native gripper command exceeds the physical width range")
    actions[:, 7] = np.clip(actions[:, 7], 0, 0.1)
    check()
    return actions


def validate_xiaomi_prefix_prediction(
    prediction: Prediction,
    prefix: np.ndarray,
    kinematics: NeroKinematics,
    check: Callable = lambda: None,
) -> None:
    """Verify the model honored committed physical targets before trusting its tail."""
    if prediction.model != "xiaomi" or prediction.space != "eef" or len(prediction.actions) <= len(prefix):
        raise ValueError("Xiaomi prefix response must include the prefix and a new action tail")
    for index, (target, point) in enumerate(zip(prediction.actions, prefix, strict=False)):
        check()
        first, second = target[3:6].astype(float), target[6:9].astype(float)
        if np.linalg.norm(first) < 1e-6 or np.linalg.norm(np.cross(first, second)) < 1e-6:
            raise ValueError("Xiaomi returned a degenerate action prefix rotation")
        first /= np.linalg.norm(first)
        second -= first * np.dot(first, second)
        second /= np.linalg.norm(second)
        rotation = np.column_stack((first, second, np.cross(first, second)))
        expected_position, expected_rotation = kinematics.pose(point[:7])
        position_mm = float(np.linalg.norm(target[:3] - expected_position) * 1000)
        angle = np.clip((np.trace(expected_rotation.T @ rotation) - 1) / 2, -1, 1)
        rotation_deg = float(np.degrees(np.arccos(angle)))
        gripper_mm = abs(float((target[9] + 1) / 20 - point[7])) * 1000
        # The worker uses bf16. Allow representation error, never substitute a
        # different committed prefix silently or force an unconditioned tail.
        if position_mm > 2 or rotation_deg > 1 or gripper_mm > 2:
            raise ValueError(
                f"Xiaomi did not preserve action prefix step {index}: "
                f"{position_mm:.2f} mm / {rotation_deg:.2f} deg / gripper {gripper_mm:.2f} mm"
            )


class NativeActionValidationError(ValueError):
    """A completed model RPC produced an action that must not be executed."""

    rpc_complete = True


class NativePolicyProcess:
    """PolicyProcess interface backed by one owned, cancellable native server."""

    def __init__(self, path: str) -> None:
        self.path = Path(path).resolve()
        self.raw = read_json(self.path / "config.json")
        self.spec = validate_deployment(self.path, self.raw)
        self.model = self.raw["type"]
        self.process: subprocess.Popen | None = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="native-model-rpc")
        self.call_lock = threading.Lock()
        self.closed = False
        self.port = 0
        self.log_path: Path | None = None
        self.kinematics: NeroKinematics | None = None

    def server_command(self) -> tuple[list[str], dict[str, str]]:
        root, bundle = Path(self.spec["root"]), Path(self.spec["bundle"])
        python = root / "envs" / self.model / "bin/python"
        command = [
            str(python),
            "-m",
            "comparison.native_worker",
            "--operation",
            "serve",
            "--model",
            self.model,
            "--upstream",
            str(root / "upstream" / DIRECTORIES[self.model]),
            "--bundle",
            str(bundle),
            "--checkpoint",
            self.spec["checkpoint"],
            "--output",
            str(self.log_path.parent),
            "--port",
            str(self.port),
            "--g05-decoder",
            self.spec["decoder"],
            "--g05-dtype",
            self.spec["dtype"],
        ]
        variables = dict(os.environ)
        variables.update(
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="offline", TOKENIZERS_PARALLELISM="false"
        )
        variables["PYTHONPATH"] = (
            str(Path(__file__).resolve().parents[1]) + os.pathsep + variables.get("PYTHONPATH", "")
        )
        if self.model == "xiaomi":
            command += ["--processor", str(root / "weights/qwen3-vl-processor")]
        if self.model == "cosmos":
            command += ["--cosmos-vae", str(root / "weights/cosmos-assets/tokenizer/tokenizer.pth")]
            libraries = cosmos_runtime_libraries(python, root)
            if libraries is not None:
                variables["LD_LIBRARY_PATH"] = (
                    str(libraries) + os.pathsep + variables.get("LD_LIBRARY_PATH", "")
                )
        return command, variables

    def load(self, check: Callable, timeout: float = 300) -> dict:
        try:
            check()
            validate_deployment(self.path, self.raw)
            if self.closed or self.process is not None:
                raise ValueError("Native policy is closed or already loaded")
            with socket.socket() as candidate:
                candidate.bind(("127.0.0.1", 0))
                self.port = candidate.getsockname()[1]
            session = self.path / "sessions" / uuid4().hex
            session.mkdir(parents=True)
            self.log_path = session / "server.log"
            command, variables = self.server_command()
            (session / "command.json").write_text(json.dumps(command, indent=2) + "\n")
            with self.log_path.open("wb") as log:
                self.process = subprocess.Popen(
                    command,
                    env=variables,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                check()
                if self.closed or self.process.poll() is not None:
                    raise ValueError(f"Native model exited during load; see {self.log_path}")
                try:
                    result = exchange(self.port, {"op": "health"}, timeout=0.2)
                except (OSError, ConnectionError):
                    time.sleep(0.05)
                    continue
                if str(result.get("model")) != self.model or int(result.get("pid", -1)) != self.process.pid:
                    raise ValueError("Native server identity does not match the owned process")
                if not bool(result.get("ready")):
                    raise ValueError("Native server is not ready")
                # Compile kernels with a recorded observation before any live
                # frame is captured. G0.5's cold FM call can exceed the live
                # controller's observation-age limit, even with warm weights.
                with np.load(self.spec["warmup_request"], allow_pickle=False) as saved:
                    warmup = self.message(
                        saved["state"], {name: saved[name] for name in CAMERAS}, str(saved["task"])
                    )
                started = time.monotonic()
                self.infer(warmup, check, min(120, max(0, deadline - started)))
                warmup_ms = round((time.monotonic() - started) * 1000)
                return {
                    "ok": True,
                    "device": "cuda",
                    "model": self.model,
                    "log": str(self.log_path),
                    "warmup_ms": warmup_ms,
                }
            raise TimeoutError(f"Native model loading timed out; see {self.log_path}")
        except BaseException:
            self.close()
            raise

    def message(self, state: np.ndarray, images: dict, task: str) -> dict:
        state, images = observation(state, images, task)
        if not -0.002 <= state[7] <= 0.102:
            raise ValueError("Measured gripper width is outside the physical range")
        if task not in self.spec["tasks"]:
            raise ValueError("Use the exact task instruction saved with this deployment")
        message = {"state": state, "task": np.asarray(task), **images}
        if self.model == "xiaomi":
            if self.kinematics is None:
                self.kinematics = NeroKinematics()
            position, rotation = self.kinematics.pose(state[:7])
            message.update(eef_position=position, eef_rotation=rotation)
        return message

    def infer(self, message: dict, check: Callable, timeout: float) -> Prediction:
        if timeout <= 0:
            raise TimeoutError("Native prediction timed out")
        started = time.monotonic()
        future = self.executor.submit(request, self.port, message, max(timeout, 0.01))
        try:
            while not future.done():
                check()
                if time.monotonic() - started >= timeout:
                    raise TimeoutError("Native prediction timed out")
                time.sleep(0.02)
            result = future.result()
            check()
            if (
                result.model != self.model
                or result.space != self.spec["native_space"]
                or len(result.actions) > HORIZONS[self.model]
            ):
                raise ValueError("Native model identity, action space or horizon mismatch")
            return result
        except BaseException:
            self.close()
            raise

    def call(self, payload: dict, check: Callable, timeout: float = 60) -> dict:
        with self.call_lock:
            check()
            if self.closed or self.process is None or self.process.poll() is not None:
                raise ValueError("Native model is not running; reload it")
            if payload.get("op") == "reset":
                # Each native predictor recomputes a chunk from a fresh frame.
                return {"ok": True}
            if payload.get("op") != "predict" or payload.get("rtc"):
                raise ValueError("Native deployment supports ordinary chunk prediction only")
            images = {
                key.removeprefix("observation.images."): value for key, value in payload["images"].items()
            }
            steps = payload.get("prediction_steps", self.raw["chunk_size"])
            if type(steps) is not int or not 1 <= steps <= self.raw["chunk_size"]:
                raise ValueError("Invalid requested prediction horizon")
            prefix = payload.get("action_prefix")
            if prefix is not None:
                if self.model != "xiaomi":
                    raise ValueError("Action prefixes are supported only by Xiaomi")
                finite_array(prefix, (None, 8), "Xiaomi physical action prefix")
                # Preserve scheduler interpolation points exactly; conversion
                # to the model's float32 representation happens only on wire.
                prefix = np.asarray(prefix, dtype=np.float64).copy()
                if not 1 <= len(prefix) < steps:
                    raise ValueError("Xiaomi action prefix must be shorter than the requested prediction horizon")
                if np.any((prefix[:, :7] < NERO_LIMITS[:, 0]) | (prefix[:, :7] > NERO_LIMITS[:, 1])):
                    raise ValueError("Xiaomi action prefix exceeds physical joint limits")
                if np.any((prefix[:, 7] < 0) | (prefix[:, 7] > 0.1)):
                    raise ValueError("Xiaomi action prefix exceeds physical gripper width")
            message = self.message(payload["state"], images, payload["task"])
            if prefix is not None:
                message["action_prefix"] = xr_relative_actions(message["state"], prefix, self.kinematics)
            started = time.monotonic()
            # infer() owns transport/protocol failures and closes ambiguous RPCs.
            # A completed response rejected by IK is not a model-process crash.
            prediction = self.infer(message, check, timeout)
            try:
                selected = Prediction(
                    prediction.actions[:steps], prediction.space, prediction.seconds, prediction.model
                )
                if prefix is None:
                    actions = joint_actions(selected, message["state"], self.model, check)
                else:
                    validate_xiaomi_prefix_prediction(selected, prefix, self.kinematics, check)
                    tail = Prediction(selected.actions[len(prefix):], selected.space, selected.seconds, selected.model)
                    actions = np.concatenate((prefix, joint_actions(tail, prefix[-1], self.model, check)))
            except ValueError as exc:
                raise NativeActionValidationError(str(exc)) from exc
            return {
                "ok": True,
                "actions": actions,
                "inference_ms": round((time.monotonic() - started) * 1000),
                "native_space": prediction.space,
                "native_actions": prediction.actions,
                "native_model_seconds": prediction.seconds,
                "prefix_steps": 0 if prefix is None else len(prefix),
            }

    def is_alive(self) -> bool:
        return not self.closed and self.process is not None and self.process.poll() is None

    def close(self) -> None:
        self.closed = True
        process = self.process
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=3)
            except ProcessLookupError:
                pass
        self.executor.shutdown(wait=False, cancel_futures=True)
