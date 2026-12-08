"""Record the existing HTTP camera previews without opening or controlling hardware."""

from __future__ import annotations

import argparse
import io
import json
import signal
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps


def record(base_url: str, model: str, output: Path, seconds: float, fps: int, until_job: bool) -> dict:
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial.mp4")
    if output.exists() or partial.exists():
        raise FileExistsError(output)
    session = requests.Session()
    initial = session.get(base_url + "/api/inference", timeout=5).json()
    devices = session.get(base_url + "/api/devices", timeout=5).json()
    if (
        initial.get("model") != model
        or initial.get("model_state") != "ready"
        or not initial.get("async", {}).get("enabled")
    ):
        raise ValueError("The selected asynchronous model is not ready")
    selected = {v["role"]: v for v in devices["devices"] if v.get("role") in ("head", "right")}
    if set(selected) != {"head", "right"} or any(v["phase"] != "ready" for v in selected.values()):
        raise ValueError("Both live camera previews must be ready")
    stop = threading.Event()
    lock = threading.Lock()
    frames: dict = {}
    status = {"inference": initial, "devices": devices, "received": time.monotonic()}
    errors: list[str] = []
    telemetry = output.with_suffix(".telemetry.jsonl").open("x")

    def snapshot() -> dict:
        with lock:
            return dict(status)

    def camera(role: str) -> None:
        client = requests.Session()
        try:
            while not stop.is_set():
                started = time.monotonic()
                try:
                    revision = snapshot()["devices"]["revision"]
                    response = client.get(
                        base_url + "/api/devices/frame",
                        params={
                            "id": selected[role]["id"],
                            "revision": revision,
                        },
                        timeout=0.8,
                    )
                    if response.status_code != 200 or not response.content.startswith(b"\xff\xd8"):
                        raise ValueError(f"Camera preview returned HTTP {response.status_code}")
                    image = Image.open(io.BytesIO(response.content)).convert("RGB")
                    with lock:
                        frames[role] = (image, time.monotonic())
                except (requests.RequestException, ValueError, OSError) as exc:
                    with lock:
                        status[role + "_error"] = str(exc)
                stop.wait(max(0, 1 / fps - (time.monotonic() - started)))
        finally:
            client.close()

    def monitor() -> None:
        client = requests.Session()
        try:
            while not stop.is_set():
                try:
                    inference = client.get(base_url + "/api/inference", timeout=1).json()
                    current_devices = client.get(base_url + "/api/devices", timeout=1).json()
                    now = time.monotonic()
                    with lock:
                        status.update(inference=inference, devices=current_devices, received=now)
                    telemetry.write(
                        json.dumps(
                            {
                                "at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                                "inference": inference,
                                "devices": current_devices,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    telemetry.flush()
                    if inference.get("model") != model or not inference.get("async", {}).get("enabled"):
                        errors.append("Model or asynchronous mode changed during recording")
                        stop.set()
                except (requests.RequestException, ValueError, KeyError) as exc:
                    with lock:
                        status["monitor_error"] = str(exc)
                stop.wait(0.5)
        finally:
            client.close()

    threads = [threading.Thread(target=camera, args=(role,), daemon=True) for role in selected]
    threads.append(threading.Thread(target=monitor, daemon=True))
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 5
    while True:
        with lock:
            ready = len(frames) == 2 and all(time.monotonic() - v[1] < 1 for v in frames.values())
        if ready:
            break
        if time.monotonic() > deadline or stop.is_set():
            stop.set()
            for thread in threads:
                thread.join(timeout=3)
            telemetry.close()
            raise RuntimeError("Live previews did not become ready")
        time.sleep(0.05)

    font_path = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
    title_font = ImageFont.truetype(font_path, 25)
    font = ImageFont.truetype(font_path, 19)
    small = ImageFont.truetype(font_path, 15)
    encoder_log = output.with_suffix(".encoder.log").open("xb")
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "1280x480",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "20",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(partial),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=encoder_log,
    )
    assert encoder.stdin is not None
    old_handlers = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in (signal.SIGINT, signal.SIGTERM)}
    started = time.monotonic()
    output.with_suffix(".ready.json").write_text(
        json.dumps(
            {
                "model": model,
                "output": str(output),
                "fps": fps,
                "initial": initial,
                "devices": {role: value["id"] for role, value in selected.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(json.dumps({"ready": True, "output": str(output), "model": model}), flush=True)
    written, duplicated = 0, 0
    target_job = initial.get("job", {}).get("id") if (initial.get("job") or {}).get("active") else None
    initial_job_id = (initial.get("job") or {}).get("id")
    finished_at = None
    fresh_counts = dict.fromkeys(selected, 0)
    try:
        while not stop.is_set() and time.monotonic() - started < seconds:
            now = time.monotonic()
            if now < started + written / fps:
                stop.wait(started + written / fps - now)
                continue
            current = snapshot()
            inference, inventory = current["inference"], current["devices"]
            job = inference.get("job") or {}
            if target_job is None and (
                job.get("active")
                or (job.get("id") != initial_job_id and job.get("device") in ("single", "continuous"))
            ):
                target_job = job["id"]
            if until_job and target_job and job.get("id") == target_job and not job.get("active"):
                finished_at = finished_at or now
                if now - finished_at >= 2:
                    break
            canvas = Image.new("RGB", (1280, 480), "#101720")
            draw = ImageDraw.Draw(canvas)
            label = "G0.5" if model == "g05" else "Xiaomi-Robotics-1"
            draw.text(
                (16, 8), f"{label}  |  ASYNC  |  REAL ROBOT  |  1x speed", font=title_font, fill="white"
            )
            draw.text((16, 40), "HEAD CAMERA", font=small, fill="#b5c0cc")
            draw.text((656, 40), "RIGHT WRIST CAMERA", font=small, fill="#b5c0cc")
            active_devices = {v["id"]: v for v in inventory["devices"]}
            for index, role in enumerate(("head", "right")):
                with lock:
                    item = frames.get(role)
                fresh = (
                    item is not None
                    and now - item[1] < 1
                    and active_devices.get(selected[role]["id"], {}).get("phase") == "ready"
                )
                if item is not None:
                    view = ImageOps.contain(item[0], (636, 360))
                    canvas.paste(view, (index * 640 + (640 - view.width) // 2, 62 + (360 - view.height) // 2))
                if not fresh:
                    draw.text((index * 640 + 20, 74), "CAMERA DELAY / SIGNAL LOST", font=font, fill="#ff7575")
                else:
                    fresh_counts[role] += 1
            live = inference.get("async", {})
            phase = job.get("phase", inference.get("model_state", "unknown"))
            if target_job is None and not job.get("active"):
                phase = "ready"
            latency = inference.get("inference_ms")
            latency_text = f"{latency} ms" if isinstance(latency, (int, float)) else "--"
            color = "#ff7575" if phase == "error" else "#72e3bd"
            draw.text(
                (16, 427),
                f"{now - started:05.1f}s  |  {phase.upper()}  |  inference {latency_text}  |  updates {live.get('updates', 0)}  |  buffer {live.get('buffer_steps', 0)}",
                font=font,
                fill=color,
            )
            clock = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S UTC+8")
            draw.text((16, 456), clock, font=small, fill="#b5c0cc")
            draw.text((715, 456), "Left model input: fixed training frame", font=small, fill="#b5c0cc")
            if now - current["received"] > 2:
                draw.text((720, 40), "STATUS DELAY", font=small, fill="#ff7575")
            data = canvas.tobytes()
            encoder.stdin.write(data)
            written += 1
            # Preserve wall-clock duration if encoding briefly misses a tick.
            due = int((time.monotonic() - started) * fps)
            for _ in range(max(0, due - written)):
                encoder.stdin.write(data)
                written += 1
                duplicated += 1
    finally:
        stop.set()
        encoder.stdin.close()
        for thread in threads:
            thread.join(timeout=3)
        telemetry.close()
        session.close()
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        try:
            returncode = encoder.wait(timeout=15)
        except subprocess.TimeoutExpired:
            encoder.kill()
            encoder.wait()
            returncode = -1
        encoder_log.close()
    if returncode:
        raise RuntimeError(f"Video encoder failed: {returncode}; see {output.with_suffix('.encoder.log')}")
    partial.replace(output)
    result = {
        "model": model,
        "video": str(output),
        "fps": fps,
        "frames": written,
        "video_seconds": written / fps,
        "wall_seconds": time.monotonic() - started,
        "duplicated_frames": duplicated,
        "fresh_frames": fresh_counts,
        "job_id": target_job,
        "initial": initial,
        "final": snapshot()["inference"],
        "errors": errors,
        "source": "live head/right HTTP previews",
        "playback_speed": 1,
        "hardware_control_requests": 0,
    }
    output.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(
        json.dumps({k: result[k] for k in ("video", "frames", "video_seconds", "job_id", "errors")}),
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:7862")
    parser.add_argument("--model", choices=("g05", "xiaomi"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=75)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--until-job-completes", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.seconds <= 660 or not 1 <= args.fps <= 30:
        parser.error("Use 1-660 seconds and 1-30 FPS")
    record(
        args.base_url.rstrip("/"), args.model, args.output, args.seconds, args.fps, args.until_job_completes
    )


if __name__ == "__main__":
    main()
