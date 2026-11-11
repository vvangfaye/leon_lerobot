"""CPU-only AFS export: wait for the final Xiaomi checkpoint and upload signed parts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/mnt/afs/260010165/leon_lerobot/outputs/model_comparison")
RUN = ROOT / "runs/xiaomi_sco_effective8_100k"
STAGE = ROOT / "return_800k_20261111"
TARGET_STEP = 47875
PREFIX = "leon_lerobot/xiaomi_return_800k_20261111/"
HOST = "https://260010165.aoss-internal.cn-sh-01b.sensecoreapi-oss.cn/"


def write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def status(phase: str, **values: object) -> None:
    value = {"phase": phase, "updated_at": time.time(), **values}
    write(STAGE / "status.json", value)
    print(json.dumps(value), flush=True)


def file_record(path: Path, name: str) -> dict:
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Export source changed while hashing")
    return {"name": name, "path": str(path), "bytes": before.st_size, "sha256": digest.hexdigest()}


def put(url: str, payload: bytes) -> str:
    if not url.startswith(HOST + PREFIX):
        raise ValueError("Upload URL is outside the requested private export")
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, data=payload, method="PUT")
            with urllib.request.urlopen(request, timeout=180) as response:
                if response.status not in (200, 201, 204):
                    raise ValueError("AOSS upload returned an unexpected status")
                return response.headers.get("ETag", "")
        except OSError:
            if attempt == 3:
                raise RuntimeError("AOSS export transfer failed; private URL omitted") from None
            time.sleep(min(2**attempt, 8))
    raise RuntimeError("Upload retry limit reached")


def main() -> None:
    os.umask(0o077)
    STAGE.mkdir(parents=True, exist_ok=True)

    def expired(*_args: object) -> None:
        raise TimeoutError("CPU export exceeded its time limit")

    signal.signal(signal.SIGALRM, expired)
    signal.alarm(6900)
    fifo = STAGE / "signed_upload.fifo"
    try:
        status("waiting_for_final_checkpoint")
        while True:
            runtime = json.loads((RUN / "runtime_status.json").read_text())
            if runtime.get("state") == "failed":
                raise RuntimeError("Xiaomi training failed; no final checkpoint was exported")
            if runtime.get("state") == "complete":
                break
            time.sleep(15)
        result = json.loads((RUN / "training_result.json").read_text())
        budget = runtime["sample_budget"]
        samples = budget["anchor_samples"] + (TARGET_STEP - budget["anchor_step"]) * budget["effective_batch"]
        if (
            result.get("global_step") != TARGET_STEP
            or samples != 800000
            or runtime.get("target_step") != TARGET_STEP
        ):
            raise ValueError("Final training result does not match the authorized sample budget")
        checkpoint = RUN / f"step-{TARGET_STEP:09d}.ckpt"
        if (RUN / "last.ckpt").resolve(strict=True) != checkpoint:
            raise ValueError("The final checkpoint link has not been published")
        status("hashing_final_checkpoint", checkpoint=str(checkpoint))
        files = [file_record(checkpoint, checkpoint.name)]
        for path, name in [
            (RUN / "config.py", "config.py"),
            (RUN / "training_result.json", "training_result.json"),
            (RUN / "runtime_status.json", "runtime_status.json"),
            (ROOT / "data/manifest.json", "dataset_manifest.json"),
            (ROOT / "data/xiaomi/normalization.json", "normalization.json"),
        ]:
            files.append(file_record(path, name))
        ready = {
            "files": files,
            "global_step": TARGET_STEP,
            "processed_samples": samples,
            "run_id": runtime["run_id"],
        }
        write(STAGE / "ready.json", ready)
        os.mkfifo(fifo, 0o600)
        status("awaiting_signed_upload", bytes=files[0]["bytes"], global_step=TARGET_STEP)
        with fifo.open() as stream:
            signed = json.load(stream)
        specifications = {item["name"]: item for item in signed["files"]}
        if set(specifications) != {item["name"] for item in files}:
            raise ValueError("Signed export files do not match the final checkpoint manifest")
        completed = []
        for item in files:
            spec = specifications[item["name"]]
            if spec["bytes"] != item["bytes"] or spec["sha256"] != item["sha256"]:
                raise ValueError("Signed export identity changed")
            status("uploading", current=item["name"], bytes=item["bytes"])
            if "parts" in spec:
                block_size = spec["part_size"]
                if len(spec["parts"]) != math.ceil(item["bytes"] / block_size):
                    raise ValueError("Multipart export has the wrong number of ranges")
                descriptor = os.open(item["path"], os.O_RDONLY)
                guard = threading.Lock()
                parts = {}
                try:

                    def upload(
                        index: int,
                        fd: int = descriptor,
                        chunk_size: int = block_size,
                        urls: tuple = tuple(spec["parts"]),
                        saved: dict = parts,
                        saved_guard: object = guard,
                        upload_id: str = spec["upload_id"],
                        filename: str = item["name"],
                        total: int = item["bytes"],
                    ) -> dict:
                        payload = os.pread(fd, chunk_size, index * chunk_size)
                        etag = put(urls[index], payload)
                        if not etag:
                            raise ValueError("AOSS multipart response did not include an ETag")
                        value = {"part_number": index + 1, "etag": etag}
                        with saved_guard:
                            saved[str(index)] = value
                            write(STAGE / "upload_parts.json", {"parts": saved, "upload_id": upload_id})
                            if len(saved) % 8 == 0 or len(saved) == len(urls):
                                status(
                                    "uploading",
                                    current=filename,
                                    total_bytes=total,
                                    uploaded_bytes=sum(
                                        min(chunk_size, total - int(i) * chunk_size) for i in saved
                                    ),
                                )
                        return value

                    with ThreadPoolExecutor(max_workers=4) as pool:
                        uploaded = list(pool.map(upload, range(len(spec["parts"]))))
                finally:
                    os.close(descriptor)
                completed.append(
                    {**item, "key": spec["key"], "upload_id": spec["upload_id"], "parts": uploaded}
                )
            else:
                etag = put(spec["url"], Path(item["path"]).read_bytes())
                completed.append({**item, "key": spec["key"], "etag": etag})
        manifest = {**ready, "files": completed, "exported_at": time.time()}
        put(signed["manifest_url"], json.dumps(manifest).encode())
        write(STAGE / "export_manifest.json", manifest)
        status("uploaded", files=len(completed), global_step=TARGET_STEP, processed_samples=samples)
    except Exception as error:
        status("failed", error_type=type(error).__name__, error=str(error)[:240])
        raise
    finally:
        fifo.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
