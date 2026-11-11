"""Run in a finite CPU-only SCO job to receive and verify the Xiaomi bundle."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/mnt/afs/260010165/leon_lerobot/outputs/model_comparison")
STAGE = ROOT / "migration_20261110"
REQUIREMENTS = """torch==2.8.0
torchvision==0.23.0
torchdata==0.11.0
lightning==2.5.3
pytorch-lightning==2.5.3
deepspeed==0.18.9
transformers==4.57.1
accelerate==1.11.0
safetensors==0.6.2
liger-kernel==0.6.5
bitsandbytes==0.49.1
numpy==2.1.3
Pillow==11.3.0
decord==0.6.0
mmengine==0.10.7
opencv-python-headless==5.0.0.93
omegaconf==2.3.0
hydra-core==1.3.2
wandb==0.23.1
tensorboard==2.20.0
pyarrow>=19,<24
scipy>=1.14,<1.16
"""


def record(stage: str, **details: object) -> None:
    status = {"stage": stage, **details}
    print(json.dumps(status), flush=True)
    temporary = STAGE / "stage_status.tmp"
    temporary.write_text(json.dumps(status, indent=2) + "\n")
    temporary.replace(STAGE / "stage_status.json")


def file_digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 2**20):
            sha.update(chunk)
    return sha.hexdigest()


def download_ranges(
    url: str, temporary: Path, total: int, *, part_size: int = 16 * 2**20, workers: int = 8
) -> None:
    """Resume a large immutable object using independently retryable HTTP ranges."""
    offset = temporary.stat().st_size if temporary.exists() else 0
    if offset > total:
        raise ValueError("Partial download exceeds the expected size")
    parts = temporary.with_suffix(temporary.suffix + ".ranges")
    parts.mkdir(exist_ok=True)
    ranges = []
    start = offset
    while start < total:
        end = min((start // part_size + 1) * part_size, total) - 1
        ranges.append((start, end))
        start = end + 1

    def fetch(bounds: tuple[int, int]) -> Path:
        start, end = bounds
        path = parts / f"{start:012d}-{end:012d}.part"
        if path.is_file() and path.stat().st_size == end - start + 1:
            return path
        pending = path.with_suffix(".tmp")
        for attempt in range(6):
            try:
                request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(request, timeout=45) as response, pending.open("wb") as stream:
                    if response.status != 206 or response.headers.get("Content-Range") != (
                        f"bytes {start}-{end}/{total}"
                    ):
                        raise ValueError("Server returned an unexpected object range")
                    shutil.copyfileobj(response, stream, 2**20)
                if pending.stat().st_size != end - start + 1:
                    raise OSError("Incomplete object range")
                pending.replace(path)
                return path
            except OSError:
                if attempt == 5:
                    raise RuntimeError("Object range download failed; private URL suppressed") from None
                time.sleep(min(2**attempt, 10))
        raise RuntimeError("Unreachable range retry state")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        downloaded = list(pool.map(fetch, ranges))
    with temporary.open("ab") as stream:
        for part in downloaded:
            with part.open("rb") as source:
                shutil.copyfileobj(source, stream)
    if temporary.stat().st_size != total:
        raise ValueError("Assembled download has the wrong size")


def checked_download(
    url: str, path: Path, digest: str | None = None, expected_bytes: int | None = None
) -> None:
    # The caller supplies private signed URLs through a FIFO, never process arguments.
    temporary = path.with_suffix(path.suffix + ".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and digest is not None:
        if (expected_bytes is None or path.stat().st_size == expected_bytes) and file_digest(path) == digest:
            return
        raise ValueError("Existing download does not match the migration manifest")
    if expected_bytes is not None and expected_bytes > 128 * 2**20:
        download_ranges(url, temporary, expected_bytes)
        if digest is not None and file_digest(temporary) != digest:
            raise ValueError("Downloaded file SHA256 does not match the migration manifest")
        temporary.replace(path)
        shutil.rmtree(temporary.with_suffix(temporary.suffix + ".ranges"))
        return
    for attempt in range(6):
        offset = temporary.stat().st_size if temporary.exists() and expected_bytes is not None else 0
        if expected_bytes is not None and offset == expected_bytes:
            break
        if expected_bytes is not None and offset > expected_bytes:
            raise ValueError("Partial download exceeds the expected size")
        request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                if offset and response.status == 206:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {offset}-"):
                        raise ValueError("Server returned the wrong resume range")
                elif offset and response.status == 200:
                    offset = 0  # A server without range support must restart the file.
                elif offset:
                    raise ValueError("Server did not accept the resume range")
                with temporary.open("ab" if offset else "wb") as stream:
                    while chunk := response.read(8 * 2**20):
                        stream.write(chunk)
            if expected_bytes is not None and temporary.stat().st_size != expected_bytes:
                raise OSError("Download ended before the expected size")
            break
        except (OSError, TimeoutError):
            if attempt == 5:
                raise RuntimeError("Download failed after bounded retries; private URL suppressed") from None
            time.sleep(min(2**attempt, 10))
    if digest is not None and file_digest(temporary) != digest:
        raise ValueError("Downloaded file SHA256 does not match the migration manifest")
    temporary.replace(path)


def unpack(path: Path, destination: Path) -> None:
    with tarfile.open(path) as archive:
        for member in archive.getmembers():
            if not (member.isfile() or member.isdir()) or not (
                destination / member.name
            ).resolve().is_relative_to(destination.resolve()):
                raise ValueError("Unsafe archive member")
        for member in archive.getmembers():
            target = destination / member.name
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise ValueError("Archive file contents are missing")
            with source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            target.chmod(member.mode & 0o777)


def install_environment(failures: list[str]) -> None:
    try:
        tools = ROOT / "tools"
        tools.mkdir(exist_ok=True)
        uv = tools / "uv"
        if not uv.is_file():
            archive = tools / "uv.tar.gz"
            checked_download(
                "https://github.com/astral-sh/uv/releases/download/0.13.1/uv-x86_64-unknown-linux-gnu.tar.gz",
                archive,
            )
            unpack(archive, tools)
            shutil.copy2(tools / "uv-x86_64-unknown-linux-gnu/uv", uv)
            uv.chmod(0o700)
        environment = ROOT / "envs/xiaomi"
        variables = dict(
            os.environ,
            UV_CACHE_DIR=str(ROOT / "uv-cache"),
            UV_PYTHON_INSTALL_DIR=str(ROOT / "python"),
            UV_NO_PROGRESS="1",
            UV_HTTP_TIMEOUT="120",
            UV_CONCURRENT_DOWNLOADS="4",
            UV_SYSTEM_CERTS="true",
            SETUPTOOLS_USE_DISTUTILS="local",
            DS_BUILD_OPS="0",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        requirements = STAGE / "requirements-xiaomi.txt"
        requirements.write_text(REQUIREMENTS)
        excludes = STAGE / "excluded-packages.txt"
        excludes.write_text("opencv-python\n")
        with (STAGE / "environment_install.log").open("ab", buffering=0) as log:
            subprocess.run(
                [
                    str(uv),
                    "venv",
                    "--allow-existing",
                    "--managed-python",
                    "--python",
                    "3.12",
                    str(environment),
                ],
                env=variables,
                stdout=log,
                stderr=log,
                check=True,
            )
            subprocess.run(
                [str(uv), "pip", "uninstall", "--python", str(environment / "bin/python"), "opencv-python"],
                env=variables,
                stdout=log,
                stderr=log,
                check=True,
            )
            subprocess.run(
                [
                    str(uv),
                    "pip",
                    "install",
                    "--python",
                    str(environment / "bin/python"),
                    "--index-url",
                    "https://pypi.tuna.tsinghua.edu.cn/simple",
                    "-r",
                    str(requirements),
                    "--excludes",
                    str(excludes),
                ],
                env=variables,
                stdout=log,
                stderr=log,
                check=True,
            )
    except Exception as error:
        failures.append(type(error).__name__)


def main(manifest: dict | None = None) -> None:
    os.umask(0o077)
    STAGE.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(ROOT).free < 70 * 2**30:
        raise OSError("At least 70 GiB free space is required to stage this run")
    if manifest is None:
        fifo = STAGE / "download_manifest.fifo"
        if fifo.exists():
            raise FileExistsError("A migration receiver already exists; inspect its state first")
        os.mkfifo(fifo, 0o600)
        record(
            "ready_for_manifest",
            fifo=str(fifo),
            hostname=socket.gethostname(),
            uid=os.getuid(),
            free_gib=round(shutil.disk_usage(ROOT).free / 2**30, 2),
        )
    failures: list[str] = []
    installer = threading.Thread(target=install_environment, args=(failures,), daemon=True)
    installer.start()
    signal.alarm(7200)
    # Only small, temporary download authorizations traverse the interactive control channel.
    if manifest is None:
        with fifo.open() as stream:
            manifest = json.load(stream)
        fifo.unlink()
    for item in manifest["objects"]:
        destination = ROOT / item["destination"]
        if not destination.resolve().is_relative_to(ROOT):
            raise ValueError("Download destination is outside the migration root")
        record("downloading", object_key=item["key"], bytes=item["bytes"])
        if item.get("existing"):
            digest = hashlib.sha256()
            with destination.open("rb") as stream:
                while chunk := stream.read(8 * 2**20):
                    digest.update(chunk)
            if digest.hexdigest() != item["sha256"]:
                raise ValueError("Existing cluster file SHA256 does not match")
        else:
            checked_download(item["url"], destination, item["sha256"], item["bytes"])
        if destination.stat().st_size != item["bytes"]:
            raise ValueError("Downloaded size does not match")
        record("verified", object_key=item["key"], sha256=item["sha256"])
    record("extracting")
    unpack(ROOT / "xiaomi_bundle.tar", ROOT)
    source_root = manifest["source_root"]
    rewritten = 0
    for path in (ROOT / "data/xiaomi").rglob("episode_*.json"):
        episode = json.loads(path.read_text())
        for group in episode["observations"].values():
            for item in group:
                old = Path(item["path"])
                relative = old.relative_to(source_root)
                video = ROOT / relative
                if not video.is_file():
                    raise FileNotFoundError("A referenced training video is absent")
                item["path"] = str(video)
                rewritten += 1
        path.write_text(json.dumps(episode))
    # Reproduce the public config/tokenizer cache without fetching a second model.
    cache = ROOT / "hf-cache/hub/models--Qwen--Qwen3-VL-4B-Instruct"
    revision = hashlib.sha256((ROOT / "weights/qwen3-vl-processor/config.json").read_bytes()).hexdigest()[:40]
    snapshot = cache / "snapshots" / revision
    snapshot.mkdir(parents=True, exist_ok=True)
    for source in (ROOT / "weights/qwen3-vl-processor").iterdir():
        if source.is_file():
            shutil.copy2(source, snapshot / source.name)
    (cache / "refs").mkdir(exist_ok=True)
    (cache / "refs/main").write_text(revision)
    record("waiting_for_environment", rewritten_video_paths=rewritten)
    installer.join()
    if failures:
        raise RuntimeError("Environment installation failed; see environment_install.log")
    uv = ROOT / "tools/uv"
    python = ROOT / "envs/xiaomi/bin/python"
    variables = dict(
        os.environ,
        UV_CACHE_DIR=str(ROOT / "uv-cache"),
        UV_NO_PROGRESS="1",
        UV_SYSTEM_CERTS="true",
        UV_DEFAULT_INDEX="https://pypi.tuna.tsinghua.edu.cn/simple",
        SETUPTOOLS_USE_DISTUTILS="local",
        PATH=str(ROOT / "tools") + os.pathsep + os.environ.get("PATH", ""),
    )
    with (STAGE / "environment_install.log").open("ab", buffering=0) as log:
        subprocess.run(
            [
                str(uv),
                "pip",
                "install",
                "--python",
                str(python),
                "--no-deps",
                "-e",
                str(ROOT / "upstream/Xiaomi-Robotics-1/xr1"),
            ],
            env=variables,
            stdout=log,
            stderr=log,
            check=True,
        )
        variables["PYTHONPATH"] = str(ROOT / "source_snapshot")
        wheel = ROOT / "runtime/flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl"
        if wheel.is_file():
            subprocess.run(
                [str(uv), "pip", "install", "--python", str(python), "--no-deps", str(wheel)],
                env=variables,
                stdout=log,
                stderr=log,
                check=True,
            )
        else:
            subprocess.run(
                [
                    str(python),
                    "-c",
                    "import os; from comparison.bootstrap import install_xr_flash_attention; from pathlib import Path; install_xr_flash_attention(Path("
                    + repr(str(python))
                    + "),dict(os.environ))",
                ],
                env=variables,
                stdout=log,
                stderr=log,
                check=True,
            )
        variables.update(
            HF_HOME=str(ROOT / "hf-cache"),
            HF_HUB_OFFLINE="1",
            MPLCONFIGDIR=str(ROOT / "matplotlib-cache"),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        subprocess.run(
            [
                str(python),
                "-c",
                "import torch,cv2,flash_attn; from mibot.models import MIMODEL; "
                "print({'runtime_imports':'passed','torch':torch.__version__,'opencv':cv2.__version__},flush=True)",
            ],
            env=variables,
            stdout=log,
            stderr=log,
            check=True,
            timeout=600,
        )
    # Do not persist the signed URLs received through the FIFO.
    record(
        "ready",
        checkpoint_step=manifest["checkpoint_step"],
        rewritten_video_paths=rewritten,
        python=str(python),
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        if STAGE.is_dir():
            record("failed", error_type=type(error).__name__)
        else:
            print(json.dumps({"stage": "failed", "error_type": type(error).__name__}), flush=True)
        sys.exit(1)
