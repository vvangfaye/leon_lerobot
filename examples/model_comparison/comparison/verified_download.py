"""Resume a checksum-verified range download without a second full-sized copy."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .aoss_transfer import write_json
from .assets import sha256


def download_verified(
    url: str,
    target: Path,
    size: int,
    digest: str,
    *,
    workers: int = 8,
    block_size: int = 16 * 2**20,
    reserve_bytes: int = 4 * 2**30,
    progress: Callable[[dict], None] | None = None,
) -> dict:
    if size < 1 or len(digest) != 64 or workers < 1 or block_size < 1:
        raise ValueError("Invalid verified download request")
    target.parent.mkdir(parents=True, exist_ok=True)
    identity = {"bytes": size, "sha256": digest, "block_size": block_size}
    partial = target.with_suffix(target.suffix + ".partial")
    journal = target.with_suffix(target.suffix + ".download.json")
    with target.with_suffix(target.suffix + ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if target.exists():
            if target.stat().st_size != size or sha256(target) != digest:
                raise ValueError("Existing target does not match the requested checkpoint")
            return {**identity, "path": str(target), "verified": True, "reused": True}
        state = json.loads(journal.read_text()) if journal.exists() else {**identity, "done": {}}
        if any(state.get(key) != value for key, value in identity.items()):
            raise ValueError("Partial download belongs to a different object")
        allocated = partial.stat().st_blocks * 512 if partial.exists() else 0
        if shutil.disk_usage(target.parent).free < max(0, size - allocated) + reserve_bytes:
            raise OSError("Insufficient free disk for this checkpoint and the required reserve")
        descriptor = os.open(partial, os.O_RDWR | os.O_CREAT, 0o600)
        guard = threading.Lock()
        try:
            os.ftruncate(descriptor, size)
            if hasattr(os, "posix_fallocate"):
                os.posix_fallocate(descriptor, 0, size)
            count = (size + block_size - 1) // block_size
            for index, expected in list(state["done"].items()):
                start = int(index) * block_size
                existing = os.pread(descriptor, min(block_size, size - start), start)
                if hashlib.sha256(existing).hexdigest() != expected:
                    del state["done"][index]
            write_json(journal, state)

            def fetch(index: int) -> None:
                start, end = index * block_size, min(size, (index + 1) * block_size) - 1
                for attempt in range(4):
                    try:
                        position = start
                        checksum = hashlib.sha256()
                        with requests.get(
                            url,
                            headers={"Range": f"bytes={start}-{end}"},
                            stream=True,
                            timeout=(15, 120),
                            allow_redirects=False,
                        ) as response:
                            if (
                                response.status_code != 206
                                or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
                            ):
                                raise ValueError("Server returned an unexpected checkpoint byte range")
                            for chunk in response.iter_content(2**20):
                                if not chunk:
                                    continue
                                if position + len(chunk) > end + 1:
                                    raise ValueError("Checkpoint byte range exceeded its declared size")
                                checksum.update(chunk)
                                remaining = memoryview(chunk)
                                while remaining:
                                    written = os.pwrite(descriptor, remaining, position)
                                    if not written:
                                        raise OSError("Checkpoint write made no progress")
                                    position += written
                                    remaining = remaining[written:]
                        if position != end + 1:
                            raise OSError("Checkpoint byte range was incomplete")
                        break
                    except (requests.RequestException, OSError):
                        if attempt == 3:
                            raise RuntimeError(
                                "Checkpoint range transfer failed; private URL omitted"
                            ) from None
                        time.sleep(min(2**attempt, 8))
                with guard:
                    state["done"][str(index)] = checksum.hexdigest()
                    write_json(journal, state)
                    if progress:
                        downloaded = sum(min(block_size, size - int(i) * block_size) for i in state["done"])
                        progress({"downloaded_bytes": downloaded, "total_bytes": size})

            pending = [i for i in range(count) if str(i) not in state["done"]]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(fetch, pending))
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        if sha256(partial) != digest:
            raise ValueError("Completed checkpoint failed SHA-256 verification")
        partial.replace(target)
        state.update(verified=True, finished_at=time.time())
        write_json(journal, state)
        return {**identity, "path": str(target), "verified": True, "reused": False}
