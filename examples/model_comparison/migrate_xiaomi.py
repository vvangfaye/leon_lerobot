#!/usr/bin/env python
"""Package the active Xiaomi experiment and upload it directly to private AOSS."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import tarfile
import time
from pathlib import Path

from comparison.aoss_transfer import AossClient, write_json


def create_bundle(root: Path, queue: Path, output: Path) -> Path:
    archive = output / "xiaomi_bundle.tar"
    if archive.exists():
        return archive
    temporary = archive.with_suffix(".tar.partial")
    items = [
        (Path(__file__).resolve().parent, "source_snapshot"),
        (root / "upstream/Xiaomi-Robotics-1", "upstream/Xiaomi-Robotics-1"),
        (root / "weights/qwen3-vl-processor", "weights/qwen3-vl-processor"),
        (root / "data/xiaomi", "data/xiaomi"),
        (root / "data/lerobot", "data/lerobot"),
        (root / "data/manifest.json", "data/manifest.json"),
    ]
    excluded = {".git", "__pycache__", ".pytest_cache", ".ruff_cache"}
    with tarfile.open(temporary, "w", dereference=True) as tar:
        for source, target in items:
            paths = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.is_file())
            for path in paths:
                relative = Path() if source.is_file() else path.relative_to(source)
                if not any(part in excluded for part in relative.parts):
                    tar.add(path, arcname=str(Path(target) / relative), recursive=False)
    temporary.replace(archive)
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--reuse-bundle-manifest", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--part-mib", type=int, default=8)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("workers must be between 1 and 16")
    if not 5 <= args.part_mib <= 256:
        parser.error("part-mib must be between 5 and 256")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".transfer.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (args.output / "transfer.pid").write_text(str(os.getpid()) + "\n")
        signing_prefix = str(Path(args.prefix).parent) + "/" if args.reuse_bundle_manifest else args.prefix
        client = AossClient("260010165.aoss.cn-sh-01b.sensecoreapi-oss.cn", signing_prefix)
        status = {"pid": os.getpid(), "started_at": time.time(), "state": "preparing", "objects": []}
        write_json(args.output / "transfer_status.json", status)

        def progress(state: dict) -> None:
            status.update(
                state="uploading",
                current=state["key"],
                uploaded_bytes=state["uploaded_bytes"],
                total_bytes=state["source_identity"]["bytes"],
                updated_at=time.time(),
            )
            write_json(args.output / "transfer_status.json", status)
            print(
                json.dumps({k: status[k] for k in ["state", "current", "uploaded_bytes", "total_bytes"]}),
                flush=True,
            )

        try:
            if args.probe:
                source = args.output / "multipart_probe.bin"
                if not source.exists():
                    source.write_bytes(os.urandom(11 * 2**20))
                state = client.upload(
                    source,
                    args.prefix + "multipart_probe.bin",
                    args.output / "multipart_probe.json",
                    part_size=5 * 2**20,
                    workers=2,
                    progress=progress,
                )
                response = client.request("GET", state["key"])
                client.require(response, (200,))
                import hashlib

                if hashlib.sha256(response.content).hexdigest() != state["sha256"]:
                    raise ValueError("Multipart probe full download SHA256 mismatch")
                status["probe_download_sha256_match"] = True
            else:
                # Open the resolved checkpoint before other work, keeping its inode stable.
                run = Path(json.loads((args.queue / "status.json").read_text())["jobs"][0]["output"])
                checkpoint = (args.checkpoint or (run / "last.ckpt")).resolve(strict=True)
                with checkpoint.open("rb") as pinned:
                    # /proc/self/fd is only a local source handle; file data go over HTTPS.
                    source = Path(f"/proc/self/fd/{pinned.fileno()}")
                    record = client.upload(
                        source,
                        args.prefix + "checkpoints/" + checkpoint.name,
                        args.output / "checkpoint_upload.json",
                        workers=args.workers,
                        part_size=args.part_mib * 2**20,
                        progress=progress,
                    )
                    record["original_path"] = str(checkpoint)
                    status["objects"].append(record)
                    write_json(args.output / "transfer_status.json", status)
                if args.reuse_bundle_manifest:
                    previous = json.loads(args.reuse_bundle_manifest.read_text())
                    bundles = [r for r in previous["objects"] if r["key"].endswith("/xiaomi_bundle.tar")]
                    if len(bundles) != 1 or previous["source_root"] != str(args.root):
                        raise ValueError("Expected one bundle for the same source root")
                    record = bundles[0]
                    # Reuse a verified immutable data object in this user's existing bucket.
                    response = client.request("HEAD", record["key"])
                    client.require(response, (200,))
                    if (
                        int(response.headers["Content-Length"]) != record["source_identity"]["bytes"]
                        or response.headers["ETag"].strip('"') != record["etag"]
                    ):
                        raise ValueError("Previously uploaded bundle changed")
                else:
                    bundle = create_bundle(args.root, args.queue, args.output)
                    record = client.upload(
                        bundle,
                        args.prefix + bundle.name,
                        args.output / "bundle_upload.json",
                        workers=args.workers,
                        part_size=args.part_mib * 2**20,
                        progress=progress,
                    )
                status["objects"].append(record)
                manifest = {
                    "schema_version": 1,
                    "source_root": str(args.root),
                    "checkpoint_step": int(checkpoint.stem.removeprefix("step-")),
                    "objects": [
                        {k: r[k] for k in ["key", "sha256", "etag", "source_identity"]}
                        for r in status["objects"]
                    ],
                }
                path = args.output / "migration_manifest.json"
                write_json(path, manifest)
                client.upload(
                    path, args.prefix + path.name, args.output / "manifest_upload.json", progress=progress
                )
            status.update(state="complete", finished_at=time.time())
            write_json(args.output / "transfer_status.json", status)
            print(json.dumps({"state": "complete", "output": str(args.output)}), flush=True)
        except Exception as error:
            # Never include HTTP exceptions or subprocess stdout containing a private URL.
            status.update(
                state="failed",
                error_type=type(error).__name__,
                error=str(error)[:180],
                updated_at=time.time(),
            )
            write_json(args.output / "transfer_status.json", status)
            raise
        finally:
            client.close()


if __name__ == "__main__":
    main()
