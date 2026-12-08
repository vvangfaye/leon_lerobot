#!/usr/bin/env python3
"""Fetch or verify the pinned AgileX NERO MuJoCo model and mesh files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = ROOT / "outputs/robot_harness/mujoco/official"
REPO = "agilexrobotics/agx_arm_sim"
COMMIT = "f8cd8b147c75d59e14f90fb0646770eefa268ed0"
SUBDIRECTORY = "mujoco/agilex_arm/agilex_nero"
MAX_ASSET_BYTES = 16 * 1024 * 1024
EXPECTED_BLOBS = {
    "UPSTREAM_README.md": "982ea27d0b8ac540a3e80e34b390c7103884eaac",
    "nero.xml": "64f4ac48d1f250c5d0d751ca267f9b74a1c6baf9",
    "nero_arm.xml": "d4d5edac41dd74b05beb5d17b8959f2f501ccf4a",
    "scene.xml": "fe50b18a0eeda0242640742f53333be1a5b41669",
    "scene_nero_arm.xml": "5113d946b46bc25d493c2a0854361bfedddc0c92",
    "assets/base_link.obj": "3ae6ca1a0ba4c8c9a2c54298ec1077cc0f00f2e8",
    "assets/link1.obj": "864b53559ccb93dfb911315d5cce1b46df46daf5",
    "assets/link2.obj": "a989397f3c7ae66f76e8939774474c6ba976a953",
    "assets/link3.obj": "f346704e9db2811907ab10573027833561fc9bc3",
    "assets/link4.obj": "b307afbf27faaff3975a67ee14c52b75559b79c0",
    "assets/link5.obj": "548baac55ba7b48a8d1bf98febc172cf3b9b89c8",
    "assets/link6.obj": "774d58dc5af2b8976af04db3e0ae42dc132ae881",
    "assets/link7.obj": "835a54bf7a47312a637377b482f9b9c34e166016",
    "assets/gripper_flange.stl": "b15a867f76655e5502772486fe4028a2baaaf576",
    "assets/gripper_base.stl": "a7d0ea8c83d8afb569a7372d5152a7648e3920b9",
    "assets/gripper_link1.stl": "a30d8f2e44a81db32a1f7a0e06eb87416b5cb60a",
    "assets/gripper_link2.stl": "be37a66e4cfce7c4254ce817f4fb2c51f44a5701",
}


def source_path(name: str) -> str:
    return "README.md" if name == "UPSTREAM_README.md" else f"{SUBDIRECTORY}/{name}"


def git_blob_sha(data: bytes) -> str:
    # Git blob identity uses SHA-1 with a type and size header.
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def verify_or_fetch(output: Path, *, verify_only: bool, source: Path | None) -> list[dict[str, str | int]]:
    manifest = []
    for name, expected_sha in EXPECTED_BLOBS.items():
        path = output / name
        existing = path.read_bytes() if path.is_file() else b""
        if git_blob_sha(existing) == expected_sha:
            data = existing
        else:
            if verify_only:
                raise ValueError(f"Missing or invalid pinned asset: {path}")
            upstream_path = source_path(name)
            if source is None:
                url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{upstream_path}"
                with urlopen(url, timeout=20) as response:
                    data = response.read(MAX_ASSET_BYTES + 1)
            else:
                data = (source / upstream_path).read_bytes()
            if len(data) > MAX_ASSET_BYTES or git_blob_sha(data) != expected_sha:
                raise ValueError(f"Downloaded bytes do not match pinned Git blob: {name}")
            atomic_write(path, data)
        manifest.append(
            {
                "path": name,
                "upstream_path": source_path(name),
                "size": len(data),
                "git_blob_sha1": expected_sha,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    return manifest


def write_provenance(output: Path, manifest: list[dict[str, str | int]]) -> None:
    source_url = f"https://github.com/{REPO}/blob/{COMMIT}/README.md"
    license_note = (
        "Upstream license declaration: MIT License\n"
        f"Source: {source_url}#license\n"
        "The pinned upstream commit provides this declaration in its README.\n"
        "See UPSTREAM_README.md for the unmodified upstream text.\n"
    )
    atomic_write(output / "LICENSE", license_note.encode())
    provenance = {
        "repository": f"https://github.com/{REPO}",
        "commit": COMMIT,
        "license_declared_by_upstream": "MIT",
        "license_source": source_url,
        "files": manifest,
    }
    atomic_write(output / "provenance.json", (json.dumps(provenance, indent=2) + "\n").encode())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify-only", action="store_true", help="Check the local cache without network or writes."
    )
    mode.add_argument(
        "--source", type=Path, help="Use a local checkout or unpacked archive of the pinned commit."
    )
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    try:
        manifest = verify_or_fetch(output, verify_only=args.verify_only, source=args.source)
        if not args.verify_only:
            write_provenance(output, manifest)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"NERO assets: {exc}\n")
    size = sum(int(entry["size"]) for entry in manifest)
    print(f"Verified {len(manifest)} AgileX NERO files ({size:,} bytes) at {output}")


if __name__ == "__main__":
    main()
