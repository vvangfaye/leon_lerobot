"""Prepare and upload the two remaining native models without copying environments."""

from __future__ import annotations

import argparse
import base64
import csv
import fcntl
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import time
import zipfile
from pathlib import Path

from comparison.aoss_transfer import AossClient, write_json

ROOT = Path(__file__).resolve().parents[2] / "outputs/model_comparison"
OUTPUT = ROOT / "followup_800k_20261111"
PREFIX = "leon_lerobot/followup_800k_20261111/"
COMPILED = {"flash-attn", "natten", "transformer-engine", "xformers"}


def environment_snapshot(python: Path) -> list[dict]:
    code = """import importlib.metadata as m,json
result=[]
for d in m.distributions():
 result.append({'name':d.metadata['Name'],'version':d.version,'path':str(d._path),'files':[str(p) for p in (d.files or [])],'wheel':d.read_text('WHEEL'),'direct_url':bool(d.read_text('direct_url.json'))})
print(json.dumps(result))
"""
    return json.loads(subprocess.check_output([str(python), "-c", code], text=True))


def repack_wheel(item: dict, destination: Path) -> Path:
    """Preserve installed native bytes and wheel tags; regenerate only RECORD."""
    metadata = Path(item["path"])
    root = metadata.parent
    tag = next(line[5:] for line in item["wheel"].splitlines() if line.startswith("Tag: "))
    name = re.sub(r"[-_.]+", "_", item["name"])
    wheel = destination / f"{name}-{item['version']}-{tag}.whl"
    if wheel.is_file():
        return wheel
    records = []
    temporary = wheel.with_suffix(".partial")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for relative in sorted(item["files"]):
            path = Path(relative)
            if ".." in path.parts or path.name in {"RECORD", "INSTALLER", "REQUESTED", "direct_url.json"}:
                continue
            source = root / path
            if not source.is_file() or source.suffix == ".pyc":
                continue
            data = source.read_bytes()
            archive.writestr(path.as_posix(), data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            records.append([path.as_posix(), "sha256=" + digest, str(len(data))])
        record = metadata.name + "/RECORD"
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerows(records + [[record, "", ""]])
        archive.writestr(record, stream.getvalue())
    temporary.replace(wheel)
    return wheel


def prepare() -> dict:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    runtime = OUTPUT / "runtime"
    runtime.mkdir(exist_ok=True)
    wheels = []
    snapshots = {}
    for model in ("g05", "cosmos"):
        snapshot = environment_snapshot(ROOT / "envs" / model / "bin/python")
        snapshots[model] = [{k: item[k] for k in ("name", "version")} for item in snapshot]
        requirements = []
        for item in snapshot:
            normalized = re.sub(r"[-_.]+", "-", item["name"]).lower()
            if normalized in {"g05", "cosmos-policy", "galaxea-vla", "galaxeavla"}:
                continue
            if normalized in COMPILED:
                wheel = repack_wheel(item, runtime)
                wheels.append(wheel)
                continue
            name = "opencv-python-headless" if normalized == "opencv-python" else item["name"]
            requirements.append(f"{name}=={item['version']}")
        (OUTPUT / f"requirements-{model}.txt").write_text("\n".join(sorted(set(requirements))) + "\n")
    write_json(OUTPUT / "environment_versions.json", snapshots)
    bundle = OUTPUT / "followup_bundle.tar"
    if not bundle.is_file():
        exclusions = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv"}
        sources = [
            (Path(__file__).parent, "followup_800k_20261111/source_snapshot"),
            (ROOT / "upstream/GalaxeaVLA", "upstream/GalaxeaVLA"),
            (ROOT / "upstream/cosmos-policy", "upstream/cosmos-policy"),
            (ROOT / "data/cosmos", "data/cosmos"),
            (ROOT / "weights/g05/qwen3_5_2b_base_processor", "weights/g05/qwen3_5_2b_base_processor"),
        ]
        with tarfile.open(bundle.with_suffix(".partial"), "w", dereference=True) as archive:
            for source, target in sources:
                for path in sorted(source.rglob("*")):
                    if path.is_file() and not any(
                        part in exclusions for part in path.relative_to(source).parts
                    ):
                        archive.add(
                            path, arcname=str(Path(target) / path.relative_to(source)), recursive=False
                        )
            for model in ("g05", "cosmos"):
                archive.add(
                    OUTPUT / f"requirements-{model}.txt",
                    arcname=f"followup_800k_20261111/requirements-{model}.txt",
                )
            for path in (ROOT / "weights/cosmos").iterdir():
                if path.is_file() and path.suffix != ".pt":
                    archive.add(path, arcname="weights/cosmos/" + path.name)
            archive.add(
                ROOT / "weights/g05/g05-base/dataset_stats.json",
                arcname="weights/g05/g05-base/dataset_stats.json",
            )
        bundle.with_suffix(".partial").replace(bundle)
    assets = [
        (
            ROOT / "weights/g05/g05-base/checkpoints/model_state_dict.pt",
            "weights/g05/g05-base/checkpoints/model_state_dict.pt",
        ),
        (ROOT / "weights/g05/action_tokenizer.pt", "weights/g05/action_tokenizer.pt"),
        (
            ROOT / "weights/cosmos/Cosmos-Policy-ALOHA-Predict2-2B.pt",
            "weights/cosmos/Cosmos-Policy-ALOHA-Predict2-2B.pt",
        ),
        (
            ROOT / "weights/cosmos-assets/tokenizer/tokenizer.pth",
            "weights/cosmos-assets/tokenizer/tokenizer.pth",
        ),
        (bundle, "followup_800k_20261111/followup_bundle.tar"),
        *[(wheel, "followup_800k_20261111/runtime/" + wheel.name) for wheel in sorted(set(wheels))],
    ]
    plan = {
        "source_root": str(ROOT),
        "prefix": PREFIX,
        "assets": [{"path": str(p), "destination": d, "bytes": p.stat().st_size} for p, d in assets],
    }
    write_json(OUTPUT / "asset_plan.json", plan)
    return plan


def upload(plan: dict) -> None:
    with (OUTPUT / ".upload.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = {"state": "uploading", "pid": os.getpid(), "started_at": time.time(), "objects": []}
        client = AossClient("260010165.aoss.cn-sh-01b.sensecoreapi-oss.cn", PREFIX)
        try:
            for i, item in enumerate(plan["assets"]):
                key = PREFIX + item["destination"]

                def progress(state: dict, current_key: str = key, total_bytes: int = item["bytes"]) -> None:
                    status.update(
                        current=current_key,
                        uploaded_bytes=state["uploaded_bytes"],
                        current_bytes=total_bytes,
                        updated_at=time.time(),
                    )
                    write_json(OUTPUT / "upload_status.json", status)

                receipt = client.upload(
                    Path(item["path"]),
                    key,
                    OUTPUT / f"asset_{i:02d}.json",
                    workers=16,
                    part_size=8 * 2**20,
                    progress=progress,
                )
                status["objects"].append(
                    {
                        "key": key,
                        "destination": item["destination"],
                        "sha256": receipt["sha256"],
                        "bytes": item["bytes"],
                        "etag": receipt["etag"],
                    }
                )
                write_json(OUTPUT / "upload_status.json", status)
                print(json.dumps({"completed": item["destination"], "bytes": item["bytes"]}), flush=True)
            status.update(state="complete", finished_at=time.time())
            write_json(OUTPUT / "upload_status.json", status)
            write_json(
                OUTPUT / "asset_manifest.json", {"objects": status["objects"], "source_root": str(ROOT)}
            )
        except Exception as error:
            status.update(state="failed", error_type=type(error).__name__)
            write_json(OUTPUT / "upload_status.json", status)
            raise
        finally:
            client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    plan = prepare()
    print(
        json.dumps({"assets": len(plan["assets"]), "total_bytes": sum(a["bytes"] for a in plan["assets"])}),
        flush=True,
    )
    if args.upload:
        upload(plan)
