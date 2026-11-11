"""Freeze the two sequential SCO entrypoints and their explicit sample budgets."""

from __future__ import annotations

import base64
import hashlib
import json
import shlex
import zlib
from pathlib import Path

REMOTE_ROOT = "/mnt/afs/260010165/leon_lerobot/outputs/model_comparison"


def runtime_sources(source: Path) -> dict[str, str]:
    paths = [
        source / "run.py",
        source / "train_sequential.py",
        source / "run_sco_followup.py",
        source / "stage_followup_on_sco.py",
        source / "sco_stage_xiaomi.py",
        *sorted((source / "comparison").glob("*.py")),
    ]
    return {str(path.relative_to(source)): path.read_text() for path in paths}


def entrypoint(model: str, sources: dict[str, str]) -> str:
    if model not in {"g05", "cosmos"}:
        raise ValueError("Only the two authorized remaining models are supported")
    packed = base64.b64encode(zlib.compress(json.dumps(sources).encode(), 9)).decode()
    code = (
        "import os,json,base64,zlib;from pathlib import Path;"
        f"root=Path({REMOTE_ROOT!r});target=root/'followup_800k_20261111/source_snapshot';"
        f"files=json.loads(zlib.decompress(base64.b64decode({packed!r})));"
        "[(target/n).parent.mkdir(parents=True,exist_ok=True) for n in files];"
        "[(target/n).write_text(v) for n,v in files.items()];"
        f"python=str(root/'envs'/{model!r}/'bin/python');"
        f"os.execve(python,[python,'-u',str(target/'run_sco_followup.py'),'--model',{model!r}],os.environ)"
    )
    command = shlex.join(
        ["timeout", "--signal=TERM", "--kill-after=120", "108000", "python3", "-u", "-c", code]
    )
    if len(command.encode()) >= 125000:
        raise ValueError("SCO command exceeds the safe single-argument limit")
    return command


def build_plan(source: Path, staging: dict) -> dict:
    sources = runtime_sources(source)
    return {
        "schema_version": 1,
        "target_samples_per_model": 800000,
        "template": "pt-6hzdyofc",
        "remote_root": REMOTE_ROOT,
        "predecessor": {"name": "nero-xr-speed-1111a", "uid": "3e3c78946af7404883665f2fd89013dc"},
        "staging": {"name": staging["name"], "uid": staging["uid"]},
        "source_sha256": {name: hashlib.sha256(text.encode()).hexdigest() for name, text in sources.items()},
        "models": [
            {"model": model, "name": f"nero-{model}-800k-1111a", "command": entrypoint(model, sources)}
            for model in ("g05", "cosmos")
        ],
    }


if __name__ == "__main__":
    source = Path(__file__).parent
    directory = source.parents[1] / "outputs/model_comparison/followup_800k_20261111"
    if (directory / "cancelled.json").exists():
        raise RuntimeError("The user cancelled this follow-up queue; do not regenerate it automatically")
    staging = json.loads((directory / "cpu_stage_job.json").read_text())
    plan = build_plan(source, staging)
    (directory / "queue_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (directory / "deployment_sources.json").write_text(json.dumps(runtime_sources(source)) + "\n")
    print(
        json.dumps(
            {
                "models": [x["name"] for x in plan["models"]],
                "command_bytes": [len(x["command"].encode()) for x in plan["models"]],
                "source_files": len(plan["source_sha256"]),
            }
        )
    )
