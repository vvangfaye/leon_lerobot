"""Submit one recorded CPU preparation attempt without disturbing GPU training."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import zlib
from pathlib import Path

from comparison.aoss_transfer import write_json
from continue_sco_migration import REMOTE_ROOT, SCO, job, rpc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--previous")
    args = parser.parse_args()
    output = Path(__file__).resolve().parents[2] / "outputs/model_comparison/followup_800k_20261111"
    intent = output / f"{args.name}.intent.json"
    if intent.exists() or job(args.name) is not None:
        raise RuntimeError("Preparation attempt already exists; reconcile its receipt")
    if args.previous:
        launch_path = output / "handoff_launch.json"
        if launch_path.exists():
            launch = json.loads(launch_path.read_text())
            pid = launch["pid"]
            cmdline = Path(f"/proc/{pid}/cmdline")
            if cmdline.exists() and args.previous.encode() in cmdline.read_bytes():
                if os.getpgid(pid) != pid:
                    raise RuntimeError("Asset handoff does not own its process group")
                os.killpg(pid, signal.SIGTERM)
            write_json(output / f"{args.previous}.handoff_launch.json", launch)
        previous = job(args.previous)
        if not previous or previous.get("ownership", {}).get("user_name") != "260010165":
            raise RuntimeError("Previous CPU preparation job identity is unknown")
        if previous["state"] not in {"SUCCEEDED", "FAILED", "SUSPENDED", "DELETED"}:
            write_json(
                output / f"{args.previous}.stop.json",
                rpc([SCO, "acp", "jobs", "stop", args.previous, "--workspace-name=share-space"]),
            )
        for _ in range(40):
            previous = job(args.previous)
            if previous["state"] in {"SUCCEEDED", "FAILED", "SUSPENDED", "DELETED"}:
                break
            time.sleep(5)
        else:
            raise RuntimeError("Previous CPU preparation has not stopped")
    source = Path(__file__).parent
    files = {
        name: (source / name).read_text() for name in ("stage_followup_on_sco.py", "sco_stage_xiaomi.py")
    }
    packed = base64.b64encode(zlib.compress(json.dumps(files).encode(), 9)).decode()
    bootstrap = (
        "import os,json,base64,zlib;from pathlib import Path;"
        f"root=Path({REMOTE_ROOT!r})/'followup_800k_20261111';p=root/'bootstrap';p.mkdir(parents=True,exist_ok=True);"
        "(root/'download_manifest.fifo').unlink(missing_ok=True);"
        f"files=json.loads(zlib.decompress(base64.b64decode({packed!r})));"
        "[(p/n).write_text(v) for n,v in files.items()];"
        "os.execvp('python3',['python3','-u',str(p/'stage_followup_on_sco.py')])"
    )
    command = shlex.join(
        ["timeout", "--signal=TERM", "--kill-after=30", "14400", "python3", "-u", "-c", bootstrap]
    )
    argv = [
        SCO,
        "acp",
        "jobs",
        "copy",
        "--workspace-name=share-space",
        "--copy-job-name=pt-6hzdyofc",
        "--name=" + args.name,
        "--job-name=260010165-nero-followup-cpu-20261111",
        "--worker-spec=n6ls.iu.i40.2c8g",
        "--worker-nodes=1",
        "--quota-type=reserved",
        "--command=" + command,
    ]
    write_json(
        intent,
        {
            "argv": argv,
            "at": time.time(),
            "max_cpu_hours": 8,
            "source_sha256": {
                name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()
            },
        },
    )
    write_json(output / f"{args.name}.receipt.json", rpc(argv))
    submitted = job(args.name)
    if submitted is None:
        raise RuntimeError("CPU job submission result is uncertain; do not resubmit")
    write_json(output / "cpu_stage_job.json", submitted)
    arguments = [
        sys.executable,
        "-u",
        str(source / "handoff_followup_assets.py"),
        "--stage-job",
        args.name,
        "--directory",
        str(output),
    ]
    with (output / "handoff.log").open("ab", buffering=0) as log:
        process = subprocess.Popen(
            arguments, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    write_json(output / "handoff_launch.json", {"pid": process.pid, "argv": arguments, "at": time.time()})
    print(json.dumps(submitted), flush=True)


if __name__ == "__main__":
    main()
