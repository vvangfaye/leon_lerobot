"""Deliver in-memory AOSS read URLs to the CPU receiver after upload completes."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from pathlib import Path

from comparison.aoss_transfer import AossClient, write_json
from continue_sco_migration import job, remote_json, worker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-job", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory
    with (directory / ".handoff.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {"pid": os.getpid(), "state": "waiting_for_upload", "stage_job": args.stage_job}
        deadline = time.monotonic() + 3 * 3600
        try:
            while time.monotonic() < deadline:
                upload = directory / "upload_status.json"
                upload_state = json.loads(upload.read_text()) if upload.exists() else {}
                current = job(args.stage_job)
                if current is None or current["state"] in {"FAILED", "SUSPENDED", "DELETED"}:
                    raise RuntimeError("The CPU asset receiver is unavailable")
                if upload_state.get("state") == "failed":
                    raise RuntimeError("The AOSS asset upload failed")
                state.update(updated_at=time.time(), upload_state=upload_state.get("state"))
                write_json(directory / "handoff_status.json", state)
                if upload_state.get("state") == "complete" and current["state"] == "RUNNING":
                    break
                time.sleep(30)
            else:
                raise TimeoutError("Asset preparation exceeded its bounded handoff window")
            manifest = json.loads((directory / "asset_manifest.json").read_text())
            signer = AossClient(
                "260010165.aoss-internal.cn-sh-01b.sensecoreapi-oss.cn",
                "leon_lerobot/followup_800k_20261111/",
            )
            try:
                objects = [
                    dict(item, url=signer.signed_url("GET", item["key"])) for item in manifest["objects"]
                ]
            finally:
                signer.close()
            intent = directory / "handoff_intent.json"
            if intent.exists():
                raise RuntimeError("A handoff was already attempted; reconcile before retrying")
            write_json(intent, {"stage_job": args.stage_job, "at": time.time(), "object_count": len(objects)})
            payload = json.dumps({"objects": objects})
            script = (
                "import os,json\n"
                "p='/mnt/afs/260010165/leon_lerobot/outputs/model_comparison/followup_800k_20261111/download_manifest.fifo'\n"
                "fd=os.open(p,os.O_WRONLY|os.O_NONBLOCK)\n"
                "os.set_blocking(fd,True)\n"
                f"data={payload!r}.encode()\n"
                "while data:\n n=os.write(fd,data);data=data[n:]\nos.close(fd)\n"
                "print(json.dumps({'delivered':True}))"
            )
            receipt = remote_json(args.stage_job, worker(args.stage_job), script)
            if not receipt.get("delivered"):
                raise RuntimeError("Asset receiver did not acknowledge delivery")
            state.update(state="delivered", updated_at=time.time(), objects=len(objects))
            write_json(directory / "handoff_status.json", state)
        except Exception as error:
            state.update(state="failed", error_type=type(error).__name__, error=str(error)[:180])
            write_json(directory / "handoff_status.json", state)
            raise


if __name__ == "__main__":
    main()
