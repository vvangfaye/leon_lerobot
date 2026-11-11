"""Run on slai-jiang2: submit the two bounded jobs after Xiaomi succeeds."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from comparison.sco_control import REMOTE

SCO = "/home/faye/.local/bin/sco"
WORKSPACE = "share-space"
OWNER = "260010165"
ACTIVE = {
    "RUNNING",
    "STARTING",
    "QUEUEING",
    "CREATING",
    "RESTARTING",
    "RECOVERING",
    "SUSPENDING",
    "WAITING",
    "INIT",
}


def write(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def cli(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [SCO, "acp", "jobs", *args, "--workspace-name=" + WORKSPACE],
        capture_output=True,
        text=True,
        timeout=60,
    )


def describe(name: str) -> dict | None:
    result = cli(["describe", name, "-o", "json"])
    if result.returncode:
        if "trainingjobnotfound" in (result.stdout + result.stderr).lower():
            return None
        raise RuntimeError("Could not verify SCO job state")
    job = json.loads(result.stdout)
    if job.get("ownership", {}).get("user_name") != OWNER:
        raise RuntimeError("The job belongs to a different account")
    return {key: job.get(key) for key in ("name", "uid", "state")}


def allocations() -> list[dict]:
    allocated = []
    for state in sorted(ACTIVE):
        for page in range(1, 101):
            result = cli(
                [
                    "list",
                    "--user-name=" + OWNER,
                    "--state=" + state,
                    "--page-size=5",
                    "--page-token=" + str(page),
                    "-o",
                    "json",
                ]
            )
            if "no jobs found" in (result.stdout + result.stderr).lower():
                break
            if result.returncode:
                raise RuntimeError("Could not audit reserved GPU allocations")
            jobs = json.loads(result.stdout)
            for job in jobs:
                if job.get("scheduling", {}).get("quota_type") != "RESERVED":
                    continue
                gpus = sum(
                    int(
                        spec.get("requests", {}).get(
                            "nvidia.com/gpu", spec.get("requests", {}).get("device", 0)
                        )
                        or 0
                    )
                    * int(spec.get("replicas", 1))
                    for role in job.get("roles", [])
                    for spec in role.get("resource_spec", [])
                )
                if gpus:
                    allocated.append({"name": job["name"], "gpus": gpus, "state": state})
            if len(jobs) < 5:
                break
    return allocated


def observe(name: str, script: str) -> dict:
    workers = cli(["get-workers", name])
    pods = list(dict.fromkeys(re.findall(r"pt-[a-z0-9]+-worker-\d+", workers.stdout)))
    if workers.returncode or len(pods) != 1:
        raise RuntimeError("No single worker available for observation")
    request = {"job": name, "worker": pods[0], "script": script, "timeout": 30}
    result = subprocess.run(
        [sys.executable, "-c", REMOTE], input=json.dumps(request), capture_output=True, text=True, timeout=75
    )
    response = json.loads(result.stdout)
    if response.get("exit_code") != 0:
        raise RuntimeError("Worker observation failed")
    output = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", response["output"])
    for match in re.finditer(r"\{", output):
        try:
            return json.JSONDecoder().raw_decode(output[match.start() :])[0]
        except json.JSONDecodeError:
            continue
    raise RuntimeError("Worker observation contained no JSON")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    root = args.plan.parent
    plan = json.loads(args.plan.read_text())
    if (root / "cancelled.json").exists() or plan.get("cancelled"):
        raise RuntimeError("This follow-up queue was cancelled by the user; explicit resumption is required")
    with (root / ".controller.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_path = root / "status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {"jobs": {}}
        status.update(pid=os.getpid(), state="waiting_for_prerequisites")
        deadline = time.monotonic() + 96 * 3600

        def save(**changes: object) -> None:
            status.update(updated_at=time.time(), **changes)
            write(status_path, status)
            print(json.dumps({k: status[k] for k in ("state", "updated_at")}), flush=True)

        try:
            while time.monotonic() < deadline:
                initial = describe(plan["predecessor"]["name"])
                stage = describe(plan["staging"]["name"])
                if not initial or initial["uid"] != plan["predecessor"]["uid"]:
                    raise RuntimeError("Xiaomi job identity changed")
                if not stage or stage["uid"] != plan["staging"]["uid"]:
                    raise RuntimeError("Asset preparation job identity changed")
                if initial["state"] in {"FAILED", "SUSPENDED", "DELETED"}:
                    raise RuntimeError("Xiaomi did not finish successfully; the next models were not started")
                if stage["state"] in {"FAILED", "SUSPENDED", "DELETED"}:
                    raise RuntimeError("Assets or environments failed validation")
                save(predecessor=initial, staging=stage)
                if initial["state"] == stage["state"] == "SUCCEEDED":
                    break
                time.sleep(60)
            else:
                raise TimeoutError("Prerequisites exceeded the bounded queue lifetime")
            for item in plan["models"]:
                model = item["model"]
                for attempt in range(1, 3):
                    name = item["name"] if attempt == 1 else item["name"] + "r"
                    existing = describe(name)
                    record = status["jobs"].setdefault(name, {"model": model, "attempt": attempt})
                    if (
                        existing is not None
                        and not record.get("uid")
                        and not (root / f"{name}.intent.json").exists()
                    ):
                        raise RuntimeError("Existing job has no submission record for this queue")
                    if existing is None:
                        intent = root / f"{name}.intent.json"
                        if intent.exists():
                            raise RuntimeError("A prior submission is uncertain; refusing a duplicate")
                        while allocations():
                            save(state="waiting_for_reserved_gpu_release", current=model)
                            time.sleep(60)
                            if time.monotonic() > deadline:
                                raise TimeoutError("GPU allocation wait exceeded the queue limit")
                        argv = [
                            "copy",
                            "--copy-job-name=" + plan["template"],
                            "--name=" + name,
                            "--job-name=" + OWNER + "-nero-" + model + "-800k-20261111",
                            "--worker-spec=n6ls.iu.i40.4.32c512g",
                            "--worker-nodes=1",
                            "--quota-type=reserved",
                            "--command=" + item["command"],
                        ]
                        write(intent, {"at": time.time(), "model": model, "argv": argv, "max_gpu_hours": 120})
                        result = cli(argv)
                        write(
                            root / f"{name}.receipt.json",
                            {"returncode": result.returncode, "message": result.stdout[-800:]},
                        )
                        existing = describe(name)
                        if existing is None:
                            raise RuntimeError("No verified job ID after submission; no duplicate retry")
                    if record.get("uid") and record["uid"] != existing["uid"]:
                        raise RuntimeError("A saved model job changed identity")
                    record["uid"] = existing["uid"]
                    save(state="training", current=model)
                    observation_errors = 0
                    while time.monotonic() < deadline:
                        current = describe(name)
                        if not current or current["uid"] != record["uid"]:
                            raise RuntimeError("Running model identity is unavailable")
                        record["state"] = current["state"]
                        if current["state"] == "RUNNING":
                            record.setdefault("running_since", time.time())
                            try:
                                path = (
                                    plan["remote_root"]
                                    + "/followup_800k_20261111/runs/"
                                    + model
                                    + "/run_status.json"
                                )
                                record["runtime"] = observe(
                                    name,
                                    "from pathlib import Path\np=Path("
                                    + repr(path)
                                    + ")\nprint(p.read_text() if p.exists() else '{}')",
                                )
                                observation_errors = 0
                            except (RuntimeError, subprocess.TimeoutExpired, ValueError):
                                observation_errors += 1
                                record["observation_errors"] = observation_errors
                        save()
                        if current["state"] == "SUCCEEDED":
                            # The entrypoint exits zero only after verifying the native final checkpoint.
                            record["completed_at"] = time.time()
                            break
                        if current["state"] in {"FAILED", "SUSPENDED", "DELETED"}:
                            elapsed = time.time() - record.get("running_since", time.time())
                            if current["state"] == "FAILED" and attempt == 1 and elapsed > 27 * 3600:
                                break
                            raise RuntimeError(f"{model} failed; checkpoint retained and queue stopped")
                        time.sleep(60)
                    else:
                        raise TimeoutError("Model exceeded the bounded queue lifetime")
                    if record["state"] == "SUCCEEDED":
                        break
                else:
                    raise RuntimeError("Resume attempt limit reached")
            save(state="complete", current=None)
        except Exception as error:
            save(state="needs_attention", error_type=type(error).__name__, error=str(error)[:240])
            raise


if __name__ == "__main__":
    main()
