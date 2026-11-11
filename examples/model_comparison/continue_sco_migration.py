"""Finish one authorized Xiaomi migration after the independent AOSS upload completes."""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import time
import zlib
from pathlib import Path

from comparison.aoss_transfer import AossClient, write_json
from comparison.sco_control import execute

SCO = "/home/faye/.local/bin/sco"
STAGE_JOB = "nero-xr-stage-1110d"
GPU_JOB = "nero-xr-b8-resume-1110a"
REMOTE_ROOT = "/mnt/afs/260010165/leon_lerobot/outputs/model_comparison"
RPC = r"""
import json, re, subprocess, sys
request = json.load(sys.stdin)
result = subprocess.run(request['argv'], capture_output=True, text=True, timeout=40)
if result.returncode:
    print(json.dumps({'returncode':result.returncode,'error':(result.stdout+result.stderr)[-500:]}))
elif request.get('mode')=='job':
    value=json.loads(result.stdout)
    print(json.dumps({'returncode':0,'job':{k:value.get(k) for k in ['name','uid','state','ownership']}}))
elif request.get('mode')=='workers':
    print(json.dumps({'returncode':0,'workers':re.findall(r'pt-[a-z0-9]+-worker-\d+',result.stdout)}))
elif request.get('mode')=='list':
    values=[] if result.stdout.strip()=='No jobs found' else json.loads(result.stdout)
    summary=[]
    for job in values:
        gpu=0
        for role in job.get('roles',[]):
            for spec in role.get('resource_spec',[]):
                resources=spec.get('requests',{})
                gpu+=int(resources.get('nvidia.com/gpu',resources.get('device',0)) or 0)*int(spec.get('replicas',1))
        summary.append({'name':job.get('name'),'state':job.get('state'),'quota':job.get('scheduling',{}).get('quota_type'),'gpus':gpu})
    print(json.dumps({'returncode':0,'jobs':summary}))
else:
    print(json.dumps({'returncode':0,'message':result.stdout[-1000:]}))
"""


def rpc(argv: list[str], mode: str = "text") -> dict:
    command = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=8",
        "slai-jiang2-local",
        "python3 -c " + shlex.quote(RPC),
    ]
    # Retry only observations. A failed submit/stop response must be reconciled
    # by its unique job name instead of replaying a possibly completed mutation.
    attempts = 4 if mode in {"job", "workers", "list"} else 1
    for attempt in range(attempts):
        try:
            result = subprocess.run(
                command,
                input=json.dumps({"argv": argv, "mode": mode}),
                text=True,
                capture_output=True,
                timeout=60,
            )
            if result.returncode == 0:
                return json.loads(result.stdout)
        except (subprocess.TimeoutExpired, json.JSONDecodeError):
            pass
        if attempt + 1 < attempts:
            time.sleep(min(2**attempt, 8))
    raise RuntimeError("SCO control connection failed after bounded retries")


def job(name: str) -> dict | None:
    result = rpc([SCO, "acp", "jobs", "describe", name, "--workspace-name=share-space", "-o", "json"], "job")
    if result.get("returncode") and "trainingjobnotfound" not in result.get("error", "").lower():
        raise RuntimeError("SCO could not verify the job state; no create or stop action was inferred")
    return result.get("job")


def worker(name: str) -> str:
    result = rpc([SCO, "acp", "jobs", "get-workers", name, "--workspace-name=share-space"], "workers")
    values = list(dict.fromkeys(result.get("workers", [])))
    if len(values) != 1:
        raise RuntimeError("Expected exactly one worker for this migration job")
    return values[0]


def remote_json(name: str, pod: str, script: str) -> dict:
    response = execute(name, pod, script)
    if response.get("exit_code") != 0:
        raise RuntimeError("Cluster verification command failed")
    output = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", response["output"])
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", output):
        try:
            value, _ = decoder.raw_decode(output[match.start() :])
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            continue
    raise RuntimeError("Cluster verification did not return JSON")


def reserved_allocations() -> list[dict]:
    result = []
    for state in [
        "RUNNING",
        "STARTING",
        "QUEUEING",
        "CREATING",
        "RESTARTING",
        "RECOVERING",
        "SUSPENDING",
        "WAITING",
        "INIT",
    ]:
        for page in range(1, 101):
            response = rpc(
                [
                    SCO,
                    "acp",
                    "jobs",
                    "list",
                    "--workspace-name=share-space",
                    "--user-name=260010165",
                    "--state=" + state,
                    "--page-size=5",
                    "--page-token=" + str(page),
                    "-o",
                    "json",
                ],
                "list",
            )
            if response.get("returncode"):
                # An empty result is rendered as prose by this CLI version.
                if "No jobs found" in response.get("error", ""):
                    break
                raise RuntimeError("Could not finish the current reserved allocation audit")
            jobs = response.get("jobs", [])
            result.extend(j for j in jobs if j["quota"] == "RESERVED" and j["gpus"])
            if len(jobs) < 5:
                break
        else:
            raise RuntimeError("Allocation pagination exceeded its safety bound")
    return result


def stop_local(queue: Path, runtime: dict) -> None:
    launch = json.loads((queue / "launch.json").read_text())
    pid = int(launch["pid"])
    cmdline = Path(f"/proc/{pid}/cmdline")
    if not cmdline.exists():
        return
    if str(queue / "source_snapshot/train_sequential.py").encode() not in cmdline.read_bytes():
        raise RuntimeError("The local PID no longer belongs to the original Xiaomi queue")
    if os.getpgid(pid) != pid:
        raise RuntimeError("The local queue does not own its process group")
    os.killpg(pid, signal.SIGTERM)
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        remaining = []
        for process in Path("/proc").iterdir():
            if not process.name.isdigit():
                continue
            try:
                if os.getpgid(int(process.name)) == pid and (process / "cmdline").read_bytes():
                    remaining.append(int(process.name))
            except (ProcessLookupError, FileNotFoundError):
                continue
        if not remaining:
            break
        time.sleep(1)
    else:
        raise RuntimeError("Local training has not exited after SIGTERM; check its remaining processes")
    status_path = queue / "status.json"
    status = json.loads(status_path.read_text())
    status.update(
        status="migrated_to_sco",
        migration_job=GPU_JOB,
        migration_verified_at=time.time(),
        current={"model": "xiaomi", "stage": "sco_training"},
        cloud_runtime=runtime,
    )
    for entry in status.get("jobs", []):
        if entry.get("model") == "xiaomi":
            entry["status"] = "migrated_to_sco"
    write_json(status_path, status)


def gpu_entry_command(
    manifest: dict | None = None,
    *,
    run_name: str = "xiaomi_sco_effective8_100k",
    time_limit: int = 108000,
    entry_script: str = "train_sco_xiaomi.py",
) -> tuple[str, dict[str, str]]:
    """Freeze the tested runner code into the job without recopying model data."""
    source = Path(__file__).parent
    if (
        Path(run_name).name != run_name
        or not 1 <= time_limit <= 108000
        or entry_script not in {"train_sco_xiaomi.py", "optimize_sco_xiaomi.py"}
    ):
        raise ValueError("Invalid bounded SCO run settings")
    modules = [
        "__init__",
        "bootstrap",
        "checkpointing",
        "contracts",
        "dataset",
        "native_worker",
        "offline",
        "prepare",
        "recipes",
        "xr_callbacks",
        "xr_dataset",
        "xr_performance",
        "xr_budget",
    ]
    paths = [
        source / "run.py",
        source / "train_sco_xiaomi.py",
        *(source / "comparison" / f"{name}.py" for name in modules),
    ]
    if entry_script == "optimize_sco_xiaomi.py":
        paths.append(source / entry_script)
        paths.append(source / "extend_sco_xiaomi.py")
    contents = {str(path.relative_to(source)): path.read_text() for path in paths}
    digests = {name: hashlib.sha256(value.encode()).hexdigest() for name, value in contents.items()}
    packed = base64.b64encode(zlib.compress(json.dumps(contents).encode(), level=9)).decode()
    checkpoint_name = (
        next(item["key"].rsplit("/", 1)[-1] for item in manifest["objects"] if item["key"].endswith(".ckpt"))
        if manifest
        else "step-000007000.ckpt"
    )
    bootstrap = (
        "import base64,json,os,zlib;from pathlib import Path;"
        f"root=Path({REMOTE_ROOT!r});target=root/'source_snapshot';"
        f"files=json.loads(zlib.decompress(base64.b64decode({packed!r})));"
        "[(target/name).parent.mkdir(parents=True,exist_ok=True) for name in files];"
        "[(target/name).write_text(value) for name,value in files.items()];"
        f"(target/'migration_source.json').write_text({json.dumps(digests)!r});"
        f"os.environ['NERO_RESUME_CHECKPOINT']=str(root/'imported_checkpoint'/{checkpoint_name!r});"
        f"os.environ['NERO_SCO_RUN']=str(root/'runs'/{run_name!r});"
        "python=str(root/'envs/xiaomi/bin/python');"
        f"os.execve(python,[python,'-u',str(target/{entry_script!r})],os.environ)"
    )
    command = shlex.join(
        ["timeout", "--signal=TERM", "--kill-after=120", str(time_limit), "python3", "-u", "-c", bootstrap]
    )
    return command, digests


def finalize_existing_files(directory: Path, manifest: dict) -> str:
    """Repair a failed environment once, revalidating already downloaded bytes."""
    step = int(manifest["checkpoint_step"])
    name = "nero-xr-finalize-1110a" if step == 7000 else f"nero-xr-finalize-{step}-1111a"
    existing = job(name)
    if existing is not None:
        if existing.get("ownership", {}).get("user_name") != "260010165":
            raise RuntimeError("The finalizer job name belongs to another account")
        return name
    prefix = "finalizer" if step == 7000 else f"finalizer_{step}"
    intent = directory / f"{prefix}_submit_intent.json"
    if intent.exists():
        raise RuntimeError("Finalizer submission result is unknown; refusing a duplicate")
    objects = []
    for item in manifest["objects"]:
        filename = item["key"].rsplit("/", 1)[-1]
        objects.append(
            {
                "key": item["key"],
                "destination": "imported_checkpoint/" + filename if filename.endswith(".ckpt") else filename,
                "sha256": item["sha256"],
                "bytes": item["source_identity"]["bytes"],
                "existing": True,
            }
        )
    payload = {
        "source_root": manifest["source_root"],
        "checkpoint_step": manifest["checkpoint_step"],
        "objects": objects,
    }
    source = (Path(__file__).parent / "sco_stage_xiaomi.py").read_bytes()
    packed = base64.b64encode(zlib.compress(source)).decode()
    code = (
        "import base64,json,zlib;n={'__name__':'nero_finalizer'};exec(compile(zlib.decompress(base64.b64decode("
        + repr(packed)
        + ")), 'sco_stage_xiaomi.py', 'exec'),n);n['main'](json.loads("
        + repr(json.dumps(payload))
        + "))"
    )
    command = shlex.join(["timeout", "--signal=TERM", "--kill-after=30", "7200", "python3", "-u", "-c", code])
    argv = [
        SCO,
        "acp",
        "jobs",
        "copy",
        "--workspace-name=share-space",
        "--copy-job-name=pt-6hzdyofc",
        "--name=" + name,
        "--job-name=260010165-nero-xr-finalize-20261110",
        "--worker-spec=n6ls.iu.i40.2c8g",
        "--worker-nodes=1",
        "--quota-type=reserved",
        "--command=" + command,
    ]
    write_json(intent, {"argv": argv, "source_sha256": hashlib.sha256(source).hexdigest(), "at": time.time()})
    result = rpc(argv)
    write_json(directory / f"{prefix}_submit_result.json", result)
    if job(name) is None:
        raise RuntimeError("Finalizer submission has no verified job ID")
    return name


def main() -> None:
    global STAGE_JOB, GPU_JOB
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--migration", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--stage-job", default=STAGE_JOB)
    parser.add_argument("--handoff-complete", action="store_true")
    parser.add_argument("--upload-dir", type=Path)
    parser.add_argument("--wait-for-job")
    parser.add_argument("--gpu-job", default=GPU_JOB)
    args = parser.parse_args()
    STAGE_JOB = args.stage_job
    GPU_JOB = args.gpu_job
    directory = args.migration
    upload_directory = args.upload_dir or directory / "upload_7000"
    with (directory / ".continuation.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = {"pid": os.getpid(), "started_at": time.time(), "phase": "waiting_for_upload"}

        def update(**values: object) -> None:
            status.update(updated_at=time.time(), **values)
            write_json(directory / "continuation_status.json", status)
            print(json.dumps(status), flush=True)

        deadline = time.monotonic() + 6 * 3600
        try:
            while time.monotonic() < deadline:
                path = upload_directory / "transfer_status.json"
                transfer = json.loads(path.read_text()) if path.exists() else {}
                if transfer.get("state") == "failed":
                    raise RuntimeError("AOSS upload failed; local training has been preserved")
                if transfer.get("state") == "complete":
                    break
                update(uploaded_bytes=transfer.get("uploaded_bytes", 0), phase="waiting_for_upload")
                time.sleep(30)
            else:
                raise TimeoutError("Upload exceeded the bounded migration window")
            manifest = json.loads((upload_directory / "migration_manifest.json").read_text())
            if not args.handoff_complete:
                while time.monotonic() < deadline:
                    stage = job(STAGE_JOB)
                    if stage is not None and stage["state"] == "RUNNING":
                        break
                    if stage is None or stage["state"] in {"FAILED", "SUSPENDED", "DELETED", "SUCCEEDED"}:
                        raise RuntimeError("The CPU staging job is not available")
                    update(phase="waiting_for_staging_worker", stage_job=STAGE_JOB)
                    time.sleep(10)
                else:
                    raise TimeoutError("The staging worker did not start within the migration window")
                if stage.get("ownership", {}).get("user_name") != "260010165":
                    raise RuntimeError("The staging job belongs to a different account")
                stage_worker = worker(STAGE_JOB)
                for _ in range(24):
                    try:
                        readiness = remote_json(
                            STAGE_JOB,
                            stage_worker,
                            "import json\nfrom pathlib import Path\nprint(json.dumps({'fifo_ready':Path('"
                            + REMOTE_ROOT
                            + "/migration_20261110/download_manifest.fifo').exists()}))",
                        )
                        if readiness.get("fifo_ready"):
                            break
                    except RuntimeError:
                        pass
                    time.sleep(5)
                else:
                    raise RuntimeError("The staging receiver did not become ready")
                authorizer = AossClient(
                    "260010165.aoss-internal.cn-sh-01b.sensecoreapi-oss.cn",
                    "leon_lerobot/xiaomi_effective8_100k_20261110/",
                )
                try:
                    objects = []
                    for item in manifest["objects"]:
                        filename = item["key"].rsplit("/", 1)[-1]
                        destination = (
                            "imported_checkpoint/" + filename if filename.endswith(".ckpt") else filename
                        )
                        objects.append(
                            {
                                "key": item["key"],
                                "destination": destination,
                                "sha256": item["sha256"],
                                "bytes": item["source_identity"]["bytes"],
                                "url": authorizer.signed_url("GET", item["key"]),
                            }
                        )
                finally:
                    authorizer.close()
                payload = {
                    "source_root": manifest["source_root"],
                    "checkpoint_step": manifest["checkpoint_step"],
                    "objects": objects,
                }
                # This JSON remains in memory and the worker FIFO. It is not saved in a
                # submission command, environment, repository, transcript, or log.
                script = (
                    "import json,os\npayload="
                    + repr(json.dumps(payload))
                    + "\np='/mnt/afs/260010165/leon_lerobot/outputs/model_comparison/migration_20261110/download_manifest.fifo'\nfd=os.open(p,os.O_WRONLY|os.O_NONBLOCK)\ndata=payload.encode()\nwhile data:\n n=os.write(fd,data);data=data[n:]\nos.close(fd)\nprint(json.dumps({'handoff':True}))"
                )
                intent = directory / (
                    "handoff_intent.json"
                    if STAGE_JOB == "nero-xr-stage-1110d"
                    else f"handoff_{STAGE_JOB}.json"
                )
                if intent.exists():
                    raise RuntimeError("A handoff was already attempted; inspect it before retrying")
                write_json(
                    intent,
                    {
                        "stage_job": STAGE_JOB,
                        "created_at": time.time(),
                        "checkpoint_step": manifest["checkpoint_step"],
                    },
                )
                receipt = remote_json(STAGE_JOB, stage_worker, script)
                if not receipt.get("handoff"):
                    raise RuntimeError("The staging job did not acknowledge the download manifest")
            update(phase="cluster_download_and_environment", stage_job=STAGE_JOB)
            finalizer_attempted = STAGE_JOB.startswith("nero-xr-finalize-")
            while time.monotonic() < deadline:
                current = job(STAGE_JOB)
                if current is None:
                    raise RuntimeError("Staging job state is unavailable")
                if current["state"] == "SUCCEEDED":
                    break
                if current["state"] == "FAILED" and not finalizer_attempted:
                    STAGE_JOB = finalize_existing_files(directory, manifest)
                    finalizer_attempted = True
                    update(phase="repairing_cluster_environment", stage_job=STAGE_JOB)
                    continue
                if current["state"] in {"FAILED", "SUSPENDED", "DELETED"}:
                    raise RuntimeError("Cluster staging failed; local training has been preserved")
                time.sleep(30)
            else:
                raise TimeoutError("Cluster staging exceeded its migration window")
            if args.wait_for_job:
                while time.monotonic() < deadline:
                    prior = job(args.wait_for_job)
                    if prior is None or prior.get("ownership", {}).get("user_name") != "260010165":
                        raise RuntimeError("The preceding validation job could not be verified")
                    if prior["state"] in {"SUCCEEDED", "FAILED", "SUSPENDED", "DELETED"}:
                        break
                    update(phase="waiting_for_previous_job", previous_job=args.wait_for_job)
                    time.sleep(20)
                else:
                    raise TimeoutError("The preceding job still owns its GPU allocation")
            allocations = [
                allocation for allocation in reserved_allocations() if allocation["name"] != GPU_JOB
            ]
            write_json(directory / "allocation_audit.json", {"at": time.time(), "jobs": allocations})
            if allocations:
                raise RuntimeError("Other reserved GPU jobs exist; this migration will not exceed four GPUs")
            existing = job(GPU_JOB)
            if existing is not None and existing.get("ownership", {}).get("user_name") != "260010165":
                raise RuntimeError("The target job name belongs to a different account")
            if existing is None:
                attempt_prefix = "gpu" if GPU_JOB == "nero-xr-b8-resume-1110a" else GPU_JOB
                intent = directory / f"{attempt_prefix}_submit_intent.json"
                if intent.exists():
                    raise RuntimeError("A GPU submission was attempted previously; refusing a duplicate")
                command, source_digests = gpu_entry_command(manifest)
                argv = [
                    SCO,
                    "acp",
                    "jobs",
                    "copy",
                    "--workspace-name=share-space",
                    "--copy-job-name=pt-6hzdyofc",
                    "--name=" + GPU_JOB,
                    "--job-name=260010165-nero-xr-b8-resume-20261110",
                    "--worker-spec=n6ls.iu.i40.4.32c512g",
                    "--worker-nodes=1",
                    "--quota-type=reserved",
                    "--command=" + command,
                ]
                write_json(
                    intent,
                    {"argv": argv, "at": time.time(), "max_gpu_hours": 120, "source_sha256": source_digests},
                )
                result = rpc(argv)
                write_json(directory / f"{attempt_prefix}_submit_result.json", result)
                existing = job(GPU_JOB)
                if existing is None:
                    raise RuntimeError("GPU submission has no verified job ID; no automatic duplicate retry")
            update(phase="waiting_for_gpu_training", gpu_job=GPU_JOB, gpu_uid=existing["uid"])
            observation_failures = 0
            while time.monotonic() < deadline:
                current = job(GPU_JOB)
                if current is None or current["state"] in {"FAILED", "SUSPENDED", "DELETED"}:
                    raise RuntimeError(
                        "Cloud training did not pass migration validation; local training remains active"
                    )
                if current["state"] == "RUNNING":
                    try:
                        pod = worker(GPU_JOB)
                        result = remote_json(
                            GPU_JOB,
                            pod,
                            "import json\nfrom pathlib import Path\np=Path('"
                            + REMOTE_ROOT
                            + "/runs/xiaomi_sco_effective8_100k/runtime_status.json')\nprint(p.read_text() if p.exists() else '{}')",
                        )
                    except RuntimeError:
                        observation_failures += 1
                        update(cloud_observation_retry=observation_failures)
                        if observation_failures >= 8:
                            raise
                        time.sleep(10)
                        continue
                    observation_failures = 0
                    update(cloud_runtime=result)
                    loss = result.get("loss")
                    if loss is not None and not math.isfinite(loss):
                        rpc([SCO, "acp", "jobs", "stop", GPU_JOB, "--workspace-name=share-space"])
                        raise RuntimeError(
                            "Stopped migrated training after a non-finite loss; local training remains active"
                        )
                    if (
                        result.get("optimizer_step", 0) >= manifest["checkpoint_step"] + 20
                        and loss is not None
                        and math.isfinite(loss)
                        and result.get("effective_batch") == 8
                        and len(result.get("gpus", [])) == 4
                        and result.get("all_resume_verified") is True
                        and result.get("audited_optimizer_step", 0) >= manifest["checkpoint_step"] + 20
                        and result.get("state") == "training"
                        and time.time() - result.get("updated_at", 0) < 90
                    ):
                        stop_local(args.queue, result)
                        update(
                            phase="migration_complete",
                            local_training_stopped=True,
                            verified_optimizer_step=result["optimizer_step"],
                        )
                        return
                time.sleep(30)
            raise TimeoutError("Cloud validation exceeded the migration window")
        except Exception as error:
            update(
                phase="needs_attention",
                error_type=type(error).__name__,
                error=str(error)[:220],
                local_training_stopped=False,
            )
            raise


if __name__ == "__main__":
    main()
