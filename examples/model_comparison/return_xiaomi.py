"""Return the completed 800k-sample Xiaomi checkpoint through AOSS and prepare its UI deployment."""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import math
import os
import shlex
import time
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

from comparison.aoss_transfer import AossClient, write_json, xml_value
from comparison.deployment import prepare_deployment, validate_deployment
from comparison.verified_download import download_verified
from continue_sco_migration import SCO, remote_json, rpc

ROOT = Path(__file__).resolve().parents[2] / "outputs/model_comparison"
OUTPUT = ROOT / "return_800k_20261111"
RUN = ROOT / "runs/xiaomi_sco_800k_20261111"
DEPLOYMENT = ROOT / "deployments/xiaomi_800k_20261111"
PREFIX = "leon_lerobot/xiaomi_return_800k_20261111/"
JOB = "nero-xr-return-1111a"
REMOTE_STAGE = "/mnt/afs/260010165/leon_lerobot/outputs/model_comparison/return_800k_20261111"
RUN_ID = "0b3e89396bbe4eaabd6403fe4559b549"


def status(phase: str, **values: object) -> None:
    value = {"phase": phase, "updated_at": time.time(), **values}
    write_json(OUTPUT / "status.json", value)
    print(json.dumps(value), flush=True)


def cli(arguments: list[str], mode: str = "text") -> dict:
    attempts = 4 if mode in {"job", "workers"} else 1
    for attempt in range(attempts):
        result = rpc(
            ["env", "GODEBUG=http2client=0", SCO, "acp", "jobs", *arguments, "--workspace-name=share-space"],
            mode,
        )
        if not result.get("returncode") or "trainingjobnotfound" in result.get("error", "").lower():
            return result
        if attempt + 1 < attempts:
            time.sleep(2**attempt)
    raise RuntimeError("SCO observation unavailable; no duplicate submission was attempted")


def describe(name: str) -> dict | None:
    value = cli(["describe", name, "-o", "json"], "job").get("job")
    if value and value.get("ownership", {}).get("user_name") != "260010165":
        raise ValueError("Export job belongs to a different account")
    return value


def submit() -> dict:
    existing = describe(JOB)
    intent = OUTPUT / "submission.json"
    if existing:
        if not intent.exists():
            raise ValueError("An export job already exists without this task's submission record")
        saved = json.loads(intent.read_text())
        if saved.get("uid") and saved["uid"] != existing["uid"]:
            raise ValueError("Export job identity changed")
        return existing
    if intent.exists():
        raise ValueError("Export submission is uncertain; reconcile it before retrying")
    source = Path(__file__).with_name("sco_return_xiaomi.py").read_text()
    encoded = base64.b64encode(zlib.compress(source.encode(), 9)).decode()
    boot = (
        "import base64,zlib;from pathlib import Path;"
        f"p=Path({REMOTE_STAGE!r});p.mkdir(parents=True,exist_ok=True);"
        f"s=zlib.decompress(base64.b64decode({encoded!r})).decode();"
        "(p/'export_worker.py').write_text(s);exec(compile(s,str(p/'export_worker.py'),'exec'))"
    )
    command = shlex.join(["timeout", "--signal=TERM", "--kill-after=30", "7200", "python3", "-u", "-c", boot])
    arguments = [
        "copy",
        "--copy-job-name=pt-6hzdyofc",
        "--name=" + JOB,
        "--job-name=260010165-xiaomi-final-return",
        "--worker-spec=n6ls.iu.i40.2c8g",
        "--worker-nodes=1",
        "--quota-type=reserved",
        "--command=" + command,
    ]
    record = {
        "name": JOB,
        "arguments": arguments,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "created_at": time.time(),
        "max_cpu_hours": 4,
        "gpus": 0,
    }
    write_json(intent, record)
    receipt = cli(arguments)
    write_json(OUTPUT / "submission_receipt.json", receipt)
    existing = describe(JOB)
    if not existing:
        raise RuntimeError("Export submission has no verified job ID; it was not retried")
    record["uid"] = existing["uid"]
    write_json(intent, record)
    return existing


def observe() -> dict:
    workers = cli(["get-workers", JOB], "workers").get("workers", [])
    workers = list(dict.fromkeys(workers))
    if len(workers) != 1:
        raise RuntimeError("Export worker is not available yet")
    script = (
        "import json;from pathlib import Path;"
        f"p=Path({REMOTE_STAGE!r});"
        "s=json.loads((p/'status.json').read_text()) if (p/'status.json').exists() else {};"
        "r=json.loads((p/'ready.json').read_text()) if (p/'ready.json').exists() else None;"
        "print(json.dumps({'status':s,'ready':r}))"
    )
    return {**remote_json(JOB, workers[0], script), "worker": workers[0]}


def get_manifest(client: AossClient) -> dict | None:
    response = client.request("GET", PREFIX + "parts_manifest.json")
    if response.status_code == 404:
        return None
    client.require(response, (200,))
    value = response.json()
    if (
        value.get("run_id") != RUN_ID
        or value.get("global_step") != 47875
        or value.get("processed_samples") != 800000
    ):
        raise ValueError("Returned manifest belongs to a different training run")
    return value


def deliver(ready: dict, worker: str, public: AossClient, internal: AossClient) -> None:
    if ready["run_id"] != RUN_ID or ready["global_step"] != 47875:
        raise ValueError("Unexpected final checkpoint identity")
    write_json(OUTPUT / "ready.json", ready)
    upload_record = OUTPUT / "multipart_uploads.json"
    uploads = json.loads(upload_record.read_text()) if upload_record.exists() else {}
    specifications = []
    for item in ready["files"]:
        key = PREFIX + item["name"]
        spec = {**item, "key": key}
        if item["bytes"] > 128 * 2**20:
            if key not in uploads:
                response = public.request("POST", key, {"uploads": ""})
                public.require(response, (200,))
                uploads[key] = {
                    "upload_id": xml_value(response.content, "UploadId"),
                    "sha256": item["sha256"],
                }
                write_json(upload_record, uploads)
            record = uploads[key]
            if record["sha256"] != item["sha256"]:
                raise ValueError("Multipart source changed")
            block_size = 32 * 2**20
            spec.update(upload_id=record["upload_id"], part_size=block_size)
            spec["parts"] = [
                internal.signed_url("PUT", key, {"uploadId": record["upload_id"], "partNumber": str(i + 1)})
                for i in range(math.ceil(item["bytes"] / block_size))
            ]
        else:
            spec["url"] = internal.signed_url("PUT", key)
        specifications.append(spec)
    payload = {
        "files": specifications,
        "manifest_url": internal.signed_url("PUT", PREFIX + "parts_manifest.json"),
    }
    compressed = base64.b64encode(zlib.compress(json.dumps(payload).encode(), 9)).decode()
    script = (
        "import os,json,base64,zlib;"
        f"data=zlib.decompress(base64.b64decode({compressed!r}));"
        f"fd=os.open({(REMOTE_STAGE + '/signed_upload.fifo')!r},os.O_WRONLY|os.O_NONBLOCK);"
        "os.set_blocking(fd,True)\n"
        "while data:\n n=os.write(fd,data);data=data[n:]\n"
        "os.close(fd);print(json.dumps({'delivered':True}))"
    )
    write_json(OUTPUT / "handoff_intent.json", {"job": JOB, "at": time.time(), "files": len(specifications)})
    receipt = remote_json(JOB, worker, script)
    if not receipt.get("delivered"):
        raise RuntimeError("Upload plan was not acknowledged; do not replay it blindly")
    write_json(OUTPUT / "handoff_receipt.json", receipt)


def complete_uploads(client: AossClient, manifest: dict) -> None:
    for item in manifest["files"]:
        if not item["key"].startswith(PREFIX):
            raise ValueError("Export key is outside its authorized prefix")
        if "parts" not in item:
            continue
        response = client.request("HEAD", item["key"])
        if response.status_code == 200 and int(response.headers["Content-Length"]) == item["bytes"]:
            continue
        client.require(response, (404,))
        root = ET.Element("CompleteMultipartUpload")
        for part in sorted(item["parts"], key=lambda value: value["part_number"]):
            node = ET.SubElement(root, "Part")
            ET.SubElement(node, "PartNumber").text = str(part["part_number"])
            ET.SubElement(node, "ETag").text = part["etag"]
        response = client.request(
            "POST", item["key"], {"uploadId": item["upload_id"]}, data=ET.tostring(root)
        )
        client.require(response, (200,))
        if ET.fromstring(response.content).tag.rsplit("}", 1)[-1] == "Error":
            raise RuntimeError("AOSS did not complete the checkpoint object")
        response = client.request("HEAD", item["key"])
        client.require(response, (200,))
        if int(response.headers["Content-Length"]) != item["bytes"]:
            raise ValueError("Completed AOSS checkpoint has the wrong size")
    write_json(OUTPUT / "export_manifest.json", manifest)


def main() -> None:
    os.umask(0o077)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (OUTPUT / ".return.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    public = AossClient("260010165.aoss.cn-sh-01b.sensecoreapi-oss.cn", PREFIX)
    internal = AossClient("260010165.aoss-internal.cn-sh-01b.sensecoreapi-oss.cn", PREFIX)
    try:
        submitted = submit()
        status("waiting_for_final_checkpoint", job=submitted)
        deadline = time.monotonic() + 7200
        manifest = get_manifest(public)
        while not manifest and time.monotonic() < deadline:
            current = describe(JOB)
            if not current or current["uid"] != submitted["uid"]:
                raise ValueError("Export job identity changed")
            if current["state"] in {"FAILED", "SUSPENDED", "DELETED"}:
                raise RuntimeError("CPU export failed; checkpoint remains on AFS")
            if current["state"] == "RUNNING":
                try:
                    observation = observe()
                except (RuntimeError, ValueError):
                    observation = {}
                phase = observation.get("status", {}).get("phase")
                if phase == "failed":
                    raise RuntimeError("CPU exporter reported a failure")
                if phase == "awaiting_signed_upload" and not (OUTPUT / "handoff_intent.json").exists():
                    status("authorizing_export", job=submitted)
                    deliver(observation["ready"], observation["worker"], public, internal)
                elif phase:
                    status(phase, job=submitted, progress=observation["status"])
            manifest = get_manifest(public)
            if not manifest:
                time.sleep(10)
        if not manifest:
            raise TimeoutError("Export did not finish within its bounded window")
        complete_uploads(public, manifest)
        RUN.mkdir(parents=True, exist_ok=True)
        for item in manifest["files"]:
            target = RUN / item["name"]
            if target.parent != RUN or Path(item["name"]).name != item["name"]:
                raise ValueError("Invalid returned filename")
            status("downloading", file=item["name"], total_bytes=item["bytes"])

            def report(values: dict, name: str = item["name"]) -> None:
                status("downloading", file=name, **values)

            if item["bytes"] > 128 * 2**20:
                download_verified(
                    public.signed_url("GET", item["key"]),
                    target,
                    item["bytes"],
                    item["sha256"],
                    progress=report,
                )
            elif target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest() != item["sha256"]:
                    raise ValueError("Existing local export metadata changed")
            else:
                response = public.request("GET", item["key"])
                public.require(response, (200,))
                if hashlib.sha256(response.content).hexdigest() != item["sha256"]:
                    raise ValueError("Returned metadata failed SHA-256 verification")
                target.write_bytes(response.content)
        local_data = json.loads((ROOT / "data/manifest.json").read_text())
        returned_data = json.loads((RUN / "dataset_manifest.json").read_text())
        if local_data["source_digest"] != returned_data["source_digest"]:
            raise ValueError("Returned checkpoint uses a different local dataset")
        if json.loads((ROOT / "data/xiaomi/normalization.json").read_text()) != json.loads(
            (RUN / "normalization.json").read_text()
        ):
            raise ValueError("Returned checkpoint normalization differs from local data")
        weights = RUN / "step-000047875.ckpt"
        link = RUN / "last.ckpt"
        if not link.exists():
            link.symlink_to(weights.name)
        if DEPLOYMENT.exists():
            validate_deployment(DEPLOYMENT)
        else:
            prepare_deployment("xiaomi", weights, DEPLOYMENT, ROOT, ROOT / "data")
        status(
            "deployment_prepared",
            checkpoint=str(weights),
            deployment=str(DEPLOYMENT),
            global_step=47875,
            samples=800000,
        )
    except Exception as error:
        status("failed", error_type=type(error).__name__, error=str(error)[:240])
        raise
    finally:
        public.close()
        internal.close()
        lock.close()


if __name__ == "__main__":
    main()
