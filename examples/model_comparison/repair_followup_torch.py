"""Stage the two tested PyTorch runtimes through AOSS after an upstream timeout."""

from __future__ import annotations

import json
import time

from comparison.aoss_transfer import AossClient, write_json
from prepare_followup_assets import PREFIX, ROOT, environment_snapshot, repack_wheel


def main() -> None:
    output = ROOT / "followup_800k_20261111"
    status = {"state": "preparing", "started_at": time.time()}
    client = AossClient("260010165.aoss.cn-sh-01b.sensecoreapi-oss.cn", PREFIX)
    additions = []
    try:
        for model in ("g05", "cosmos"):
            status.update(model=model, state="preparing", updated_at=time.time())
            write_json(output / "torch_upload_status.json", status)
            item = next(
                item
                for item in environment_snapshot(ROOT / "envs" / model / "bin/python")
                if item["name"].lower() == "torch"
            )
            directory = output / "torch_runtime" / model
            directory.mkdir(parents=True, exist_ok=True)
            wheel = repack_wheel(item, directory)
            destination = f"followup_800k_20261111/runtime/torch/{model}/{wheel.name}"
            key = PREFIX + destination

            def progress(values: dict, total_bytes: int = wheel.stat().st_size) -> None:
                status.update(
                    state="uploading",
                    uploaded_bytes=values["uploaded_bytes"],
                    current_bytes=total_bytes,
                    updated_at=time.time(),
                )
                write_json(output / "torch_upload_status.json", status)

            receipt = client.upload(
                wheel,
                key,
                output / f"torch_{model}_asset.json",
                workers=16,
                part_size=8 * 2**20,
                progress=progress,
            )
            additions.append(
                {
                    "key": key,
                    "destination": destination,
                    "sha256": receipt["sha256"],
                    "bytes": wheel.stat().st_size,
                    "etag": receipt["etag"],
                }
            )
            print(json.dumps({"model": model, "bytes": wheel.stat().st_size, "uploaded": True}), flush=True)
        manifest_path = output / "asset_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        original = output / "asset_manifest.before_torch.json"
        if not original.exists():
            write_json(original, manifest)
        known = {item["key"]: item for item in manifest["objects"]}
        known.update({item["key"]: item for item in additions})
        manifest["objects"] = list(known.values())
        write_json(manifest_path, manifest)
        status.update(state="complete", updated_at=time.time(), objects=additions)
        write_json(output / "torch_upload_status.json", status)
    except Exception as error:
        status.update(state="failed", error_type=type(error).__name__, updated_at=time.time())
        write_json(output / "torch_upload_status.json", status)
        raise
    finally:
        client.close()


if __name__ == "__main__":
    main()
