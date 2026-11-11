"""Download the published Cosmos VAE/T5 files from a checksum-verified mirror."""

from __future__ import annotations

import hashlib
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .dataset import write_json

MIRROR_REPO = "nv-community/Cosmos-Predict2-2B-Video2World"
MIRROR_REVISION = "999b05bac51878e0b7390e24753c46b1841a6fb9"
OFFICIAL_REVISION = "f50c09f5d8ab133a90cac3f4886a6471e9ba3f18"
# SHA-256 values match NVIDIA's LFS metadata for the binaries; small-file
# hashes were checked against the corresponding official Git blob IDs.
FILES = {
    "tokenizer/tokenizer.pth": "38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981",
    "text_encoder/model-00001-of-00002.safetensors": "d90c625c136567ef62dc13d7fde0d54393a2b08e7400b3594d38c6a9ba12f897",
    "text_encoder/model-00002-of-00002.safetensors": "30dea2006604226b944972536b9fc1ae40e3ef39b844140641cc450af5490158",
    "text_encoder/config.json": "e9c37563fd32cd99089f494b711d55cc84c409527c287733af8427e5463c6b04",
    "text_encoder/model.safetensors.index.json": "56d18c8e7db19b994a1d8101da8a16c3b9ca692b3039d54087f057848f72b159",
    "tokenizer/spiece.model": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
    "tokenizer/tokenizer.json": "71c33c3bf57bf2e19b4f8ac686ad8d182a79f7cd1a4921889437c453420223f1",
    "tokenizer/tokenizer_config.json": "2632d1edd2266f6ca61b44dd2a5b74492fa009b9c793a294a80b724aef34ba3b",
    "tokenizer/special_tokens_map.json": "5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f",
    "tokenizer/LICENSE.txt": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
}
GIT_BLOBS = {
    "text_encoder/config.json": "6c85dc465ff1a4392f21aeefb7ab6ea7b9b990a9",
    "text_encoder/model.safetensors.index.json": "371ddccda7716967086fd98ef7e2f8e14f96f6ae",
    "tokenizer/tokenizer.json": "440e6b89375c688d05cd1d8d4b9d90ee52cdd6a7",
    "tokenizer/tokenizer_config.json": "71cc075a076d6578512878dad74e7f0867b9f224",
    "tokenizer/special_tokens_map.json": "2c19eb6e3b583f52d34b903b5978d3d30b6b7682",
    "tokenizer/LICENSE.txt": "261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_file(output: Path, relative: str, expected: str) -> dict:
    target = output / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://modelscope.cn/api/v1/models/{MIRROR_REPO}/repo"
    if target.exists():
        if sha256(target) != expected:
            raise ValueError(f"Existing asset has a different checksum: {target}")
    else:
        partial = target.with_name(target.name + ".partial")
        if partial.exists() and sha256(partial) == expected:
            partial.replace(target)
            return download_file(output, relative, expected)
        downloaded = partial.stat().st_size if partial.exists() else 0
        next_progress = downloaded + 512 * 1024 * 1024
        failures = 0
        total = None
        while True:
            # Bounded ranges avoid stalled multi-GB responses from mirror CDNs
            # and leave resumable data after an interrupted transfer.
            end = downloaded + 32 * 1024 * 1024 - 1
            try:
                with requests.get(
                    url,
                    params={"Revision": MIRROR_REVISION, "FilePath": relative},
                    headers={"Range": f"bytes={downloaded}-{end}"},
                    stream=True,
                    timeout=(30, 120),
                ) as response:
                    response.raise_for_status()
                    ranged = response.status_code == 206
                    total = int(response.headers["Content-Range"].rsplit("/", 1)[1]) if ranged else None
                    if ranged and not response.headers["Content-Range"].startswith(f"bytes {downloaded}-"):
                        raise ValueError(f"Mirror returned an incorrect byte range for {relative}")
                    with partial.open("ab" if downloaded and ranged else "wb") as stream:
                        if not ranged:
                            downloaded = 0
                        for block in response.iter_content(8 * 1024 * 1024):
                            if block:
                                stream.write(block)
                                downloaded += len(block)
                                if downloaded >= next_progress:
                                    print(f"{relative}: {downloaded / 2**30:.2f} GiB", flush=True)
                                    next_progress = downloaded + 512 * 1024 * 1024
                failures = 0
            except requests.RequestException as error:
                failures += 1
                if failures > 4:
                    raise
                downloaded = partial.stat().st_size if partial.exists() else 0
                print(f"Retrying {relative} at byte {downloaded}: {type(error).__name__}", flush=True)
                time.sleep(min(2**failures, 10))
                if total is None or downloaded < total:
                    continue
            if total is None or downloaded >= total:
                break
        if sha256(partial) != expected:
            raise ValueError(f"Downloaded asset failed checksum verification: {partial}")
        partial.replace(target)
    print(f"Verified: {relative}", flush=True)
    if relative in GIT_BLOBS:
        content = target.read_bytes()
        blob = hashlib.sha1(
            b"blob " + str(len(content)).encode() + b"\0" + content, usedforsecurity=False
        ).hexdigest()
        if blob != GIT_BLOBS[relative]:
            raise ValueError(f"Mirror configuration differs from NVIDIA's published Git blob: {relative}")
    return {"path": relative, "sha256": expected, "bytes": target.stat().st_size}


def download_cosmos_assets(output: Path) -> dict:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [workers.submit(download_file, output, name, digest) for name, digest in FILES.items()]
        verified = [future.result() for future in futures]
    # Native CosmosT5TextEncoder expects model and text-tokenizer sidecars in
    # one directory. The video VAE remains at tokenizer/tokenizer.pth.
    for name in ("spiece.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copyfile(output / "tokenizer" / name, output / "text_encoder" / name)
    manifest = {
        "mirror": f"https://modelscope.cn/models/{MIRROR_REPO}",
        "mirror_revision": MIRROR_REVISION,
        "official_repository": "https://huggingface.co/nvidia/Cosmos-Predict2-2B-Video2World",
        "official_revision": OFFICIAL_REVISION,
        "files": verified,
    }
    write_json(output / "provenance.json", manifest)
    return manifest
