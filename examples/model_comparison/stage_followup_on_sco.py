"""Receive verified assets and rebuild G0.5/Cosmos environments in a CPU SCO job."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

from sco_stage_xiaomi import checked_download, unpack

ROOT = Path("/mnt/afs/260010165/leon_lerobot/outputs/model_comparison")
STAGE = ROOT / "followup_800k_20261111"


def status(phase: str, **values: object) -> None:
    value = {"phase": phase, "updated_at": time.time(), **values}
    temporary = STAGE / "stage_status.tmp"
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(STAGE / "stage_status.json")
    print(json.dumps(value), flush=True)


def environment(model: str) -> dict[str, str]:
    site = ROOT / "envs" / model / "lib/python3.10/site-packages"
    libraries = [site / "torch/lib", *sorted((site / "nvidia").glob("*/lib"))]
    if model == "cosmos":
        runtime = site / "nvidia/cuda_runtime/lib/libcudart.so.12"
        if runtime.is_file():
            directory = ROOT / "runtime-libs/cosmos"
            directory.mkdir(parents=True, exist_ok=True)
            link = directory / "libcudart.so"
            if not link.exists():
                link.symlink_to(runtime)
            elif link.resolve() != runtime.resolve():
                raise ValueError("Cosmos CUDA runtime link points to another environment")
            libraries.insert(0, directory)
    return dict(
        os.environ,
        UV_CACHE_DIR=str(ROOT / "uv-cache"),
        UV_PYTHON_INSTALL_DIR=str(ROOT / "python"),
        UV_NO_PROGRESS="1",
        UV_HTTP_TIMEOUT="120",
        UV_CONCURRENT_DOWNLOADS="2",
        UV_SYSTEM_CERTS="true",
        SETUPTOOLS_USE_DISTUTILS="local",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_HOME=str(site / "nvidia"),
        LD_LIBRARY_PATH=":".join(str(p) for p in libraries),
        NERO_REPOSITORY_ROOT=str(ROOT.parents[1]),
        PYTHONPATH=str(STAGE / "source_snapshot"),
        HF_HOME=str(STAGE / "hf-cache" / model),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        WANDB_MODE="offline",
        MPLCONFIGDIR=str(STAGE / "matplotlib-cache"),
    )


def install(model: str) -> None:
    uv = str(ROOT / "tools/uv")
    python = str(ROOT / "envs" / model / "bin/python")
    variables = environment(model)
    requirements = STAGE / f"requirements-{model}.txt"
    with (STAGE / f"{model}.environment.log").open("ab", buffering=0) as log:
        commands = [
            [
                uv,
                "venv",
                "--allow-existing",
                "--managed-python",
                "--python",
                "3.10",
                str(ROOT / "envs" / model),
            ],
        ]
        # Large upstream PyTorch downloads can stall from the compute network.
        # These per-model wheels retain the locally validated installed bytes
        # and arrive through the same checksum-verified AOSS asset path.
        torch_wheels = sorted((STAGE / "runtime/torch" / model).glob("*.whl"))
        if len(torch_wheels) > 1:
            raise ValueError("Ambiguous staged PyTorch runtime")
        if torch_wheels:
            commands.append([uv, "pip", "install", "--python", python, "--no-deps", str(torch_wheels[0])])
        commands.append(
            [
                uv,
                "pip",
                "install",
                "--python",
                python,
                "--index-url",
                "https://pypi.tuna.tsinghua.edu.cn/simple",
                "--extra-index-url",
                "https://download.pytorch.org/whl/cu128",
                "--index-strategy",
                "unsafe-best-match",
                "--no-deps",
                "-r",
                str(requirements),
            ]
        )
        if model == "cosmos":
            commands.append(
                [
                    uv,
                    "pip",
                    "install",
                    "--python",
                    python,
                    "--no-deps",
                    *map(str, sorted((STAGE / "runtime").glob("*.whl"))),
                ]
            )
        source = ROOT / "upstream" / ("GalaxeaVLA" if model == "g05" else "cosmos-policy")
        commands.append([uv, "pip", "install", "--python", python, "--no-deps", "-e", str(source)])
        for command in commands:
            subprocess.run(
                command, env=variables, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=3600
            )
        variables = environment(model)
        status("checking_environment", model=model, check="torch_opencv")
        check = (
            "import faulthandler,json,time;faulthandler.dump_traceback_later(120,repeat=True);"
            "started=time.monotonic();print('Importing torch',flush=True);"
            "import torch;print('Imported torch',time.monotonic()-started,flush=True);"
            "import cv2;print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,'opencv':cv2.__version__}),flush=True)"
        )
        subprocess.run(
            [python, "-c", check],
            env=variables,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=600,
        )
        if model == "cosmos":
            status("checking_environment", model=model, check="native_cuda_extensions")
            check = "import flash_attn,natten,transformer_engine.pytorch; print('native_cuda_extensions_imported')"
            subprocess.run(
                [python, "-c", check],
                env=variables,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=600,
            )
            # Cosmos configuration imports explicitly require a visible GPU.
            # Check CPU-readable inputs here; the queued four-GPU qualification
            # validates native configuration, loading, forward and backward.
            check = (
                "import pickle,torch;from pathlib import Path;from comparison.dataset import Archive;"
                f"root=Path({str(ROOT / 'data')!r});"
                "train=Archive(root/'lerobot/train');val=Archive(root/'lerobot/val');"
                "assert len(train.rows)>0 and len(val.rows)>0;"
                "cache=pickle.load((root/'cosmos/t5_embeddings.pkl').open('rb'));"
                "assert cache and all(torch.isfinite(v).all() and v.abs().sum()>0 for v in cache.values());"
                "print('CPU data, split and real T5 cache verified; GPU qualification deferred')"
            )
            status("checking_environment", model=model, check="dataset_and_text_cache")
            subprocess.run(
                [python, "-c", check],
                env=variables,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=300,
            )
            return
        command = [
            python,
            "-m",
            "comparison.native_worker",
            "--model",
            model,
            "--operation",
            "train",
            "--upstream",
            str(source),
            "--bundle",
            str(ROOT / "data"),
            "--output",
            str(STAGE / f"dryrun_{model}"),
            "--steps",
            "1000",
            "--batch",
            "1",
            "--dry-run",
        ]
        if model == "g05":
            command += [
                "--checkpoint",
                str(ROOT / "weights/g05/g05-base/checkpoints/model_state_dict.pt"),
                "--assets",
                str(ROOT / "weights/g05"),
            ]
        else:
            command += [
                "--checkpoint",
                str(ROOT / "weights/cosmos/Cosmos-Policy-ALOHA-Predict2-2B.pt"),
                "--cosmos-vae",
                str(ROOT / "weights/cosmos-assets/tokenizer/tokenizer.pth"),
            ]
        status("checking_environment", model=model, check="native_configuration")
        subprocess.run(command, env=variables, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)


def main() -> None:
    os.umask(0o077)
    STAGE.mkdir(parents=True, exist_ok=True)
    fifo = STAGE / "download_manifest.fifo"
    if fifo.exists():
        raise FileExistsError("A receiver FIFO already exists; reconcile the preceding staging attempt")
    os.mkfifo(fifo, 0o600)
    status("awaiting_manifest")

    def expired(signum: int, frame: object) -> None:
        raise TimeoutError("Asset preparation exceeded three hours")

    signal.signal(signal.SIGALRM, expired)
    signal.alarm(10800)
    try:
        with fifo.open() as stream:
            manifest = json.load(stream)
        receipts = []
        for item in manifest["objects"]:
            relative = Path(item["destination"])
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or relative.parts[0] not in {"weights", "followup_800k_20261111"}
            ):
                raise ValueError("Asset destination is outside the approved payload")
            if not item["url"].startswith("https://260010165.aoss-internal.cn-sh-01b.sensecoreapi-oss.cn/"):
                raise ValueError("Expected the private AOSS internal endpoint")
            status("downloading", current=item["destination"], verified_objects=len(receipts))
            destination = ROOT / relative
            checked_download(item["url"], destination, item["sha256"], item["bytes"])
            receipts.append({k: item[k] for k in ("destination", "sha256", "bytes")})
        status("unpacking", verified_objects=len(receipts))
        unpack(STAGE / "followup_bundle.tar", ROOT)
        # The controller may supply a newer frozen runner than the asset archive.
        update = STAGE / "deployment_sources.json"
        if update.is_file():
            for name, content in json.loads(update.read_text()).items():
                path = Path(name)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError("Unsafe source snapshot path")
                target = STAGE / "source_snapshot" / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content)
        for model in ("g05", "cosmos"):
            status("installing_environment", model=model)
            install(model)
            status("environment_verified", model=model)
        (STAGE / "verified_assets.json").write_text(json.dumps(receipts, indent=2) + "\n")
        status("ready", models=["g05", "cosmos"], verified_objects=len(receipts))
    except Exception as error:
        previous = json.loads((STAGE / "stage_status.json").read_text())
        status("failed", error_type=type(error).__name__, context=previous)
        raise
    finally:
        fifo.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
