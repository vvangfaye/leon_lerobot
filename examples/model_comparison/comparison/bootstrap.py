"""Prepare isolated official source checkouts and runtime environments."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from .recipes import UPSTREAM

DIRECTORIES = {"g05": "GalaxeaVLA", "xiaomi": "Xiaomi-Robotics-1", "cosmos": "cosmos-policy"}


def cosmos_runtime_libraries(python: Path, root: Path) -> Path | None:
    """Expose the CUDA wheel's runtime under the soname used by native ctypes."""
    candidates = list(
        python.parent.parent.glob("lib/python*/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12")
    )
    if not candidates:
        return None
    directory = root.resolve() / "runtime-libs/cosmos"
    directory.mkdir(parents=True, exist_ok=True)
    link = directory / "libcudart.so"
    target = candidates[0].resolve()
    if link.is_symlink() and link.resolve() != target:
        link.unlink()
    if not link.exists():
        link.symlink_to(target)
    elif link.resolve() != target:
        raise ValueError(f"Conflicting CUDA runtime file: {link}")
    return directory


def install_xr_flash_attention(python: Path, variables: dict) -> None:
    import requests

    details = subprocess.check_output(
        [
            str(python),
            "-c",
            "import json,sys,torch; print(json.dumps({'python':f'cp{sys.version_info.major}{sys.version_info.minor}', 'abi':str(torch._C._GLIBCXX_USE_CXX11_ABI).upper()}))",
        ],
        text=True,
    )
    runtime = json.loads(details.strip().splitlines()[-1])
    response = requests.get(
        "https://api.github.com/repos/Dao-AILab/flash-attention/releases/tags/v2.8.3", timeout=30
    )
    response.raise_for_status()
    suffix = f"cu12torch2.8cxx11abi{runtime['abi']}-{runtime['python']}-{runtime['python']}-linux_x86_64.whl"
    matches = [
        asset["browser_download_url"] for asset in response.json()["assets"] if asset["name"].endswith(suffix)
    ]
    if len(matches) != 1:
        raise RuntimeError("No official FlashAttention wheel matches this Python/PyTorch ABI")
    subprocess.run(
        ["uv", "pip", "install", "--python", str(python), "--no-deps", matches[0]], env=variables, check=True
    )


def setup(model: str, root: Path, install: bool = False) -> None:
    repo, revision = UPSTREAM[model]
    checkout = root / "upstream" / DIRECTORIES[model]
    checkout.parent.mkdir(parents=True, exist_ok=True)
    if not checkout.exists():
        subprocess.run(["git", "clone", f"https://github.com/{repo}.git", str(checkout)], check=True)
        subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", revision], check=True)
    actual = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        raise ValueError(f"Expected upstream {revision}, found {actual}; use a separate checkout")
    if not install:
        return
    env = root / "envs" / model
    if env.exists():
        raise FileExistsError(f"Environment already exists: {env}")
    python_version = "3.12" if model == "xiaomi" else "3.10"
    subprocess.run(["uv", "venv", "--python", python_version, str(env)], check=True)
    variables = dict(os.environ, UV_CACHE_DIR=str(root / "uv-cache"))
    if model == "cosmos":
        variables["UV_PROJECT_ENVIRONMENT"] = str(env)
        subprocess.run(
            ["uv", "sync", "--project", str(checkout), "--locked", "--extra", "cu128", "--group", "aloha"],
            env=variables,
            check=True,
        )
    else:
        requirements = Path(__file__).resolve().parents[1] / f"requirements-{model}.txt"
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(env / "bin/python"),
                "--index",
                "https://download.pytorch.org/whl/cu128",
                "--index-strategy",
                "unsafe-best-match",
                "-r",
                str(requirements),
            ],
            env=variables,
            check=True,
        )
        source = checkout / "xr1" if model == "xiaomi" else checkout
        subprocess.run(
            ["uv", "pip", "install", "--python", str(env / "bin/python"), "--no-deps", "-e", str(source)],
            env=variables,
            check=True,
        )
        if model == "xiaomi":
            install_xr_flash_attention(env / "bin/python", variables)
