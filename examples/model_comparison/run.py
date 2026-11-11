#!/usr/bin/env python
"""Prepare data and run native Xiaomi-Robotics-1, G0.5 and Cosmos Policy."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from uuid import uuid4

from comparison.bootstrap import DIRECTORIES, cosmos_runtime_libraries, setup
from comparison.contracts import MODELS
from comparison.dataset import Archive, read_json, write_json
from comparison.offline import make_request
from comparison.prepare import prepare_bundle

REPOSITORY = Path(os.environ.get("NERO_REPOSITORY_ROOT", Path(__file__).resolve().parents[2])).resolve()
DEFAULT_ROOT = REPOSITORY / "outputs/model_comparison"
DEFAULT_DATA = REPOSITORY / "outputs/pi05_rtc_101_20261031/dataset"
DEFAULT_SPLIT = REPOSITORY / "outputs/pi05_rtc_101_20261031/training_plan.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Export immutable data and train-only normalization")
    prepare.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    prepare.add_argument("--output", type=Path, default=DEFAULT_ROOT / "data")
    prepare.add_argument("--split-plan", type=Path, default=DEFAULT_SPLIT)
    inspect = sub.add_parser("inspect", help="Read the actual dataset contract")
    inspect.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    init = sub.add_parser("setup", help="Checkout the pinned upstream; optionally install its dependencies")
    init.add_argument("--model", choices=MODELS, required=True)
    init.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    init.add_argument("--install", action="store_true")
    assets = sub.add_parser("assets", help="Download checksum-verified Cosmos VAE/T5 assets from ModelScope")
    assets.add_argument("--output", type=Path, default=DEFAULT_ROOT / "weights/cosmos-assets")
    for command in ("train", "predict", "serve", "t5"):
        p = sub.add_parser(command)
        p.add_argument(
            "--model", choices=MODELS, default="cosmos" if command == "t5" else None, required=command != "t5"
        )
        p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
        p.add_argument("--bundle", type=Path, default=DEFAULT_ROOT / "data")
        p.add_argument("--python", type=Path, help="Python executable in this model's isolated environment")
        p.add_argument("--checkpoint", type=Path, required=command != "t5")
        p.add_argument("--assets", type=Path)
        p.add_argument("--processor")
        p.add_argument("--cosmos-vae", type=Path)
        p.add_argument("--text-encoder")
        p.add_argument("--g05-decoder", choices=["ar", "fm"], default="ar")
        p.add_argument("--g05-dtype", choices=["fp32", "bf16"], default="fp32")
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--gpus", type=int, default=1)
        p.add_argument("--steps", type=int, default=10000)
        p.add_argument("--batch", type=int, default=1)
        p.add_argument("--grad-accumulation", type=int, default=1, help="Xiaomi optimizer accumulation steps")
        p.add_argument("--save-every", type=int, default=1000, help="Optimizer steps between checkpoints")
        p.add_argument(
            "--keep-checkpoints", type=int, default=2, help="Number of recent checkpoints to retain"
        )
        p.add_argument("--resume", type=Path, help="Resume a complete native training checkpoint")
        p.add_argument(
            "--weights-only", action="store_true", help="Save model weights without optimizer state"
        )
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--print-command", action="store_true")
        p.add_argument("--episode", type=int, default=0)
        p.add_argument("--frame", type=int, default=0)
        p.add_argument("--warmup", type=int, default=0, help="Offline prediction warm-up calls")
        p.add_argument("--repeats", type=int, default=1, help="Timed offline predictions of the same frame")
        p.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    if args.command == "prepare":
        print(
            json.dumps(
                prepare_bundle(args.dataset, args.output, args.split_plan), ensure_ascii=False, indent=2
            )
        )
        return
    if args.command == "inspect":
        archive = Archive(args.dataset)
        for i in range(len(archive.rows)):
            archive.episode(i)
        print(
            json.dumps(
                {
                    "dataset": str(archive.root),
                    "episodes": len(archive.rows),
                    "frames": archive.info["total_frames"],
                    "fps": archive.info["fps"],
                    "features": archive.info["features"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.command == "setup":
        setup(args.model, args.root.resolve(), args.install)
        return
    if args.command == "assets":
        from comparison.assets import download_cosmos_assets

        print(json.dumps(download_cosmos_assets(args.output), indent=2))
        return
    if (
        min(args.gpus, args.steps, args.batch, args.save_every, args.keep_checkpoints, args.grad_accumulation)
        < 1
    ):
        parser.error(
            "gpus, steps, batch, save-every, keep-checkpoints and grad-accumulation must be positive"
        )
    if args.grad_accumulation != 1 and (args.model != "xiaomi" or args.command != "train"):
        parser.error("Non-default gradient accumulation is currently supported by Xiaomi training only")
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup must be nonnegative and repeats must be positive")
    if args.resume and args.command != "train":
        parser.error("--resume is only supported by train")
    if args.resume and not args.resume.exists():
        parser.error("Resume checkpoint does not exist")
    if args.output.exists() and not args.resume:
        parser.error("Output already exists; choose a new run directory")
    # Dereferencing a venv's python symlink loses its site-packages environment.
    executable = Path(os.path.abspath(args.python or args.root / "envs" / args.model / "bin/python"))
    upstream = (args.root / "upstream" / DIRECTORIES[args.model]).resolve()
    command = [str(executable)]
    # G0.5 and Cosmos initialize distributed communication even on one GPU.
    if args.command == "train" and (args.gpus > 1 or args.model in ("g05", "cosmos")):
        command += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={args.gpus}"]
    command += [
        "-m",
        "comparison.native_worker",
        "--model",
        args.model,
        "--operation",
        args.command,
        "--upstream",
        str(upstream),
        "--bundle",
        str(args.bundle.resolve()),
        "--output",
        str(args.output.resolve()),
        "--steps",
        str(args.steps),
        "--batch",
        str(args.batch),
        "--grad-accumulation",
        str(args.grad_accumulation),
        "--save-every",
        str(args.save_every),
        "--keep-checkpoints",
        str(args.keep_checkpoints),
        "--g05-decoder",
        args.g05_decoder,
        "--g05-dtype",
        args.g05_dtype,
    ]
    for name in ("checkpoint", "assets", "processor", "cosmos_vae", "text_encoder", "resume"):
        value = getattr(args, name)
        if value is not None:
            if name in ("processor", "text_encoder") and Path(value).exists():
                value = Path(value)
            command += [
                f"--{name.replace('_', '-')}",
                str(value.resolve()) if isinstance(value, Path) else value,
            ]
    if args.dry_run:
        command.append("--dry-run")
    if args.weights_only:
        command.append("--weights-only")
    if args.command == "serve":
        command += ["--port", str(args.port)]
    if args.command == "predict":
        request_file = args.output.resolve().with_suffix(".request.npz")
        if request_file.exists() and not args.print_command:
            request_file = request_file.with_name(f"{request_file.stem}.{uuid4().hex[:8]}.npz")
        command += ["--input", str(request_file)]
        command += ["--warmup", str(args.warmup), "--repeats", str(args.repeats)]
        if not args.print_command:
            source = read_json(args.bundle / "manifest.json")["source"]
            make_request(Path(source), args.episode, args.frame, request_file)
    if args.print_command:
        print(json.dumps(command, ensure_ascii=False, indent=2))
        return
    variables = dict(os.environ)
    if args.model == "cosmos":
        libraries = cosmos_runtime_libraries(executable, args.root)
        if libraries is not None:
            variables["LD_LIBRARY_PATH"] = str(libraries) + os.pathsep + variables.get("LD_LIBRARY_PATH", "")
    variables["PYTHONPATH"] = str(Path(__file__).parent) + os.pathsep + variables.get("PYTHONPATH", "")
    variables.update(TOKENIZERS_PARALLELISM="false", WANDB_MODE="offline")
    subprocess.run(command, env=variables, check=True)
    if args.output.is_dir():
        metadata = {"command": command, "bundle": str(args.bundle.resolve())}
        if args.command == "predict":
            metadata.update(source_episode=args.episode, source_frame=args.frame)
        write_json(args.output / "invocation.json", metadata)


if __name__ == "__main__":
    main()
