#!/usr/bin/env python
"""Create a NERO platform deployment or test it without opening hardware."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from comparison.contracts import CAMERAS, MODELS
from comparison.deployment import NativePolicyProcess, prepare_deployment, validate_deployment

ROOT = Path(__file__).resolve().parents[2] / "outputs/model_comparison"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    prepare = sub.add_parser("prepare", help="Reference an immutable finetuned checkpoint; no weight copies")
    prepare.add_argument("--model", choices=MODELS, required=True)
    prepare.add_argument("--checkpoint", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--root", type=Path, default=ROOT)
    prepare.add_argument("--bundle", type=Path, default=ROOT / "data")
    prepare.add_argument("--execution-steps", type=int, default=5)
    prepare.add_argument("--g05-decoder", choices=["fm", "ar"], default="fm")
    prepare.add_argument("--g05-dtype", choices=["bf16", "fp32"], default="bf16")
    prepare.add_argument(
        "--warmup-request", type=Path, help="Recorded observation; defaults to a held-out frame"
    )
    check = sub.add_parser("check", help="Validate metadata and checkpoint files on CPU")
    check.add_argument("--deployment", type=Path, required=True)
    probe = sub.add_parser(
        "probe", help="Load the real GPU model and predict a saved observation; no hardware"
    )
    probe.add_argument("--deployment", type=Path, required=True)
    probe.add_argument("--request", type=Path, required=True)
    probe.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.operation == "prepare":
        raw = prepare_deployment(
            args.model,
            args.checkpoint,
            args.output,
            args.root,
            args.bundle,
            execution_steps=args.execution_steps,
            decoder=args.g05_decoder,
            dtype=args.g05_dtype,
            warmup_request=args.warmup_request,
        )
        print(json.dumps({"deployment": str(args.output.resolve()), "model": raw["type"]}, indent=2))
    elif args.operation == "check":
        spec = validate_deployment(args.deployment.resolve())
        print(json.dumps({"valid": True, "weights": spec["weights"], "tasks": spec["tasks"]}, indent=2))
    else:
        if args.output.exists():
            parser.error("Use a new output directory")
        with np.load(args.request, allow_pickle=False) as saved:
            payload = {
                "op": "predict",
                "state": saved["state"],
                "task": str(saved["task"]),
                "images": {f"observation.images.{name}": saved[name] for name in CAMERAS},
            }
        policy = NativePolicyProcess(str(args.deployment))
        try:
            loaded = policy.load(lambda: None)
            result = policy.call(payload, lambda: None)
            args.output.mkdir(parents=True)
            np.savez_compressed(
                args.output / "prediction.npz",
                actions=result["actions"],
                native_actions=result["native_actions"],
            )
            (args.output / "result.json").write_text(
                json.dumps(
                    {
                        **loaded,
                        "inference_ms": result["inference_ms"],
                        "shape": list(result["actions"].shape),
                        "robot_hardware_used": False,
                    },
                    indent=2,
                )
                + "\n"
            )
        finally:
            policy.close()


if __name__ == "__main__":
    main()
