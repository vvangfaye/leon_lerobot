"""Test-only TCP predictor. It has no model weights or hardware interfaces."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
from comparison.contracts import Prediction
from comparison.transport import serve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--delay", type=float, default=0)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--calls-file", type=Path)
    args = parser.parse_args()

    def predict(payload: dict) -> Prediction:
        if args.calls_file:
            with args.calls_file.open("a") as log:
                log.write("predict\n")
        time.sleep(args.delay)
        state = payload["state"]
        if args.replay:
            with np.load(args.replay, allow_pickle=False) as saved:
                actions = saved["actions"]
        elif args.model == "xiaomi":
            rotation = payload["eef_rotation"]
            target = np.r_[payload["eef_position"], rotation[:, 0], rotation[:, 1], state[7] * 20 - 1]
            actions = np.tile(target, (30, 1)).astype(np.float32)
        else:
            actions = np.tile(state, (32 if args.model == "g05" else 50, 1))
        return Prediction(actions, "eef" if args.model == "xiaomi" else "joint", args.delay, args.model)

    serve(predict, args.port, metadata={"model": args.model, "pid": os.getpid()})


if __name__ == "__main__":
    main()
