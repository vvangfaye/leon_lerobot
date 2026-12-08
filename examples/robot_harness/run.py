#!/usr/bin/env python
"""Operate the robot harness via localhost; motion only starts with the start subcommand."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from client import HarnessClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7862")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    commands.add_parser("stop")
    commands.add_parser("load", help="Load the configured checkpoint; does not open or enable hardware")
    start = commands.add_parser("start")
    start.add_argument("--task", choices=("body", "ball", "flat", "fork", "bullet"), default="body")
    start.add_argument("--mode", choices=("agent", "shadow"), default="agent")
    start.add_argument("--executor", choices=("code", "vla"), default="code")
    start.add_argument("--duration", type=float, default=300)
    start.add_argument("--record", action="store_true")
    observe = commands.add_parser("observe")
    observe.add_argument("--output", type=Path, required=True)
    decide = commands.add_parser("decide")
    decide.add_argument("decision", type=Path)
    args = parser.parse_args()
    client = HarnessClient(args.url)
    if args.command == "status":
        result = client.status()
    elif args.command == "load":
        status = client.status()
        result = client.request(
            "/api/inference/load",
            {
                "revision": status["inference"]["revision"],
                "settings": {
                    "path": status["catalog"]["checkpoint"],
                    "model": "xiaomi",
                    "robot": "nero",
                    "arms": "single",
                    "space": "joint",
                    "task": status["catalog"]["tasks"]["body"],
                    "predictionSteps": 30,
                    "executionSteps": 5,
                },
            },
        )
    elif args.command == "start":
        result = client.start(args.task, args.mode, args.duration, args.record, args.executor)
    elif args.command == "stop":
        result = client.stop(client.observation()["run_id"])
    elif args.command == "decide":
        result = client.submit(json.loads(args.decision.read_text()))
    else:
        observation = client.observation()
        args.output.mkdir(parents=True, exist_ok=True)
        images = {}
        pending = observation.get("pending")
        if pending:
            for camera, path in pending["frames"].items():
                target = args.output / f"{pending['observation_id']}_{camera}.jpg"
                target.write_bytes(client.frame(path))
                images[camera] = str(target.resolve())
        target = args.output / "observation.json"
        target.write_text(json.dumps(observation, ensure_ascii=False, indent=2))
        result = {
            "observation": str(target.resolve()),
            "images": images,
            "pending": pending,
            "task_outcome": observation["task_outcome"],
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
