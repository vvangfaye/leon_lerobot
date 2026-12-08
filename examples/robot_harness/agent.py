#!/usr/bin/env python
"""Optional unattended vision-agent adapter for an OpenAI-compatible endpoint.

The default integration uses an active Codex session instead. This runner only
submits bounded decisions to an already-started harness, never starts robot motion
on its own, and stops its own trial if the model request fails.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
from pathlib import Path

import requests
from client import HarnessClient

PROMPT = Path(__file__).with_name("AGENT_PROMPT.md")


def model_decision(
    client: HarnessClient, snapshot: dict, endpoint: str, model: str, api_key: str | None, timeout: float
) -> dict:
    pending = snapshot["pending"]
    content = [
        {
            "type": "text",
            "text": json.dumps(
                {
                    "observation": pending,
                    "options": snapshot["options"],
                    "last_evaluation": snapshot["last_evaluation"],
                    "policy_chunks": snapshot["policy_chunks"],
                },
                ensure_ascii=False,
            ),
        }
    ]
    reference = None
    if snapshot["executor"] == "code":
        reference = snapshot["program"]["source"].get("reference")
    else:
        manifest = Path(__file__).resolve().parents[2] / "outputs/robot_harness/references/manifest.json"
        if manifest.is_file():
            reference = next(
                (
                    entry["contact_sheet"]
                    for entry in json.loads(manifest.read_text())["references"]
                    if pending["task"] in entry["tasks"]
                ),
                None,
            )
    if reference and Path(reference).is_file():
        encoded = base64.b64encode(Path(reference).read_bytes()).decode("ascii")
        content.extend(
            [
                {
                    "type": "text",
                    "text": "Reference demonstration. Rows show cameras and columns show time. Use current images to verify the live task.",
                },
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}},
            ]
        )
    for camera, path in pending["frames"].items():
        encoded = base64.b64encode(client.frame(path)).decode("ascii")
        content.extend(
            [
                {"type": "text", "text": camera},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}},
            ]
        )
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    response = requests.post(
        endpoint.rstrip("/") + "/chat/completions",
        headers=headers,
        timeout=timeout,
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": PROMPT.read_text()},
                {"role": "user", "content": content},
            ],
            "response_format": {"type": "json_object"},
        },
    )
    # Do not print provider error bodies: they may contain request or account data.
    if not response.ok:
        raise ValueError(f"Vision endpoint returned HTTP {response.status_code}")
    result = json.loads(response.json()["choices"][0]["message"]["content"])
    if result.get("run_id") != pending["run_id"] or result.get("observation_id") != pending["observation_id"]:
        raise ValueError("Vision agent returned a decision for a different observation")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7862")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint including /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env", default="HARNESS_API_KEY")
    parser.add_argument("--timeout", type=float, default=20)
    parser.add_argument("--max-decisions", type=int, default=100)
    args = parser.parse_args()
    if not 1 <= args.timeout <= 60 or not 1 <= args.max_decisions <= 1000:
        parser.error("timeout must be 1–60 seconds and max-decisions 1–1000")
    client = HarnessClient(args.url)
    snapshot = client.observation()
    run_id = snapshot["run_id"]
    if snapshot["closed"]:
        parser.error("Start a harness trial before joining with the agent runner")
    if args.timeout >= snapshot["options"]["decision_timeout_s"]:
        parser.error("Model timeout must be shorter than the harness decision timeout")
    submitted: set[str] = set()
    try:
        while True:
            snapshot = client.observation()
            if snapshot["run_id"] != run_id or snapshot["closed"]:
                break
            pending = snapshot.get("pending")
            if not pending or pending["observation_id"] in submitted:
                time.sleep(0.2)
                continue
            if len(submitted) >= args.max_decisions:
                break
            value = model_decision(
                client, snapshot, args.base_url, args.model, os.environ.get(args.api_key_env), args.timeout
            )
            client.submit(value)
            submitted.add(pending["observation_id"])
            print(
                json.dumps({"observation_id": pending["observation_id"], "action": value["action"]}),
                flush=True,
            )
    finally:
        try:
            snapshot = client.observation()
            if snapshot["run_id"] == run_id and not snapshot["closed"]:
                client.stop(run_id)
        except (ValueError, requests.RequestException):
            # The server-side deadline still holds the arm if the client disappears.
            pass


if __name__ == "__main__":
    main()
