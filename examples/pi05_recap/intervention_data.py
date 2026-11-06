"""Validate HIL recordings and export segment masks, without relabeling human actions as policy samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import _contract, _dataset, _provenance, compute_return_targets


def human_windows(indices: list[int], segments: list[int], horizon: int) -> list[int]:
    if horizon < 1:
        raise ValueError("Action horizon must be positive")
    valid = set(indices)
    return [start for start in indices if start + horizon <= len(segments)
            and all(index in valid and segments[index] == segments[start]
                    for index in range(start, start + horizon))]


def export_interventions(root: str | Path, *, horizon: int = 50) -> dict:
    root = Path(root).expanduser().resolve()
    meta = json.loads((root / "rl_episode.json").read_text())
    if meta.get("schema_version") != 2 or meta.get("leader_channel") != "can3":
        raise ValueError("Expected a version-2 right-arm intervention recording")
    if meta.get("arm_channels") != ["can1"] or meta.get("arm_roles") != {"can1": "right_follower"}:
        raise ValueError("Intervention recording has an unexpected follower mapping")
    if meta.get("quality", {}).get("valid") is not True or meta.get("status") != "saved":
        raise ValueError("Cannot export invalid or unfinished intervention data")
    if meta.get("outcome") not in ("success", "failure") or not meta.get("terminated") or meta.get("truncated"):
        raise ValueError("Label the physical task outcome before exporting training masks")
    checkpoint = Path(meta["checkpoint"]).resolve()
    contract = _contract(checkpoint)
    if meta.get("action_names") != contract["action_names"] or sorted(meta.get("camera_keys", [])) != contract["camera_keys"]:
        raise ValueError("Recording contract differs from the source checkpoint")
    info, episodes = _dataset(root, contract)
    if len(episodes) != 1 or meta.get("frames") != info["total_frames"]:
        raise ValueError("Expected one complete recorded episode")
    rows = episodes[meta["episode_index"]]["rows"]
    path = root / "rl_provenance.jsonl"
    valid, _, times, quality = _provenance(path, rows, contract["camera_keys"], allow_human=True)
    provenance = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    command_path = (root / meta.get("command_file", "rl_commands.jsonl")).resolve()
    if command_path.parent != root:
        raise ValueError("Command log must remain inside its recording directory")
    commands = [json.loads(line) for line in command_path.read_text().splitlines() if line.strip()]
    if len(commands) != meta.get("command_count") or any(
        b["id"] <= a["id"] or b["sent_at"] < a["sent_at"]
        for a, b in zip(commands, commands[1:], strict=False)
    ):
        raise ValueError("Complete command log is missing or out of order")
    command_map = {command["id"]: command for command in commands}
    events = meta.get("control_segments", [])
    if not events or [event["id"] for event in events] != list(range(len(events))):
        raise ValueError("Missing or noncontiguous intervention segments")
    if any(not np.isfinite(event["at"]) for event in events) or any(
        b["at"] <= a["at"] for a, b in zip(events, events[1:], strict=False)
    ):
        raise ValueError("Intervention segment times must increase")
    human, policy, segment_ids = [], [], []
    fresh = set(valid)
    for index, record in enumerate(provenance):
        control = record.get("control", {})
        event = next((item for item in reversed(events) if item["at"] <= record["observed_at"]), None)
        if event is None or control != event:
            raise ValueError("Frame control ownership does not match the timestamped segment log")
        segment_ids.append(event["id"])
        command = record.get("command")
        if command:
            sent = command_map.get(command["id"])
            if sent is None or sent["sent_at"] != command["sent_at"] or sent["action"] != command["action"]:
                raise ValueError("Frame command disagrees with the complete command log")
        if index not in fresh or command is None or event["source"] not in ("human", "policy"):
            continue
        if command["source"] != event["source"]:
            continue  # Held/previous command during the first frame of a switch.
        if command.get("segment_id") != event["id"]:
            raise ValueError("Actual command belongs to a different control segment")
        if command.get("clipped"):
            continue
        (human if event["source"] == "human" else policy).append(index)
    assisted = any(event["source"] == "human" for event in events)
    if assisted != meta["assisted"] or (assisted and not human):
        raise ValueError("Assisted episode flag or human frames disagree with provenance")
    usable = sorted(human + policy)
    if not usable:
        raise ValueError("No fresh usable commands")
    # Only the last uninterrupted ownership segment receives the terminal outcome.
    # The earlier autonomous segment must not receive credit for a human rescue.
    last = usable[-1]
    returns = compute_return_targets(times[:last + 1], outcome=meta["outcome"], terminated=True,
                                     truncated=False, segment_ids=segment_ids[:last + 1])
    valid_returns = [i for i in usable if i <= last and returns["valid"][i]]
    return {
        "schema": "lerobot.hil_capture.v1", "episode_id": meta["episode_id"],
        "dataset_root": str(root), "source_checkpoint": str(checkpoint),
        "command_file": str(command_path), "command_count": len(commands),
        "outcome": meta["outcome"], "assisted": assisted,
        "master_sync_enabled": bool(meta.get("master_sync_enabled", False)),
        "autonomous_success": meta["outcome"] == "success" and not assisted,
        "control_segments": events, "segment_ids": segment_ids,
        "human_frame_indices": human, "policy_frame_indices": policy,
        "human_bc_window_starts": human_windows(human, segment_ids, horizon) if meta["outcome"] == "success" else [],
        "action_horizon": horizon, "terminal_return_frame_indices": valid_returns,
        "policy_terminal_return_frame_indices": sorted(set(policy) & set(valid_returns)),
        "excluded_frame_indices": sorted(set(range(len(rows))) - set(usable)),
        "training_quality_filter": quality, "on_policy_actor_eligible": False,
        "note": "Human commands are correction supervision. Policy commands are actual interpolated targets, not raw policy actions/log probabilities. No window crosses control ownership changes.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--horizon", type=int, default=50)
    args = parser.parse_args()
    report = export_interventions(args.root, horizon=args.horizon)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Exported {len(report['human_frame_indices'])} human frames and {len(report['policy_frame_indices'])} policy frames")


if __name__ == "__main__":
    main()
