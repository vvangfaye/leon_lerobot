"""Matched held-out PI05 chunks; no robot commands or closed-loop success claims.

Run with ``python -m examples.pi05_recap.legacy_pilot_evaluation --help``.
The default comparison gives both policies the original task, without an
advantage prefix. A positive-prompt group is an optional separate diagnostic.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lerobot.utils.recap import POSITIVE_PROMPT_PREFIX

from .pipeline import (
    EpisodeReader,
    action_mask,
    file_hash,
    observation_batch,
    read_manifest,
    stage_directory,
    write_json,
)
from .training import load_native_policy, masked_mean_flow_loss


def ensure_live_idle(url: str) -> None:
    """Read-only GPU contention check; never change the inference service."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=3) as response:
        state = json.load(response)
    if (state.get("job") or {}).get("active"):
        raise RuntimeError("Live inference is active; stop this offline GPU evaluation")


def select_heldout_cases(manifest: dict, horizon: int, frames_per_episode: int = 3) -> list[dict]:
    """Keep the manifest's original whole-demo validation split and full windows."""
    if frames_per_episode < 1 or horizon < 3:
        raise ValueError("Need positive case counts and at least three action steps for roughness")
    episodes = sorted(
        (e for e in manifest["episodes"] if e["source"] == "demo" and e["split"] == "val"),
        key=lambda e: (e["episode_index"], e["episode_id"]),
    )
    if not episodes:
        raise ValueError("No original held-out expert episodes in this manifest")
    cases = []
    for episode in episodes:
        if episode["outcome"] != "success":
            raise ValueError("Held-out expert validation requires successful demos")
        if episode["frames"] < horizon:
            raise ValueError(f"Held-out episode is shorter than a full chunk: {episode['episode_id']}")
        # Include the trimmed start and the end, with uniform interior coverage.
        starts = np.unique(np.linspace(0, episode["frames"] - horizon, frames_per_episode).astype(int))
        for frame in starts:
            cases.append({"episode": episode, "frame_index": int(frame), "case_index": len(cases)})
    return cases


def action_metrics(actions: np.ndarray, current: np.ndarray, joint_indices: list[int], grip: int) -> dict:
    """Physical joint radians and gripper metres are measured separately.

    Finite differences are per raw predicted step, not acceleration/jerk of the
    real robot: SDK interpolation and its actual timing are deliberately absent.
    """
    actions, current = np.asarray(actions, dtype=np.float64), np.asarray(current, dtype=np.float64)
    if actions.ndim != 2 or len(actions) < 3 or current.shape != (actions.shape[1],):
        raise ValueError("A full action chunk and matching current physical state are required")
    if not joint_indices or not np.isfinite(actions).all() or not np.isfinite(current).all():
        raise ValueError("Joint metrics require finite actions/state and explicit joint indices")
    joints = np.rad2deg(actions[:, joint_indices])
    steps, second = np.diff(joints, axis=0), np.diff(joints, n=2, axis=0)
    gripper = actions[:, grip] * 1000
    return {
        "joint_net_motion_l2_deg": float(np.linalg.norm(joints[-1] - joints[0])),
        "joint_end_from_current_l2_deg": float(
            np.linalg.norm(joints[-1] - np.rad2deg(current[joint_indices]))
        ),
        "joint_motion_from_current_rms_deg": float(
            np.sqrt(np.mean((joints - np.rad2deg(current[joint_indices])) ** 2))
        ),
        "joint_path_length_l2_deg": float(np.linalg.norm(steps, axis=1).sum()),
        "joint_entry_max_deg": float(np.abs(joints[0] - np.rad2deg(current[joint_indices])).max()),
        "joint_step_rms_deg": float(np.sqrt(np.mean(steps**2))),
        "joint_second_difference_rms_deg": float(np.sqrt(np.mean(second**2))),
        "joint_second_difference_p95_deg": float(np.quantile(np.abs(second), 0.95)),
        "gripper_net_motion_mm": float(abs(gripper[-1] - gripper[0])),
        "gripper_path_length_mm": float(np.abs(np.diff(gripper)).sum()),
        "gripper_second_difference_rms_mm": float(np.sqrt(np.mean(np.diff(gripper, n=2) ** 2))),
    }


def _ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator > 1e-6 else None


def summarize_pairs(records: list[dict], *, minimum_motion_ratio: float = 0.8) -> dict:
    """Use ratios of paired sums, avoiding huge ratios for nearly static chunks."""
    if not records or not 0 < minimum_motion_ratio <= 1:
        raise ValueError("Need paired records and a motion floor in (0,1]")
    groups = {}
    for prompt in sorted({record["prompt"] for record in records}):
        rows = [r for r in records if r["prompt"] == prompt]
        sums = {
            model: {
                key: sum(r[model][key] for r in rows)
                for key in (
                    "joint_net_motion_l2_deg",
                    "joint_end_from_current_l2_deg",
                    "joint_path_length_l2_deg",
                    "joint_second_difference_rms_deg",
                )
            }
            for model in ("base", "candidate")
        }
        ratios = {key: _ratio(sums["candidate"][key], sums["base"][key]) for key in sums["base"]}
        warnings = []
        for key in ("joint_net_motion_l2_deg", "joint_end_from_current_l2_deg", "joint_path_length_l2_deg"):
            if ratios[key] is not None and ratios[key] < minimum_motion_ratio:
                warnings.append(f"{key} shrank below {minimum_motion_ratio:.0%} of matched base")
        roughness = ratios["joint_second_difference_rms_deg"]
        if roughness is not None and roughness > 1.25:
            warnings.append("Raw joint second-difference roughness exceeds 125% of matched base")
        groups[prompt] = {
            "pairs": len(rows),
            "candidate_to_base_ratios": ratios,
            "mean_joint_drift_rms_deg": float(np.mean([r["joint_drift_rms_deg"] for r in rows])),
            "mean_gripper_drift_rms_mm": float(np.mean([r["gripper_drift_rms_mm"] for r in rows])),
            "joint_drift_to_base_motion_rms_ratio": _ratio(
                sum(r["joint_drift_rms_deg"] for r in rows),
                sum(r["base"]["joint_motion_from_current_rms_deg"] for r in rows),
            ),
            "base_flow_validation_loss": float(np.mean([r["base"]["flow_validation_loss"] for r in rows])),
            "candidate_flow_validation_loss": float(
                np.mean([r["candidate"]["flow_validation_loss"] for r in rows])
            ),
            "offline_motion_guard": "flagged" if warnings else "no_flag",
            "warnings": warnings,
        }
    return groups


def _processor_contract(checkpoint: Path, name: str) -> dict:
    value = json.loads((checkpoint / f"policy_{name}.json").read_text())
    for step in value.get("steps", []):
        if step.get("registry_name") == "device_processor":
            step.get("config", {}).pop("device", None)
        if "state_file" in step:
            state = (checkpoint / step["state_file"]).resolve()
            if not state.is_relative_to(checkpoint.resolve()) or not state.is_file():
                raise ValueError("Processor state must be an existing checkpoint-local file")
            step["state_file"] = {"sha256": file_hash(state)}
    return value


def _checkpoint_contract(checkpoint: Path) -> dict:
    config = json.loads((checkpoint / "config.json").read_text())
    if config.get("type") != "pi05" or config.get("n_action_steps") != config.get("chunk_size"):
        raise ValueError("Evaluation requires full native PI05 action chunks")
    return {
        key: config.get(key)
        for key in (
            "type",
            "chunk_size",
            "n_action_steps",
            "max_action_dim",
            "max_state_dim",
            "input_features",
            "output_features",
            "normalization_mapping",
            "num_inference_steps",
        )
    } | {
        "input_order": list(config["input_features"]),
        "preprocessor": _processor_contract(checkpoint, "preprocessor"),
        "postprocessor": _processor_contract(checkpoint, "postprocessor"),
    }


def _batch_digest(batch: dict) -> str:
    digest = hashlib.sha256()
    for key in sorted(batch):
        value = batch[key]
        digest.update(key.encode())
        if isinstance(value, torch.Tensor):
            digest.update(str((tuple(value.shape), value.dtype)).encode())
            tensor = value.detach().cpu().contiguous()
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        else:
            digest.update(json.dumps(value, sort_keys=True).encode())
    return digest.hexdigest()


def _reset(*objects: Any) -> None:
    for obj in objects:
        if hasattr(obj, "reset"):
            obj.reset()


@torch.inference_mode()
def _flow_validation(
    policy: Any, batch: dict, mask: torch.Tensor, noise: torch.Tensor, times: torch.Tensor
) -> float:
    actions = policy.prepare_action(batch)
    images, image_masks = policy._preprocess_images(batch)
    states, state_masks = policy._prepare_memory_states(batch)
    losses = policy.model.forward(
        images,
        image_masks,
        batch["observation.language.tokens"],
        batch["observation.language.attention_mask"],
        actions,
        noise,
        times,
        prefix_mask=None,
        states=states,
        state_masks=state_masks,
    )
    return float(masked_mean_flow_loss(losses, mask.to(losses.device), batch["action"].shape[-1]))


def evaluate_candidate(
    manifest_path: str,
    candidate: str,
    output: str,
    *,
    frames_per_episode: int = 3,
    seeds: tuple[int, ...] = (41, 42, 43),
    include_positive_prompt: bool = False,
    minimum_motion_ratio: float = 0.8,
    device: str = "cuda",
    live_api: str = "http://127.0.0.1:7862/api/inference",
) -> dict:
    """Serial model loads; matching observation/prompt/noise/time across both policies."""
    if not seeds or len(set(seeds)) != len(seeds) or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("Provide distinct nonnegative integer seeds")
    if not math.isfinite(minimum_motion_ratio) or not 0 < minimum_motion_ratio <= 1:
        raise ValueError("Motion shrink warning floor must be in (0,1]")
    manifest, manifest_file = read_manifest(manifest_path)
    base, candidate_path = Path(manifest["base_checkpoint"]).resolve(), Path(candidate).expanduser().resolve()
    contract = _checkpoint_contract(base)
    if _checkpoint_contract(candidate_path) != contract:
        raise ValueError(
            "Base and candidate model/normalization/action contracts must match before evaluation"
        )
    horizon, latent_dim = int(contract["chunk_size"]), int(contract["max_action_dim"])
    cases = select_heldout_cases(manifest, horizon, frames_per_episode)
    names = manifest["contract"]["action_names"]
    joints = [i for i, name in enumerate(names) if name.startswith("joint")]
    grippers = [i for i, name in enumerate(names) if name.startswith("gripper")]
    if len(grippers) != 1 or not joints or len(joints) + 1 != len(names):
        raise ValueError(
            "This NERO evaluation expects named joints and one gripper, in physical rad/metre units"
        )
    grip = grippers[0]
    prompts = ["original_task", "positive_task"] if include_positive_prompt else ["original_task"]
    target = stage_directory(output)
    started = time.monotonic()
    plan = {
        "schema": "lerobot.pi05.legacy_pilot_evaluation.v1",
        "offline_only": True,
        "manifest": str(manifest_file),
        "manifest_sha256": file_hash(manifest_file),
        "base_checkpoint": str(base),
        "candidate_checkpoint": str(candidate_path),
        "checkpoint_sha256": {
            name: {filename: file_hash(path / filename) for filename in ("config.json", "model.safetensors")}
            for name, path in (("base", base), ("candidate", candidate_path))
        },
        "heldout_source": "original manifest expert demo validation episodes only",
        "validation_episode_indices": sorted({c["episode"]["episode_index"] for c in cases}),
        "cases": [{"episode_id": c["episode"]["episode_id"], "frame_index": c["frame_index"]} for c in cases],
        "seeds": list(seeds),
        "prompts": prompts,
        "horizon": horizon,
        "minimum_motion_ratio": minimum_motion_ratio,
        "roughness_definition": "Raw per-step second differences, without SDK interpolation or physical timing",
        "limitation": "Matched open-loop chunks and flow fit cannot prove closed-loop robot success or safety",
    }
    write_json(target / "evaluation_plan.json", plan)
    arrays, results, batch_digests = {}, {}, {}
    reader = EpisodeReader(horizon, max_roots=2)
    # The exact decoded observation and expert actions are reused between models.
    for case in cases:
        case["sample"] = dict(reader.sample(case["episode"], case["frame_index"]))
        mask = action_mask(case["episode"], case["frame_index"], horizon, case["sample"])
        if not mask.all():
            raise ValueError("Held-out comparison requires complete valid expert action windows")
        case["mask"] = mask.unsqueeze(0)
    gpu = torch.device(device).type == "cuda"

    def idle() -> None:
        if gpu:
            ensure_live_idle(live_api)

    try:
        for model_name, checkpoint in (("base", base), ("candidate", candidate_path)):
            idle()
            print(f"Loading offline {model_name}: {checkpoint}", flush=True)
            policy, pre, post = load_native_policy(checkpoint, device)
            try:
                cameras = list(policy.config.image_features)
                if set(cameras) != set(manifest["contract"]["camera_keys"]):
                    raise ValueError("Policy cameras differ from the expert validation contract")
                for prompt in prompts:
                    for case in cases:
                        episode, sample = case["episode"], case["sample"]
                        original = episode["task"]
                        if original.startswith(POSITIVE_PROMPT_PREFIX):
                            raise ValueError(
                                "Original expert task must not already contain the positive prefix"
                            )
                        task = (POSITIVE_PROMPT_PREFIX if prompt == "positive_task" else "") + original
                        for seed in seeds:
                            idle()
                            _reset(policy, pre, post)
                            batch = pre(observation_batch([sample], cameras, [task]))
                            key = (prompt, case["case_index"], seed)
                            digest = _batch_digest(batch)
                            if model_name == "base":
                                batch_digests[key] = digest
                            elif batch_digests[key] != digest:
                                raise ValueError(
                                    "Matched policies received different normalized observations/targets/tokens"
                                )
                            generator = torch.Generator(device="cpu").manual_seed(seed)
                            noise = torch.randn((1, horizon, latent_dim), generator=generator).to(device)
                            generator.manual_seed(seed + 1000003)
                            flow_noise = torch.randn((1, horizon, latent_dim), generator=generator).to(device)
                            times = (0.05 + 0.9 * torch.rand((1,), generator=generator)).to(device)
                            with torch.inference_mode():
                                predicted = post(policy.predict_action_chunk(batch, noise=noise))
                                actions = predicted.squeeze(0).float().cpu().numpy()
                                idle()
                                flow = _flow_validation(policy, batch, case["mask"], flow_noise, times)
                            idle()
                            if actions.shape != (horizon, len(names)) or not np.isfinite(actions).all():
                                raise ValueError("Native policy produced an invalid physical action chunk")
                            state = sample["observation.state"].cpu().numpy()
                            metrics = action_metrics(actions, state, joints, grip)
                            metrics["flow_validation_loss"] = flow
                            array_key = f"{model_name}_{prompt}_{case['case_index']}_{seed}"
                            arrays[array_key] = actions
                            results[(model_name, *key)] = metrics
                np.savez_compressed(target / "matched_actions.npz", **arrays)
            finally:
                del policy, pre, post
                gc.collect()
                if gpu:
                    torch.cuda.empty_cache()
        records = []
        for prompt in prompts:
            for case in cases:
                for seed in seeds:
                    key = (prompt, case["case_index"], seed)
                    first = arrays[f"base_{prompt}_{case['case_index']}_{seed}"]
                    second = arrays[f"candidate_{prompt}_{case['case_index']}_{seed}"]
                    records.append(
                        {
                            "prompt": prompt,
                            "episode_id": case["episode"]["episode_id"],
                            "episode_index": case["episode"]["episode_index"],
                            "split": "val",
                            "source": "demo",
                            "frame_index": case["frame_index"],
                            "seed": seed,
                            "base": results[("base", *key)],
                            "candidate": results[("candidate", *key)],
                            "joint_drift_rms_deg": float(
                                np.rad2deg(np.sqrt(np.mean((second[:, joints] - first[:, joints]) ** 2)))
                            ),
                            "gripper_drift_rms_mm": float(
                                1000 * np.sqrt(np.mean((second[:, grip] - first[:, grip]) ** 2))
                            ),
                        }
                    )
        report = {
            **plan,
            "status": "completed",
            "elapsed_seconds": time.monotonic() - started,
            "summary": summarize_pairs(records, minimum_motion_ratio=minimum_motion_ratio),
            "records": records,
        }
        write_json(target / "comparison.json", report)
        return report
    except Exception as error:
        write_json(target / "state.json", {"status": "aborted", "reason": str(error), "offline_only": True})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frames-per-episode", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    parser.add_argument("--include-positive-prompt", action="store_true")
    parser.add_argument("--minimum-motion-ratio", type=float, default=0.8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--live-api", default="http://127.0.0.1:7862/api/inference")
    args = vars(parser.parse_args())
    args["manifest_path"] = args.pop("manifest")
    args["seeds"] = tuple(args["seeds"])
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    torch.set_num_threads(4)
    result = evaluate_candidate(**args)
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
