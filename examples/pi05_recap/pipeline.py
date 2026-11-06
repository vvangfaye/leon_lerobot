"""Offline feature, value, advantage and actor stages for local RECAP-style RL.

This deliberately keeps hardware outside the learner. Original datasets and the
supervised checkpoint are read-only inputs; every stage writes a new directory.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .training import load_native_policy
from .value import ValueConfig, ValueHead, fit_value


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stage_directory(path: str | Path) -> Path:
    target = Path(path).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=False)
    return target


def read_manifest(path: str | Path, *, policy: bool = False, min_rollouts: int = 20) -> tuple[dict, Path]:
    from .data import load_manifest

    path = Path(path).expanduser().resolve()
    manifest = load_manifest(path, require_policy_data=policy)
    if policy:
        if min_rollouts < 4:
            raise ValueError("At least four autonomous rollout episodes are required even for a pilot")
        rollouts = [episode for episode in manifest["episodes"] if episode["source"] == "rollout"]
        autonomous = [episode for episode in rollouts if not episode.get("assisted", False)]
        if len(autonomous) < min_rollouts:
            raise ValueError(
                f"Only {len(autonomous)} autonomous labeled rollouts; need at least {min_rollouts}. "
                "Collect successful and failed attempts before policy RL; value-only pretraining is separate."
            )
        for split in ("train", "val"):
            outcomes = {episode["outcome"] for episode in autonomous if episode["split"] == split}
            if outcomes != {"success", "failure"}:
                raise ValueError(f"Policy RL needs autonomous success and failure episodes in {split}")
    return manifest, path


def provenance(manifest_path: Path, base_checkpoint: str) -> dict:
    base = Path(base_checkpoint).expanduser().resolve()
    files = ["config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"]
    files.extend(path.name for path in sorted(base.glob("policy_*_step_*.safetensors")))
    if (base / "recap_policy.json").exists():
        files.append("recap_policy.json")
    return {
        "manifest": str(manifest_path),
        "manifest_sha256": file_hash(manifest_path),
        "base_checkpoint": str(base),
        "base_sha256": {name: file_hash(base / name) for name in files},
    }


def episode_file(episode: dict) -> str:
    return hashlib.sha256(episode["episode_id"].encode()).hexdigest()[:20] + ".npz"


class EpisodeReader:
    """Bounded cache of read-only LeRobot roots, with exact original frame mapping."""

    def __init__(self, horizon: int = 1, max_roots: int = 8) -> None:
        self.horizon, self.max_roots = horizon, max_roots
        self.datasets: OrderedDict[str, tuple[Any, dict[int, np.ndarray]]] = OrderedDict()

    def _dataset(self, episode: dict) -> tuple[Any, np.ndarray]:
        from lerobot.datasets import LeRobotDataset

        root = episode["dataset_root"]
        if root not in self.datasets:
            dataset = LeRobotDataset(
                repo_id="local/recap",
                root=root,
                video_backend="pyav",
                download_videos=False,
                delta_timestamps={"action": [i / episode["fps"] for i in range(self.horizon)]},
            )
            table = dataset.hf_dataset.select_columns(["episode_index", "frame_index"]).to_dict()
            episode_indices = np.asarray(table["episode_index"], dtype=np.int64)
            frame_indices = np.asarray(table["frame_index"], dtype=np.int64)
            mapping = {}
            for identity in np.unique(episode_indices):
                rows = np.flatnonzero(episode_indices == identity)
                if not np.array_equal(frame_indices[rows], np.arange(len(rows))):
                    raise ValueError(
                        f"Dataset {root} has non-contiguous frame indices for episode {identity}"
                    )
                mapping[int(identity)] = rows
            self.datasets[root] = dataset, mapping
            while len(self.datasets) > self.max_roots:
                self.datasets.popitem(last=False)
        self.datasets.move_to_end(root)
        dataset, mapping = self.datasets[root]
        rows = mapping.get(episode["episode_index"])
        if rows is None or len(rows) != episode["frames"]:
            raise ValueError(f"Dataset changed after manifest preparation: {episode['episode_id']}")
        return dataset, rows

    def sample(self, episode: dict, index: int) -> dict:
        dataset, rows = self._dataset(episode)
        if not 0 <= index < len(rows):
            raise ValueError("Episode frame is outside the manifest")
        sample = dataset[int(rows[index])]
        if int(sample["episode_index"]) != episode["episode_index"]:
            raise ValueError("LeRobot reader returned the wrong episode")
        return sample


def observation_batch(samples: list[dict], camera_keys: list[str], tasks: list[str]) -> dict:
    if not samples:
        raise ValueError("Cannot prepare an empty observation batch")
    result = {
        "task": tasks,
        "observation.state": torch.stack([sample["observation.state"] for sample in samples]),
    }
    for key in camera_keys:
        if any(key not in sample for sample in samples):
            raise ValueError(f"Missing required camera {key}")
        images = torch.stack([sample[key] for sample in samples])
        result[key] = images.float() / 255 if images.dtype == torch.uint8 else images.float()
    if "action" in samples[0]:
        result["action"] = torch.stack([sample["action"] for sample in samples])
    return result


@torch.no_grad()
def frozen_visual_features(policy: Any, batch: dict[str, Tensor]) -> Tensor:
    """Mean-pool each frozen camera embedding, concatenate normalized real state."""
    policy.eval()
    images, masks = policy._preprocess_images(batch)
    embedded = policy.model._embed_images(images, masks)
    features = [item.float().mean(dim=1) for item in embedded]
    state = batch["observation.state"]
    if state.ndim != 2:
        raise ValueError("First RECAP release requires one current state per observation")
    features.append(state.float())
    result = torch.cat(features, dim=-1)
    if not torch.isfinite(result).all():
        raise RuntimeError("Frozen PI05 feature extraction returned non-finite values")
    return result


def cache_features(
    manifest_path: str,
    output: str,
    *,
    device: str = "cuda",
    batch_size: int = 4,
    failure_penalty: float = 120.0,
    time_cost_per_second: float = 1.0,
    gamma_per_second: float = 1.0,
) -> dict:
    from .data import compute_return_targets

    if batch_size < 1:
        raise ValueError("Feature batch size must be positive")
    manifest, manifest_file = read_manifest(manifest_path)
    report = provenance(manifest_file, manifest["base_checkpoint"])
    directory = stage_directory(output)
    write_json(directory / "state.json", {"status": "running", "stage": "frozen_features"})
    policy, preprocessor, _ = load_native_policy(manifest["base_checkpoint"], device)
    reader = EpisodeReader()
    camera_keys = list(policy.config.image_features)
    reward_config = {
        "failure_penalty": failure_penalty,
        "time_cost_per_second": time_cost_per_second,
        "gamma_per_second": gamma_per_second,
        "time_unit": "physical_seconds",
    }
    report.update(schema_version=1, camera_keys=camera_keys, episodes=[], reward_config=reward_config)
    for episode in manifest["episodes"]:
        if set(camera_keys) != set(episode["camera_keys"]):
            raise ValueError(f"Camera contract differs for {episode['episode_id']}")
        chunks = []
        for start in range(0, episode["frames"], batch_size):
            samples = [
                reader.sample(episode, index)
                for index in range(start, min(start + batch_size, episode["frames"]))
            ]
            batch = preprocessor(observation_batch(samples, camera_keys, [episode["task"]] * len(samples)))
            with torch.inference_mode():
                chunks.append(frozen_visual_features(policy, batch).cpu().to(torch.float16).numpy())
        rewards = compute_return_targets(
            episode["frame_times"],
            outcome=episode["outcome"],
            terminated=episode["terminated"],
            truncated=episode["truncated"],
            failure_penalty=failure_penalty,
            time_cost_per_second=time_cost_per_second,
            gamma_per_second=gamma_per_second,
            segment_ids=episode["segment_ids"],
        )
        valid = np.asarray(rewards["valid"], dtype=bool)
        real = np.zeros(episode["frames"], dtype=bool)
        real[episode["valid_frame_indices"]] = True
        valid &= real
        filename = episode_file(episode)
        np.savez_compressed(
            directory / filename,
            features=np.concatenate(chunks),
            returns=rewards["returns"],
            rewards=rewards["rewards"],
            discounts=rewards["discounts"],
            valid=valid,
        )
        report["episodes"].append({**episode, "file": filename, "valid_value_frames": int(valid.sum())})
        print(f"Cached {episode['episode_id']}: {episode['frames']} frames", flush=True)
    write_json(directory / "cache.json", report)
    write_json(directory / "state.json", {"status": "completed", "stage": "frozen_features"})
    return report


def load_cache(path: str | Path) -> tuple[Path, dict]:
    directory = Path(path).expanduser().resolve()
    state = json.loads((directory / "state.json").read_text())
    if state.get("status") != "completed":
        raise ValueError("Feature stage has not completed successfully")
    metadata = json.loads((directory / "cache.json").read_text())
    manifest = Path(metadata["manifest"])
    if not manifest.is_file() or file_hash(manifest) != metadata["manifest_sha256"]:
        raise ValueError("Manifest changed since frozen feature extraction")
    validate_base_hashes(metadata["base_checkpoint"], metadata["base_sha256"])
    return directory, metadata


def validate_base_hashes(checkpoint: str, hashes: dict[str, str]) -> None:
    if not hashes or "model.safetensors" not in hashes or "config.json" not in hashes:
        raise ValueError("Source checkpoint audit hashes are missing")
    base = Path(checkpoint)
    for name, digest in hashes.items():
        if Path(name).name != name or not (base / name).is_file() or file_hash(base / name) != digest:
            raise ValueError(f"Source checkpoint changed since feature extraction: {name}")


def train_legacy_value_for_diagnostics(
    cache: str, output: str, config: ValueConfig, *, device: str = "cpu"
) -> dict:
    directory, metadata = load_cache(cache)
    features, targets, train, val = [], [], [], []
    for episode in metadata["episodes"]:
        with np.load(directory / episode["file"], allow_pickle=False) as data:
            features.append(torch.from_numpy(data["features"].astype(np.float32)))
            targets.append(torch.from_numpy(data["returns"].astype(np.float32)))
            valid = torch.from_numpy(data["valid"])
            train.append(valid & (episode["split"] == "train"))
            val.append(valid & (episode["split"] == "val"))
    model, report = fit_value(
        torch.cat(features),
        torch.cat(targets),
        torch.cat(train),
        torch.cat(val),
        config,
        device=device,
    )
    target = stage_directory(output)
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "feature_dim": report["feature_dim"],
            "hidden_dim": config.hidden_dim,
        },
        target / "value.pt",
    )
    report.update(
        cache=str(directory),
        cache_sha256=file_hash(directory / "cache.json"),
        manifest_sha256=metadata["manifest_sha256"],
        base_checkpoint=metadata["base_checkpoint"],
    )
    write_json(target / "value_report.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "history"}, indent=2), flush=True)
    return report


def load_legacy_value_for_diagnostics(path: str | Path, device: str = "cpu") -> tuple[ValueHead, dict]:
    directory = Path(path).expanduser().resolve()
    state = torch.load(directory / "value.pt", map_location="cpu", weights_only=True)
    model = ValueHead(state["feature_dim"], state["hidden_dim"])
    model.load_state_dict(state["state_dict"], strict=True)
    model.to(device).eval()
    return model, json.loads((directory / "value_report.json").read_text())


def fresh_advantage_mask(
    advantage_valid: np.ndarray,
    bootstrap_index: np.ndarray,
    observation_valid: np.ndarray,
    *,
    n_steps: int,
    terminated: bool,
) -> np.ndarray:
    """Require real, fresh states throughout a scored advantage window.

    The bootstrap observation must itself be valid. A known terminal reward is
    different: it needs no value bootstrap from the last observation. Thus an
    invalid terminal *observation* does not erase the known outcome of an earlier
    otherwise fresh window. Its own state can never be an eligible label start.
    """
    original = np.asarray(advantage_valid)
    bootstrap = np.asarray(bootstrap_index)
    fresh = np.asarray(observation_valid)
    if (
        original.ndim != 1
        or original.dtype != np.bool_
        or fresh.shape != original.shape
        or fresh.dtype != np.bool_
        or bootstrap.shape != original.shape
        or bootstrap.dtype.kind not in "iu"
        or n_steps < 1
        or type(terminated) is not bool
    ):
        raise ValueError("Invalid advantage validity/bootstrap/freshness contract")
    valid = original & fresh
    missing = np.r_[0, np.cumsum(~fresh)]
    length = len(valid)
    for start in np.flatnonzero(valid):
        successor = int(bootstrap[start])
        if successor >= 0:
            # There is no separately captured post-truncation state in this
            # cache format; an extra scalar value is not a fresh observation.
            if not start < successor < length:
                valid[start] = False
                continue
            stop = successor + 1  # include the bootstrap observation
        else:
            if not terminated or length - 1 >= start + n_steps:
                valid[start] = False
                continue
            stop = length - 1  # terminal reward known; no terminal-state bootstrap
        if missing[stop] != missing[start]:
            valid[start] = False
    return valid


def advantage_spans_seconds(
    episode: dict, valid: np.ndarray, bootstrap_index: np.ndarray, n_steps: int
) -> np.ndarray:
    """Physical elapsed times of the actual N-step/terminal targets, without padding."""
    times = np.asarray(episode["frame_times"], dtype=np.float64)
    result = []
    for start in np.flatnonzero(valid):
        successor = int(bootstrap_index[start])
        if successor < 0:
            if not episode["terminated"] or len(times) - 1 >= start + n_steps:
                raise ValueError("Valid advantage has neither a bootstrap nor a known terminal target")
            successor = len(times) - 1
        if not start <= successor < len(times):
            raise ValueError("Advantage successor is outside the captured episode")
        result.append(times[successor] - times[start])
    return np.asarray(result, dtype=np.float64)


def label_frame_advantages_for_diagnostics(
    manifest_path: str,
    cache: str,
    value: str,
    output: str,
    *,
    n_steps: int = 10,
    positive_quantile: float = 0.3,
    min_rollouts: int = 20,
) -> dict:
    from .data import compute_n_step_advantages

    if n_steps < 1 or not 0 < positive_quantile < 1:
        raise ValueError("Lookahead must be positive and positive quantile must be in (0,1)")
    manifest, manifest_file = read_manifest(manifest_path, policy=True, min_rollouts=min_rollouts)
    directory, metadata = load_cache(cache)
    if metadata["manifest_sha256"] != file_hash(manifest_file):
        raise ValueError("Advantage manifest and feature cache do not match")
    model, value_report = load_legacy_value_for_diagnostics(value)
    if value_report["cache_sha256"] != file_hash(directory / "cache.json"):
        raise ValueError("Value model was trained against a different feature cache")
    results, training_values = [], []
    for episode in metadata["episodes"]:
        with np.load(directory / episode["file"], allow_pickle=False) as data:
            features = torch.from_numpy(data["features"].astype(np.float32))
            with torch.inference_mode():
                values = torch.cat([model.returns(batch) for batch in features.split(256)]).numpy()
            if episode["terminated"]:
                values = np.r_[values, 0.0]
            advantages = compute_n_step_advantages(
                data["rewards"],
                data["discounts"],
                values,
                n_steps=n_steps,
                terminated=episode["terminated"],
                truncated=episode["truncated"],
                segment_ids=episode["segment_ids"],
            )
            bootstrap = np.asarray(advantages["bootstrap_index"], dtype=np.int64)
            valid = fresh_advantage_mask(
                np.asarray(advantages["valid"], dtype=bool),
                bootstrap,
                data["valid"],
                n_steps=n_steps,
                terminated=episode["terminated"],
            )
            eligible = np.zeros(episode["frames"], dtype=bool)
            eligible[episode.get("policy_frame_indices", episode["valid_frame_indices"])] = True
            valid &= eligible
            scores = np.asarray(advantages["advantages"], dtype=np.float32)
            results.append((episode, scores, valid, values, bootstrap))
            if episode["split"] == "train":
                training_values.extend(scores[valid].tolist())
    if len(training_values) < 2 or not np.isfinite(training_values).all() or np.ptp(training_values) <= 1e-8:
        raise ValueError("Advantages are empty, non-finite or constant; no useful RL ranking can be formed")
    threshold = float(np.quantile(training_values, 1 - positive_quantile))
    target = stage_directory(output)
    episodes, positive_total, valid_total = [], 0, 0
    for episode, scores, valid, values, bootstrap in results:
        positive = valid & (scores >= threshold)
        filename = episode_file(episode)
        np.savez_compressed(
            target / filename,
            advantages=scores,
            valid=valid,
            positive=positive,
            values=values,
            bootstrap_index=bootstrap,
        )
        episodes.append(
            {
                **episode,
                "file": filename,
                "positive_frames": int(positive.sum()),
                "valid_frames": int(valid.sum()),
            }
        )
        if episode["split"] == "train":
            positive_total += int(positive.sum())
            valid_total += int(valid.sum())
    if not 0 < positive_total < valid_total:
        raise ValueError("Training needs both positive and unconditional advantage examples")
    report = {
        "schema_version": 1,
        "manifest": str(manifest_file),
        "manifest_sha256": file_hash(manifest_file),
        "base_checkpoint": manifest["base_checkpoint"],
        "base_sha256": metadata["base_sha256"],
        "cache": str(directory),
        "value": str(Path(value).resolve()),
        "value_sha256": file_hash(Path(value) / "value.pt"),
        "n_steps": n_steps,
        "positive_quantile": positive_quantile,
        "threshold": threshold,
        "freshness_contract": "real_fresh_start_intermediate_and_bootstrap_states_known_terminal_reward_no_bootstrap",
        "train_positive_frames": positive_total,
        "train_valid_frames": valid_total,
        "episodes": episodes,
    }
    write_json(target / "advantages.json", report)
    return report


def action_mask(episode: dict, frame: int, horizon: int, sample: dict) -> Tensor:
    """Never supervise padded actions, uncommanded waits or a different source segment."""
    target_indices = frame + np.arange(horizon)
    in_episode = target_indices < episode["frames"]
    bounded = np.minimum(target_indices, episode["frames"] - 1)
    executable = np.zeros(episode["frames"], dtype=bool)
    executable[episode.get("policy_frame_indices", episode["valid_frame_indices"])] = True
    segments = np.asarray(episode["segment_ids"])
    valid = in_episode & executable[bounded] & (segments[bounded] == segments[frame])
    if "action_is_pad" in sample:
        padded = torch.as_tensor(sample["action_is_pad"]).cpu().numpy().astype(bool)
        if padded.shape != (horizon,):
            raise ValueError("LeRobot action padding mask does not match the PI05 action horizon")
        valid &= ~padded
    return torch.from_numpy(valid)


def _distribution(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {"count": 0, "mean": None, "quantiles": {}}
    if not np.isfinite(values).all():
        raise ValueError("Diagnostic values must be finite")
    return {
        "count": len(values),
        "mean": float(values.mean()),
        "quantiles": {
            name: float(value)
            for name, value in zip(
                ("min", "p10", "p25", "p50", "p75", "p90", "max"),
                np.quantile(values, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]),
                strict=True,
            )
        },
    }


def training_diagnostics(
    manifest: str | Path,
    cache: str | Path,
    value: str | Path,
    labels: str | Path,
    output: str | Path,
) -> dict:
    """Audit value quality and positive-advantage coverage before an actor update.

    Value errors use *actual return units*, not normalized value-head losses.
    One global training-only return mean is the baseline for all held-out groups.
    Predictions are the exact saved value predictions used for the labels, tied
    to the value checkpoint hash; no GPU or robot is opened by this audit.
    """
    from .data import load_manifest

    manifest_path, labels_path = Path(manifest).resolve(), Path(labels).resolve()
    manifest_data = load_manifest(manifest_path, require_policy_data=True)
    cache_path, cache_data = load_cache(cache)
    value_path = Path(value).resolve()
    annotation = json.loads((labels_path / "advantages.json").read_text())
    value_report = json.loads((value_path / "value_report.json").read_text())
    digest = file_hash(manifest_path)
    if cache_data["manifest_sha256"] != digest or annotation["manifest_sha256"] != digest:
        raise ValueError("Diagnostics require one unchanged manifest for features and labels")
    if value_report["cache_sha256"] != file_hash(cache_path / "cache.json"):
        raise ValueError("Diagnostic value model was trained against another cache")
    if annotation["value_sha256"] != file_hash(value_path / "value.pt"):
        raise ValueError("Advantage labels were generated by a different value model")
    episodes = {episode["episode_id"]: episode for episode in manifest_data["episodes"]}
    cached = {episode["episode_id"]: episode for episode in cache_data["episodes"]}
    annotated = {episode["episode_id"]: episode for episode in annotation["episodes"]}
    if set(episodes) != set(cached) or set(episodes) != set(annotated):
        raise ValueError("Diagnostics cannot mix different episode sets")
    groups: dict[tuple[str, str, str], dict[str, Any]] = {}
    training_targets = []
    for identity, episode in episodes.items():
        for metadata in (cached[identity], annotated[identity]):
            if any(
                metadata[key] != episode[key]
                for key in (
                    "source",
                    "outcome",
                    "split",
                    "frames",
                    "dataset_root",
                    "episode_index",
                )
            ):
                raise ValueError("Episode grouping differs from the audited manifest")
        key = episode["source"], episode["outcome"], episode["split"]
        group = groups.setdefault(
            key,
            {
                "episodes": 0,
                "targets": [],
                "predictions": [],
                "advantages": [],
                "spans": [],
                "positive_frames": 0,
                "valid_advantage_frames": 0,
            },
        )
        group["episodes"] += 1
        with (
            np.load(cache_path / cached[identity]["file"], allow_pickle=False) as data,
            np.load(labels_path / annotated[identity]["file"], allow_pickle=False) as labeled,
        ):
            length = episode["frames"]
            real = np.asarray(data["valid"], dtype=bool)
            targets = np.asarray(data["returns"], dtype=np.float64)
            prediction = np.asarray(labeled["values"], dtype=np.float64)[:length]
            valid = np.asarray(labeled["valid"], dtype=bool)
            positive = np.asarray(labeled["positive"], dtype=bool)
            scores = np.asarray(labeled["advantages"], dtype=np.float64)
            if any(
                array.shape != (length,) for array in (real, targets, prediction, valid, positive, scores)
            ):
                raise ValueError("Diagnostic frame arrays do not match episode metadata")
            if np.any(positive & ~valid):
                raise ValueError("Invalid advantage frames cannot have a positive condition")
            if "bootstrap_index" not in labeled.files:
                raise ValueError("Labels lack fresh-bootstrap audit indices; recompute advantages")
            successor = np.asarray(labeled["bootstrap_index"], dtype=np.int64)
            fresh_valid = fresh_advantage_mask(
                valid,
                successor,
                real,
                n_steps=annotation["n_steps"],
                terminated=episode["terminated"],
            )
            if np.any(valid & ~fresh_valid):
                raise ValueError("Labels bootstrap through invalid/stale observations; recompute advantages")
            if not np.isfinite(targets[real]).all() or not np.isfinite(prediction[real]).all():
                raise ValueError("Value diagnostics contain non-finite real observations")
            group["targets"].append(targets[real])
            group["predictions"].append(prediction[real])
            group["advantages"].append(scores[valid])
            group["spans"].append(advantage_spans_seconds(episode, valid, successor, annotation["n_steps"]))
            group["positive_frames"] += int(positive.sum())
            group["valid_advantage_frames"] += int(valid.sum())
            if episode["split"] == "train":
                training_targets.append(targets[real])
    if not training_targets or not sum(len(part) for part in training_targets):
        raise ValueError("No valid training returns for the diagnostic baseline")
    baseline = float(np.concatenate(training_targets).mean())
    report = {
        "schema_version": 1,
        "manifest": str(manifest_path),
        "manifest_sha256": digest,
        "cache": str(cache_path),
        "value": str(value_path),
        "labels": str(labels_path),
        "n_steps": annotation["n_steps"],
        "n_step_unit": "captured_frames",
        "span_unit": "physical_seconds",
        "value_mse_unit": "return_units_squared",
        "train_mean_return_baseline": baseline,
        "groups": [],
        "violations": [],
        "limitation": "Offline value/advantage diagnostics; autonomous robot success is not measured",
    }
    for (source, outcome, split), group in sorted(groups.items()):
        targets = np.concatenate(group["targets"])
        prediction = np.concatenate(group["predictions"])
        advantages = np.concatenate(group["advantages"])
        spans = np.concatenate(group["spans"])
        value_mse = float(np.mean((prediction - targets) ** 2)) if len(targets) else None
        baseline_mse = float(np.mean((baseline - targets) ** 2)) if len(targets) else None
        report["groups"].append(
            {
                "source": source,
                "outcome": outcome,
                "split": split,
                "episodes": group["episodes"],
                "value": {
                    "frames": len(targets),
                    "mse": value_mse,
                    "train_mean_baseline_mse": baseline_mse,
                    "prediction_mean": float(prediction.mean()) if len(prediction) else None,
                    "target_mean": float(targets.mean()) if len(targets) else None,
                },
                "advantage": {
                    "valid_frames": group["valid_advantage_frames"],
                    "positive_frames": group["positive_frames"],
                    "positive_fraction": group["positive_frames"] / max(1, group["valid_advantage_frames"]),
                    "distribution": _distribution(advantages),
                    "n_step_seconds": _distribution(spans),
                },
            }
        )
        if (source, outcome, split) == ("rollout", "success", "train") and not group["positive_frames"]:
            report["violations"].append("Training successful rollouts have no positive-advantage frames")
    success_groups = [
        group
        for group in report["groups"]
        if (group["source"], group["outcome"], group["split"]) == ("rollout", "success", "train")
    ]
    if not success_groups:
        report["violations"].append("No successful training rollout group is present")
    report["status"] = "blocked" if report["violations"] else "passed"
    destination = Path(output).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite training diagnostics: {destination}")
    write_json(destination, report)
    if report["violations"]:
        raise ValueError("Actor training diagnostics blocked: " + "; ".join(report["violations"]))
    return report


def export_policy(
    policy: Any,
    preprocessor: Any,
    postprocessor: Any,
    destination: Path,
    metadata: dict,
    *,
    metadata_filename: str = "recap_policy.json",
) -> None:
    if metadata_filename not in ("recap_policy.json", "offline_pilot.json"):
        raise ValueError("Unsupported offline policy metadata filename")
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.mkdir(parents=True, exist_ok=False)
    policy.save_pretrained(temporary)
    preprocessor.save_pretrained(temporary, config_filename="policy_preprocessor.json")
    postprocessor.save_pretrained(temporary, config_filename="policy_postprocessor.json")
    write_json(temporary / metadata_filename, metadata)
    for name in ("model.safetensors", "config.json", "policy_preprocessor.json", "policy_postprocessor.json"):
        if not (temporary / name).is_file():
            raise RuntimeError(f"Export is incomplete: {name}")
    temporary.replace(destination)


def train_policy(manifest_path: str, labels: str, output: str, **kwargs) -> dict:
    """Only the corrected raw-macro/reference-anchored trainer may update policies.

    Legacy per-frame labels remain readable for diagnosis, never for another actor update.
    """
    from .robust_actor import train_policy as train_corrected_policy

    return train_corrected_policy(manifest_path, labels, output, **kwargs)


def train_value(cache: str, output: str, config=None, **kwargs) -> dict:
    """Default value stage uses episode-OoF predictions and mandatory quality checks."""
    from .robust_value_pipeline import train_value as train_corrected_value

    return train_corrected_value(cache, output, config=config, **kwargs)


def label_advantages(manifest_path: str, cache: str, value: str, output: str, **kwargs) -> dict:
    """Default actor labels describe complete, verified raw action macros."""
    from .robust_labels import label_advantages as label_corrected_macros

    return label_corrected_macros(manifest_path, cache, value, output, **kwargs)
