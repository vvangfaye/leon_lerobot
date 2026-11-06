"""Offline CLI. None of these commands opens robot hardware."""

from __future__ import annotations

import argparse
import json
import os


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Native PI05 RECAP-style offline RL (no hardware commands)")
    commands = result.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Audit demonstrations and labeled robot experience")
    prepare.add_argument("--demo-root", required=True)
    prepare.add_argument("--split-plan", required=True)
    prepare.add_argument(
        "--rollouts", action="append", default=[], help="Rollout dataset root; repeat for multiple roots"
    )
    prepare.add_argument("--checkpoint", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--allow-value-pretrain", action="store_true")
    prepare.add_argument(
        "--skip-invalid-rollouts",
        action="store_true",
        help="Explicitly exclude invalid episodes and record every rejection in the manifest",
    )
    prepare.add_argument("--validation-fraction", type=float, default=0.2)
    prepare.add_argument("--split-seed", type=int, default=42)
    features = commands.add_parser(
        "cache-features", help="Cache frozen PI05 camera/state features and return targets"
    )
    features.add_argument("--manifest", required=True)
    features.add_argument("--output", required=True)
    features.add_argument("--device", default="cuda")
    features.add_argument("--batch-size", type=int, default=4)
    features.add_argument("--failure-penalty", type=float, default=120.0)
    features.add_argument("--time-cost-per-second", type=float, default=1.0)
    features.add_argument("--gamma-per-second", type=float, default=1.0)
    value = commands.add_parser(
        "train-value", help="Fit episode-cross-fitted value ensemble and enforce subgroup quality"
    )
    value.add_argument("--cache", required=True)
    value.add_argument("--output", required=True)
    value.add_argument("--folds", type=int, default=3)
    value.add_argument("--projection-dim", type=int, default=64)
    value.add_argument("--ridge-l2", type=float, default=0.3)
    value.add_argument("--ensemble-members", type=int, default=3)
    value.add_argument("--max-frames-per-episode", type=int, default=64)
    value.add_argument("--seed", type=int, default=42)
    audit = commands.add_parser(
        "audit-chunks", help="Audit exact policy inputs and executed raw action chunks"
    )
    audit.add_argument("--manifest", required=True)
    audit.add_argument("--output", required=True)
    audit.add_argument(
        "--allow-legacy-timestamp-estimate",
        action="store_true",
        help="Audit only; estimated inputs never become actor targets",
    )
    labels = commands.add_parser(
        "label-advantages", help="Label complete raw macros with episode-OoF Monte Carlo advantages"
    )
    labels.add_argument("--manifest", required=True)
    labels.add_argument("--cache", required=True)
    labels.add_argument("--value", required=True)
    labels.add_argument("--output", required=True)
    labels.add_argument("--min-rollouts", type=int, default=20)
    actor = commands.add_parser("train-policy", help="Update PI05 action expert from exact selected weights")
    actor.add_argument("--manifest", required=True)
    actor.add_argument("--labels", required=True)
    actor.add_argument("--output", required=True)
    actor.add_argument("--steps", type=int, default=200, help="Optimizer updates, not microbatch steps")
    actor.add_argument("--batch-size", type=int, default=1)
    actor.add_argument("--grad-accumulation", type=int, default=4)
    actor.add_argument("--learning-rate", type=float, default=2e-7)
    actor.add_argument("--demo-fraction", type=float, default=0.75)
    actor.add_argument("--anchor-weight", type=float, default=1.0)
    actor.add_argument("--positive-dropout", type=float, default=0.1)
    actor.add_argument("--eval-every", type=int, default=50)
    actor.add_argument("--eval-samples", type=int, default=64)
    actor.add_argument("--save-every", type=int, default=100)
    actor.add_argument("--min-rollouts", type=int, default=20)
    actor.add_argument("--seed", type=int, default=42)
    actor.add_argument("--device", default="cuda")
    return result


def main() -> None:
    args = vars(parser().parse_args())
    command = args.pop("command")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from .pipeline import cache_features, train_policy
    from .robust_labels import audit_action_chunks, label_advantages
    from .robust_value_pipeline import train_value
    from .value_quality import ValueQualityConfig

    try:
        if command == "prepare":
            from .data import prepare_manifest

            args["rollout_roots"] = args.pop("rollouts")
            report = prepare_manifest(**args)
            print(
                json.dumps(
                    {"phase": report["phase"], "episodes": len(report["episodes"]), "output": args["output"]}
                )
            )
        elif command == "cache-features":
            args["manifest_path"] = args.pop("manifest")
            report = cache_features(**args)
            print(json.dumps({"cached_episodes": len(report["episodes"]), "output": args["output"]}))
        elif command == "train-value":
            configuration = ValueQualityConfig(
                **{
                    key: args.pop(key)
                    for key in (
                        "folds",
                        "projection_dim",
                        "ridge_l2",
                        "ensemble_members",
                        "max_frames_per_episode",
                        "seed",
                    )
                }
            )
            train_value(**args, config=configuration)
        elif command == "audit-chunks":
            args["manifest_path"] = args.pop("manifest")
            print(json.dumps(audit_action_chunks(**args), indent=2))
        elif command == "label-advantages":
            args["manifest_path"] = args.pop("manifest")
            report = label_advantages(**args)
            print(json.dumps({key: value for key, value in report.items() if key != "episodes"}, indent=2))
        else:
            args["manifest_path"] = args.pop("manifest")
            print(json.dumps(train_policy(**args), indent=2))
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as error:
        raise SystemExit(f"RECAP stage stopped: {error}") from error


if __name__ == "__main__":
    main()
