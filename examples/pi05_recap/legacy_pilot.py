"""Explicit approximate legacy pilot, separate from value-conditioned RL admission.

This fits terminal-success-filtered raw proposals with a frozen SFT reference.
It does not estimate an advantage, add an advantage prompt, or deploy a policy.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import urllib.request
from pathlib import Path
from typing import Any

from .pipeline import file_hash
from .robust_actor import _train_admitted_policy


def train_legacy_pilot(
    manifest_path: str,
    labels: str,
    output: str,
    *,
    allow_approximate_pilot: bool = False,
    **training_options: Any,
) -> dict:
    """Revalidate original evidence before allowing the opt-in approximate learner."""
    if allow_approximate_pilot is not True:
        raise ValueError("Legacy pilot requires explicit allow_approximate_pilot=True")
    from .legacy_alignment import load_legacy_alignment

    manifest, annotation = load_legacy_alignment(manifest_path, labels, allow_approximate_pilot=True)
    if annotation.get("selection_method") != "terminal_success_filter":
        raise ValueError("Legacy pilot requires outcome filtering, not unverified value advantages")
    if "condition_positive" in training_options or "positive_dropout" in training_options:
        raise ValueError("Legacy outcome pilot always uses the original task without advantage conditioning")
    annotation = {**annotation, "artifact_sha256": file_hash(Path(labels))}
    return _train_admitted_policy(
        manifest,
        annotation,
        manifest_path,
        labels,
        output,
        condition_positive=False,
        positive_dropout=0,
        **training_options,
    )


def production_idle(url: str) -> None:
    """Read-only concurrency check; never sends any robot or service mutation."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url.rstrip("/") + "/api/inference", timeout=2) as response:
        state = json.load(response)
    if (state.get("job") or {}).get("active"):
        raise RuntimeError("Production has an active robot job; offline GPU worker must stop")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--allow-approximate-pilot", action="store_true", required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-7)
    parser.add_argument("--demo-fraction", type=float, default=0.75)
    parser.add_argument("--anchor-weight", type=float, default=2.0)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-samples", type=int, default=32)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--production-url", help="Abort this worker if the existing UI starts a robot job")
    parser.add_argument("--cuda-memory-cap-gib", type=float, default=24)
    options = vars(parser.parse_args())
    production_url = options.pop("production_url")
    memory_cap = options.pop("cuda_memory_cap_gib")
    options["manifest_path"] = options.pop("manifest")
    if Path(options["output"]).exists():
        raise FileExistsError("Refusing to replace a previous experiment")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    stop = threading.Event()
    if production_url:
        production_idle(production_url)

        def monitor() -> None:
            while not stop.wait(0.5):
                try:
                    production_idle(production_url)
                except Exception as error:
                    print(f"Offline pilot aborted for production: {error}", flush=True)
                    # Only the dedicated offline process exits. Production is never changed.
                    os._exit(26)

        threading.Thread(target=monitor, daemon=True).start()
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    if options["device"].startswith("cuda"):
        device = torch.device(options["device"])
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        total = torch.cuda.get_device_properties(device_index).total_memory
        fraction = memory_cap * 1024**3 / total
        if not 0 < fraction <= 1:
            raise ValueError("Invalid CUDA allocator cap")
        torch.cuda.set_per_process_memory_fraction(fraction, device_index)
    try:
        print(json.dumps(train_legacy_pilot(**options)), flush=True)
    finally:
        stop.set()


if __name__ == "__main__":
    main()
