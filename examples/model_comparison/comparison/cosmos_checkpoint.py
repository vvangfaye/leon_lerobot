"""Bridge released flat PyTorch weights and Cosmos's native DCP trainer."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path

from filelock import FileLock

from .assets import sha256
from .dataset import read_json, write_json


def retain_model_checkpoint(state_dict: dict) -> None:
    """Keep a native model checkpoint while omitting optimizer/trainer payloads."""
    if "model" not in state_dict:
        raise ValueError("Model state is missing from checkpoint")
    for key in list(state_dict):
        if key != "model":
            del state_dict[key]


def prepare_pretrained_checkpoint(source: Path, cache: Path) -> Path:
    import torch
    import torch.distributed.checkpoint as dcp

    source = source.resolve()
    stat = source.stat()
    identity = {"path": str(source), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    key = hashlib.sha256(repr(identity).encode()).hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / key
    with FileLock(str(cache / f"{key}.lock"), timeout=600):
        if (target / "source.json").is_file():
            if read_json(target / "source.json")["identity"] != identity:
                raise ValueError("Prepared Cosmos checkpoint identity changed")
            return target
        temporary = Path(tempfile.mkdtemp(prefix=f"{key}-", dir=cache))
        try:
            original = torch.load(source, map_location="cpu", mmap=True, weights_only=False)
            state = {
                name: value
                for name, value in original.items()
                if name.startswith("net.")
                and not name.endswith("._extra_state")
                and isinstance(value, torch.Tensor)
            }
            if not state:
                raise ValueError("Expected released Cosmos net.* tensors")
            dcp.save(state, checkpoint_id=temporary / "model")
            write_json(
                temporary / "source.json",
                {
                    "identity": identity,
                    "sha256": sha256(source),
                    "tensor_count": len(state),
                    "parameter_values": sum(x.numel() for x in state.values()),
                    "omitted": "attention backend _extra_state serialization only",
                },
            )
            temporary.rename(target)
        except BaseException:
            shutil.rmtree(temporary)
            raise
    return target


def export_trained_checkpoint(job_path: Path, destination: Path) -> Path:
    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

    latest = (job_path / "checkpoints/latest_checkpoint.txt").read_text().strip()
    source = job_path / "checkpoints" / latest / "model"
    temporary = destination.with_suffix(".partial.pt")
    dcp_to_torch_save(source, temporary)
    temporary.replace(destination)
    return destination
