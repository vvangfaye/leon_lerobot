"""Lazy bridge to the repository's isolated native-model adapters."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType

NATIVE_MODELS = ("xiaomi", "g05", "cosmos")


def deployment_module() -> ModuleType:
    # These examples are launched directly, not installed as Python packages.
    directory = str(Path(__file__).resolve().parents[2] / "model_comparison")
    if directory not in sys.path:
        sys.path.insert(0, directory)
    return importlib.import_module("comparison.deployment")


def validate_native(path: Path, raw: dict) -> dict:
    return deployment_module().validate_deployment(path, raw)


def native_policy(path: str) -> object:
    return deployment_module().NativePolicyProcess(path)
