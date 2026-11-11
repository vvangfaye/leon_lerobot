"""Explicit, checkpoint-local still images for unavailable camera roles."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image


class CameraFallbacks:
    def __init__(self, directory: Path, config: dict, cameras: dict[str, str]) -> None:
        self.images: dict[str, np.ndarray] = {}
        self.sources: dict[str, dict] = {}
        if not isinstance(config, dict):
            raise ValueError("camera_fallbacks 必须按相机用途配置")
        for role, spec in config.items():
            if role not in cameras.values() or not isinstance(spec, dict):
                raise ValueError(f"固定图像用途不属于当前模型：{role}")
            source = spec.get("source", {})
            if (
                not isinstance(source, dict)
                or source.get("kind") != "training_dataset"
                or source.get("split") != "train"
                or not isinstance(source.get("dataset"), str)
                or not source["dataset"]
                or any(type(source.get(key)) is not int or source[key] < 0 for key in ("episode", "frame"))
            ):
                raise ValueError(f"{role} 固定图像缺少训练集来源、集数或帧号")
            image_path = spec.get("image")
            if not isinstance(image_path, str) or not image_path:
                raise ValueError(f"{role} 固定图像路径无效")
            path = (directory / image_path).resolve(strict=True)
            if not path.is_relative_to(directory.resolve()):
                raise ValueError("固定图像必须保存在当前 checkpoint 目录内")
            payload = path.read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            if digest != spec.get("sha256"):
                raise ValueError(f"{role} 固定图像 SHA256 不匹配，请重新导出")
            with Image.open(path) as image:
                rgb = np.array(image.convert("RGB"), dtype=np.uint8)
            if not rgb.size:
                raise ValueError(f"{role} 固定图像为空")
            rgb.setflags(write=False)
            key = next(key for key, value in cameras.items() if value == role)
            self.images[key] = rgb
            self.sources[key] = {
                "kind": "fixed_training_frame", "role": role, "path": str(path),
                "sha256": digest, "source": dict(source),
            }

    @property
    def roles(self) -> set[str]:
        return {source["role"] for source in self.sources.values()}

    def fill(self, images: dict[str, np.ndarray]) -> dict[str, dict]:
        """Fill only unassigned inputs; assigned live cameras keep their checks."""
        used = {}
        for key, rgb in self.images.items():
            if key not in images:
                images[key] = rgb
                used[key] = self.sources[key]
        return used
