"""Pin a camera image from this deployment's training split, without changing weights."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
from comparison.dataset import Archive


def configure(deployment: Path, camera: str, episode: int | None, frame: int) -> dict:
    deployment = deployment.resolve(strict=True)
    config_path = deployment / "config.json"
    config = json.loads(config_path.read_text())
    manifest_path = Path(config["native_deployment"]["bundle"]) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if camera not in manifest["cameras"] or f"observation.images.{camera}" not in config["input_features"]:
        raise ValueError("Camera is not an input of this deployment")
    episode = manifest["train_episodes"][0] if episode is None else episode
    if episode not in manifest["train_episodes"]:
        raise ValueError("Choose a training episode, not a validation episode")
    archive = Archive(manifest["source"])
    record = archive.episode(episode)
    if not 0 <= frame < len(record.state):
        raise ValueError(f"Frame must be in [0, {len(record.state)})")
    video = record.videos[camera]
    capture = cv2.VideoCapture(str(video.path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, video.start_frame + frame)
        ok, bgr = capture.read()
        if not ok:
            raise ValueError("Cannot decode the requested training frame")
    finally:
        capture.release()
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Cannot encode the training frame")
    image_path = deployment / "static_inputs" / f"{camera}_train_ep{episode:03d}_frame{frame:06d}.png"
    image_path.parent.mkdir(exist_ok=True)
    payload = encoded.tobytes()
    if image_path.exists() and image_path.read_bytes() != payload:
        raise ValueError(f"Refusing to replace a different frame: {image_path}")
    image_path.write_bytes(payload)
    spec = {
        "image": str(image_path.relative_to(deployment)),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "source": {
            "kind": "training_dataset", "split": "train", "dataset": str(archive.root),
            "episode": episode, "frame": frame, "camera": camera,
            "video": str(video.path), "video_frame": video.start_frame + frame,
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        },
    }
    backup = deployment / "config.before_camera_fallback.json"
    if not backup.exists():
        backup.write_bytes(config_path.read_bytes())
    config.setdefault("camera_fallbacks", {})[camera] = spec
    temporary = config_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(config_path)
    return {"deployment": str(deployment), "camera": camera, **spec}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--camera", choices=("head", "left", "right"), default="left")
    parser.add_argument("--episode", type=int)
    parser.add_argument("--frame", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(configure(args.deployment, args.camera, args.episode, args.frame), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
