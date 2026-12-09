"""Track two arm features through the EP81 head video for the head camera calibration.

The elbow cap carries a three-lobe light mark on a dark cap; it is followed frame by frame from two
seed frames. The wrist connector shows a ring of small white sockets on a dark housing; it is
detected independently in every frame. The tracks are written as JSON for ``calibrate_head_camera.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VIDEO = ROOT / "outputs/pi05_rtc_101_20261031/dataset/videos/observation.images.head/chunk-000/file-081.mp4"
CALIBRATION_DIR = Path(__file__).resolve().parent / "calibration"
# Frame index -> pixel of the cap mark, read by hand from two EP81 frames.
CAP_SEEDS = {100: (1126, 205), 50: (1230, 283)}


def read_frames(video: Path = VIDEO) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames


def cap_lobes(gray: np.ndarray, centre: np.ndarray, radius: int = 48) -> list[dict]:
    """Light blobs inside a dark cap near ``centre``: pixel lists, area, surrounding darkness, distance."""
    x0, y0 = int(max(centre[0] - radius, 0)), int(max(centre[1] - radius, 0))
    x1, y1 = int(min(centre[0] + radius, gray.shape[1])), int(min(centre[1] + radius, gray.shape[0]))
    window = gray[y0:y1, x0:x1]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(((window >= 95) & (window <= 205)).astype(np.uint8), connectivity=8)
    found = []
    kernel = np.ones((3, 3), np.uint8)
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if not 20 <= area <= 2500:
            continue
        component = (labels == index).astype(np.uint8)
        near = cv2.dilate(component, kernel, iterations=2)
        far = cv2.dilate(component, kernel, iterations=7).astype(bool)
        ring = far & ~near.astype(bool)
        if ring.sum() < 50:
            continue
        ys, xs = np.nonzero(component)
        points = np.c_[xs + x0, ys + y0].astype(float)
        found.append(
            {
                "pts": points,
                "area": area,
                "dark": float((window[ring] < 80).mean()),
                "dist": float(np.linalg.norm(points.mean(0) - np.asarray(centre))),
            }
        )
    return found


def track_cap(frames: list[np.ndarray]) -> dict[int, dict]:
    """Follow the cap mark forwards and backwards from each seed; the union centroid is the mark."""
    track: dict[int, dict] = {}
    for start in sorted(CAP_SEEDS):
        for step in (1, -1):
            position = np.array(CAP_SEEDS[start], dtype=float)
            index = start
            while 0 <= index < len(frames):
                gray = cv2.cvtColor(frames[index], cv2.COLOR_BGR2GRAY)
                lobes = [lobe for lobe in cap_lobes(gray, position) if lobe["dark"] > 0.8 and lobe["dist"] < 42]
                if not lobes:
                    break
                points = np.concatenate([lobe["pts"] for lobe in lobes])
                centre = points.mean(0)
                if np.linalg.norm(centre - position) > 45:
                    break
                track.setdefault(index, {"uv": [float(centre[0]), float(centre[1])], "lobes": len(lobes)})
                position = centre
                index += step
    return dict(sorted(track.items()))


def connector_sockets(gray: np.ndarray) -> np.ndarray:
    """Centroids of small bright blobs that sit on a dark housing."""
    count, labels, stats, centroids = cv2.connectedComponentsWithStats((gray > 85).astype(np.uint8), connectivity=8)
    kernel = np.ones((3, 3), np.uint8)
    found = []
    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]
        if not 6 <= area <= 150 or max(stats[index, cv2.CC_STAT_WIDTH], stats[index, cv2.CC_STAT_HEIGHT]) > 20:
            continue
        component = (labels == index).astype(np.uint8)
        near = cv2.dilate(component, kernel, iterations=2).astype(bool)
        far = cv2.dilate(component, kernel, iterations=7).astype(bool)
        ring = far & ~near
        if ring.sum() >= 30 and gray[ring].mean() < 70:
            found.append(centroids[index])
    return np.array(found)


def circle_fit(points: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Algebraic circle through a socket ring: centre, radius and radial residuals."""
    system = np.c_[2 * points[:, 0], 2 * points[:, 1], np.ones(len(points))]
    solution, *_ = np.linalg.lstsq(system, (points**2).sum(1), rcond=None)
    centre = solution[:2]
    radius = float(np.sqrt(max(solution[2] + centre @ centre, 0.0)))
    return centre, radius, np.abs(np.linalg.norm(points - centre, axis=1) - radius)


def detect_connector(gray: np.ndarray) -> dict | None:
    """The socket ring: a circle fit when at least five sockets form a ring, else their median."""
    candidates = connector_sockets(gray)
    if len(candidates) < 4:
        return None
    best = None
    for index in range(len(candidates)):
        group = candidates[np.linalg.norm(candidates - candidates[index], axis=1) < 30]
        if 4 <= len(group) <= 12 and (best is None or len(group) > best[0]):
            best = (len(group), group, np.median(group, axis=0))
    if best is None:
        return None
    count, group, median = best
    if count >= 5:
        centre, radius, residual = circle_fit(group)
        if 7 <= radius <= 24 and np.median(residual) < 3.5 and np.linalg.norm(centre - median) < 12:
            return {"uv": [float(centre[0]), float(centre[1])], "n": int(count), "r": float(radius)}
    return {"uv": [float(median[0]), float(median[1])], "n": int(count), "r": 0.0}


def track_connector(frames: list[np.ndarray], max_row: int = 540) -> dict[int, dict]:
    """Detect the connector in every frame, ignoring detections on the arm's lower links."""
    track = {}
    for index, frame in enumerate(frames):
        detection = detect_connector(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if detection and detection["uv"][1] < max_row:
            track[index] = detection
    return track


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=VIDEO)
    parser.add_argument("--output-dir", type=Path, default=CALIBRATION_DIR)
    args = parser.parse_args()
    frames = read_frames(args.video)
    cap = track_cap(frames)
    connector = track_connector(frames)
    (args.output_dir / "star_track.json").write_text(json.dumps({str(k): v for k, v in cap.items()}))
    (args.output_dir / "connector_track.json").write_text(json.dumps({str(k): v for k, v in connector.items()}))
    print("frames", len(frames), "| cap mark in", len(cap), "frames | connector in", len(connector), "frames,",
          sum(1 for v in connector.values() if v["r"] > 0), "circle fits")


if __name__ == "__main__":
    main()
