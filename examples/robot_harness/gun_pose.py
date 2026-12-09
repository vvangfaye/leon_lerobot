"""Measure a gun's handle in a head frame and convert it to the right arm base frame.

Two points are annotated by hand: the free end of the handle and the far end of the visible handle
(``p_free``, ``p_junction``). The silhouette centre line between them is fitted across the handle,
and both ends are intersected with horizontal planes in the base frame: the free end lies one handle
radius above the table, the silhouette line on the plane where the centre of the visible silhouette
sits. The gun frame has its origin on the handle axis ``ORIGIN_FROM_FREE`` from the free end and its
+x axis pointing at the free end.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from head_camera import CALIBRATION, load
from live_registration import LIVE_FRAME, REFERENCE, ep81_to_live, live_to_ep81, load_homography

CALIBRATION_DIR = Path(__file__).resolve().parent / "calibration"
GUN_POSES = CALIBRATION_DIR / "gun_poses.json"
TABLE_Z = -0.003  # tabletop in the base frame, as in the MuJoCo SceneLayout
RADIUS = 0.0225  # handle radius at the free end, measured in the head frames
VIEW_ELEVATION_DEG = 51.0  # camera elevation at the gun in the EP81 frames
# Height of the silhouette's centre line above the table: the camera sees the near flank and the top.
SILHOUETTE_H = RADIUS * (1.0 + math.sin(math.radians(VIEW_ELEVATION_DEG)))
ORIGIN_FROM_FREE = 0.093  # gun frame origin from the handle's free end
# Hand annotations of the EP81 reference frame (1280x720) and of the live frame of 2026-12-08 (640x480).
EP81_FREE, EP81_JUNCTION = (872.5, 160.0), (920.0, 87.5)
LIVE_FREE, LIVE_JUNCTION = (505.0, 192.0), (476.0, 135.0)


def refine_axis(
    gray: np.ndarray, p_free: np.ndarray, p_junction: np.ndarray, thr: int = 175, half: int = 26
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit the handle's silhouette centre line between two annotated points.

    Returns the centroid of the section midpoints, the unit direction from the free end towards the
    junction, and the midpoints themselves.
    """
    p0, p1 = np.asarray(p_free, dtype=float), np.asarray(p_junction, dtype=float)
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    n = np.array([-d[1], d[0]])
    mids = []
    for t in np.linspace(0.3, 0.85, 8):
        c = p0 + t * (p1 - p0)
        s = np.arange(-half, half + 1, 0.5)
        pts = c[None, :] + s[:, None] * n[None, :]
        inside = (pts[:, 0] >= 0) & (pts[:, 0] < gray.shape[1] - 1) & (pts[:, 1] >= 0) & (pts[:, 1] < gray.shape[0] - 1)
        sampled = cv2.remap(
            gray,
            pts[:, 0].astype(np.float32).reshape(-1, 1),
            pts[:, 1].astype(np.float32).reshape(-1, 1),
            cv2.INTER_LINEAR,
        ).ravel()
        dark = sampled < thr
        best, start = None, None
        for i, v in enumerate(np.r_[dark, False]):
            if v and start is None:
                start = i
            if not v and start is not None:
                if best is None or i - start > best[1] - best[0]:
                    best = (start, i)
                start = None
        if best is None:
            continue
        a, b = best
        if s[a] > -6 or s[b - 1] < 6:
            continue  # the section runs into the handle's edge, so it is not a clean silhouette
        mids.append(c + 0.5 * (s[a] + s[b - 1]) * n)
    if len(mids) < 2:
        raise ValueError("the handle silhouette is not visible between the annotated points")
    mids = np.array(mids)
    c = mids.mean(0)
    _, _, vt = np.linalg.svd(mids - c)
    d2 = vt[0] if vt[0] @ d > 0 else -vt[0]
    return c, d2, mids


def measure(
    gray: np.ndarray,
    p_free: tuple[float, float],
    p_junction: tuple[float, float],
    *,
    camera=None,
    to_ep81=None,
    homography: np.ndarray | None = None,
) -> dict:
    """Measure the handle in an EP81 frame, or in a live frame when ``to_ep81`` maps its pixels."""
    c, d, mids = refine_axis(gray, np.asarray(p_free, float), np.asarray(p_junction, float))
    pts = np.array([p_free, c, c + d * 40.0], dtype=float)
    if to_ep81 is not None:
        pts = to_ep81(pts, homography)
    free, mid, far = pts
    camera = camera or load(CALIBRATION)
    p_free_3d = camera.pixel_to_plane(free[0], free[1], TABLE_Z + RADIUS)
    p_mid = camera.pixel_to_plane(mid[0], mid[1], TABLE_Z + SILHOUETTE_H)
    p_far = camera.pixel_to_plane(far[0], far[1], TABLE_Z + SILHOUETTE_H)
    axis = (p_far - p_mid) / np.linalg.norm(p_far - p_mid)  # free end -> body, along the silhouette line
    if axis @ (p_mid - p_free_3d) < 0:
        axis = -axis
    origin = p_free_3d + ORIGIN_FROM_FREE * axis
    yaw = math.degrees(math.atan2(-axis[1], -axis[0]))  # +x of the gun points at the free end
    return {
        "free_end": p_free_3d[:2].tolist(),
        "axis_to_body": axis[:2].tolist(),
        "origin": origin[:2].tolist(),
        "yaw_deg": float(yaw),
        "silhouette_mid_px": c.tolist(),
        "axis_px": d.tolist(),
        "sections": mids.tolist(),
        "free_end_px": free.tolist(),
        "mid_px": mid.tolist(),
        "far_px": far.tolist(),
    }


def gun_frame(measurement: dict) -> tuple[float, float, float]:
    """The gun frame (x, y, yaw_deg) a planner takes from a measurement."""
    return float(measurement["origin"][0]), float(measurement["origin"][1]), float(measurement["yaw_deg"])


def load_gun_poses(path: Path = GUN_POSES) -> dict:
    return json.loads(Path(path).read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--live", type=Path, default=LIVE_FRAME)
    parser.add_argument("--live-free", nargs=2, type=float, default=LIVE_FREE, metavar=("U", "V"))
    parser.add_argument("--live-junction", nargs=2, type=float, default=LIVE_JUNCTION, metavar=("U", "V"))
    parser.add_argument("--output", type=Path, default=GUN_POSES)
    args = parser.parse_args()
    reference = cv2.imread(str(args.reference))
    live = cv2.imread(str(args.live))
    if reference is None or live is None:
        raise SystemExit("reference or live frame is missing")
    camera = load(CALIBRATION)
    ep81 = measure(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), EP81_FREE, EP81_JUNCTION, camera=camera)
    homography = load_homography()
    measured = measure(
        cv2.cvtColor(live, cv2.COLOR_BGR2GRAY), tuple(args.live_free), tuple(args.live_junction),
        camera=camera, to_ep81=live_to_ep81, homography=homography,
    )
    delta = np.array(measured["origin"]) - np.array(ep81["origin"])
    result = {"ep81": ep81, "live": measured, "delta_xy": delta.tolist(), "delta_yaw_deg": measured["yaw_deg"] - ep81["yaw_deg"]}
    args.output.write_text(json.dumps(result, indent=1))
    for name, m in (("EP81", ep81), ("live", measured)):
        print(name, {k: (np.round(v, 4).tolist() if isinstance(v, list) else round(v, 2)) for k, v in m.items() if k != "sections"})
    print("delta xy", delta.round(4).tolist(), "delta yaw", round(result["delta_yaw_deg"], 2))
    # The live annotation is in live pixels; show it on the live frame for a visual check.
    vis = live.copy()
    c, d = np.array(measured["silhouette_mid_px"]), np.array(measured["axis_px"])
    free_live, far_live = ep81_to_live(np.array([measured["free_end_px"], measured["far_px"]]), homography)
    cv2.line(vis, tuple(int(x) for x in free_live), tuple(int(x) for x in far_live), (0, 0, 255), 1)
    for p in ep81_to_live(np.array(measured["sections"]), homography):
        cv2.circle(vis, (int(p[0]), int(p[1])), 2, (0, 255, 0), -1)
    cv2.circle(vis, (int(args.live_free[0]), int(args.live_free[1])), 3, (255, 0, 255), -1)
    cv2.imwrite(str(args.output.with_suffix(".jpg")), vis[60:240, 380:580])


if __name__ == "__main__":
    main()
