"""Register the live 640x480 head frame to EP81 frame 0 (arm at the EP81 start pose).

The live mode is a 4:3 crop of the 16:9 field and the camera was re-tilted after EP81, so a live
pixel first becomes a 1280x720 pixel (``SCALE`` and ``CROP_X``) and is then mapped by a homography
fitted to SIFT matches plus the tray's top-face corners. Two models are fitted: a general homography
and a physical one (camera rotation, focal scale and principal point shift).

The homography is induced by the table plane. Use it for points on the table, such as the gun; a
gripper 5-20 cm above the table has parallax and must be checked in the wrist camera instead.

The front right tray corner of the 2026-12-08 calibration disagrees with the SIFT matches by 7 px
(EP81 pixels, about 7 mm), so the mapping is only good to a few millimetres near the tray.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from head_camera import CALIBRATION, load

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "outputs/robot_harness/code_policy/reference/body_head_0.jpg"
LIVE_FRAME = Path(__file__).resolve().parent / "calibration" / "live_head_20261208.jpg"
REGISTRATION = Path(__file__).resolve().parent / "calibration" / "live_registration.json"
# A live pixel (u, v) is the 1280x720 pixel (SCALE * u + CROP_X, SCALE * v).
SCALE, CROP_X = 1.5, 160.0
# Tray top-face corners, clockwise from the back left: live 640x480 and EP81 1280x720 pixels.
TRAY_LIVE = np.float32([[195, 70], [331, 74], [328, 210], [191, 210]])
TRAY_REF = np.float32([[468, 64], [678, 86], [659, 296], [448, 274]])


def correspondences(reference: np.ndarray, live: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SIFT matches between the reference frame and the upscaled live frame, plus the tray corners."""
    upscale = np.array([[SCALE, 0, CROP_X], [0, SCALE, 0.0]])
    live_up = cv2.warpAffine(live, upscale, (reference.shape[1], reference.shape[0]), flags=cv2.INTER_CUBIC)
    sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.015)
    key_ref, desc_ref = sift.detectAndCompute(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), None)
    key_live, desc_live = sift.detectAndCompute(cv2.cvtColor(live_up, cv2.COLOR_BGR2GRAY), None)
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_live, desc_ref, k=2)
    good = [a for a, b in matches if a.distance < 0.8 * b.distance]
    src = np.float32([key_live[m.queryIdx].pt for m in good])
    dst = np.float32([key_ref[m.trainIdx].pt for m in good])
    return np.r_[src, TRAY_LIVE * SCALE + [CROP_X, 0]], np.r_[dst, TRAY_REF]


def fit(src_all: np.ndarray, dst_all: np.ndarray, focal: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit the general and the physical model; return both matrices and a report."""
    # RANSAC draws from OpenCV's process-wide generator, so the fit would otherwise depend on
    # whatever ran before it. Seed it: the result then matches calibration/live_registration.json.
    cv2.setRNGSeed(0)
    homography, mask = cv2.findHomography(src_all, dst_all, cv2.RANSAC, 4.0)
    inliers = mask.ravel().astype(bool)
    src, dst = src_all[inliers], dst_all[inliers]
    centre = np.array([640.0, 360.0])
    intrinsic = np.array([[focal, 0, centre[0]], [0, focal, centre[1]], [0, 0, 1.0]])

    def physical(params: np.ndarray) -> np.ndarray:
        turn = cv2.Rodrigues(params[0:3])[0]
        scaled = np.array(
            [[focal * params[3], 0, centre[0] + params[4]], [0, focal * params[3], centre[1] + params[5]], [0, 0, 1.0]]
        )
        return intrinsic @ turn @ np.linalg.inv(scaled)

    def errors(matrix: np.ndarray) -> np.ndarray:
        mapped = cv2.perspectiveTransform(src.reshape(-1, 1, 2), matrix).reshape(-1, 2)
        return np.linalg.norm(mapped - dst, axis=1)

    def tray_errors(matrix: np.ndarray) -> list[float]:
        # The four annotated corners are the last rows of the correspondence set. They are scored
        # whether or not RANSAC kept them, so an annotation that disagrees with the matches shows.
        corners = src_all[-len(TRAY_LIVE):].reshape(-1, 1, 2)
        mapped = cv2.perspectiveTransform(corners, matrix).reshape(-1, 2)
        return np.linalg.norm(mapped - dst_all[-len(TRAY_LIVE):], axis=1).tolist()

    def residual(params: np.ndarray) -> np.ndarray:
        mapped = cv2.perspectiveTransform(src.reshape(-1, 1, 2), physical(params)).reshape(-1, 2)
        return (mapped - dst).ravel()

    solution = least_squares(residual, [0.0, 0.0, 0.06, 1.0, 0.0, 50.0], loss="soft_l1", f_scale=2.0)
    fitted = physical(solution.x)
    report = {
        "matches": int(len(src_all) - len(TRAY_LIVE)),
        "inliers": int(inliers.sum()),
        "homography": homography.tolist(),
        "homography_rms_px": float(np.sqrt((errors(homography) ** 2).mean())),
        "homography_tray_err_px": tray_errors(homography),
        "physical": fitted.tolist(),
        "physical_params": solution.x.tolist(),
        "physical_rms_px": float(np.sqrt((errors(fitted) ** 2).mean())),
        "physical_tray_err_px": tray_errors(fitted),
    }
    return homography, fitted, report


def live_to_ep81(points_live: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """EP81 pixels of live 640x480 pixels."""
    up = np.atleast_2d(np.asarray(points_live, dtype=float)) * SCALE + [CROP_X, 0.0]
    return cv2.perspectiveTransform(up.reshape(-1, 1, 2), homography).reshape(-1, 2)


def ep81_to_live(points_ep81: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """Live 640x480 pixels of EP81 pixels."""
    up = cv2.perspectiveTransform(
        np.atleast_2d(np.asarray(points_ep81, dtype=float)).reshape(-1, 1, 2), np.linalg.inv(homography)
    ).reshape(-1, 2)
    return (up - [CROP_X, 0.0]) / SCALE


def load_homography(path: Path = REGISTRATION) -> np.ndarray:
    """The fitted general homography (live 640x480 -> EP81 1280x720)."""
    return np.asarray(json.loads(Path(path).read_text())["homography"], dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--live", type=Path, default=LIVE_FRAME)
    parser.add_argument("--output", type=Path, default=REGISTRATION)
    args = parser.parse_args()
    reference = cv2.imread(str(args.reference))
    live = cv2.imread(str(args.live))
    if reference is None or live is None:
        raise SystemExit("reference or live frame is missing")
    src, dst = correspondences(reference, live)
    _, _, report = fit(src, dst, load(CALIBRATION).focal)
    args.output.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
