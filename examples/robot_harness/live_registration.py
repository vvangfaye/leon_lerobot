"""Register the live 640x480 head frame to the EP81 1280x720 camera.

For tray metrology use register_tray or --tray-landmarks. Only surveyed stationary
table/mount landmarks determine the live camera pose. The four independently labelled
rim corners measure tray motion in the right arm base frame.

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
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from head_camera import CALIBRATION, HEIGHT, WIDTH, HeadCamera, load

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "outputs/robot_harness/code_policy/reference/body_head_0.jpg"
LIVE_FRAME = Path(__file__).resolve().parent / "calibration" / "live_head_20261208.jpg"
REGISTRATION = Path(__file__).resolve().parent / "calibration" / "live_registration.json"
# A live pixel (u, v) is the 1280x720 pixel (SCALE * u + CROP_X, SCALE * v).
SCALE, CROP_X = 1.5, 160.0
# Tray top-face corners, clockwise from the back left: live 640x480 and EP81 1280x720 pixels.
TRAY_LIVE = np.float32([[195, 70], [331, 74], [328, 210], [191, 210]])
TRAY_REF = np.float32([[468, 64], [678, 86], [659, 296], [448, 274]])
TRAY_TOP_Z_M = 0.058  # absolute base-frame Z at the physical rim


@dataclass(frozen=True)
class TrayOffset:
    """Reference -> live in base XY. Rotate about the reference rim centroid, then translate."""

    pivot_xy_m: tuple[float, float]
    dx_m: float
    dy_m: float
    dyaw_deg: float


@dataclass(frozen=True)
class TrayRegistration:
    reason: str
    camera_rms_px: float | None = None  # raw 640x480 live pixels, over all fixed pairs
    camera_turn_deg: float | None = None
    box_rms_mm: float | None = None  # Euclidean residual over all four corner pairs
    offset: TrayOffset | None = None  # populated only after both gates pass
    live_camera: HeadCamera | None = None  # native 640x480 pixels
    observation_id: str = ""
    calibration_sha256: str = ""

    @property
    def accepted(self) -> bool:
        return self.offset is not None


def _pixels(values: np.ndarray, size: tuple[int, int], name: str) -> np.ndarray:
    points = np.asarray(values, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()
            or (points < 0).any() or (points >= size).any()):
        raise ValueError(f"invalid {name} pixels")
    return points


def _plane_points(camera: HeadCamera, pixels: np.ndarray, heights: np.ndarray | float) -> np.ndarray:
    z = np.broadcast_to(heights, (len(pixels),))
    if not np.isfinite(z).all() or (z >= camera.position[2]).any():
        raise ValueError("invalid base-frame landmark height")
    points = np.array([camera.pixel_to_plane(*uv, h) for uv, h in zip(pixels, z, strict=True)])
    if not np.isfinite(points).all() or ((points - camera.position) @ camera.rotation[2] <= 0).any():
        raise ValueError("landmark plane is behind camera")
    return points


def register_tray(
    camera: HeadCamera, *, fixed_ref_px: np.ndarray, fixed_live_px: np.ndarray, fixed_z_m: np.ndarray | float,
    tray_ref_px: np.ndarray, tray_live_px: np.ndarray,
    max_camera_rms_px: float = 2.0, max_box_rms_mm: float = 2.0,
    observation_id: str | None = None,
) -> TrayRegistration:
    """Fit a fixed-intrinsics camera pose, then a tray SE(2). No image/file/device I/O.

    Supply corresponding surveyed *stationary* points and their base-frame heights.
    Both rim lists must start at the same physical corner and follow the same perimeter order.
    Intrinsics assume the calibrated pinhole and the existing SCALE/CROP_X acquisition mode.
    RMS measures fit consistency, conditional on these inputs and the reference calibration.
    """
    rms = turn = box_rms = None
    try:
        if observation_id is not None and (not isinstance(observation_id, str) or not observation_id.strip()):
            raise ValueError("invalid registration observation id")
        if not np.isfinite([max_camera_rms_px, max_box_rms_mm]).all() or min(max_camera_rms_px, max_box_rms_mm) <= 0:
            raise ValueError("invalid RMS gate")
        if not np.isfinite(camera.focal) or camera.focal <= 0 or camera.k1 != 0:
            raise ValueError("expected calibrated pinhole intrinsics")
        if (camera.rotation.shape != (3, 3) or camera.position.shape != (3,)
                or not np.isfinite(camera.position).all()
                or not np.allclose(camera.rotation @ camera.rotation.T, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(camera.rotation), 1.0)):
            raise ValueError("invalid reference camera extrinsics")
        ref = _pixels(fixed_ref_px, (WIDTH, HEIGHT), "fixed reference")
        live = _pixels(fixed_live_px, (640, 480), "fixed live")
        rim_ref = _pixels(tray_ref_px, (WIDTH, HEIGHT), "reference rim")
        rim_live = _pixels(tray_live_px, (640, 480), "live rim")
        if ref.shape != live.shape or len(ref) < 6:
            raise ValueError("need at least six paired fixed landmarks")
        areas = []
        for points, corners, scale in ((ref, rim_ref, SCALE), (live, rim_live, 1.0)):
            if len(np.unique(points, axis=0)) != len(points):
                raise ValueError("duplicate fixed landmarks")
            # Minor-axis RMS spread in raw live-pixel units. Collinear/clustered
            # markers can have tiny fit error and still extrapolate badly at the tray.
            spread = np.linalg.svd((points - points.mean(0)) / scale, compute_uv=False)
            if spread[-1] / np.sqrt(len(points)) < 8.0:
                raise ValueError("insufficient fixed landmark spread")
            contour = corners.astype(np.float32)
            if len(corners) != 4 or not cv2.isContourConvex(contour):
                raise ValueError("need four distinct convex perimeter corners")
            rim_spread = np.linalg.svd((corners - corners.mean(0)) / scale, compute_uv=False)
            if rim_spread[-1] / 2 < 8.0:
                raise ValueError("insufficient rim corner spread")
            areas.append(cv2.contourArea(contour, oriented=True))
            if any(cv2.pointPolygonTest(contour, tuple(p), False) >= 0 for p in points):
                raise ValueError("fixed landmark overlaps the tray")
        if areas[0] * areas[1] <= 0:
            raise ValueError("inconsistent rim corner order")

        world = _plane_points(camera, ref, fixed_z_m)
        f = camera.focal / SCALE
        intrinsic = np.array([[f, 0, (WIDTH / 2 - CROP_X) / SCALE], [0, f, HEIGHT / (2*SCALE)], [0, 0, 1.]])
        ok, rvec, tvec = cv2.solvePnP(
            world, live, intrinsic, None, cv2.Rodrigues(camera.rotation)[0],
            (-camera.rotation @ camera.position).reshape(3, 1), useExtrinsicGuess=True,
        )
        if not ok:
            raise ValueError("fixed landmark pose fit failed")
        rotation = cv2.Rodrigues(rvec)[0]
        position = (-rotation.T @ tvec).ravel()
        if not np.isfinite(position).all() or ((world - position) @ rotation[2] <= 0).any():
            raise ValueError("invalid live camera pose")
        projected = cv2.projectPoints(world, rvec, tvec, intrinsic, None)[0].reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((projected - live)**2, axis=1))))
        turn = float(np.degrees(np.linalg.norm(cv2.Rodrigues(rotation @ camera.rotation.T)[0])))
        if not np.isfinite([rms, turn]).all() or rms > max_camera_rms_px:
            raise ValueError("camera reprojection RMS exceeds gate")

        live_camera = HeadCamera(rotation, position, f, principal_point=tuple(intrinsic[:2, 2]))
        src = _plane_points(camera, rim_ref, TRAY_TOP_Z_M)[:, :2]
        dst = _plane_points(live_camera, rim_live, TRAY_TOP_Z_M)[:, :2]
        pivot, centre = src.mean(0), dst.mean(0)
        x, y = src - pivot, dst - centre
        # Proper planar rotation: the least-squares optimum uses all four
        # dot and signed cross products, with no free scale or reflection.
        angle = np.arctan2(np.sum(x[:, 0]*y[:, 1] - x[:, 1]*y[:, 0]), np.sum(x*y))
        rotation_xy = _rotation_xy(angle)
        residual = x @ rotation_xy.T - y
        box_rms = float(1000 * np.sqrt(np.mean(np.sum(residual**2, axis=1))))
        if not np.isfinite(box_rms) or box_rms > max_box_rms_mm:
            raise ValueError("tray rigid-fit RMS exceeds gate")
        dx, dy = centre - pivot
        offset = TrayOffset(tuple(pivot), float(dx), float(dy), float(np.degrees(angle)))
        # A landmark set can be supplied offline without a platform ticket.
        # Its content ID never substitutes for a motion decision's observation ID.
        digest = hashlib.sha256()
        for values in (camera.rotation, camera.position, intrinsic, world, live, src, dst, rotation, position):
            digest.update(np.asarray(values, dtype="<f8").tobytes())
        key = digest.hexdigest()
        rotation.setflags(write=False)
        position.setflags(write=False)
        return TrayRegistration("accepted", rms, turn, box_rms, offset, live_camera,
                                observation_id or f"landmarks-{key}", key)
    except (ValueError, TypeError, cv2.error, np.linalg.LinAlgError) as exc:
        return TrayRegistration(str(exc), rms, turn, box_rms)


def _rotation_xy(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s], [s, c]])


def transform_tray_obstacles(
    registration: TrayRegistration, walls: np.ndarray, partitions: np.ndarray = (),
) -> list[list[list[float]]]:
    """Return geometry.boxes from nominal base-frame AABBs. Transform once from the reference.

    Enclose every rotated vertex. Raise legacy low rail tops to the surveyed 58 mm,
    preserve higher obstacles and the surveyed Z extents of internal foam partitions.
    """
    offset = registration.offset
    if offset is None:
        raise ValueError(f"tray registration rejected: {registration.reason}")
    pivot = np.asarray(offset.pivot_xy_m)
    rot = _rotation_xy(np.radians(offset.dyaw_deg))
    boxes = []
    for group, is_wall in ((walls, True), (partitions, False)):
        bounds = np.asarray(group, dtype=float)
        if not is_wall and len(bounds) == 0:
            continue
        if bounds.ndim != 3 or bounds.shape[1:] != (2, 3) or not len(bounds) or not np.isfinite(bounds).all():
            raise ValueError("expected finite low/high XYZ obstacle bounds")
        for low, high in bounds:
            if (low >= high).any():
                raise ValueError("empty obstacle bounds")
            centre = ((low[:2] + high[:2])/2 - pivot) @ rot.T + pivot + [offset.dx_m, offset.dy_m]
            half = np.abs(rot) @ ((high[:2] - low[:2])/2)
            top = max(TRAY_TOP_Z_M, high[2]) if is_wall else high[2]
            boxes.append([np.r_[centre - half, low[2]].tolist(), np.r_[centre + half, top].tolist()])
    return boxes


@dataclass(frozen=True)
class TransitClearance:
    required_measured_z_m: float
    planned_margin_m: float
    measured_margin_m: float | None

    @property
    def accepted(self) -> bool:
        return self.planned_margin_m >= 0 and (self.measured_margin_m is None or self.measured_margin_m >= 0)


def check_high_transit(
    planned_tip_z_m: np.ndarray, *, measured_tip_z_m: np.ndarray | None = None,
    sag_allowance_m: float = .015, obstacle_top_z_m: float = TRAY_TOP_Z_M,
) -> TransitClearance:
    """Screen minimum fingertip Z across the supplied transit path or feedback samples.

    Keep at least 100 mm measured Z and 15 mm above the tallest obstacle.
    A plan must cover the additional sag allowance; it cannot certify unobserved motion.
    """
    if not np.isfinite([sag_allowance_m, obstacle_top_z_m]).all() or sag_allowance_m < 0:
        raise ValueError("invalid transit height budget")
    floor = max(.100, max(TRAY_TOP_Z_M, obstacle_top_z_m) + .015)

    def minimum(z: np.ndarray) -> float:
        z = np.atleast_1d(np.asarray(z, dtype=float))
        if z.ndim != 1 or not z.size or not np.isfinite(z).all():
            raise ValueError("expected finite lowest-tip Z samples")
        return float(z.min())

    return TransitClearance(floor, minimum(planned_tip_z_m) - (floor + sag_allowance_m),
                            None if measured_tip_z_m is None else minimum(measured_tip_z_m) - floor)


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
    parser.add_argument("--tray-landmarks", type=Path,
                        help="fit tray motion from fixed_ref_px, fixed_live_px, fixed_z_m, tray_ref_px, tray_live_px JSON")
    parser.add_argument("--output", type=Path, help="legacy fit defaults to the stored homography; tray report to stdout")
    args = parser.parse_args()
    if args.tray_landmarks is not None:
        if args.output is not None and args.output.resolve() == REGISTRATION.resolve():
            parser.error("a tray report cannot replace the legacy homography")
        landmarks = json.loads(args.tray_landmarks.read_text())
        result = register_tray(load(), **landmarks)
        report = json.dumps({**asdict(result), "accepted": result.accepted}, indent=2, allow_nan=False,
                            default=lambda array: array.tolist())
        if args.output:
            args.output.write_text(report + "\n")
        print(report)
        if not result.accepted:
            raise SystemExit(1)
        return
    reference = cv2.imread(str(args.reference))
    live = cv2.imread(str(args.live))
    if reference is None or live is None:
        raise SystemExit("reference or live frame is missing")
    src, dst = correspondences(reference, live)
    _, _, report = fit(src, dst, load(CALIBRATION).focal)
    (args.output or REGISTRATION).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
