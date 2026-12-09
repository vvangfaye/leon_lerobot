"""Solve the EP81 head camera pose from two features tracked on the moving arm.

The elbow cap carries a three-lobe mark (rigidly on link4) and the wrist connector a ring of white
sockets (rigidly on link7). ``track_head_features.py`` records where both appear in every frame of
the EP81 head video; this script intersects those pixel tracks with the arm's link poses from the
same frames. The unknowns are the camera pose and focal length plus the two feature offsets in
their link frames. The cap mark is constrained to link4's +z cap face.

Needs MuJoCo and the EP81 dataset; both live under ``outputs/`` and are not part of the repository.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "outputs/pi05_rtc_101_20261031/dataset"
MODEL = ROOT / "outputs/robot_harness/mujoco/official/nero.xml"
CALIBRATION_DIR = Path(__file__).resolve().parent / "calibration"
WIDTH, HEIGHT = 1280, 720
CX, CY = WIDTH / 2, HEIGHT / 2
EPISODE = 81
LINKS = ("link3", "link4", "link5", "link6", "link7")
CAP_FACE = 0.04  # the cap mark sits on link4's +z face, 40 mm from the joint


def ep81_states(dataset: Path = DATASET) -> np.ndarray:
    """Measured joint and jaw state of every EP81 frame."""
    table = pq.read_table(dataset / "data/chunk-000/file-000.parquet", columns=["episode_index", "observation.state"])
    rows = np.nonzero(table.column("episode_index").to_numpy() == EPISODE)[0]
    return np.stack([np.asarray(value, dtype=float) for value in table.column("observation.state").to_pylist()])[rows]


def link_poses(states: np.ndarray, model: Path = MODEL) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Position and rotation of each link in the base frame for every state."""
    import mujoco

    mj_model = mujoco.MjModel.from_xml_path(str(model))
    data = mujoco.MjData(mj_model)
    addresses = [mj_model.joint(f"joint{index}").qposadr[0] for index in range(1, 8)]
    bodies = {name: mj_model.body(name).id for name in LINKS}
    positions = {name: np.zeros((len(states), 3)) for name in LINKS}
    rotations = {name: np.zeros((len(states), 3, 3)) for name in LINKS}
    for index, state in enumerate(states):
        data.qpos[addresses] = state[:7]
        mujoco.mj_forward(mj_model, data)
        for name, body in bodies.items():
            positions[name][index] = data.xpos[body]
            rotations[name][index] = data.xmat[body].reshape(3, 3)
    return {name: (positions[name], rotations[name]) for name in LINKS}


def _project(params: np.ndarray, points: np.ndarray) -> np.ndarray:
    rotation = cv2.Rodrigues(np.asarray(params[0:3], dtype=float).reshape(3, 1))[0]
    camera = (rotation @ points.T).T + params[3:6]
    return np.c_[CX + params[6] * camera[:, 0] / camera[:, 2], CY + params[6] * camera[:, 1] / camera[:, 2]]


def solve(
    poses: dict[str, tuple[np.ndarray, np.ndarray]],
    cap_track: dict[str, dict],
    connector_track: dict[str, dict],
    *,
    connector_link: str = "link7",
) -> dict:
    """Least-squares camera from the two pixel tracks (robust fit, then a linear fit on the inliers)."""
    cap_frames = sorted(int(k) for k in cap_track)
    cap_uv = np.array([cap_track[str(i)]["uv"] for i in cap_frames])
    cap_p, cap_r = poses["link4"][0][cap_frames], poses["link4"][1][cap_frames]
    con_frames = sorted(int(k) for k in connector_track)
    con_uv = np.array([connector_track[str(i)]["uv"] for i in con_frames])
    con_p, con_r = poses[connector_link][0][con_frames], poses[connector_link][1][con_frames]

    eye = np.array([-0.02, -0.23, 0.62])
    target = np.array([-0.3, -0.15, 0.0])
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    initial_rotation = np.vstack([right, down, forward])  # world -> camera: right, down, forward
    # Parameters: rotation vector, camera-frame origin, focal, cap offset, connector offset, k1 (unused).
    p0 = np.r_[cv2.Rodrigues(initial_rotation)[0].ravel(), -initial_rotation @ eye, 734.0, 0.0, 0.0, CAP_FACE, 0.0, 0.0, 0.0, 0.0]
    lo = np.r_[-np.inf * np.ones(3), -5 * np.ones(3), 300.0, -0.012, -0.012, CAP_FACE - 0.006, -0.25 * np.ones(3), -1.0]
    hi = np.r_[np.inf * np.ones(3), 5 * np.ones(3), 2500.0, 0.012, 0.012, CAP_FACE + 0.006, 0.25 * np.ones(3), 1.0]
    scale = np.r_[0.05 * np.ones(3), 0.05 * np.ones(3), 50.0, 0.02 * np.ones(3), 0.02 * np.ones(3), 0.05]

    def parts(params: np.ndarray, cap_mask=slice(None), con_mask=slice(None)) -> tuple[np.ndarray, np.ndarray]:
        cap = _project(params, (cap_p + np.einsum("nij,j->ni", cap_r, params[7:10]))[cap_mask])
        con = _project(params, (con_p + np.einsum("nij,j->ni", con_r, params[10:13]))[con_mask])
        return cap, con

    def residual(params: np.ndarray, cap_mask=slice(None), con_mask=slice(None)) -> np.ndarray:
        cap, con = parts(params, cap_mask, con_mask)
        errors = np.r_[(cap - cap_uv[cap_mask]).ravel() / 3.0, (con - con_uv[con_mask]).ravel() / 6.0]
        return np.r_[errors, params[13] * 1e3]

    robust = least_squares(residual, p0, bounds=(lo, hi), loss="soft_l1", f_scale=2.0, max_nfev=6000, x_scale=scale)
    cap, con = parts(robust.x)
    cap_inliers = np.linalg.norm(cap - cap_uv, axis=1) < 6.0
    con_inliers = np.linalg.norm(con - con_uv, axis=1) < 10.0
    refined = least_squares(
        lambda p: residual(p, cap_inliers, con_inliers), robust.x, bounds=(lo, hi), loss="linear", max_nfev=6000, x_scale=scale
    )
    cap, con = parts(refined.x, cap_inliers, con_inliers)
    cap_error = np.linalg.norm(cap - cap_uv[cap_inliers], axis=1)
    con_error = np.linalg.norm(con - con_uv[con_inliers], axis=1)
    rotation = cv2.Rodrigues(refined.x[0:3])[0]
    return {
        "camera_position": (-rotation.T @ refined.x[3:6]).tolist(),
        "camera_rotation_world_to_camera": rotation.tolist(),
        "focal_px": float(refined.x[6]),
        "k1": float(refined.x[13]),
        "principal_point": [CX, CY],
        "star_offset_in_link4": refined.x[7:10].tolist(),
        "connector_offset_in_link": refined.x[10:13].tolist(),
        "connector_link": connector_link,
        "star_frames": [int(f) for f, k in zip(cap_frames, cap_inliers) if k],
        "connector_frames": [int(f) for f, k in zip(con_frames, con_inliers) if k],
        "star_rms_px": float(np.sqrt((cap_error**2).mean())),
        "connector_rms_px": float(np.sqrt((con_error**2).mean())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--cap-track", type=Path, default=CALIBRATION_DIR / "star_track.json")
    parser.add_argument("--connector-track", type=Path, default=CALIBRATION_DIR / "connector_track.json")
    parser.add_argument("--connector-link", default="link7", choices=LINKS)
    parser.add_argument("--output", type=Path, default=CALIBRATION_DIR / "head_camera.json")
    args = parser.parse_args()
    result = solve(
        link_poses(ep81_states(args.dataset), args.model),
        json.loads(args.cap_track.read_text()),
        json.loads(args.connector_track.read_text()),
        connector_link=args.connector_link,
    )
    args.output.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("frames")}, indent=1))
    print("inliers", len(result["star_frames"]), "cap,", len(result["connector_frames"]), "connector")


if __name__ == "__main__":
    main()
