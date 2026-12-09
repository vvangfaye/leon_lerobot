#!/usr/bin/env python3
"""Build a NERO tabletop model and run a physics replay without a model checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import av
import cv2
import mujoco
import numpy as np
from environment import CAMERAS, NeroSim
from fetch_assets import COMMIT, DEFAULT_OUTPUT
from inference_platform.code_policy import BODY_PROGRAM, CodeProgram, retime
from scene import SceneLayout, build_scene

from lerobot.robots.nero_dual_eef.nero_dual_eef import joints_to_eef10

# The trajectory adapter is a sibling of this directory.
HARNESS = Path(__file__).resolve().parents[1]
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from adapt_code_policy import DEMO_GUN, build as build_adapted  # noqa: E402
from localize import GunEstimate, estimate_gun  # noqa: E402

DEFAULT_RUNS = DEFAULT_OUTPUT.parent / "runs"
FRAME_SIZE = (640, 480)
JAW_CONTACTS = {"gripper_link1:gun", "gripper_link2:gun"}
FIXTURE_COLLISIONS = {
    "arm:table",
    "arm:tray",
    "gripper_link1:table",
    "gripper_link2:table",
    "gripper_link1:tray",
    "gripper_link2:tray",
}


def record_observation(sim: NeroSim, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    cameras = {}
    for camera in CAMERAS:
        rgb, depth, meta = sim.observe(camera, *FRAME_SIZE)
        image = directory / f"{camera}.png"
        if not cv2.imwrite(str(image), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not write {image}")
        np.save(directory / f"{camera}_depth.npy", depth, allow_pickle=False)
        cameras[camera] = {**meta, "rgb": image.name, "depth": f"{camera}_depth.npy"}
    (directory / "latest.json").write_text(json.dumps({"mode": "simulation", "cameras": cameras}, indent=2))


class ReplayVideo:
    def __init__(self, path: Path) -> None:
        self.file = av.open(str(path), mode="w")
        self.stream = self.file.add_stream("libx264", rate=16)
        self.stream.width, self.stream.height = FRAME_SIZE[0] * 2, FRAME_SIZE[1]
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"preset": "fast", "crf": "21"}
        self.next_frame = 0.0

    def capture(self, sim: NeroSim, phase: str) -> None:
        if sim.data.time < self.next_frame:
            return
        self.next_frame = float(sim.data.time) + 0.17
        frame = np.concatenate([sim.render(camera, *FRAME_SIZE) for camera in CAMERAS], axis=1)
        for x, name in zip((0, FRAME_SIZE[0]), ("Head", "Right wrist"), strict=True):
            cv2.rectangle(frame, (x + 8, 8), (x + 286, 31), (22, 26, 32), -1)
            cv2.putText(
                frame,
                f"{name} | {phase} | {sim.data.time:.1f}s",
                (x + 12, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (245, 245, 245),
                1,
                cv2.LINE_AA,
            )
        for packet in self.stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            self.file.mux(packet)

    def close(self) -> None:
        try:
            for packet in self.stream.encode():
                self.file.mux(packet)
        finally:
            self.file.close()


def fk_check(sim: NeroSim, program: CodeProgram) -> dict:
    errors = []
    for point in [program.start, *(segment.points[-1] for segment in program.segments)]:
        sim.reset(point, settle=0)
        reference = np.asarray(joints_to_eef10(point[:7], point[7]))[:3]
        errors.append(float(np.linalg.norm(sim.data.xpos[sim.link7] - reference)))
    return {"poses": len(errors), "max_flange_position_error_m": max(errors)}


def localize_gun(sim: NeroSim, program: CodeProgram, depth_noise: float = 0.0) -> GunEstimate:
    """Estimate the gun pose from the head RGB-D view at the program start.

    ``depth_noise`` adds Gaussian depth noise of that standard deviation in
    metres to the rendered frame, to exercise the estimator against a sensor.
    """
    sim.reset(program.start)
    _, depth, meta = sim.observe("head", *FRAME_SIZE)
    if depth_noise:
        depth = depth + np.random.default_rng().normal(0.0, depth_noise, depth.shape)
    return estimate_gun(
        depth, np.asarray(meta["intrinsics"]), np.asarray(meta["camera_to_base"]), noise=depth_noise
    )


def adapt_to_estimate(
    program: CodeProgram, estimate: GunEstimate, output: Path, limits: np.ndarray
) -> tuple[CodeProgram, dict]:
    """Write the program adapted to an estimated gun pose and load it back."""
    target = (estimate.x, estimate.y, math.degrees(estimate.yaw))
    document, summary = build_adapted(program, target, DEMO_GUN, limits=limits)
    path = output / "program.json"
    path.write_text(json.dumps(document, indent=2, allow_nan=False))
    return CodeProgram.load(path), summary


def localized_replay(
    sim: NeroSim,
    program: CodeProgram,
    layout: SceneLayout,
    output: Path,
    *,
    images: bool,
    movie: bool,
    depth_noise: float = 0.0,
) -> dict:
    """Estimate the gun from the head RGB-D at the start, then replay the adapted program.

    The scene layout is ground truth for scoring only; the program is built from
    the estimate. An implausible estimate is reported and nothing is executed.
    """
    estimate = localize_gun(sim, program, depth_noise)
    position_error, yaw_error = estimate.error(layout.gun_xy, layout.gun_yaw)
    localization = {
        "depth_noise": depth_noise,
        "estimate": {
            "x": estimate.x,
            "y": estimate.y,
            "yaw_deg": math.degrees(estimate.yaw),
            "points": estimate.points,
            "length": estimate.length,
            "width": estimate.width,
        },
        "truth": {
            "x": layout.gun_xy[0],
            "y": layout.gun_xy[1],
            "yaw_deg": math.degrees(layout.gun_yaw),
        },
        "position_error_mm": position_error * 1000,
        "yaw_error_deg": yaw_error,
    }
    report = {
        "mode": "simulation",
        "mujoco": mujoco.__version__,
        "agilex_revision": COMMIT,
        "localization": localization,
        "success": False,
        "error": (
            f"gun localization is not plausible: {estimate.length:.3f} x {estimate.width:.3f} m footprint"
        ),
    }
    if not estimate.plausible:
        return report
    try:
        adapted, summary = adapt_to_estimate(program, estimate, output, sim.limits)
        report = replay(sim, adapted, output, images=images, movie=movie)
    except ValueError as exc:
        report["error"] = str(exc)
        return report
    # replay() returns its own report; attach the estimate it was built from.
    report["localization"] = {**localization, "adapted": summary}
    return report


def replay(sim: NeroSim, program: CodeProgram, output: Path, *, images: bool, movie: bool) -> dict:
    program.validate_device(sim.limits)
    fk = fk_check(sim, program)
    if fk["max_flange_position_error_m"] > 0.001:
        raise ValueError("MuJoCo and SDK link7 positions differ by more than 1 mm")
    sim.reset(program.start)
    initial = sim.snapshot()
    maximum_height = initial["gun_m"][2]
    video = ReplayVideo(output / "replay.mp4") if movie else None
    trace_file = output / "trace.jsonl"
    phases = []
    error = None
    anchor = program.start
    first_collision = None
    try:
        if images:
            record_observation(sim, output / "observations/00_start")
        with trace_file.open("w", encoding="utf-8") as trace:
            for index, segment in enumerate(program.segments, 1):
                points, durations = retime(segment, anchor, sim.state(), sim.limits, lambda: None)
                points = points[:, 0]
                if segment.phase == "release":
                    # Keep the placement motor command latched through release.
                    # Feeding settled joint error back as the target compounds it.
                    points[:, :7] = anchor[:7]
                timeline = np.r_[0.0, np.cumsum(durations)]
                tick = max(1, round((1 / 30) / sim.dt)) * sim.dt
                worst_tracking = 0.0
                contact_frames = 0
                phase_started = float(sim.data.time)
                ticks = math.ceil(float(timeline[-1]) / tick)
                for step in range(1, ticks + 1):
                    elapsed = min(step * tick, timeline[-1])
                    target = np.asarray([np.interp(elapsed, timeline, column) for column in points.T])
                    measured = sim.step(target, tick)
                    observed = sim.snapshot()
                    tracking = float(np.degrees(np.max(abs(measured[:7] - target[:7]))))
                    worst_tracking = max(worst_tracking, tracking)
                    maximum_height = max(maximum_height, observed["gun_m"][2])
                    hits = FIXTURE_COLLISIONS.intersection(observed["contacts"])
                    contact_frames += bool(hits)
                    if hits and first_collision is None:
                        first_collision = {
                            "phase": segment.phase,
                            "time": observed["time"],
                            "pairs": sorted(hits),
                        }
                    row = {
                        "phase": segment.phase,
                        "joint_tracking_error_deg": tracking,
                        "target_rad_m": target.tolist(),
                        **observed,
                    }
                    trace.write(json.dumps(row, allow_nan=False) + "\n")
                    if video:
                        video.capture(sim, segment.phase)
                    if tracking > 3:
                        raise ValueError(
                            f"{segment.phase}: joint tracking exceeds 3 degrees at {observed['time']:.2f}s"
                        )
                sim.step(points[-1], 0.12)
                anchor = segment.points[-1]
                summary = {
                    "phase": segment.phase,
                    "elapsed_s": float(sim.data.time) - phase_started,
                    "max_tracking_error_deg": worst_tracking,
                    "fixture_contact_frames": contact_frames,
                    "end": sim.snapshot(),
                }
                phases.append(summary)
                if images:
                    record_observation(sim, output / f"observations/{index:02d}_{segment.phase}")
        sim.step(points[-1], 0.7)
        if video:
            video.capture(sim, "settled")
        if images:
            record_observation(sim, output / "observations/08_settled")
    except ValueError as exc:
        error = str(exc)
    finally:
        if video:
            video.close()
    final = sim.snapshot()
    carried = maximum_height - initial["gun_m"][2] >= 0.03
    settled = final["gun_speed_m_s"] < 0.015
    inside = (
        final["slot_xy_error_m"] <= 0.025
        and abs(final["slot_z_error_m"]) <= 0.012
        and abs(final["yaw_error_deg"]) <= 15
        and final["gun_tilt_deg"] <= 12
    )
    released = final["state"][7] >= 0.05 and not JAW_CONTACTS.intersection(final["contacts"])
    supported = "gun:tray" in final["contacts"]
    return {
        "mode": "simulation",
        "mujoco": mujoco.__version__,
        "agilex_revision": COMMIT,
        "program": program.describe(),
        "fk": fk,
        "phases_completed": len(phases),
        "phases": phases,
        "simulated_lift_m": maximum_height - initial["gun_m"][2],
        "first_fixture_collision": first_collision,
        "checks": {
            "object_lifted": carried,
            "object_in_slot": inside,
            "object_on_tray": supported,
            "object_stable": settled,
            "jaws_released": released,
            "fixture_clear": first_collision is None,
        },
        "success": error is None
        and len(phases) == 7
        and carried
        and inside
        and supported
        and settled
        and released
        and first_collision is None,
        "error": error,
        "initial": initial,
        "final": final,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("inspect", "replay"), help="Save RGB-D or run the seven-stage reference"
    )
    parser.add_argument("--robot", type=Path, default=DEFAULT_OUTPUT / "nero.xml")
    parser.add_argument("--program", type=Path, default=BODY_PROGRAM)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--gun-offset",
        nargs=2,
        type=float,
        metavar=("DX", "DY"),
        default=(0.0, 0.0),
        help="Move the gun from the nominal pose in base metres",
    )
    parser.add_argument("--gun-yaw-offset", type=float, default=0.0, help="Additional yaw in degrees")
    parser.add_argument("--images", action="store_true", help="Save RGB and metric .npy depth per stage")
    parser.add_argument("--video", action="store_true", help="Write a two-view H.264 MP4")
    parser.add_argument(
        "--localize",
        action="store_true",
        help="Estimate the gun from the head RGB-D at the start and replay the program adapted to it",
    )
    parser.add_argument(
        "--depth-noise",
        type=float,
        default=0.0,
        help="Gaussian depth noise in metres added to the head frame before --localize",
    )
    parser.add_argument(
        "--require-success", action="store_true", help="Exit nonzero on a failed simulated task"
    )
    args = parser.parse_args()
    program = CodeProgram.load(args.program)
    output = args.output or DEFAULT_RUNS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True, exist_ok=False)
    layout = SceneLayout()
    layout = replace(
        layout,
        gun_xy=tuple(p + d for p, d in zip(layout.gun_xy, args.gun_offset, strict=True)),
        gun_yaw=layout.gun_yaw + math.radians(args.gun_yaw_offset),
    )
    scene = build_scene(args.robot, output / "scene.xml", layout=layout)
    sim = NeroSim(scene)
    try:
        if args.mode == "inspect":
            sim.reset(program.start)
            record_observation(sim, output / "observations/00_start")
            report = {
                "mode": "simulation",
                "agilex_revision": COMMIT,
                "initial": sim.snapshot(),
                "fk": fk_check(sim, program),
            }
        elif args.localize:
            report = localized_replay(
                sim,
                program,
                layout,
                output,
                images=args.images,
                movie=args.video,
                depth_noise=args.depth_noise,
            )
        else:
            report = replay(sim, program, output, images=args.images, movie=args.video)
        report["layout"] = asdict(layout)
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    finally:
        sim.close()
    print(
        json.dumps(
            {
                "output": str(output.resolve()),
                "fk": report.get("fk"),
                "localization": report.get("localization"),
                "success": report.get("success"),
                "checks": report.get("checks"),
                "error": report.get("error"),
            },
            indent=2,
        )
    )
    if args.require_success and not report.get("success"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
