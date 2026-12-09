#!/usr/bin/env python3
"""Compare the fixed EP81 program with the adapted program on the same offset layouts.

Run from the repository root, for example:

    MUJOCO_GL=egl PYTHONPATH=examples/inference_platform UV_CACHE_DIR=/tmp/leon-uv-cache \
      uv run --offline --no-sync --with 'mujoco==3.4.0' python \
      examples/robot_harness/mujoco/compare_offsets.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

HARNESS = Path(__file__).resolve().parents[1]
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from adapt_code_policy import DEMO_GUN, build  # noqa: E402
from environment import NeroSim  # noqa: E402
from fetch_assets import DEFAULT_OUTPUT  # noqa: E402
from inference_platform.code_policy import BODY_PROGRAM, CodeProgram  # noqa: E402
from scene import SceneLayout, build_scene  # noqa: E402
from simulate import adapt_to_estimate, localize_gun, replay  # noqa: E402

DEFAULT_SHIFTS = (-0.05, -0.025, 0.0, 0.025, 0.05)
DEFAULT_YAWS = (-30.0, -15.0, 0.0, 15.0, 30.0)


def slug(dx: float, dy: float, yaw: float) -> str:
    return f"dx{dx:+.3f}_dy{dy:+.3f}_yaw{yaw:+.0f}"


def brief(report: dict) -> dict:
    final = report["final"]
    return {
        "success": report["success"],
        "error": report["error"],
        "phases_completed": report["phases_completed"],
        "lift_mm": round(report["simulated_lift_m"] * 1000, 1),
        "slot_xy_error_mm": round(final["slot_xy_error_m"] * 1000, 1),
        "yaw_error_deg": round(final["yaw_error_deg"], 2),
        "max_tracking_error_deg": round(
            max((phase["max_tracking_error_deg"] for phase in report["phases"]), default=0.0), 3
        ),
        "first_fixture_collision": report["first_fixture_collision"],
    }


def replay_program(scene: Path, program: CodeProgram, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    sim = NeroSim(scene)
    try:
        report = replay(sim, program, output, images=False, movie=False)
    finally:
        sim.close()
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    if report["success"]:
        # Successful runs keep only the report; traces are kept for failures.
        (output / "trace.jsonl").unlink()
    return brief(report)


def attempt(scene: Path, program: CodeProgram, output: Path) -> dict:
    try:
        return replay_program(scene, program, output)
    except ValueError as exc:
        return {"success": False, "error": f"rejected before replay: {exc}"}


def device_limits(scene: Path) -> np.ndarray:
    """Joint ranges of the robot model in the scene."""
    sim = NeroSim(scene)
    try:
        return sim.limits.copy()
    finally:
        sim.close()


def localized_attempt(
    scene: Path, program: CodeProgram, layout: SceneLayout, output: Path, depth_noise: float = 0.0
) -> dict:
    """Adapt to the gun pose estimated from the head RGB-D at the start, then replay."""
    output.mkdir(parents=True, exist_ok=False)
    sim = NeroSim(scene)
    try:
        estimate = localize_gun(sim, program, depth_noise)
        position_error, yaw_error = estimate.error(layout.gun_xy, layout.gun_yaw)
        measured = {
            "localization_position_error_mm": round(position_error * 1000, 3),
            "localization_yaw_error_deg": round(yaw_error, 3),
            "localization_plausible": estimate.plausible,
            "depth_noise": depth_noise,
        }
        if not estimate.plausible:
            return {"success": False, "error": "localization is not plausible", **measured}
        try:
            adapted, _ = adapt_to_estimate(program, estimate, output, sim.limits)
        except ValueError as exc:
            return {"success": False, "error": f"generation rejected: {exc}", **measured}
        (output / "run").mkdir()
        try:
            report = replay(sim, adapted, output / "run", images=False, movie=False)
        except ValueError as exc:
            return {"success": False, "error": f"rejected before replay: {exc}", **measured}
    finally:
        sim.close()
    (output / "run" / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    if report["success"]:
        (output / "run" / "trace.jsonl").unlink()
    return {**brief(report), **measured}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", type=Path, default=DEFAULT_OUTPUT / "nero.xml")
    parser.add_argument("--program", type=Path, default=BODY_PROGRAM)
    parser.add_argument("--shifts", nargs="+", type=float, default=DEFAULT_SHIFTS, metavar="METRES")
    parser.add_argument("--yaws", nargs="+", type=float, default=DEFAULT_YAWS, metavar="DEGREES")
    parser.add_argument(
        "--offsets",
        nargs="*",
        default=[],
        metavar="DX,DY,YAW",
        help="Extra layouts as comma-separated metres, metres, degrees",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--localize",
        action="store_true",
        help="Also run a variant that adapts to the gun pose estimated from the head RGB-D",
    )
    parser.add_argument(
        "--depth-noise",
        type=float,
        default=0.0,
        help="Gaussian depth noise in metres added to the head frame before the localized variant",
    )
    args = parser.parse_args()

    layouts = [(dx, dy, yaw) for dx in args.shifts for dy in args.shifts for yaw in args.yaws]
    for item in args.offsets:
        values = tuple(float(part) for part in item.split(","))
        if len(values) != 3:
            raise SystemExit(f"--offsets expects DX,DY,YAW, got {item!r}")
        if values not in layouts:
            layouts.append(values)

    program = CodeProgram.load(args.program)
    base = SceneLayout()
    output = args.output or DEFAULT_OUTPUT.parent / "comparison" / datetime.now().strftime("%Y%m%d-%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, (dx, dy, yaw) in enumerate(layouts, 1):
        name = slug(dx, dy, yaw)
        directory = output / name
        directory.mkdir()
        layout = replace(
            base,
            gun_xy=(base.gun_xy[0] + dx, base.gun_xy[1] + dy),
            gun_yaw=base.gun_yaw + math.radians(yaw),
        )
        scene = build_scene(args.robot, directory / "scene.xml", layout=layout)
        limits = device_limits(scene)
        row = {"layout": name, "dx": dx, "dy": dy, "yaw": yaw}
        row["fixed"] = attempt(scene, program, directory / "fixed")
        target = (layout.gun_xy[0], layout.gun_xy[1], math.degrees(layout.gun_yaw))
        try:
            document, summary = build(program, target, DEMO_GUN, limits=limits)
            path = directory / "adapted" / "program.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(document, indent=2, allow_nan=False))
            adapted = CodeProgram.load(path)
        except ValueError as exc:
            row["adapted"] = {"success": False, "error": f"generation rejected: {exc}"}
        else:
            row["adapted"] = attempt(scene, adapted, directory / "adapted" / "run")
            row["adapted"]["worst_ik_position_mm"] = round(summary["worst_ik_position_mm"], 4)
            row["adapted"]["largest_joint_step_deg"] = round(summary["largest_joint_step_deg"], 3)
        if args.localize:
            row["localized"] = localized_attempt(
                scene, program, layout, directory / "localized", args.depth_noise
            )
        rows.append(row)
        localized = f"localized={'ok' if row['localized']['success'] else 'fail'} " if args.localize else ""
        print(
            f"[{index}/{len(layouts)}] {name}: fixed={'ok' if row['fixed']['success'] else 'fail'} "
            f"adapted={'ok' if row['adapted']['success'] else 'fail'} {localized}"
            f"({row['adapted'].get('error') or row['fixed'].get('error') or ''})",
            flush=True,
        )
    result = {
        "layouts": len(rows),
        "fixed_success": sum(row["fixed"]["success"] for row in rows),
        "adapted_success": sum(row["adapted"]["success"] for row in rows),
        "rows": rows,
    }
    if args.localize:
        result["localized_success"] = sum(row["localized"]["success"] for row in rows)
        result["depth_noise"] = args.depth_noise
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))
    print(f"summary: {output / 'summary.json'}")


if __name__ == "__main__":
    main()
