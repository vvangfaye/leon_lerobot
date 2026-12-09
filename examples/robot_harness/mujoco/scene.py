"""Build a NERO tabletop scene around the official AgileX MuJoCo model."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The working point is between the two fingers, relative to the official link7.
TOOL_CENTER = (0.160, 0.0, -0.0235)
GUN_HALF_HEIGHT = 0.019
# Measured gun, in the gun frame whose origin is the grasp point 75 mm from the handle's free end.
# The handle tapers from 48 mm to 31 mm and is modelled as three cylinders: (x0, x1, radius).
GUN_HANDLE_SEGMENTS = ((-0.094, -0.038, 0.024), (-0.038, 0.019, 0.020), (0.019, 0.075, 0.0155))
GUN_BODY_X = (-0.130, -0.094)
GUN_BODY_Y = (-0.068, 0.025)  # the nozzle side is the longer one
GUN_BODY_HALF_HEIGHT = 0.025
GUN_BODY = "gun"
GUN_FREE_JOINT = "gun_free"
TRAY_BODY = "tray"
TOOL_SITE = "tool_center"
GRASP_SITE = "grasp_center"
SLOT_SITE = "slot_center"
CAMERAS = ("head", "right")


@dataclass(frozen=True)
class SceneLayout:
    """Approximate EP81 fixture in the right arm base frame (metres, radians)."""

    table_z: float = -0.003
    gun_xy: tuple[float, float] = (-0.494, -0.011)
    gun_yaw: float = math.radians(-17)
    tray_xy: tuple[float, float] = (-0.414, -0.350)
    tray_yaw: float = math.radians(88)
    tray_floor_z: float = 0.022
    arm_kp: float = 800.0
    arm_kv: float = 8.0
    arm_gravity_compensation: float = 1.0
    gripper_kp: float = 2500.0
    gripper_kv: float = 10.0
    # "box" is the T-shaped collision model the RGB-D localizer and the offset comparison were
    # scored with. "measured" is the gun seen in the head frames: a tapered handle and a body whose
    # nozzle side is longer. The box handle pivots about the finger contact; the measured one does not.
    gun_model: str = "box"
    # The official link5 and link7 meshes overlap at every pose, which the solver reports as a
    # permanent contact of up to 2.5 kN. Excluding the pair removes that artefact.
    exclude_link5_link7: bool = False

    def __post_init__(self) -> None:
        if len(self.gun_xy) != 2 or len(self.tray_xy) != 2:
            raise ValueError("gun_xy and tray_xy each require two coordinates")
        values = (
            self.table_z,
            self.tray_floor_z,
            self.gun_yaw,
            self.tray_yaw,
            *self.gun_xy,
            *self.tray_xy,
            self.arm_kp,
            self.arm_kv,
            self.arm_gravity_compensation,
            self.gripper_kp,
            self.gripper_kv,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("scene poses and servo settings must be finite")
        if self.gun_model not in ("box", "measured"):
            raise ValueError("gun_model must be 'box' or 'measured'")
        if self.tray_floor_z <= self.table_z:
            raise ValueError("the tray floor must be above the tabletop")
        if min(self.arm_kp, self.gripper_kp) <= 0 or min(self.arm_kv, self.gripper_kv) < 0:
            raise ValueError("servos require positive stiffness and nonnegative damping")
        if not 0 <= self.arm_gravity_compensation <= 1:
            raise ValueError("arm gravity compensation must be between 0 and 1")


def _numbers(values: tuple[float, ...] | np.ndarray) -> str:
    return " ".join(f"{value:.9g}" for value in values)


def _body(parent: ET.Element, name: str, position: tuple[float, ...], yaw: float) -> ET.Element:
    return ET.SubElement(parent, "body", name=name, pos=_numbers(position), euler=_numbers((0.0, 0.0, yaw)))


def _box(
    parent: ET.Element,
    name: str,
    center: tuple[float, float, float],
    half_size: tuple[float, float, float],
    color: str,
    **attributes: str,
) -> None:
    ET.SubElement(
        parent,
        "geom",
        name=name,
        type="box",
        pos=_numbers(center),
        size=_numbers(half_size),
        rgba=color,
        **attributes,
    )


def _camera(
    parent: ET.Element,
    name: str,
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    up: tuple[float, float, float],
    field_of_view: float,
) -> None:
    # A MuJoCo camera looks down local -Z, with local X to the image right.
    backwards = np.subtract(eye, target)
    backwards /= np.linalg.norm(backwards)
    right = np.cross(up, backwards)
    right /= np.linalg.norm(right)
    camera_up = np.cross(backwards, right)
    ET.SubElement(
        parent,
        "camera",
        name=name,
        pos=_numbers(eye),
        xyaxes=_numbers(np.r_[right, camera_up]),
        fovy=str(field_of_view),
    )


def _site(parent: ET.Element, name: str, position: tuple[float, float, float]) -> None:
    ET.SubElement(parent, "site", name=name, pos=_numbers(position), size="0.003", rgba="0 0 0 0")


def _workspace(world: ET.Element, layout: SceneLayout) -> None:
    ET.SubElement(world, "light", pos="-0.5 -0.45 1.3", dir="0.15 0.15 -1", diffuse="0.8 0.8 0.8")
    ET.SubElement(
        world, "light", pos="0 0.25 0.9", dir="-0.25 -0.2 -1", diffuse="0.4 0.4 0.4", castshadow="false"
    )
    ET.SubElement(
        world,
        "geom",
        name="room_floor",
        type="plane",
        size="1.5 1.5 0.1",
        pos="0 0 -0.35",
        rgba="0.24 0.28 0.32 1",
    )
    _box(
        world,
        "table_top",
        (-0.47, -0.15, layout.table_z - 0.026),
        (0.365, 0.42, 0.026),
        "0.81 0.83 0.80 1",
        friction="0.72 0.005 0.0001",
    )
    _camera(world, "head", (-0.71, -0.57, 0.90), (-0.435, -0.185, 0.06), (0.0, 0.0, 1.0), 52)


def _gun(world: ET.Element, layout: SceneLayout) -> None:
    if layout.gun_model == "measured":
        _measured_gun(world, layout)
        return
    gun = _body(world, GUN_BODY, (*layout.gun_xy, layout.table_z + GUN_HALF_HEIGHT + 0.001), layout.gun_yaw)
    ET.SubElement(gun, "freejoint", name=GUN_FREE_JOINT)
    # Approximate grip material and the distribution of mass inside the housing.
    contact = {"friction": "2.5 0.04 0.001", "condim": "4", "solref": "0.006 1", "priority": "1"}
    _box(
        gun,
        "gun_handle",
        (0.012, 0.0, 0.0),
        (0.066, 0.019, GUN_HALF_HEIGHT),
        "0.16 0.18 0.20 1",
        mass="0.33",
        **contact,
    )
    # The crossbar makes a T-shaped collision model. Mass and friction are approximate.
    _box(
        gun,
        "gun_head",
        (-0.068, 0.0, 0.0),
        (0.024, 0.048, GUN_HALF_HEIGHT),
        "0.25 0.27 0.30 1",
        mass="0.08",
        **contact,
    )
    _box(
        gun,
        "gun_end_cap",
        (-0.068, -0.050, 0.0),
        (0.020, 0.002, 0.014),
        "0.07 0.08 0.09 1",
        contype="0",
        conaffinity="0",
        mass="0",
    )
    _site(gun, GRASP_SITE, (0.0, 0.0, 0.0))


def _measured_gun(world: ET.Element, layout: SceneLayout) -> None:
    """Tapered handle and body as measured in the EP81 head frames; see ``GUN_HANDLE_SEGMENTS``."""
    gun = _body(world, GUN_BODY, (*layout.gun_xy, layout.table_z + GUN_BODY_HALF_HEIGHT + 0.001), layout.gun_yaw)
    ET.SubElement(gun, "freejoint", name=GUN_FREE_JOINT)
    contact = {"friction": "2.5 0.04 0.001", "condim": "4", "solref": "0.006 1", "priority": "1"}
    for index, (x0, x1, radius) in enumerate(GUN_HANDLE_SEGMENTS):
        # A MuJoCo cylinder runs along its local z axis; rotate it onto the gun's x axis.
        ET.SubElement(
            gun,
            "geom",
            name=f"gun_handle_{index}",
            type="cylinder",
            pos=_numbers(((x0 + x1) / 2, 0.0, 0.0)),
            size=_numbers((radius, (x1 - x0) / 2)),
            quat="0.707107 0 0.707107 0",
            rgba="0.16 0.18 0.20 1",
            mass="0.08",
            **contact,
        )
    _box(
        gun,
        "gun_head",
        ((GUN_BODY_X[0] + GUN_BODY_X[1]) / 2, (GUN_BODY_Y[0] + GUN_BODY_Y[1]) / 2, 0.0),
        ((GUN_BODY_X[1] - GUN_BODY_X[0]) / 2, (GUN_BODY_Y[1] - GUN_BODY_Y[0]) / 2, GUN_BODY_HALF_HEIGHT),
        "0.25 0.27 0.30 1",
        mass="0.09",
        **contact,
    )
    _box(
        gun,
        "gun_end_cap",
        ((GUN_BODY_X[0] + GUN_BODY_X[1]) / 2, GUN_BODY_Y[0] - 0.004, 0.0),
        (0.018, 0.004, 0.014),
        "0.07 0.08 0.09 1",
        contype="0",
        conaffinity="0",
        mass="0",
    )
    _site(gun, GRASP_SITE, (0.0, 0.0, 0.0))


def _tray(world: ET.Element, layout: SceneLayout) -> None:
    tray = _body(world, TRAY_BODY, (*layout.tray_xy, layout.tray_floor_z), layout.tray_yaw)
    half_base_height = (layout.tray_floor_z - layout.table_z) / 2
    _box(
        tray,
        "tray_floor",
        (0.0, 0.0, -half_base_height),
        (0.124, 0.084, half_base_height),
        "0.20 0.26 0.27 1",
        friction="0.85 0.007 0.0004",
    )
    # Low rails outline the slot and leave clearance for the open fingers.
    rim_color = "0.09 0.15 0.16 1"
    for sign in (-1, 1):
        suffix = "minus" if sign < 0 else "plus"
        _box(tray, f"tray_side_{suffix}", (0.0, sign * 0.079, 0.006), (0.124, 0.005, 0.006), rim_color)
        _box(tray, f"tray_end_{suffix}", (sign * 0.119, 0.0, 0.006), (0.005, 0.074, 0.006), rim_color)
        _box(tray, f"tray_slot_{suffix}", (0.034, sign * 0.062, 0.006), (0.061, 0.006, 0.006), rim_color)
    _site(tray, SLOT_SITE, (0.0, 0.0, GUN_HALF_HEIGHT))


def build_scene(robot_xml: Path, output_xml: Path, *, layout: SceneLayout = SceneLayout()) -> Path:
    """Write task MJCF using official NERO geometry, joints and actuator limits."""
    robot_xml = robot_xml.resolve(strict=True)
    if output_xml.resolve() == robot_xml:
        raise ValueError("scene output must differ from the official NERO XML")
    root = ET.parse(robot_xml).getroot()
    compiler = root.find("compiler")
    world = root.find("worldbody")
    wrist = root.find(".//body[@name='link7']")
    motors = root.find("actuator")
    jaw_coupling = root.find("equality/joint[@joint1='gripper_joint2']")
    if (
        root.tag != "mujoco"
        or compiler is None
        or world is None
        or wrist is None
        or motors is None
        or jaw_coupling is None
    ):
        raise ValueError(f"expected official NERO MJCF with link7, got {robot_xml}")
    mesh_directory = robot_xml.parent / compiler.get("meshdir", "assets")
    if not mesh_directory.is_dir():
        raise FileNotFoundError(f"NERO meshes are missing: {mesh_directory}")
    compiler.set("meshdir", str(mesh_directory.resolve()))
    root.set("model", "nero_tabletop_fascia_gun")
    # Controller approximation for tracking slow position commands under load.
    # Tune only the simulation gains and retain every stock actuator force cap.
    for body in world.iter("body"):
        if body.find("joint") is not None:
            body.set("gravcomp", f"{layout.arm_gravity_compensation:.9g}")
    for motor in motors.findall("position"):
        gripper = motor.get("name") == "gripper"
        motor.set("kp", f"{layout.gripper_kp if gripper else layout.arm_kp:.9g}")
        motor.set("kv", f"{layout.gripper_kv if gripper else layout.arm_kv:.9g}")
    jaw_coupling.set("solref", "0.007 1")
    keyframes = root.find("keyframe")
    if keyframes is not None:
        # The stock keyframe only names the robot qpos, before adding a free body.
        root.remove(keyframes)
    if layout.exclude_link5_link7:
        contact = root.find("contact")
        if contact is None:
            contact = ET.Element("contact")
            root.insert(list(root).index(world) + 1, contact)
        ET.SubElement(contact, "exclude", body1="link5", body2="link7")

    _site(wrist, TOOL_SITE, TOOL_CENTER)
    _camera(wrist, "right", (0.118, -0.052, 0.059), (0.22, 0.0, -0.0235), (0.0, 1.0, 0.0), 75)
    _workspace(world, layout)
    _gun(world, layout)
    _tray(world, layout)

    output_xml.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(output_xml, encoding="utf-8", xml_declaration=True)
    return output_xml
