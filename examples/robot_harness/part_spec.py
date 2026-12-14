"""EP81 and EP8 reference conventions. Lengths in metres, directed yaw in base XY."""

from dataclasses import dataclass
from enum import IntEnum
from types import MappingProxyType

import numpy as np
from residual_model import PayloadEnvelope, vector

# EP81 58 mm top face, not the centroid of the mixed top/bottom legacy annotations.
TOP_RIM_XY_M = (-0.368432, -0.334835)


def body_envelope(gun_to_tool: np.ndarray, centre_height_m: float, *,
                  free_end_xy_m: tuple[float, float] = (.075, 0.)) -> PayloadEnvelope:
    """Mini unit, 2026-12-14 initial_head.jpg. X toward handle, -Y toward nozzle.

    At 22 mm centre height, the end (562,147) and nozzle (480,72)
    project 142 mm apart along the handle. Cross sections of the handle
    give ~21-22 mm radius. Use conservative overlapping spheres, including
    both end faces. These are silhouette estimates, not contact evidence.
    """
    rows = []
    for x0, x1, radius in ((-64, -24, 24), (-24, 35, 23), (35, 75, 23)):
        for x in np.linspace(x0, x1, 9):
            rows.append((x, 0, 0, np.hypot(radius, (x1 - x0) / 16)))
    # Measured transverse values are tool Z, not gun Y. The long nozzle
    # extends along -Y in the gun frame, hence +Z in the vertical grasp.
    for t in np.linspace(0., 1., 17):
        rows.append((-64 - 2 * t, 23 - 82 * t, 0, np.hypot(25, 83 / 32)))
    spheres = np.array(rows) / 1000
    # scene.py origin is already the 75 mm grasp. Only the recorded, tilted
    # grasp differs from the vertical planner's deliberately chosen 75 mm grasp.
    spheres[:, :2] += np.subtract(free_end_xy_m, (.075, 0.))
    spheres[:, 2] += centre_height_m
    spheres[:, :3] = spheres[:, :3] @ gun_to_tool.T
    return PayloadEnvelope(tuple(map(tuple, spheres)))


# EP81 grasp FK R_link7.T @ Rz(-31.5406 deg). The actual demonstration is tilted.
_EP81_GUN_TO_TOOL = np.array([
    [-0.29734417, -0.27382118, -0.91466300],
    [0.92098119, 0.17034545, -0.35039417],
    [0.25175402, -0.94657508, 0.20153293],
])
# In the planner's vertical grasp, tool X points down and Y toward the free end.
# Axis at table + 26 mm per the measured scene, TCP at table + 20 mm.
VERTICAL_BODY = body_envelope(np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]]), 0.006)



@dataclass(frozen=True)
class GraspSpec:
    grasp_id: str
    open_width_m: float
    bite_command_m: float
    observed_width_range_m: tuple[float, float]
    max_width_drift_m: float
    payload_envelope: PayloadEnvelope

    def __post_init__(self) -> None:
        lo, hi = vector(self.observed_width_range_m, 2)
        if (
            not self.grasp_id
            or not 0 < self.bite_command_m < lo < hi < self.open_width_m <= 0.070
            or not 0 < self.max_width_drift_m <= hi - lo
            or not isinstance(self.payload_envelope, PayloadEnvelope)
        ):
            raise ValueError("invalid grasp specification")
        object.__setattr__(self, "observed_width_range_m", (float(lo), float(hi)))


@dataclass(frozen=True)
class SlotSpec:
    """XY relative to the reference rim centroid, in reference base axes. Z is pre-release TCP."""

    slot_id: str
    tray_offset_xy_m: tuple[float, float]
    slot_z_m: float
    requires_orientation: bool

    def __post_init__(self) -> None:
        if not self.slot_id or not np.isfinite(self.slot_z_m) or type(self.requires_orientation) is not bool:
            raise ValueError("invalid slot specification")
        object.__setattr__(self, "tray_offset_xy_m", tuple(vector(self.tray_offset_xy_m, 2)))


@dataclass(frozen=True)
class PartEstimate:
    part_id: str
    center_base_xy: tuple[float, float]
    z_m: float
    yaw_deg: float | None
    orientation_hypotheses: tuple[float, ...]
    ambiguous: bool
    observation_id: str
    source: str

    def __post_init__(self) -> None:
        if (
            self.part_id not in KIT_PART_SPECS
            or type(self.ambiguous) is not bool
            or not all(isinstance(v, str) and v.strip() for v in (self.observation_id, self.source))
            or not np.isfinite(self.z_m)
            or (self.yaw_deg is None and not self.ambiguous)
            or (self.yaw_deg is not None and not np.isfinite(self.yaw_deg))
        ):
            raise ValueError("invalid part estimate")
        guesses = tuple(vector(self.orientation_hypotheses, len(self.orientation_hypotheses)))
        if not self.ambiguous and any(abs((yaw - self.yaw_deg + 180) % 360 - 180) > 1e-5 for yaw in guesses):
            raise ValueError("conflicting orientation hypotheses")
        object.__setattr__(self, "orientation_hypotheses", guesses)
        object.__setattr__(self, "center_base_xy", tuple(vector(self.center_base_xy, 2)))


class SeatingLevel(IntEnum):
    L0_STAGE_VERIFIED = 0
    L1_PLACED = 1
    L2_SEATING_LIKELY = 2
    L3_SEATED_VERIFIED = 3


@dataclass(frozen=True)
class PartSpec:
    part_id: str
    episode: int
    grasp: GraspSpec
    slot: SlotSpec

    def __post_init__(self) -> None:
        if self.part_id != self.slot.slot_id or type(self.episode) is not int or self.episode < 0:
            raise ValueError("invalid reference part or episode")


# TCP-relative link7 spheres are conservative design estimates, not measured CAD.
# EP81 handle/body lengths from mujoco/scene.py; holding window from field validation.
# EP8 f120:156 median pre-open 57.56 mm, f202:258 median held 43.43 mm, f184 bite 40.2 mm.
# EP8 projected stem direction (-52.4 deg) in the f184 link7 frame is (-.354,.888,.293).
# Cover the short stem as well as the uncompressed ball. Width/drift gates need bench validation.
# All five local offsets rebased by (+8.392,+1.335) mm. Preserve the reference
# base-frame coordinates, even when replaying a registration about an older pivot.
PART_SPECS = MappingProxyType(
    {
        "body": PartSpec(
            "body",
            81,
            GraspSpec(
                "handle",
                0.060,
                0.0315,
                (0.036, 0.046),
                0.004,
                # Rz(-yaw) @ (calibrated free end - EP81 grasp FK TCP).
                body_envelope(_EP81_GUN_TO_TOOL, .00294892, free_end_xy_m=(.09153312, -.00630398)),
            ),
            SlotSpec("body", (-0.045018, -0.015225), 0.06133, True),
        ),
        "ball": PartSpec(
            "ball",
            8,
            GraspSpec(
                "sphere",
                0.0576,
                0.0402,
                (0.041, 0.046),
                0.002,
                PayloadEnvelope(
                    (
                        (0.0, 0.0, 0.0, 0.027),
                        (-0.011, 0.028, 0.009, 0.017),
                        (-0.017, 0.043, 0.014, 0.017),
                        (-0.023, 0.057, 0.019, 0.016),
                    )
                ),
            ),
            SlotSpec("ball", (0.021642, -0.004705), 0.06561, True),
        ),
    }
)

# PART_SPECS remains the two-part P1 API. This superset is in assembly order.
# Measured carry widths in mm: EP28 f192:245 9.915–9.977, EP22 f160:280
# 9.948–10.467, EP11 f165:244 17.301–17.367. Gates include a small drift allowance.
# Pre-open and bite from observation.state and action respectively. XY from EP81
# rim-plane pixels (591,237), (517,228), (643,206) relative to the reference centroid.
# Offline clearance offsets (mm) relative to those optical seeds: flat (+8.63,+2.42),
# fork (+10.59,+3.36). Fork and bullet have +8.5/+11.1 mm vertical standoff.
# A collision-free waypoint is not evidence of support. Re-survey before hardware use.
# The link7 sphere unions are engineering estimates from silhouettes, not surveyed CAD.
KIT_PART_SPECS = MappingProxyType(
    {
        **PART_SPECS,
        "flat": PartSpec(
            "flat",
            28,
            GraspSpec(
                "stem",
                0.03660,
                0.00548,
                (0.009, 0.0115),
                0.001,
                PayloadEnvelope(
                    ((0.0, -0.011, 0.0, 0.011), (0.0, 0.0, 0.0, 0.011), (0.0, 0.022, 0.0, 0.022))
                ),
            ),
            SlotSpec("flat", (0.069392, 0.030335), 0.0625, True),
        ),
        "fork": PartSpec(
            "fork",
            22,
            GraspSpec(
                "stem",
                0.03706,
                0.003774,
                (0.009, 0.0115),
                0.001,
                PayloadEnvelope(
                    (
                        (0.0, 0.012, 0.0, 0.011),
                        (0.0, 0.0, 0.0, 0.011),
                        (0.0, -0.013, 0.0, 0.011),
                        *((0.0, y, z, 0.010) for z in (-0.016, 0.016) for y in (-0.014, -0.025, -0.036)),
                    )
                ),
            ),
            SlotSpec("fork", (0.068392, -0.028665), 0.070, True),
        ),
        "bullet": PartSpec(
            "bullet",
            11,
            GraspSpec(
                "barrel",
                0.04704,
                0.01603,
                (0.0165, 0.0185),
                0.0009,
                PayloadEnvelope(tuple((0.0, y, 0.0, 0.012) for y in (-0.020, -0.010, 0.0, 0.010, 0.020))),
            ),
            SlotSpec("bullet", (0.029922, 0.068035), 0.083, True),
        ),
    }
)
