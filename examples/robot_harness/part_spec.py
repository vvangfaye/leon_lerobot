"""EP81 and EP8 reference conventions. Lengths in metres, directed yaw in base XY."""

from dataclasses import dataclass
from enum import IntEnum
from types import MappingProxyType

import numpy as np
from residual_model import PayloadEnvelope, vector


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
# Slot XY uses the EP81 rim centroid (-.36004,-.33350) and the round recess near (555,190)
# projected at rim height. This avoids treating the EP8 camera and tray as EP81.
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
                PayloadEnvelope(
                    (
                        (0.0, 0.055, 0.0, 0.052),
                        (0.0, 0.0, 0.0, 0.052),
                        (0.0, -0.060, 0.0, 0.060),
                        (0.0, -0.110, 0.0, 0.092),
                    )
                ),
            ),
            SlotSpec("body", (-0.05341, -0.01656), 0.06133, True),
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
            SlotSpec("ball", (0.01325, -0.00604), 0.06561, True),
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
            SlotSpec("flat", (0.061, 0.029), 0.0625, True),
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
            SlotSpec("fork", (0.060, -0.030), 0.070, True),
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
            SlotSpec("bullet", (0.02153, 0.06670), 0.083, True),
        ),
    }
)
