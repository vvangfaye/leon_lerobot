"""Illustrative dimensions and policy caps for offline tests, not surveyed hardware settings.

Object frames are at the base centre. Grasp payload offsets use the assumed TCP of each grasp.
The full graph treats completion of the brace edge as establishment of continuing support.
"""

from part_spec import GraspSpec, SeatingLevel
from phys_harness import (
    FragilityClass,
    MateKind,
    MaterialOptical,
    MatingEdge,
    MatingGraph,
    ObjectCard,
    Transform3D,
)
from residual_model import PayloadEnvelope

pose = Transform3D.from_xyz_yaw
CERAMIC = FragilityClass.FRAGILE_BRITTLE
GLAZE = MaterialOptical.SPECULAR
PLACED = SeatingLevel.L1_PLACED
LIKELY = SeatingLevel.L2_SEATING_LIKELY
VERIFIED = SeatingLevel.L3_SEATED_VERIFIED


def build_teacup_staging_task() -> tuple[dict[str, ObjectCard], MatingGraph]:
    """Independent single-arm placement proposals. No active pressing or depth claim."""
    tray = ObjectCard(
        "tea_tray",
        FragilityClass.RIGID_TOLERANT,
        MaterialOptical.MATTE,
        "C2",
        (),
        {
            "cup_1": pose(-0.110, -0.090, 0.015),
            "cup_2": pose(0.110, -0.090, 0.015),
            "pot": pose(0.0, 0.065, 0.015),
        },
        PayloadEnvelope(((0.0, 0.0, 0.007, 0.27),)),
    )
    cards = {tray.card_id: tray}
    edges = []
    for index in (1, 2):
        name = f"teacup_{index}"
        grasp = GraspSpec(
            "outer_wall", 0.066, 0.047, (0.050, 0.058), 0.002, PayloadEnvelope(((0.0, 0.0, 0.0, 0.045),))
        )
        cards[name] = ObjectCard(
            name,
            CERAMIC,
            GLAZE,
            "SO(2)",
            (grasp,),
            {"base": pose(0.0, 0.0, 0.0), "rim": pose(0.0, 0.0, 0.055)},
            PayloadEnvelope(((0.0, 0.0, 0.0275, 0.045),)),
        )
        edges.append(
            MatingEdge(
                f"place_{name}",
                name,
                tray.card_id,
                MateKind.PLACE,
                tray.interfaces[f"cup_{index}"],
                0.005,
                180.0,
                0.015,
                0.0,
                target_level=PLACED,
            )
        )
    return cards, MatingGraph(tuple(cards), tuple(edges))


def build_full_tea_set_task() -> tuple[dict[str, ObjectCard], MatingGraph]:
    cards, staging = build_teacup_staging_task()
    tray = cards["tea_tray"]
    pot = ObjectCard(
        "teapot",
        CERAMIC,
        GLAZE,
        "C1",
        (
            GraspSpec(
                "handle",
                0.045,
                0.015,
                (0.018, 0.027),
                0.002,
                PayloadEnvelope(((0.085, 0.0, 0.0, 0.10), (0.18, 0.0, 0.0, 0.045))),
            ),
        ),
        {"mouth": pose(0.008, 0.0, 0.105), "handle": pose(-0.085, 0.0, 0.050)},
        PayloadEnvelope(((0.0, 0.0, 0.055, 0.10), (0.095, 0.0, 0.065, 0.045), (-0.085, 0.0, 0.050, 0.04))),
    )
    lid = ObjectCard(
        "teapot_lid",
        CERAMIC,
        GLAZE,
        "C1",
        (
            GraspSpec(
                "knob", 0.032, 0.012, (0.016, 0.023), 0.001, PayloadEnvelope(((0.025, 0.0, 0.0, 0.050),))
            ),
        ),
        {"seat": pose(0.0, 0.0, 0.0), "knob": pose(0.0, 0.0, 0.025)},
        PayloadEnvelope(((0.0, 0.0, 0.010, 0.050),)),
    )
    cards.update({pot.card_id: pot, lid.card_id: lid})
    seated = pot.interfaces["mouth"] @ lid.interfaces["seat"].inverse()
    edges = (
        *staging.edges.values(),
        MatingEdge(
            "brace",
            pot.card_id,
            tray.card_id,
            MateKind.BRACE,
            tray.interfaces["pot"],
            0.003,
            3.0,
            0.010,
            2.0,
            target_level=SeatingLevel.L0_STAGE_VERIFIED,
        ),
        MatingEdge(
            "align",
            lid.card_id,
            pot.card_id,
            MateKind.COAXIAL_LID,
            seated,
            0.0015,
            2.0,
            0.006,
            1.0,
            prerequisites=("brace",),
            target_level=LIKELY,
        ),
        MatingEdge(
            "twist",
            lid.card_id,
            pot.card_id,
            MateKind.TWIST,
            seated @ pose(0.0, 0.0, 0.0, 15.0),
            0.0015,
            1.0,
            0.004,
            0.8,
            prerequisites=("align",),
            target_level=VERIFIED,
        ),
    )
    return cards, MatingGraph(tuple(cards), edges)
