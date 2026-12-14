"""Declarative five-part layout. Object origins are the grasp TCPs, in reference base axes."""

import numpy as np
from part_spec import KIT_PART_SPECS, SeatingLevel
from phys_harness import (
    TIER0_RGB_POSITION,
    CapabilityProfile,
    FragilityClass,
    FunnelDecision,
    MateKind,
    MaterialOptical,
    MatingEdge,
    MatingGraph,
    ObjectCard,
    PrimitiveKind,
    SkillProposal,
    Transform3D,
    WorldState,
    certify_proposal,
)
from residual_model import PayloadEnvelope


def build_fascia_gun_kit_task(
    *, include_press: bool = False, capabilities: CapabilityProfile = TIER0_RGB_POSITION
) -> tuple[dict[str, ObjectCard], MatingGraph]:
    """Basic placement does not authorize interference fitting."""
    if include_press and not capabilities.has_wrist_ft:
        raise ValueError("interference requires force sensing")
    pose = Transform3D.from_xyz_yaw
    slots = {k: pose(*v.slot.tray_offset_xy_m, v.slot.slot_z_m) for k, v in KIT_PART_SPECS.items()}
    cards = {
        "foam_tray": ObjectCard(
            "foam_tray",
            FragilityClass.RIGID_TOLERANT,
            MaterialOptical.LOW_CONTRAST,
            "C1",
            (),
            slots,
            PayloadEnvelope(((0.0, 0.0, 0.029, 0.15),)),
        )
    }
    edges = []
    for name, spec in KIT_PART_SPECS.items():
        optical = MaterialOptical.SPECULAR if name == "body" else MaterialOptical.LOW_CONTRAST
        cards[name] = ObjectCard(
            name,
            FragilityClass.RIGID_TIGHT,
            optical,
            "C1",
            (spec.grasp,),
            {"grasp": pose(0, 0, 0)},
            spec.grasp.payload_envelope,
        )
        edges.append(
            MatingEdge(
                f"place_{name}",
                name,
                "foam_tray",
                MateKind.PLACE,
                slots[name],
                0.003,
                3.0,
                0.02,
                0.0,
                prerequisites=(edges[-1].edge_id,) if edges else (),
            )
        )
        if name == "body" and include_press:
            edges.append(
                MatingEdge(
                    "press_body",
                    name,
                    "foam_tray",
                    MateKind.INSERT,
                    slots[name],
                    0.001,
                    1.0,
                    0.003,
                    1.0,
                    interference=True,
                    prerequisites=("place_body",),
                    target_level=SeatingLevel.L2_SEATING_LIKELY,
                )
            )
    return cards, MatingGraph(tuple(cards), tuple(edges))


def certify_kit_proposal(
    proposal: SkillProposal,
    world: WorldState,
    graph: MatingGraph,
    cards: dict[str, ObjectCard],
    limits: np.ndarray,
) -> FunnelDecision:
    edge = graph.edges.get(proposal.edge_id)
    if (
        edge
        and edge.interference
        and (not world.capabilities.has_wrist_ft or proposal.primitive != PrimitiveKind.COMPLIANT_FIT)
    ):
        return FunnelDecision("INTERFERENCE_LOCKED")
    return certify_proposal(proposal, world, graph, cards, limits)
