"""Realistic changes that arrive after a plan is made: the 'delta' of the replan task."""

import numpy as np

from pivot.baselines import _eta
from pivot.schemas.events import (
    FacilityStatus,
    HazardObservation,
    HazardType,
    RoadStatus,
    RoadStatusUpdate,
    ShelterStatusUpdate,
    WeatherObservation,
)
from pivot.schemas.strategy import EvacuateZone, PlanProposal
from pivot.schemas.world import WorldState
from pivot.sim import SimParams
from pivot.world import ApplyStatus, apply_event

KINDS = ("road_blocked", "shelter_full", "shelter_closed", "wind_shift", "fire_jump", "road_congested")


def sample_payloads(world: WorldState, plan: PlanProposal | None, rng: np.random.Generator) -> list:
    """One or two plausible new facts. Biased toward things that touch the current plan."""
    routes = [r for a in (plan.actions if plan else ()) if isinstance(a, EvacuateZone) for r in a.route_road_ids]
    used_shelters = [a.shelter_id for a in (plan.actions if plan else ()) if isinstance(a, EvacuateZone)]
    out = []
    for _ in range(int(rng.choice([1, 1, 2]))):
        kind = str(rng.choice(KINDS, p=[0.28, 0.15, 0.10, 0.17, 0.18, 0.12]))
        if kind in ("road_blocked", "road_congested"):
            pool = routes if routes and rng.random() < 0.7 else [r.road_id for r in world.roads]
            rid = str(rng.choice(pool))
            out.append(RoadStatusUpdate(road_id=rid, status=RoadStatus.BLOCKED if kind == "road_blocked" else RoadStatus.CONGESTED))
        elif kind in ("shelter_full", "shelter_closed"):
            pool = used_shelters if used_shelters and rng.random() < 0.7 else [s.shelter_id for s in world.shelters]
            sid = str(rng.choice(pool))
            out.append(ShelterStatusUpdate(shelter_id=sid, status=FacilityStatus.FULL if kind == "shelter_full" else FacilityStatus.CLOSED))
        elif kind == "wind_shift":
            w = world.weather
            d = ((w.wind_dir_deg or 270.0) + float(rng.choice([-1, 1]) * rng.uniform(60, 130))) % 360.0
            deg = float(round(d, 0) % 360.0)
            deg = 0.0 if deg >= 360.0 else deg
            out.append(WeatherObservation(wind_dir_deg=deg, wind_speed_ms=round(min(20.0, (w.wind_speed_ms or 4.0) * float(rng.uniform(1.0, 1.6))), 1)))
        else:
            quiet = [z.zone_id for z in world.zones if z.hazard_severity == 0]
            if quiet:
                out.append(HazardObservation(hazard_type=HazardType.SPOT_FIRE, zone_id=str(rng.choice(quiet)), severity=0.7))
    return out


def apply_all(world: WorldState, payloads: list) -> tuple[WorldState, list]:
    from pivot.tasks.common import make_event

    changes = []
    for i, p in enumerate(payloads):
        r = apply_event(world, make_event(p, world, i))
        if r.status is ApplyStatus.APPLIED:
            world = r.world
            changes += list(r.changes)
    return world, changes


def render_changes(world0: WorldState, world1: WorldState, changes: list, params: SimParams) -> str:
    """CHANGES block: what the reducer changed, plus forecast zones whose fire arrival moved by > 10 min."""
    lines = ["CHANGES"]
    for c in changes:
        old = getattr(c.old, "value", c.old)
        new = getattr(c.new, "value", c.new)
        lines.append(f"{c.entity_kind.value} {c.entity_id} {c.attribute} {old}->{new}")
    e0, e1 = _eta(world0, params), _eta(world1, params)
    for z in world1.zones:
        a = -1 if e0[z.zone_id] == float("inf") else round(e0[z.zone_id])
        b = -1 if e1[z.zone_id] == float("inf") else round(e1[z.zone_id])
        if (a < 0) != (b < 0) or (a >= 0 and abs(a - b) > 10):
            lines.append(f"forecast zone {z.zone_id} fire_eta_min {a}->{b}")
    return "\n".join(lines)
