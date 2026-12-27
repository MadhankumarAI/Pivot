"""Helicopter airlift timetable: when each wave lifts off, lands, and how many seats it has.

Pure geometry and arithmetic, shared by the validator (how many people can this plan move?) and the simulator
(who actually boards before the fire arrives), so the two cannot disagree.

Every constant is an ASSUMPTION for a medium utility helicopter working a small town. None is calibrated to an
incident. They are deliberately cautious: an airlift is a last resort for people the roads cannot reach, not a
replacement for driving a town out.
"""

import math
from dataclasses import dataclass

from pivot.schemas.common import EntityKind
from pivot.schemas.strategy import AirliftZone
from pivot.schemas.world import MISSING, WorldState

HELI_SEATS = 10  # passengers per helicopter per sortie
HELI_CRUISE_KMH = 180.0
HELI_MOBILISE_MIN = 15.0  # crew call-out and launch before the first flight
HELI_LOAD_MIN = 8.0  # land, board, lift off
HELI_UNLOAD_MIN = 4.0  # land and unload at the shelter
HELI_MAX_WIND_MS = 20.0  # grounded above this mean wind


@dataclass(frozen=True)
class Wave:
    pickup_min: float  # doors closed at the zone: these people have left
    drop_min: float  # unloaded at the shelter
    seats: int


def airlift_waves(world: WorldState, a: AirliftZone, horizon_min: float) -> list[Wave]:
    """Every wave that can finish inside the horizon, ignoring fire and demand (the callers apply those)."""
    zone = world.get_entity(EntityKind.ZONE, a.zone_id)
    shelter = world.get_entity(EntityKind.SHELTER, a.shelter_id)
    res = world.get_entity(EntityKind.RESOURCE, a.resource_id)
    if zone is MISSING or shelter is MISSING or res is MISSING:
        return []
    if (world.weather.wind_speed_ms or 0.0) > HELI_MAX_WIND_MS:
        return []
    xy = {z.zone_id: (float(z.x_m or 0.0), float(z.y_m or 0.0)) for z in world.zones}
    mpm = HELI_CRUISE_KMH * 1000.0 / 60.0
    hop = math.dist(xy[a.zone_id], xy[shelter.zone_id]) / mpm
    seats = min(a.quantity, res.quantity) * HELI_SEATS
    t = a.start_min + HELI_MOBILISE_MIN + math.dist(xy[res.location_zone_id], xy[a.zone_id]) / mpm
    out: list[Wave] = []
    while seats > 0:
        pickup = t + HELI_LOAD_MIN
        drop = pickup + hop + HELI_UNLOAD_MIN
        if drop > horizon_min:
            break
        out.append(Wave(pickup, drop, seats))
        t = drop + hop
    return out
