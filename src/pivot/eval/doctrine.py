"""Rule-based "doctrine" audit: is this plan logically sound for THIS world, independent of any score?

Each check is a plain, explainable rule drawn from basic evacuation practice. It uses only the world and the
nominal fire forecast (the same one the model sees), so a plan is judged on whether it makes sense given what
was known at that moment. Results are True (pass), False (fail) or None (not applicable here).

  threatened_zones_addressed        every zone the forecast says the fire reaches is evacuated or at least alerted
  departs_before_fire_arrival       every evacuation of a threatened zone starts before the fire reaches that zone
  routes_clear_of_fire_in_time      no route road burns before the evacuees could be through it
  shelters_not_overrun_by_fire      no shelter's zone is reached by fire before the evacuees arrive
  resources_sent_to_threatened_zones  crews/helicopters go only to zones the forecast says are threatened
  no_needless_evacuation            at most 25% of the evacuated population comes from zones the fire never reaches
  capacity_and_status_respected     the deterministic validator finds no error (ids exist, shelters open and big enough, ...)
"""

import math

from pivot.baselines import _eta
from pivot.schemas.strategy import DeployResource, EvacuateZone, IssueAlert, PlanProposal
from pivot.sim import SimParams
from pivot.validation import validate_proposal

CHECKS = (
    "capacity_and_status_respected",
    "threatened_zones_addressed",
    "departs_before_fire_arrival",
    "routes_clear_of_fire_in_time",
    "shelters_not_overrun_by_fire",
    "resources_sent_to_threatened_zones",
    "no_needless_evacuation",
)


def doctrine_audit(world, params: SimParams, plan: PlanProposal) -> dict[str, bool | None]:
    eta = _eta(world, params)
    horizon = params.horizon_min
    threatened = {z for z, t in eta.items() if 0 <= t < horizon}
    roads = {r.road_id: r for r in world.roads}
    shelters = {s.shelter_id: s for s in world.shelters}
    pop = {z.zone_id: z.population for z in world.zones}
    speed = params.free_speed_kmh * 1000.0 / 60.0
    evac = [a for a in plan.actions if isinstance(a, EvacuateZone)]
    alerts = {z for a in plan.actions if isinstance(a, IssueAlert) for z in a.zone_ids}
    evac_zones = {a.zone_id for a in evac}
    out: dict[str, bool | None] = {}

    out["capacity_and_status_respected"] = validate_proposal(plan, world).ok
    out["threatened_zones_addressed"] = all(z in evac_zones or z in alerts for z in threatened) if threatened else None

    late = [a for a in evac if a.zone_id in threatened]
    out["departs_before_fire_arrival"] = all(a.start_min < eta[a.zone_id] for a in late) if late else None

    route_ok, n_roads, shelter_ok = True, 0, True
    for a in evac:
        t = a.start_min + params.alert_delay_min
        for rid in a.route_road_ids:
            r = roads.get(rid)
            if r is None:
                continue
            t += r.length_m / speed
            burn = min((eta.get(z, math.inf) for z in (r.from_zone_id, r.to_zone_id) if z), default=math.inf)
            n_roads += 1
            if 0 <= burn < t:
                route_ok = False
        s = shelters.get(a.shelter_id)
        if s is not None:
            sb = eta.get(s.zone_id, math.inf)
            if 0 <= sb < t:
                shelter_ok = False
    out["routes_clear_of_fire_in_time"] = route_ok if n_roads else None
    out["shelters_not_overrun_by_fire"] = shelter_ok if evac else None

    deploys = [a for a in plan.actions if isinstance(a, DeployResource)]
    out["resources_sent_to_threatened_zones"] = all(a.target_zone_id in threatened for a in deploys) if deploys and threatened else None

    ev_pop = sum(pop.get(z, 0) for z in evac_zones)
    needless = sum(pop.get(z, 0) for z in evac_zones if z not in threatened)
    out["no_needless_evacuation"] = (needless <= 0.25 * ev_pop) if ev_pop else None
    return out
