"""Baseline plan generators (no AI): the B0-B1 rungs and candidate teachers for dataset building.

Each returns a PlanProposal that passes `validate_proposal` (or None when the
world gives no feasible plan of that kind). The `rationale` is a templated
description of the rule used; replace with a frontier-model rationale when
importing teacher plans.
"""

import numpy as np

from pivot.routing import route_length_m, shortest_route
from pivot.schemas.common import EntityKind
from pivot.schemas.events import FacilityStatus
from pivot.schemas.strategy import PlanProposal
from pivot.schemas.world import WorldState
from pivot.sim.fire import arrival_times
from pivot.sim.params import SimParams
from pivot.validation import validate_proposal


def _eta(world: WorldState, params: SimParams | None = None) -> dict[str, float]:
    """Deterministic forecast: mean-parameter fire arrival (no noise)."""
    p = (params or SimParams()).model_copy(update={"spread_noise_sigma": 0.0})
    return arrival_times(world, p, np.random.default_rng(0))


def _alert_action(aid: str, zones: list[str], start: int = 0) -> dict:
    return {"type": "issue_alert", "action_id": aid, "start_min": start, "zone_ids": zones[:50], "level": "order"}


def _finalize(world: WorldState, name: str, rationale: str, actions: list[dict]) -> PlanProposal | None:
    if not actions:
        return None
    try:
        p = PlanProposal.model_validate({"rationale": rationale, "strategy_name": name, "assumptions": [], "actions": actions})
    except Exception:
        return None
    return p if validate_proposal(p, world).ok else None


def _usable_shelters(world: WorldState) -> list:
    return [s for s in world.shelters if s.status is FacilityStatus.OPEN]


def alert_only(world: WorldState, params: SimParams | None = None) -> PlanProposal | None:
    eta = _eta(world, params)
    threatened = [z for z, t in eta.items() if 0 <= t < 480 and t != float("inf")]
    if not threatened:
        threatened = [z.zone_id for z in world.zones][:1]
    return _finalize(world, "Alert only", "Warn every threatened zone and take no further action.", [_alert_action("A1", threatened)])


def nearest_shelter_all_now(world: WorldState, params: SimParams | None = None) -> PlanProposal | None:
    """Evacuate every threatened zone at once to the nearest shelter that still has room."""
    eta = _eta(world, params)
    zones = sorted([z for z in world.zones if 0 <= eta[z.zone_id] < 480], key=lambda z: -z.population)
    free = {s.shelter_id: s.capacity - s.occupancy for s in _usable_shelters(world)}
    actions: list[dict] = [_alert_action("A0", [z.zone_id for z in zones] or [world.zones[0].zone_id])]
    n = 1
    for z in zones:
        options = []
        for s in _usable_shelters(world):
            if free[s.shelter_id] < z.population:
                continue
            route = shortest_route(world, z.zone_id, s.zone_id)
            if route:
                options.append((route_length_m(world, route), s, route))
        if not options:
            continue
        _, s, route = min(options, key=lambda t: t[0])
        free[s.shelter_id] -= z.population
        actions.append({"type": "evacuate_zone", "action_id": f"E{n}", "start_min": 0, "zone_id": z.zone_id, "shelter_id": s.shelter_id, "route_road_ids": route})
        n += 1
    return _finalize(world, "Nearest shelter, all at once", "Evacuate every threatened zone immediately to the nearest shelter with room.", actions)


def eta_staged(world: WorldState, params: SimParams | None = None, *, deploy: bool = True) -> PlanProposal | None:
    """Order zones by fire arrival time, start each early enough to clear, spread load across shelters."""
    eta = _eta(world, params)
    zones = sorted([z for z in world.zones if 0 <= eta[z.zone_id] < 480], key=lambda z: eta[z.zone_id])
    free = {s.shelter_id: s.capacity - s.occupancy for s in _usable_shelters(world)}
    penalty = {zid: max(0.0, 3000.0 - 15.0 * t) for zid, t in eta.items() if t >= 0}
    actions: list[dict] = [_alert_action("A0", [z.zone_id for z in zones] or [world.zones[0].zone_id])]
    n = 1
    used_roads: dict[str, int] = {}
    for z in zones:
        best = None
        for s in _usable_shelters(world):
            if free[s.shelter_id] < z.population:
                continue
            route = shortest_route(world, z.zone_id, s.zone_id, zone_penalty=penalty)
            if not route:
                continue
            # prefer shelters in zones the fire reaches late, then shorter routes
            safety = eta.get(s.zone_id, 0.0)
            safety = 1e4 if safety < 0 else safety
            key = (-min(safety, 600.0), route_length_m(world, route))
            if best is None or key < best[0]:
                best = (key, s, route)
        if best is None:
            continue
        _, s, route = best
        free[s.shelter_id] -= z.population
        travel_min = route_length_m(world, route) / (30_000 / 60)
        start = max(0, int(eta[z.zone_id] - 90 - travel_min - 0.02 * z.population))
        start = min(start, 240)
        actions.append({"type": "evacuate_zone", "action_id": f"E{n}", "start_min": start, "zone_id": z.zone_id, "shelter_id": s.shelter_id, "route_road_ids": route})
        for r in route:
            used_roads[r] = used_roads.get(r, 0) + 1
        n += 1
    for r, count in used_roads.items():
        if count >= 2:
            actions.append({"type": "set_road_rule", "action_id": f"R_{r}", "start_min": 0, "road_id": r, "rule": "evacuation_only"})
    if deploy:
        crews = [r for r in world.resources if r.resource_type.value in ("fire_crew", "helicopter") and r.quantity > 0]
        targets = sorted([z for z in zones if z.population > 0], key=lambda z: -z.population)[: max(1, len(crews))]
        for k, (res, z) in enumerate(zip(crews, targets)):
            actions.append({"type": "deploy_resource", "action_id": f"D{k}", "start_min": 0, "resource_id": res.resource_id, "quantity": res.quantity, "target_zone_id": z.zone_id})
    return _finalize(world, "Fire-arrival staged evacuation", "Order zones by forecast fire arrival, start each early enough to clear, balance shelter load, keep shared roads evacuation-only, and deploy crews to the largest threatened zones.", actions)


def random_valid(world: WorldState, rng: np.random.Generator, tries: int = 12) -> PlanProposal | None:
    """B0: a random plan that passes validation."""
    zones = [z for z in world.zones]
    shelters = _usable_shelters(world)
    if not shelters:
        return None
    for _ in range(tries):
        k = int(rng.integers(1, max(2, len(zones) // 2)))
        chosen = rng.choice(len(zones), size=min(k, len(zones)), replace=False)
        free = {s.shelter_id: s.capacity - s.occupancy for s in shelters}
        actions: list[dict] = []
        for n, zi in enumerate(chosen):
            z = zones[int(zi)]
            s = shelters[int(rng.integers(0, len(shelters)))]
            route = shortest_route(world, z.zone_id, s.zone_id)
            if not route or free[s.shelter_id] < z.population:
                continue
            free[s.shelter_id] -= z.population
            actions.append({"type": "evacuate_zone", "action_id": f"E{n}", "start_min": int(rng.integers(0, 240)), "zone_id": z.zone_id, "shelter_id": s.shelter_id, "route_road_ids": route})
        if rng.random() < 0.5:
            actions.append(_alert_action("A0", [zones[int(i)].zone_id for i in chosen]))
        p = _finalize(world, "Random valid plan", "Randomly chosen zones, shelters and start times.", actions)
        if p is not None:
            return p
    return None


def baseline_candidates(world: WorldState, rng: np.random.Generator, n_random: int = 3, params: SimParams | None = None) -> list[PlanProposal]:
    out: list[PlanProposal] = []
    for fn in (alert_only, nearest_shelter_all_now, eta_staged, lambda w, p: eta_staged(w, p, deploy=False)):
        p = fn(world, params)
        if p is not None:
            out.append(p)
    for _ in range(n_random):
        p = random_valid(world, rng)
        if p is not None:
            out.append(p)
    return out


