"""Operations-research baseline: capacity-aware optimal zone-to-shelter assignment.

Classic evacuation formulation: a min-cost flow (transportation problem) from threatened
zones to shelters. Supply = population of each threatened zone, demand capacity = each
open shelter's free capacity, arc cost = route length plus a penalty for shelters the fire
will reach soon. Solved exactly with Google OR-Tools (SimpleMinCostFlow, Apache-2.0).

The flow is fractional (a zone may split across shelters); a plan assigns each zone to ONE
shelter, so each zone goes to the shelter carrying most of its flow, then capacity is repaired
greedily. Start times use the same fire-arrival-staged rule as the heuristic, so the only
difference from `eta_staged` is the assignment, which makes the comparison attributable.

Caveat (also in the literature): optimal for a fixed forecast. Wildfire roads fail over time,
so this is a strong baseline, not a guaranteed optimum of the real problem.
"""

from ortools.graph.python import min_cost_flow

from pivot.baselines import _alert_action, _eta, _finalize, _usable_shelters
from pivot.routing import route_length_m, shortest_route
from pivot.schemas.strategy import PlanProposal
from pivot.schemas.world import WorldState
from pivot.sim.params import SimParams

UNIT = 10  # persons per flow unit (keeps the integer program small)
UNSERVED_COST = 10_000_000


def or_assignment(world: WorldState, params: SimParams | None = None, *, deploy: bool = True, start_mode: str = "eta", risk_weight: float = 2.0) -> PlanProposal | None:
    """start_mode: 'eta' staged by forecast fire arrival, or 'now' (everyone leaves immediately)."""
    eta = _eta(world, params)
    zones = [z for z in world.zones if 0 <= eta[z.zone_id] < 480]
    shelters = [s for s in _usable_shelters(world) if s.capacity - s.occupancy > 0]
    if not zones or not shelters:
        return None
    penalty = {zid: max(0.0, 3000.0 - 15.0 * t) for zid, t in eta.items() if t >= 0}

    routes: dict[tuple[str, str], list[str]] = {}
    for z in zones:
        for s in shelters:
            r = shortest_route(world, z.zone_id, s.zone_id, zone_penalty=penalty)
            if r:
                routes[(z.zone_id, s.shelter_id)] = r
    if not routes:
        return None

    # node ids: 0 source, 1..Z zones, Z+1..Z+S shelters, then sink, then 'unserved' sink
    nz, ns = len(zones), len(shelters)
    zi = {z.zone_id: 1 + i for i, z in enumerate(zones)}
    si = {s.shelter_id: 1 + nz + j for j, s in enumerate(shelters)}
    sink = 1 + nz + ns  # one sink: shelters feed it at cost 0, overflow (unserved) feeds it at a prohibitive cost
    mcf = min_cost_flow.SimpleMinCostFlow()
    supply = {z.zone_id: max(1, round(z.population / UNIT)) for z in zones}
    arc_of: dict[tuple[str, str], int] = {}
    for (zid, sid), r in routes.items():
        shelter_zone = next(s.zone_id for s in shelters if s.shelter_id == sid)
        eta_s = eta.get(shelter_zone, 0.0)
        eta_s = 1e4 if eta_s < 0 or eta_s == float("inf") else eta_s
        cost = int(route_length_m(world, r) / 10.0 + max(0.0, 240.0 - min(eta_s, 240.0)) * risk_weight)
        arc_of[(zid, sid)] = mcf.add_arc_with_capacity_and_unit_cost(zi[zid], si[sid], supply[zid], cost)
    for z in zones:
        mcf.add_arc_with_capacity_and_unit_cost(zi[z.zone_id], sink, supply[z.zone_id], UNSERVED_COST)
    for s in shelters:
        mcf.add_arc_with_capacity_and_unit_cost(si[s.shelter_id], sink, max(0, (s.capacity - s.occupancy) // UNIT), 0)
    total = sum(supply.values())
    mcf.set_node_supply(0, 0)
    for z in zones:
        mcf.set_node_supply(zi[z.zone_id], supply[z.zone_id])
    mcf.set_node_supply(sink, -total)  # always feasible: any zone can overflow straight to the sink
    if mcf.solve() != mcf.OPTIMAL:
        return None

    flow = {(zid, sid): mcf.flow(a) for (zid, sid), a in arc_of.items()}
    free = {s.shelter_id: s.capacity - s.occupancy for s in shelters}
    assign: dict[str, str] = {}
    for z in sorted(zones, key=lambda z: -z.population):  # greedy repair for the one-shelter-per-zone rule
        options = sorted(((flow.get((z.zone_id, s.shelter_id), 0), s.shelter_id) for s in shelters if (z.zone_id, s.shelter_id) in routes), reverse=True)
        for _, sid in options:
            if free[sid] >= z.population:
                assign[z.zone_id] = sid
                free[sid] -= z.population
                break

    actions: list[dict] = [_alert_action("A0", [z.zone_id for z in zones])]
    used: dict[str, int] = {}
    for n, z in enumerate(sorted(zones, key=lambda z: eta[z.zone_id]), start=1):
        sid = assign.get(z.zone_id)
        if sid is None:
            continue
        route = routes[(z.zone_id, sid)]
        travel_min = route_length_m(world, route) / (30_000 / 60)
        start = 0 if start_mode == "now" else min(240, max(0, int(eta[z.zone_id] - 90 - travel_min - 0.02 * z.population)))
        actions.append({"type": "evacuate_zone", "action_id": f"E{n}", "start_min": start, "zone_id": z.zone_id, "shelter_id": sid, "route_road_ids": route})
        for r in route:
            used[r] = used.get(r, 0) + 1
    for r, count in used.items():
        if count >= 2:
            actions.append({"type": "set_road_rule", "action_id": f"R_{r}", "start_min": 0, "road_id": r, "rule": "evacuation_only"})
    if deploy:
        crews = [r for r in world.resources if r.resource_type.value in ("fire_crew", "helicopter") and r.quantity > 0]
        targets = sorted(zones, key=lambda z: -z.population)[: max(1, len(crews))]
        for k, (res, z) in enumerate(zip(crews, targets)):
            actions.append({"type": "deploy_resource", "action_id": f"D{k}", "start_min": 0, "resource_id": res.resource_id, "quantity": res.quantity, "target_zone_id": z.zone_id})
    name = "OR assignment, leave now" if start_mode == "now" else "OR assignment, staged"
    why = "Assign threatened zones to shelters by solving a min-cost flow over route length, shelter capacity and fire exposure, then " + ("start every evacuation immediately." if start_mode == "now" else "stage departures by forecast fire arrival.")
    return _finalize(world, name, why, actions)


