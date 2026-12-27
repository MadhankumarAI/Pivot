"""Deterministic evacuation simulation for one plan in one world under one parameter set.

Time-stepped (DT_MIN). Cohorts of evacuees depart zone by zone, queue on roads
(capacity-limited), travel (delay by length and speed), and arrive at shelters
(capacity-limited). The fire front reaches zones and roads at times given by
`fire.arrival_times`; people caught there suffer casualties.

Conservation invariant (tested): protected + casualties + stranded == total population.
All randomness comes from one seeded numpy Generator, so (world, plan, params, seed)
always gives the same outcome.
"""

import math
from collections import defaultdict

from typing import Any

import numpy as np
from pydantic import Field

from pivot.airlift import airlift_waves
from pivot.schemas.common import EntityKind, PivotModel
from pivot.schemas.events import FacilityStatus, RoadStatus
from pivot.schemas.strategy import (
    AirliftZone,
    AlertLevel,
    DeployResource,
    EvacuateZone,
    IssueAlert,
    OpenShelter,
    PlanProposal,
    RoadRule,
    SetRoadRule,
)
from pivot.schemas.world import MISSING, WorldState
from pivot.sim.fire import INF, arrival_times
from pivot.sim.params import DT_MIN, RESOURCE_UNIT_COST, SimParams, SimVariant

_STATUS_FACTOR = {
    RoadStatus.OPEN: 1.0,
    RoadStatus.RESTRICTED: 0.6,
    RoadStatus.CONGESTED: 0.5,
    RoadStatus.BLOCKED: 0.0,
}
_CREW_EQUIV = {"fire_crew": 1.0, "helicopter": 3.0, "air_tanker": 4.0}
_ALERT_COMPLIANCE = {None: -0.15, AlertLevel.ADVISORY: -0.05, AlertLevel.WATCH: 0.0, AlertLevel.WARNING: 0.05, AlertLevel.ORDER: 0.1}
_ALERT_RANK = {AlertLevel.ADVISORY: 1, AlertLevel.WATCH: 2, AlertLevel.WARNING: 3, AlertLevel.ORDER: 4}


class SimOutcome(PivotModel):
    total_population: float
    casualties: float
    protected: float
    stranded: float
    sheltered: float
    shelter_overflow: float
    injured: float
    hospital_overload: float
    evacuation_time_min: float
    burned_road_km: float
    burned_facilities: int
    burned_zone_fraction: float
    resource_cost: float
    unnecessary_evacuations: float
    n_evacuating_zones: int
    fire_eta_min: dict[str, float] = Field(default_factory=dict)


def _departure_fraction(tau_min: float, spread: float, variant: SimVariant) -> float:
    """Cumulative share of a cohort that has left tau minutes after the departure start."""
    if tau_min <= 0:
        return 0.0
    if variant is SimVariant.C:  # log-normal departure times: fast start, long tail
        mu, sigma = math.log(1.2 * spread), 0.6
        return min(1.0, max(0.0, 0.5 * (1.0 + math.erf((math.log(tau_min) - mu) / (sigma * math.sqrt(2.0))))))
    centre, scale = (1.0 * spread, spread / 4.0) if variant is SimVariant.A else (1.6 * spread, spread / 3.0)
    f = lambda x: 1.0 / (1.0 + math.exp(-(x - centre) / scale))  # noqa: E731
    f0, finf = f(0.0), 1.0
    return min(1.0, max(0.0, (f(tau_min) - f0) / (finf - f0)))


def simulate(
    world: WorldState,
    proposal: PlanProposal,
    params: SimParams,
    seed: int,
    *,
    trace: list[dict[str, float]] | None = None,
    airlift_log: list[dict[str, Any]] | None = None,
    road_log: list[dict[str, Any]] | None = None,
    arrival_cache: dict[Any, dict[str, float]] | None = None,
) -> SimOutcome:
    """`trace` (one row per time step), `airlift_log` (one row per flown wave) and `road_log` (one row per time step, road and
    group: people waiting to enter, people let in, and the road's limit for the step) are filled in when given; they only observe.

    `arrival_cache`: fire arrival depends on the crews sent and nothing else in the plan, so a caller testing many plans
    under one fixed (world, params, seed) may pass the same dict each time to compute each fire once.
    """
    rng = np.random.default_rng(seed)
    dt = DT_MIN
    n_steps = params.horizon_min // dt
    zones = {z.zone_id: z for z in world.zones}
    roads = {r.road_id: r for r in world.roads}
    shelters = {s.shelter_id: s for s in world.shelters}
    total_pop = float(sum(z.population for z in world.zones))

    # ------------------------------------------------------------ parse the plan
    evacs: dict[str, EvacuateZone] = {}
    rules: dict[str, list[SetRoadRule]] = defaultdict(list)
    alerts: dict[str, list[tuple[int, AlertLevel]]] = defaultdict(list)
    opened: set[str] = set()
    crews: dict[str, list[float]] = {}  # zone -> [crew-equivalents, earliest start]
    airlifts: list[AirliftZone] = []
    resource_cost = 0.0
    for a in proposal.actions:
        if isinstance(a, EvacuateZone):
            evacs.setdefault(a.zone_id, a)
        elif isinstance(a, SetRoadRule):
            rules[a.road_id].append(a)
        elif isinstance(a, IssueAlert):
            for z in a.zone_ids:
                alerts[z].append((a.start_min, a.level))
        elif isinstance(a, AirliftZone):
            airlifts.append(a)
        elif isinstance(a, OpenShelter):
            opened.add(a.shelter_id)
        elif isinstance(a, DeployResource):
            res = world.get_entity(EntityKind.RESOURCE, a.resource_id)
            if res is MISSING:
                continue
            qty = min(a.quantity, res.quantity)
            resource_cost += qty * RESOURCE_UNIT_COST.get(res.resource_type.value, 1.0)
            eq = _CREW_EQUIV.get(res.resource_type.value)
            if eq:
                cur = crews.setdefault(a.target_zone_id, [0.0, float(a.start_min)])
                cur[0] += qty * eq
                cur[1] = min(cur[1], float(a.start_min))

    crew_counts = {z: (int(v[0]), int(v[1])) for z, v in crews.items()}
    crew_key = tuple(sorted(crew_counts.items()))
    arrival = arrival_cache.get(crew_key) if arrival_cache is not None else None
    if arrival is None:
        arrival = arrival_times(world, params, rng, crew_counts)
        if arrival_cache is not None:
            arrival_cache[crew_key] = arrival

    def road_burn_time(r) -> float:
        ts = [arrival.get(z, INF) for z in (r.from_zone_id, r.to_zone_id) if z is not None]
        return min(ts) if ts else INF

    burn_time = {rid: road_burn_time(r) for rid, r in roads.items()}

    # ------------------------------------------------------------------- cohorts
    cohorts = []
    for zid, e in evacs.items():
        if zid not in zones or e.shelter_id not in shelters or any(r not in roads for r in e.route_road_ids):
            continue  # an invalid plan should have been rejected by validation; ignore defensively
        z_alerts = [(s, lv) for s, lv in alerts.get(zid, []) if s <= e.start_min]
        level = max((lv for _, lv in z_alerts), key=lambda lv: _ALERT_RANK[lv], default=None)
        delay = params.alert_delay_min if z_alerts else params.no_alert_delay_min
        comp = min(1.0, max(0.0, params.compliance + _ALERT_COMPLIANCE[level]))
        pop = float(zones[zid].population)
        cohorts.append(
            {
                "zone": zid,
                "legs": [roads[r] for r in e.route_road_ids],
                "shelter": shelters[e.shelter_id],
                "start": e.start_min + delay,
                "evacuees": pop * comp,
                "waiting": pop * comp,
                "departed": 0.0,
                "queue": [0.0] * len(e.route_road_ids),
                "transit": defaultdict(lambda: defaultdict(float)),  # step -> leg -> amount
                "resolved": 0.0,
            }
        )
    evac_zone_cohort = {c["zone"]: c for c in cohorts}

    # airlift: one entry per wave that lifts off before the fire reaches the zone, in time order
    waves: list[dict[str, Any]] = []
    fragile = {zid: float(z.vulnerable_population) for zid, z in zones.items()}  # board first
    willing: dict[str, float] = {}  # zones with no road evacuation: how many agree to board
    for a in airlifts:
        res = world.get_entity(EntityKind.RESOURCE, a.resource_id)
        if a.zone_id not in zones or a.shelter_id not in shelters or res is MISSING:
            continue
        resource_cost += min(a.quantity, res.quantity) * RESOURCE_UNIT_COST.get(res.resource_type.value, 1.0)
        if a.zone_id not in evac_zone_cohort:
            z_alerts = [lv for s, lv in alerts.get(a.zone_id, []) if s <= a.start_min]
            level = max(z_alerts, key=lambda lv: _ALERT_RANK[lv], default=None)
            willing[a.zone_id] = zones[a.zone_id].population * min(1.0, max(0.0, params.compliance + _ALERT_COMPLIANCE[level]))
        for v in airlift_waves(world, a, params.horizon_min):
            if v.pickup_min < arrival.get(a.zone_id, INF):
                waves.append({"action": a, "t0": v.pickup_min, "t1": v.drop_min, "seats": v.seats, "aboard": 0.0, "state": "waiting"})
    waves.sort(key=lambda v: (v["t0"], v["action"].action_id))
    airlifted_done = airlifted_unneeded = 0.0

    stay = {zid: float(z.population) - (evac_zone_cohort[zid]["evacuees"] if zid in evac_zone_cohort else 0.0) for zid, z in zones.items()}
    casualties = stranded = sheltered = overflow = 0.0
    shelter_in: dict[str, float] = defaultdict(float)
    speed_mpm = params.free_speed_kmh * 1000.0 / 60.0 * {SimVariant.A: 1.0, SimVariant.B: 0.8, SimVariant.C: 0.7}[params.variant]
    total_evacuees = sum(c["evacuees"] for c in cohorts)
    evac_done_min = float(params.horizon_min) if total_evacuees > 0 else 0.0
    done_target = 0.9 * total_evacuees
    resolved_total = 0.0
    done_recorded = total_evacuees == 0

    def expose(amount: float, p: float) -> None:
        nonlocal casualties, stranded
        casualties += amount * p
        stranded += amount * (1.0 - p)

    def capacity_persons(road, t_min: float) -> float:
        if t_min >= burn_time[road.road_id]:
            return 0.0
        active = [r for r in rules.get(road.road_id, []) if r.start_min <= t_min and (r.end_min is None or t_min < r.end_min)]
        rule = max(active, key=lambda r: r.start_min).rule if active else None
        base = _STATUS_FACTOR[road.status]
        bg = params.background_traffic
        if rule is None:
            f = base * (1.0 - bg)
        elif rule is RoadRule.CLOSED:
            f = 0.0
        elif rule is RoadRule.EVACUATION_ONLY:
            f = max(base, 1.0)
        elif rule is RoadRule.CONTRAFLOW:
            f = 1.6
        else:  # OPEN
            f = max(base, 0.8) * (1.0 - bg)
        return road.capacity_vph * (dt / 60.0) * params.persons_per_vehicle * f

    last_fire = max((a for a in arrival.values() if a <= params.horizon_min), default=0.0)

    # constants the loop would otherwise recompute every step
    travel_steps = {rid: max(1, math.ceil(r.length_m / speed_mpm / dt)) for rid, r in roads.items()}
    plain_capacity = {rid: capacity_persons(r, -INF) for rid, r in roads.items() if rid not in rules}
    burns_at: dict[int, list[str]] = defaultdict(list)  # step -> zones the fire reaches then
    for zid in zones:
        if arrival.get(zid, INF) <= params.horizon_min:
            burns_at[next(k for k in range(max(1, int(arrival[zid] // dt)), n_steps + 2) if k * dt >= arrival[zid])].append(zid)
    departed_by_tau: dict[float, float] = {}

    # ----------------------------------------------------------------- main loop
    for step in range(1, n_steps + 1):
        t = step * dt

        # 0. airlift: board people still at home, then unload at the shelter (no roads involved)
        for v in waves:
            a = v["action"]
            if v["state"] == "waiting" and t >= v["t0"]:
                c = evac_zone_cohort.get(a.zone_id)
                at_home = c["waiting"] if c is not None else min(stay[a.zone_id], willing[a.zone_id])
                n = min(float(v["seats"]), at_home)
                if c is not None:
                    c["waiting"] -= n
                    c["resolved"] += n
                    resolved_total += n
                else:
                    stay[a.zone_id] -= n
                    willing[a.zone_id] -= n
                first = min(n, fragile[a.zone_id])
                fragile[a.zone_id] -= first
                v["aboard"], v["state"] = n, "flying"
                if arrival.get(a.zone_id, INF) > params.horizon_min:
                    airlifted_unneeded += n
                if airlift_log is not None and n > 0:
                    airlift_log.append({"zone": a.zone_id, "shelter": a.shelter_id, "resource": a.resource_id, "start": a.start_min, "t0": v["t0"], "t1": v["t1"], "people": n, "vulnerable": first})
            if v["state"] == "flying" and t >= v["t1"]:
                v["state"] = "landed"
                n, sh = v["aboard"], shelters[a.shelter_id]
                if n > 0:
                    airlifted_done = float(t)
                if t >= arrival.get(sh.zone_id, INF):
                    expose(n, params.p_casualty_road)
                    continue
                usable = sh.status is FacilityStatus.OPEN or sh.shelter_id in opened
                ok = min(n, max(0.0, sh.capacity - sh.occupancy - shelter_in[sh.shelter_id])) if usable else 0.0
                shelter_in[sh.shelter_id] += ok
                sheltered += ok
                overflow += n - ok
                stranded += n - ok

        # 1. fire reaches zones: everyone still at home is exposed once
        for zid in burns_at.get(step, ()):
            at_home = stay[zid]
            stay[zid] = 0.0
            c = evac_zone_cohort.get(zid)
            if c is not None:
                at_home += c["waiting"]
                c["resolved"] += c["waiting"]
                resolved_total += c["waiting"]
                c["waiting"] = 0.0
            expose(at_home, params.p_casualty_stay)

        # 2. arrivals from road transit
        for c in cohorts:
            arriving = c["transit"].pop(step, None)
            if arriving is None:
                continue
            for leg_idx in sorted(arriving):
                amt = arriving[leg_idx]
                if amt <= 0:
                    continue
                road = c["legs"][leg_idx]
                if t >= burn_time[road.road_id]:  # arrived on a burning road
                    expose(amt, params.p_casualty_road)
                    c["resolved"] += amt
                    resolved_total += amt
                elif leg_idx + 1 < len(c["legs"]):
                    c["queue"][leg_idx + 1] += amt
                else:  # shelter
                    sh = c["shelter"]
                    c["resolved"] += amt
                    resolved_total += amt
                    sh_zone_burn = arrival.get(sh.zone_id, INF)
                    shelter_open = sh.status is FacilityStatus.OPEN or sh.shelter_id in opened
                    if t >= sh_zone_burn:
                        expose(amt, params.p_casualty_road)
                    elif not shelter_open:
                        overflow += amt
                        stranded += amt
                    else:
                        free = max(0.0, sh.capacity - sh.occupancy - shelter_in[sh.shelter_id])
                        ok = min(amt, free)
                        shelter_in[sh.shelter_id] += ok
                        sheltered += ok
                        overflow += amt - ok
                        stranded += amt - ok

        # 3. departures
        for c in cohorts:
            if c["waiting"] <= 0:
                continue
            tau = t - c["start"]
            if tau <= 0:
                continue
            frac = departed_by_tau.get(tau)
            if frac is None:
                frac = departed_by_tau[tau] = _departure_fraction(tau, params.departure_spread_min, params.variant)
            target = c["evacuees"] * frac
            new = min(c["waiting"], max(0.0, target - c["departed"]))
            c["departed"] += new
            c["waiting"] -= new
            c["queue"][0] += new

        # 4. road service: capacity shared proportionally between cohorts on the same road
        by_road: dict[str, list[tuple[dict, int]]] = defaultdict(list)
        for c in cohorts:
            for leg_idx, waiting in enumerate(c["queue"]):
                if waiting > 1e-9:
                    by_road[c["legs"][leg_idx].road_id].append((c, leg_idx))
        for rid, users in by_road.items():
            road = roads[rid]
            if t >= burn_time[rid]:  # queue sits on a burning road
                for c, j in users:
                    expose(c["queue"][j], params.p_casualty_road)
                    c["resolved"] += c["queue"][j]
                    resolved_total += c["queue"][j]
                    c["queue"][j] = 0.0
                continue
            demand = sum(c["queue"][j] for c, j in users)
            cap = plain_capacity[rid] if rid in plain_capacity else capacity_persons(road, t)
            frac = 1.0 if demand <= cap else (cap / demand if demand > 0 else 0.0)
            travel = travel_steps[rid]
            for c, j in users:
                moved = c["queue"][j] * frac
                if road_log is not None:
                    road_log.append({"t": t, "road": rid, "zone": c["zone"], "leg": j, "queue": c["queue"][j], "moved": moved, "cap": cap})
                c["queue"][j] -= moved
                if moved > 0:
                    c["transit"][step + travel][j] += moved

        if not done_recorded and resolved_total >= done_target:
            evac_done_min = float(t)
            done_recorded = True

        if trace is not None:
            moving = sum(sum(c["queue"]) + sum(sum(legs.values()) for legs in c["transit"].values()) for c in cohorts)
            moving += sum(v["aboard"] for v in waves if v["state"] == "flying")
            home = sum(stay.values()) + sum(c["waiting"] for c in cohorts)
            trace.append({"t": t, "casualties": casualties, "safe": sheltered, "moving": moving, "stranded": stranded, "home": home})
        elif (  # nothing left that could change: everyone has left and arrived, and the last fire has passed
            done_recorded
            and t >= last_fire
            and all(v["state"] == "landed" for v in waves)
            and not any(c["waiting"] or any(c["queue"]) or c["transit"] for c in cohorts)
        ):
            break

    # --------------------------------------------------------------- end of horizon
    for c in cohorts:
        stranded += sum(c["queue"]) + sum(sum(legs.values()) for legs in c["transit"].values())
    stranded += sum(v["aboard"] for v in waves if v["state"] == "flying")
    evac_done_min = max(evac_done_min, airlifted_done)
    protected_in_place = sum(stay.values()) + sum(c["waiting"] for c in cohorts)
    protected = sheltered + protected_in_place

    # fire never reached these zones but people were moved anyway
    unnecessary = sum(c["departed"] for c in cohorts if arrival.get(c["zone"], INF) > params.horizon_min) + airlifted_unneeded

    hospitals_beds = sum(h.beds_available for h in world.hospitals if h.status is FacilityStatus.OPEN)
    injured = casualties * params.injured_per_casualty
    burned_roads_km = sum(r.length_m / 1000.0 for rid, r in roads.items() if burn_time[rid] <= params.horizon_min)
    burned_fac = sum(1 for s in world.shelters if arrival.get(s.zone_id, INF) <= params.horizon_min) + sum(
        1 for h in world.hospitals if arrival.get(h.zone_id, INF) <= params.horizon_min
    )
    burned_frac = sum(1 for z in zones if arrival.get(z, INF) <= params.horizon_min) / max(1, len(zones))

    return SimOutcome(
        total_population=total_pop,
        casualties=casualties,
        protected=protected,
        stranded=stranded,
        sheltered=sheltered,
        shelter_overflow=overflow,
        injured=injured,
        hospital_overload=max(0.0, injured - hospitals_beds),
        evacuation_time_min=evac_done_min,
        burned_road_km=burned_roads_km,
        burned_facilities=burned_fac,
        burned_zone_fraction=burned_frac,
        resource_cost=resource_cost,
        unnecessary_evacuations=unnecessary,
        n_evacuating_zones=len(cohorts),
        fire_eta_min={k: (v if v != INF else -1.0) for k, v in arrival.items()},
    )
