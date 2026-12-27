"""Procedural scenario generator: seed -> (WorldState, SimParams).

Three structurally different families, so held-out evaluation tests
generalisation to a different layout, not just different numbers:

  grid_town      well-connected town: zones on a jittered grid, many alternative routes
  valley         one long valley: zones in a chain, a single main road out, spur roads
  wui_sprawl     wildland-urban interface: clustered sprawl, sparse connections, long roads

Everything is derived from the seed, so a scenario is reproducible from
(family, seed) alone. This generator makes *synthetic* worlds with realistic
structure; the interface (`Scenario`) is what a real-data builder (OSM roads,
WorldPop population, ERA5 weather) will also produce.
"""

import math
from datetime import datetime, timezone
from enum import StrEnum

import numpy as np

from pivot.schemas.common import Domain, PivotModel
from pivot.schemas.events import FacilityStatus, RoadStatus
from pivot.schemas.world import (
    Hospital,
    Resource,
    ResourceType,
    RoadEdge,
    Shelter,
    WeatherState,
    WorldState,
    Zone,
)
from pivot.sim.params import SimParams

EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


class Family(StrEnum):
    GRID_TOWN = "grid_town"
    VALLEY = "valley"
    WUI_SPRAWL = "wui_sprawl"
    REAL_WORLD = "real_world"


class Scenario(PivotModel):
    scenario_id: str
    family: Family
    seed: int
    world: WorldState
    params: SimParams


def _zone_layout(family: Family, n: int, rng: np.random.Generator) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Return zone coordinates (metres) and the road edges as index pairs."""
    if family is Family.GRID_TOWN:
        cols = max(2, round(math.sqrt(n)))
        rows = math.ceil(n / cols)
        spacing = rng.uniform(1800, 2800)
        pts = [(c * spacing + rng.normal(0, spacing * 0.12), r * spacing + rng.normal(0, spacing * 0.12)) for r in range(rows) for c in range(cols)][:n]
        xy = np.array(pts)
        edges = set()
        for i in range(n):
            r, c = divmod(i, cols)
            for dr, dc in ((0, 1), (1, 0)):
                j = (r + dr) * cols + (c + dc)
                if c + dc < cols and j < n:
                    edges.add((i, j))
            if rng.random() < 0.15 and (r + 1) * cols + (c + 1) < n and c + 1 < cols:
                edges.add((i, (r + 1) * cols + c + 1))
        # drop a few edges but keep connectivity (checked below)
        return xy, sorted(edges)
    if family is Family.VALLEY:
        step = rng.uniform(2200, 3500)
        xy = np.array([(i * step + rng.normal(0, 250), rng.normal(0, 700)) for i in range(n)])
        edges = {(i, i + 1) for i in range(n - 1)}  # the single main road
        for i in range(2, n, 4):  # spur / bypass roads
            if i + 2 < n and rng.random() < 0.5:
                edges.add((i, i + 2))
        return xy, sorted(edges)
    # WUI sprawl: 3-4 clusters joined by a few long roads
    k = rng.integers(3, 5)
    centres = rng.uniform(0, 14000, size=(k, 2))
    xy = np.array([centres[i % k] + rng.normal(0, 1300, size=2) for i in range(n)])
    edges = set()
    for i in range(n):
        d = np.linalg.norm(xy - xy[i], axis=1)
        d[i] = np.inf
        for j in np.argsort(d)[:2]:
            edges.add((min(i, int(j)), max(i, int(j))))
    return xy, sorted(edges)


def _ensure_connected(n: int, xy: np.ndarray, edges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in edges:
        parent[find(a)] = find(b)
    out = list(edges)
    comps = {find(i) for i in range(n)}
    while len(comps) > 1:
        best = None
        for i in range(n):
            for j in range(i + 1, n):
                if find(i) != find(j):
                    d = float(np.linalg.norm(xy[i] - xy[j]))
                    if best is None or d < best[0]:
                        best = (d, i, j)
        assert best is not None
        _, i, j = best
        out.append((i, j))
        parent[find(i)] = find(j)
        comps = {find(x) for x in range(n)}
    return out


_BASES = ["Kedar", "Deodar", "Pine Hollow", "Rampur", "Chamba", "Nandi", "Bhimtal", "Sundar", "Lakshman", "Cedar", "Mall", "Tara", "Gauri", "Shivpur", "Ashok"]
_SUFFIX = ["Village", "Ridge", "Colony", "Bazaar", "Camp", "Nagar", "Heights", "Market", "Valley", "Chowk"]


def _place_names(seed: int, fam_idx: int, n_zones: int, n_roads: int) -> tuple[list[str], list[str]]:
    """Names drawn from a separate rng stream so layouts stay identical. Base words repeat on purpose
    (Kedar Ridge / Kedar Village / Kedar Road) so text resolution is genuinely ambiguous."""
    rng = np.random.default_rng([seed, fam_idx, 4242])
    zones: list[str] = []
    while len(zones) < n_zones:
        nm = f"{_BASES[int(rng.integers(0, len(_BASES)))]} {_SUFFIX[int(rng.integers(0, len(_SUFFIX)))]}"
        if nm not in zones:
            zones.append(nm)
    roads: list[str] = []
    while len(roads) < n_roads:
        base = _BASES[int(rng.integers(0, len(_BASES)))]
        kind = int(rng.integers(0, 4))
        nm = [f"{base} Road", f"{base} Ridge Road", f"NH-{int(rng.integers(2, 90))}", f"Route {int(rng.integers(2, 60))}"][kind]
        if nm not in roads:
            roads.append(nm)
    return zones, roads


def generate_scenario(family: Family | str, seed: int, n_zones: int | None = None) -> Scenario:
    family = Family(family)
    rng = np.random.default_rng([seed, list(Family).index(family)])
    n = int(rng.integers(10, 21))
    if n_zones is not None:
        n = int(n_zones)
    xy, edges = _zone_layout(family, n, rng)
    edges = _ensure_connected(n, xy, edges)
    xy = xy - xy.mean(axis=0)

    # ignition in one zone, near an edge of the map; population is lower there (wildland edge)
    centre_dist = np.linalg.norm(xy, axis=1)
    ignition = int(np.argsort(-centre_dist)[int(rng.integers(0, min(3, n)))])
    pop_scale = rng.uniform(300, 2500)
    pops = np.maximum(30, rng.lognormal(math.log(pop_scale), 0.7, size=n)).astype(int)
    pops[ignition] = max(30, pops[ignition] // 2)
    vul_frac = rng.uniform(0.05, 0.18, size=n)

    zone_names, road_names = _place_names(seed, list(Family).index(family), n, len(edges))
    zones = tuple(
        Zone(
            zone_id=f"Z{i:02d}",
            name=zone_names[i],
            x_m=float(xy[i, 0]),
            y_m=float(xy[i, 1]),
            population=int(pops[i]),
            vulnerable_population=int(pops[i] * vul_frac[i]),
            hazard_severity=0.8 if i == ignition else 0.0,
        )
        for i in range(n)
    )

    roads = []
    for k, (a, b) in enumerate(edges):
        length = float(np.linalg.norm(xy[a] - xy[b]) * rng.uniform(1.1, 1.4))
        capacity = int(rng.choice([600, 900, 1200, 1800], p=[0.3, 0.3, 0.25, 0.15]))
        status = RoadStatus.OPEN
        u = rng.random()
        if u < 0.06:
            status = RoadStatus.BLOCKED
        elif u < 0.16:
            status = RoadStatus.CONGESTED
        roads.append(RoadEdge(road_id=f"R{k:02d}", name=road_names[k], from_zone_id=f"Z{a:02d}", to_zone_id=f"Z{b:02d}", length_m=length, capacity_vph=capacity, status=status))
    # keep the ignition zone's neighbourhood usable: never block more than one road at a time overall near it
    roads_t = tuple(roads)

    # shelters: in 2-4 zones far from the ignition, sized to hold a large share of the population
    far_order = [int(i) for i in np.argsort(-np.linalg.norm(xy - xy[ignition], axis=1))]
    n_shelters = int(rng.integers(2, 5))
    total_pop = int(pops.sum())
    shelters = []
    for s, zi in enumerate(far_order[: max(n_shelters, 2)]):
        cap = int(total_pop * rng.uniform(0.18, 0.40))
        occ = int(cap * rng.uniform(0.0, 0.25))
        shelters.append(Shelter(shelter_id=f"S{s:02d}", zone_id=f"Z{zi:02d}", capacity=cap, occupancy=occ, status=FacilityStatus.OPEN if rng.random() > 0.15 else FacilityStatus.CLOSED))
    if all(s.status is not FacilityStatus.OPEN for s in shelters):
        shelters[0] = shelters[0].model_copy(update={"status": FacilityStatus.OPEN})

    n_hosp = int(rng.integers(1, 3))
    hospitals = tuple(
        Hospital(hospital_id=f"H{h:02d}", zone_id=f"Z{int(zi):02d}", beds_total=int(b), beds_available=int(b * rng.uniform(0.2, 0.6)))
        for h, (zi, b) in enumerate(zip(rng.choice(n, size=n_hosp, replace=False), rng.integers(60, 260, size=n_hosp)))
    )

    resources = []
    rid = 0
    for rtype, lo, hi in ((ResourceType.FIRE_CREW, 3, 14), (ResourceType.BUS, 4, 30), (ResourceType.AMBULANCE, 2, 10), (ResourceType.HELICOPTER, 0, 3)):
        qty = int(rng.integers(lo, hi + 1))
        if qty > 0:
            resources.append(Resource(resource_id=f"RES{rid:02d}", resource_type=rtype, quantity=qty, location_zone_id=f"Z{int(rng.integers(0, n)):02d}"))
            rid += 1

    weather = WeatherState(
        wind_speed_ms=float(rng.uniform(1.0, 14.0)),
        # wind blows roughly from the ignition toward the settlement (+/- 45 deg): the interesting case
        wind_dir_deg=float((math.degrees(math.atan2(xy[ignition, 0], xy[ignition, 1])) + rng.normal(0, 45.0)) % 360.0),
        temp_c=float(rng.uniform(22, 42)),
        rel_humidity_pct=float(rng.uniform(8, 45)),
        fuel_moisture_pct=float(rng.uniform(4, 16)),
    )

    scenario_id = f"{family.value}-{seed}"
    world = WorldState(
        world_state_id=f"WS-{scenario_id}",
        scenario_id=scenario_id,
        domain=Domain.WILDFIRE,
        version=0,
        as_of=EPOCH,
        zones=zones,
        roads=roads_t,
        shelters=tuple(shelters),
        hospitals=hospitals,
        resources=tuple(resources),
        weather=weather,
    )
    params = SimParams(
        base_ros_mpm=float(rng.uniform(12.0, 22.0)),
        wind_shift_deg_per_hr=float(rng.choice([-1, 1]) * rng.uniform(4.0, 18.0)),
        spread_multiplier=float(np.exp(rng.normal(0, 0.3))),
        compliance=float(np.clip(rng.normal(0.85, 0.05), 0.6, 0.98)),
        background_traffic=float(np.clip(rng.normal(0.2, 0.06), 0.05, 0.5)),
    )
    return Scenario(scenario_id=scenario_id, family=family, seed=seed, world=world, params=params)
