"""Build simulation-ready worlds from REAL OpenStreetMap geometry and REAL historical weather.

What is real:   road network (classes, names), facility locations/names (hospitals, schools, halls...),
                place names, building footprints, hourly weather (wind, temperature, humidity).
What is derived (assumptions, documented in the datasheet):
                population = census total from OSM's own place tag where present (else buildings x an assumed household size),
                distributed over zones by building density (or road density where buildings are sparsely mapped);
                shelter capacity = OSM `capacity` tag, else a default per amenity type;
                zone = k-means cluster of buildings; inter-zone road capacity from highway class;
                ignition = synthetic, on the upwind periphery (no real fire perimeter is used);
                temporary refuge areas are added when tagged shelter capacity is too small.
A town (zones, roads, facilities) is built once per site; each scenario then varies weather, ignition,
population scale and simulator parameters, as the same town faces different days.
"""

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from pivot.ingest.osm import HIGHWAY_CAPACITY_VPH, SHELTER_CAPACITY_DEFAULT, project_equirectangular
from pivot.ingest.weather import estimate_fuel_moisture_pct
from pivot.realworld.fetch import default_cache, get_osm, get_weather_archive
from pivot.realworld.sites import SITES, Site
from pivot.scenarios.generator import Family, Scenario
from pivot.schemas.common import Domain
from pivot.schemas.events import FacilityStatus, RoadStatus
from pivot.schemas.world import Hospital, Resource, ResourceType, RoadEdge, Shelter, WeatherState, WorldState, Zone
from pivot.sim.params import SimParams

HOUSE_LIKE = {"house", "residential", "detached", "semidetached_house", "terrace", "bungalow", "cabin", "farm", "static_caravan", "house;yes"}
SHELTER_AMENITIES = {"school", "college", "community_centre", "townhall", "shelter"}
MIN_RESIDENTIAL_BUILDINGS = 400
K_RANGE = (8, 16)


class SiteTooSparse(RuntimeError):
    pass


@dataclass(frozen=True)
class SiteModel:
    site: Site
    zones: tuple[Zone, ...]
    roads: tuple[RoadEdge, ...]
    shelters: tuple[Shelter, ...]
    hospitals: tuple[Hospital, ...]
    n_fire_stations: int
    provenance: dict
    stats: dict


def _dwellings(tags: dict) -> float:
    b = tags.get("building", "yes")
    if b in HOUSE_LIKE:
        return 1.0
    if b == "apartments":
        try:
            levels = float(tags.get("building:levels", 3))
        except ValueError:
            levels = 3.0
        return max(4.0, 3.0 * levels)
    if b in ("dormitory", "hotel"):
        return 8.0
    if b == "yes":
        return 0.6  # unlabelled building: probably a dwelling, discounted
    return 0.0


def _kmeans(points: np.ndarray, weights: np.ndarray, k: int, seed: int, iters: int = 30) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centres = [points[int(rng.choice(len(points), p=weights / weights.sum()))]]
    for _ in range(k - 1):  # k-means++ initialisation
        d2 = np.min(((points[:, None, :] - np.array(centres)[None, :, :]) ** 2).sum(axis=2), axis=1)
        w = d2 * weights
        centres.append(points[int(rng.choice(len(points), p=w / w.sum()))])
    c = np.array(centres)
    for _ in range(iters):
        label = np.argmin(((points[:, None, :] - c[None, :, :]) ** 2).sum(axis=2), axis=1)
        new = np.array([np.average(points[label == j], axis=0, weights=weights[label == j]) if (label == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c, atol=1.0):
            break
        c = new
    label = np.argmin(((points[:, None, :] - c[None, :, :]) ** 2).sum(axis=2), axis=1)
    return c, label


def _nearest(centres: np.ndarray, x: float, y: float) -> int:
    return int(np.argmin(((centres - np.array([x, y])) ** 2).sum(axis=1)))


@lru_cache(maxsize=32)
def build_site_model(site_key: str, cache_dir: str | None = None) -> SiteModel:
    cache_dir = str(cache_dir or default_cache())
    site = SITES[site_key]
    osm = get_osm(site, Path(cache_dir))
    lat0, lon0 = site.lat, site.lon
    seed = int(hashlib.sha256(site_key.encode()).hexdigest()[:8], 16)

    # ---- census total from OSM's own place tag (if any)
    census = None
    for e in osm["amenities"][0]["elements"]:
        t = e.get("tags", {})
        if t.get("place") in ("city", "town", "village", "suburb") and t.get("population", "").replace(",", "").isdigit():
            cand = {"population": int(t["population"].replace(",", "")), "date": t.get("population:date"), "source": t.get("source:population"), "name": t.get("name")}
            if census is None or cand["population"] > census["population"]:
                census = cand

    # ---- settlement density: buildings where mapped well, else road vertices (needs a census total)
    pts, wts = [], []
    for e in osm["buildings"][0]["elements"]:
        c = e.get("center")
        if not c:
            continue
        w = _dwellings(e.get("tags", {}))
        if w > 0:
            pts.append(project_equirectangular(c["lon"], c["lat"], lon0, lat0))
            wts.append(w)
    n_res = len(pts)
    est_total: float | None = None
    pop_ratio = None
    if n_res >= MIN_RESIDENTIAL_BUILDINGS:
        P, W = np.array(pts, dtype=float), np.array(wts, dtype=float)
        k = int(min(K_RANGE[1], max(K_RANGE[0], round(n_res / 150))))
        centres, label = _kmeans(P, W, k, seed)
        pop = np.array([W[label == j].sum() * site.persons_per_dwelling for j in range(k)])
        est_total = float(pop.sum())
        pop_basis = "buildings_assumed"
        if census:
            # coverage = how much of the census population the mapped buildings would house. Low coverage means OSM is
            # under-mapped (common), so the official census total wins and buildings only decide WHERE people live.
            pop_ratio = census["population"] / max(est_total, 1.0)
            if pop_ratio >= 0.4:
                pop = pop * pop_ratio
                pop_basis = "census_tag_dasymetric"
            # pop_ratio < 0.4: mapped buildings house >2.5x the census figure, so the tag is probably for a smaller area than our bbox; keep buildings
    else:
        # sparse building coverage (common in parts of India): fall back to road density as the settlement proxy
        if not census:
            raise SiteTooSparse(f"{site_key}: only {n_res} residential-like buildings and no census tag to fall back on")
        rp = []
        for way in osm["roads"][0]["elements"]:
            if way.get("tags", {}).get("highway") in ("residential", "tertiary", "unclassified", "secondary", "primary", "living_street"):
                rp += [project_equirectangular(g["lon"], g["lat"], lon0, lat0) for g in way.get("geometry", [])]
        if len(rp) < 1500:
            raise SiteTooSparse(f"{site_key}: {n_res} buildings and only {len(rp)} road vertices")
        P, W = np.array(rp, dtype=float), np.ones(len(rp))
        k = K_RANGE[1] - 2
        centres, label = _kmeans(P, W, k, seed)
        pop = np.array([census["population"] * (W[label == j].sum() / W.sum()) for j in range(k)])
        pop_basis = "census_tag_roads_proxy"

    # ---- zone names from real OSM place names
    places = []
    for e in osm["amenities"][0]["elements"]:
        t = e.get("tags", {})
        if "place" in t and t.get("name") and "lat" in e:
            places.append((t["name"], project_equirectangular(e["lon"], e["lat"], lon0, lat0)))
    used: set[str] = set()
    names = []
    for j in range(k):
        best = min(places, key=lambda p: (p[1][0] - centres[j, 0]) ** 2 + (p[1][1] - centres[j, 1]) ** 2, default=None)
        nm = best[0] if best and math.hypot(best[1][0] - centres[j, 0], best[1][1] - centres[j, 1]) < 1500 else f"{site.name.split(',')[0]} area {j + 1}"
        while nm in used:
            nm += " II"
        used.add(nm)
        names.append(nm)

    # ---- roads: connect clusters wherever a real way crosses between them
    edges: dict[tuple[int, int], dict] = {}
    for way in osm["roads"][0]["elements"]:
        geom = way.get("geometry")
        hw = way.get("tags", {}).get("highway", "residential").replace("_link", "")
        if not geom or len(geom) < 2:
            continue
        xy = [project_equirectangular(g["lon"], g["lat"], lon0, lat0) for g in geom]
        cl = [_nearest(centres, x, y) for x, y in xy]
        for a, b in zip(cl, cl[1:]):
            if a == b:
                continue
            e = edges.setdefault((min(a, b), max(a, b)), {"cap": 0, "ways": set(), "names": []})
            e["cap"] = max(e["cap"], HIGHWAY_CAPACITY_VPH.get(hw, 400))
            e["ways"].add(way["id"])
            nm = way.get("tags", {}).get("name") or way.get("tags", {}).get("ref")
            if nm:
                e["names"].append(nm)
    # keep the largest connected component of zones
    parent = list(range(k))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in edges:
        parent[find(a)] = find(b)
    comp: dict[int, list[int]] = {}
    for j in range(k):
        if any(j in e for e in edges):
            comp.setdefault(find(j), []).append(j)
    if not comp:
        raise SiteTooSparse(f"{site_key}: no road connections between zones")
    keep = sorted(max(comp.values(), key=lambda c: pop[c].sum()))
    if len(keep) < K_RANGE[0] - 2:
        raise SiteTooSparse(f"{site_key}: connected road network covers only {len(keep)} zones")
    zid = {j: f"Z{i:02d}" for i, j in enumerate(keep)}
    dropped_pop = float(pop.sum() - pop[keep].sum())

    zones = tuple(
        Zone(zone_id=zid[j], name=names[j], x_m=float(centres[j, 0]), y_m=float(centres[j, 1]), population=max(30, int(pop[j])), vulnerable_population=int(pop[j] * 0.12))
        for j in keep
    )
    roads = []
    for n, ((a, b), e) in enumerate(sorted(edges.items())):
        if a not in zid or b not in zid:
            continue
        dist = math.hypot(*(centres[a] - centres[b]))
        cap = int(e["cap"] * (1.0 + 0.25 * min(2, len(e["ways"]) - 1)))
        nm = max(set(e["names"]), key=e["names"].count) if e["names"] else None
        roads.append(RoadEdge(road_id=f"R{n:02d}", name=nm, from_zone_id=zid[a], to_zone_id=zid[b], length_m=max(300.0, dist * 1.25), capacity_vph=cap, status=RoadStatus.OPEN))

    # ---- facilities from OSM tags
    zc = np.array([[z.x_m, z.y_m] for z in zones])
    shelters, hospitals, n_fire = [], [], 0
    for e in osm["amenities"][0]["elements"]:
        t = e.get("tags", {})
        c = e.get("center") or ({"lat": e.get("lat"), "lon": e.get("lon")} if "lat" in e else None)
        if not c or c.get("lat") is None or "place" in t:
            continue
        x, y = project_equirectangular(c["lon"], c["lat"], lon0, lat0)
        zi = _nearest(zc, x, y)
        zone = zones[zi].zone_id
        am = t.get("amenity", "")
        if am == "fire_station":
            n_fire += 1
        elif am in ("hospital", "clinic"):
            try:
                beds = int(t.get("beds", 0)) or (120 if am == "hospital" else 15)
            except ValueError:
                beds = 120 if am == "hospital" else 15
            hospitals.append(Hospital(hospital_id=f"H{len(hospitals):02d}", zone_id=zone, beds_total=beds, beds_available=int(beds * 0.35)))
        elif am in SHELTER_AMENITIES or t.get("leisure") == "sports_centre":
            kind = am or "sports_centre"
            try:
                cap = int(t.get("capacity", 0)) or SHELTER_CAPACITY_DEFAULT.get(kind, 400)
            except ValueError:
                cap = SHELTER_CAPACITY_DEFAULT.get(kind, 400)
            shelters.append(Shelter(shelter_id=f"S{len(shelters):02d}", zone_id=zone, capacity=cap, occupancy=0, status=FacilityStatus.OPEN))

    prov = {"osm_sha256": {k_: v[1] for k_, v in osm.items()}, "overpass_timestamp": osm["roads"][0].get("osm3s", {}).get("timestamp_osm_base")}
    stats = {"population_basis": pop_basis, "population_census_tag": census, "population_estimate_from_buildings": int(est_total) if est_total is not None else None, "census_over_estimate_ratio": round(pop_ratio, 3) if pop_ratio else None, "osm_building_coverage": round(1.0 / pop_ratio, 3) if pop_ratio else None, "residential_buildings": n_res, "zones": len(zones), "roads": len(roads), "population_total": int(sum(z.population for z in zones)), "population_dropped_unconnected": int(dropped_pop), "shelters_tagged": len(shelters), "hospitals_tagged": len(hospitals), "fire_stations": n_fire}
    return SiteModel(site, zones, tuple(roads), tuple(shelters), tuple(hospitals), n_fire, prov, stats)


@lru_cache(maxsize=32)
def _weather_pool(site_key: str, cache_dir: str) -> tuple[list[dict], str]:
    """Daily worst-hour fire-weather observations in the site's fire season, with their danger scores."""
    site = SITES[site_key]
    doc, sha = get_weather_archive(site, cache=Path(cache_dir))
    h = doc["hourly"]
    best: dict[str, dict] = {}
    for i, ts in enumerate(h["time"]):
        t, rh, ws, wd = h["temperature_2m"][i], h["relative_humidity_2m"][i], h["wind_speed_10m"][i], h["wind_direction_10m"][i]
        if None in (t, rh, ws, wd):
            continue
        dt = datetime.fromisoformat(ts)
        local_hour = (dt.hour + site.lon / 15.0) % 24  # local solar time
        if dt.month not in site.fire_months or not (11 <= local_hour <= 18):
            continue
        danger = ws * (1.0 - rh / 100.0) * (1.0 if t > 10 else 0.0)
        day = ts[:10]
        if day not in best or danger > best[day]["danger"]:
            best[day] = {"day": day, "ts": ts, "temp_c": t, "rh": rh, "wind_ms": ws, "wind_from": wd, "danger": danger}
    pool = sorted(best.values(), key=lambda r: -r["danger"])
    return pool, sha


def _pick_weather(site: Site, pool: list[dict], rng: np.random.Generator, seed: int) -> dict:
    if site.event_date and seed % 5 == 0:
        ev = next((r for r in pool if r["day"] == site.event_date), None)
        if ev:
            return {**ev, "documented_event": True}
    top = pool[: max(20, len(pool) // 5)]  # the worst fifth of fire-season days
    return {**top[int(rng.integers(0, len(top)))], "documented_event": False}


def build_site_scenario(site_key: str, seed: int, cache_dir: str | Path | None = None) -> Scenario:
    cache_dir = str(cache_dir or default_cache())
    model = build_site_model(site_key, cache_dir)
    site = model.site
    rng = np.random.default_rng([seed, int(hashlib.sha256(site_key.encode()).hexdigest()[:6], 16)])
    pool, wsha = _weather_pool(site_key, cache_dir)
    wx = _pick_weather(site, pool, rng, seed)
    weather = WeatherState(
        wind_speed_ms=round(min(25.0, wx["wind_ms"]), 1), wind_dir_deg=round(wx["wind_from"] % 360.0, 0) % 360.0, temp_c=round(wx["temp_c"], 1),
        rel_humidity_pct=round(min(100.0, max(0.0, wx["rh"])), 0), fuel_moisture_pct=estimate_fuel_moisture_pct(wx["temp_c"], wx["rh"]),
    )

    scale = float(rng.uniform(0.8, 1.25))  # persons-per-dwelling is an assumption: vary it
    zones = [z.model_copy(update={"population": max(30, int(z.population * scale)), "vulnerable_population": int(z.population * scale * 0.12)}) for z in model.zones]
    # ignition: upwind periphery (the fire approaches with the wind), synthetic location
    xy = np.array([[z.x_m, z.y_m] for z in zones])
    ctr = np.average(xy, axis=0, weights=[z.population for z in zones])
    rel = xy - ctr
    r = np.hypot(rel[:, 0], rel[:, 1])
    outer = np.argsort(-r)[: max(3, len(zones) // 3)]
    from_bearing = math.radians(weather.wind_dir_deg or 0.0)
    ux, uy = math.sin(from_bearing), math.cos(from_bearing)
    score = np.array([math.exp(2.0 * (rel[i, 0] * ux + rel[i, 1] * uy) / max(r[i], 1.0)) for i in outer])
    ign = int(rng.choice(outer, p=score / score.sum()))
    zones[ign] = zones[ign].model_copy(update={"hazard_severity": 0.8})

    roads = list(model.roads)
    for i in range(len(roads)):  # a few road incidents, as in the synthetic generator
        u = rng.random()
        if u < 0.04:
            roads[i] = roads[i].model_copy(update={"status": RoadStatus.BLOCKED})
        elif u < 0.12:
            roads[i] = roads[i].model_copy(update={"status": RoadStatus.CONGESTED})

    shelters = list(model.shelters)
    total_pop = sum(z.population for z in zones)
    if sum(s.capacity for s in shelters) < 0.35 * total_pop:  # add assumed temporary refuge areas far from the fire
        far = np.argsort(-np.hypot(*(xy - xy[ign]).T))[:3]
        for j in far:
            shelters.append(Shelter(shelter_id=f"S{len(shelters):02d}", zone_id=zones[int(j)].zone_id, capacity=int(0.25 * total_pop), occupancy=0, status=FacilityStatus.OPEN))
    resources, rid = [], 0
    crews = int(min(14, max(3, 2 * model.n_fire_stations, total_pop // 3000)))
    big = sorted(zones, key=lambda z: -z.population)
    for rtype, qty, where in ((ResourceType.FIRE_CREW, crews, big[0]), (ResourceType.BUS, int(min(30, max(4, total_pop // 1500))), big[0]), (ResourceType.AMBULANCE, max(2, 3 * len(model.hospitals)), big[min(1, len(big) - 1)])):
        resources.append(Resource(resource_id=f"RES{rid:02d}", resource_type=rtype, quantity=qty, location_zone_id=where.zone_id))
        rid += 1
    if site.country in ("US", "PT", "GR"):
        resources.append(Resource(resource_id=f"RES{rid:02d}", resource_type=ResourceType.HELICOPTER, quantity=int(rng.integers(1, 3)), location_zone_id=big[0].zone_id))

    sid = f"real:{site_key}:{seed}"
    world = WorldState(
        world_state_id=f"WS-{sid}", scenario_id=sid, domain=Domain.WILDFIRE, version=0,
        as_of=datetime.fromisoformat(wx["ts"]).replace(tzinfo=timezone.utc),
        zones=tuple(zones), roads=tuple(roads), shelters=tuple(shelters), hospitals=model.hospitals, resources=tuple(resources), weather=weather,
    )
    params = SimParams(
        base_ros_mpm=float(rng.uniform(12.0, 22.0)), wind_shift_deg_per_hr=float(rng.choice([-1, 1]) * rng.uniform(4.0, 18.0)),
        spread_multiplier=float(np.exp(rng.normal(0, 0.3))), compliance=float(np.clip(rng.normal(0.85, 0.05), 0.6, 0.98)),
        background_traffic=float(np.clip(rng.normal(0.2, 0.06), 0.05, 0.5)),
    )
    return Scenario(scenario_id=sid, family=Family.REAL_WORLD, seed=seed, world=world, params=params)


def scenario_provenance(site_key: str, seed: int, cache_dir: str | Path | None = None) -> dict:
    cache_dir = str(cache_dir or default_cache())
    """Which real raw files and which real weather day a scenario came from."""
    model = build_site_model(site_key, cache_dir)
    pool, wsha = _weather_pool(site_key, cache_dir)
    rng = np.random.default_rng([seed, int(hashlib.sha256(site_key.encode()).hexdigest()[:6], 16)])
    wx = _pick_weather(model.site, pool, rng, seed)
    return {"site": site_key, "osm_sha256": model.provenance["osm_sha256"], "weather_sha256": wsha, "weather_day": wx["ts"], "documented_event": wx["documented_event"], "site_stats": model.stats}
