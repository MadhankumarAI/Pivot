"""Offline tests for the real-geometry builder: a hand-made Overpass-shaped fixture, no network."""

import json
import math

import numpy as np
import pytest

from pivot.realworld import builder
from pivot.realworld.sites import SITES, Site
from pivot.schemas.world import WorldState

LAT0, LON0 = 30.0, 78.0
SITE = Site("fixture_in", "Fixture Town", "IN", LAT0, LON0, 0.03, 0.035, "train", (4, 5, 6), 4.0)


def _xy(i, j):
    return LAT0 + (i - 2) * 0.012, LON0 + (j - 2) * 0.014


def _fixture():
    rng = np.random.default_rng(1)
    buildings = []
    for i in range(5):
        for j in range(5):
            lat, lon = _xy(i, j)
            for _ in range(60):
                buildings.append({"type": "way", "id": len(buildings) + 1, "center": {"lat": lat + rng.normal(0, 0.002), "lon": lon + rng.normal(0, 0.002)}, "tags": {"building": "house"}})
    roads = []
    wid = 1000
    for i in range(5):
        for j in range(5):
            for di, dj in ((0, 1), (1, 0)):
                if i + di < 5 and j + dj < 5:
                    (la, lo), (lb, ob) = _xy(i, j), _xy(i + di, j + dj)
                    wid += 1
                    roads.append({"type": "way", "id": wid, "tags": {"highway": "secondary", "name": f"Road {wid}"}, "geometry": [{"lat": la, "lon": lo}, {"lat": (la + lb) / 2, "lon": (lo + ob) / 2}, {"lat": lb, "lon": ob}]})
    amen = [
        {"type": "node", "id": 1, "lat": LAT0, "lon": LON0, "tags": {"place": "town", "name": "Fixture Town", "population": "9000", "population:date": "2011", "source:population": "Census of India"}},
        {"type": "node", "id": 2, "lat": LAT0 + 0.005, "lon": LON0, "tags": {"amenity": "hospital", "name": "Fixture Hospital", "beds": "80"}},
        {"type": "node", "id": 3, "lat": LAT0 - 0.012, "lon": LON0, "tags": {"amenity": "school", "name": "Fixture School", "capacity": "900"}},
        {"type": "node", "id": 4, "lat": LAT0 + 0.012, "lon": LON0 + 0.014, "tags": {"amenity": "community_centre"}},
        {"type": "node", "id": 5, "lat": LAT0, "lon": LON0 + 0.02, "tags": {"amenity": "fire_station"}},
    ]
    weather = {"hourly": {"time": [f"2023-05-{d:02d}T{h:02d}:00" for d in range(1, 31) for h in range(24)], "temperature_2m": [30.0] * 720, "relative_humidity_2m": [15.0 + (i % 24) for i in range(720)],
                          "wind_speed_10m": [3.0 + (i % 7) for i in range(720)], "wind_direction_10m": [(i * 13) % 360 for i in range(720)]}}
    return {"roads": ({"elements": roads, "osm3s": {"timestamp_osm_base": "2026-01-01T00:00:00Z"}}, "r" * 64), "amenities": ({"elements": amen}, "a" * 64), "buildings": ({"elements": buildings}, "b" * 64)}, (weather, "w" * 64)


@pytest.fixture(autouse=True)
def fake_sources(monkeypatch):
    osm, wx = _fixture()
    monkeypatch.setitem(SITES, SITE.key, SITE)
    monkeypatch.setattr(builder, "get_osm", lambda site, cache: osm)
    monkeypatch.setattr(builder, "get_weather_archive", lambda site, cache=None, **kw: wx)
    builder.build_site_model.cache_clear()
    builder._weather_pool.cache_clear()


def test_site_model_uses_census_tag_when_it_agrees_with_buildings():
    m = builder.build_site_model("fixture_in", "x")
    assert m.stats["population_basis"] == "census_tag_dasymetric"
    assert abs(m.stats["population_total"] - 9000) < 400  # scaled to the census figure
    assert m.stats["residential_buildings"] == 1500 and 1.2 < m.stats["census_over_estimate_ratio"] < 1.8
    assert 8 <= len(m.zones) <= 16 and len(m.roads) >= len(m.zones) - 1
    assert len(m.hospitals) == 1 and m.n_fire_stations == 1 and any(s.capacity == 900 for s in m.shelters)


def test_under_mapped_buildings_do_not_shrink_the_census_population(monkeypatch):
    """Census says 90,000 but mapped buildings house only 6,000: OSM is under-mapped, so the census total wins."""
    osm, wx = _fixture()
    osm["amenities"][0]["elements"][0]["tags"]["population"] = "90000"
    monkeypatch.setattr(builder, "get_osm", lambda site, cache: osm)
    builder.build_site_model.cache_clear()
    m = builder.build_site_model("fixture_in", "z")
    assert m.stats["population_basis"] == "census_tag_dasymetric" and abs(m.stats["population_total"] - 90000) < 1500
    assert m.stats["osm_building_coverage"] < 0.1  # recorded as a data-quality flag


def test_census_far_below_the_buildings_means_the_tag_is_for_a_smaller_area(monkeypatch):
    osm, wx = _fixture()
    osm["amenities"][0]["elements"][0]["tags"]["population"] = "1500"  # buildings would house 6,000
    monkeypatch.setattr(builder, "get_osm", lambda site, cache: osm)
    builder.build_site_model.cache_clear()
    m = builder.build_site_model("fixture_in", "q")
    assert m.stats["population_basis"] == "buildings_assumed" and m.stats["population_total"] > 4000


def test_scenarios_are_valid_deterministic_and_vary_with_seed():
    a, b, c = (builder.build_site_scenario("fixture_in", s, "x") for s in (3, 3, 4))
    assert isinstance(a.world, WorldState) and a.world.content_hash == b.world.content_hash
    assert a.world.content_hash != c.world.content_hash
    assert sum(1 for z in a.world.zones if z.hazard_severity > 0) == 1
    assert 0 <= a.world.weather.wind_dir_deg < 360 and a.world.weather.fuel_moisture_pct is not None


def test_roads_connect_all_zones_and_ids_are_consistent():
    w = builder.build_site_scenario("fixture_in", 1, "x").world
    seen = {w.zones[0].zone_id}
    frontier = [w.zones[0].zone_id]
    while frontier:
        z = frontier.pop()
        for r in w.roads:
            for a, b in ((r.from_zone_id, r.to_zone_id), (r.to_zone_id, r.from_zone_id)):
                if a == z and b not in seen:
                    seen.add(b)
                    frontier.append(b)
    assert len(seen) == len(w.zones)


def test_sparse_site_is_rejected_not_faked(monkeypatch):
    osm, wx = _fixture()
    osm["buildings"] = ({"elements": osm["buildings"][0]["elements"][:50]}, "b" * 64)
    monkeypatch.setattr(builder, "get_osm", lambda site, cache: osm)
    builder.build_site_model.cache_clear()
    with pytest.raises(builder.SiteTooSparse):
        builder.build_site_model("fixture_in", "y")


def test_provider_routes_real_keys_and_pipeline_runs_on_a_real_world():
    from pivot.baselines import eta_staged
    from pivot.scenarios.provider import get_scenario
    from pivot.sim import evaluate_robust

    sc = get_scenario("real:fixture_in", 2)
    assert sc.scenario_id == "real:fixture_in:2"
    plan = eta_staged(sc.world, sc.params)
    assert plan is not None
    e = evaluate_robust(sc.world, plan, plan_id="t", params=sc.params, n_runs=2)
    assert math.isfinite(e.robust_score)
    json.dumps(sc.world.model_dump(mode="json"))
