"""Real-map endpoint and tile proxy. No network: downloads are replaced or refused."""

import math

import pytest

pytest.importorskip("fastapi")
from fastapi import HTTPException

from pivot.api import geo
from pivot.realworld.fetch import default_cache
from pivot.scenarios.provider import get_scenario

if not (default_cache() / "osm_estes_park_us_roads.json").exists():
    pytest.skip("real-town cache not present", allow_module_level=True)

TOWNS = [("real:estes_park_us", 200039), ("real:almora_in", 200001)]


@pytest.fixture(autouse=True)
def isolated_tiles(tmp_path, monkeypatch):
    def refuse(url, timeout):
        raise OSError("no network in tests")

    monkeypatch.setattr(geo, "TILE_CACHE", tmp_path)
    monkeypatch.setattr(geo, "_download", refuse)
    monkeypatch.setattr(geo, "_down_until", {"imagery": 0.0, "terrain": 0.0})
    monkeypatch.setattr(geo, "_missing", set())
    monkeypatch.delenv("PIVOT_TILES_OFFLINE", raising=False)


@pytest.mark.parametrize("family,seed", TOWNS)
def test_geometry_matches_the_simulated_world(family, seed):
    w = get_scenario(family, seed).world
    g = geo.geo_data(family, seed)
    pos = {z["id"]: [z["lon"], z["lat"]] for z in g["zones"]}
    assert list(pos) == [z.zone_id for z in w.zones]
    for z in w.zones:  # projecting back gives the simulator's own coordinates
        assert geo.project_equirectangular(*pos[z.zone_id], *g["center"]) == pytest.approx((z.x_m, z.y_m), abs=0.3)
    assert set(g["links"]) == {r.road_id for r in w.roads}
    for r in w.roads:
        c = g["links"][r.road_id]["coords"]
        assert c[0] == pos[r.from_zone_id] and c[-1] == pos[r.to_zone_id]
    assert sum(link["snapped"] for link in g["links"].values()) >= 0.9 * len(w.roads)
    assert [(s["id"], s["zone"]) for s in g["shelters"]] == [(s.shelter_id, s.zone_id) for s in w.shelters]
    assert [(h["id"], h["zone"]) for h in g["hospitals"]] == [(h.hospital_id, h.zone_id) for h in w.hospitals]


@pytest.mark.parametrize("family,seed", TOWNS)
def test_buildings_are_small_closed_and_deterministic(family, seed):
    g = geo.geo_data(family, seed)
    zones = {z["id"] for z in g["zones"]}
    assert g["buildings"]["features"] and g["streets"]["features"]
    for f in g["buildings"]["features"]:
        ring = f["geometry"]["coordinates"][0]
        assert len(ring) == 5 and ring[0] == ring[-1]
        a, b, c = (geo.project_equirectangular(*p, *g["center"]) for p in ring[:3])
        assert 3 < math.dist(a, b) < 50 and 3 < math.dist(b, c) < 30
        assert f["properties"]["zone"] in zones and 3 <= f["properties"]["h"] <= 60
    before = geo._packed(family, seed)[0]
    geo._static.cache_clear()
    geo._packed.cache_clear()
    assert geo._packed(family, seed)[0] == before
    assert len(before) < 2_500_000


@pytest.mark.parametrize("family", ["valley", "real:nowhere"])
def test_only_real_towns_have_a_map(family):
    with pytest.raises(HTTPException) as e:
        geo.geo_data(family, 1)
    assert e.value.status_code == 404


@pytest.mark.parametrize("args,code", [(("secret", 1, 0, 0), 404), (("imagery", 23, 0, 0), 422), (("imagery", 2, 4, 0), 422), (("terrain", 2, 0, -1), 422)])
def test_bad_tile_requests_are_refused(args, code):
    with pytest.raises(HTTPException) as e:
        geo.tile(*args)
    assert e.value.status_code == code


def test_offline_tiles_fall_back_without_caching_the_fallback():
    r = geo.tile("terrain", 12, 847, 1549)
    assert r.status_code == 200 and r.body == geo.FALLBACK["terrain"] and r.headers["cache-control"] == "no-store"
    assert not list(geo.TILE_CACHE.rglob("*.*"))


def test_tiles_are_stored_and_a_missing_child_defers_to_its_parent(monkeypatch):
    calls = []
    monkeypatch.setattr(geo, "_download", lambda url, timeout: calls.append(url) or b"\xff\xd8jpeg")
    assert geo.tile("imagery", 12, 847, 1549).media_type == "image/jpeg"
    assert geo.tile("imagery", 12, 847, 1549).body == b"\xff\xd8jpeg" and len(calls) == 1
    assert geo.tile("imagery", 18, 847 << 6, 1549 << 6).status_code == 404  # finer than the source: map keeps the parent
    assert len(calls) == 1


def test_error_pages_are_never_stored_as_tiles(monkeypatch):
    monkeypatch.setattr(geo, "_download", lambda url, timeout: b"<html>busy</html>")
    assert geo.tile("imagery", 12, 847, 1549).body == geo.FALLBACK["imagery"]
    assert not list(geo.TILE_CACHE.rglob("*.*"))


def test_imagery_comes_only_from_sources_that_allow_caching():
    assert "nationalmap.gov" in geo.tile_source("imagery", 12, 847, 1549)[0]
    assert "s2cloudless_3857/" in geo.tile_source("imagery", 12, 2954, 1698)[0]  # Almora
