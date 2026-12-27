import json
from datetime import datetime, timezone

import pytest

from pivot.baselines import eta_staged, nearest_shelter_all_now
from pivot.ingest.adapter import RawRecord
from pivot.ingest.firms import FirmsAdapter, associate_hotspots_with_zones
from pivot.ingest.osm import OsmNetworkExtractor, project_equirectangular, unproject_equirectangular
from pivot.ingest.weather import WeatherAdapter, estimate_fuel_moisture_pct, weather_state_from_event
from pivot.scenarios import (
    Family,
    build_real_world_scenario,
    get_nainital_uttarakhand_case_study,
    get_paradise_camp_fire_case_study,
)
from pivot.schemas.events import CanonicalEvent, HazardObservation, WeatherObservation
from pivot.schemas.world import WorldState
from pivot.sim.engine import simulate
from pivot.validation import validate_proposal

NOW = datetime(2026, 9, 3, 12, 0, tzinfo=timezone.utc)


# =====================================================================
# NASA FIRMS Tests
# =====================================================================


def test_firms_adapter_parses_csv_hotspots():
    csv_text = """latitude,longitude,brightness,scan,track,acq_date,acq_time,satellite,confidence,version,bright_t31,frp,daynight
39.7596,-121.6219,345.2,1.1,1.0,2026-09-03,1130,Terra,nominal,6.1N,298.1,84.5,D
39.7650,-121.6150,378.4,0.39,0.36,2026-09-03,1135,VIIRS,high,2.0N,310.5,195.2,D
"""
    raw = RawRecord(source_id="nasa_firms", content=csv_text, content_type="text/csv", received_at=NOW)
    events = FirmsAdapter().parse(raw)
    assert len(events) == 2
    for ev in events:
        assert isinstance(ev, CanonicalEvent)
        assert isinstance(ev.payload, HazardObservation)
        assert ev.geometry is not None
        assert ev.confidence >= 0.7
    assert events[0].payload.frp_mw == 84.5
    assert events[1].payload.frp_mw == 195.2
    assert events[1].payload.severity > events[0].payload.severity


def test_firms_adapter_parses_json():
    json_data = [
        {"latitude": 30.2, "longitude": 79.1, "frp": 45.0, "confidence": "high", "acq_date": "2026-09-03", "acq_time": "1000"}
    ]
    raw = RawRecord(source_id="nasa_firms", content=json.dumps(json_data), content_type="application/json", received_at=NOW)
    events = FirmsAdapter().parse(raw)
    assert len(events) == 1
    assert isinstance(events[0], CanonicalEvent)
    assert events[0].geometry.coordinates == (79.1, 30.2)


def test_firms_spatial_association(world: WorldState):
    csv_text = """latitude,longitude,brightness,scan,track,acq_date,acq_time,satellite,confidence,version,bright_t31,frp,daynight
0.0,0.0,345.2,1.1,1.0,2026-09-03,1130,Terra,nominal,6.1N,298.1,50.0,D
"""
    raw = RawRecord(source_id="nasa_firms", content=csv_text, content_type="text/csv", received_at=NOW)
    events = FirmsAdapter().parse(raw)
    valid_events = [e for e in events if isinstance(e, CanonicalEvent)]
    associated = associate_hotspots_with_zones(valid_events, world, max_distance_m=10000.0)
    assert len(associated) == 1


# =====================================================================
# Weather Ingest Tests
# =====================================================================


def test_weather_adapter_fosberg_fuel_moisture():
    # Dry desert: 35 C, 10% RH -> low fuel moisture (< 6%)
    fm_dry = estimate_fuel_moisture_pct(35.0, 10.0)
    assert 2.0 <= fm_dry <= 6.0

    # Moist forest: 15 C, 80% RH -> high fuel moisture (> 15%)
    fm_wet = estimate_fuel_moisture_pct(15.0, 80.0)
    assert fm_wet > 14.0


def test_weather_adapter_open_meteo_current():
    om_doc = {
        "latitude": 39.75,
        "longitude": -121.62,
        "current": {
            "time": "2026-09-03T11:00",
            "temperature_2m": 29.4,
            "relative_humidity_2m": 18.0,
            "wind_speed_10m": 25.2,
            "wind_direction_10m": 275.0,
        },
        "current_units": {"wind_speed_10m": "km/h"},
    }
    raw = RawRecord(source_id="open_meteo", content=json.dumps(om_doc), content_type="application/json", received_at=NOW)
    (ev,) = WeatherAdapter().parse(raw)
    assert isinstance(ev, CanonicalEvent)
    assert isinstance(ev.payload, WeatherObservation)
    assert ev.payload.temp_c == 29.4
    assert ev.payload.rel_humidity_pct == 18.0
    # 25.2 km/h / 3.6 = 7.0 m/s
    assert ev.payload.wind_speed_ms == pytest.approx(7.0, rel=1e-2)
    assert ev.payload.wind_dir_deg == 275.0
    assert ev.payload.fuel_moisture_pct is not None

    w_state = weather_state_from_event(ev)
    assert w_state.temp_c == 29.4
    assert w_state.wind_speed_ms == pytest.approx(7.0, rel=1e-2)


# =====================================================================
# OSM Topology Extractor Tests
# =====================================================================


def test_equirectangular_projection():
    lon0, lat0 = -121.62, 39.75
    xm, ym = project_equirectangular(-121.62, 39.75, lon0, lat0)
    assert xm == 0.0
    assert ym == 0.0

    # 1 degree latitude is approx 111 km
    _, ym_north = project_equirectangular(-121.62, 40.75, lon0, lat0)
    assert ym_north == pytest.approx(111195.0, abs=1000.0)

    # Round trip
    lon_back, lat_back = unproject_equirectangular(xm, ym_north, lon0, lat0)
    assert lat_back == pytest.approx(40.75, abs=1e-4)
    assert lon_back == pytest.approx(-121.62, abs=1e-4)


def test_osm_extractor_parses_elements():
    osm_doc = {
        "elements": [
            {"type": "node", "id": 1, "lat": 39.75, "lon": -121.65},
            {"type": "node", "id": 2, "lat": 39.75, "lon": -121.60},
            {"type": "node", "id": 3, "lat": 39.80, "lon": -121.65},
            {"type": "node", "id": 4, "lat": 39.80, "lon": -121.60},
            {"type": "node", "id": 10, "lat": 39.752, "lon": -121.648, "tags": {"amenity": "school", "name": "Town School"}},
            {"type": "node", "id": 11, "lat": 39.798, "lon": -121.602, "tags": {"amenity": "hospital", "name": "General Clinic"}},
            {"type": "way", "id": 101, "nodes": [1, 2], "tags": {"highway": "primary", "name": "Main Highway"}},
            {"type": "way", "id": 102, "nodes": [1, 3], "tags": {"highway": "secondary", "name": "North Ridge"}},
            {"type": "way", "id": 103, "nodes": [2, 4], "tags": {"highway": "primary", "name": "East Bypass"}},
        ]
    }
    extractor = OsmNetworkExtractor(n_zones_target=4)
    res = extractor.parse_overpass(osm_doc)
    assert len(res["zones"]) >= 4
    assert len(res["roads"]) >= 1
    assert len(res["shelters"]) >= 1
    assert len(res["hospitals"]) >= 1
    assert len(res["resources"]) >= 1


# =====================================================================
# Real-World Scenario Builder & End-to-End Simulation Tests
# =====================================================================


def test_paradise_camp_fire_case_study():
    sc = get_paradise_camp_fire_case_study()
    assert sc.family == Family.REAL_WORLD
    assert sc.scenario_id == "paradise_camp_fire_2018"
    world = sc.world
    assert len(world.zones) >= 4
    assert len(world.roads) >= 4
    assert len(world.shelters) >= 1
    assert world.weather.wind_speed_ms > 10.0  # High winds
    assert any(z.hazard_severity > 0.5 for z in world.zones)  # Real ignition hotspot

    # Generate baseline plan on the real-world world
    plan = eta_staged(world, sc.params)
    assert plan is not None
    report = validate_proposal(plan, world)
    assert report.ok, f"Plan failed validation: {report.errors()}"

    # Simulate evacuation
    outcome = simulate(world, plan, sc.params, seed=sc.seed)
    # Conservation invariant check
    total = outcome.total_population
    accounted = outcome.protected + outcome.casualties + outcome.stranded
    assert accounted == pytest.approx(total, rel=1e-4)


def test_nainital_uttarakhand_case_study():
    sc = get_nainital_uttarakhand_case_study()
    assert sc.family == Family.REAL_WORLD
    assert sc.scenario_id == "nainital_uttarakhand_2024"
    world = sc.world
    assert len(world.zones) >= 4
    assert len(world.roads) >= 3

    plan = nearest_shelter_all_now(world, sc.params)
    assert plan is not None
    report = validate_proposal(plan, world)
    assert report.ok

    outcome = simulate(world, plan, sc.params, seed=sc.seed)
    assert outcome.protected + outcome.casualties + outcome.stranded == pytest.approx(outcome.total_population, rel=1e-4)
