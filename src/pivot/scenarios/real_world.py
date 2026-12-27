"""Real-world scenario builder: integrates OSM road networks, NASA FIRMS hotspots, and Open-Meteo weather.

Produces a fully validated, simulation-ready Scenario with Family.REAL_WORLD.
Includes packaged historical case studies (Camp Fire 2018 in Paradise CA, and Nainital Wildfire in Uttarakhand)
plus optional live fetch connectors.
"""

import json
import math
import urllib.request
import urllib.parse
from datetime import datetime, timezone
from typing import Any

from pivot.ingest.adapter import RawRecord
from pivot.ingest.firms import FirmsAdapter, associate_hotspots_with_zones
from pivot.ingest.osm import OsmNetworkExtractor
from pivot.ingest.weather import WeatherAdapter, weather_state_from_event
from pivot.scenarios.generator import Family, Scenario
from pivot.schemas.common import Domain, utcnow
from pivot.schemas.events import HazardObservation
from pivot.schemas.world import WeatherState, WorldState
from pivot.sim.params import SimParams


def build_real_world_scenario(
    *,
    scenario_id: str,
    osm_data: dict[str, Any] | str,
    weather_data: dict[str, Any] | str | WeatherState,
    firms_data: str | list[dict[str, Any]] | None = None,
    as_of: datetime | None = None,
    n_zones_target: int = 12,
    default_pop_per_zone: int = 800,
    seed: int = 42,
) -> Scenario:
    """Build a complete, executable Scenario and WorldState from real-world data sources."""
    as_of = as_of or utcnow()

    # 1. Extract network topology, zones, and facilities from OSM
    osm_extractor = OsmNetworkExtractor(n_zones_target=n_zones_target, default_pop_per_zone=default_pop_per_zone)
    topo = osm_extractor.parse_overpass(osm_data)
    zones = list(topo["zones"])
    roads = topo["roads"]
    shelters = topo["shelters"]
    hospitals = topo["hospitals"]
    resources = topo["resources"]

    # 2. Ingest weather
    if isinstance(weather_data, WeatherState):
        weather = weather_data
    else:
        raw_w = RawRecord(
            source_id="open_meteo",
            content=json.dumps(weather_data) if isinstance(weather_data, dict) else weather_data,
            content_type="application/json",
            received_at=as_of,
        )
        w_events = WeatherAdapter().parse(raw_w)
        if w_events and hasattr(w_events[0], "payload"):
            weather = weather_state_from_event(w_events[0])
        else:
            weather = WeatherState(wind_speed_ms=6.0, wind_dir_deg=270.0, temp_c=30.0, rel_humidity_pct=20.0, fuel_moisture_pct=8.0)

    # 3. Create interim world state for spatial association
    world_interim = WorldState(
        world_state_id=f"WS-{scenario_id}-init",
        scenario_id=scenario_id,
        domain=Domain.WILDFIRE,
        version=0,
        as_of=as_of,
        zones=tuple(zones),
        roads=roads,
        shelters=shelters,
        hospitals=hospitals,
        resources=resources,
        weather=weather,
    )

    # 4. Ingest and spatially associate NASA FIRMS hotspots
    applied_events = []
    if firms_data is not None:
        firms_text = firms_data if isinstance(firms_data, str) else json.dumps(firms_data)
        raw_f = RawRecord(
            source_id="nasa_firms",
            content=firms_text,
            content_type="application/json" if firms_text.strip().startswith(("{", "[")) else "text/csv",
            received_at=as_of,
        )
        f_events = FirmsAdapter().parse(raw_f)
        valid_f_events = [e for e in f_events if hasattr(e, "payload")]
        associated = associate_hotspots_with_zones(valid_f_events, world_interim, max_distance_m=4000.0)

        # Update initial zone hazard severities from detected hotspots
        zone_sev: dict[str, float] = {}
        for ev in associated:
            if isinstance(ev.payload, HazardObservation) and ev.payload.zone_id:
                zid = ev.payload.zone_id
                sev = ev.payload.severity or 0.5
                zone_sev[zid] = max(zone_sev.get(zid, 0.0), sev)
                applied_events.append(ev.event_id)

        if zone_sev:
            zones = [
                z.model_copy(update={"hazard_severity": zone_sev[z.zone_id]}) if z.zone_id in zone_sev else z
                for z in zones
            ]
        else:
            # If hotspots were outside the bounding box, seed one edge zone
            zones[0] = zones[0].model_copy(update={"hazard_severity": 0.8})
    else:
        # Default: ignition on the eastern or upwind edge
        zones[0] = zones[0].model_copy(update={"hazard_severity": 0.8})

    # 5. Assemble final WorldState
    world = WorldState(
        world_state_id=f"WS-{scenario_id}",
        scenario_id=scenario_id,
        domain=Domain.WILDFIRE,
        version=0,
        as_of=as_of,
        zones=tuple(zones),
        roads=roads,
        shelters=shelters,
        hospitals=hospitals,
        resources=resources,
        weather=weather,
        applied_event_ids=tuple(applied_events),
    )

    # 6. Calibrate SimParams according to weather
    w_speed = weather.wind_speed_ms or 5.0
    fm = weather.fuel_moisture_pct or 10.0
    base_ros = 14.0 * max(0.5, 1.0 + 0.08 * (w_speed - 5.0)) * math.exp(-0.05 * (fm - 8.0))

    params = SimParams(
        base_ros_mpm=float(round(min(30.0, max(8.0, base_ros)), 1)),
        wind_shift_deg_per_hr=10.0,
        spread_multiplier=1.1,
        compliance=0.88,
        background_traffic=0.25,
    )

    return Scenario(
        scenario_id=scenario_id,
        family=Family.REAL_WORLD,
        seed=seed,
        world=world,
        params=params,
    )


# =====================================================================
# Packaged Historical Case Studies
# =====================================================================


def get_paradise_camp_fire_case_study() -> Scenario:
    """Pre-packaged historical case study: 2018 Camp Fire in Paradise, Butte County, CA.
    
    Characterized by:
      * Severe dry easterly winds (Jarbo winds, gusts > 15 m/s)
      * Low fuel moisture (~4%)
      * Linear canyon topography with bottleneck egress roads (Skyway, Clark Rd, Pentz Rd)
      * Rapid ignition from the northeast ridge moving down toward town
    """
    # Overpass snapshot of Paradise town center and main arteries
    sample_osm = {
        "elements": [
            # Ridge and town center nodes
            {"type": "node", "id": 101, "lat": 39.782, "lon": -121.575, "tags": {"name": "Poblano Ridge / Pulga Road"}},
            {"type": "node", "id": 102, "lat": 39.775, "lon": -121.595, "tags": {"name": "Upper Clark Rd"}},
            {"type": "node", "id": 103, "lat": 39.761, "lon": -121.622, "tags": {"name": "Paradise Central Plaza"}},
            {"type": "node", "id": 104, "lat": 39.755, "lon": -121.608, "tags": {"name": "Bille Park"}},
            {"type": "node", "id": 105, "lat": 39.742, "lon": -121.615, "tags": {"name": "Lower Clark Junction"}},
            {"type": "node", "id": 106, "lat": 39.728, "lon": -121.635, "tags": {"name": "Skyway Lower Canyon Exit"}},
            {"type": "node", "id": 107, "lat": 39.735, "lon": -121.585, "tags": {"name": "Pentz Road South"}},
            {"type": "node", "id": 108, "lat": 39.715, "lon": -121.648, "tags": {"name": "Chico Valley Plains Buffer"}},
            # Facilities
            {"type": "node", "id": 201, "lat": 39.758, "lon": -121.625, "tags": {"amenity": "school", "name": "Paradise High School", "capacity": "1500"}},
            {"type": "node", "id": 202, "lat": 39.762, "lon": -121.618, "tags": {"amenity": "hospital", "name": "Feather River Hospital", "beds": "120"}},
            {"type": "node", "id": 203, "lat": 39.718, "lon": -121.642, "tags": {"amenity": "community_centre", "name": "Chico Silver Dollar Refuge", "capacity": "3000"}},
            # Road network ways
            {"type": "way", "id": 301, "nodes": [101, 102], "tags": {"highway": "secondary", "name": "Clark Road Upper"}},
            {"type": "way", "id": 302, "nodes": [102, 103], "tags": {"highway": "primary", "name": "Clark Road Central"}},
            {"type": "way", "id": 303, "nodes": [103, 104], "tags": {"highway": "residential", "name": "Bille Road"}},
            {"type": "way", "id": 304, "nodes": [103, 105], "tags": {"highway": "primary", "name": "Skyway Downtown"}},
            {"type": "way", "id": 305, "nodes": [104, 107], "tags": {"highway": "secondary", "name": "Pentz Road"}},
            {"type": "way", "id": 306, "nodes": [105, 106], "tags": {"highway": "primary", "name": "Skyway Gorge Corridor"}},
            {"type": "way", "id": 307, "nodes": [106, 108], "tags": {"highway": "trunk", "name": "Skyway to Valley Plains"}},
            {"type": "way", "id": 308, "nodes": [107, 108], "tags": {"highway": "secondary", "name": "Highway 70 Connector"}},
        ]
    }

    # Weather: Extreme Foehn/Jarbo downslope wind from Northeast (65 deg) at 14 m/s (50 km/h)
    sample_weather = {
        "current": {
            "time": "2018-11-08T07:30",
            "temperature_2m": 18.0,
            "relative_humidity_2m": 9.0,
            "wind_speed_10m": 14.5,
            "wind_direction_10m": 65.0,
        },
        "current_units": {"wind_speed_10m": "m/s"},
        "latitude": 39.75,
        "longitude": -121.62,
    }

    # NASA FIRMS CSV detections along Pulga / Camp Creek ridge
    sample_firms = """latitude,longitude,brightness,scan,track,acq_date,acq_time,satellite,confidence,version,bright_t31,frp,daynight
39.7825,-121.5721,367.4,0.39,0.36,2018-11-08,0715,VIIRS,high,2.0N,305.2,142.8,D
39.7780,-121.5810,352.1,0.38,0.36,2018-11-08,0720,VIIRS,nominal,2.0N,299.0,88.4,D
"""

    return build_real_world_scenario(
        scenario_id="paradise_camp_fire_2018",
        osm_data=sample_osm,
        weather_data=sample_weather,
        firms_data=sample_firms,
        as_of=datetime(2018, 11, 8, 7, 30, tzinfo=timezone.utc),
        n_zones_target=8,
        default_pop_per_zone=2500,
        seed=20181108,
    )


def get_nainital_uttarakhand_case_study() -> Scenario:
    """Pre-packaged historical case study: Himalayan pine interface fire in Nainital, Uttarakhand.
    
    Characterized by:
      * Steep ridge-and-valley topography
      * Dense Chir pine forest with high flammability
      * Egress constrained along narrow mountain roads toward Kathgodam valley
    """
    sample_osm = {
        "elements": [
            # Mountain ridge and lake basin nodes
            {"type": "node", "id": 501, "lat": 29.405, "lon": 79.442, "tags": {"name": "China Peak Ridge / Kilbury"}},
            {"type": "node", "id": 502, "lat": 29.395, "lon": 79.455, "tags": {"name": "Mallital Basin"}},
            {"type": "node", "id": 503, "lat": 29.388, "lon": 79.462, "tags": {"name": "Naini Lake Road"}},
            {"type": "node", "id": 504, "lat": 29.380, "lon": 79.468, "tags": {"name": "Tallital Bus Stand"}},
            {"type": "node", "id": 505, "lat": 29.365, "lon": 79.482, "tags": {"name": "Bhowali Forest Junction"}},
            {"type": "node", "id": 506, "lat": 29.345, "lon": 79.510, "tags": {"name": "Jeolikote Valley Corridor"}},
            {"type": "node", "id": 507, "lat": 29.280, "lon": 79.540, "tags": {"name": "Kathgodam Foothills Haven"}},
            # Amenities
            {"type": "node", "id": 601, "lat": 29.392, "lon": 79.458, "tags": {"amenity": "hospital", "name": "BD Pandey District Hospital", "beds": "80"}},
            {"type": "node", "id": 602, "lat": 29.382, "lon": 79.466, "tags": {"amenity": "community_centre", "name": "Tallital Municipal Pavilion", "capacity": "600"}},
            {"type": "node", "id": 603, "lat": 29.285, "lon": 79.538, "tags": {"amenity": "school", "name": "Kathgodam Regional Shelter", "capacity": "2500"}},
            # Mountain road ways
            {"type": "way", "id": 701, "nodes": [501, 502], "tags": {"highway": "tertiary", "name": "Kilbury Forest Track"}},
            {"type": "way", "id": 702, "nodes": [502, 503], "tags": {"highway": "secondary", "name": "Mall Road Mallital"}},
            {"type": "way", "id": 703, "nodes": [503, 504], "tags": {"highway": "secondary", "name": "Mall Road Tallital"}},
            {"type": "way", "id": 704, "nodes": [504, 505], "tags": {"highway": "primary", "name": "Bhowali Highway NH-109"}},
            {"type": "way", "id": 705, "nodes": [504, 506], "tags": {"highway": "primary", "name": "Jeolikote Mountain Highway"}},
            {"type": "way", "id": 706, "nodes": [506, 507], "tags": {"highway": "trunk", "name": "NH-109 Foothills Descent"}},
        ]
    }

    sample_weather = {
        "current": {
            "time": "2024-05-02T13:00",
            "temperature_2m": 33.0,
            "relative_humidity_2m": 16.0,
            "wind_speed_10m": 8.5,
            "wind_direction_10m": 290.0,
        },
        "current_units": {"wind_speed_10m": "m/s"},
        "latitude": 29.39,
        "longitude": 79.46,
    }

    sample_firms = """latitude,longitude,brightness,scan,track,acq_date,acq_time,satellite,confidence,version,bright_t31,frp,daynight
29.4060,79.4410,348.0,0.42,0.38,2024-05-02,1245,MODIS,high,6.1N,302.1,65.4,D
"""

    return build_real_world_scenario(
        scenario_id="nainital_uttarakhand_2024",
        osm_data=sample_osm,
        weather_data=sample_weather,
        firms_data=sample_firms,
        as_of=datetime(2024, 5, 2, 13, 0, tzinfo=timezone.utc),
        n_zones_target=7,
        default_pop_per_zone=1800,
        seed=20240502,
    )


# =====================================================================
# Optional Live API Connectors
# =====================================================================


def fetch_live_open_meteo_weather(lat: float, lon: float, timeout_s: float = 8.0) -> dict[str, Any]:
    """Fetch current live weather from Open-Meteo API without requiring an API key."""
    url = f"https://api.open-meteo.com/v1/forecast?latitude={lat:.4f}&longitude={lon:.4f}&current=temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m&wind_speed_unit=ms"
    req = urllib.request.Request(url, headers={"User-Agent": "Pivot-Wildfire-Agent/0.1"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_live_overpass_osm(
    min_lon: float, min_lat: float, max_lon: float, max_lat: float, timeout_s: float = 15.0
) -> dict[str, Any]:
    """Query OSM Overpass API for road networks and emergency amenities within a bounding box."""
    query = f"""
    [out:json][timeout:15];
    (
      way["highway"~"motorway|trunk|primary|secondary|tertiary|residential"]({min_lat},{min_lon},{max_lat},{max_lon});
      node["amenity"~"shelter|community_centre|school|hospital|clinic"]({min_lat},{min_lon},{max_lat},{max_lon});
      way["amenity"~"shelter|community_centre|school|hospital|clinic"]({min_lat},{min_lon},{max_lat},{max_lon});
    );
    out body;
    >;
    out skel qt;
    """
    url = "https://overpass-api.de/api/interpreter"
    data = urllib.parse.urlencode({"data": query}).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "Pivot-Wildfire-Agent/0.1"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))
