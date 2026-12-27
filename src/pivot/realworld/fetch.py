"""Fetch real data (OpenStreetMap via Overpass, historical weather via Open-Meteo) with a raw-response cache.

Every response is stored verbatim under the cache directory and identified by its SHA-256, so a dataset
can be rebuilt offline and its manifest can record exactly which raw files it came from. Network access
is only needed the first time.

Be polite to the free services: requests are sequential, identify the project in the User-Agent, retry
with backoff, and fall back across public Overpass mirrors.
"""

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from pivot.realworld.sites import Site

OVERPASS_URLS = [  # public instances; tried in order, with backoff, because they are often at capacity
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
UA = "Pivot-research/0.1 (academic wildfire decision-support project)"
import os  # noqa: E402


def default_cache() -> Path:
    """Absolute by default (repo-root/data/raw_cache) so it does not depend on the working directory; override with PIVOT_REAL_CACHE."""
    env = os.environ.get("PIVOT_REAL_CACHE")
    return Path(env).resolve() if env else Path(__file__).resolve().parents[3] / "data" / "raw_cache"


DEFAULT_CACHE = default_cache()

HIGHWAYS = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link"


def bbox(site: Site) -> tuple[float, float, float, float]:
    """(south, west, north, east)."""
    return (site.lat - site.half_lat, site.lon - site.half_lon, site.lat + site.half_lat, site.lon + site.half_lon)


def queries(site: Site) -> dict[str, str]:
    s, w, n, e = bbox(site)
    b = f"({s:.5f},{w:.5f},{n:.5f},{e:.5f})"
    return {
        "roads": f'[out:json][timeout:180];way["highway"~"^({HIGHWAYS})$"]{b};out geom tags;',
        "amenities": (
            f'[out:json][timeout:120];(nwr["amenity"~"^(hospital|clinic|school|college|community_centre|townhall|shelter|fire_station)$"]{b};'
            f'nwr["leisure"="sports_centre"]{b};node["place"~"^(suburb|neighbourhood|village|hamlet|quarter|town|locality|city)$"]{b};);out center tags;'
        ),
        "buildings": f'[out:json][timeout:180];way["building"]{b};out center tags;',
    }


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _cached(cache: Path, name: str) -> tuple[Path, Path]:
    return cache / f"{name}.json", cache / f"{name}.sha256"


def _load(cache: Path, name: str) -> tuple[Any, str] | None:
    data_p, sha_p = _cached(cache, name)
    if data_p.exists() and sha_p.exists():
        raw = data_p.read_bytes()
        if _sha(raw) == sha_p.read_text().strip():
            return json.loads(raw), sha_p.read_text().strip()
    return None


def _store(cache: Path, name: str, raw: bytes) -> str:
    cache.mkdir(parents=True, exist_ok=True)
    data_p, sha_p = _cached(cache, name)
    data_p.write_bytes(raw)
    sha = _sha(raw)
    sha_p.write_text(sha)
    return sha


def fetch_overpass(query: str, *, retries: int = 4) -> bytes:
    body = urllib.parse.urlencode({"data": query}).encode()
    last: Exception | None = None
    for attempt in range(retries):
        for url in OVERPASS_URLS:
            try:
                req = urllib.request.Request(url, data=body, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=150) as r:
                    raw = r.read()
                doc = json.loads(raw)
                if "elements" in doc:
                    return raw
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ConnectionError) as e:
                last = e
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Overpass failed after {retries} rounds: {last}")


def _offline() -> bool:
    """Dataset builds run offline: only already-cached raw data is used, so a build can never trigger or depend on the network."""
    return os.environ.get("PIVOT_REAL_OFFLINE", "") == "1"


def get_osm(site: Site, cache: Path = DEFAULT_CACHE) -> dict[str, tuple[dict, str]]:
    """{'roads': (json, sha256), 'amenities': ..., 'buildings': ...} for a site, from cache or the network."""
    out = {}
    for kind, q in queries(site).items():
        name = f"osm_{site.key}_{kind}"
        hit = _load(cache, name)
        if hit is None:
            if _offline():
                raise FileNotFoundError(f"{name} is not cached (offline mode)")
            raw = fetch_overpass(q)
            hit = (json.loads(raw), _store(cache, name, raw))
            time.sleep(12)
        out[kind] = hit
    return out


def get_weather_archive(site: Site, start: str = "2016-01-01", end: str = "2024-12-31", cache: Path = DEFAULT_CACHE) -> tuple[dict, str]:
    """Hourly ERA5-based reanalysis from Open-Meteo for the site centre (wind m/s, direction, temp, RH)."""
    name = f"weather_{site.key}_{start}_{end}"
    hit = _load(cache, name)
    if hit is not None:
        return hit
    if _offline():
        raise FileNotFoundError(f"{name} is not cached (offline mode)")
    params = {
        "latitude": f"{site.lat:.4f}", "longitude": f"{site.lon:.4f}", "start_date": start, "end_date": end,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,wind_gusts_10m",
        "wind_speed_unit": "ms", "timezone": "UTC",
    }
    req = urllib.request.Request(ARCHIVE_URL + "?" + urllib.parse.urlencode(params), headers={"User-Agent": UA})
    last: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                raw = r.read()
            doc = json.loads(raw)
            if "hourly" in doc:
                return doc, _store(cache, name, raw)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last = e
        time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"Open-Meteo archive failed: {last}")
