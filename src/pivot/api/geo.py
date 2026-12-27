"""Real-map data for the 3D view: geometry of a real town and a small tile proxy with a disk cache.

GET /api/geo?family=real:<site>&seed=N    zones, streets, buildings, links, shelters and hospitals in lon/lat
GET /api/tiles/{kind}/{z}/{x}/{y}         kind = imagery | terrain (terrarium PNG)

Display only: nothing here feeds the validator or the simulator. What is assumed rather than mapped is listed in the
response's `assumptions`. Tiles come only from sources whose terms allow caching (USGS, EOX 2016 mosaic, AWS terrain).
"""

import gzip
import hashlib
import json
import math
import os
import struct
import threading
import time
import urllib.error
import urllib.request
import uuid
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from pivot.ingest.osm import project_equirectangular, unproject_equirectangular
from pivot.realworld.builder import HOUSE_LIKE, SHELTER_AMENITIES, _nearest, build_site_model
from pivot.realworld.fetch import default_cache, get_osm
from pivot.realworld.sites import SITES, Site
from pivot.scenarios.provider import get_scenario

router = APIRouter()

# --------------------------------------------------------------------------- town geometry

MAJOR = {"motorway", "trunk", "primary", "secondary"}
CLASS_COST = {"major": 1.0, "mid": 1.25, "minor": 1.7}  # routes prefer main roads
DETOUR_COST = 2.5  # extra cost for street segments that lie in a third zone
CELL_M = 400.0  # search grid for building -> nearest street
MAX_SNAP_M = 800.0  # farther than this from any connected street: draw a straight line instead
MAX_RATIO = 7.0  # hill roads really are this winding; beyond it the path is not a believable link

ASSUMPTIONS = [
    "Streets and building positions are real OpenStreetMap data; building footprints, orientation and most heights are assumed.",
    "The simulator treats each road as one link between two zone centres; the street path drawn for it is our estimate.",
    "Zone centres are clusters of buildings, or of streets where few buildings are mapped.",
    "Refuge areas marked 'assumed' are not on the map: they were added because mapped shelters hold too few people.",
]


def _cls(highway: str) -> str:
    h = highway.replace("_link", "")
    return "major" if h in MAJOR else "mid" if h in ("tertiary", "unclassified") else "minor"


def _ll(site: Site, x: float, y: float) -> list[float]:
    lon, lat = unproject_equirectangular(float(x), float(y), site.lon, site.lat)
    return [round(lon, 6), round(lat, 6)]


def _site(family: str) -> Site:
    key = family.split(":", 1)[1] if family.startswith("real:") else ""
    if key not in SITES:
        raise HTTPException(404, "The real map is only available for real towns")
    return SITES[key]


def _links(site: Site, model, ways: list[dict]) -> dict[str, dict[str, Any]]:
    """For each simulator road, the most plausible path along real streets between its two zone centres."""
    centres = np.array([[z.x_m, z.y_m] for z in model.zones])
    g = nx.Graph()
    pos: dict[tuple[float, float], tuple[float, float]] = {}
    for w in ways:
        cost = CLASS_COST[w["cls"]]
        nodes = [(p["lon"], p["lat"]) for p in w["geometry"]]
        for n in nodes:
            pos.setdefault(n, project_equirectangular(n[0], n[1], site.lon, site.lat))
        for a, b in zip(nodes, nodes[1:]):
            if a == b:
                continue
            d = math.dist(pos[a], pos[b])
            if not g.has_edge(a, b) or g[a][b]["cost"] > d * cost:
                g.add_edge(a, b, length=d, cost=d * cost)
    main = list(max(nx.connected_components(g), key=len))
    main.sort()
    xy = np.array([pos[n] for n in main])
    owner = {n: int(j) for n, j in zip(main, np.argmin(((xy[:, None] - centres[None]) ** 2).sum(axis=2), axis=1))}
    anchor, snap = [], []
    for c in centres:
        d = np.hypot(*(xy - c).T)
        anchor.append(main[int(np.argmin(d))])
        snap.append(float(d.min()))
    idx = {z.zone_id: i for i, z in enumerate(model.zones)}
    out = {}
    for r in model.roads:
        i, j = idx[r.from_zone_id], idx[r.to_zone_id]
        ends = [_ll(site, *centres[i]), _ll(site, *centres[j])]
        straight = float(np.hypot(*(centres[i] - centres[j])))
        coords, snapped, ratio = ends, False, 1.0
        if max(snap[i], snap[j]) <= MAX_SNAP_M:
            pair = (i, j)
            path = nx.dijkstra_path(g, anchor[i], anchor[j], weight=lambda u, v, e: e["cost"] * (1.0 if owner[u] in pair and owner[v] in pair else DETOUR_COST))  # noqa: B023
            length = sum(g[a][b]["length"] for a, b in zip(path, path[1:]))
            if length / max(straight, 1.0) <= MAX_RATIO:
                mid = [[round(a, 6), round(b, 6)] for a, b in path]
                coords, snapped, ratio = [ends[0], *mid, ends[1]], True, length / max(straight, 1.0)
        out[r.road_id] = {"coords": coords, "snapped": snapped, "ratio": round(ratio, 2)}
    return out


def _size(tags: dict, u: float, v: float) -> tuple[float, float, float]:
    """Assumed (frontage, depth, height) in metres from the building tag; u, v in [0, 1) vary it."""
    b = tags.get("building", "yes")
    if b in HOUSE_LIKE or b == "yes":
        s = (11 + 5 * u, 8 + 3 * v, 4.5 + 2.5 * u)
    elif b in ("garage", "garages", "shed", "hut", "carport", "roof"):
        s = (6 + 2 * u, 5 + v, 3.0)
    elif b in ("apartments", "hotel", "dormitory"):
        s = (26 + 12 * u, 14 + 4 * v, 10 + 5 * u)
    else:  # shops, schools, churches, public buildings
        s = (22 + 10 * u, 15 + 6 * v, 6 + 4 * u)
    try:
        return s[0], s[1], max(3.0, min(60.0, 3.2 * float(tags["building:levels"])))
    except (KeyError, ValueError):
        return s


def _buildings(site: Site, model, elements: list[dict], ways: list[dict]) -> list[dict[str, Any]]:
    els = [e for e in elements if e.get("center")]
    if not els:
        return []
    P = np.array([project_equirectangular(e["center"]["lon"], e["center"]["lat"], site.lon, site.lat) for e in els])
    A, B = [], []
    for w in ways:
        pts = [project_equirectangular(p["lon"], p["lat"], site.lon, site.lat) for p in w["geometry"]]
        A += pts[:-1]
        B += pts[1:]
    A, B = np.array(A), np.array(B)
    D = B - A
    L2 = np.maximum((D**2).sum(axis=1), 1e-6)
    centres = np.array([[z.x_m, z.y_m] for z in model.zones])
    lo, hi = np.minimum(A, B), np.maximum(A, B)
    cells: dict[tuple[int, int], list[int]] = {}
    for n, (cx, cy) in enumerate(np.floor(P / CELL_M).astype(int)):
        cells.setdefault((int(cx), int(cy)), []).append(n)
    feats = []
    for (cx, cy), members in sorted(cells.items()):
        Q = P[members]
        low, high = np.array([cx, cy]) * CELL_M - CELL_M, np.array([cx + 1, cy + 1]) * CELL_M + CELL_M
        sel = np.flatnonzero((hi >= low).all(axis=1) & (lo <= high).all(axis=1))  # streets within one cell; else all
        if not len(sel):
            sel = np.arange(len(A))
        t = np.clip(((Q[:, None] - A[sel][None]) * D[sel][None]).sum(axis=2) / L2[sel], 0, 1)
        d2 = ((A[sel][None] + t[..., None] * D[sel][None] - Q[:, None]) ** 2).sum(axis=2)
        best = d2.argmin(axis=1)
        dist, seg = np.sqrt(d2.min(axis=1)), sel[best]
        dn = ((Q[:, None] - P[None]) ** 2).sum(axis=2)
        dn[np.arange(len(Q)), members] = np.inf
        near = np.sqrt(dn.min(axis=1)) if len(P) > 1 else np.full(len(Q), 1e9)
        zone = ((Q[:, None] - centres[None]) ** 2).sum(axis=2).argmin(axis=1)
        for k, q in enumerate(Q):
            e = els[members[k]]
            h = hashlib.sha256(str(e["id"]).encode()).digest()
            front, depth, height = _size(e.get("tags", {}), h[0] / 256, h[1] / 256)
            street = float(dist[k])
            # shrink so that neighbours do not merge and houses do not stand in the street
            f = min(1.0, 1.15 * near[k] / math.hypot(front, depth), max(0.4, 2 * (street - 3.0) / depth))
            front, depth = max(4.0, front * f), max(4.0, depth * f)
            ux, uy = D[seg[k]] / math.sqrt(L2[seg[k]])
            c = [(q[0] + a * front / 2 * ux - b * depth / 2 * uy, q[1] + a * front / 2 * uy + b * depth / 2 * ux) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
            feats.append({"type": "Feature", "properties": {"zone": model.zones[int(zone[k])].zone_id, "h": round(height, 1)}, "geometry": {"type": "Polygon", "coordinates": [[_ll(site, *p) for p in c]]}})
    return feats


def _facilities(site: Site, model, elements: list[dict]) -> tuple[list[dict], list[dict]]:
    """Positions of the mapped shelters and hospitals, numbered in the same order as realworld.builder does."""
    zc = np.array([[z.x_m, z.y_m] for z in model.zones])
    shelters: list[dict] = []
    hospitals: list[dict] = []
    for e in elements:
        t = e.get("tags", {})
        c = e.get("center") or ({"lat": e.get("lat"), "lon": e.get("lon")} if "lat" in e else None)
        if not c or c.get("lat") is None or "place" in t:
            continue
        am = t.get("amenity", "")
        if am == "fire_station":
            continue
        if am in ("hospital", "clinic"):
            dest, kind, prefix = hospitals, am, "H"
        elif am in SHELTER_AMENITIES or t.get("leisure") == "sports_centre":
            dest, kind, prefix = shelters, am or "sports_centre", "S"
        else:
            continue
        zone = model.zones[_nearest(zc, *project_equirectangular(c["lon"], c["lat"], site.lon, site.lat))].zone_id
        dest.append({"id": f"{prefix}{len(dest):02d}", "zone": zone, "lon": round(c["lon"], 6), "lat": round(c["lat"], 6), "name": t.get("name") or kind.replace("_", " ").capitalize(), "assumed": False})
    return shelters, hospitals


@lru_cache(maxsize=16)
def _static(key: str) -> dict[str, Any]:
    site = SITES[key]
    model = build_site_model(key, str(default_cache()))
    osm = get_osm(site, default_cache())
    ways = [{"cls": _cls(e.get("tags", {}).get("highway", "")), "name": e.get("tags", {}).get("name"), "geometry": e["geometry"]} for e in osm["roads"][0]["elements"] if len(e.get("geometry") or []) > 1]
    shelters, hospitals = _facilities(site, model, osm["amenities"][0]["elements"])
    us = site.country == "US"
    return {
        "site": key,
        "name": site.name,
        "center": [site.lon, site.lat],
        "bbox": [round(v, 6) for v in (site.lon - site.half_lon, site.lat - site.half_lat, site.lon + site.half_lon, site.lat + site.half_lat)],
        "zones": [dict(zip(("id", "lon", "lat"), (z.zone_id, *_ll(site, z.x_m, z.y_m)))) for z in model.zones],
        "streets": {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"cls": w["cls"], "name": w["name"]}, "geometry": {"type": "LineString", "coordinates": [[round(p["lon"], 6), round(p["lat"], 6)] for p in w["geometry"]]}} for w in ways]},
        "buildings": {"type": "FeatureCollection", "features": _buildings(site, model, osm["buildings"][0]["elements"], ways)},
        "links": _links(site, model, ways),
        "shelters": shelters,
        "hospitals": hospitals,
        "imagery": {"attribution": ("Imagery: USGS The National Map" if us else "Sentinel-2 cloudless 2016 by EOX (s2maps.eu), contains modified Copernicus Sentinel data 2016") + " | Terrain: Mapzen / AWS Terrain Tiles | © OpenStreetMap contributors", "maxzoom": USGS_MAX if us else EOX_MAX, "terrain_maxzoom": TERRAIN_MAX},
        "assumptions": ASSUMPTIONS,
    }


def geo_data(family: str, seed: int) -> dict[str, Any]:
    site = _site(family)
    base = _static(site.key)
    pos = {z["id"]: z for z in base["zones"]}
    known = {s["id"]: s for s in base["shelters"]}
    shelters = [
        known.get(s.shelter_id) or {"id": s.shelter_id, "zone": s.zone_id, "lon": pos[s.zone_id]["lon"], "lat": pos[s.zone_id]["lat"], "name": "Temporary refuge area", "assumed": True}
        for s in get_scenario(family, seed).world.shelters
    ]
    return {**base, "shelters": shelters}


@lru_cache(maxsize=16)
def _packed(family: str, seed: int) -> tuple[bytes, bytes]:
    raw = json.dumps(geo_data(family, seed), ensure_ascii=False, separators=(",", ":")).encode()
    return raw, gzip.compress(raw, 6)


@router.get("/api/geo")
def geo(request: Request, family: str, seed: int) -> Response:
    _site(family)
    raw, packed = _packed(family, seed)
    gz = "gzip" in request.headers.get("accept-encoding", "")
    return Response(packed if gz else raw, media_type="application/json", headers={"Vary": "Accept-Encoding", **({"Content-Encoding": "gzip"} if gz else {})})


# --------------------------------------------------------------------------- tiles

TILE_CACHE = Path(__file__).resolve().parents[3] / "data" / "tile_cache"
USGS_MAX, EOX_MAX, TERRAIN_MAX = 16, 14, 14
US_BOXES = ((-125.0, 24.0, -66.5, 49.5), (-161.0, 18.5, -154.5, 22.5))  # lower 48, Hawaii
_down_until = {"imagery": 0.0, "terrain": 0.0}  # after a connection failure, answer from the cache for a while
_missing: set[tuple[str, int, int, int]] = set()


def tile_center(z: int, x: int, y: int) -> tuple[float, float]:
    n = 2**z
    return (x + 0.5) / n * 360.0 - 180.0, math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 0.5) / n))))


def tile_source(kind: str, z: int, x: int, y: int) -> tuple[str, int]:
    """(upstream URL, highest zoom that source really has)."""
    if kind == "terrain":
        return f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png", TERRAIN_MAX
    lon, lat = tile_center(z, x, y)
    if any(w <= lon <= e and s <= lat <= n for w, s, e, n in US_BOXES):
        return f"https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}", USGS_MAX
    # the un-suffixed layer is the 2016 mosaic, the one EOX licenses CC BY 4.0
    return f"https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/GoogleMapsCompatible/{z}/{y}/{x}.jpg", EOX_MAX


def _png(rgba: tuple[int, int, int, int], size: int = 256) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    rows = (b"\0" + bytes(rgba) * size) * size
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


FALLBACK = {"imagery": _png((0, 0, 0, 0)), "terrain": _png((128, 0, 0, 255))}  # transparent; terrarium 0 m


def _path(kind: str, z: int, x: int, y: int) -> Path:
    return TILE_CACHE / kind / str(z) / str(x) / f"{y}.{'png' if kind == 'terrain' else 'jpg'}"


def _media(data: bytes) -> str | None:
    return "image/png" if data.startswith(b"\x89PNG") else "image/jpeg" if data.startswith(b"\xff\xd8") else None


def _download(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; map-tile-cache)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def get_tile(kind: str, z: int, x: int, y: int, timeout: float = 8.0) -> bytes | None:
    """Tile bytes from disk, else from the source (and stored), else None."""
    p = _path(kind, z, x, y)
    if p.exists():
        return p.read_bytes()
    url, top = tile_source(kind, z, x, y)
    if z > top or (kind, z, x, y) in _missing or time.monotonic() < _down_until[kind] or os.environ.get("PIVOT_TILES_OFFLINE") == "1":
        return None
    try:
        data = _download(url, timeout)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            _missing.add((kind, z, x, y))
        return None
    except OSError:  # no network, DNS failure, timeout
        _down_until[kind] = time.monotonic() + 20.0
        return None
    if _media(data) is None:
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_bytes(data)
    try:
        os.replace(tmp, p)
    except OSError:  # Windows: another request is reading the same tile
        tmp.unlink(missing_ok=True)
    return data


@router.get("/api/tiles/{kind}/{z}/{x}/{y}")
def tile(kind: str, z: int, x: int, y: int) -> Response:
    if kind not in FALLBACK:
        raise HTTPException(404, "kind must be imagery or terrain")
    if not (0 <= z <= 22 and 0 <= x < 2**z and 0 <= y < 2**z):
        raise HTTPException(422, "tile is outside the map")
    data = get_tile(kind, z, x, y)
    if data is not None:
        return Response(data, media_type=_media(data), headers={"Cache-Control": "public, max-age=2592000"})
    # A 404 makes the map stretch the coarser tile it already has, which looks better than a hole (or a cliff to 0 m).
    if any(_path(kind, z - k, x >> k, y >> k).exists() for k in range(1, z + 1)):
        return Response(status_code=404, headers={"Cache-Control": "no-store"})
    return Response(FALLBACK[kind], media_type="image/png", headers={"Cache-Control": "no-store", "X-Tile-Fallback": "1"})
