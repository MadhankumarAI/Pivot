"""Download the map tiles for the demo towns so the 3D map works without internet.

    python scripts/cache_tiles.py                      # estes_park_us and almora_in
    python scripts/cache_tiles.py lahaina_us --dry-run # count only

Safe to stop and rerun: tiles already on disk are skipped.
"""

import argparse
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pivot.api import geo  # noqa: E402
from pivot.realworld.sites import SITES  # noqa: E402

# kind -> [(zooms, km added around the town's bounding box)]: detail in town, coarse to the horizon
PLAN = {"imagery": [(range(6, 11), 80), (range(11, 13), 25), (range(13, 15), 10), (range(15, 17), 2)], "terrain": [(range(6, 11), 80), (range(11, 13), 25), (range(13, 15), 4)]}
LIMIT_MB = 150


def tiles_for(key: str) -> list[tuple[str, int, int, int]]:
    s = SITES[key]
    out = []
    for kind, bands in PLAN.items():
        for zooms, km in bands:
            dlat = s.half_lat + km / 111.0
            dlon = s.half_lon + km / (111.0 * math.cos(math.radians(s.lat)))
            for z in zooms:
                if z > geo.tile_source(kind, z, *_xy(s.lon, s.lat, z))[1]:
                    continue
                x0, y0 = _xy(s.lon - dlon, s.lat + dlat, z)
                x1, y1 = _xy(s.lon + dlon, s.lat - dlat, z)
                out += [(kind, z, x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    return out


def _xy(lon: float, lat: float, z: int) -> tuple[int, int]:
    n = 2**z
    return int((lon + 180) / 360 * n), int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)


def cache_mb() -> float:
    return sum(p.stat().st_size for p in geo.TILE_CACHE.rglob("*") if p.is_file()) / 1e6


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("towns", nargs="*", default=["estes_park_us", "almora_in"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    failed = 0
    for key in a.towns:
        if key not in SITES:
            ap.error(f"unknown town {key}; choose from {', '.join(SITES)}")
        jobs = tiles_for(key)
        todo = [j for j in jobs if not geo._path(*j).exists()]
        print(f"{key}: {len(jobs)} tiles, {len(todo)} to download", flush=True)
        if a.dry_run:
            continue
        if cache_mb() > LIMIT_MB:
            print(f"  stopped: the cache is already over {LIMIT_MB} MB")
            return 1
        t0, bad = time.time(), todo
        for _ in range(3):  # retry the ones that failed
            with ThreadPoolExecutor(8) as ex:
                got = list(ex.map(lambda j: geo.get_tile(*j, timeout=30.0) is not None, bad))
            bad = [j for j, ok in zip(bad, got) if not ok]
            if not bad:
                break
            geo._down_until.update(imagery=0.0, terrain=0.0)
            time.sleep(2)
        failed += len(bad)
        print(f"  done in {time.time() - t0:.0f}s, {len(bad)} unavailable, cache is now {cache_mb():.1f} MB", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
