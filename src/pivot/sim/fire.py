"""Fire spread over the zone graph: arrival time of the fire front at each zone.

A deliberately simple, Rothermel-lineage model:
  * head rate of spread  R_h = base * multiplier * moisture_factor * (1 + 0.15 * wind)
  * elliptical growth (Alexander length-to-breadth ratio from wind speed):
        R(theta) = R_h * (1 - e) / (1 - e * cos(theta)),  theta from the downwind direction
  * an isotropic floor (flank spread / spotting) and a slow wind shift broaden the burn
  * variant B uses a rounder ellipse, a bigger floor and a lower wind gain (a structurally
    different model, kept out of training for held-out evaluation)
  * arrival time = shortest path over zone-to-zone edges (Dijkstra) with lognormal noise
  * crews deployed to a zone slow the front entering it (diminishing returns)

This is a relative-comparison model, not a predictor of real fires. See ARCHITECTURE.md.
"""

import heapq
import math

import numpy as np

from pivot.schemas.world import WorldState
from pivot.sim.params import SimParams, SimVariant

INF = float("inf")


class SimulationInputError(ValueError):
    pass


def zone_xy(world: WorldState) -> tuple[list[str], np.ndarray]:
    ids = [z.zone_id for z in world.zones]
    xy = []
    for z in world.zones:
        if z.x_m is None or z.y_m is None:
            raise SimulationInputError(f"zone {z.zone_id} has no x_m/y_m")
        xy.append((z.x_m, z.y_m))
    return ids, np.asarray(xy, dtype=float)


def _neighbour_graph(xy: np.ndarray) -> list[list[int]]:
    """Fire spreads across land: connect each zone to zones within 1.7x its nearest-neighbour distance (min 3)."""
    n = len(xy)
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    np.fill_diagonal(d, INF)
    adj: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        order = np.argsort(d[i])
        nearest = d[i, order[0]] if n > 1 else 0.0
        k = 0
        for j in order:
            if d[i, j] <= 1.7 * nearest or k < 3:
                adj[i].add(int(j))
                adj[int(j)].add(i)
                k += 1
            if k >= 6 or d[i, j] > 3.0 * nearest:
                break
    return [sorted(a) for a in adj]


def head_ros_mpm(world: WorldState, params: SimParams) -> tuple[float, float, float]:
    """Return (head ROS m/min, eccentricity, downwind bearing deg)."""
    w = world.weather
    wind_ms = (w.wind_speed_ms if w.wind_speed_ms is not None else 3.0) * params.wind_speed_factor
    wind_from = (w.wind_dir_deg if w.wind_dir_deg is not None else 270.0) + params.wind_dir_offset_deg
    downwind = (wind_from + 180.0) % 360.0
    moisture = w.fuel_moisture_pct if w.fuel_moisture_pct is not None else 10.0
    moist_f = float(np.clip(math.exp(-0.08 * (moisture - 6.0)), 0.25, 1.6))
    gain = {SimVariant.A: 0.15, SimVariant.B: 0.07, SimVariant.C: 0.10}[params.variant]
    r_h = params.base_ros_mpm * params.spread_multiplier * moist_f * (1.0 + gain * wind_ms)

    u_kmh = wind_ms * 3.6 * 0.4  # mid-flame wind is a fraction of the 10 m wind
    lb = 0.936 * math.exp(0.2566 * u_kmh) + 0.461 * math.exp(-0.1548 * u_kmh) - 0.397
    lb = max(1.0, min(lb, 3.5))
    if params.variant is SimVariant.B:
        lb = 1.0 + 0.4 * (lb - 1.0)
    ecc = math.sqrt(max(lb * lb - 1.0, 0.0)) / lb
    return r_h, ecc, downwind


def arrival_times(
    world: WorldState,
    params: SimParams,
    rng: np.random.Generator,
    crews_by_zone: dict[str, tuple[int, int]] | None = None,
) -> dict[str, float]:
    """Minutes until the fire front reaches each zone (INF if never within reach).

    `crews_by_zone` maps zone_id -> (crew count, start minute). Crews only act if they are
    deployed before the unsuppressed fire arrives.
    """
    ids, xy = zone_xy(world)
    n = len(ids)
    adj = _neighbour_graph(xy)
    r_h, ecc, downwind = head_ros_mpm(world, params)
    # fixed noise per undirected edge so a run is deterministic given the rng state
    noise: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in adj[i]:
            key = (min(i, j), max(i, j))
            if key not in noise:
                noise[key] = float(np.exp(rng.normal(0.0, params.spread_noise_sigma)))

    iso_floor = 0.12 if params.variant is SimVariant.A else 0.22  # flank spread and spotting (A, B)

    def edge_minutes(i: int, j: int, slow: float, t_now: float) -> float:
        dx, dy = xy[j] - xy[i]
        dist = math.hypot(dx, dy)
        bearing = math.degrees(math.atan2(dx, dy)) % 360.0
        wind_now = downwind + params.wind_shift_deg_per_hr * (t_now / 60.0)
        theta = math.radians(((bearing - wind_now + 180.0) % 360.0) - 180.0)
        if params.variant is SimVariant.C:  # structurally different law: cosine falloff, no ellipse
            ros = r_h * (0.30 + 0.70 * max(0.0, math.cos(theta)) ** 1.5)
        else:
            ros = max(r_h * (1.0 - ecc) / (1.0 - ecc * math.cos(theta)), iso_floor * r_h)
        return dist / max(ros, 1e-6) * noise[(min(i, j), max(i, j))] * slow

    def dijkstra(slow: dict[int, float]) -> list[float]:
        best = [INF] * n
        heap: list[tuple[float, int]] = []
        for k, z in enumerate(world.zones):
            if z.hazard_severity > 0:
                t0 = params.ignition_delay_min * float(np.exp(rng.normal(0.0, 0.2)))
                best[k] = t0
                heapq.heappush(heap, (t0, k))
        while heap:
            t, i = heapq.heappop(heap)
            if t > best[i]:
                continue
            for j in adj[i]:
                nt = t + edge_minutes(i, j, slow.get(j, 1.0), t)
                if nt < best[j]:
                    best[j] = nt
                    heapq.heappush(heap, (nt, j))
        return best

    base = dijkstra({})
    if crews_by_zone:
        idx = {z: k for k, z in enumerate(ids)}
        slow: dict[int, float] = {}
        for zid, (count, start) in crews_by_zone.items():
            k = idx.get(zid)
            if k is None or count <= 0 or start >= base[k]:
                continue
            effective = min(count, 8) ** 0.8
            slow[k] = 1.0 + params.crew_suppression_gain * effective
        if slow:
            base = dijkstra(slow)
    return {ids[k]: base[k] for k in range(n)}


def burning_zone_ids(world: WorldState) -> list[str]:
    return [z.zone_id for z in world.zones if z.hazard_severity > 0]
