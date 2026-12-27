"""Experimental design: which scenarios go into the dataset (difficulty-balanced, stratified).

Problem with plain random sampling: most random wildfire scenarios are benign (the fire never
threatens much), so "do nothing" wins a large share and the model learns to under-react. The fix is
to stratify on DIFFICULTY, measured the same way for every scenario before it is chosen:

    difficulty = mean casualty fraction of doing nothing (alert only) over a few perturbed runs

Tiers (do-nothing casualty fraction):  trivial < 0.5%,  moderate 0.5-4%,  serious 4-12%,  severe > 12%.
Target shares: 10 / 30 / 35 / 25. Within each tier we also balance wind-speed terciles, so wind regime
does not correlate with difficulty. `select_seeds` scans seeds in order and accepts a scenario only if
its (tier, wind) cell still has room: deterministic, auditable, and it records the design so the
datasheet can report what was sampled and why.
"""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from pivot.baselines import alert_only
from pivot.scenarios.provider import get_scenario
from pivot.sim import evaluate_robust

TIERS = ("trivial", "moderate", "serious", "severe")
TIER_SHARES = {"trivial": 0.10, "moderate": 0.30, "serious": 0.35, "severe": 0.25}
TIER_EDGES = (0.005, 0.04, 0.12)
WIND_EDGES = (4.0, 8.0)  # m/s terciles (10 m wind)


def difficulty(world, params, seed: int = 0, n_runs: int = 3) -> float:
    plan = alert_only(world, params)
    if plan is None:
        return 0.0
    ev = evaluate_robust(world, plan, plan_id="d", params=params, n_runs=n_runs, base_seed=seed)
    pop = max(1.0, float(sum(z.population for z in world.zones)))
    return float(ev.mean_casualties / pop)


def tier_of(d: float) -> str:
    return TIERS[int(np.searchsorted(TIER_EDGES, d, side="right"))]


def wind_bin(world) -> int:
    w = world.weather.wind_speed_ms or 0.0
    return int(np.searchsorted(WIND_EDGES, w, side="right"))


@dataclass
class Design:
    family: str
    split: str
    seeds: list[int] = field(default_factory=list)
    tiers: dict[str, int] = field(default_factory=dict)
    cells: dict[str, int] = field(default_factory=dict)
    scanned: int = 0
    accepted_difficulty: list[float] = field(default_factory=list)


def select_seeds(family: str, n: int, *, start: int = 0, max_scan_factor: int = 12) -> Design:
    """Pick `n` seeds from `start` upward so tier shares (and wind terciles within tiers) match the target."""
    quota = {t: max(1, round(n * s)) for t, s in TIER_SHARES.items()}
    per_cell = {t: max(1, int(np.ceil(q / 3))) for t, q in quota.items()}
    got_tier: Counter = Counter()
    got_cell: Counter = Counter()
    d = Design(family, "", [])
    seed = start
    while len(d.seeds) < n and d.scanned < n * max_scan_factor:
        try:
            sc = get_scenario(family, seed)
        except Exception:  # a real site may fail for a given seed (e.g. too sparse): skip it
            seed += 1
            d.scanned += 1
            continue
        diff = difficulty(sc.world, sc.params, seed)
        t = tier_of(diff)
        cell = (t, wind_bin(sc.world))
        if got_tier[t] < quota[t] and got_cell[cell] < per_cell[t]:
            d.seeds.append(seed)
            got_tier[t] += 1
            got_cell[cell] += 1
            d.accepted_difficulty.append(diff)
        seed += 1
        d.scanned += 1
    # if some tier is rare (e.g. few severe cases) top up with the nearest tiers rather than under-filling
    while len(d.seeds) < n and d.scanned < n * max_scan_factor * 2:
        try:
            sc = get_scenario(family, seed)
        except Exception:
            seed += 1
            d.scanned += 1
            continue
        diff = difficulty(sc.world, sc.params, seed)
        t = tier_of(diff)
        if got_tier[t] < quota[t] + 2:
            d.seeds.append(seed)
            got_tier[t] += 1
            d.accepted_difficulty.append(diff)
        seed += 1
        d.scanned += 1
    d.tiers = dict(got_tier)
    d.cells = {f"{t}/wind{w}": c for (t, w), c in got_cell.items()}
    return d
