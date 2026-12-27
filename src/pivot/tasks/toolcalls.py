"""Task: tool and source selection, with a value-of-information oracle.

The agent starts from a situation with some parts withheld ('?' / 'not loaded').
For each subset S of the withheld parts we ask: if the agent fetched exactly
S and planned with defaults for the rest, how good would its plan be on the
TRUE world? The label is the smallest S that is within EPS of the best
achievable, so the model learns to call only tools whose data changes the plan,
and to call nothing when nothing matters.

Planner proxy for the oracle: the ETA-staged heuristic. The final plan in the
transcript is the best plan found on the true world.
"""

import itertools
import json
from typing import Any

import numpy as np

from pivot.baselines import _eta, eta_staged
from pivot.scenarios import Family
from pivot.scenarios.provider import get_scenario
from pivot.schemas.events import FacilityStatus, RoadStatus
from pivot.schemas.strategy import proposal_json_schema
from pivot.schemas.tools import ToolCall
from pivot.schemas.world import WeatherState
from pivot.sim import SimParams, evaluate_robust
from pivot.tasks.common import SYSTEMS, rank_candidates
from pivot.tasks.wildfire_tools import TOOL_OF_ASPECT, TOOL_ORDER, make_registry, openai_tools
from pivot.view import estimate_tokens, render_plan, render_world

EPS = 0.01
ASPECTS = ("weather", "roads", "shelters", "forecast")
DEFAULT_WEATHER = WeatherState(wind_speed_ms=3.0, wind_dir_deg=270.0, temp_c=30.0, rel_humidity_pct=25.0, fuel_moisture_pct=10.0)


def _assumed_world(world, revealed: set[str], hidden: set[str]):
    """What the agent assumes about the withheld parts it did not fetch."""
    unknown = hidden - revealed
    w = world
    if "weather" in unknown:
        w = w.model_copy(update={"weather": DEFAULT_WEATHER})
    if "roads" in unknown:
        w = w.model_copy(update={"roads": tuple(r.model_copy(update={"status": RoadStatus.OPEN}) for r in w.roads)})
    if "shelters" in unknown:
        w = w.model_copy(update={"shelters": tuple(s.model_copy(update={"status": FacilityStatus.OPEN, "occupancy": 0}) for s in w.shelters)})
    return w


def _make_hidden_matter(world, params: SimParams, hidden: set[str], rng: np.random.Generator):
    """Half the time, make withheld road/shelter facts consequential (a route road is blocked, a used
    shelter is closed), so some tool calls genuinely matter and the oracle has something to find."""
    ref = eta_staged(world, params)
    if ref is None:
        return world
    used_roads = sorted({r for a in ref.actions if a.type == "evacuate_zone" for r in a.route_road_ids})
    used_shelters = sorted({a.shelter_id for a in ref.actions if a.type == "evacuate_zone"})
    if "roads" in hidden and used_roads and rng.random() < 0.5:
        rid = str(rng.choice(used_roads))
        world = world.model_copy(update={"roads": tuple(r.model_copy(update={"status": RoadStatus.BLOCKED}) if r.road_id == rid else r for r in world.roads)})
    if "shelters" in hidden and used_shelters and rng.random() < 0.5:
        sid = str(rng.choice(used_shelters))
        world = world.model_copy(update={"shelters": tuple(s.model_copy(update={"status": FacilityStatus.CLOSED}) if s.shelter_id == sid else s for s in world.shelters)})
    return world


def oracle(world, params: SimParams, hidden: set[str], seed: int, n_runs: int = 3) -> tuple[set[str], dict[str, float]]:
    values: dict[frozenset, float] = {}
    for r in range(len(hidden) + 1):
        for subset in itertools.combinations(sorted(hidden), r):
            revealed = set(subset)
            w_s = _assumed_world(world, revealed, hidden)
            p_s = params if ("forecast" not in hidden or "forecast" in revealed) else SimParams()
            plan = eta_staged(w_s, p_s)
            values[frozenset(revealed)] = evaluate_robust(world, plan, plan_id="o", params=params, n_runs=n_runs, base_seed=seed).robust_score if plan else -9.0
    best = max(values.values())
    ok = [s for s, v in values.items() if v >= best - EPS]
    pick = min(ok, key=lambda s: (len(s), [TOOL_ORDER.index(TOOL_OF_ASPECT[a]) for a in sorted(s)]))
    return set(pick), {"+".join(sorted(k)) or "none": round(v, 4) for k, v in values.items()}


def build(cfg: dict[str, Any], split: str, seed: int, families: tuple[Family, ...], counter=None) -> dict[str, Any] | None:
    count = counter or estimate_tokens
    fam0 = families[seed % len(families)]
    family = str(getattr(fam0, "value", fam0))
    sc = get_scenario(family, cfg["seed"] * 1_000_000 + seed)
    world, params = sc.world, sc.params
    rng = np.random.default_rng([cfg["seed"], seed, 37])
    hidden = {a for a in ASPECTS if rng.random() < 0.5}
    if not hidden and rng.random() < 0.85:
        hidden = {str(rng.choice(ASPECTS))}
    world = _make_hidden_matter(world, params, hidden, rng)
    chosen, values = oracle(world, params, hidden, seed)

    ranked = rank_candidates(world, params, seed, n_random=cfg["n_random"], search_iters=cfg["search_iters"], n_runs=cfg["n_runs"])
    if not ranked:
        return None
    plan = ranked[0]["plan"]

    reg = make_registry(world, params)
    try:
        tools = openai_tools(reg)
        user = render_world(world, _eta(world, params), frozenset(hidden))
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEMS["tools"]}, {"role": "user", "content": user}]
        calls = [TOOL_OF_ASPECT[a] for a in sorted(chosen, key=lambda a: TOOL_ORDER.index(TOOL_OF_ASPECT[a]))]
        if calls:
            messages.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": n, "arguments": "{}"}} for n in calls]})
            for i, n in enumerate(calls):
                res = reg.dispatch(ToolCall(call_id=f"c{i}", tool_name=n, arguments={}))
                if res.status.value != "ok":
                    return None
                messages.append({"role": "tool", "name": n, "content": json.dumps(res.data, separators=(",", ":"))})
    finally:
        reg.close()
    messages.append({"role": "assistant", "content": render_plan(plan)})
    tokens = sum(count(m.get("content", "")) + 4 + (count(json.dumps(m["tool_calls"])) if "tool_calls" in m else 0) for m in messages) + count(json.dumps(tools))
    return {
        "task": "tools", "split": split, "scenario_id": sc.scenario_id, "family": family, "tokens": tokens,
        "messages": messages, "tools": tools, "json_schema": proposal_json_schema(world),
        "dpo": None,
        "rl": {"task": "tools", "family": family, "seed": cfg["seed"] * 1_000_000 + seed, "oracle_calls": calls, "hidden": sorted(hidden), "prompt": messages[:2]},
        "meta": {"hidden": sorted(hidden), "calls": calls, "oracle_values": values, "n_calls": len(calls), "robust": ranked[0]["robust"]},
    }
