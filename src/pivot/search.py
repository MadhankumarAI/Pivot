"""Simulator-guided local search: the strongest no-LLM teacher and the 'search baseline' rung.

Starts from a valid plan and improves it by trying small changes in the simulator, keeping
what scores better (with a little simulated annealing so it can leave local optima). Every
candidate is validated before it is simulated, so the output is always an executable plan.

Moves: shift one start time; start everyone immediately; reassign a shelter; stop or add an
evacuation; deploy, resize or remove crews (partial quantities); switch a route road to
evacuation-only or contraflow.

Scoring can be an ensemble over simulator variants (`variants=`), so the plan is not tuned to
the quirks of one simulator structure. The search uses its own seed stream so plans are not tuned
to the exact random draws later used to label them.
"""

import math
from collections.abc import Callable

import numpy as np

from pivot.baselines import _eta
from pivot.routing import shortest_route
from pivot.schemas.events import FacilityStatus
from pivot.schemas.strategy import PlanProposal
from pivot.schemas.world import WorldState
from pivot.sim import SimParams, SimVariant, evaluate_robust
from pivot.validation import validate_proposal

SEARCH_SEED_OFFSET = 10_000
NAME = "Simulator-refined search"
WHY = "Started from the best baseline plan and improved start times, shelter choices, evacuated zones, road rules and crew deployment by testing each change in the simulator."


def _try(world: WorldState, name: str, rationale: str, actions: list[dict]) -> PlanProposal | None:
    evac_zones = [a["zone_id"] for a in actions if a["type"] == "evacuate_zone"]
    fixed = []
    for a in actions:
        if a["type"] == "issue_alert" and evac_zones:
            a = {**a, "zone_ids": evac_zones[:50]}  # keep alerts in step with evacuated zones
        fixed.append(a)
    if not fixed:
        return None
    try:
        p = PlanProposal.model_validate({"rationale": rationale, "strategy_name": name, "assumptions": [], "actions": fixed})
    except Exception:
        return None
    return p if validate_proposal(p, world).ok else None


def ensemble_scorer(world: WorldState, params: SimParams, variants: tuple[SimVariant, ...], n_runs: int, seed: int) -> Callable[[PlanProposal], float]:
    """Mean robust score over simulator variants (structures), so labels do not depend on one model."""
    ps = [params.model_copy(update={"variant": v}) for v in variants]
    return lambda p: float(np.mean([evaluate_robust(world, p, plan_id="s", params=q, n_runs=n_runs, base_seed=seed).robust_score for q in ps]))


def search_refine(
    world: WorldState,
    params: SimParams,
    base: PlanProposal,
    *,
    seed: int,
    iters: int = 30,
    n_runs: int = 4,
    scorer: Callable[[PlanProposal], float] | None = None,
    variants: tuple[SimVariant, ...] | None = None,
) -> PlanProposal:
    rng = np.random.default_rng([seed, 99])
    sseed = seed + SEARCH_SEED_OFFSET
    if scorer is None:
        scorer = ensemble_scorer(world, params, variants or (params.variant,), n_runs, sseed)
    cur = best = base
    cur_score = best_score = scorer(cur)

    open_shelters = [s for s in world.shelters if s.status is FacilityStatus.OPEN]
    crews = [r for r in world.resources if r.resource_type.value in ("fire_crew", "helicopter") and r.quantity > 0]
    eta = _eta(world, params)
    threat = np.array([z.population if 0 <= eta[z.zone_id] < 480 else 0.1 for z in world.zones], dtype=float)
    threat = threat / threat.sum()
    t0 = 0.01 * max(1.0, abs(best_score))

    for it in range(iters):
        temp = t0 * (1.0 - it / max(1, iters))
        actions = [a.model_dump(mode="json") for a in cur.actions]
        evac_idx = [i for i, a in enumerate(actions) if a["type"] == "evacuate_zone"]
        move = int(rng.choice(8, p=[0.22, 0.08, 0.12, 0.10, 0.10, 0.14, 0.12, 0.12]))
        if move == 0 and evac_idx:  # shift one start time
            i = int(rng.choice(evac_idx))
            actions[i]["start_min"] = int(np.clip(actions[i]["start_min"] + rng.choice([-60, -30, -15, -5, 5, 15, 30]), 0, 360))
        elif move == 1 and evac_idx:  # everyone leaves now
            for i in evac_idx:
                actions[i]["start_min"] = 0
        elif move == 2 and evac_idx and len(open_shelters) > 1:  # reassign shelter
            i = int(rng.choice(evac_idx))
            s = open_shelters[int(rng.integers(0, len(open_shelters)))]
            route = shortest_route(world, actions[i]["zone_id"], s.zone_id)
            if route:
                actions[i]["shelter_id"], actions[i]["route_road_ids"] = s.shelter_id, route
        elif move == 3 and evac_idx and (len(evac_idx) > 1 or any(a["type"] == "issue_alert" for a in actions)):  # stop evacuating a zone
            actions.pop(int(rng.choice(evac_idx)))
        elif move == 4 and open_shelters:  # evacuate one more zone, biased to threatened ones
            done = {actions[i]["zone_id"] for i in evac_idx}
            idx = [k for k, z in enumerate(world.zones) if z.zone_id not in done]
            if idx:
                w = threat[idx] / threat[idx].sum()
                z = world.zones[int(rng.choice(idx, p=w))]
                s = open_shelters[int(rng.integers(0, len(open_shelters)))]
                route = shortest_route(world, z.zone_id, s.zone_id)
                if route:
                    actions.append({"type": "evacuate_zone", "action_id": f"X{len(actions)}", "start_min": int(rng.choice([0, 0, 15, 45, 90])), "zone_id": z.zone_id, "shelter_id": s.shelter_id, "route_road_ids": route})
        elif move == 5 and crews:  # deploy / resize / remove crews (partial quantities)
            dep = [i for i, a in enumerate(actions) if a["type"] == "deploy_resource"]
            r = float(rng.random())
            if dep and r < 0.35:
                actions.pop(int(rng.choice(dep)))
            elif dep and r < 0.6:
                i = int(rng.choice(dep))
                res = next(c for c in crews if c.resource_id == actions[i]["resource_id"])
                actions[i]["quantity"] = int(np.clip(actions[i]["quantity"] + rng.choice([-2, -1, 1, 2]), 1, res.quantity))
            else:
                res = crews[int(rng.integers(0, len(crews)))]
                z = world.zones[int(rng.choice(len(world.zones), p=threat))]
                used = sum(a["quantity"] for a in actions if a["type"] == "deploy_resource" and a["resource_id"] == res.resource_id)
                if used < res.quantity:
                    actions.append({"type": "deploy_resource", "action_id": f"C{len(actions)}", "start_min": 0, "resource_id": res.resource_id, "quantity": int(rng.integers(1, res.quantity - used + 1)), "target_zone_id": z.zone_id})
        elif move in (6, 7) and evac_idx:  # road rules on roads the routes use
            used_roads = sorted({r for i in evac_idx for r in actions[i]["route_road_ids"]})
            rid = str(rng.choice(used_roads))
            existing = [i for i, a in enumerate(actions) if a["type"] == "set_road_rule" and a["road_id"] == rid]
            if existing:
                actions.pop(existing[0])
            else:
                actions.append({"type": "set_road_rule", "action_id": f"R_{rid}_{it}", "start_min": 0, "road_id": rid, "rule": str(rng.choice(["evacuation_only", "evacuation_only", "contraflow"]))})
        cand = _try(world, NAME, WHY, actions)
        if cand is None or cand == cur:
            continue
        sc = scorer(cand)
        if sc > cur_score + 1e-9 or (temp > 0 and rng.random() < math.exp((sc - cur_score) / temp)):
            cur, cur_score = cand, sc
            if cur_score > best_score + 1e-9:
                best, best_score = cur, cur_score
    return best.model_copy(update={"strategy_name": NAME, "rationale": WHY})
