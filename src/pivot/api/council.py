"""POST /api/council: run the planner council on one world, with any roads the viewer has blocked.

Also home of `run_sim`, the one function that turns a validated plan into what the dashboard replays
(/api/simulate uses it too).
"""

import json
import math
import threading
from collections import OrderedDict, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from pivot.baselines import alert_only
from pivot.council import CONFIRM_RUNS, CONFIRM_SEED, LABELS, Candidate, CouncilResult, block_roads, check, convene, typical_draw
from pivot.scenarios.provider import get_scenario
from pivot.schemas.strategy import AirliftZone, EvacuateZone, IssueAlert, PlanProposal
from pivot.sim import SimVariant, evaluate_robust
from pivot.sim.engine import simulate
from pivot.sim.params import DT_MIN
from pivot.sim.evaluator import DEFAULT_WEIGHTS, score_outcome

ROOT = Path(__file__).resolve().parents[3]
REPLAY_SEED = 4242
MAX_EXPLORED = 160
router = APIRouter()
_lock = threading.Lock()  # one council at a time: it is CPU-bound and the demo laptop is small
_done: "OrderedDict[str, dict[str, Any]]" = OrderedDict()  # recent answers; the council is deterministic, so a repeat is exact


@lru_cache(maxsize=32)
def _scenario(family: str, seed: int):
    return get_scenario(family, seed)


def run_sim(world, params, plan: PlanProposal, *, n_runs: int = 6, base_seed: int = REPLAY_SEED, replay: tuple[Any, int] | None = None) -> dict[str, Any]:
    """Scores over perturbed worlds, one replayable run, and where the convoys and helicopters are during it.

    `replay` is the (params, seed) of the run to replay; default: the scenario's own parameters and a fixed seed.
    """
    p = params
    scores = {}
    for v in SimVariant:
        r = evaluate_robust(world, plan, plan_id="ui", params=p.model_copy(update={"variant": v}), n_runs=n_runs, base_seed=base_seed)
        scores[v.value] = {"robust": round(r.robust_score, 4), "mean": round(r.mean_score, 4), "worst": round(r.worst_score, 4), "casualties": round(r.mean_casualties, 1), "protected": round(r.mean_protected, 1)}
    p, replay_seed = replay or (params, REPLAY_SEED)
    trace: list[dict[str, float]] = []
    log: list[dict[str, Any]] = []
    flow: list[dict[str, Any]] = []
    out = simulate(world, plan, p, replay_seed, trace=trace, airlift_log=log, road_log=flow)
    metrics, score, flags = score_outcome(world, out, p, DEFAULT_WEIGHTS)
    zs = {z.zone_id: (float(z.x_m or 0.0), float(z.y_m or 0.0)) for z in world.zones}
    roads = {r.road_id: r for r in world.roads}
    shelters = {s.shelter_id: s for s in world.shelters}
    speed = p.free_speed_kmh * 1000.0 / 60.0 * {"A": 1.0, "B": 0.8, "C": 0.7}[p.variant.value]
    alerted = {z for a in plan.actions if isinstance(a, IssueAlert) for z in a.zone_ids}
    cohorts = []
    for a in plan.actions:
        if not isinstance(a, EvacuateZone) or a.zone_id not in zs:
            continue
        cur, t = a.zone_id, a.start_min + (p.alert_delay_min if a.zone_id in alerted else p.no_alert_delay_min)
        legs = []
        for rid in a.route_road_ids:
            r = roads.get(rid)
            if r is None:
                continue
            nxt = r.to_zone_id if r.from_zone_id == cur else r.from_zone_id
            if nxt is None or nxt not in zs:
                continue
            dt = r.length_m / speed
            legs.append({"road": rid, "from": cur, "to": nxt, "t0": round(t, 1), "t1": round(t + dt, 1)})
            cur, t = nxt, t + dt
        sz = shelters[a.shelter_id].zone_id if a.shelter_id in shelters else cur
        if cur != sz and sz in zs:
            dt = math.dist(zs[cur], zs[sz]) / speed
            legs.append({"road": None, "from": cur, "to": sz, "t0": round(t, 1), "t1": round(t + dt, 1)})
        cohorts.append({"zone": a.zone_id, "shelter": a.shelter_id, "start": round(a.start_min + (p.alert_delay_min if a.zone_id in alerted else p.no_alert_delay_min), 1), "legs": legs, "people": next((z.population for z in world.zones if z.zone_id == a.zone_id), 0)})
    sorties: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for s in log:
        sorties[(s["zone"], s["shelter"], s["resource"])].append({"t0": round(s["t0"], 1), "t1": round(s["t1"], 1), "people": round(s["people"], 1), "vulnerable": round(s["vulnerable"], 1)})
    traffic: dict[str, dict[str, Any]] = {}
    departures: dict[str, list[list[float]]] = defaultdict(list)
    for row in flow:  # rows come in time order; several groups can share a road in one step
        d = traffic.setdefault(row["road"], {"steps": [], "by": defaultdict(float)})
        if not d["steps"] or d["steps"][-1][0] != row["t"]:
            d["steps"].append([row["t"], 0.0, 0.0, row["cap"]])
        d["steps"][-1][1] += row["moved"]
        d["steps"][-1][2] += row["queue"] - row["moved"]
        d["by"][row["zone"]] += row["moved"]
        if row["leg"] == 0 and row["moved"] > 0:
            departures[row["zone"]].append([row["t"], round(row["moved"], 2)])
    return {
        "scores": scores,
        "single_run": {"score": round(score, 4), "flags": [f.value for f in flags], "metrics": metrics.model_dump(mode="json"), "outcome": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.model_dump(mode="json").items() if k != "fire_eta_min"}},
        "fire_eta_min": {z: (None if t < 0 or not math.isfinite(t) else round(t, 1)) for z, t in out.fire_eta_min.items()},
        "cohorts": cohorts,
        "airlifts": [{"zone": a.zone_id, "shelter": a.shelter_id, "resource": a.resource_id, "start": a.start_min, "sorties": sorties[(a.zone_id, a.shelter_id, a.resource_id)]} for a in plan.actions if isinstance(a, AirliftZone)],
        "trace": [{k: (int(v) if k == "t" else round(v, 1)) for k, v in row.items()} for row in trace],
        # people, not vehicles: steps = [minute, let in, still waiting, limit] for each time step in use
        "traffic": {r: {"steps": [[t, round(a, 2), round(b, 2), round(c, 2)] for t, a, b, c in d["steps"]], "by": {z: round(n, 1) for z, n in d["by"].items()}} for r, d in traffic.items()},
        "departures": departures,
        "physics": {"step_min": DT_MIN, "persons_per_vehicle": p.persons_per_vehicle, "background_traffic": round(p.background_traffic, 3), "speed_kmh": round(speed * 60 / 1000, 1)},
        "horizon_min": p.horizon_min,
        "note": "Outcome numbers come from simulate(); the replay positions are derived from its fire arrival times and the plan's schedule.",
    }


# ------------------------------------------------------------------------------------- the model's plan


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


@lru_cache(maxsize=1)
def _stored() -> dict[tuple[str, int], str]:
    ids = {r["id"]: (r["family"], r["seed"]) for r in _jsonl(ROOT / "finetune_kit" / "data" / "eval_quick.jsonl") if r["task"] == "plan"}
    return {ids[d["id"]]: d["completion"] for d in _jsonl(ROOT / "out" / "eval" / "quick_tuned_bon.jsonl") if d["id"] in ids}


def model_plan_for(family: str, seed: int, world, params) -> tuple[PlanProposal | None, str]:
    """The model's own answer for this world: last live generation, else the stored evaluation answer, else fail closed."""
    from pivot.api.live import GenReq, _cache_get, _cache_key

    hit = _cache_get(_cache_key(GenReq(family=family, seed=seed)))
    if hit and hit.get("plan"):
        return PlanProposal.model_validate(hit["plan"]), "fail-closed" if hit.get("fallback") else "live-cache"
    text = _stored().get((family, seed))
    if text:
        try:
            plan = PlanProposal.model_validate_json(text)
            if not any(i.severity.value == "error" for i in check(plan, world)):
                return plan, "stored"
        except ValueError:
            pass
    return alert_only(world, params), "fail-closed"


# --------------------------------------------------------------------------------------------- endpoint


class CouncilReq(BaseModel):
    family: str
    seed: int
    blocked: list[str] = Field(default_factory=list, max_length=20)
    model_plan: dict[str, Any] | None = None


def _candidate_json(c: Candidate, r: CouncilResult, source: str) -> dict[str, Any]:
    label, author = LABELS[c.id]
    if c is r.winner:
        status, why = "winner", "Fewest expected casualties across simulators A and B. The model's own plan is kept unless another saves at least 1% more."
    elif not c.ok:
        status, why = "rejected", next(i.message for i in c.issues if i.severity.value == "error")
    else:
        gap = c.selection_casualties - r.winner.selection_casualties
        status, why = "beaten", f"{gap:,.0f} more expected casualties than the winner." if gap >= 0.5 else "No better than the winner."
    if c.id == "model" and source == "fail-closed":
        label = "Fine-tuned model (fell back to alert only)"
    return {
        "id": c.id, "label": label, "author": author, "plan": c.plan.model_dump(mode="json"), "status": status,
        "issues": [{"code": i.code.value, "severity": i.severity.value, "path": i.path, "message": i.message, "entity": i.entity_id} for i in c.issues],
        "casualties": {k: round(v, 1) for k, v in c.casualties.items()} if c.casualties else None,
        "evacuated_zones": [a.zone_id for a in c.plan.actions if isinstance(a, EvacuateZone)],
        "airlifts": [{"zone": a.zone_id, "shelter": a.shelter_id, "resource": a.resource_id, "quantity": a.quantity} for a in c.plan.actions if isinstance(a, AirliftZone)],
        "why": why,
    }


def _explored_json(r: CouncilResult) -> list[dict[str, Any]]:
    keep = set(range(len(r.explored)))
    if len(keep) > MAX_EXPLORED:  # keep an even sample, in the order they were tried
        keep = {round(k * (len(r.explored) - 1) / (MAX_EXPLORED - 1)) for k in range(MAX_EXPLORED)}
    return [{
        "routes": [{"zone": a.zone_id, "shelter": a.shelter_id, "roads": list(a.route_road_ids)} for a in e.plan.actions if isinstance(a, EvacuateZone)],
        "airlifts": [{"zone": a.zone_id, "shelter": a.shelter_id} for a in e.plan.actions if isinstance(a, AirliftZone)],
        "casualties": round(e.casualties, 1), "accepted": e.accepted,
    } for k, e in enumerate(r.explored) if k in keep]


@router.post("/api/council")
def council(req: CouncilReq) -> dict[str, Any]:
    key = json.dumps(req.model_dump(), sort_keys=True)
    try:
        sc = _scenario(req.family, req.seed)
        blocked = tuple(dict.fromkeys(req.blocked))
        w = block_roads(sc.world, blocked)
    except (ValueError, KeyError) as e:
        raise HTTPException(422, str(e)) from e
    if req.model_plan is not None:
        try:
            plan, source = PlanProposal.model_validate(req.model_plan), "supplied"
        except ValueError as e:
            raise HTTPException(422, f"model_plan is not a plan: {str(e)[:300]}") from e
    else:
        plan, source = model_plan_for(req.family, req.seed, sc.world, sc.params)
    key += plan.model_dump_json() if plan else ""
    with _lock:
        if key in _done:
            _done.move_to_end(key)
            return {**_done[key], "repeat": True}
        try:
            r = convene(w, sc.params, plan, seed=req.seed, blocked=blocked)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        model = next((c for c in r.candidates if c.id == "model"), None)
        shown, note = model, None
        if model is None or not model.ok:  # exactly what the live path does with a rejected plan
            shown = next(c for c in r.candidates if c.id == "alert")
            note = "The model's plan is not executable in this world, so the model side shows the safe fallback: alert only."
            source = "fail-closed"
        draws = {"n_runs": CONFIRM_RUNS, "base_seed": req.seed + CONFIRM_SEED,  # the same worlds the decision used
                 "replay": typical_draw(w, sc.params, [shown.plan, r.winner.plan], req.seed)}
        out = {
            "seconds": round(r.seconds, 1), "sims_run": r.sims_run, "plans_tested": r.plans_tested, "blocked": list(blocked),
            "model_id": "model", "winner_id": r.winner.id, "model_source": source, "model_note": note,
            "candidates": [_candidate_json(c, r, source if c.ok else "") for c in r.candidates],
            "explored": _explored_json(r), "reasons": r.reasons,
            "sims": {"model": run_sim(w, sc.params, shown.plan, **draws), "winner": run_sim(w, sc.params, r.winner.plan, **draws)},
            "cut_off_zones": r.cut_off_zones, "repeat": False,
        }
        _done[key] = out
        while len(_done) > 12:
            _done.popitem(last=False)
        return out
