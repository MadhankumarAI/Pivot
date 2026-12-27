"""HTTP API for the Pivot dashboard. Thin wrappers over the real code: nothing here re-implements the simulator,
validator, extractor or baselines.

    python -m pivot.api.server          # http://127.0.0.1:8000

Data it reads (all optional; panels degrade gracefully when a file is missing):
  finetune_kit/data/eval_quick.jsonl     held-out prompts (family, seed, tier, previous plan, changes)
  out/eval/quick_tuned*.jsonl            the model's answers
  out/eval/episodes/specs.jsonl + out/eval/episodes_tuned.jsonl   moment sweep
  out/eval/*/scorecard.json, out/eval/episodes/tuned/episodes.json
"""

import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

os.environ.setdefault("PIVOT_REAL_OFFLINE", "1")

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from pivot.api.live import router as live_router
from pivot.baselines import _eta, alert_only, eta_staged, nearest_shelter_all_now
from pivot.eval.episodes import worlds_for
from pivot.hypotheses import initial_set, update
from pivot.nlp import Gazetteer, extract
from pivot.nlp.gate import decide
from pivot.scenarios.provider import get_scenario
from pivot.schemas.strategy import EvacuateZone, IssueAlert, PlanProposal, ReplanResponse
from pivot.sim import SimVariant, evaluate_robust
from pivot.sim.engine import simulate
from pivot.sim.evaluator import DEFAULT_WEIGHTS, score_outcome
from pivot.tasks.common import rank_candidates
from pivot.tasks.perturb import render_changes
from pivot.validation import validate_proposal

ROOT = Path(__file__).resolve().parents[3]
EVAL = ROOT / "out" / "eval"
app = FastAPI(title="Pivot API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(live_router)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


@lru_cache(maxsize=1)
def _rows() -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in _jsonl(ROOT / "finetune_kit" / "data" / "eval_quick.jsonl")}


@lru_cache(maxsize=8)
def _answers(name: str) -> dict[str, str]:
    return {d["id"]: d["completion"] for d in _jsonl(EVAL / f"{name}.jsonl")}


@lru_cache(maxsize=1)
def _specs() -> dict[str, dict[str, Any]]:
    return {s["episode_id"]: s for s in _jsonl(EVAL / "episodes" / "specs.jsonl")}


@lru_cache(maxsize=1)
def _records() -> dict[str, dict[str, Any]]:
    return {r["episode_id"]: r for r in _jsonl(EVAL / "episodes_tuned.jsonl")}


@lru_cache(maxsize=64)
def _sc(family: str, seed: int):
    return get_scenario(family, seed)


def _xy(world) -> dict[str, tuple[float, float]]:
    return {z.zone_id: (float(z.x_m or 0.0), float(z.y_m or 0.0)) for z in world.zones}


def world_json(world, params) -> dict[str, Any]:
    eta = _eta(world, params)
    zs = _xy(world)
    return {
        "zones": [{"id": z.zone_id, "name": z.name, "x": zs[z.zone_id][0], "y": zs[z.zone_id][1], "pop": z.population, "vulnerable": z.vulnerable_population, "hazard": z.hazard_severity, "eta": None if not math.isfinite(eta.get(z.zone_id, math.inf)) else round(eta[z.zone_id], 1)} for z in world.zones],
        "roads": [{"id": r.road_id, "name": r.name, "from": r.from_zone_id, "to": r.to_zone_id, "length_m": r.length_m, "capacity_vph": r.capacity_vph, "status": r.status.value} for r in world.roads],
        "shelters": [{"id": s.shelter_id, "zone": s.zone_id, "capacity": s.capacity, "occupancy": s.occupancy, "status": s.status.value} for s in world.shelters],
        "hospitals": [{"id": h.hospital_id, "zone": h.zone_id, "beds": h.beds_available, "status": h.status.value} for h in world.hospitals],
        "resources": [{"id": r.resource_id, "type": r.resource_type.value, "qty": r.quantity, "zone": r.location_zone_id} for r in world.resources],
        "weather": world.weather.model_dump(mode="json"),
        "params": {"horizon_min": params.horizon_min, "alert_delay_min": params.alert_delay_min, "free_speed_kmh": params.free_speed_kmh},
    }


def _issues(plan: PlanProposal | None, world) -> list[dict[str, Any]]:
    if plan is None:
        return []
    rep = validate_proposal(plan, world)
    return [{"code": i.code.value, "severity": i.severity.value, "path": i.path, "message": i.message, "entity": i.entity_id} for i in rep.issues]


def _plan_json(plan: PlanProposal | None) -> dict[str, Any] | None:
    return plan.model_dump(mode="json") if plan is not None else None


# --------------------------------------------------------------------------- catalog


@app.get("/api/catalog")
def catalog() -> dict[str, Any]:
    runs = []
    for r in _rows().values():
        if r["task"] == "plan":
            runs.append({"id": r["id"], "family": r["family"], "seed": r["seed"], "tier": r.get("tier"), "real": r["family"].startswith("real:")})
    eps = [{"id": s["episode_id"], "family": s["family"], "seed": s["seed"], "steps": len(s["steps"])} for s in _specs().values()]
    return {"runs": runs, "episodes": eps}


@app.get("/api/world")
def world(family: str, seed: int) -> dict[str, Any]:
    sc = _sc(family, seed)
    return world_json(sc.world, sc.params)


@app.get("/api/plans")
def plans(family: str, seed: int, run_id: str | None = None, label: bool = False) -> dict[str, Any]:
    sc = _sc(family, seed)
    w, p = sc.world, sc.params
    out: dict[str, Any] = {}
    for name, fn in (("alert_only", alert_only), ("nearest_shelter", nearest_shelter_all_now), ("eta_staged", eta_staged)):
        out[name] = _plan_json(fn(w, p))
    if label:
        ranked = rank_candidates(w, p, seed)
        out["search_label"] = _plan_json(ranked[0]["plan"]) if ranked else None
    for key, file in (("model", "quick_tuned"), ("model_constrained", "quick_tuned_con"), ("model_best_of_n", "quick_tuned_bon")):
        text = _answers(file).get(run_id or "")
        if text is None:
            continue
        try:
            out[key] = _plan_json(PlanProposal.model_validate_json(text))
        except Exception as e:  # noqa: BLE001
            out[key] = None
            out[key + "_error"] = str(e)[:300]
    return out


# --------------------------------------------------------------------------- validator / simulator


class PlanReq(BaseModel):
    family: str
    seed: int
    plan: dict[str, Any]
    step: int = 0  # >0: validate against the world after this many episode changes
    episode: str | None = None


def _world_for(req: PlanReq):
    if req.episode:
        sc, worlds, _ = worlds_for(_specs()[req.episode])
        return sc, worlds[req.step]
    sc = _sc(req.family, req.seed)
    return sc, sc.world


@app.post("/api/validate")
def validate(req: PlanReq) -> dict[str, Any]:
    sc, w = _world_for(req)
    try:
        plan = PlanProposal.model_validate(req.plan)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "stage": "schema", "issues": [{"code": "schema", "severity": "error", "path": "", "message": str(e)[:600], "entity": None}]}
    issues = _issues(plan, w)
    return {"ok": not any(i["severity"] == "error" for i in issues), "stage": "semantic", "issues": issues, "n_actions": len(plan.actions)}


@app.post("/api/simulate")
def simulate_plan(req: PlanReq) -> dict[str, Any]:
    sc, w = _world_for(req)
    p = sc.params
    plan = PlanProposal.model_validate(req.plan)
    if not validate_proposal(plan, w).ok:
        raise HTTPException(422, "plan failed validation; the simulator only runs validated plans")
    scores = {}
    for v in SimVariant:
        r = evaluate_robust(w, plan, plan_id="ui", params=p.model_copy(update={"variant": v}), n_runs=6, base_seed=4242)
        scores[v.value] = {"robust": round(r.robust_score, 4), "mean": round(r.mean_score, 4), "worst": round(r.worst_score, 4), "casualties": round(r.mean_casualties, 1), "protected": round(r.mean_protected, 1)}
    out = simulate(w, plan, p, 4242)
    metrics, score, flags = score_outcome(w, out, p, DEFAULT_WEIGHTS)
    zs = _xy(w)
    roads = {r.road_id: r for r in w.roads}
    shelters = {s.shelter_id: s for s in w.shelters}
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
        cohorts.append({"zone": a.zone_id, "shelter": a.shelter_id, "start": round(a.start_min + (p.alert_delay_min if a.zone_id in alerted else p.no_alert_delay_min), 1), "legs": legs, "people": next((z.population for z in w.zones if z.zone_id == a.zone_id), 0)})
    return {
        "scores": scores,
        "single_run": {"score": round(score, 4), "flags": [f.value for f in flags], "metrics": metrics.model_dump(mode="json"), "outcome": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.model_dump(mode="json").items() if k != "fire_eta_min"}},
        "fire_eta_min": {z: (None if not math.isfinite(t) else round(t, 1)) for z, t in out.fire_eta_min.items()},
        "cohorts": cohorts,
        "horizon_min": p.horizon_min,
        "note": "Outcome numbers come from simulate(); the replay positions are derived from its fire arrival times and the plan's schedule.",
    }


# --------------------------------------------------------------------------- incoming data


class ReportReq(BaseModel):
    family: str
    seed: int
    text: str


@app.post("/api/report")
def report(req: ReportReq) -> dict[str, Any]:
    sc = _sc(req.family, req.seed)
    w = sc.world
    claims = extract(req.text, Gazetteer.from_world(w), "ui")
    out = []
    hset = initial_set(w)
    for c in claims:
        d = decide(w, c)
        hset = update(hset, c, k=6)
        out.append({"claim": c.model_dump(mode="json"), "gate": {"status": d.status.value, "reasons": list(d.reasons), "confidence": d.overall_confidence.model_dump(mode="json") if hasattr(d.overall_confidence, "model_dump") else d.overall_confidence, "impact_share": d.impact_share, "question": d.clarification.question if d.clarification else None}})
    return {"claims": out, "hypotheses": [{"id": h.hypothesis_id, "label": h.label, "p": round(h.probability, 3)} for h in hset.top(6)], "entropy": round(hset.entropy(), 3)}


@app.get("/api/episode/{eid}")
def episode(eid: str) -> dict[str, Any]:
    spec = _specs().get(eid)
    if spec is None:
        raise HTTPException(404, "unknown episode")
    sc, worlds, steps = worlds_for(spec)
    rec = _records().get(eid)
    initial = PlanProposal.model_validate(spec["initial_plan"])
    out_steps, plan = [], initial
    for t, ch in enumerate(steps, 1):
        r = rec["steps"][t - 1] if rec else None
        text = render_changes(worlds[t - 1], worlds[t], ch, sc.params)
        step = {"t": t, "changes_text": text, "payloads": spec["steps"][t - 1], "world": world_json(worlds[t], sc.params)}
        if r:
            resp = None
            try:
                resp = ReplanResponse.model_validate_json(r["completion"])
            except Exception:  # noqa: BLE001
                pass
            new_plan = PlanProposal.model_validate(r["plan"])
            step.update({"outcome": r["outcome"], "parsed": r["parsed"], "decision": resp.decision if resp else None, "reason": resp.reason if resp else None,
                         "stale_issues": _issues(plan, worlds[t]), "plan_issues": _issues(new_plan, worlds[t]), "plan": _plan_json(new_plan)})
            plan = new_plan
        out_steps.append(step)
    return {"id": eid, "family": spec["family"], "seed": spec["seed"], "initial_plan": _plan_json(initial), "world0": world_json(worlds[0], sc.params), "steps": out_steps}


@app.get("/api/scorecards")
def scorecards() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("tuned", "tuned_con", "tuned_bon", "base", "cmp_tuned", "cmp_tuned_bon", "cmp_frontier", "dpo"):
        f = EVAL / name / "scorecard.json"
        if f.exists():
            out[name] = json.loads(f.read_text(encoding="utf-8"))
    f = EVAL / "validator_audit" / "audit.json"
    if f.exists():
        out["validator_audit"] = json.loads(f.read_text(encoding="utf-8"))
    f = EVAL / "episodes" / "tuned" / "episodes.json"
    if f.exists():
        out["episodes"] = json.loads(f.read_text(encoding="utf-8"))
    return out


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "rows": len(_rows()), "episodes": len(_specs())}


# --------------------------------------------------------------------------- built web app (one port for the demo)
DIST = ROOT / "web" / "dist"
if (DIST / "index.html").exists():
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    if (DIST / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        if path.startswith("api/"):
            raise HTTPException(404, "not found")
        f = (DIST / path).resolve()
        if path and DIST.resolve() in f.parents and f.is_file():
            return FileResponse(f)
        return FileResponse(DIST / "index.html")  # client-side routes such as /dashboard/simulation


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
