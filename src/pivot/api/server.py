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
from pydantic import BaseModel, Field

from pivot.api.geo import router as geo_router
from pivot.api.council import router as council_router
from pivot.api.council import run_sim
from pivot.api.live import router as live_router
from pivot.baselines import _eta, alert_only, eta_staged, nearest_shelter_all_now
from pivot.council import block_roads, check
from pivot.eval.episodes import worlds_for
from pivot.hypotheses import initial_set, update
from pivot.nlp import Gazetteer, extract
from pivot.nlp.gate import decide
from pivot.scenarios.provider import get_scenario
from pivot.schemas.strategy import PlanProposal, ReplanResponse
from pivot.tasks.common import rank_candidates
from pivot.tasks.perturb import render_changes

ROOT = Path(__file__).resolve().parents[3]
EVAL = ROOT / "out" / "eval"
app = FastAPI(title="Pivot API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(live_router)
app.include_router(council_router)
app.include_router(geo_router)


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


def _issues(plan: PlanProposal | None, world, blocked: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    if plan is None:
        return []
    return [{"code": i.code.value, "severity": i.severity.value, "path": i.path, "message": i.message, "entity": i.entity_id} for i in check(plan, world, blocked)]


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
    blocked: list[str] = Field(default_factory=list, max_length=20)  # roads the viewer has blocked


def _world_for(req: PlanReq):
    if req.episode:
        sc, worlds, _ = worlds_for(_specs()[req.episode])
        return sc, _blocked(worlds[req.step], req.blocked)
    sc = _sc(req.family, req.seed)
    return sc, _blocked(sc.world, req.blocked)


def _blocked(w, roads: list[str]):
    try:
        return block_roads(w, roads)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/api/validate")
def validate(req: PlanReq) -> dict[str, Any]:
    sc, w = _world_for(req)
    try:
        plan = PlanProposal.model_validate(req.plan)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "stage": "schema", "issues": [{"code": "schema", "severity": "error", "path": "", "message": str(e)[:600], "entity": None}]}
    issues = _issues(plan, w, tuple(req.blocked))
    return {"ok": not any(i["severity"] == "error" for i in issues), "stage": "semantic", "issues": issues, "n_actions": len(plan.actions)}


@app.post("/api/simulate")
def simulate_plan(req: PlanReq) -> dict[str, Any]:
    sc, w = _world_for(req)
    plan = PlanProposal.model_validate(req.plan)
    if any(i.severity.value == "error" for i in check(plan, w, tuple(req.blocked))):
        raise HTTPException(422, "plan failed validation; the simulator only runs validated plans")
    return run_sim(w, sc.params, plan)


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
