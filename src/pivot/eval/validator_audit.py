"""Audit the semantic validator itself.

    python -m pivot.eval.validator_audit --rows finetune_kit/data/eval_quick.jsonl --out out/eval/validator_audit

Three independent angles on "can the validator be trusted?":
  1. mutation test    take plans known to be valid, inject ONE specific fault, check the validator names it
  2. reference fuzz   a second, separately written checker (plain dicts, written from the rule list, not from the
                      production code) is compared with the production validator on thousands of random plans
  3. versus simulator the simulator moves people physically and counts shelter overflow without using the
                      validator's static capacity sum, so the two give an outside view of the capacity rule

Limits (also written into the report): the reference checker has the same author and the same rule list, so it
catches implementation slips, not a wrong rule; the rules themselves need domain-expert review.
"""

import argparse
import copy
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from pivot.baselines import baseline_candidates
from pivot.scenarios.provider import get_scenario
from pivot.schemas.common import EntityKind
from pivot.schemas.events import FacilityStatus, RoadStatus
from pivot.schemas.quality import IssueCode
from pivot.schemas.strategy import PlanProposal
from pivot.schemas.world import WorldState
from pivot.validation import validate_proposal

U, CAP, SHU = IssueCode.UNKNOWN_ENTITY, IssueCode.SHELTER_CAPACITY_EXCEEDED, IssueCode.SHELTER_UNAVAILABLE
OVER, RB, RC, RD = IssueCode.RESOURCE_OVERBOOKED, IssueCode.ROUTE_BLOCKED, IssueCode.ROUTE_CLOSED_BY_PLAN, IssueCode.ROUTE_DISCONTINUOUS
CF, AV, ST = IssueCode.CONFLICTING_ACTIONS, IssueCode.ASSUMPTION_VIOLATED, IssueCode.STALE_WORLD_STATE


# ----------------------------------------------------------------------------- helpers
def _plan_dict(p: PlanProposal) -> dict[str, Any]:
    return p.model_dump(mode="json")


def _try_plan(d: dict[str, Any]) -> PlanProposal | None:
    try:
        return PlanProposal.model_validate(d)
    except Exception:  # noqa: BLE001  (a schema rejection is itself a catch, counted separately)
        return None


def _error_codes(p: PlanProposal, w: WorldState, **kw) -> set[IssueCode]:
    return {i.code for i in validate_proposal(p, w, **kw).errors()}


def _evacs(d: dict[str, Any]) -> list[dict[str, Any]]:
    return [a for a in d["actions"] if a["type"] == "evacuate_zone"]


def _walk_ok(world: WorldState, zone: str, shelter: str, route: list[str]) -> bool:
    """Plain re-statement of 'the route is connected from the zone to the shelter's zone'."""
    roads = {r.road_id: r for r in world.roads}
    sz = {s.shelter_id: s.zone_id for s in world.shelters}
    cur = zone
    for rid in route:
        r = roads.get(rid)
        if r is None:
            return False
        if cur == r.from_zone_id:
            cur = r.to_zone_id
        elif cur == r.to_zone_id:
            cur = r.from_zone_id
        else:
            return False
    return shelter in sz and cur == sz[shelter]


def _new_id(d: dict[str, Any], prefix: str) -> str:
    used = {a["action_id"] for a in d["actions"]}
    n = 0
    while f"{prefix}{n}" in used:
        n += 1
    return f"{prefix}{n}"


# ----------------------------------------------------------------------------- mutations
# each returns (plan_dict, world, expected_codes, validate_kwargs) or None when it does not apply to this plan/world
Mut = Callable[[dict[str, Any], WorldState, random.Random], tuple[dict[str, Any], WorldState, set[IssueCode], dict[str, Any]] | None]


def m_unknown_zone(d, w, rng):
    ev = _evacs(d)
    if not ev:
        return None
    d = copy.deepcopy(d)
    rng.choice(_evacs(d))["zone_id"] = "Z999"
    return d, w, {U}, {}


def m_unknown_shelter(d, w, rng):
    ev = _evacs(d)
    if not ev:
        return None
    d = copy.deepcopy(d)
    rng.choice(_evacs(d))["shelter_id"] = "S999"
    return d, w, {U}, {}


def m_unknown_road(d, w, rng):
    ev = _evacs(d)
    if not ev:
        return None
    d = copy.deepcopy(d)
    rng.choice(_evacs(d))["route_road_ids"][0] = "R999"
    return d, w, {U}, {}


def m_unknown_resource(d, w, rng):
    dep = [a for a in d["actions"] if a["type"] == "deploy_resource"]
    if not dep:
        return None
    d = copy.deepcopy(d)
    rng.choice([a for a in d["actions"] if a["type"] == "deploy_resource"])["resource_id"] = "RES999"
    return d, w, {U}, {}


def m_unknown_alert_zone(d, w, rng):
    al = [a for a in d["actions"] if a["type"] == "issue_alert"]
    if not al:
        return None
    d = copy.deepcopy(d)
    rng.choice([a for a in d["actions"] if a["type"] == "issue_alert"])["zone_ids"].append("Z999")
    return d, w, {U}, {}


def m_overbook(d, w, rng):
    dep = [a for a in d["actions"] if a["type"] == "deploy_resource"]
    if not dep:
        return None
    d = copy.deepcopy(d)
    a = rng.choice([x for x in d["actions"] if x["type"] == "deploy_resource"])
    res = next((r for r in w.resources if r.resource_id == a["resource_id"]), None)
    if res is None:
        return None
    a["quantity"] = res.quantity + 1
    return d, w, {OVER}, {}


def m_capacity(d, w, rng):
    ev = _evacs(d)
    pops = {z.zone_id: z.population for z in w.zones}
    free = {s.shelter_id: s.capacity - s.occupancy for s in w.shelters}
    rng.shuffle(ev)
    for a in ev:
        small = [sid for sid, f in free.items() if f < pops.get(a["zone_id"], 0)]
        if small:
            d = copy.deepcopy(d)
            tgt = next(x for x in _evacs(d) if x["action_id"] == a["action_id"])
            tgt["shelter_id"] = rng.choice(small)
            return d, w, {CAP}, {}
    return None


def _set_shelter_status(w: WorldState, sid: str, status: FacilityStatus) -> WorldState:
    return w.model_copy(update={"shelters": tuple(s.model_copy(update={"status": status}) if s.shelter_id == sid else s for s in w.shelters)})


def m_shelter_closed(d, w, rng):
    ev = _evacs(d)
    opened = {a["shelter_id"] for a in d["actions"] if a["type"] == "open_shelter"}
    ev = [a for a in ev if a["shelter_id"] not in opened]
    if not ev:
        return None
    a = rng.choice(ev)
    return d, _set_shelter_status(w, a["shelter_id"], rng.choice([FacilityStatus.CLOSED, FacilityStatus.FULL])), {SHU}, {}


def _set_road_status(w: WorldState, rid: str, status: RoadStatus) -> WorldState:
    return w.model_copy(update={"roads": tuple(r.model_copy(update={"status": status}) if r.road_id == rid else r for r in w.roads)})


def m_road_blocked(d, w, rng):
    ev = _evacs(d)
    if not ev:
        return None
    a = rng.choice(ev)
    rid = rng.choice(a["route_road_ids"])
    reopens = any(x["type"] == "set_road_rule" and x["road_id"] == rid and x["rule"] in ("open", "evacuation_only", "contraflow") and x["start_min"] <= a["start_min"] for x in d["actions"])
    if reopens:
        return None
    return d, _set_road_status(w, rid, RoadStatus.BLOCKED), {RB}, {}


def m_route_gap(d, w, rng):
    ev = [a for a in _evacs(d) if len(a["route_road_ids"]) >= 2]
    if not ev:
        return None
    d = copy.deepcopy(d)
    a = rng.choice([x for x in _evacs(d) if len(x["route_road_ids"]) >= 2])
    del a["route_road_ids"][rng.randrange(len(a["route_road_ids"]))]
    if _walk_ok(w, a["zone_id"], a["shelter_id"], a["route_road_ids"]):  # parallel road happened to keep it connected: not a fault
        return None
    return d, w, {RD}, {}


def m_route_wrong_end(d, w, rng):
    ev = _evacs(d)
    if not ev:
        return None
    d = copy.deepcopy(d)
    a = rng.choice(_evacs(d))
    others = [s.shelter_id for s in w.shelters if s.shelter_id != a["shelter_id"]]
    if not others:
        return None
    a["shelter_id"] = rng.choice(others)
    if _walk_ok(w, a["zone_id"], a["shelter_id"], a["route_road_ids"]):
        return None
    return d, w, {RD}, {}


def m_duplicate_evac(d, w, rng):
    ev = _evacs(d)
    if not ev:
        return None
    d = copy.deepcopy(d)
    dup = copy.deepcopy(rng.choice(_evacs(d)))
    dup["action_id"] = _new_id(d, "DUP")
    d["actions"].append(dup)
    return d, w, {CF}, {}


def m_contradictory_rules(d, w, rng):
    if not w.roads:
        return None
    d = copy.deepcopy(d)
    rid = rng.choice(w.roads).road_id
    d["actions"].append({"type": "set_road_rule", "action_id": _new_id(d, "RA"), "start_min": 0, "road_id": rid, "rule": "open", "end_min": None})
    d["actions"].append({"type": "set_road_rule", "action_id": _new_id(d, "RB"), "start_min": 5, "road_id": rid, "rule": "contraflow", "end_min": None})
    return d, w, {CF}, {}


def m_closed_by_plan(d, w, rng):
    ev = _evacs(d)
    if not ev:
        return None
    d = copy.deepcopy(d)
    a = rng.choice(_evacs(d))
    rid = rng.choice(a["route_road_ids"])
    d["actions"].append({"type": "set_road_rule", "action_id": _new_id(d, "RC"), "start_min": 0, "road_id": rid, "rule": "closed", "end_min": None})
    return d, w, {RC}, {}


def m_false_assumption(d, w, rng):
    if not w.zones:
        return None
    z = rng.choice(w.zones)
    d = copy.deepcopy(d)
    d["assumptions"] = list(d["assumptions"]) + [{"entity_kind": "zone", "entity_id": z.zone_id, "attribute": "population", "op": "eq", "value": z.population + 12345}]
    return d, w, {AV}, {}


def m_assumption_unknown_entity(d, w, rng):
    d = copy.deepcopy(d)
    d["assumptions"] = list(d["assumptions"]) + [{"entity_kind": "zone", "entity_id": "Z999", "attribute": "population", "op": "gt", "value": 0}]
    return d, w, {U}, {}


def m_stale(d, w, rng):
    return d, w, {ST}, {"expected_hash": "0" * 64}


MUTATIONS: dict[str, Mut] = {
    "unknown zone id": m_unknown_zone,
    "unknown shelter id": m_unknown_shelter,
    "unknown road id in route": m_unknown_road,
    "unknown resource id": m_unknown_resource,
    "unknown zone in alert": m_unknown_alert_zone,
    "resource overbooked": m_overbook,
    "shelter over capacity": m_capacity,
    "shelter closed or full": m_shelter_closed,
    "road blocked on route": m_road_blocked,
    "route has a gap": m_route_gap,
    "route ends at wrong zone": m_route_wrong_end,
    "zone evacuated twice": m_duplicate_evac,
    "contradictory road rules": m_contradictory_rules,
    "plan closes its own route": m_closed_by_plan,
    "false assumption": m_false_assumption,
    "assumption about unknown entity": m_assumption_unknown_entity,
    "stale world hash": m_stale,
}


# ----------------------------------------------------------------------------- reference checker (separate code path)
def reference_error_codes(plan: dict[str, Any], world: WorldState) -> set[IssueCode]:
    """Written from the rule list, on plain dicts, without the production helpers."""
    zones = {z.zone_id: z.population for z in world.zones}
    roads = {r.road_id: (r.from_zone_id, r.to_zone_id, r.status) for r in world.roads}
    shelters = {s.shelter_id: (s.zone_id, s.capacity - s.occupancy, s.status) for s in world.shelters}
    res = {r.resource_id: r.quantity for r in world.resources}
    out: set[IssueCode] = set()
    acts = plan["actions"]
    for a in acts:
        t = a["type"]
        refs = []
        if t == "evacuate_zone":
            refs = [(a["zone_id"] in zones), (a["shelter_id"] in shelters)] + [(r in roads) for r in a["route_road_ids"]]
        elif t == "set_road_rule":
            refs = [a["road_id"] in roads]
        elif t == "deploy_resource":
            refs = [a["resource_id"] in res, a["target_zone_id"] in zones]
        elif t == "open_shelter":
            refs = [a["shelter_id"] in shelters]
        elif t == "issue_alert":
            refs = [z in zones for z in a["zone_ids"]]
        if not all(refs):
            out.add(U)
    booked: dict[str, int] = defaultdict(int)
    for a in acts:
        if a["type"] == "deploy_resource":
            booked[a["resource_id"]] += a["quantity"]
    if any(rid in res and q > res[rid] for rid, q in booked.items()):
        out.add(OVER)
    opened = {a["shelter_id"] for a in acts if a["type"] == "open_shelter"}
    first: dict[str, dict[str, Any]] = {}
    for a in acts:
        if a["type"] == "evacuate_zone" and a["zone_id"] not in first:
            first[a["zone_id"]] = a
    load: dict[str, int] = defaultdict(int)
    for a in acts:
        if a["type"] == "evacuate_zone" and a["shelter_id"] in shelters:
            if shelters[a["shelter_id"]][2] != FacilityStatus.OPEN and a["shelter_id"] not in opened:
                out.add(SHU)
    for zid, a in first.items():
        if a["shelter_id"] in shelters and zid in zones:
            load[a["shelter_id"]] += zones[zid]
    if any(n > shelters[sid][1] for sid, n in load.items()):
        out.add(CAP)
    rules = [a for a in acts if a["type"] == "set_road_rule"]
    for a in acts:
        if a["type"] != "evacuate_zone":
            continue
        pos: str | None = a["zone_id"]
        for rid in a["route_road_ids"]:
            if rid not in roads:
                pos = None
                continue
            frm, to, status = roads[rid]
            live = [r for r in rules if r["road_id"] == rid and r["start_min"] <= a["start_min"] and (r["end_min"] is None or a["start_min"] < r["end_min"])]
            if any(r["rule"] == "closed" for r in live):
                out.add(RC)
            elif status == RoadStatus.BLOCKED and not any(r["rule"] in ("open", "evacuation_only", "contraflow") for r in live):
                out.add(RB)
            if pos is not None:
                if pos == frm:
                    pos = to
                elif pos == to:
                    pos = frm
                else:
                    out.add(RD)
                    pos = None
        if pos is not None and a["shelter_id"] in shelters and pos != shelters[a["shelter_id"]][0]:
            out.add(RD)
    zs = [a["zone_id"] for a in acts if a["type"] == "evacuate_zone"]
    if len(zs) != len(set(zs)):
        out.add(CF)
    for i in range(len(rules)):
        for j in range(i + 1, len(rules)):
            a, b = rules[i], rules[j]
            if a["road_id"] == b["road_id"] and a["rule"] != b["rule"]:
                ae = float("inf") if a["end_min"] is None else a["end_min"]
                be = float("inf") if b["end_min"] is None else b["end_min"]
                if a["start_min"] < be and b["start_min"] < ae:
                    out.add(CF)
    for p in plan["assumptions"]:
        if p["entity_kind"] == "zone" and p["attribute"] == "population":
            if p["entity_id"] not in zones:
                out.add(U)
            else:
                cur, val = zones[p["entity_id"]], p["value"]
                ok = {"eq": cur == val, "ne": cur != val, "lt": cur < val, "le": cur <= val, "gt": cur > val, "ge": cur >= val}[p["op"]]
                if not ok:
                    out.add(AV)
    return out


def random_plan(w: WorldState, rng: random.Random) -> dict[str, Any]:
    """Fully random plan: ids drawn mostly from the world, sometimes invented; routes are random road sequences."""
    zid = [z.zone_id for z in w.zones] or ["Z00"]
    rid = [r.road_id for r in w.roads] or ["R00"]
    sid = [s.shelter_id for s in w.shelters] or ["S00"]
    resid = [r.resource_id for r in w.resources] or ["RES00"]

    def pick(pool: list[str], bad: str) -> str:
        return bad if rng.random() < 0.08 else rng.choice(pool)

    acts: list[dict[str, Any]] = []
    for n in range(rng.randint(1, 7)):
        t = rng.choice(["evacuate_zone", "evacuate_zone", "evacuate_zone", "set_road_rule", "deploy_resource", "open_shelter", "issue_alert"])
        a: dict[str, Any] = {"type": t, "action_id": f"X{n}", "start_min": rng.randint(0, 300)}
        if t == "evacuate_zone":
            a.update(zone_id=pick(zid, "Z999"), shelter_id=pick(sid, "S999"), route_road_ids=[pick(rid, "R999") for _ in range(rng.randint(1, 4))])
        elif t == "set_road_rule":
            a.update(road_id=pick(rid, "R999"), rule=rng.choice(["open", "closed", "evacuation_only", "contraflow"]), end_min=None if rng.random() < 0.5 else a["start_min"] + rng.randint(1, 200))
        elif t == "deploy_resource":
            a.update(resource_id=pick(resid, "RES999"), quantity=rng.randint(1, 12), target_zone_id=pick(zid, "Z999"))
        elif t == "open_shelter":
            a.update(shelter_id=pick(sid, "S999"))
        else:
            a.update(zone_ids=[pick(zid, "Z999") for _ in range(rng.randint(1, 3))], level="order")
        acts.append(a)
    return {"rationale": "fuzz", "strategy_name": "fuzz", "assumptions": [], "actions": acts}


def connected_random_plan(w: WorldState, rng: random.Random) -> dict[str, Any]:
    """Random plan whose routes are usually valid, so the fuzz exercises the *passing* paths too."""
    from pivot.routing import shortest_route

    zones = list(w.zones)
    shelters = list(w.shelters)
    acts: list[dict[str, Any]] = []
    for n in range(rng.randint(1, 6)):
        z, s = rng.choice(zones), rng.choice(shelters)
        route = shortest_route(w, z.zone_id, s.zone_id) or [rng.choice(w.roads).road_id]
        acts.append({"type": "evacuate_zone", "action_id": f"E{n}", "start_min": rng.randint(0, 200), "zone_id": z.zone_id, "shelter_id": s.shelter_id, "route_road_ids": list(route)})
    for n in range(rng.randint(0, 3)):
        rid = rng.choice(w.roads).road_id
        st = rng.randint(0, 100)
        acts.append({"type": "set_road_rule", "action_id": f"R{n}", "start_min": st, "road_id": rid, "rule": rng.choice(["open", "closed", "evacuation_only", "contraflow"]), "end_min": None if rng.random() < 0.5 else st + rng.randint(1, 150)})
    return {"rationale": "fuzz", "strategy_name": "fuzz", "assumptions": [], "actions": acts}


# ----------------------------------------------------------------------------- runners
def load_worlds(rows_path: str, limit: int) -> list[tuple[str, int, WorldState, Any]]:
    seen, out = set(), []
    for line in Path(rows_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        k = (r["family"], r["seed"])
        if r["task"] in ("plan", "hedge", "replan") and k not in seen:
            seen.add(k)
            sc = get_scenario(*k)
            out.append((k[0], k[1], sc.world, sc.params))
        if len(out) >= limit:
            break
    return out


def run_mutation(worlds, per_world: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    bases: list[tuple[WorldState, dict[str, Any]]] = []
    ctrl_ok = ctrl_n = 0
    for fam, sd, w, p in worlds:
        for plan in baseline_candidates(w, np.random.default_rng(sd), n_random=per_world, params=p):
            bases.append((w, _plan_dict(plan)))
            ctrl_n += 1
            ctrl_ok += validate_proposal(plan, w).ok
    stats: dict[str, Counter] = {k: Counter() for k in MUTATIONS}
    misses: list[dict[str, Any]] = []
    for name, fn in MUTATIONS.items():
        for w, d in bases:
            res = fn(d, w, rng)
            if res is None:
                continue
            md, mw, expect, kw = res
            plan = _try_plan(md)
            s = stats[name]
            s["n"] += 1
            if plan is None:
                s["schema_rejected"] += 1
                continue
            rep = validate_proposal(plan, mw, **kw)
            codes = {i.code for i in rep.errors()}
            s["any_error"] += bool(codes)
            s["named_right"] += expect <= codes
            if not expect <= codes and len(misses) < 12:
                misses.append({"mutation": name, "expected": sorted(c.value for c in expect), "got": sorted(c.value for c in codes)})
    return {
        "control": {"valid_plans": ctrl_n, "accepted": ctrl_ok, "false_reject_rate": round(1 - ctrl_ok / max(1, ctrl_n), 4)},
        "by_mutation": {k: {"n": v["n"], "caught_by_schema": v["schema_rejected"], "named_right_code": v["named_right"], "caught_any_error": v["any_error"], "recall_named": round(v["named_right"] / max(1, v["n"] - v["schema_rejected"]), 4)} for k, v in stats.items()},
        "total_mutants": sum(v["n"] for v in stats.values()),
        "total_caught_with_right_code": sum(v["named_right"] + v["schema_rejected"] for v in stats.values()),
        "total_missed": sum(v["n"] - v["named_right"] - v["schema_rejected"] for v in stats.values()),
        "examples_of_misses": misses,
    }


def run_fuzz(worlds, n: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    agree = total = ok_plans = verdict_agree = 0
    diffs: list[dict[str, Any]] = []
    for i in range(n):
        fam, sd, w, p = rng.choice(worlds)
        mode = i % 3
        if mode == 0:
            d = random_plan(w, rng)
        elif mode == 1:
            d = connected_random_plan(w, rng)
        else:
            bs = baseline_candidates(w, np.random.default_rng(rng.randrange(10**6)), n_random=1, params=p)
            d = _plan_dict(rng.choice(bs))
            for _ in range(rng.randint(1, 3)):  # stack faults
                res = rng.choice(list(MUTATIONS.values()))(d, w, rng)
                if res is not None and not res[3]:
                    d, w = res[0], res[1]
        plan = _try_plan(d)
        if plan is None:
            continue
        prod = _error_codes(plan, w)
        ref = reference_error_codes(_plan_dict(plan), w)
        total += 1
        ok_plans += not prod
        verdict_agree += (not prod) == (not ref)
        if prod == ref:
            agree += 1
        elif len(diffs) < 15:
            diffs.append({"production": sorted(c.value for c in prod), "reference": sorted(c.value for c in ref), "plan": _plan_dict(plan)["actions"][:6], "world": f"{fam}:{sd}"})
    return {"plans_compared": total, "identical_verdict_and_codes": agree, "agreement": round(agree / max(1, total), 4), "same_accept_reject": verdict_agree, "verdict_agreement": round(verdict_agree / max(1, total), 4), "share_of_plans_that_pass": round(ok_plans / max(1, total), 4), "disagreements": diffs}


def run_vs_sim(worlds, seed: int, per_world: int) -> dict[str, Any]:
    """Compare the validator's capacity / route verdicts with what the simulator physically does."""
    from pivot.sim.engine import simulate
    from pivot.sim.evaluator import DEFAULT_WEIGHTS, score_outcome
    from pivot.schemas.quality import SafetyFlag

    rng = random.Random(seed)
    cases: list[tuple[WorldState, Any, PlanProposal]] = []
    for fam, sd, w, p in worlds:
        for plan in baseline_candidates(w, np.random.default_rng(sd), n_random=per_world, params=p):
            cases.append((w, p, plan))
            for name in ("shelter over capacity", "route has a gap", "road blocked on route"):
                res = MUTATIONS[name](_plan_dict(plan), w, rng)
                if res is not None:
                    mp = _try_plan(res[0])
                    if mp is not None:
                        cases.append((res[1], p, mp))
    rows: list[dict[str, Any]] = []
    for w, p, plan in cases:
        codes = _error_codes(plan, w)
        if U in codes:
            continue
        scores, overflow = [], []
        for s in (11, 12, 13):
            try:
                out = simulate(w, plan, p, s)
                _, sc, flags = score_outcome(w, out, p, DEFAULT_WEIGHTS)
            except Exception:  # noqa: BLE001
                scores = []
                break
            scores.append(sc)
            overflow.append(SafetyFlag.CONSTRAINT_VIOLATION in flags)
        if scores:
            rows.append({"codes": codes, "score": float(np.mean(scores)), "overflow": float(np.mean(overflow))})
    cap = [r for r in rows if CAP in r["codes"]]
    nocap = [r for r in rows if CAP not in r["codes"]]
    valid = [r for r in rows if not r["codes"]]
    invalid = [r for r in rows if r["codes"]]
    route = [r for r in rows if r["codes"] & {RB, RD, RC}]
    noroute = [r for r in rows if not (r["codes"] & {RB, RD, RC})]

    def m(xs: list[dict[str, Any]], k: str) -> float | None:
        return round(float(np.mean([x[k] for x in xs])), 4) if xs else None

    return {
        "plans_simulated": len(rows),
        "capacity": {"flagged_by_validator": len(cap), "sim_overflow_when_flagged": m(cap, "overflow"), "not_flagged": len(nocap), "sim_overflow_when_not_flagged": m(nocap, "overflow")},
        "route": {"flagged_by_validator": len(route), "mean_score_when_flagged": m(route, "score"), "not_flagged": len(noroute), "mean_score_when_not_flagged": m(noroute, "score")},
        "valid_vs_invalid": {"valid": len(valid), "mean_score_valid": m(valid, "score"), "invalid": len(invalid), "mean_score_invalid": m(invalid, "score")},
    }


def run_sensitivity(worlds, seed: int) -> dict[str, Any]:
    """Can this audit actually fail? Blind the validator to one rule at a time and see whether the audit notices."""
    g = globals()
    orig = g["validate_proposal"]
    out: dict[str, Any] = {}
    for code in (U, OVER, CAP, SHU, RB, RC, RD, CF, AV, ST):
        def blind(plan, world, _c=code, **kw):
            rep = orig(plan, world, **kw)
            return rep.model_copy(update={"issues": tuple(i for i in rep.issues if i.code is not _c)})

        g["validate_proposal"] = blind
        try:
            mut = run_mutation(worlds[:6], 2, seed)
            fz = run_fuzz(worlds[:6], 150, seed)
        finally:
            g["validate_proposal"] = orig
        out[code.value] = {"mutation_misses": mut["total_missed"], "fuzz_disagreements": fz["plans_compared"] - fz["identical_verdict_and_codes"], "noticed": mut["total_missed"] > 0 or fz["agreement"] < 1.0}
    return out


def render(rep: dict[str, Any]) -> str:
    m, f, s = rep["mutation"], rep["fuzz"], rep["vs_simulator"]
    L = ["# Validator audit", "", f"Worlds: {rep['n_worlds']} held-out scenarios. Seeds fixed; rerun with `python -m pivot.eval.validator_audit`.", "", "## 1. Mutation test (inject one known fault into a valid plan)", "",
         f"Control: {m['control']['accepted']}/{m['control']['valid_plans']} valid plans accepted (false-reject rate {m['control']['false_reject_rate']:.1%}).", "",
         "| injected fault | mutants | named the right code | recall |", "|---|---|---|---|"]
    for k, v in m["by_mutation"].items():
        L.append(f"| {k} | {v['n']} | {v['named_right_code']} (+{v['caught_by_schema']} by schema) | {v['recall_named']:.1%} |")
    L += ["", f"Total mutants {m['total_mutants']}; caught with the right code {m['total_caught_with_right_code']}; **missed {m['total_missed']}**."]
    if m["examples_of_misses"]:
        L += ["", "Misses (expected -> got): " + "; ".join(f"{x['mutation']}: {x['expected']} -> {x['got']}" for x in m["examples_of_misses"][:6])]
    L += ["", "## 2. Reference checker (separately written) vs production validator", "",
          f"{f['plans_compared']} random plans; same accept/reject verdict on {f['same_accept_reject']} ({f['verdict_agreement']:.2%}); identical error-code sets on {f['identical_verdict_and_codes']} ({f['agreement']:.2%}); {f['share_of_plans_that_pass']:.0%} of the plans pass (so both the accept and reject paths are exercised).", "",
          "Known code-set difference: when a zone is evacuated twice and the first action names a shelter that does not exist, production counts the second action's shelter for capacity and the reference ignores it. The plan is rejected either way (conflicting actions and unknown id), so no verdict changes.", ""]
    if f["disagreements"]:
        L += ["Disagreements (first few): " + "; ".join(f"prod {d['production']} vs ref {d['reference']}" for d in f["disagreements"][:5])]
    c, r, v = s["capacity"], s["route"], s["valid_vs_invalid"]
    L += ["", "## 3. Validator vs the simulator (an outside view)", "",
          f"{s['plans_simulated']} plans simulated (3 seeds each).", "",
          f"- Capacity rule: when the validator flags capacity ({c['flagged_by_validator']} plans) the simulator reports shelter overflow in {c['sim_overflow_when_flagged']} of runs; when it does not ({c['not_flagged']} plans) overflow occurs in {c['sim_overflow_when_not_flagged']}.",
          f"- Route rules: plans flagged for route problems ({r['flagged_by_validator']}) score {r['mean_score_when_flagged']} on average vs {r['mean_score_when_not_flagged']} for the rest.",
          f"- Overall: valid plans ({v['valid']}) score {v['mean_score_valid']} vs invalid plans ({v['invalid']}) {v['mean_score_invalid']}.", "",
          "## 4. Can the audit fail? (blind the validator to one rule at a time)", "",
          "| rule removed | mutants missed | fuzz disagreements | audit noticed (either test) |", "|---|---|---|---|"]
    for k, x in rep["sensitivity"].items():
        L.append(f"| {k} | {x['mutation_misses']} | {x['fuzz_disagreements']} | {'yes' if x['noticed'] else 'NO'} |")
    L += ["", "## What this does not show", "",
          "- The reference checker has the same author and rule list: it finds implementation slips, not a wrong rule.",
          "- The faults are ones we thought of; unknown unknowns are not covered.",
          "- The simulator's overflow counts only people who actually arrive, so it is a looser test than the validator's static sum; low overflow on flagged plans does not make the rule wrong.",
          "- Domain-expert review of the rules (data/REVIEW_PACK.md) is still required."]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--worlds", type=int, default=40)
    ap.add_argument("--per-world", type=int, default=3)
    ap.add_argument("--fuzz", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=2024)
    a = ap.parse_args()
    worlds = load_worlds(a.rows, a.worlds)
    print(f"[audit] {len(worlds)} worlds", flush=True)
    rep: dict[str, Any] = {"n_worlds": len(worlds), "seed": a.seed}
    rep["mutation"] = run_mutation(worlds, a.per_world, a.seed)
    print(f"[audit] mutation: {rep['mutation']['total_mutants']} mutants, missed {rep['mutation']['total_missed']}", flush=True)
    rep["fuzz"] = run_fuzz(worlds, a.fuzz, a.seed)
    print(f"[audit] fuzz: {rep['fuzz']['plans_compared']} plans, agreement {rep['fuzz']['agreement']}", flush=True)
    rep["vs_simulator"] = run_vs_sim(worlds, a.seed, a.per_world)
    print(f"[audit] vs simulator: {rep['vs_simulator']['plans_simulated']} plans", flush=True)
    rep["sensitivity"] = run_sensitivity(worlds, a.seed)
    print(f"[audit] sensitivity: noticed {sum(v['noticed'] for v in rep['sensitivity'].values())}/{len(rep['sensitivity'])} removed rules", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    (out / "AUDIT.md").write_text(render(rep), encoding="utf-8")
    print(f"[audit] wrote {out / 'AUDIT.md'}")


if __name__ == "__main__":
    main()
