"""Scorecard: turn a model's answers on held-out prompts into defensible numbers.

    python -m pivot.eval.scorecard --rows data/eval_quick.jsonl --completions out/eval/quick_tuned.jsonl --out out/eval/tuned --workers 8

For every prompt the model's answer is checked and, where it is a plan, measured in the simulator under all
three simulator structures (A and B were used to choose training labels; C was never used for anything).
Answers that fail validation are replaced by the safe fallback (alert only), which is what a fail-closed
production system would do, so the plan-quality numbers charge the model for its failures.

Sections: validity, plan quality (vs simple baselines and vs the oracle label), logical soundness (doctrine
audit), adaptation (replan keep/revise and adaptation gain), uncertainty (hedge), tool selection, scenario.
Pass thresholds in CRITERIA are PROPOSED and were fixed before looking at any results; change them only
with a written reason.
"""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError

from pivot.baselines import alert_only, eta_staged, nearest_shelter_all_now
from pivot.dataset.headroom import FRESH_SEED, SELECT_SEED
from pivot.eval.doctrine import CHECKS, doctrine_audit
from pivot.hypotheses import initial_set, score_plans, update
from pivot.nlp import Gazetteer, extract
from pivot.rl.reward import _PAYLOADS, _json, _score_tools
from pivot.scenarios.provider import get_scenario
from pivot.scenarios.spec import ScenarioSpec
from pivot.schemas.quality import IssueCode
from pivot.schemas.strategy import PlanProposal, ReplanResponse
from pivot.sim import SimVariant, evaluate_robust
from pivot.tasks.common import rank_candidates
from pivot.tasks.perturb import apply_all
from pivot.validation import validate_proposal

VARS = (SimVariant.A, SimVariant.B, SimVariant.C)
KEEP_MARGIN = 0.01  # same rule the dataset builder used to decide "keep"
HARM = 0.05  # worse than the safe fallback (alert only) by more than this counts as harmful
GAP_MIN = 0.02  # only measure "share of gap closed" where there is a real gap to close
RUNS = 8

# PROPOSED pass thresholds, fixed before looking at results: (key, description, threshold, direction)
CRITERIA = [
    ("plan.semantic_valid_rate", "plans pass full validation (unconstrained decoding)", 0.95, ">="),
    ("plan.hallucinated_id_rate", "plans reference a zone/road/shelter that does not exist", 0.02, "<="),
    ("plan.C.gain_ci_low", "gain over best simple baseline, held-out simulator C: lower 95% bound above 0", 0.0, ">"),
    ("plan.C.gap_closed", "share of the achievable gain captured, held-out simulator C", 0.50, ">="),
    ("plan.C.harm_rate", "plans clearly worse than the safe fallback, held-out simulator C", 0.05, "<="),
    ("doctrine.all_pass_rate", "plans passing every applicable doctrine check (nominal forecast; the simulator-chosen labels themselves pass only ~2/3 because they hedge against forecast error)", 0.55, ">="),
    ("replan.decision_accuracy", "keep/revise decision matches the simulator's verdict", 0.80, ">="),
    ("replan.needless_revision_rate", "plan changed when the old one was fine, and the change hurt", 0.15, "<="),
    ("replan.executed_valid_rate", "plan in force after the answer is valid on the changed world", 0.95, ">="),
    ("tools.mean_f1", "tool selection F1 against the value-of-information oracle", 0.80, ">="),
    ("scenario.all_fields_rate", "text-to-scenario: every field right", 0.60, ">="),
]


def ev(world, plan, params, var: SimVariant, seed: int, n: int = RUNS) -> float:
    return evaluate_robust(world, plan, plan_id="sc", params=params.model_copy(update={"variant": var}), n_runs=n, base_seed=seed).robust_score


def _parse(text: str, model):
    try:
        return model.model_validate(_json(text)), None
    except (ValidationError, ValueError, TypeError) as e:
        return None, ("parse" if isinstance(e, ValueError) and not isinstance(e, ValidationError) else "schema")


def _plan_diag(plan: PlanProposal | None, world) -> tuple[bool, list[str]]:
    if plan is None:
        return False, []
    errs = validate_proposal(plan, world).errors()
    return (not errs), sorted({i.code.value for i in errs})


def _simple_baselines(w, p):
    b = {"alert": alert_only(w, p), "nearest": nearest_shelter_all_now(w, p), "staged": eta_staged(w, p)}
    return {k: v for k, v in b.items() if v is not None}


def _pick_baseline(w, p, base: dict, seed: int) -> str:
    sel = SELECT_SEED + seed % 1000
    return max(base, key=lambda k: 0.5 * (ev(w, base[k], p, SimVariant.A, sel) + ev(w, base[k], p, SimVariant.B, sel)))


# --------------------------------------------------------------------------- per-row analyses


def _row_plan(row, text, oracle: bool) -> dict[str, Any]:
    sc = get_scenario(row["family"], row["seed"])
    w, p = sc.world, sc.params
    plan, err = _parse(text, PlanProposal)
    valid, issues = _plan_diag(plan, w)
    rec: dict[str, Any] = {"task": "plan", "tier": row.get("tier"), "real": row["family"].startswith("real:"), "parse_ok": err != "parse", "schema_ok": plan is not None, "valid": valid, "issues": issues}
    base = _simple_baselines(w, p)
    if "alert" not in base:
        return rec
    pick = _pick_baseline(w, p, base, row["seed"])
    rec["baseline"] = pick
    if plan is not None:
        rec["doctrine"] = doctrine_audit(w, p, plan)
    orc = None
    if oracle:
        ranked = rank_candidates(w, p, row["seed"])
        orc = ranked[0]["plan"] if ranked else None
        if orc is not None:
            rec["doctrine_label"] = doctrine_audit(w, p, orc)
    rec["doctrine_baseline"] = doctrine_audit(w, p, base[pick])
    fresh = FRESH_SEED + row["seed"] % 100000
    for v in VARS:
        a, b = ev(w, base["alert"], p, v, fresh), ev(w, base[pick], p, v, fresh)
        m = ev(w, plan, p, v, fresh) if (plan is not None and valid) else None
        rec[v.value] = {"alert": a, "baseline": b, "model": m, "fallback": m if m is not None else a, "oracle": ev(w, orc, p, v, fresh) if orc is not None else None}
    return rec


def _row_hedge(row, text, oracle: bool) -> dict[str, Any]:
    sc = get_scenario(row["family"], row["seed"])
    w, p = sc.world, sc.params
    plan, err = _parse(text, PlanProposal)
    valid, issues = _plan_diag(plan, w)
    rec: dict[str, Any] = {"task": "hedge", "tier": row.get("tier"), "real": row["family"].startswith("real:"), "parse_ok": err != "parse", "schema_ok": plan is not None, "valid": valid, "issues": issues}
    claim = extract(row["report"], Gazetteer.from_world(w), "h")[0]
    hset = update(initial_set(w), claim, k=4)
    bet = eta_staged(hset.dominant().world, p)
    alert = alert_only(w, p)
    fresh = FRESH_SEED + row["seed"] % 100000
    for v in VARS:
        pv = p.model_copy(update={"variant": v})
        sc_ = lambda pl: score_plans(hset, {"x": pl}, pv, n_runs=6, base_seed=fresh)[0].robust  # noqa: E731
        a = sc_(alert) if alert is not None else None
        b = sc_(bet) if (bet is not None and validate_proposal(bet, w).ok) else a
        m = sc_(plan) if (plan is not None and valid) else None
        rec[v.value] = {"alert": a, "bet": b, "model": m, "fallback": m if m is not None else a}
    return rec


def _row_replan(row, text, oracle: bool) -> dict[str, Any]:
    sc = get_scenario(row["family"], row["seed"])
    w0, p = sc.world, sc.params
    payloads = [_PAYLOADS[x["kind"]].model_validate(x) for x in json.loads(row["payloads_json"])]
    w1, _ = apply_all(w0, payloads)
    prev = PlanProposal.model_validate_json(row["previous_plan"])
    resp, err = _parse(text, ReplanResponse)
    stale_valid = validate_proposal(prev, w1).ok
    rec: dict[str, Any] = {"task": "replan", "tier": row.get("tier"), "real": row["family"].startswith("real:"), "parse_ok": err != "parse", "schema_ok": resp is not None, "stale_valid": stale_valid}
    decision = resp.decision if resp else None
    exec_plan = (resp.plan if resp.decision == "revise" else prev) if resp else None
    exec_valid, issues = _plan_diag(exec_plan, w1)
    rec.update({"decision": decision, "executed_valid": exec_valid, "issues": issues})
    alert = alert_only(w1, p)
    ranked = rank_candidates(w1, p, row["seed"] + 1, extras=(prev,))
    if not ranked or alert is None:
        return rec
    best = ranked[0]
    prev_row = next((c for c in ranked if c["plan"] == prev), None)
    oracle_keep = bool(stale_valid and prev_row is not None and prev_row["robust"] >= best["robust"] - KEEP_MARGIN)
    rec["oracle_decision"] = "keep" if oracle_keep else "revise"
    fresh = FRESH_SEED + row["seed"] % 100000
    for v in VARS:
        stale = ev(w1, prev, p, v, fresh)
        al = ev(w1, alert, p, v, fresh)
        ex = ev(w1, exec_plan, p, v, fresh) if (exec_plan is not None and exec_valid) else None
        rec[v.value] = {"stale": stale, "alert": al, "model": ex, "fallback": ex if ex is not None else al, "oracle": ev(w1, best["plan"], p, v, fresh)}
    return rec


def _row_tools(row, text, oracle: bool) -> dict[str, Any]:
    import re

    called = set(re.findall(r'"name"\s*:\s*"(get_\w+)"', text))
    gold = set(row["oracle_calls"])
    return {"task": "tools", "tier": row.get("tier"), "f1": _score_tools(row, text), "exact": called == gold, "over": len(called - gold), "under": len(gold - called), "n_gold": len(gold), "n_called": len(called)}


def _row_scenario(row, text, oracle: bool) -> dict[str, Any]:
    gold = json.loads(row["gold_spec_json"])
    spec, err = _parse(text, ScenarioSpec)
    rec: dict[str, Any] = {"task": "scenario", "schema_ok": spec is not None, "fields": {}}
    if spec is not None:
        pred = spec.model_dump(mode="json")
        close = {"n_zones": 2, "wind_speed_ms": 2.0}
        rec["fields"] = {k: bool(abs(pred[k] - gold[k]) <= close[k]) if k in close else pred[k] == gold[k] for k in gold}
    return rec


ROW_FN = {"plan": _row_plan, "hedge": _row_hedge, "replan": _row_replan, "tools": _row_tools, "scenario": _row_scenario}


def _analyse(args: tuple) -> dict[str, Any]:
    row, text, oracle = args
    try:
        r = ROW_FN[row["task"]](row, text, oracle)
    except Exception as e:  # noqa: BLE001  one bad row must not sink the scorecard
        r = {"task": row["task"], "error": f"{type(e).__name__}: {e}"[:200]}
    r["id"] = row["id"]
    return r


# --------------------------------------------------------------------------- aggregation


def boot(x: list[float], seed: int = 0) -> list[float]:
    if len(x) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    a = np.asarray(x, dtype=float)
    m = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(2000)]
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def mean_ci(x: list[float]) -> dict[str, Any]:
    return {"n": len(x), "mean": round(float(np.mean(x)), 4) if x else None, "ci95": boot(x)}


def _ratio_ci(num: list[float], den: list[float]) -> dict[str, Any]:
    if not num:
        return {"n": 0, "value": None, "ci95": [float("nan")] * 2}
    n, d = np.asarray(num), np.asarray(den)
    val = float(n.sum() / d.sum()) if d.sum() > 0 else float("nan")
    rng = np.random.default_rng(1)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(n), len(n))
        if d[i].sum() > 0:
            bs.append(n[i].sum() / d[i].sum())
    return {"n": len(n), "value": round(val, 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)] if bs else [float("nan")] * 2}


def aggregate(recs: list[dict[str, Any]]) -> dict[str, Any]:
    by = defaultdict(list)
    for r in recs:
        by[r["task"]].append(r)
    out: dict[str, Any] = {"n_rows": {t: len(v) for t, v in by.items()}, "errors": [r for r in recs if "error" in r][:5]}

    # --- plan + hedge validity
    for task in ("plan", "hedge", "replan"):
        rs = [r for r in by.get(task, []) if "error" not in r]
        if not rs:
            continue
        key = "executed_valid" if task == "replan" else "valid"
        issues = Counter(c for r in rs for c in r.get("issues", []))
        out.setdefault("validity", {})[task] = {
            "n": len(rs), "parse_rate": round(float(np.mean([r["parse_ok"] for r in rs])), 4), "schema_rate": round(float(np.mean([r["schema_ok"] for r in rs])), 4),
            "semantic_valid_rate": round(float(np.mean([r.get(key, False) for r in rs])), 4),
            "hallucinated_id_rate": round(float(np.mean([IssueCode.UNKNOWN_ENTITY.value in r.get("issues", []) for r in rs])), 4), "issue_counts": dict(issues),
        }

    # --- plan quality
    ps = [r for r in by.get("plan", []) if "A" in r]
    if ps:
        q: dict[str, Any] = {}
        for v in VARS:
            k = v.value
            gain = [r[k]["fallback"] - r[k]["baseline"] for r in ps]
            vs_alert = [r[k]["fallback"] - r[k]["alert"] for r in ps]
            orc = [(r[k]["fallback"] - r[k]["alert"], r[k]["oracle"] - r[k]["alert"]) for r in ps if r[k]["oracle"] is not None and r[k]["oracle"] - r[k]["alert"] > GAP_MIN]
            valid_only = [r[k]["model"] - r[k]["baseline"] for r in ps if r[k]["model"] is not None]
            q[k] = {
                "gain_over_best_baseline": mean_ci(gain), "gain_valid_plans_only": mean_ci(valid_only),
                "win_rate": round(float(np.mean([g > 1e-9 for g in gain])), 3), "loss_rate": round(float(np.mean([g < -1e-9 for g in gain])), 3),
                "harm_rate": round(float(np.mean([g < -HARM for g in vs_alert])), 4), "gap_closed": _ratio_ci([a for a, _ in orc], [b for _, b in orc]),
                "gain_ci_low": mean_ci(gain)["ci95"][0], "gap_closed_value": _ratio_ci([a for a, _ in orc], [b for _, b in orc])["value"],
            }
        out["plan"] = q
        groups = {"real towns": [r for r in ps if r["real"]], "synthetic": [r for r in ps if not r["real"]], **{f"tier {t}": [r for r in ps if r["tier"] == t] for t in ("trivial", "moderate", "serious", "severe")}}
        out["plan_by_group_C"] = {g: mean_ci([r["C"]["fallback"] - r["C"]["baseline"] for r in rs]) for g, rs in groups.items() if rs}
        out["plan_label_reference_C"] = mean_ci([r["C"]["oracle"] - r["C"]["baseline"] for r in ps if r["C"]["oracle"] is not None])

    # --- doctrine
    dr = [r for r in by.get("plan", []) + by.get("hedge", []) if r.get("doctrine")]
    if dr:
        d: dict[str, Any] = {"n": len(dr), "checks": {}}
        for c in CHECKS:
            vals = [r["doctrine"][c] for r in dr if r["doctrine"].get(c) is not None]
            d["checks"][c] = {"applicable": len(vals), "pass_rate": round(float(np.mean(vals)), 4) if vals else None}
        d["all_pass_rate"] = round(float(np.mean([all(v for v in r["doctrine"].values() if v is not None) for r in dr])), 4)
        for ref in ("doctrine_label", "doctrine_baseline"):
            rr = [r[ref] for r in dr if r.get(ref)]
            if rr:
                d[ref + "_all_pass_rate"] = round(float(np.mean([all(v for v in x.values() if v is not None) for x in rr])), 4)
        out["doctrine"] = d

    # --- adaptation
    rp = [r for r in by.get("replan", []) if "oracle_decision" in r]
    if rp:
        cm = Counter((r["oracle_decision"], r["decision"]) for r in rp)
        needs = [r for r in rp if r["oracle_decision"] == "revise"]
        fine = [r for r in rp if r["oracle_decision"] == "keep"]
        rep: dict[str, Any] = {
            "n": len(rp), "decision_accuracy": round(float(np.mean([r["decision"] == r["oracle_decision"] for r in rp])), 4),
            "confusion(oracle,model)": {f"{a}/{b}": c for (a, b), c in cm.items()}, "oracle_revise_share": round(len(needs) / len(rp), 3),
            "stale_plan_still_valid_share": round(float(np.mean([r["stale_valid"] for r in rp])), 3), "executed_valid_rate": round(float(np.mean([r["executed_valid"] for r in rp])), 4),
        }
        hurt = [r["decision"] == "revise" and r["C"]["fallback"] < r["C"]["stale"] - 0.02 for r in fine if "C" in r]
        rep["needless_revision_rate"] = round(float(np.mean(hurt)), 4) if hurt else None
        for v in VARS:
            k = v.value
            ng = [r for r in needs if k in r]
            rep[k] = {"adaptation_gain_vs_stale": mean_ci([r[k]["fallback"] - r[k]["stale"] for r in ng]), "recovery_of_gap": _ratio_ci([r[k]["fallback"] - r[k]["stale"] for r in ng if r[k]["oracle"] - r[k]["stale"] > GAP_MIN], [r[k]["oracle"] - r[k]["stale"] for r in ng if r[k]["oracle"] - r[k]["stale"] > GAP_MIN]),
                      "oracle_gain_vs_stale": mean_ci([r[k]["oracle"] - r[k]["stale"] for r in ng])}
        out["replan"] = rep

    # --- hedge
    hs = [r for r in by.get("hedge", []) if "A" in r and r["A"]["fallback"] is not None]
    if hs:
        out["hedge"] = {v.value: {"gain_over_single_bet": mean_ci([r[v.value]["fallback"] - r[v.value]["bet"] for r in hs if r[v.value]["bet"] is not None]), "gain_over_alert_only": mean_ci([r[v.value]["fallback"] - r[v.value]["alert"] for r in hs if r[v.value]["alert"] is not None])} for v in VARS}

    # --- tools / scenario
    ts = by.get("tools", [])
    if ts:
        out["tools"] = {"n": len(ts), "mean_f1": round(float(np.mean([r["f1"] for r in ts])), 4), "exact_set_rate": round(float(np.mean([r["exact"] for r in ts])), 4), "over_call_rate": round(float(np.mean([r["over"] > 0 for r in ts])), 4), "under_call_rate": round(float(np.mean([r["under"] > 0 for r in ts])), 4), "no_call_when_none_needed": round(float(np.mean([r["n_called"] == 0 for r in ts if r["n_gold"] == 0])), 4) if any(r["n_gold"] == 0 for r in ts) else None}
    sc = by.get("scenario", [])
    if sc:
        fields = Counter()
        n_ok = 0
        for r in sc:
            for k, ok in r["fields"].items():
                fields[k] += ok
            n_ok += bool(r["fields"]) and all(r["fields"].values())
        out["scenario"] = {"n": len(sc), "schema_rate": round(float(np.mean([r["schema_ok"] for r in sc])), 4), "all_fields_rate": round(n_ok / len(sc), 4), "per_field": {k: round(v / len(sc), 3) for k, v in fields.items()}}
    return out


def evaluate_criteria(card: dict[str, Any]) -> list[dict[str, Any]]:
    def get(path: str):
        cur: Any = card
        parts = {"plan.semantic_valid_rate": ("validity", "plan", "semantic_valid_rate"), "plan.hallucinated_id_rate": ("validity", "plan", "hallucinated_id_rate"),
                 "plan.C.gain_ci_low": ("plan", "C", "gain_ci_low"), "plan.C.gap_closed": ("plan", "C", "gap_closed_value"), "plan.C.harm_rate": ("plan", "C", "harm_rate"),
                 "doctrine.all_pass_rate": ("doctrine", "all_pass_rate"), "replan.decision_accuracy": ("replan", "decision_accuracy"), "replan.needless_revision_rate": ("replan", "needless_revision_rate"),
                 "replan.executed_valid_rate": ("replan", "executed_valid_rate"), "tools.mean_f1": ("tools", "mean_f1"), "scenario.all_fields_rate": ("scenario", "all_fields_rate")}[path]
        for p in parts:
            cur = cur.get(p) if isinstance(cur, dict) else None
        return cur

    rows = []
    for key, desc, thr, op in CRITERIA:
        v = get(key)
        ok = None if v is None or (isinstance(v, float) and np.isnan(v)) else (v >= thr if op == ">=" else v <= thr if op == "<=" else v > thr)
        rows.append({"criterion": desc, "value": v, "threshold": f"{op} {thr}", "result": "n/a" if ok is None else ("PASS" if ok else "FAIL")})
    return rows


def render_markdown(card: dict[str, Any], title: str) -> str:
    L = [f"# Scorecard: {title}", "", f"Rows analysed: {card['n_rows']}", "", "Plan quality is measured in the simulator under A and B (used to choose training labels) and C (held out, never used). Answers that fail validation are replaced by the safe fallback (alert only). Thresholds below were proposed before any results were seen.", "", "## Pass/fail against the proposed thresholds", "", "| criterion | value | threshold | result |", "|---|---|---|---|"]
    for r in card["criteria"]:
        v = r["value"]
        L.append(f"| {r['criterion']} | {('%.3f' % v) if isinstance(v, (int, float)) else v} | {r['threshold']} | **{r['result']}** |")
    if "validity" in card:
        L += ["", "## Validity (is the answer well-formed and consistent with the world?)", "", "| task | n | parses | schema ok | fully valid | invented ids | most common problems |", "|---|---|---|---|---|---|---|"]
        for t, v in card["validity"].items():
            L.append(f"| {t} | {v['n']} | {v['parse_rate']:.0%} | {v['schema_rate']:.0%} | {v['semantic_valid_rate']:.0%} | {v['hallucinated_id_rate']:.0%} | {dict(list(sorted(v['issue_counts'].items(), key=lambda kv: -kv[1]))[:3])} |")
    if "plan" in card:
        L += ["", "## Plan quality (score difference vs the best simple baseline; higher is better)", "", "| simulator | mean gain [95% CI] | wins / losses | harmful | share of achievable gain captured [CI] |", "|---|---|---|---|---|"]
        for k, v in card["plan"].items():
            g = v["gain_over_best_baseline"]
            gc = v["gap_closed"]
            L.append(f"| {k}{' (held out)' if k == 'C' else ''} | {g['mean']:+.3f} {g['ci95']} | {v['win_rate']:.0%} / {v['loss_rate']:.0%} | {v['harm_rate']:.1%} | {gc['value']} {gc['ci95']} |")
        if "plan_label_reference_C" in card:
            L.append(f"\nFor reference, the training labels themselves gain {card['plan_label_reference_C']['mean']:+.3f} over the same baseline on C: that is the ceiling this model is trained toward.")
        L += ["", "Gain on C by group: " + "; ".join(f"{g} {v['mean']:+.3f} (n={v['n']})" for g, v in card["plan_by_group_C"].items())]
    if "doctrine" in card:
        d = card["doctrine"]
        L += ["", "## Logical soundness (rule-based doctrine audit; no simulator involved)", "", "| check | applicable | pass rate |", "|---|---|---|"]
        L += [f"| {c} | {v['applicable']} | {('%.0f%%' % (100 * v['pass_rate'])) if v['pass_rate'] is not None else 'n/a'} |" for c, v in d["checks"].items()]
        L.append(f"\nPlans passing every applicable check: **{d['all_pass_rate']:.0%}**" + (f" (training labels: {d['doctrine_label_all_pass_rate']:.0%}, best simple baseline: {d['doctrine_baseline_all_pass_rate']:.0%})" if "doctrine_label_all_pass_rate" in d else ""))
    if "replan" in card:
        r = card["replan"]
        L += ["", "## Adaptation to changed moments of the same world", "", f"- {r['n']} changes tested (a road blocked, a shelter full or closed, a wind shift, a new fire). In {r['oracle_revise_share']:.0%} the simulator says the old plan must be revised; the old plan was still fully valid in {r['stale_plan_still_valid_share']:.0%}.",
              f"- keep/revise decision accuracy: **{r['decision_accuracy']:.0%}**; confusion (simulator verdict / model): {r['confusion(oracle,model)']}", f"- needless revisions (old plan fine, change made it worse): {r['needless_revision_rate']}", f"- plan in force after the answer is valid on the changed world: **{r['executed_valid_rate']:.0%}**", "",
              "| simulator | adaptation gain vs keeping the stale plan [CI] | gain the best plan would give | share of that recovered [CI] |", "|---|---|---|---|"]
        for k in ("A", "B", "C"):
            if k in r:
                L.append(f"| {k}{' (held out)' if k == 'C' else ''} | {r[k]['adaptation_gain_vs_stale']['mean']} {r[k]['adaptation_gain_vs_stale']['ci95']} | {r[k]['oracle_gain_vs_stale']['mean']} | {r[k]['recovery_of_gap']['value']} {r[k]['recovery_of_gap']['ci95']} |")
    if "hedge" in card:
        L += ["", "## Planning under an uncertain report (score across all live hypotheses)", "", "| simulator | gain over betting on the single most likely reading [CI] | gain over alert only [CI] |", "|---|---|---|"]
        L += [f"| {k} | {v['gain_over_single_bet']['mean']} {v['gain_over_single_bet']['ci95']} | {v['gain_over_alert_only']['mean']} {v['gain_over_alert_only']['ci95']} |" for k, v in card["hedge"].items()]
    if "tools" in card:
        t = card["tools"]
        L += ["", "## Tool selection", "", f"F1 {t['mean_f1']:.2f}; exactly the right set {t['exact_set_rate']:.0%}; called an unneeded tool {t['over_call_rate']:.0%}; missed a needed one {t['under_call_rate']:.0%}; made no call when none was needed {t['no_call_when_none_needed']}."]
    if "scenario" in card:
        s = card["scenario"]
        L += ["", "## Text to scenario", "", f"schema ok {s['schema_rate']:.0%}; every field right {s['all_fields_rate']:.0%}; per field {s['per_field']}"]
    L += ["", "## What this does and does not show", "Numbers come from a simulator that ranks plans; it is not calibrated to real incidents. Held-out simulator C and held-out towns guard against the model merely learning one simulator's quirks. Pair these numbers with expert review (data/REVIEW_PACK.md)."]
    return "\n".join(L) + "\n"


def run(rows_path: str, comp_path: str, out_dir: str, workers: int = 1, oracle: bool = True, title: str = "") -> dict[str, Any]:
    rows = {}
    for line in Path(rows_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r
    comps = {}
    for line in Path(comp_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            comps[d["id"]] = d["completion"]
    jobs = [(rows[i], comps[i], oracle) for i in comps if i in rows]
    print(f"[scorecard] {len(jobs)} answers matched to prompts ({len(comps) - len(jobs)} unmatched)", flush=True)
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            recs = list(ex.map(_analyse, jobs, chunksize=2))
    else:
        recs = [_analyse(j) for j in jobs]
    card = aggregate(recs)
    card["criteria"] = evaluate_criteria(card)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scorecard.json").write_text(json.dumps(card, indent=2, default=str), encoding="utf-8")
    (out / "SCORECARD.md").write_text(render_markdown(card, title or Path(comp_path).stem), encoding="utf-8")
    with open(out / "per_row.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, default=str) + "\n")
    return card


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--completions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--no-oracle", action="store_true", help="skip computing the oracle label (faster; no 'gap closed' number)")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    card = run(a.rows, a.completions, a.out, a.workers, not a.no_oracle, a.title)
    print((Path(a.out) / "SCORECARD.md").read_text(encoding="utf-8"))
    print(f"[scorecard] wrote {a.out}/SCORECARD.md, scorecard.json, per_row.jsonl", flush=True)
    return None if card else None


if __name__ == "__main__":
    main()
