"""Simulator validation suite: evidence for what the simulator can and cannot support.

    python -m pivot.sim.validate --scenarios 30 --out data/validation

Context of use (stated up front, following the V&V practice of defining the claim before testing it):
  The simulator is used to COMPARE candidate response plans on the same world, and to produce training
  labels. It is NOT used to predict real casualties. So the evidence we need is about RANKING, not
  absolute accuracy:
    1. Verification   the code does what it says: conservation, determinism, bounds, monotonicity
    2. Sensitivity    which uncertain inputs move outcomes, and do they flip the plan ranking?
    3. Structural robustness   do plan rankings survive switching to a structurally different simulator?
    4. Plausibility   do outcomes behave sensibly (acting beats doing nothing; earlier beats later)?
What this does NOT show: that the model matches real fires or real evacuations. No real-outcome
calibration is claimed. See the datasheet's limitations.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from pivot.baselines import alert_only, eta_staged, nearest_shelter_all_now
from pivot.or_baseline import or_assignment
from pivot.scenarios.provider import get_scenario
from pivot.sim import SimParams, SimVariant, evaluate_robust, simulate

def _world_keys() -> tuple[str, ...]:
    """Synthetic layouts plus every real town whose data is cached and builds (validation covers the worlds the dataset uses)."""
    import os

    os.environ.setdefault("PIVOT_REAL_OFFLINE", "1")
    keys = ["grid_town", "valley", "wui_sprawl"]
    try:
        from pivot.realworld.sites import SITES

        for k in SITES:
            try:
                get_scenario(f"real:{k}", 0)
                keys.append(f"real:{k}")
            except Exception:  # noqa: BLE001  not cached / too sparse
                continue
    except Exception:  # noqa: BLE001
        pass
    return tuple(keys)


FAMS = _world_keys()

# one-at-a-time perturbations: (parameter, low value factory, high value factory)
OAT = {
    "spread_multiplier": (lambda p: p.spread_multiplier * 0.7, lambda p: p.spread_multiplier * 1.4),
    "wind_speed_factor": (lambda p: p.wind_speed_factor * 0.7, lambda p: p.wind_speed_factor * 1.4),
    "wind_dir_offset_deg": (lambda p: p.wind_dir_offset_deg - 30, lambda p: p.wind_dir_offset_deg + 30),
    "compliance": (lambda p: max(0.3, p.compliance - 0.15), lambda p: min(1.0, p.compliance + 0.15)),
    "background_traffic": (lambda p: max(0.0, p.background_traffic - 0.15), lambda p: min(0.8, p.background_traffic + 0.15)),
    "alert_delay_min": (lambda p: p.alert_delay_min * 0.5, lambda p: p.alert_delay_min * 2.0),
    "free_speed_kmh": (lambda p: p.free_speed_kmh * 0.7, lambda p: p.free_speed_kmh * 1.3),
    "departure_spread_min": (lambda p: p.departure_spread_min * 0.5, lambda p: p.departure_spread_min * 2.0),
    "p_casualty_stay": (lambda p: max(0.05, p.p_casualty_stay - 0.15), lambda p: min(1.0, p.p_casualty_stay + 0.15)),
    "p_casualty_road": (lambda p: max(0.05, p.p_casualty_road - 0.15), lambda p: min(1.0, p.p_casualty_road + 0.15)),
    "ignition_delay_min": (lambda p: p.ignition_delay_min * 0.5, lambda p: p.ignition_delay_min * 2.0),
}


def kendall(a: list[float], b: list[float]) -> float:
    conc = disc = 0
    for i, j in combinations(range(len(a)), 2):
        s = (a[i] - a[j]) * (b[i] - b[j])
        conc += s > 1e-12
        disc += s < -1e-12
    return (conc - disc) / max(1, conc + disc)


def candidate_plans(world, params):
    cands = {"alert_only": alert_only(world, params), "nearest_now": nearest_shelter_all_now(world, params), "staged": eta_staged(world, params), "or_now": or_assignment(world, params, start_mode="now", deploy=False)}
    return {k: v for k, v in cands.items() if v is not None}


def scores(world, params, plans, n_runs=3, seed=0):
    return {k: evaluate_robust(world, p, plan_id=k, params=params, n_runs=n_runs, base_seed=seed).robust_score for k, p in plans.items()}


def verification(n: int) -> dict:
    viol = {"conservation": 0, "determinism": 0, "negative_values": 0, "casualties_exceed_population": 0, "faster_fire_helps": 0}
    checks = 0
    for i in range(n):
        sc = get_scenario(FAMS[i % len(FAMS)], 5000 + i)
        for name, plan in candidate_plans(sc.world, sc.params).items():
            checks += 1
            o = simulate(sc.world, plan, sc.params, i)
            if abs(o.protected + o.casualties + o.stranded - o.total_population) > 1e-6 * max(1.0, o.total_population):
                viol["conservation"] += 1
            if simulate(sc.world, plan, sc.params, i) != o:
                viol["determinism"] += 1
            if min(o.casualties, o.protected, o.stranded, o.sheltered) < -1e-9:
                viol["negative_values"] += 1
            if o.casualties > o.total_population + 1e-6:
                viol["casualties_exceed_population"] += 1
            slow = simulate(sc.world, plan, sc.params.model_copy(update={"spread_multiplier": 0.6, "spread_noise_sigma": 0.0}), i)
            fast = simulate(sc.world, plan, sc.params.model_copy(update={"spread_multiplier": 1.6, "spread_noise_sigma": 0.0}), i)
            if fast.casualties < slow.casualties - 1e-6:
                viol["faster_fire_helps"] += 1
    return {"runs_checked": checks, "violations": viol, "passed": sum(viol.values()) == 0}


def sensitivity(n: int) -> dict:
    deltas = {k: [] for k in OAT}
    flips = {k: [] for k in OAT}
    for i in range(n):
        sc = get_scenario(FAMS[i % len(FAMS)], 6000 + i)
        plans = candidate_plans(sc.world, sc.params)
        if len(plans) < 3:
            continue
        base = scores(sc.world, sc.params, plans, seed=i)
        names = list(plans)
        for k, (lo, hi) in OAT.items():
            for f in (lo, hi):
                p2 = sc.params.model_copy(update={k: float(f(sc.params))})
                s2 = scores(sc.world, p2, plans, seed=i)
                deltas[k].append(float(np.mean([abs(s2[x] - base[x]) for x in names])))
                flips[k].append(kendall([base[x] for x in names], [s2[x] for x in names]))
    rows = sorted(((k, float(np.mean(v)), float(np.mean(flips[k]))) for k, v in deltas.items() if v), key=lambda t: -t[1])
    return {"scenarios": n, "inputs_ranked_by_mean_abs_score_change": [{"input": k, "mean_abs_score_change": round(d, 4), "mean_rank_agreement_tau": round(t, 3)} for k, d, t in rows],
            "worst_rank_agreement": min(r[2] for r in rows) if rows else None}


def structural_robustness(n: int) -> dict:
    taus = {"A_vs_B": [], "A_vs_C": [], "B_vs_C": []}
    top1_ab_in_c, top1_a_is_b = [], []
    for i in range(n):
        sc = get_scenario(FAMS[i % len(FAMS)], 7000 + i)
        plans = candidate_plans(sc.world, sc.params)
        if len(plans) < 3:
            continue
        s = {v.value: scores(sc.world, sc.params.model_copy(update={"variant": v}), plans, seed=i) for v in SimVariant}
        names = list(plans)
        vec = {v: [s[v][x] for x in names] for v in s}
        taus["A_vs_B"].append(kendall(vec["A"], vec["B"]))
        taus["A_vs_C"].append(kendall(vec["A"], vec["C"]))
        taus["B_vs_C"].append(kendall(vec["B"], vec["C"]))
        ab = {x: 0.5 * (s["A"][x] + s["B"][x]) for x in names}
        top1_ab_in_c.append(max(ab, key=ab.get) == max(s["C"], key=s["C"].get))
        top1_a_is_b.append(max(s["A"], key=s["A"].get) == max(s["B"], key=s["B"].get))
    return {"scenarios": len(taus["A_vs_B"]), "mean_kendall_tau": {k: round(float(np.mean(v)), 3) for k, v in taus.items()},
            "min_kendall_tau": {k: round(float(np.min(v)), 3) for k, v in taus.items()},
            "share_top1_agrees_A_vs_B": round(float(np.mean(top1_a_is_b)), 3), "share_top1_of_AB_ensemble_equals_top1_of_C": round(float(np.mean(top1_ab_in_c)), 3)}


def plausibility(n: int) -> dict:
    act_beats_nothing, early_beats_late, cas_ratio = [], [], []
    for i in range(n):
        sc = get_scenario(FAMS[i % len(FAMS)], 8000 + i)
        plans = candidate_plans(sc.world, sc.params)
        if "alert_only" not in plans or "nearest_now" not in plans:
            continue
        a = evaluate_robust(sc.world, plans["alert_only"], plan_id="a", params=sc.params, n_runs=4, base_seed=i)
        b = evaluate_robust(sc.world, plans["nearest_now"], plan_id="b", params=sc.params, n_runs=4, base_seed=i)
        if a.mean_casualties > 1.0:
            act_beats_nothing.append(b.mean_casualties <= a.mean_casualties + 1e-9)
            cas_ratio.append(b.mean_casualties / a.mean_casualties)
        if "staged" in plans:
            c = evaluate_robust(sc.world, plans["staged"], plan_id="c", params=sc.params, n_runs=4, base_seed=i)
            early_beats_late.append(b.robust_score >= c.robust_score - 1e-9)
    return {"scenarios_with_fire_threat": len(act_beats_nothing), "evacuating_beats_doing_nothing_on_casualties": round(float(np.mean(act_beats_nothing)), 3) if act_beats_nothing else None,
            "median_casualty_ratio_evacuate_over_nothing": round(float(np.median(cas_ratio)), 3) if cas_ratio else None, "leave_now_at_least_as_good_as_staged": round(float(np.mean(early_beats_late)), 3) if early_beats_late else None}


def run_validation(n: int = 30) -> dict:
    return {"worlds_used": list(FAMS), "context_of_use": "Compare candidate response plans on a shared world and generate training labels. Not a predictor of real casualties.",
            "verification": verification(n), "sensitivity": sensitivity(max(10, n // 2)), "structural_robustness": structural_robustness(n), "plausibility": plausibility(n)}


def render_markdown(r: dict) -> str:
    v, s, st, p = r["verification"], r["sensitivity"], r["structural_robustness"], r["plausibility"]
    lines = ["# Simulator validation report", "", f"**Context of use.** {r['context_of_use']}", "", f"Worlds covered: {', '.join(r['worlds_used'])}", "", "## 1. Verification (does the code do what it says?)",
             f"{v['runs_checked']} plan runs checked. Violations: {v['violations']}. **{'PASS' if v['passed'] else 'FAIL'}**", "",
             "## 2. Sensitivity (which uncertain inputs matter, and do they flip plan rankings?)",
             f"{s['scenarios']} scenarios, each input perturbed one at a time (low and high).", "", "| input | mean abs score change | rank agreement (Kendall tau) |", "|---|---|---|"]
    lines += [f"| {x['input']} | {x['mean_abs_score_change']} | {x['mean_rank_agreement_tau']} |" for x in s["inputs_ranked_by_mean_abs_score_change"]]
    lines += ["", f"Worst-case mean rank agreement across inputs: {s['worst_rank_agreement']:.3f}. High rank agreement means the *ordering* of plans survives even when absolute scores move.", "",
              "## 3. Structural robustness (rankings under three structurally different simulators)", f"{st['scenarios']} scenarios.", "",
              f"- Mean Kendall tau: {st['mean_kendall_tau']}", f"- Minimum: {st['min_kendall_tau']}", f"- Top plan agrees between A and B: {st['share_top1_agrees_A_vs_B']:.0%}",
              f"- Top plan of the A+B label ensemble is also top under held-out C: {st['share_top1_of_AB_ensemble_equals_top1_of_C']:.0%}", "",
              "## 4. Plausibility", f"- {p['scenarios_with_fire_threat']} scenarios with a fire threat.", f"- Evacuating beats doing nothing on casualties: {p['evacuating_beats_doing_nothing_on_casualties']}",
              f"- Median casualties, evacuate / do nothing: {p['median_casualty_ratio_evacuate_over_nothing']}", f"- Leaving now is at least as good as staged departure: {p['leave_now_at_least_as_good_as_staged']}", "",
              "## What this does not show", "No calibration against real fire or evacuation outcomes is claimed. Parameters are plausible, not fitted. Rankings are what the dataset relies on, and rankings are what is tested here."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", type=int, default=30)
    ap.add_argument("--out", default="data/validation")
    a = ap.parse_args()
    rep = run_validation(a.scenarios)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (out / "validation_report.md").write_text(render_markdown(rep), encoding="utf-8")
    print(render_markdown(rep))


if __name__ == "__main__":
    main()
