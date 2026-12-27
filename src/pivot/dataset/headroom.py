"""Unbiased estimate of how much better the labels are than the best simple baseline.

A naive comparison is biased in the labels' favour: the label was the best of ~10 candidates on the same
random draws it is then scored on (winner's curse). This module removes that bias:
  1. choose the best simple baseline on draw-set 1 (under simulator variants A and B),
  2. compare label vs that baseline on FRESH draw-set 2, separately under A, B and the held-out C.

Run:  python -m pivot.dataset.headroom data/mix_v2 --n 300 --workers 10     (writes headroom.json)
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pivot.baselines import alert_only, eta_staged, nearest_shelter_all_now
from pivot.scenarios.provider import get_scenario
from pivot.schemas.strategy import PlanProposal
from pivot.sim import SimVariant, evaluate_robust

SELECT_SEED, FRESH_SEED = 91_000, 7_700_000


def _one(args: tuple) -> dict:
    row, label_json = args
    sc = get_scenario(row["family"], row["seed"])
    w, p = sc.world, sc.params
    label = PlanProposal.model_validate_json(label_json)
    base = {k: f(w, p) for k, f in (("alert", alert_only), ("nearest", nearest_shelter_all_now), ("staged", eta_staged))}
    base = {k: v for k, v in base.items() if v is not None}

    def ev(plan, var, seed, n=10):
        return evaluate_robust(w, plan, plan_id="h", params=p.model_copy(update={"variant": var}), n_runs=n, base_seed=seed).robust_score

    A, B, C = SimVariant.A, SimVariant.B, SimVariant.C
    s1 = {k: 0.5 * (ev(v, A, SELECT_SEED + row["seed"] % 1000) + ev(v, B, SELECT_SEED + row["seed"] % 1000)) for k, v in base.items()}
    pick = max(s1, key=s1.get)
    fresh = FRESH_SEED + row["seed"] % 100000
    out = {name: ev(label, var, fresh) - ev(base[pick], var, fresh) for name, var in (("A", A), ("B", B), ("C", C))}
    out.update({"tier": row.get("tier"), "real": row["family"].startswith("real:"), "baseline": pick})
    return out


def _ci(x: list[float], seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    a = np.asarray(x)
    m = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(3000)]
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def unbiased_headroom(folder: str | Path, n: int = 300, workers: int = 1) -> dict:
    d = Path(folder)
    rl: dict[str, dict] = {}
    sft: dict[str, dict] = {}
    for name, store in (("rl_train", rl), ("sft_train", sft)):
        for line in (d / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["task"] == "plan":
                store[r["id"]] = r
    ids = sorted(rl)[:: max(1, len(rl) // n)][:n]
    jobs = [({**rl[i], "tier": sft[i].get("tier")}, sft[i]["messages"][-1]["content"]) for i in ids]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_one, jobs, chunksize=4))
    else:
        res = [_one(j) for j in jobs]
    out: dict = {"n": len(res), "method": "baseline chosen on separate draws; label vs baseline compared on fresh draws", "by_variant": {}, "by_group": {}}
    for k in ("A", "B", "C"):
        x = [r[k] for r in res]
        out["by_variant"][k] = {"mean": round(float(np.mean(x)), 4), "ci95": _ci(x), "share_better": round(float(np.mean(np.array(x) > 1e-9)), 3), "share_worse": round(float(np.mean(np.array(x) < -1e-9)), 3)}
    groups = [("real towns", [r for r in res if r["real"]]), ("synthetic", [r for r in res if not r["real"]])]
    groups += [(f"tier {t}", [r for r in res if r["tier"] == t]) for t in ("trivial", "moderate", "serious", "severe")]
    for name, sel in groups:
        if sel:
            out["by_group"][name] = {"n": len(sel), "mean_AB": round(float(np.mean([(r["A"] + r["B"]) / 2 for r in sel])), 4)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    res = unbiased_headroom(a.folder, a.n, a.workers)
    (Path(a.folder) / "headroom.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
