"""Score a trained model's outputs in the simulator and compare with baselines.

  python -m pivot.eval.score --rows data/mix_v1/eval_test.jsonl --completions out/test_completions.jsonl

`completions` is JSONL: {"id": "<row id>", "completion": "<model text>"}.
Reports, per task and split, under simulator variant A (training model) and B
(held out, never used for labels):

  valid_rate, mean reward, and for plan/replan/hedge a paired comparison against
  the baselines (alert-only, nearest-shelter, ETA-staged) with a bootstrap 95% CI
  on the mean difference. For scenario: field-match score.

Use `--baseline-only` to score the heuristic baselines alone (a pipeline check that needs no model).
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from pivot.baselines import alert_only, eta_staged, nearest_shelter_all_now
from pivot.rl.reward import evaluate_completion
from pivot.scenarios.provider import get_scenario
from pivot.view import render_plan

BASELINES = {"alert_only": alert_only, "nearest_shelter": nearest_shelter_all_now, "eta_staged": eta_staged}


def _boot_ci(diffs: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    if not diffs:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    d = np.asarray(diffs)
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def baseline_completion(row: dict, name: str) -> str | None:
    if row["task"] not in ("plan", "hedge"):
        return None
    sc = get_scenario(row["family"], row["seed"])
    p = BASELINES[name](sc.world, sc.params)
    return render_plan(p) if p else None


def score_rows(rows: list[dict], completions: dict[str, str], variants=("A", "B"), n_runs: int = 3) -> dict:
    out: dict = {}
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    for task, trs in by_task.items():
        entry: dict = {"n": len(trs)}
        for v in variants:
            if task == "scenario" and v == "B":
                continue
            res = [(r, *evaluate_completion(r, completions[r["id"]], variant=v, n_runs=n_runs)) for r in trs if r["id"] in completions]
            if not res:
                continue
            scores = [s for _, s, _ in res]
            ve: dict = {"valid_rate": round(float(np.mean([ok for *_, ok in res])), 4), "mean_reward": round(float(np.mean(scores)), 4)}
            if task in ("plan", "hedge"):
                for name in BASELINES:
                    diffs = []
                    for r, s, _ in res:
                        c = baseline_completion(r, name)
                        if c is None:
                            continue
                        diffs.append(s - evaluate_completion(r, c, variant=v, n_runs=n_runs)[0])
                    if diffs:
                        lo, hi = _boot_ci(diffs)
                        ve[f"vs_{name}"] = {"mean_diff": round(float(np.mean(diffs)), 4), "ci95": [round(lo, 4), round(hi, 4)], "win_rate": round(float(np.mean([d > 0 for d in diffs])), 3)}
            entry[f"variant_{v}"] = ve
        out[task] = entry
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--completions", default=None)
    ap.add_argument("--baseline-only", default=None, choices=list(BASELINES), help="score this heuristic as if it were the model")
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()
    rows = [json.loads(line) for line in Path(a.rows).read_text(encoding="utf-8").splitlines() if line.strip()]
    if a.baseline_only:
        comps = {r["id"]: c for r in rows if (c := baseline_completion(r, a.baseline_only))}
        rows = [r for r in rows if r["id"] in comps]
    else:
        comps = {}
        for line in Path(a.completions).read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                comps[d["id"]] = d["completion"]
    print(json.dumps(score_rows(rows, comps, n_runs=a.runs), indent=2))


if __name__ == "__main__":
    main()
