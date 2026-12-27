"""Sanity check for the scorecard: a perfect answerer must score ~100% and an alert-only answerer ~0%.

    python -m pivot.eval.selftest --rows data/eval_quick.jsonl --out out/eval/selftest --limit 12

Writes oracle_completions.jsonl and alert_completions.jsonl, scores both. If the oracle does not come out
near the top and alert-only near zero, the scorecard (not the model) is wrong.
"""

import argparse
import json
from pathlib import Path

from pivot.baselines import alert_only
from pivot.eval.scorecard import KEEP_MARGIN, run
from pivot.rl.reward import _PAYLOADS
from pivot.scenarios.provider import get_scenario
from pivot.schemas.strategy import PlanProposal, ReplanResponse
from pivot.tasks.common import rank_candidates
from pivot.tasks.perturb import apply_all
from pivot.validation import validate_proposal


def _dump(m) -> str:
    return json.dumps(m.model_dump(mode="json"), separators=(",", ":"))


def make(row: dict, mode: str) -> str | None:
    t = row["task"]
    if t in ("tools", "scenario"):
        if t == "tools":
            return json.dumps([{"name": n, "arguments": {}} for n in row["oracle_calls"]] if mode == "oracle" else [])
        return row["gold_spec_json"] if mode == "oracle" else "{}"
    sc = get_scenario(row["family"], row["seed"])
    w, p = sc.world, sc.params
    if t in ("plan", "hedge"):
        if mode == "alert":
            return _dump(alert_only(w, p))
        ranked = rank_candidates(w, p, row["seed"])
        return _dump(ranked[0]["plan"])
    payloads = [_PAYLOADS[x["kind"]].model_validate(x) for x in json.loads(row["payloads_json"])]
    w1, _ = apply_all(w, payloads)
    prev = PlanProposal.model_validate_json(row["previous_plan"])
    if mode == "alert":
        return _dump(ReplanResponse(reason="alert", decision="revise", plan=alert_only(w1, p)))
    ranked = rank_candidates(w1, p, row["seed"] + 1, extras=(prev,))
    best = ranked[0]
    pr = next((c for c in ranked if c["plan"] == prev), None)
    keep = validate_proposal(prev, w1).ok and pr is not None and pr["robust"] >= best["robust"] - KEEP_MARGIN
    return _dump(ReplanResponse(reason="selftest", decision="keep" if keep else "revise", plan=None if keep else best["plan"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=12, help="rows per task")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    rows = [json.loads(line) for line in Path(a.rows).read_text(encoding="utf-8").splitlines() if line.strip()]
    per: dict[str, int] = {}
    sel = []
    for r in rows:
        per[r["task"]] = per.get(r["task"], 0) + 1
        if per[r["task"]] <= a.limit:
            sel.append(r)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sub = out / "rows.jsonl"
    sub.write_text("\n".join(json.dumps(r) for r in sel), encoding="utf-8")
    for mode in ("oracle", "alert"):
        cp = out / f"{mode}_completions.jsonl"
        with open(cp, "w", encoding="utf-8") as f:
            for r in sel:
                c = make(r, mode)
                if c is not None:
                    f.write(json.dumps({"id": r["id"], "task": r["task"], "completion": c}) + "\n")
        print(f"\n===== {mode.upper()} =====", flush=True)
        card = run(str(sub), str(cp), str(out / mode), a.workers, True, f"selftest {mode}")
        for c in card["criteria"]:
            print(f"  {c['result']:5} {c['criterion']}: {c['value']}")


if __name__ == "__main__":
    main()
