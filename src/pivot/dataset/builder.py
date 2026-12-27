"""Dataset builder: scenarios -> candidates -> simulator scores -> training files.

No training happens here. Output files (JSONL, one object per line):

  scenarios.jsonl   every scenario (family, seed, split) + world + sim params
  prompts.jsonl     model input messages + the per-world decode JSON schema
                    (use it to label scenarios with frontier models, then re-import)
  candidates.jsonl  every candidate plan with validation result and robust scores
  sft.jsonl         chat examples: best valid plan per scenario (train/dev only)
  dpo.jsonl         preference pairs in TRL conversational format (prompt / chosen / rejected)
  rl_scenarios.jsonl  prompt + (family, seed, split): regenerate the world with the same simulator to compute rewards
  report.json       counts, token statistics, score headroom, simulator-variant agreement
  manifest.json     config, versions and file hashes

Splits are disjoint by seed, and `ood` uses a layout family never seen in train.
`test` and `ood` candidates are also scored under simulator variant B, which is
never used for training labels: it measures robustness to model misspecification.
"""

import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field

from pivot.baselines import _eta, baseline_candidates
from pivot.scenarios import Family, generate_scenario
from pivot.search import search_refine
from pivot.schemas.common import SCHEMA_VERSION, PivotModel
from pivot.schemas.strategy import PlanProposal, proposal_json_schema
from pivot.sim import SIM_VERSION, SimVariant, evaluate_robust
from pivot.validation import validate_proposal
from pivot.view import build_messages, count_tokens, render_plan

SEED_STRIDE = {"train": 0, "dev": 100_000, "test": 200_000, "ood": 300_000}


class DatasetConfig(PivotModel):
    out_dir: str
    seed: int = 0
    n_train: int = 200
    n_dev: int = 30
    n_test: int = 30
    n_ood: int = 30
    train_families: tuple[Family, ...] = (Family.GRID_TOWN, Family.VALLEY)
    ood_family: Family = Family.WUI_SPRAWL
    n_random_plans: int = 3
    n_runs: int = 6
    search_iters: int = Field(default=30, ge=0, description="Simulator-guided local-search iterations for the search teacher (0 = off)")
    token_budget: int = 4096
    pair_margin: float = 0.02
    workers: int = 1
    tokenizer: str | None = Field(default=None, description="HF tokenizer id for exact token counts (optional)")
    imported_candidates: str | None = Field(default=None, description="JSONL of teacher plans: {scenario_id, source, proposal}")


def _counter(cfg: DatasetConfig):
    if not cfg.tokenizer:
        return None
    from transformers import AutoTokenizer  # type: ignore  # optional, installed on the training machine

    tok = AutoTokenizer.from_pretrained(cfg.tokenizer)
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def _summ(ev) -> dict[str, Any]:
    return {
        "robust_score": round(ev.robust_score, 5),
        "mean_score": round(ev.mean_score, 5),
        "worst_score": round(ev.worst_score, 5),
        "mean_casualties": round(ev.mean_casualties, 2),
        "mean_protected": round(ev.mean_protected, 2),
        "flags": [f.value for f in ev.flags],
    }


def _process(args: tuple[dict, str, int, dict[str, list[dict]]]) -> dict[str, Any]:
    cfgd, split, seed, imported = args
    cfg = DatasetConfig.model_validate(cfgd)
    family = cfg.ood_family if split == "ood" else cfg.train_families[seed % len(cfg.train_families)]
    sc = generate_scenario(family, cfg.seed * 1_000_000 + seed)
    world, params = sc.world, sc.params
    eta = _eta(world, params)
    messages = build_messages(world, eta)
    rng = np.random.default_rng([cfg.seed, seed, 7])

    cands: list[dict[str, Any]] = []
    base_plans = baseline_candidates(world, rng, cfg.n_random_plans, params)
    plans = [(p, "baseline") for p in base_plans]
    if cfg.search_iters > 0:
        if base_plans:
            # refine the best heuristic (a quick 3-run check keeps this cheap)
            scored = [(evaluate_robust(world, p, plan_id="q", params=params, n_runs=3, base_seed=seed + 5_000).robust_score, p) for p in base_plans]
            start = max(scored, key=lambda t: t[0])[1]
            plans.append((search_refine(world, params, start, seed=seed, iters=cfg.search_iters), "search"))
    for item in imported.get(sc.scenario_id, []):
        try:
            plans.append((PlanProposal.model_validate(item["proposal"]), item.get("source", "imported")))
        except Exception as e:  # keep the failure: invalid teacher output is data too
            cands.append({"plan_id": f"{sc.scenario_id}-bad", "source": item.get("source", "imported"), "valid": False, "schema_error": str(e)[:300]})

    for k, (prop, source) in enumerate(plans):
        pid = f"{sc.scenario_id}-c{k}"
        q = validate_proposal(prop, world)
        rec: dict[str, Any] = {"plan_id": pid, "source": source, "strategy_name": prop.strategy_name, "valid": q.ok, "proposal": prop.model_dump(mode="json")}
        if not q.ok:
            rec["issues"] = [f"{i.code.value}:{i.path}" for i in q.errors()][:10]
            cands.append(rec)
            continue
        ev_a = evaluate_robust(world, prop, plan_id=pid, params=params.model_copy(update={"variant": SimVariant.A}), n_runs=cfg.n_runs, base_seed=seed)
        rec["eval_A"] = _summ(ev_a)
        if split in ("test", "ood"):
            ev_b = evaluate_robust(world, prop, plan_id=pid, params=params.model_copy(update={"variant": SimVariant.B}), n_runs=cfg.n_runs, base_seed=seed)
            rec["eval_B"] = _summ(ev_b)
        cands.append(rec)

    valid = [c for c in cands if c.get("valid") and "eval_A" in c]
    valid.sort(key=lambda c: -c["eval_A"]["robust_score"])
    out: dict[str, Any] = {"scenario": {"scenario_id": sc.scenario_id, "family": family.value, "seed": sc.seed, "split": split, "params": params.model_dump(mode="json"), "world": world.model_dump(mode="json")}}
    out["prompt"] = {"scenario_id": sc.scenario_id, "split": split, "messages": messages, "json_schema": proposal_json_schema(world)}
    out["candidates"] = [{"scenario_id": sc.scenario_id, "split": split, **c} for c in cands]
    out["rl"] = {"scenario_id": sc.scenario_id, "family": family.value, "seed": sc.seed, "split": split, "prompt": messages}  # `prompt` column is what TRL GRPO expects
    out["tokens"] = None
    out["sft"], out["dpo"] = None, []
    out["rank_agreement"] = None

    if valid:
        best = valid[0]
        target = render_plan(PlanProposal.model_validate(best["proposal"]))
        counter = _counter(cfg)
        tokens = count_tokens(messages, target, counter)
        out["tokens"] = tokens
        if split in ("train", "dev") and tokens <= cfg.token_budget:
            out["sft"] = {
                "id": best["plan_id"],
                "split": split,
                "family": family.value,
                "messages": [*messages, {"role": "assistant", "content": target}],
                "meta": {"robust_score": best["eval_A"]["robust_score"], "source": best["source"], "strategy": best["strategy_name"], "tokens": tokens},
            }
            gaps = [c for c in valid[1:] if best["eval_A"]["robust_score"] - c["eval_A"]["robust_score"] >= cfg.pair_margin]
            picks = []
            if gaps:
                picks.append(gaps[-1])  # clearly worst
                if len(gaps) > 2:
                    picks.append(gaps[len(gaps) // 2])  # a middling plan
            for c in picks:
                out["dpo"].append(
                    {
                        "scenario_id": sc.scenario_id,
                        "split": split,
                        "prompt": messages,  # TRL conversational DPO format: chosen/rejected are assistant messages
                        "chosen": [{"role": "assistant", "content": target}],
                        "rejected": [{"role": "assistant", "content": render_plan(PlanProposal.model_validate(c["proposal"]))}],
                        "chosen_score": best["eval_A"]["robust_score"],
                        "rejected_score": c["eval_A"]["robust_score"],
                    }
                )
        both = [c for c in valid if "eval_B" in c]
        if len(both) >= 3:
            out["rank_agreement"] = _kendall([c["eval_A"]["robust_score"] for c in both], [c["eval_B"]["robust_score"] for c in both])
    return out


def _kendall(a: list[float], b: list[float]) -> float:
    n, conc, disc = len(a), 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            s = (a[i] - a[j]) * (b[i] - b[j])
            conc += s > 0
            disc += s < 0
    return (conc - disc) / max(1, conc + disc)


def _load_imported(path: str | None) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    if path:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                out[d["scenario_id"]].append(d)
    return out


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_dataset(cfg: DatasetConfig) -> dict[str, Any]:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    imported = _load_imported(cfg.imported_candidates)
    cfgd = cfg.model_dump(mode="json")
    jobs = [(cfgd, split, SEED_STRIDE[split] + i, imported) for split, n in (("train", cfg.n_train), ("dev", cfg.n_dev), ("test", cfg.n_test), ("ood", cfg.n_ood)) for i in range(n)]

    if cfg.workers > 1:
        with ProcessPoolExecutor(max_workers=min(cfg.workers, os.cpu_count() or 1)) as ex:
            results = list(ex.map(_process, jobs, chunksize=4))
    else:
        results = [_process(j) for j in jobs]

    files = {
        "scenarios.jsonl": [r["scenario"] for r in results],
        "prompts.jsonl": [r["prompt"] for r in results],
        "candidates.jsonl": [c for r in results for c in r["candidates"]],
        "sft.jsonl": [r["sft"] for r in results if r["sft"]],
        "dpo.jsonl": [d for r in results for d in r["dpo"]],
        "rl_scenarios.jsonl": [r["rl"] for r in results],
    }
    for name, rows in files.items():
        _write_jsonl(out / name, rows)

    report = _report(cfg, results, files)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest = {
        "config": cfgd,
        "schema_version": SCHEMA_VERSION,
        "sim_version": SIM_VERSION,
        "files": {n: {"rows": len(rows), "sha256": _sha(out / n)} for n, rows in files.items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return report


def _pct(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q)) if xs else float("nan")


def _report(cfg: DatasetConfig, results: list[dict], files: dict[str, list[dict]]) -> dict[str, Any]:
    by_split = Counter(r["scenario"]["split"] for r in results)
    toks = [r["tokens"] for r in results if r["tokens"]]
    cands = files["candidates.jsonl"]
    valid = [c for c in cands if c.get("valid")]
    best_gap, best_vs_alert, winners = [], [], Counter()
    for r in results:
        v = sorted([c for c in r["candidates"] if c.get("valid") and "eval_A" in c], key=lambda c: -c["eval_A"]["robust_score"])
        if not v:
            continue
        winners[v[0]["strategy_name"]] += 1
        alert = [c for c in v if c["strategy_name"] == "Alert only"]
        if alert:
            best_vs_alert.append(v[0]["eval_A"]["robust_score"] - alert[0]["eval_A"]["robust_score"])
        best_gap.append(v[0]["eval_A"]["robust_score"] - v[-1]["eval_A"]["robust_score"])
    agree = [r["rank_agreement"] for r in results if r["rank_agreement"] is not None]
    return {
        "scenarios_by_split": dict(by_split),
        "rows": {n: len(rows) for n, rows in files.items()},
        "candidates": {"total": len(cands), "valid": len(valid), "valid_rate": round(len(valid) / max(1, len(cands)), 4)},
        "tokens": {
            "budget": cfg.token_budget,
            "counter": cfg.tokenizer or "estimate(chars/2.8)",
            "mean": round(float(np.mean(toks)), 1) if toks else None,
            "p50": _pct(toks, 50),
            "p95": _pct(toks, 95),
            "max": max(toks) if toks else None,
            "over_budget": sum(t > cfg.token_budget for t in toks),
        },
        "score_headroom": {
            "mean_best_minus_worst": round(float(np.mean(best_gap)), 4) if best_gap else None,
            "mean_best_minus_alert_only": round(float(np.mean(best_vs_alert)), 4) if best_vs_alert else None,
        },
        "winning_strategy_counts": dict(winners),
        "simulator_variant_rank_agreement_kendall_tau": {"mean": round(float(np.mean(agree)), 4) if agree else None, "n_scenarios": len(agree), "min": round(float(np.min(agree)), 4) if agree else None},
        "notes": [
            "SFT/DPO labels come from baseline heuristics plus any imported teacher plans; headroom above them requires teacher plans (see imported_candidates).",
            "Rationales on baseline plans are templated; replace with teacher rationales for reasoning quality.",
            "test and ood candidates are also scored under simulator variant B (never used for training labels).",
        ],
    }


