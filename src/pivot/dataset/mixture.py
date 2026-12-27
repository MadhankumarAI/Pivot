"""Multi-task training mixture: plan + replan + hedge + tools + scenario, on a DESIGNED set of worlds.

Pipeline
  1. DESIGN   choose which worlds enter each split: synthetic layouts + real OpenStreetMap towns,
              stratified by difficulty tier and wind regime (pivot.dataset.design).
  2. LABEL    every task builder labels its worlds with the same simulator-verified pipeline
              (baselines + OR optimum + multi-start search, scored under simulator variants A and B;
              variant C is held out and only used to report label quality).
  3. EXPORT   JSONL files (nested/ragged objects stored as JSON strings so Arrow inference never fails):

  sft_train.jsonl / sft_dev.jsonl   chat rows: id, task, split, family, tier, messages, tools_json?, tokens
  dpo_train.jsonl                   prompt / chosen / rejected (TRL conversational format) + task
  rl_train.jsonl                    prompt + the fields the simulator reward needs to rebuild the world
  eval_test.jsonl / eval_ood.jsonl  held-out prompts (+ schema_json) to score a trained model
  design.json                       the sampling design actually realised (tiers, sources, seeds)
  report.json / manifest.json       counts, token stats, drop counts, raw-data provenance, file hashes

Splits are disjoint by seed AND, for real data, by town: a town is entirely in one split. `ood` is a
synthetic layout family never seen in training. Training is not done here.
"""

import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field

from pivot.scenarios import Family
from pivot.schemas.common import SCHEMA_VERSION, PivotModel
from pivot.sim import SIM_VERSION
from pivot.tasks import BUILDERS

SEED_STRIDE = {"train": 0, "dev": 100_000, "test": 200_000, "ood": 300_000}
DEFAULT_SHARES = {"plan": 0.40, "replan": 0.20, "hedge": 0.15, "tools": 0.15, "scenario": 0.10}
DEFAULT_SIZES = {"train": 7000, "dev": 500, "test": 400, "ood": 400}
DEFAULT_REAL_SHARE = {"train": 0.45, "dev": 0.5, "test": 0.6, "ood": 0.0}
WORLD_TASKS = ("plan", "replan", "hedge", "tools")  # tasks that label a world (scenario is text -> spec)


class MixConfig(PivotModel):
    out_dir: str
    seed: int = 0
    sizes: dict[str, int] = Field(default_factory=lambda: dict(DEFAULT_SIZES))
    shares: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_SHARES))
    real_share: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_REAL_SHARE))
    train_families: tuple[Family, ...] = (Family.GRID_TOWN, Family.VALLEY)
    ood_family: Family = Family.WUI_SPRAWL
    real_cache: str = Field(default_factory=lambda: str(__import__("pivot.realworld.fetch", fromlist=["default_cache"]).default_cache()))
    use_real: bool = True
    n_random: int = 2
    search_iters: int = 40
    hedge_search_iters: int = 8
    n_runs: int = 3
    token_budget: int = 4096
    workers: int = 1
    tokenizer: str | None = Field(default=None, description="HF tokenizer id; gives exact chat-template token counts")
    imported_candidates: str | None = Field(default=None, description="JSONL of teacher plans: {scenario_id, source, proposal}")


@lru_cache(maxsize=2)
def _tok(name: str):
    from transformers import AutoTokenizer  # installed on the training machine / optional here

    return AutoTokenizer.from_pretrained(name)


def _exact_tokens(name: str, row: dict[str, Any]) -> int:
    tok = _tok(name)
    kwargs = {"tools": json.loads(row["tools_json"])} if row.get("tools_json") else {}
    ids = tok.apply_chat_template(row["messages"], tokenize=True, **kwargs)
    ids = ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids
    return len(ids)


def _normalise(row: dict[str, Any]) -> dict[str, Any]:
    """Ragged/nested objects -> JSON strings (Arrow-safe)."""
    out = dict(row)
    for key in ("json_schema", "tools"):
        if key in out and out[key] is not None:
            out[key + "_json" if key == "tools" else "schema_json"] = json.dumps(out.pop(key), separators=(",", ":"))
        else:
            out.pop(key, None)
    return out


# ------------------------------------------------------------------------------ design


def _available_sites(cfg: MixConfig, split: str) -> list[str]:
    """Real towns for this split whose raw data is cached and that build into a valid world."""
    if not cfg.use_real or cfg.real_share.get(split, 0.0) <= 0:
        return []
    from pivot.realworld.builder import SiteTooSparse, build_site_scenario
    from pivot.realworld.sites import sites_for

    ok = []
    for s in sites_for(split if split != "ood" else "none"):
        try:
            build_site_scenario(s.key, 0, cfg.real_cache)  # the whole path: OSM + weather + world; a half-downloaded town is not available
            ok.append(s.key)
        except (SiteTooSparse, FileNotFoundError, RuntimeError, OSError):
            continue
    return ok


def _design_one(args: tuple) -> tuple[str, list[int], list[float], dict]:
    from pivot.dataset.design import select_seeds

    key, n, start, cache = args
    if key.startswith("real:"):
        os.environ["PIVOT_REAL_CACHE"] = cache
    d = select_seeds(key, n, start=start)
    return key, d.seeds, d.accepted_difficulty, {"tiers": d.tiers, "scanned": d.scanned}


def design_worlds(cfg: MixConfig, n_per_split: dict[str, int]) -> tuple[dict[str, list[dict]], dict]:
    """Per split: an ordered, shuffled list of {family, seed, tier, difficulty} drawn by stratified design."""
    from pivot.dataset.design import tier_of

    jobs, plan = [], {}
    for split, n in n_per_split.items():
        fams = (cfg.ood_family.value,) if split == "ood" else tuple(f.value for f in cfg.train_families)
        sites = _available_sites(cfg, split)
        n_real = round(n * cfg.real_share.get(split, 0.0)) if sites else 0
        alloc: dict[str, int] = {}
        for i, s in enumerate(sites):
            alloc[f"real:{s}"] = n_real // len(sites) + (1 if i < n_real % len(sites) else 0)
        n_syn = n - sum(alloc.values())
        for i, f in enumerate(fams):
            alloc[f] = n_syn // len(fams) + (1 if i < n_syn % len(fams) else 0)
        plan[split] = alloc
        for key, k in alloc.items():
            if k > 0:
                jobs.append((split, (key, k, cfg.seed * 1_000_000 + SEED_STRIDE[split], cfg.real_cache)))
    if cfg.workers > 1:
        with ProcessPoolExecutor(max_workers=min(cfg.workers, os.cpu_count() or 1)) as ex:
            res = list(ex.map(_design_one, [j[1] for j in jobs]))
    else:
        res = [_design_one(j[1]) for j in jobs]
    worlds: dict[str, list[dict]] = defaultdict(list)
    info: dict = {"allocation": plan, "per_source": {}}
    for (split, _), (key, seeds, diffs, meta) in zip(jobs, res):
        info["per_source"][f"{split}/{key}"] = {"n": len(seeds), **meta}
        worlds[split] += [{"family": key, "seed": s, "difficulty": round(d, 5), "tier": tier_of(d)} for s, d in zip(seeds, diffs)]
    rng = np.random.default_rng([cfg.seed, 4242])
    for split in worlds:
        order = rng.permutation(len(worlds[split]))
        worlds[split] = [worlds[split][i] for i in order]
    return dict(worlds), info


# ------------------------------------------------------------------------------ labelling


_IMPORTED: dict[str, Any] = {}


def _job(args: tuple) -> tuple[str, str, int, dict[str, Any] | None]:
    cfgd, task, split, index, world_ref = args
    cfg = MixConfig.model_validate(cfgd)
    bcfg = {
        "seed": cfg.seed, "n_random": cfg.n_random, "search_iters": cfg.search_iters,
        "hedge_search_iters": cfg.hedge_search_iters, "n_runs": cfg.n_runs, "imported": _IMPORTED.get("v"),
    }
    if cfg.use_real:
        os.environ["PIVOT_REAL_CACHE"] = cfg.real_cache
    try:
        if task == "scenario":
            fams = (cfg.ood_family,) if split == "ood" else cfg.train_families
            row = BUILDERS[task](bcfg, split, SEED_STRIDE[split] + index, fams, None)
        else:
            row = BUILDERS[task](bcfg, split, world_ref["seed"] - cfg.seed * 1_000_000, (world_ref["family"],), None)
    except Exception as e:  # one bad scenario must not kill the build; counted in the report
        return task, split, index, {"_error": f"{type(e).__name__}: {e}"[:200]}
    if row is None:
        return task, split, index, None
    row = _normalise(row)
    row["id"] = f"{task}-{split}-{index}"
    if world_ref:
        row["tier"], row["difficulty"] = world_ref["tier"], world_ref["difficulty"]
    if cfg.tokenizer:
        row["tokens"] = _exact_tokens(cfg.tokenizer, row)
    return task, split, index, row


def _load_imported(path: str | None) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    if path:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                out[d["scenario_id"]].append(d)
    return dict(out)


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def build_mixture(cfg: MixConfig) -> dict[str, Any]:
    os.environ["PIVOT_REAL_OFFLINE"] = "1"  # builds use only cached raw data (reproducible, never touches the network)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _IMPORTED["v"] = _load_imported(cfg.imported_candidates)
    total_share = sum(cfg.shares.values())
    cfgd = cfg.model_dump(mode="json")
    targets = {(split, task): round(n * share / total_share) for split, n in cfg.sizes.items() for task, share in cfg.shares.items()}
    n_try = {(s, t): int(targets[(s, t)] * (1.7 if t == "hedge" else 1.25)) + 3 for (s, t) in targets}
    n_worlds = {split: max(n_try[(split, t)] for t in WORLD_TASKS if t in cfg.shares) for split in cfg.sizes}

    worlds, design_info = design_worlds(cfg, n_worlds)
    jobs = []
    for split in cfg.sizes:
        for task in cfg.shares:
            if task == "scenario":
                jobs += [(cfgd, task, split, i, None) for i in range(n_try[(split, task)])]
            else:
                jobs += [(cfgd, task, split, i, worlds[split][i]) for i in range(min(n_try[(split, task)], len(worlds[split])))]

    if cfg.workers > 1:
        with ProcessPoolExecutor(max_workers=min(cfg.workers, os.cpu_count() or 1)) as ex:
            results = list(ex.map(_job, jobs, chunksize=4))
    else:
        results = [_job(j) for j in jobs]

    kept: dict[tuple[str, str], list[dict]] = defaultdict(list)
    errors: Counter = Counter()
    skipped: Counter = Counter()
    over_budget: Counter = Counter()
    for task, split, _i, row in results:
        if row is None:
            skipped[task] += 1
        elif "_error" in row:
            errors[f"{task}: {row['_error']}"] += 1
        elif len(kept[(split, task)]) < targets[(split, task)]:
            if row["tokens"] > cfg.token_budget:
                over_budget[task] += 1
            else:
                kept[(split, task)].append(row)

    rng = np.random.default_rng([cfg.seed, 99])
    sft: dict[str, list] = defaultdict(list)
    dpo: list[dict] = []
    rl: list[dict] = []
    evalr: dict[str, list] = defaultdict(list)
    for (split, task), rows in kept.items():
        for r in rows:
            d, rlr = r.pop("dpo", None), r.pop("rl", None)
            meta = r.pop("meta", None)
            r["meta_json"] = json.dumps(meta, separators=(",", ":")) if meta else None
            if split in ("train", "dev"):
                sft[split].append(r)
            extra = {"payloads_json": json.dumps(rlr.get("payloads")) if rlr and "payloads" in rlr else None, "gold_spec_json": json.dumps(rlr.get("gold_spec")) if rlr and "gold_spec" in rlr else None}
            if split == "train":
                if d:
                    dpo.append({**d, "task": task, "split": split, "id": r["id"]})
                if rlr:
                    rl.append(_normalise({**{k: v for k, v in rlr.items() if k not in ("payloads", "gold_spec")}, "id": r["id"], "split": split, "task": task}) | extra)
            if split in ("test", "ood") and rlr:
                evalr[split].append({**{k: v for k, v in rlr.items() if k not in ("payloads", "gold_spec")}, **extra, "id": r["id"], "split": split, "task": task, "tier": r.get("tier"), "schema_json": r.get("schema_json"), "tools_json": r.get("tools_json")})
    for rows in (sft["train"], rl, dpo):
        rng.shuffle(rows)

    files = {
        "sft_train.jsonl": sft["train"], "sft_dev.jsonl": sft["dev"], "dpo_train.jsonl": dpo, "rl_train.jsonl": rl,
        "eval_test.jsonl": evalr["test"], "eval_ood.jsonl": evalr["ood"],
    }
    for name, rows in files.items():
        _write(out / name, rows)
    (out / "design.json").write_text(json.dumps({**design_info, "worlds": {k: v for k, v in worlds.items()}}, indent=1), encoding="utf-8")

    report = _report(cfg, kept, files, errors, skipped, over_budget, design_info, worlds)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest = {
        "config": cfgd, "schema_version": SCHEMA_VERSION, "sim_version": SIM_VERSION,
        "raw_data": _raw_provenance(cfg, worlds),
        "files": {n: {"rows": len(r), "sha256": hashlib.sha256((out / n).read_bytes()).hexdigest()} for n, r in files.items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return report


def _raw_provenance(cfg: MixConfig, worlds: dict[str, list[dict]]) -> dict[str, Any]:
    """For every real town used: raw OSM/weather file hashes, census basis and plausibility ratio."""
    sites = sorted({w["family"].split(":", 1)[1] for ws in worlds.values() for w in ws if w["family"].startswith("real:")})
    if not sites:
        return {}
    from pivot.realworld.builder import build_site_model, scenario_provenance

    out = {}
    for s in sites:
        m = build_site_model(s, cfg.real_cache)
        out[s] = {"osm_sha256": m.provenance["osm_sha256"], "overpass_timestamp": m.provenance["overpass_timestamp"], "weather_sha256": scenario_provenance(s, 0, cfg.real_cache)["weather_sha256"], "stats": m.stats, "split": m.site.split}
    return out


def _report(cfg, kept, files, errors, skipped, over_budget, design_info, worlds) -> dict[str, Any]:
    per_task: dict[str, dict] = {}
    for (split, task), rows in kept.items():
        toks = [r["tokens"] for r in rows]
        d = per_task.setdefault(task, {"rows": {}, "tokens": {}})
        d["rows"][split] = len(rows)
        if toks and split == "train":
            d["tokens"] = {"mean": round(float(np.mean(toks)), 1), "p95": round(float(np.percentile(toks, 95)), 1), "max": int(max(toks))}
    sft_train = files["sft_train.jsonl"]
    meta = [json.loads(r["meta_json"]) for r in sft_train if r.get("meta_json") and r["task"] == "replan"]
    plan_meta = [json.loads(r["meta_json"]) for r in sft_train if r.get("meta_json") and r["task"] == "plan"]
    tiers_by_split = {s: dict(Counter(w["tier"] for w in ws)) for s, ws in worlds.items()}
    real_share = {s: round(sum(1 for w in ws if w["family"].startswith("real:")) / max(1, len(ws)), 3) for s, ws in worlds.items()}
    gaps = [m["robust"] - m["best_baseline"] for m in plan_meta if m.get("best_baseline") is not None]
    gaps_c = [m["heldout_C_label"] - m["heldout_C_best_baseline"] for m in plan_meta if m.get("heldout_C_best_baseline") is not None]
    return {
        "rows": {n: len(r) for n, r in files.items()},
        "per_task": per_task,
        "sft_train_total_tokens": sum(r["tokens"] for r in sft_train),
        "token_counter": cfg.tokenizer or "estimate(chars/2.8)",
        "token_budget": cfg.token_budget,
        "dropped_over_budget": dict(over_budget),
        "scenarios_without_example": dict(skipped),
        "build_errors": dict(errors),
        "design": {"tier_counts_by_split": tiers_by_split, "real_world_share_by_split": real_share, "allocation": design_info["allocation"]},
        "label_headroom_plan_train": {
            "mean_label_minus_best_baseline_AB": round(float(np.mean(gaps)), 4) if gaps else None,
            "share_label_strictly_better_AB": round(float(np.mean([g > 1e-9 for g in gaps])), 3) if gaps else None,
            "mean_label_minus_best_baseline_C_heldout": round(float(np.mean(gaps_c)), 4) if gaps_c else None,
            "share_label_strictly_better_C_heldout": round(float(np.mean([g > 1e-9 for g in gaps_c])), 3) if gaps_c else None,
            "label_source_counts": dict(Counter(m["source"] for m in plan_meta)),
        },
        "replan_keep_share": float(np.mean([m["decision"] == "keep" for m in meta])) if meta else None,
        "tool_calls_per_example": dict(sorted(Counter(json.loads(r["meta_json"])["n_calls"] for r in sft_train if r["task"] == "tools" and r.get("meta_json")).items())),
        "notes": [
            "Labels are the best candidate by mean robust score over simulator variants A and B (OR optimum, multi-start search, baselines, optional teacher plans), subject to a non-regression guard.",
            "Variant C is never used to choose labels; label_headroom_*_C_heldout is the unbiased estimate of label quality.",
            "Real-geometry worlds use today's OpenStreetMap, so towns are as mapped now (e.g. post-fire Paradise), not as on a historical fire date.",
            "Replan worlds do not advance time; plans have no decision points; the simulator is not calibrated to a real incident.",
        ],
    }
