"""Task: strategy generation (the core skill) on the same framework as the other tasks.

Labels: best-scoring valid candidate (baselines + simulator-guided search + any
imported teacher plans). DPO pairs: best vs a clearly worse plan.

Teacher hook: cfg["imported"] maps scenario_id -> list of plan dicts (from Claude, GPT, ...).
They are validated and scored exactly like every other candidate, so a better
teacher plan simply wins the label.
"""

from typing import Any

from pivot.baselines import _eta
from pivot.scenarios import Family
from pivot.sim import SimVariant, evaluate_robust
from pivot.scenarios.provider import get_scenario
from pivot.schemas.strategy import PlanProposal, proposal_json_schema
from pivot.tasks.common import rank_candidates
from pivot.view import build_messages, count_tokens, render_plan

PAIR_MARGIN = 0.02


def build(cfg: dict[str, Any], split: str, seed: int, families: tuple[Family, ...], counter=None) -> dict[str, Any] | None:
    fam0 = families[seed % len(families)]
    family = str(getattr(fam0, "value", fam0))
    sc = get_scenario(family, cfg["seed"] * 1_000_000 + seed)
    world, params = sc.world, sc.params
    extras = []
    for item in (cfg.get("imported") or {}).get(sc.scenario_id, []):
        try:
            extras.append(PlanProposal.model_validate(item["proposal"]))
        except Exception:
            continue
    ranked = rank_candidates(world, params, seed, n_random=cfg["n_random"], search_iters=cfg["search_iters"], n_runs=cfg["n_runs"], extras=tuple(extras))
    if not ranked:
        return None
    best = ranked[0]
    base = max((c for c in ranked if c["source"] == "baseline"), key=lambda c: c["robust"], default=None)
    held = params.model_copy(update={"variant": SimVariant.C})  # held-out simulator structure: never used to choose labels

    def c_score(plan) -> float:
        return round(evaluate_robust(world, plan, plan_id="hc", params=held, n_runs=4, base_seed=seed + 777).robust_score, 5)

    messages = build_messages(world, _eta(world, params))
    target = render_plan(best["plan"])
    gaps = [c for c in ranked[1:] if best["robust"] - c["robust"] >= PAIR_MARGIN]
    rejected = render_plan(gaps[-1]["plan"]) if gaps else None
    return {
        "task": "plan", "split": split, "scenario_id": sc.scenario_id, "family": family,
        "tokens": count_tokens(messages, target, counter),
        "messages": [*messages, {"role": "assistant", "content": target}],
        "json_schema": proposal_json_schema(world),
        "dpo": ({"prompt": messages, "chosen": [{"role": "assistant", "content": target}], "rejected": [{"role": "assistant", "content": rejected}]} if rejected else None),
        "rl": {"task": "plan", "family": family, "seed": cfg["seed"] * 1_000_000 + seed, "prompt": messages},
        "meta": {
            "source": best["source"], "robust": best["robust"], "per_variant": best["per_variant"], "guard_ok": best["guard_ok"], "n_candidates": len(ranked),
            "best_baseline": base["robust"] if base else None, "best_baseline_per_variant": base["per_variant"] if base else None,
            "heldout_C_label": c_score(best["plan"]), "heldout_C_best_baseline": c_score(base["plan"]) if base else None,
        },
    }
