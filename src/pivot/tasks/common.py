"""Shared pieces for the task builders: system prompts, candidate ranking, event construction."""

from datetime import timedelta
from typing import Any

import numpy as np

from pivot.baselines import baseline_candidates
from pivot.schemas.events import CanonicalEvent, Provenance, SourceRef
from pivot.schemas.strategy import PlanProposal
from pivot.schemas.world import WorldState
from pivot.or_baseline import or_assignment
from pivot.search import ensemble_scorer, search_refine
from pivot.sim import SimParams, SimVariant, evaluate_robust
from pivot.validation import validate_proposal

PLAN_RULES = (
    "Use only ids listed in the situation. Respect shelter capacity, road status and resource counts. "
    "Times are minutes from now. The plan is tested by a simulator; a human makes the final decision."
)

SYSTEMS = {
    "replan": "[TASK:replan] You are Pivot, a wildfire response planner. A plan is already in force. You are given the original situation, the plan, and CHANGES since it was made. "
    "Answer with JSON: `reason` first, then `decision` (keep or revise), and `plan` only when revising. Keep the plan if the changes do not hurt it; revise if they break its assumptions or a better plan now exists. " + PLAN_RULES,
    "hedge": "[TASK:hedge] You are Pivot, a wildfire response planner. A report is uncertain, so several explanations (HYPOTHESES) are alive with probabilities. Propose ONE plan that does well across them: "
    "start the actions all hypotheses agree on (COMMON) now, stage the uncertain ones later, and do not bet everything on the most likely reading. Answer with plan JSON, `rationale` first. " + PLAN_RULES,
    "tools": "[TASK:tools] You are Pivot, a wildfire response planner with data tools. Some parts of the situation are marked '?' or 'not loaded'. Call only the tools whose data would change your plan, then give the plan JSON (`rationale` first). Do not call tools for data you already have. " + PLAN_RULES,
    "scenario": "[TASK:scenario] You convert a description of a wildfire situation into a scenario spec as JSON. Use only the allowed fields and values. Do not invent details the description does not give; choose the closest allowed value.",
}

_SRC = SourceRef(source_id="builder", kind="simulation", name="dataset builder", reliability=0.9)


def make_event(payload, world: WorldState, idx: int) -> CanonicalEvent:
    t = world.as_of + timedelta(minutes=1 + idx)
    return CanonicalEvent(
        event_id=f"ev_build_{world.world_state_id}_{world.version}_{idx}",
        source=_SRC,
        observed_at=t,
        received_at=t + timedelta(seconds=1),
        confidence=0.9,
        payload=payload,
        provenance=Provenance(adapter_id="builder", adapter_version="1", raw_sha256="0" * 64),
    )


LABEL_VARIANTS = (SimVariant.A, SimVariant.B)  # simulator structures used to choose labels; C is held out
GUARD_TOLERANCE = 0.02
FINAL_RUNS = 10  # perturbed worlds per variant when scoring finalists: paired-difference noise ~0.012 (it is ~0.04 at 4 runs)
LABEL_MARGIN = 0.02  # a search plan must beat the best simple plan by more than the measurement noise to become the label
SIMPLE_SOURCES = {"baseline", "or", "extra"}


def rank_candidates(
    world: WorldState,
    params: SimParams,
    seed: int,
    *,
    n_random: int = 2,
    search_iters: int = 40,
    n_runs: int = 3,
    extras: tuple[PlanProposal, ...] = (),
    variants: tuple[SimVariant, ...] = LABEL_VARIANTS,
    starts: int = 2,
) -> list[dict[str, Any]]:
    """Validated candidates scored on this world under an ensemble of simulator structures, best first.

    Candidate sources: simple baselines, an OR-optimal assignment (leave-now and staged), random valid
    plans, imported teacher plans, and multi-start simulator-guided search. The ranking score is the mean
    robust score over `variants`. A non-regression guard keeps a candidate from winning if it is clearly
    worse than the best baseline under ANY single variant, so a label cannot be a one-simulator artefact.
    """
    rng = np.random.default_rng([seed, 17])
    plans: list[tuple[PlanProposal, str]] = [(p, "baseline") for p in baseline_candidates(world, rng, n_random, params)]
    for kwargs in ({"start_mode": "now", "deploy": False}, {"start_mode": "eta", "deploy": False}):
        p = or_assignment(world, params, **kwargs)
        if p is not None:
            plans.append((p, "or"))
    plans += [(p, "extra") for p in extras]
    plans = [(p, src) for p, src in plans if validate_proposal(p, world).ok]

    quick = ensemble_scorer(world, params, variants, 2, seed + 5_000)
    if search_iters > 0 and plans:
        ranked_quick = sorted(((quick(p), p) for p, _ in plans), key=lambda t: -t[0])
        for k, (_, start_plan) in enumerate(ranked_quick[:starts]):
            plans.append((search_refine(world, params, start_plan, seed=seed + 31 * k, iters=search_iters, n_runs=n_runs, variants=variants), "search"))

    out = []
    for k, (p, source) in enumerate(plans):
        per = {v.value: evaluate_robust(world, p, plan_id=f"c{k}", params=params.model_copy(update={"variant": v}), n_runs=FINAL_RUNS, base_seed=seed) for v in variants}
        out.append({
            "plan": p, "source": source,
            "robust": float(np.mean([e.robust_score for e in per.values()])),
            "per_variant": {v: round(e.robust_score, 5) for v, e in per.items()},
            "casualties": float(np.mean([e.mean_casualties for e in per.values()])),
            "flags": sorted({f.value for e in per.values() for f in e.flags}),
        })
    base = [c for c in out if c["source"] == "baseline"]
    best_base = {v.value: max((c["per_variant"][v.value] for c in base), default=-9.0) for v in variants}
    for c in out:
        c["guard_ok"] = all(c["per_variant"][v] >= best_base[v] - GUARD_TOLERANCE for v in best_base)
    ranked = sorted(out, key=lambda c: (not c["guard_ok"], -c["robust"]))
    # winner's-curse guard: among near-ties prefer the simple, explainable plan
    simple = next((c for c in ranked if c["source"] in SIMPLE_SOURCES and c["guard_ok"]), None)
    if simple is not None and ranked[0]["source"] == "search" and ranked[0]["robust"] - simple["robust"] < LABEL_MARGIN:
        ranked.remove(simple)
        ranked.insert(0, simple)
    return ranked
