"""Task: plan under uncertainty.

An ambiguous report keeps several explanations alive (HypothesisSet). The model
must output one plan that does well across them: start the actions every
hypothesis agrees on now, stage the uncertain ones later.

Labels: candidates (plan for the base world, a plan per hypothesis, a plan for
the union of threats, and a multi-hypothesis search refinement) are scored
across all hypotheses with probability weights; the best by 0.5*expected +
0.5*worst-material wins. The rejected side of a DPO pair bets on the most
likely hypothesis only.
"""

from typing import Any

import numpy as np

from pivot.baselines import _eta, eta_staged
from pivot.hypotheses import decide_relevance, initial_set, score_plans, update
from pivot.nlp import Gazetteer, extract
from pivot.scenarios import Family
from pivot.scenarios.provider import get_scenario
from pivot.schemas.strategy import PlanProposal, proposal_json_schema
from pivot.search import search_refine
from pivot.tasks.common import SYSTEMS
from pivot.validation import validate_proposal
from pivot.view import count_tokens, render_plan, render_world

SEV = {"low": ["small", "minor", "just started"], "mid": ["spreading", "growing"], "high": ["big", "large", "major", "out of control"]}


def make_report(world, rng: np.random.Generator) -> tuple[str, str] | None:
    """An ambiguous hazard report: a partial place name shared by several zones."""
    bases: dict[str, list] = {}
    for z in world.zones:
        bases.setdefault(z.name.split()[0], []).append(z)
    shared = [z for zs in bases.values() if len(zs) > 1 for z in zs if z.hazard_severity == 0]
    if not shared:
        return None
    z = shared[int(rng.integers(0, len(shared)))]
    bin_ = str(rng.choice(list(SEV)))
    word = str(rng.choice(SEV[bin_]))
    hedge = str(rng.choice(["", "", "maybe ", "I think "]))
    return f"{hedge}fire at {z.name.split()[0]}, looks {word}", z.zone_id


def _union_world(hset):
    base = hset.hypotheses[0].world
    sev = {z.zone_id: z.hazard_severity for z in base.zones}
    for h in hset.material():
        for z in h.world.zones:
            sev[z.zone_id] = max(sev[z.zone_id], z.hazard_severity)
    return base.model_copy(update={"zones": tuple(z.model_copy(update={"hazard_severity": sev[z.zone_id]}) for z in base.zones)})


def build(cfg: dict[str, Any], split: str, seed: int, families: tuple[Family, ...], counter=None) -> dict[str, Any] | None:
    fam0 = families[seed % len(families)]
    family = str(getattr(fam0, "value", fam0))
    sc = get_scenario(family, cfg["seed"] * 1_000_000 + seed)
    world, params = sc.world, sc.params
    rng = np.random.default_rng([cfg["seed"], seed, 29])
    made = make_report(world, rng)
    if made is None:
        return None
    text, _gold = made
    gaz = Gazetteer.from_world(world)
    claims = extract(text, gaz, "h")
    hset = update(initial_set(world), claims[0], k=4)
    if len(hset.material()) < 2:
        return None

    # candidates
    cands: list[PlanProposal] = []
    for w in [world, _union_world(hset), *[h.world for h in hset.material()]]:
        p = eta_staged(w, params)
        if p is not None and validate_proposal(p, world).ok and p not in cands:
            cands.append(p)
    if not cands:
        return None
    plans = {f"c{i}": p for i, p in enumerate(cands)}
    scored = score_plans(hset, plans, params, n_runs=3, base_seed=seed)
    start = plans[scored[0].plan_id]
    refined = search_refine(world, params, start, seed=seed, iters=cfg["hedge_search_iters"], scorer=lambda p: score_plans(hset, {"x": p}, params, n_runs=2, base_seed=seed + 10_000)[0].robust)
    if validate_proposal(refined, world).ok:
        plans["refined"] = refined
        scored = score_plans(hset, plans, params, n_runs=3, base_seed=seed)
    best_id = scored[0].plan_id
    best = plans[best_id]

    relevant, common = decide_relevance(hset, params)
    hyp_lines = ["HYPOTHESES id probability facts"] + [f"{h.hypothesis_id} {h.probability:.2f} {h.label}" for h in hset.top()]
    common_line = "COMMON " + (", ".join(f"{z}->{s}" for z, s in sorted(common)) if common else "none")
    user = "\n".join([render_world(world, _eta(world, params)), f"REPORT {text}", *hyp_lines, common_line])
    messages = [{"role": "system", "content": SYSTEMS["hedge"]}, {"role": "user", "content": user}]
    target = render_plan(best)
    tokens = count_tokens(messages, target, counter)

    # rejected: bet on the single most likely hypothesis
    top_world = hset.dominant().world
    bet = eta_staged(top_world, params)
    rejected = None
    if bet is not None and validate_proposal(bet, world).ok:
        bet_score = next(s for s in score_plans(hset, {"bet": bet}, params, n_runs=3, base_seed=seed))
        if scored[0].robust - bet_score.robust >= 0.02:
            rejected = render_plan(bet)
    return {
        "task": "hedge", "split": split, "scenario_id": sc.scenario_id, "family": family, "tokens": tokens,
        "messages": [*messages, {"role": "assistant", "content": target}],
        "json_schema": proposal_json_schema(world),
        "dpo": ({"prompt": messages, "chosen": [{"role": "assistant", "content": target}], "rejected": [{"role": "assistant", "content": rejected}]} if rejected else None),
        "rl": {"task": "hedge", "family": family, "seed": cfg["seed"] * 1_000_000 + seed, "report": text, "prompt": messages},
        "meta": {"n_hypotheses": len(hset.hypotheses), "relevant": relevant, "best": best_id, "robust": scored[0].robust, "top_p": hset.dominant().probability},
    }

