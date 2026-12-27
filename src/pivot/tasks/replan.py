"""Task: replan from a delta (the context loop).

Input  = original situation + plan in force + CHANGES since.
Output = ReplanResponse: keep, or revise with a new plan valid on the *current* world.

Labels from the simulator: keep only if the old plan is still valid and within a
margin of the best new plan; otherwise revise with the best plan on the changed
world. The rejected side of a DPO pair is the stale choice ("keep" when it is
now worse, or a lower-scoring revision).
"""

import json
from typing import Any

import numpy as np

from pivot.baselines import _eta
from pivot.scenarios import Family
from pivot.scenarios.provider import get_scenario
from pivot.schemas.quality import IssueCode
from pivot.schemas.strategy import PlanProposal, ReplanResponse, proposal_json_schema
from pivot.tasks.common import SYSTEMS, rank_candidates
from pivot.tasks.perturb import apply_all, render_changes, sample_payloads
from pivot.validation import validate_proposal
from pivot.view import count_tokens, render_plan, render_world

KEEP_MARGIN = 0.01
_REASON = {
    IssueCode.ROUTE_BLOCKED: "a route in the plan is now blocked",
    IssueCode.SHELTER_UNAVAILABLE: "a shelter the plan relies on is no longer usable",
    IssueCode.SHELTER_CAPACITY_EXCEEDED: "a shelter no longer has room for the assigned zones",
    IssueCode.ASSUMPTION_VIOLATED: "an assumption of the plan no longer holds",
}


def _resp(decision: str, reason: str, plan: PlanProposal | None) -> str:
    return json.dumps(ReplanResponse(reason=reason[:300], decision=decision, plan=plan).model_dump(mode="json"), separators=(",", ":"))


def build(cfg: dict[str, Any], split: str, seed: int, families: tuple[Family, ...], counter=None) -> dict[str, Any] | None:
    fam0 = families[seed % len(families)]
    family = str(getattr(fam0, "value", fam0))
    sc = get_scenario(family, cfg["seed"] * 1_000_000 + seed)
    world0, params = sc.world, sc.params
    rng = np.random.default_rng([cfg["seed"], seed, 23])

    r0 = rank_candidates(world0, params, seed, n_random=cfg["n_random"], search_iters=cfg["search_iters"], n_runs=cfg["n_runs"])
    if not r0:
        return None
    prev = r0[0]["plan"]
    payloads = sample_payloads(world0, prev, rng)
    world1, changes = apply_all(world0, payloads)
    if not changes:
        return None

    stale_report = validate_proposal(prev, world1)
    r1 = rank_candidates(world1, params, seed + 1, n_random=cfg["n_random"], search_iters=cfg["search_iters"], n_runs=cfg["n_runs"], extras=(prev,))
    if not r1:
        return None
    best = r1[0]
    prev_row = next((c for c in r1 if c["plan"] == prev), None)  # the old plan scored on the new world, if still valid
    keep = stale_report.ok and prev_row is not None and prev_row["robust"] >= best["robust"] - KEEP_MARGIN

    if keep:
        target = _resp("keep", "the changes do not break the plan or make a better one available", None)
    else:
        why = next((_REASON[i.code] for i in stale_report.errors() if i.code in _REASON), None) or "the changes make a better plan available"
        target = _resp("revise", why, best["plan"])

    eta0 = _eta(world0, params)
    user = "\n".join([render_world(world0, eta0), "PLAN IN FORCE", render_plan(prev), render_changes(world0, world1, changes, params)])
    messages = [{"role": "system", "content": SYSTEMS["replan"]}, {"role": "user", "content": user}]
    tokens = count_tokens(messages, target, counter)

    rejected = None
    if keep:
        worse = [c for c in r1 if c["robust"] <= best["robust"] - 0.02]
        if worse:
            rejected = _resp("revise", "the changes make a better plan available", worse[-1]["plan"])
    else:
        if prev_row is None or not stale_report.ok or prev_row["robust"] < best["robust"] - 0.02:
            rejected = _resp("keep", "the changes do not break the plan or make a better one available", None)  # the stale choice
        elif len(r1) > 1:
            rejected = _resp("revise", "the changes make a better plan available", r1[-1]["plan"])

    return {
        "task": "replan", "split": split, "scenario_id": sc.scenario_id, "family": family, "tokens": tokens,
        "messages": [*messages, {"role": "assistant", "content": target}],
        "json_schema": proposal_json_schema(world1, model=ReplanResponse),
        "dpo": ({"prompt": messages, "chosen": [{"role": "assistant", "content": target}], "rejected": [{"role": "assistant", "content": rejected}]} if rejected else None),
        "rl": {"task": "replan", "family": family, "seed": cfg["seed"] * 1_000_000 + seed, "payloads": [p.model_dump(mode="json") for p in payloads], "previous_plan": render_plan(prev), "prompt": messages},
        "meta": {"decision": "keep" if keep else "revise", "best_robust": best["robust"], "old_plan_valid": stale_report.ok, "changes": len(changes)},
    }
