"""Simulator reward for RL (GRPO) and for scoring model outputs offline.

Given a dataset row (task + the fields needed to rebuild the world) and a model
completion, return a float. Hard gates first, so the model cannot score by
exploiting the simulator with an invalid plan:

  unparseable / wrong schema      -1.0
  fails semantic validation       -0.5 - 0.05 * n_errors   (floored at -1.0)
  valid                           robust simulator score (about -0.3 .. 0.9)

Tasks: plan, replan, hedge (simulator), scenario (field match in [0, 1]).
`variant` selects the simulator model: train with "A", report held-out results with "B".
"""

import json
from typing import Any

from pydantic import ValidationError

from pivot.baselines import _eta
from pivot.hypotheses import initial_set, score_plans, update
from pivot.nlp import Gazetteer, extract
from pivot.scenarios.provider import get_scenario
from pivot.scenarios.spec import ScenarioSpec
from pivot.schemas.events import HazardObservation, RoadStatusUpdate, ShelterStatusUpdate, WeatherObservation
from pivot.schemas.strategy import PlanProposal, ReplanResponse
from pivot.sim import SimParams, SimVariant, evaluate_robust
from pivot.tasks.perturb import apply_all
from pivot.validation import validate_proposal

INVALID = -1.0
_PAYLOADS = {"hazard": HazardObservation, "road_status": RoadStatusUpdate, "shelter_status": ShelterStatusUpdate, "weather": WeatherObservation}


def _json(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{") :]
    return json.loads(text)


def _gate(plan: PlanProposal, world) -> float | None:
    rep = validate_proposal(plan, world)
    return None if rep.ok else max(INVALID, -0.5 - 0.05 * len(rep.errors()))


def _world(row: dict[str, Any]):
    sc = get_scenario(row["family"], row["seed"])
    return sc.world, sc.params


def evaluate_completion(row: dict[str, Any], completion: str, *, variant: str = "A", n_runs: int = 3) -> tuple[float, bool]:
    """(reward, valid). `valid` means it parsed, matched the schema and passed semantic validation."""
    task = row["task"]
    try:
        if task == "scenario":
            return _score_scenario(row, completion), True
        if task == "tools":
            return _score_tools(row, completion), True
        world, params = _world(row)
        params = params.model_copy(update={"variant": SimVariant(variant)})
        if task == "plan":
            plan = PlanProposal.model_validate(_json(completion))
            gate = _gate(plan, world)
            if gate is not None:
                return gate, False
            return evaluate_robust(world, plan, plan_id="r", params=params, n_runs=n_runs, base_seed=row["seed"]).robust_score, True
        if task == "replan":
            payloads = [_PAYLOADS[p["kind"]].model_validate(p) for p in json.loads(row["payloads_json"])]
            world1, _ = apply_all(world, payloads)
            resp = ReplanResponse.model_validate(_json(completion))
            plan = resp.plan if resp.decision == "revise" else PlanProposal.model_validate_json(row["previous_plan"])
            gate = _gate(plan, world1)
            if gate is not None:
                return gate, False
            return evaluate_robust(world1, plan, plan_id="r", params=params, n_runs=n_runs, base_seed=row["seed"] + 1).robust_score, True
        if task == "hedge":
            plan = PlanProposal.model_validate(_json(completion))
            gate = _gate(plan, world)
            if gate is not None:
                return gate, False
            claim = extract(row["report"], Gazetteer.from_world(world), "h")[0]
            hset = update(initial_set(world), claim, k=4)
            return score_plans(hset, {"p": plan}, params, n_runs=n_runs, base_seed=row["seed"])[0].robust, True
    except (ValidationError, json.JSONDecodeError, KeyError, ValueError, TypeError, AttributeError):
        return INVALID, False
    return INVALID, False


def score_completion(row: dict[str, Any], completion: str, *, variant: str = "A", n_runs: int = 3) -> float:
    return evaluate_completion(row, completion, variant=variant, n_runs=n_runs)[0]


def _score_tools(row: dict[str, Any], completion: str) -> float:
    """F1 between the tools the model called in its first turn and the oracle's minimal set.
    No calls and no oracle calls is a perfect score; a plan emitted with no calls counts as 'no calls'."""
    import re

    called = set(re.findall(r'"name"\s*:\s*"(get_\w+)"', completion))
    gold = set(row["oracle_calls"])
    if not called and not gold:
        return 1.0
    tp = len(called & gold)
    if tp == 0:
        return 0.0
    p, r = tp / len(called), tp / len(gold)
    return 2 * p * r / (p + r)


def _score_scenario(row: dict[str, Any], completion: str) -> float:
    gold = json.loads(row["gold_spec_json"])
    pred = ScenarioSpec.model_validate(_json(completion)).model_dump(mode="json")
    close = {"n_zones": 2, "wind_speed_ms": 2.0}
    hits = [abs(pred[k] - gold[k]) <= close[k] if k in close else pred[k] == gold[k] for k in gold]
    return sum(hits) / len(hits)
