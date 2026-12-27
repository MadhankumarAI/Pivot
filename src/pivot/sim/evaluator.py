"""Evaluation engine: turns simulator outcomes into metrics, safety flags and a score.

Deterministic and AI-free. A plan is judged over several perturbed worlds
(`evaluate_robust`) so the score reflects robustness, not one lucky draw.
"""

import math

import numpy as np
from pydantic import Field

from pivot.schemas.common import PivotModel, utcnow
from pivot.schemas.quality import EvaluationResult, Metrics, SafetyFlag
from pivot.schemas.strategy import PlanProposal
from pivot.schemas.world import WorldState
from pivot.sim.engine import SimOutcome, simulate
from pivot.sim.params import DEFAULT_WEIGHTS, RESOURCE_UNIT_COST, SIM_VERSION, ScoreWeights, SimParams

UNSAFE_PROTECTED_FRACTION = 0.70
SIMULATOR_ID = "pivot-wildfire-zonegraph"


def _normalisers(world: WorldState) -> tuple[float, float, float]:
    road_km = sum(r.length_m for r in world.roads) / 1000.0
    infra_total = road_km + 10.0 * (len(world.shelters) + len(world.hospitals))
    res_total = sum(r.quantity * RESOURCE_UNIT_COST.get(r.resource_type.value, 1.0) for r in world.resources)
    pop = float(sum(z.population for z in world.zones))
    return max(pop, 1.0), max(infra_total, 1e-9), max(res_total, 1e-9)


def score_outcome(world: WorldState, o: SimOutcome, params: SimParams, w: ScoreWeights) -> tuple[Metrics, float, tuple[SafetyFlag, ...]]:
    pop, infra_total, res_total = _normalisers(world)
    infra_raw = o.burned_road_km + 10.0 * o.burned_facilities
    infra_norm = min(1.0, infra_raw / infra_total)
    recovery_min = 10080.0 * infra_norm + 720.0 * o.burned_zone_fraction
    rec_norm = min(1.0, recovery_min / 10800.0)

    metrics = Metrics(
        casualties=o.casualties,
        population_protected=o.protected,
        evacuation_time_min=o.evacuation_time_min,
        recovery_time_min=recovery_min,
        resource_consumption=o.resource_cost,
        infrastructure_damage=infra_raw,
        hospital_overload=o.hospital_overload,
        shelter_overload=o.shelter_overflow,
        unnecessary_evacuations=o.unnecessary_evacuations,
    )
    score = (
        w.protected * (o.protected / pop)
        - w.casualties * (o.casualties / pop)
        - w.resources * min(1.0, o.resource_cost / res_total)
        - w.infrastructure * infra_norm
        - w.recovery * rec_norm
        - w.evacuation_time * (o.evacuation_time_min / params.horizon_min)
        - w.disruption * (o.unnecessary_evacuations / pop)
    )
    flags = []
    if o.protected / pop < UNSAFE_PROTECTED_FRACTION:
        flags.append(SafetyFlag.UNSAFE)
    if o.shelter_overflow > 0.5:
        flags.append(SafetyFlag.CONSTRAINT_VIOLATION)
    if o.hospital_overload > 0.5:
        flags.append(SafetyFlag.OVERLOADED)
    return metrics, float(score), tuple(flags) or (SafetyFlag.SAFE,)


def evaluate(
    world: WorldState,
    proposal: PlanProposal,
    *,
    plan_id: str,
    params: SimParams | None = None,
    seed: int = 0,
    weights: ScoreWeights = DEFAULT_WEIGHTS,
) -> EvaluationResult:
    params = params or SimParams()
    outcome = simulate(world, proposal, params, seed)
    metrics, score, flags = score_outcome(world, outcome, params, weights)
    return EvaluationResult(
        plan_id=plan_id,
        world_state_hash=world.content_hash,
        simulator_id=SIMULATOR_ID,
        simulator_version=SIM_VERSION,
        seed=seed,
        metrics=metrics,
        safety_flags=flags,
        total_score=score,
        weights_id=weights.weights_id,
        evaluated_at=utcnow(),
    )


def perturb(params: SimParams, rng: np.random.Generator) -> SimParams:
    """Sample one plausible world: uncertain inputs jittered around the scenario's base values."""
    return params.model_copy(
        update={
            "spread_multiplier": params.spread_multiplier * float(np.exp(rng.normal(0, 0.25))),
            "wind_dir_offset_deg": params.wind_dir_offset_deg + float(rng.normal(0, 15.0)),
            "wind_speed_factor": params.wind_speed_factor * float(np.exp(rng.normal(0, 0.2))),
            "wind_shift_deg_per_hr": params.wind_shift_deg_per_hr + float(rng.normal(0, 4.0)),
            "compliance": float(np.clip(params.compliance + rng.normal(0, 0.07), 0.3, 1.0)),
            "background_traffic": float(np.clip(params.background_traffic + rng.normal(0, 0.07), 0.0, 0.7)),
            "alert_delay_min": params.alert_delay_min * float(np.exp(rng.normal(0, 0.3))),
            "no_alert_delay_min": params.no_alert_delay_min * float(np.exp(rng.normal(0, 0.3))),
        }
    )


class RobustEvaluation(PivotModel):
    plan_id: str
    n_runs: int
    mean_score: float
    worst_score: float
    cvar10_score: float
    std_score: float
    robust_score: float = Field(description="0.5 * mean + 0.5 * CVaR10: the number used for ranking")
    mean_casualties: float
    mean_protected: float
    flags: tuple[SafetyFlag, ...]
    results: tuple[EvaluationResult, ...]


def evaluate_robust(
    world: WorldState,
    proposal: PlanProposal,
    *,
    plan_id: str,
    params: SimParams | None = None,
    n_runs: int = 8,
    base_seed: int = 0,
    weights: ScoreWeights = DEFAULT_WEIGHTS,
) -> RobustEvaluation:
    params = params or SimParams()
    results = []
    for k in range(n_runs):
        rng = np.random.default_rng(base_seed * 1_000_003 + k)
        results.append(evaluate(world, proposal, plan_id=plan_id, params=perturb(params, rng), seed=base_seed * 1_000_003 + k, weights=weights))
    scores = np.array([r.total_score for r in results])
    tail = max(1, math.ceil(0.1 * len(scores)))
    cvar = float(np.sort(scores)[:tail].mean())
    mean = float(scores.mean())
    flags = tuple(dict.fromkeys(f for r in results for f in r.safety_flags if f is not SafetyFlag.SAFE)) or (SafetyFlag.SAFE,)
    return RobustEvaluation(
        plan_id=plan_id,
        n_runs=n_runs,
        mean_score=mean,
        worst_score=float(scores.min()),
        cvar10_score=cvar,
        std_score=float(scores.std()),
        robust_score=0.5 * mean + 0.5 * cvar,
        mean_casualties=float(np.mean([r.metrics.casualties for r in results])),
        mean_protected=float(np.mean([r.metrics.population_protected for r in results])),
        flags=flags,
        results=tuple(results),
    )

