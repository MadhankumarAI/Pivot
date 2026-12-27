"""Hypotheses: keep several explanations alive while evidence is unclear, collapse them as it sharpens.

A HypothesisSet is a weighted list of world variants ("fire is in Z07, high" /
"fire is in Z03, high" / "report was noise"). Each new claim reweights them:
evidence that matches an existing hypothesis raises it, evidence that fits none
spawns variants, and a report may always be noise. Hypotheses are pruned below
a floor, merged when identical, and the set is capped at K by compute budget.

Plans are *generated once* and then *scored against every hypothesis*: the
expensive part (generation) is not multiplied by K, only the cheap simulator
scoring is. Actions that are in the best plan for every material hypothesis
are "no-regret" and can be started now.
"""

import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from pydantic import Field

from pivot.baselines import eta_staged
from pivot.schemas.claims import ClaimType, ExtractedClaim
from pivot.schemas.common import EntityKind, PivotModel
from pivot.schemas.events import FacilityStatus, RoadStatus
from pivot.schemas.strategy import EvacuateZone, PlanProposal
from pivot.schemas.world import WorldState
from pivot.sim import SimParams, evaluate_robust

FIRE_BINS = {"low": 0.25, "mid": 0.5, "high": 0.8}
MATERIAL_P = 0.10


class Hypothesis(PivotModel):
    hypothesis_id: str
    probability: float = Field(ge=0.0, le=1.0)
    facts: tuple[str, ...] = ()  # e.g. "fire:Z07:high", "road:R04:blocked"
    label: str
    world: WorldState


class HypothesisSet(PivotModel):
    hypotheses: tuple[Hypothesis, ...]
    dropped_mass: float = 0.0  # probability removed by pruning/capping (tracked, not hidden)

    def top(self, n: int | None = None) -> tuple[Hypothesis, ...]:
        s = sorted(self.hypotheses, key=lambda h: -h.probability)
        return tuple(s if n is None else s[:n])

    def entropy(self) -> float:
        return -sum(h.probability * math.log(h.probability) for h in self.hypotheses if h.probability > 0)

    def dominant(self) -> Hypothesis:
        return self.top(1)[0]

    def is_resolved(self, threshold: float = 0.85) -> bool:
        return self.dominant().probability >= threshold

    def material(self, p: float = MATERIAL_P) -> tuple[Hypothesis, ...]:
        return tuple(h for h in self.top() if h.probability >= p)


def initial_set(world: WorldState) -> HypothesisSet:
    return HypothesisSet(hypotheses=(Hypothesis(hypothesis_id="H0", probability=1.0, facts=(), label="as reported by world state", world=world),))


# ------------------------------------------------------------------ facts and worlds


def _fact_key(kind: str, entity: str, value: str) -> str:
    return f"{kind}:{entity}:{value}"


def _apply_fact(world: WorldState, key: str) -> WorldState:
    kind, entity, value = key.split(":")
    if kind == "fire":
        zones = tuple(z.model_copy(update={"hazard_severity": max(z.hazard_severity, FIRE_BINS[value])}) if z.zone_id == entity else z for z in world.zones)
        return world.model_copy(update={"zones": zones})
    if kind == "road":
        roads = tuple(r.model_copy(update={"status": RoadStatus(value)}) if r.road_id == entity else r for r in world.roads)
        return world.model_copy(update={"roads": roads})
    shelters = tuple(s.model_copy(update={"status": FacilityStatus(value)}) if s.shelter_id == entity else s for s in world.shelters)
    return world.model_copy(update={"shelters": shelters})


def readings(world: WorldState, claim: ExtractedClaim) -> list[tuple[str, float]]:
    """What the claim could mean, as (fact key, probability). Leftover probability = unknown."""
    if claim.negated and claim.claim_type is ClaimType.HAZARD:
        return []  # all-clear claims go through the gate's confirmation, not belief expansion
    out: list[tuple[str, float]] = []
    if claim.claim_type is ClaimType.HAZARD:
        s = claim.severity if claim.severity is not None else 0.5
        sig = max(claim.severity_sigma, 0.1)
        w = {b: math.exp(-((v - s) ** 2) / (2 * sig**2)) for b, v in FIRE_BINS.items()}
        tot = sum(w.values())
        for c in claim.location_candidates:
            zone = c.entity_id if c.entity_kind is EntityKind.ZONE else getattr(world.get_entity(c.entity_kind, c.entity_id), "zone_id", None)
            if zone:
                out += [(_fact_key("fire", zone, b), c.probability * w[b] / tot) for b in FIRE_BINS]
    elif claim.claim_type is ClaimType.ROAD_STATUS and claim.road_status is not None:
        out = [(_fact_key("road", c.entity_id, claim.road_status.value), c.probability) for c in claim.location_candidates if c.entity_kind is EntityKind.ROAD]
    elif claim.claim_type is ClaimType.SHELTER_STATUS and claim.facility_status is not None:
        out = [(_fact_key("shelter", c.entity_id, claim.facility_status.value), c.probability) for c in claim.location_candidates if c.entity_kind is EntityKind.SHELTER]
    return out


def _label(facts: tuple[str, ...]) -> str:
    return "no new events" if not facts else "; ".join(facts)


def update(hset: HypothesisSet, claim: ExtractedClaim, *, k: int = 8, floor: float = 0.02, novelty: float = 0.35, mismatch: float = 0.05) -> HypothesisSet:
    """Bayesian-style reweighting with one new claim."""
    rs = readings(hset.hypotheses[0].world, claim)
    if not rs:
        return hset
    rel = min(0.98, max(0.05, claim.extraction_confidence))
    pool: dict[tuple[str, ...], tuple[float, WorldState]] = {}

    def add(facts: tuple[str, ...], w: float, world: WorldState) -> None:
        key = tuple(sorted(facts))
        cur = pool.get(key)
        pool[key] = (w + (cur[0] if cur else 0.0), cur[1] if cur else world)

    for h in hset.hypotheses:
        add(h.facts, h.probability * (1.0 - rel), h.world)  # the report is noise / irrelevant
        for fact, pj in rs:
            kind, entity, value = fact.split(":")
            same_entity = [f for f in h.facts if f.startswith(f"{kind}:{entity}:")]
            if fact in h.facts:
                add(h.facts, h.probability * rel * pj, h.world)  # explained by an existing fact
            elif same_entity and kind != "fire":
                add(h.facts, h.probability * rel * pj * mismatch, h.world)  # contradicts what this hypothesis holds
            else:
                has_kind = any(f.startswith(f"{kind}:") for f in h.facts)
                add((*h.facts, fact), h.probability * rel * pj * (novelty if has_kind else 1.0), _apply_fact(h.world, fact))

    total = sum(w for w, _ in pool.values()) or 1.0
    ranked = sorted(((w / total, facts, world) for facts, (w, world) in pool.items()), key=lambda t: -t[0])
    kept = [r for r in ranked if r[0] >= floor][:k] or ranked[:1]
    dropped = 1.0 - sum(p for p, _, _ in kept)
    norm = sum(p for p, _, _ in kept)
    hyps = tuple(Hypothesis(hypothesis_id=f"H{i}", probability=round(p / norm, 6), facts=facts, label=_label(facts), world=world) for i, (p, facts, world) in enumerate(kept))
    return HypothesisSet(hypotheses=hyps, dropped_mass=round(hset.dropped_mass + dropped * (1 - hset.dropped_mass), 6))


def temper(hset: HypothesisSet, minutes: float, tau_min: float = 30.0) -> HypothesisSet:
    """Evidence goes stale: flatten the distribution as time passes without new information."""
    expo = 1.0 / (1.0 + max(0.0, minutes) / tau_min)
    raw = [h.probability**expo for h in hset.hypotheses]
    tot = sum(raw)
    return hset.model_copy(update={"hypotheses": tuple(h.model_copy(update={"probability": round(r / tot, 6)}) for h, r in zip(hset.hypotheses, raw))})


# ---------------------------------------------------------------------- scoring


class HypothesisScore(PivotModel):
    plan_id: str
    expected: float
    worst_material: float
    robust: float = Field(description="0.5 * expected + 0.5 * worst over material hypotheses")
    per_hypothesis: dict[str, float]


def _task(args: tuple) -> float:
    world, plan, params, n_runs, seed = args
    return evaluate_robust(world, plan, plan_id="h", params=params, n_runs=n_runs, base_seed=seed).robust_score


def score_plans(
    hset: HypothesisSet,
    plans: dict[str, PlanProposal],
    params: SimParams,
    *,
    n_runs: int = 4,
    base_seed: int = 0,
    workers: int = 1,
    material: float = MATERIAL_P,
) -> list[HypothesisScore]:
    """Score every plan against every hypothesis, best first. CPU work; parallel when workers > 1."""
    hyps = hset.hypotheses
    tasks = [(h.world, plans[pid], params, n_runs, base_seed) for pid in plans for h in hyps]
    if workers > 1 and len(tasks) >= 24:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            vals = list(ex.map(_task, tasks, chunksize=max(1, len(tasks) // (workers * 4))))
    else:
        vals = [_task(t) for t in tasks]
    out = []
    for i, pid in enumerate(plans):
        row = vals[i * len(hyps) : (i + 1) * len(hyps)]
        per = {h.hypothesis_id: v for h, v in zip(hyps, row)}
        expected = sum(h.probability * v for h, v in zip(hyps, row))
        mat = [v for h, v in zip(hyps, row) if h.probability >= material] or row
        worst = min(mat)
        out.append(HypothesisScore(plan_id=pid, expected=expected, worst_material=worst, robust=0.5 * expected + 0.5 * worst, per_hypothesis=per))
    return sorted(out, key=lambda s: -s.robust)


def probe_sec_per_sim(world: WorldState, plan: PlanProposal, params: SimParams, n: int = 3) -> float:
    t = time.perf_counter()
    evaluate_robust(world, plan, plan_id="probe", params=params, n_runs=n, base_seed=0)
    return (time.perf_counter() - t) / n


def choose_k(budget_s: float, n_candidates: int, n_runs: int, sec_per_sim: float, *, workers: int = 1, k_cap: int = 10, k_min: int = 1) -> int:
    """How many hypotheses fit the time budget: K = budget / (time to score all candidates on one hypothesis)."""
    per_hyp = max(1e-9, n_candidates * n_runs * sec_per_sim / max(1, workers))
    return int(min(k_cap, max(k_min, budget_s // per_hyp)))


# ------------------------------------------------------- decision relevance / no-regret


def _signature(plan: PlanProposal) -> frozenset[tuple[str, str]]:
    return frozenset((a.zone_id, a.shelter_id) for a in plan.actions if isinstance(a, EvacuateZone))


def decide_relevance(hset: HypothesisSet, params: SimParams) -> tuple[bool, frozenset[tuple[str, str]]]:
    """Would the planner act differently under the material hypotheses?

    Uses the ETA-staged heuristic as a cheap stand-in for the planner. Returns
    (relevant, no-regret evacuations: those every material hypothesis agrees on).
    """
    sigs = []
    for h in hset.material():
        p = eta_staged(h.world, params)
        sigs.append(_signature(p) if p else frozenset())
    if not sigs:
        return False, frozenset()
    return len(set(sigs)) > 1, frozenset.intersection(*sigs)
