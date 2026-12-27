from datetime import datetime, timezone

import pytest

from pivot.hypotheses import choose_k, decide_relevance, initial_set, score_plans, temper, update
from pivot.baselines import alert_only, eta_staged, nearest_shelter_all_now
from pivot.nlp import Gazetteer, GateConfig, apply_answer_to_claim, decide, extract
from pivot.scenarios import Family, generate_scenario
from pivot.schemas.claims import ClaimStatus, ClaimType
from pivot.schemas.common import EntityKind


@pytest.fixture(scope="module")
def sc():
    return generate_scenario(Family.GRID_TOWN, 3)


@pytest.fixture(scope="module")
def gaz(sc):
    return Gazetteer.from_world(sc.world)


def first(text, gaz):
    return extract(text, gaz, "c")[0]


def zone_with_unique_base(sc):
    bases = [z.name.split()[0] for z in sc.world.zones]
    return next(z for z in sc.world.zones if bases.count(z.name.split()[0]) == 1)


def zone_with_shared_base(sc):
    bases = [z.name.split()[0] for z in sc.world.zones]
    return next(z for z in sc.world.zones if bases.count(z.name.split()[0]) > 1)


def test_full_name_resolves_with_high_probability(sc, gaz):
    z = sc.world.zones[4]
    c = first(f"Fire near {z.name}, looks big.", gaz)
    assert c.claim_type is ClaimType.HAZARD and c.severity == 0.7
    assert c.location_candidates[0].entity_id == z.zone_id and c.location_candidates[0].probability > 0.7


def test_partial_name_is_ambiguous_not_guessed(sc, gaz):
    z = zone_with_shared_base(sc)
    c = first(f"fire at {z.name.split()[0]}", gaz)
    assert len(c.location_candidates) >= 2
    assert c.location_candidates[0].probability - c.location_candidates[1].probability < 0.35


def test_typos_still_resolve(sc, gaz):
    z = zone_with_unique_base(sc)
    typo = z.name.replace("a", "e", 1) if "a" in z.name else z.name[:-1]
    c = first(f"fire near {typo}", gaz)
    assert c.location_candidates and c.location_candidates[0].entity_id == z.zone_id


def test_road_shelter_chatter_and_missing_location(sc, gaz):
    r = sc.world.roads[3]
    c = first(f"{r.name} is blocked", gaz)
    assert c.claim_type is ClaimType.ROAD_STATUS and c.road_status.value == "blocked" and c.location_candidates[0].entity_id == r.road_id
    assert first("thanks, stay safe", gaz).claim_type is ClaimType.OTHER
    assert "location" in first("smoke visible and getting worse, send help", gaz).missing
    assert first(f"{sc.world.zones[1].name} shelter is full", gaz).facility_status.value == "full"


def test_hedging_and_numbers(sc, gaz):
    z = sc.world.zones[4]
    plain = first(f"Fire near {z.name}", gaz)
    hedged = first(f"I think there is a fire near {z.name}", gaz)
    assert hedged.hedged and hedged.extraction_confidence < plain.extraction_confidence
    assert first(f"fire near {z.name}, about 120 hectares", gaz).severity == 0.7


# ------------------------------------------------------------------ gate


def test_gate_accepts_clear_low_impact_hazard(sc, gaz):
    z = zone_with_unique_base(sc)
    d = decide(sc.world, first(f"Fire near {z.name}, looks big", gaz))
    assert d.status is ClaimStatus.ACCEPTED and d.payload.zone_id == z.zone_id


def test_gate_asks_when_location_is_missing_and_offers_free_text(sc, gaz):
    d = decide(sc.world, first("smoke visible and getting worse, send help", gaz))
    assert d.status is ClaimStatus.NEEDS_CLARIFICATION and d.clarification.free_text


def test_gate_never_accepts_an_ambiguous_location_when_it_matters(sc, gaz):
    z = zone_with_shared_base(sc)
    d = decide(sc.world, first(f"fire at {z.name.split()[0]}, looks big", gaz), cfg=GateConfig(relevant_share=0.0))
    assert d.status is not ClaimStatus.ACCEPTED
    assert d.status is ClaimStatus.NEEDS_CLARIFICATION and len(d.clarification.options) >= 3


def test_gate_rejects_chatter(sc, gaz):
    assert decide(sc.world, first("thanks, stay safe", gaz)).status is ClaimStatus.REJECTED


def test_all_clear_always_needs_confirmation_unless_corroborated(sc, gaz):
    z = zone_with_unique_base(sc)
    c = first(f"no fire near {z.name}, it is out", gaz)
    assert decide(sc.world, c).status is ClaimStatus.NEEDS_CLARIFICATION
    assert decide(sc.world, c, corroboration=0.9).status is not ClaimStatus.NEEDS_CLARIFICATION


def test_answer_makes_the_claim_certain(sc, gaz):
    z = zone_with_shared_base(sc)
    claim = first(f"fire at {z.name.split()[0]}, looks big", gaz)
    answered = apply_answer_to_claim(claim, "opt0", gaz)
    d = decide(sc.world, answered)
    assert d.status is ClaimStatus.ACCEPTED and d.payload.zone_id == claim.location_candidates[0].entity_id


# ------------------------------------------------------------- hypotheses


def test_belief_sharpens_with_corroboration_and_flattens_with_time(sc, gaz):
    z = zone_with_shared_base(sc)
    base = z.name.split()[0]
    h = update(initial_set(sc.world), first(f"fire at {base}, looks big", gaz), k=8)
    assert len(h.hypotheses) > 2 and abs(sum(x.probability for x in h.hypotheses) - 1.0) < 1e-3
    top_before = h.dominant().probability
    # a second, specific report for one candidate place raises that hypothesis
    target = first(f"fire at {base}, looks big", gaz).location_candidates[0]
    h2 = update(h, first(f"Fire near {target.name}, big", gaz))
    assert any(f.startswith(f"fire:{target.entity_id}") for f in h2.dominant().facts)
    assert h2.dominant().probability > top_before
    flat = temper(h2, minutes=240)
    assert flat.dominant().probability < h2.dominant().probability


def test_pruning_and_cap_are_tracked(sc, gaz):
    z = zone_with_shared_base(sc)
    h = update(initial_set(sc.world), first(f"fire at {z.name.split()[0]}, looks big", gaz), k=2)
    assert len(h.hypotheses) <= 2 and h.dropped_mass >= 0
    assert abs(sum(x.probability for x in h.hypotheses) - 1.0) < 1e-3


def test_score_plans_across_hypotheses_and_k_budget(sc, gaz):
    z = zone_with_shared_base(sc)
    h = update(initial_set(sc.world), first(f"fire at {z.name.split()[0]}, looks big", gaz), k=4)
    plans = {"alert": alert_only(sc.world, sc.params), "all": nearest_shelter_all_now(sc.world, sc.params), "staged": eta_staged(sc.world, sc.params)}
    ranked = score_plans(h, plans, sc.params, n_runs=2)
    assert {r.plan_id for r in ranked} == set(plans)
    assert all(set(r.per_hypothesis) == {x.hypothesis_id for x in h.hypotheses} for r in ranked)
    assert ranked[0].robust >= ranked[-1].robust
    assert choose_k(budget_s=1.0, n_candidates=10, n_runs=6, sec_per_sim=0.01, k_cap=10) == 1
    assert choose_k(budget_s=60.0, n_candidates=10, n_runs=6, sec_per_sim=0.01, k_cap=10) == 10
    relevant, no_regret = decide_relevance(h, sc.params)
    assert isinstance(relevant, bool) and isinstance(no_regret, frozenset)


def test_noisy_report_benchmark_safety_floor():
    """Regression guard for any extractor/gate change: these numbers must not get worse."""
    from pivot.nlp.bench import evaluate

    m = evaluate(scenarios=24, reports_per=20, seed=1)
    assert m["wrong_accept_rate"] == 0.0  # never accept the wrong place, or chatter, or an unconfirmed all-clear
    assert m["junk_reject_rate"] >= 0.95
    assert m["negation_ask_rate"] == 1.0
    assert m["claim_type_accuracy"] >= 0.95
    assert m["location_ece"] < 0.12
    assert m["ask_rate"] < 0.5
