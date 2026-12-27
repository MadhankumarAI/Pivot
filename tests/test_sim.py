import numpy as np
import pytest

from pivot.baselines import alert_only, baseline_candidates, eta_staged, nearest_shelter_all_now
from pivot.scenarios import Family, generate_scenario
from pivot.schemas.strategy import PlanProposal
from pivot.search import search_refine
from pivot.sim import SimParams, SimVariant, evaluate, evaluate_robust, simulate
from pivot.validation import validate_proposal
from pivot.view import build_messages, estimate_tokens, render_plan

FAMILIES = list(Family)


@pytest.mark.parametrize("family", FAMILIES)
def test_generator_is_deterministic_and_valid(family):
    a, b = generate_scenario(family, 11), generate_scenario(family, 11)
    assert a.world.content_hash == b.world.content_hash
    assert generate_scenario(family, 12).world.content_hash != a.world.content_hash
    assert any(z.hazard_severity > 0 for z in a.world.zones)
    assert any(s.status.value == "open" for s in a.world.shelters)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_people_are_conserved(family, seed):
    sc = generate_scenario(family, seed)
    for plan in baseline_candidates(sc.world, np.random.default_rng(seed), params=sc.params):
        o = simulate(sc.world, plan, sc.params, seed)
        assert o.protected + o.casualties + o.stranded == pytest.approx(o.total_population, rel=1e-6)
        assert min(o.protected, o.casualties, o.stranded, o.sheltered) >= -1e-9


def test_same_inputs_same_outcome_and_different_seed_differs():
    sc = generate_scenario(Family.GRID_TOWN, 3)
    plan = eta_staged(sc.world, sc.params)
    a, b = simulate(sc.world, plan, sc.params, 5), simulate(sc.world, plan, sc.params, 5)
    assert a == b
    assert simulate(sc.world, plan, sc.params, 6) != a


def test_baseline_plans_pass_validation():
    for family in FAMILIES:
        sc = generate_scenario(family, 4)
        for plan in baseline_candidates(sc.world, np.random.default_rng(4), params=sc.params):
            assert validate_proposal(plan, sc.world).ok


def test_acting_beats_doing_nothing_on_average():
    """Negative control: across scenarios, a sensible plan must reduce casualties versus alert-only."""
    better = total = 0
    for family in FAMILIES:
        for seed in range(10):
            sc = generate_scenario(family, seed)
            a = evaluate_robust(sc.world, alert_only(sc.world, sc.params), plan_id="a", params=sc.params, n_runs=4, base_seed=seed)
            s = evaluate_robust(sc.world, nearest_shelter_all_now(sc.world, sc.params), plan_id="s", params=sc.params, n_runs=4, base_seed=seed)
            total += 1
            better += s.mean_casualties <= a.mean_casualties + 1e-9
    assert better / total >= 0.85


def test_faster_fire_never_helps_the_same_plan():
    """Metamorphic: a higher spread multiplier cannot reduce casualties for a fixed plan (same seed)."""
    sc = generate_scenario(Family.WUI_SPRAWL, 2)
    plan = nearest_shelter_all_now(sc.world, sc.params)
    slow = simulate(sc.world, plan, sc.params.model_copy(update={"spread_multiplier": 0.6, "spread_noise_sigma": 0.0}), 1)
    fast = simulate(sc.world, plan, sc.params.model_copy(update={"spread_multiplier": 1.6, "spread_noise_sigma": 0.0}), 1)
    assert fast.casualties >= slow.casualties - 1e-6


def test_zero_resource_plan_cannot_exceed_resource_free_cost():
    sc = generate_scenario(Family.GRID_TOWN, 1)
    o = simulate(sc.world, nearest_shelter_all_now(sc.world, sc.params), sc.params, 0)
    assert o.resource_cost == 0.0


def test_evaluation_result_is_well_formed():
    sc = generate_scenario(Family.VALLEY, 5)
    r = evaluate(sc.world, eta_staged(sc.world, sc.params), plan_id="p1", params=sc.params, seed=3)
    assert r.world_state_hash == sc.world.content_hash and r.metrics.casualties >= 0
    rb = evaluate_robust(sc.world, eta_staged(sc.world, sc.params), plan_id="p1", params=sc.params, n_runs=5)
    assert rb.worst_score <= rb.mean_score + 1e-12 and rb.cvar10_score <= rb.mean_score + 1e-12


def test_variant_b_is_a_different_model():
    sc = generate_scenario(Family.GRID_TOWN, 3)
    plan = eta_staged(sc.world, sc.params)
    a = simulate(sc.world, plan, sc.params.model_copy(update={"variant": SimVariant.A}), 1)
    b = simulate(sc.world, plan, sc.params.model_copy(update={"variant": SimVariant.B}), 1)
    assert a.fire_eta_min != b.fire_eta_min


def test_search_never_returns_an_invalid_or_worse_plan():
    sc = generate_scenario(Family.GRID_TOWN, 3)
    base = nearest_shelter_all_now(sc.world, sc.params)
    refined = search_refine(sc.world, sc.params, base, seed=3, iters=12)
    assert validate_proposal(refined, sc.world).ok
    s0 = evaluate_robust(sc.world, base, plan_id="b", params=sc.params, n_runs=4, base_seed=10_003).robust_score
    s1 = evaluate_robust(sc.world, refined, plan_id="r", params=sc.params, n_runs=4, base_seed=10_003).robust_score
    assert s1 >= s0 - 1e-9


def test_view_is_compact_and_plan_json_round_trips():
    sc = generate_scenario(Family.WUI_SPRAWL, 7)
    plan = eta_staged(sc.world, sc.params)
    msgs = build_messages(sc.world, {})
    assert estimate_tokens(msgs[1]["content"]) < 3000
    assert PlanProposal.model_validate_json(render_plan(plan)) == plan
    assert list(__import__("json").loads(render_plan(plan)))[0] == "rationale"
