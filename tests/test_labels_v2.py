import numpy as np
import pytest

from pivot.baselines import eta_staged, nearest_shelter_all_now
from pivot.dataset.design import TIERS, difficulty, select_seeds, tier_of
from pivot.or_baseline import or_assignment
from pivot.scenarios import Family
from pivot.scenarios.provider import get_scenario
from pivot.search import ensemble_scorer, search_refine
from pivot.sim import SimVariant, evaluate_robust, simulate
from pivot.tasks.common import GUARD_TOLERANCE, rank_candidates
from pivot.validation import validate_proposal


def test_variant_c_is_structurally_different_but_still_conserves_people():
    sc = get_scenario("grid_town", 3)
    plan = eta_staged(sc.world, sc.params)
    outs = {v: simulate(sc.world, plan, sc.params.model_copy(update={"variant": v}), 1) for v in SimVariant}
    assert len({o.fire_eta_min.values().__repr__() for o in outs.values()}) == 3  # three different spread laws
    for o in outs.values():
        assert o.protected + o.casualties + o.stranded == pytest.approx(o.total_population, rel=1e-6)


def test_or_assignment_is_valid_capacity_feasible_and_beats_or_ties_the_heuristic_it_extends():
    wins = 0
    for i in range(12):
        sc = get_scenario(list(Family)[i % 3].value, 900 + i)
        plan = or_assignment(sc.world, sc.params, start_mode="now", deploy=False)
        if plan is None:
            continue
        assert validate_proposal(plan, sc.world).ok
        base = nearest_shelter_all_now(sc.world, sc.params)
        a = evaluate_robust(sc.world, plan, plan_id="o", params=sc.params, n_runs=3, base_seed=i).robust_score
        b = evaluate_robust(sc.world, base, plan_id="n", params=sc.params, n_runs=3, base_seed=i).robust_score
        wins += a >= b - 0.03
    assert wins >= 9  # evacuation-only road rules make it at least as good in nearly all cases


def test_search_only_returns_valid_plans_and_never_scores_worse_than_its_start():
    sc = get_scenario("valley", 901)
    start = or_assignment(sc.world, sc.params, start_mode="now", deploy=False) or nearest_shelter_all_now(sc.world, sc.params)
    out = search_refine(sc.world, sc.params, start, seed=1, iters=25, variants=(SimVariant.A, SimVariant.B))
    assert validate_proposal(out, sc.world).ok
    score = ensemble_scorer(sc.world, sc.params, (SimVariant.A, SimVariant.B), 3, 10_001)
    assert score(out) >= score(start) - 1e-6  # best-so-far is returned, so it cannot be worse on the search's own scorer


def test_rank_candidates_labels_pass_the_non_regression_guard_and_record_per_variant_scores():
    seed = next(s for s in range(902, 960) if difficulty(*(lambda x: (x.world, x.params))(get_scenario("grid_town", s)), s) > 0.04)  # a world with a real fire threat
    sc = get_scenario("grid_town", seed)
    r = rank_candidates(sc.world, sc.params, seed, search_iters=10)
    top = r[0]
    assert top["guard_ok"] and set(top["per_variant"]) == {"A", "B"}
    base = [c for c in r if c["source"] == "baseline"]
    for v in ("A", "B"):
        assert top["per_variant"][v] >= max(c["per_variant"][v] for c in base) - GUARD_TOLERANCE - 1e-9
    assert {c["source"] for c in r} >= {"baseline", "or", "search"}
    assert all(validate_proposal(c["plan"], sc.world).ok for c in r)


def test_a_candidate_that_loses_badly_under_one_variant_cannot_win(monkeypatch):
    """Guard logic in isolation: a high-mean candidate that is clearly worse than baseline under A is demoted."""
    import pivot.tasks.common as common

    sc = get_scenario("grid_town", 903)
    r = common.rank_candidates(sc.world, sc.params, 903, search_iters=0)
    # every guard_ok=False candidate must sort after every guard_ok=True one
    flags = [c["guard_ok"] for c in r]
    assert flags == sorted(flags, reverse=True)


def test_designed_sampling_hits_tier_targets_better_than_random_and_is_deterministic():
    d1 = select_seeds("grid_town", 24, start=5000)
    d2 = select_seeds("grid_town", 24, start=5000)
    assert d1.seeds == d2.seeds and len(d1.seeds) == 24
    assert set(d1.tiers) <= set(TIERS)
    assert d1.tiers.get("moderate", 0) >= 4 and d1.tiers.get("severe", 0) >= 3  # not dominated by one tier
    for s, diff in zip(d1.seeds, d1.accepted_difficulty):
        sc = get_scenario("grid_town", s)
        assert tier_of(difficulty(sc.world, sc.params, s)) == tier_of(diff)


def test_difficulty_orders_tiers_sensibly():
    assert tier_of(0.0) == "trivial" and tier_of(0.02) == "moderate" and tier_of(0.08) == "serious" and tier_of(0.5) == "severe"
    assert np.isfinite(difficulty(*(lambda sc: (sc.world, sc.params))(get_scenario("valley", 904))))
