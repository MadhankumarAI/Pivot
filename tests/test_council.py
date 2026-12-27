import json

import pytest

from pivot.airlift import HELI_MAX_WIND_MS, HELI_SEATS, airlift_waves
from pivot.baselines import alert_only, eta_staged
from pivot.council import block_roads, check, convene, cut_off_zones
from pivot.scenarios import Family, generate_scenario
from pivot.schemas.quality import IssueCode
from pivot.schemas.strategy import EvacuateZone, PlanProposal, ReplanResponse, proposal_json_schema
from pivot.sim import SimVariant, simulate
from pivot.validation import validate_proposal

ITERS = 25


@pytest.fixture(scope="module")
def cut_off():  # threatened zones here have no open road to any shelter
    return generate_scenario(Family.VALLEY, 200011)


@pytest.fixture(scope="module")
def town():
    return generate_scenario(Family.GRID_TOWN, 200031)


def heli(world):
    return next(r for r in world.resources if r.resource_type.value == "helicopter")


def lift(world, zone, shelter, **kw):
    a = {"type": "airlift_zone", "action_id": "H1", "start_min": 0, "zone_id": zone, "shelter_id": shelter, "resource_id": heli(world).resource_id, "quantity": 1, **kw}
    return PlanProposal.model_validate({"rationale": "x", "strategy_name": "x", "actions": [a]})


def codes(plan, world):
    return {i.code for i in validate_proposal(plan, world).errors()}


def far_shelter(world, zone):
    return next(s.shelter_id for s in world.shelters if s.zone_id != zone and s.status.value == "open")


# ---------------------------------------------------------------- airlift


def test_airlift_is_hidden_from_the_models_schema_unless_asked(town):
    for m in (None, ReplanResponse):
        assert "irlift" not in json.dumps(proposal_json_schema(town.world, model=m))
    assert "airlift_zone" in json.dumps(proposal_json_schema(town.world, airlift=True))


@pytest.mark.parametrize("variant", list(SimVariant))
def test_airlift_saves_people_roads_cannot_reach_and_conserves_everyone(cut_off, variant):
    w, p = cut_off.world, cut_off.params.model_copy(update={"variant": variant})
    zone = cut_off_zones(w, p)[0]
    plan = lift(w, zone, far_shelter(w, zone))
    assert validate_proposal(plan, w).ok
    log, trace = [], []
    o = simulate(w, plan, p, 3, trace=trace, airlift_log=log)
    base = simulate(w, alert_only(w, p), p, 3)
    assert log and all(0 < x["people"] <= HELI_SEATS for x in log)
    assert all(x["t0"] < base.fire_eta_min[zone] or base.fire_eta_min[zone] < 0 for x in log)
    assert log[0]["vulnerable"] == log[0]["people"]  # most vulnerable board first
    assert o.casualties < base.casualties
    assert o.protected + o.casualties + o.stranded == pytest.approx(o.total_population)
    for row in trace:
        assert row["casualties"] + row["safe"] + row["moving"] + row["stranded"] + row["home"] == pytest.approx(o.total_population)


def test_zone_can_leave_by_road_and_air_without_counting_anyone_twice(town):
    w, p = town.world, town.params
    road = eta_staged(w, p, deploy=False)
    e = next(a for a in road.actions if isinstance(a, EvacuateZone))
    air = lift(w, e.zone_id, e.shelter_id).actions[0]
    both = road.model_copy(update={"actions": (*road.actions, air)})
    assert validate_proposal(both, w).ok
    o = simulate(w, both, p, 5)
    assert o.protected + o.casualties + o.stranded == pytest.approx(o.total_population)


def test_validator_rejects_impossible_airlifts(town):
    w = town.world
    z = w.zones[0].zone_id
    s = far_shelter(w, z)
    crew = next(r for r in w.resources if r.resource_type.value == "fire_crew").resource_id
    assert IssueCode.UNKNOWN_ENTITY in codes(lift(w, "Z99", s), w)
    assert IssueCode.CONFLICTING_ACTIONS in codes(lift(w, z, s, resource_id=crew), w)
    assert IssueCode.RESOURCE_OVERBOOKED in codes(lift(w, z, s, quantity=99), w)
    own = next(x for x in w.shelters)
    assert IssueCode.CONFLICTING_ACTIONS in codes(lift(w, own.zone_id, own.shelter_id), w)
    one = lift(w, z, s, quantity=heli(w).quantity)
    drop = {"type": "deploy_resource", "action_id": "D1", "start_min": 0, "resource_id": heli(w).resource_id, "quantity": 1, "target_zone_id": z}
    busy = PlanProposal.model_validate({**one.model_dump(mode="json"), "actions": [*one.model_dump(mode="json")["actions"], drop]})
    assert IssueCode.RESOURCE_OVERBOOKED in codes(busy, w)
    full = w.model_copy(update={"shelters": tuple(x.model_copy(update={"occupancy": x.capacity}) for x in w.shelters)})
    assert IssueCode.SHELTER_CAPACITY_EXCEEDED in codes(lift(w, z, s), full)


def test_helicopters_are_grounded_in_extreme_wind(town):
    z = town.world.zones[0].zone_id
    a = lift(town.world, z, far_shelter(town.world, z)).actions[0]
    storm = town.world.model_copy(update={"weather": town.world.weather.model_copy(update={"wind_speed_ms": HELI_MAX_WIND_MS + 1})})
    assert airlift_waves(town.world, a, 480) and not airlift_waves(storm, a, 480)


# ---------------------------------------------------------------- council


def test_observers_do_not_change_the_outcome(town):
    plan = eta_staged(town.world, town.params)
    assert simulate(town.world, plan, town.params, 9) == simulate(town.world, plan, town.params, 9, trace=[], airlift_log=[], road_log=[], arrival_cache={})


def test_council_is_deterministic_valid_and_never_worse_than_the_model(town):
    model = alert_only(town.world, town.params)
    a = convene(town.world, town.params, model, seed=1, iters=ITERS)
    b = convene(town.world, town.params, model, seed=1, iters=ITERS)
    assert a.winner.plan == b.winner.plan and a.reasons == b.reasons and a.sims_run == b.sims_run
    assert validate_proposal(a.winner.plan, town.world).ok
    m = next(c for c in a.candidates if c.id == "model")
    assert a.winner.selection_casualties < m.selection_casualties
    assert sum(c is a.winner for c in a.candidates) == 1
    assert set(m.casualties) == {"A", "B", "C"}
    assert a.plans_tested == len(a.explored)


def test_cut_off_people_are_reported_and_helped(cut_off):
    r = convene(cut_off.world, cut_off.params, alert_only(cut_off.world, cut_off.params), seed=1, iters=60)
    assert r.cut_off_zones
    assert any(a.type in ("airlift_zone", "deploy_resource") for a in r.winner.plan.actions)


def test_blocking_a_road_rejects_plans_that_use_it_and_the_council_reroutes(town):
    first = convene(town.world, town.params, None, seed=1, iters=ITERS)
    road = next(a for a in first.winner.plan.actions if isinstance(a, EvacuateZone)).route_road_ids[0]
    w = block_roads(town.world, [road])
    # a road rule must not talk its way past a road blocked by hand
    sneaky = first.winner.plan.model_dump(mode="json")
    sneaky["actions"] = [a for a in sneaky["actions"] if a.get("road_id") != road] + [{"type": "set_road_rule", "action_id": "RX", "start_min": 0, "road_id": road, "rule": "evacuation_only"}]
    sneaky = PlanProposal.model_validate(sneaky)
    assert IssueCode.ROUTE_BLOCKED in {i.code for i in check(sneaky, w, (road,))}
    again = convene(w, town.params, sneaky, seed=1, blocked=(road,), iters=ITERS)
    assert not next(c for c in again.candidates if c.id == "model").ok
    assert all(road not in a.route_road_ids for c in again.candidates if c.ok for a in c.plan.actions if isinstance(a, EvacuateZone))
    assert "blocked" in again.reasons[0]
    with pytest.raises(ValueError):
        block_roads(town.world, ["NOPE"])


def test_council_endpoint_contract():
    from fastapi import HTTPException

    from pivot.api.council import CouncilReq, council
    from pivot.api.server import PlanReq, app, simulate_plan

    assert "/api/council" in app.openapi()["paths"]
    req = {"family": "valley", "seed": 200011}
    d = json.loads(json.dumps(council(CouncilReq(**req)), allow_nan=False))
    assert {"seconds", "sims_run", "plans_tested", "winner_id", "model_source", "candidates", "explored", "reasons", "sims", "cut_off_zones"} <= set(d)
    assert len(d["explored"]) <= 160 and d["sims"]["winner"]["trace"][-1]["t"] == d["sims"]["winner"]["horizon_min"]
    won = next(x for x in d["candidates"] if x["status"] == "winner")
    assert won["id"] == d["winner_id"]
    for v in "ABC":  # the numbers beside the map are the numbers the decision used
        assert d["sims"]["winner"]["scores"][v]["casualties"] == pytest.approx(won["casualties"][v], abs=0.11)
    assert council(CouncilReq(**req))["repeat"] is True
    with pytest.raises(HTTPException) as e:
        council(CouncilReq(**req, blocked=["NOPE"]))
    assert e.value.status_code == 422
    s = simulate_plan(PlanReq(**req, plan=won["plan"]))
    assert {"scores", "single_run", "fire_eta_min", "cohorts", "horizon_min", "trace", "airlifts"} <= set(s)


def test_road_log_respects_the_limit_and_the_people_there_are(town):
    from pivot.sim.params import DT_MIN

    plan, log = eta_staged(town.world, town.params), []
    simulate(town.world, plan, town.params, 9, road_log=log)
    assert log
    let_in: dict = {}
    left: dict = {}
    for r in log:
        assert 0 <= r["moved"] <= r["queue"] + 1e-9 and r["t"] % DT_MIN == 0
        let_in.setdefault((r["t"], r["road"]), [0.0, r["cap"]])[0] += r["moved"]
        if r["leg"] == 0:
            left[r["zone"]] = left.get(r["zone"], 0.0) + r["moved"]
    assert all(n <= cap + 1e-6 for n, cap in let_in.values())
    pops = {z.zone_id: z.population for z in town.world.zones}
    assert all(0 < n <= pops[z] + 1e-6 for z, n in left.items())
