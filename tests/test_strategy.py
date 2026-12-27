import json
from datetime import datetime, timezone

import jsonschema
import pytest
from pydantic import ValidationError

from pivot.schemas.common import EntityKind
from pivot.schemas.quality import IssueCode
from pivot.schemas.strategy import (
    GeneratorInfo,
    Op,
    Plan,
    PlanProposal,
    Predicate,
    proposal_json_schema,
)
from pivot.validation import validate_plan, validate_proposal


def proposal(**overrides) -> PlanProposal:
    base = {
        "rationale": "Evacuate north first via the open road.",
        "strategy_name": "North first",
        "assumptions": [{"entity_kind": "road", "entity_id": "ROAD_1", "attribute": "status", "op": "eq", "value": "open"}],
        "actions": [
            {"type": "evacuate_zone", "action_id": "A1", "start_min": 0, "zone_id": "ZONE_1", "shelter_id": "SHELTER_1", "route_road_ids": ["ROAD_1", "ROAD_2"]},
            {"type": "deploy_resource", "action_id": "A2", "start_min": 0, "resource_id": "CREW_A", "quantity": 4, "target_zone_id": "ZONE_1"},
        ],
    }
    base.update(overrides)
    return PlanProposal.model_validate(base)


def codes(report) -> set[IssueCode]:
    return {i.code for i in report.issues}


def test_valid_proposal_passes(world):
    r = validate_proposal(proposal(), world)
    assert r.ok, r.issues


def test_schema_rejects_unknown_action_type_and_extra_fields():
    with pytest.raises(ValidationError):
        proposal(actions=[{"type": "nuke_it", "action_id": "A1", "start_min": 0}])
    with pytest.raises(ValidationError):
        proposal(actions=[{"type": "open_shelter", "action_id": "A1", "start_min": 0, "shelter_id": "SHELTER_1", "extra": 1}])
    with pytest.raises(ValidationError):
        proposal(actions=[{"type": "open_shelter", "action_id": "A1", "start_min": 0, "shelter_id": "S"}, {"type": "open_shelter", "action_id": "A1", "start_min": 1, "shelter_id": "S"}])


def test_unknown_ids_are_all_reported(world):
    p = proposal(actions=[{"type": "evacuate_zone", "action_id": "A1", "start_min": 0, "zone_id": "ZONE_9", "shelter_id": "SHELTER_9", "route_road_ids": ["ROAD_9"]}])
    r = validate_proposal(p, world)
    assert not r.ok
    assert sum(i.code is IssueCode.UNKNOWN_ENTITY for i in r.issues) == 3
    assert "/actions/0/zone_id" in r.repair_feedback()


def test_resource_overbooking_and_shelter_capacity(world):
    p = proposal(
        assumptions=[],
        actions=[
            {"type": "deploy_resource", "action_id": "A1", "start_min": 0, "resource_id": "CREW_A", "quantity": 4, "target_zone_id": "ZONE_1"},
            {"type": "deploy_resource", "action_id": "A2", "start_min": 0, "resource_id": "CREW_A", "quantity": 4, "target_zone_id": "ZONE_2"},
            {"type": "evacuate_zone", "action_id": "A3", "start_min": 0, "zone_id": "ZONE_1", "shelter_id": "SHELTER_1", "route_road_ids": ["ROAD_1", "ROAD_2"]},
            {"type": "evacuate_zone", "action_id": "A4", "start_min": 0, "zone_id": "ZONE_2", "shelter_id": "SHELTER_1", "route_road_ids": ["ROAD_2"]},
        ],
    )
    c = codes(validate_proposal(p, world))
    assert IssueCode.RESOURCE_OVERBOOKED in c
    assert IssueCode.SHELTER_CAPACITY_EXCEEDED in c  # 800 + 500 > 900 free


def test_blocked_route_and_closed_shelter(world):
    p = proposal(
        assumptions=[],
        actions=[{"type": "evacuate_zone", "action_id": "A1", "start_min": 0, "zone_id": "ZONE_3", "shelter_id": "SHELTER_2", "route_road_ids": ["ROAD_15"]}],
    )
    c = codes(validate_proposal(p, world))
    assert {IssueCode.ROUTE_BLOCKED, IssueCode.SHELTER_UNAVAILABLE} <= c


def test_plan_can_reopen_a_blocked_road_or_open_a_shelter(world):
    p = proposal(
        assumptions=[],
        actions=[
            {"type": "set_road_rule", "action_id": "A0", "start_min": 0, "road_id": "ROAD_15", "rule": "evacuation_only"},
            {"type": "open_shelter", "action_id": "A0b", "start_min": 0, "shelter_id": "SHELTER_2"},
            {"type": "evacuate_zone", "action_id": "A1", "start_min": 5, "zone_id": "ZONE_1", "shelter_id": "SHELTER_1", "route_road_ids": ["ROAD_15"]},
            {"type": "evacuate_zone", "action_id": "A2", "start_min": 5, "zone_id": "ZONE_3", "shelter_id": "SHELTER_2", "route_road_ids": ["ROAD_2"]},
        ],
    )
    assert validate_proposal(p, world).ok


def test_route_closed_by_own_plan_and_conflicting_rules(world):
    p = proposal(
        assumptions=[],
        actions=[
            {"type": "set_road_rule", "action_id": "A0", "start_min": 0, "road_id": "ROAD_1", "rule": "closed"},
            {"type": "set_road_rule", "action_id": "A0b", "start_min": 0, "road_id": "ROAD_1", "rule": "contraflow"},
            {"type": "evacuate_zone", "action_id": "A1", "start_min": 5, "zone_id": "ZONE_1", "shelter_id": "SHELTER_1", "route_road_ids": ["ROAD_1"]},
        ],
    )
    c = codes(validate_proposal(p, world))
    assert {IssueCode.ROUTE_CLOSED_BY_PLAN, IssueCode.CONFLICTING_ACTIONS} <= c


def test_violated_assumption_flags_plan_as_affected(world):
    p = proposal(assumptions=[Predicate(entity_kind=EntityKind.ROAD, entity_id="ROAD_15", attribute="status", op=Op.EQ, value="open").model_dump(mode="json")])
    assert IssueCode.ASSUMPTION_VIOLATED in codes(validate_proposal(p, world))


def test_stale_world_hash_detected(world):
    plan = Plan(
        plan_id="PLAN_1",
        world_state_id=world.world_state_id,
        world_state_hash="f" * 64,
        created_at=datetime(2026, 9, 3, 11, 0, tzinfo=timezone.utc),
        generator=GeneratorInfo(model_id="test", prompt_version="v0"),
        proposal=proposal(),
    )
    assert IssueCode.STALE_WORLD_STATE in codes(validate_plan(plan, world))


def test_decode_schema_restricts_ids_to_this_world(world):
    schema = proposal_json_schema(world)
    text = json.dumps(schema)
    for good in ("ZONE_1", "SHELTER_1", "ROAD_15", "CREW_A"):
        assert good in text
    assert "ZONE_9" not in text
    # a valid proposal conforms; one with an invented id does not
    jsonschema.validate(json.loads(proposal().model_dump_json()), schema)
    bad = json.loads(proposal().model_dump_json())
    bad["actions"][0]["zone_id"] = "ZONE_9"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema)


def test_rationale_comes_first_in_decode_schema(world):
    props = list(proposal_json_schema(world)["properties"])
    assert props[0] == "rationale"
