"""Semantic validation: is this plan executable against this exact world state?

Pure and deterministic. Collects every problem (does not stop at the first) so
the repair loop can send the model one complete error list.
"""

from collections import defaultdict
from typing import Any

from pivot.airlift import airlift_waves
from pivot.schemas.common import EntityKind
from pivot.schemas.events import FacilityStatus, RoadStatus
from pivot.schemas.quality import Issue, IssueCode, QualityReport, Severity
from pivot.schemas.strategy import (
    OPERATORS,
    AirliftZone,
    DeployResource,
    EvacuateZone,
    IssueAlert,
    OpenShelter,
    Plan,
    PlanProposal,
    RoadRule,
    SetRoadRule,
)
from pivot.schemas.world import MISSING, ResourceType, WorldState

AIRLIFT_HORIZON_MIN = 480.0  # matches the simulator's default horizon

CHECKS = (
    "world_state_current",
    "entity_ids_exist",
    "resource_allocation",
    "shelter_availability_and_capacity",
    "route_availability",
    "action_conflicts",
    "assumptions_hold",
)


def _err(code: IssueCode, path: str, msg: str, entity: str | None = None, sev: Severity = Severity.ERROR) -> Issue:
    return Issue(code=code, severity=sev, path=path, message=msg[:400], entity_id=entity)


def validate_proposal(
    proposal: PlanProposal, world: WorldState, *, plan_id: str | None = None, expected_hash: str | None = None
) -> QualityReport:
    issues = proposal_issues(proposal, world, expected_hash=expected_hash)
    return QualityReport(plan_id=plan_id, world_state_hash=world.content_hash, checks_run=CHECKS, issues=tuple(issues))


def proposal_issues(proposal: PlanProposal, world: WorldState, *, expected_hash: str | None = None) -> list[Issue]:
    """The checks alone. Search loops call this to avoid hashing the whole world for every plan."""
    issues: list[Issue] = []
    ids = {k: set(v) for k, v in world.entity_ids().items()}

    if expected_hash is not None and expected_hash != world.content_hash:
        issues.append(_err(IssueCode.STALE_WORLD_STATE, "/", "plan was generated for a different world state"))

    # 1. entity ids exist
    def need(kind: EntityKind, value: str, path: str) -> None:
        if value not in ids[kind]:
            issues.append(_err(IssueCode.UNKNOWN_ENTITY, path, f"{kind.value} '{value}' does not exist", value))

    for i, a in enumerate(proposal.actions):
        p = f"/actions/{i}"
        if isinstance(a, EvacuateZone):
            need(EntityKind.ZONE, a.zone_id, f"{p}/zone_id")
            need(EntityKind.SHELTER, a.shelter_id, f"{p}/shelter_id")
            for j, r in enumerate(a.route_road_ids):
                need(EntityKind.ROAD, r, f"{p}/route_road_ids/{j}")
        elif isinstance(a, SetRoadRule):
            need(EntityKind.ROAD, a.road_id, f"{p}/road_id")
        elif isinstance(a, DeployResource):
            need(EntityKind.RESOURCE, a.resource_id, f"{p}/resource_id")
            need(EntityKind.ZONE, a.target_zone_id, f"{p}/target_zone_id")
        elif isinstance(a, AirliftZone):
            need(EntityKind.ZONE, a.zone_id, f"{p}/zone_id")
            need(EntityKind.SHELTER, a.shelter_id, f"{p}/shelter_id")
            need(EntityKind.RESOURCE, a.resource_id, f"{p}/resource_id")
        elif isinstance(a, OpenShelter):
            need(EntityKind.SHELTER, a.shelter_id, f"{p}/shelter_id")
        elif isinstance(a, IssueAlert):
            for j, z in enumerate(a.zone_ids):
                need(EntityKind.ZONE, z, f"{p}/zone_ids/{j}")

    # 2. resources are not overbooked
    booked: dict[str, int] = defaultdict(int)
    for a in proposal.actions:
        if isinstance(a, (DeployResource, AirliftZone)):  # one helicopter cannot drop water and carry people
            booked[a.resource_id] += a.quantity
    for rid, qty in booked.items():
        res = world.get_entity(EntityKind.RESOURCE, rid)
        if res is not MISSING and qty > res.quantity:
            issues.append(_err(IssueCode.RESOURCE_OVERBOOKED, "/actions", f"{rid}: {qty} deployed, {res.quantity} available", rid))

    # 3. shelters usable and within capacity
    opened = {a.shelter_id for a in proposal.actions if isinstance(a, OpenShelter)}
    incoming: dict[str, int] = defaultdict(int)
    seen_zone: set[str] = set()
    for i, a in enumerate(proposal.actions):
        if not isinstance(a, EvacuateZone):
            continue
        zone = world.get_entity(EntityKind.ZONE, a.zone_id)
        shelter = world.get_entity(EntityKind.SHELTER, a.shelter_id)
        if shelter is MISSING:
            continue
        if shelter.status is not FacilityStatus.OPEN and a.shelter_id not in opened:
            issues.append(_err(IssueCode.SHELTER_UNAVAILABLE, f"/actions/{i}/shelter_id", f"{a.shelter_id} is {shelter.status.value}", a.shelter_id))
        if zone is not MISSING and a.zone_id not in seen_zone:
            incoming[a.shelter_id] += zone.population
        seen_zone.add(a.zone_id)
    road_shelter = {a.zone_id: a.shelter_id for a in proposal.actions if isinstance(a, EvacuateZone)}
    for i, a in enumerate(proposal.actions):
        if not isinstance(a, AirliftZone):
            continue
        zone = world.get_entity(EntityKind.ZONE, a.zone_id)
        shelter = world.get_entity(EntityKind.SHELTER, a.shelter_id)
        if shelter is MISSING:
            continue
        if shelter.status is not FacilityStatus.OPEN and a.shelter_id not in opened:
            issues.append(_err(IssueCode.SHELTER_UNAVAILABLE, f"/actions/{i}/shelter_id", f"{a.shelter_id} is {shelter.status.value}", a.shelter_id))
        # people already assigned to this shelter by road are not counted twice
        if zone is not MISSING and road_shelter.get(a.zone_id) != a.shelter_id:
            incoming[a.shelter_id] += min(zone.population, sum(v.seats for v in airlift_waves(world, a, AIRLIFT_HORIZON_MIN)))
    for sid, n in incoming.items():
        s = world.get_entity(EntityKind.SHELTER, sid)
        free = s.capacity - s.occupancy
        if n > free:
            issues.append(_err(IssueCode.SHELTER_CAPACITY_EXCEEDED, "/actions", f"{sid}: {n} assigned, {free} free", sid))

    # 4. routes usable at evacuation start
    rules = [a for a in proposal.actions if isinstance(a, SetRoadRule)]
    for i, a in enumerate(proposal.actions):
        if not isinstance(a, EvacuateZone):
            continue
        # Roads are two-way. The route must start at the evacuated zone and end at the shelter's zone.
        cur: str | None = a.zone_id
        shelter_ent = world.get_entity(EntityKind.SHELTER, a.shelter_id)
        for j, rid in enumerate(a.route_road_ids):
            road = world.get_entity(EntityKind.ROAD, rid)
            if road is MISSING:
                cur = None
                continue
            active = [r for r in rules if r.road_id == rid and r.start_min <= a.start_min and (r.end_min is None or a.start_min < r.end_min)]
            reopened = any(r.rule in (RoadRule.OPEN, RoadRule.EVACUATION_ONLY, RoadRule.CONTRAFLOW) for r in active)
            if any(r.rule is RoadRule.CLOSED for r in active):
                issues.append(_err(IssueCode.ROUTE_CLOSED_BY_PLAN, f"/actions/{i}/route_road_ids/{j}", f"{rid} is closed by this plan when the evacuation starts", rid))
            elif road.status is RoadStatus.BLOCKED and not reopened:
                issues.append(_err(IssueCode.ROUTE_BLOCKED, f"/actions/{i}/route_road_ids/{j}", f"{rid} is blocked", rid))
            # continuity: each road must touch the zone the route has reached so far
            if cur is not None:
                if cur == road.from_zone_id:
                    cur = road.to_zone_id
                elif cur == road.to_zone_id:
                    cur = road.from_zone_id
                else:
                    issues.append(_err(IssueCode.ROUTE_DISCONTINUOUS, f"/actions/{i}/route_road_ids/{j}", f"{rid} does not connect to {cur}", rid))
                    cur = None
        if cur is not None and shelter_ent is not MISSING and cur != shelter_ent.zone_id:
            issues.append(_err(IssueCode.ROUTE_DISCONTINUOUS, f"/actions/{i}/route_road_ids", f"route ends at {cur}, shelter {a.shelter_id} is in {shelter_ent.zone_id}", a.shelter_id))

    # 5. conflicting actions
    evacuated: dict[str, int] = {}
    for i, a in enumerate(proposal.actions):
        if isinstance(a, EvacuateZone):
            if a.zone_id in evacuated:
                issues.append(_err(IssueCode.CONFLICTING_ACTIONS, f"/actions/{i}", f"zone {a.zone_id} is evacuated twice (also action {evacuated[a.zone_id]})", a.zone_id))
            evacuated[a.zone_id] = i
    lifted: dict[str, int] = {}
    for i, a in enumerate(proposal.actions):
        if not isinstance(a, AirliftZone):
            continue
        if a.zone_id in lifted:
            issues.append(_err(IssueCode.CONFLICTING_ACTIONS, f"/actions/{i}", f"zone {a.zone_id} is airlifted twice (also action {lifted[a.zone_id]})", a.zone_id))
        lifted[a.zone_id] = i
        res = world.get_entity(EntityKind.RESOURCE, a.resource_id)
        if res is not MISSING and res.resource_type is not ResourceType.HELICOPTER:
            issues.append(_err(IssueCode.CONFLICTING_ACTIONS, f"/actions/{i}/resource_id", f"{a.resource_id} is a {res.resource_type.value}, only helicopters can airlift people", a.resource_id))
        shelter = world.get_entity(EntityKind.SHELTER, a.shelter_id)
        if shelter is not MISSING and shelter.zone_id == a.zone_id:
            issues.append(_err(IssueCode.CONFLICTING_ACTIONS, f"/actions/{i}/shelter_id", f"{a.shelter_id} is inside {a.zone_id}, the zone being airlifted out", a.shelter_id))
    for x in range(len(rules)):
        for y in range(x + 1, len(rules)):
            a, b = rules[x], rules[y]
            if a.road_id == b.road_id and a.rule != b.rule:
                a_end = a.end_min if a.end_min is not None else 10**9
                b_end = b.end_min if b.end_min is not None else 10**9
                if a.start_min < b_end and b.start_min < a_end:
                    issues.append(_err(IssueCode.CONFLICTING_ACTIONS, "/actions", f"road {a.road_id} has overlapping contradictory rules", a.road_id))

    # 6. assumptions hold against the current state
    for i, pred in enumerate(proposal.assumptions):
        path = f"/assumptions/{i}"
        actual: Any = world.get_attr(pred.entity_kind, pred.entity_id, pred.attribute)
        if actual is MISSING:
            sev = Severity.ERROR if pred.entity_kind is not EntityKind.WEATHER and world.get_entity(pred.entity_kind, pred.entity_id) is MISSING else Severity.WARNING
            code = IssueCode.UNKNOWN_ENTITY if sev is Severity.ERROR else IssueCode.ASSUMPTION_UNCHECKABLE
            issues.append(_err(code, path, f"cannot read {pred.entity_kind.value}.{pred.entity_id}.{pred.attribute}", pred.entity_id, sev))
            continue
        try:
            holds = OPERATORS[pred.op](actual, pred.value)
        except TypeError:
            issues.append(_err(IssueCode.ASSUMPTION_UNCHECKABLE, path, "assumption value has the wrong type", pred.entity_id, Severity.WARNING))
            continue
        if not holds:
            issues.append(_err(IssueCode.ASSUMPTION_VIOLATED, path, f"{pred.entity_id}.{pred.attribute} is {actual!r}, plan assumes {pred.op.value} {pred.value!r}", pred.entity_id))

    return issues


def validate_plan(plan: Plan, world: WorldState) -> QualityReport:
    return validate_proposal(plan.proposal, world, plan_id=plan.plan_id, expected_hash=plan.world_state_hash)
