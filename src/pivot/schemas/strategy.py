"""Output schema: what the strategy model emits and what the simulator consumes.

Two layers on purpose:

  PlanProposal   what the LLM generates. Small, so there is little to get wrong.
                 `rationale` is the first field: reasoning is emitted before the
                 structured actions.
  Plan           PlanProposal + system-stamped identity (plan_id, world-state
                 hash, generator info). The model never writes these fields.

Actions form a closed vocabulary (discriminated union on `type`). Entity ids
inside actions are validated against the world state; at decode time they are
constrained to enums by `proposal_json_schema(world)`.
"""

from enum import StrEnum
from operator import eq, ge, gt, le, lt, ne
from typing import Annotated, Any, Literal, Union

from pydantic import Field, model_validator

from pivot.schemas.common import (
    SCHEMA_VERSION,
    Domain,
    EntityKind,
    Id,
    PivotModel,
    Scalar,
    UtcDateTime,
)

MAX_ACTIONS = 100
MAX_PROPOSALS = 5
MAX_HORIZON_MIN = 7 * 24 * 60


class RoadRule(StrEnum):
    OPEN = "open"
    CLOSED = "closed"
    EVACUATION_ONLY = "evacuation_only"
    CONTRAFLOW = "contraflow"


class AlertLevel(StrEnum):
    ADVISORY = "advisory"
    WATCH = "watch"
    WARNING = "warning"
    ORDER = "order"


class _ActionBase(PivotModel):
    action_id: Id
    start_min: int = Field(ge=0, le=MAX_HORIZON_MIN, description="Minutes from plan start")


class EvacuateZone(_ActionBase):
    type: Literal["evacuate_zone"] = "evacuate_zone"
    zone_id: Id
    shelter_id: Id
    route_road_ids: tuple[Id, ...] = Field(min_length=1, max_length=20)


class SetRoadRule(_ActionBase):
    type: Literal["set_road_rule"] = "set_road_rule"
    road_id: Id
    rule: RoadRule
    end_min: int | None = Field(default=None, ge=0, le=MAX_HORIZON_MIN)

    @model_validator(mode="after")
    def _interval(self) -> "SetRoadRule":
        if self.end_min is not None and self.end_min <= self.start_min:
            raise ValueError("end_min must be after start_min")
        return self


class DeployResource(_ActionBase):
    type: Literal["deploy_resource"] = "deploy_resource"
    resource_id: Id
    quantity: int = Field(ge=1)
    target_zone_id: Id


class OpenShelter(_ActionBase):
    type: Literal["open_shelter"] = "open_shelter"
    shelter_id: Id


class IssueAlert(_ActionBase):
    type: Literal["issue_alert"] = "issue_alert"
    zone_ids: tuple[Id, ...] = Field(min_length=1, max_length=50)
    level: AlertLevel


class AirliftZone(_ActionBase):
    """Helicopters fly people out of a zone, ignoring roads (pivot.airlift has the timetable and its assumptions).

    Planned only by the council so far: the fine-tuned model never saw this action, so `proposal_json_schema`
    leaves it out unless asked, which keeps the model's decode schema exactly as it was in training.
    """

    type: Literal["airlift_zone"] = "airlift_zone"
    zone_id: Id
    shelter_id: Id
    resource_id: Id
    quantity: int = Field(ge=1)


Action = Annotated[
    Union[EvacuateZone, SetRoadRule, DeployResource, OpenShelter, IssueAlert, AirliftZone],
    Field(discriminator="type"),
]


class Op(StrEnum):
    EQ = "eq"
    NE = "ne"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"


OPERATORS = {Op.EQ: eq, Op.NE: ne, Op.LT: lt, Op.LE: le, Op.GT: gt, Op.GE: ge}


class Predicate(PivotModel):
    """A machine-checkable assumption, e.g. road ROAD_15 status == open.

    Replanning evaluates these against every new world state: a violated
    assumption marks the plan as affected.
    """

    entity_kind: EntityKind
    entity_id: Id
    attribute: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    op: Op
    value: Scalar


class PlanProposal(PivotModel):
    rationale: str = Field(min_length=1, max_length=2000)
    strategy_name: str = Field(min_length=1, max_length=120)
    assumptions: tuple[Predicate, ...] = Field(default=(), max_length=50)
    actions: tuple[Action, ...] = Field(min_length=1, max_length=MAX_ACTIONS)

    @model_validator(mode="after")
    def _unique_action_ids(self) -> "PlanProposal":
        ids = [a.action_id for a in self.actions]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate action_id")
        return self


class ReplanResponse(PivotModel):
    """Answer to a replan request: keep the plan in force, or revise it. `reason` comes first."""

    reason: str = Field(min_length=1, max_length=300)
    decision: Literal["keep", "revise"]
    plan: PlanProposal | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "ReplanResponse":
        if self.decision == "keep" and self.plan is not None:
            raise ValueError("keep must not carry a plan")
        if self.decision == "revise" and self.plan is None:
            raise ValueError("revise needs a plan")
        return self


class ProposalSet(PivotModel):
    proposals: tuple[PlanProposal, ...] = Field(min_length=1, max_length=MAX_PROPOSALS)


class GeneratorInfo(PivotModel):
    model_id: str = Field(max_length=120)
    prompt_version: str = Field(max_length=40)
    temperature: float | None = None
    seed: int | None = None
    repair_attempts: int = Field(default=0, ge=0)


class Plan(PivotModel):
    plan_id: Id
    schema_version: str = SCHEMA_VERSION
    domain: Domain = Domain.WILDFIRE
    world_state_id: Id
    world_state_hash: str = Field(min_length=64, max_length=64)
    created_at: UtcDateTime
    generator: GeneratorInfo
    proposal: PlanProposal


# ---------------------------------------------------- decode-time constraints

# property name -> entity kind whose ids it may take
_ID_FIELDS: dict[str, EntityKind] = {
    "zone_id": EntityKind.ZONE,
    "target_zone_id": EntityKind.ZONE,
    "shelter_id": EntityKind.SHELTER,
    "road_id": EntityKind.ROAD,
    "resource_id": EntityKind.RESOURCE,
}
_ID_ARRAY_FIELDS: dict[str, EntityKind] = {
    "route_road_ids": EntityKind.ROAD,
    "zone_ids": EntityKind.ZONE,
}


def _enum_schema(ids: tuple[str, ...]) -> dict[str, Any]:
    return {"type": "string", "enum": list(ids)} if ids else {"not": {}}


def _drop_action(schema: dict[str, Any], name: str, tag: str) -> None:
    """Remove one action type from a generated schema: its definition, union member and discriminator entry."""
    ref = f"#/$defs/{name}"
    schema.get("$defs", {}).pop(name, None)

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("oneOf"), list):
                node["oneOf"] = [x for x in node["oneOf"] if x.get("$ref") != ref]
                node.get("discriminator", {}).get("mapping", {}).pop(tag, None)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(schema)


def proposal_json_schema(world: Any, *, multiple: bool = False, model: type | None = None, airlift: bool = False) -> dict[str, Any]:
    """JSON Schema for constrained decoding, with entity ids restricted to this world.

    Feed this to the decoder (vLLM structured outputs, XGrammar, Outlines) so the
    model physically cannot emit an id that does not exist.
    """
    ids = world.entity_ids()
    all_ids = tuple(i for kind in ids.values() for i in kind)
    schema = (model or (ProposalSet if multiple else PlanProposal)).model_json_schema()
    if not airlift:
        _drop_action(schema, "AirliftZone", "airlift_zone")

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            props = node.get("properties")
            if isinstance(props, dict):
                for name in list(props):
                    if name in _ID_FIELDS:
                        props[name] = _enum_schema(ids[_ID_FIELDS[name]])
                    elif name in _ID_ARRAY_FIELDS:
                        arr = props[name]
                        arr["items"] = _enum_schema(ids[_ID_ARRAY_FIELDS[name]])
                    elif name == "entity_id":
                        props[name] = _enum_schema(all_ids)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(schema)
    return schema
