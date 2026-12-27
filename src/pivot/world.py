"""World-state reducer: apply one canonical event to a snapshot.

Pure function. Returns a new snapshot plus the list of attribute-level
changes, which the change-detection and replanning modules consume.
"""

from enum import StrEnum
from typing import Any

from pydantic import ValidationError

from pivot.schemas.common import EntityKind, PivotModel
from pivot.schemas.events import (
    CanonicalEvent,
    FieldReport,
    GenericObservation,
    HazardObservation,
    HospitalStatusUpdate,
    PopulationObservation,
    ResourceStatusUpdate,
    RoadStatusUpdate,
    ShelterStatusUpdate,
    WeatherObservation,
)
from pivot.schemas.world import COLLECTIONS, MISSING, WeatherState, WorldState


class ApplyStatus(StrEnum):
    APPLIED = "applied"
    NOOP = "noop"
    DUPLICATE = "duplicate"
    UNKNOWN_ENTITY = "unknown_entity"
    NOT_STRUCTURED = "not_structured"
    INVALID = "invalid"


class Change(PivotModel):
    entity_kind: EntityKind
    entity_id: str
    attribute: str
    old: Any
    new: Any
    event_id: str


class ApplyResult(PivotModel):
    world: WorldState
    status: ApplyStatus
    changes: tuple[Change, ...] = ()


def _updates_for(event: CanonicalEvent) -> tuple[EntityKind, str, dict[str, Any]] | None:
    """Map a typed payload to (entity kind, entity id, attribute updates)."""
    p = event.payload
    if isinstance(p, RoadStatusUpdate):
        return EntityKind.ROAD, p.road_id, {
            "status": p.status,
            **({"capacity_vph": p.capacity_vph} if p.capacity_vph is not None else {}),
        }
    if isinstance(p, ShelterStatusUpdate):
        return EntityKind.SHELTER, p.shelter_id, {
            k: v for k, v in (("status", p.status), ("capacity", p.capacity), ("occupancy", p.occupancy)) if v is not None
        }
    if isinstance(p, HospitalStatusUpdate):
        return EntityKind.HOSPITAL, p.hospital_id, {
            k: v for k, v in (("status", p.status), ("beds_available", p.beds_available)) if v is not None
        }
    if isinstance(p, ResourceStatusUpdate):
        return EntityKind.RESOURCE, p.resource_id, {
            k: v for k, v in (("quantity", p.quantity), ("location_zone_id", p.location_zone_id)) if v is not None
        }
    if isinstance(p, PopulationObservation):
        return EntityKind.ZONE, p.zone_id, {
            k: v for k, v in (("population", p.population), ("vulnerable_population", p.vulnerable_population)) if v is not None
        }
    if isinstance(p, HazardObservation) and p.zone_id is not None and p.severity is not None:
        return EntityKind.ZONE, p.zone_id, {"hazard_severity": p.severity}
    if isinstance(p, WeatherObservation):
        return EntityKind.WEATHER, "weather", {
            k: v for k, v in p.model_dump(exclude={"kind"}).items() if v is not None
        }
    if isinstance(p, GenericObservation):
        try:
            kind = EntityKind(p.entity_kind)
        except ValueError:
            return None
        return kind, p.entity_id, {p.attribute: p.new_value}
    return None


def apply_event(world: WorldState, event: CanonicalEvent) -> ApplyResult:
    if event.event_id in world.applied_event_ids:
        return ApplyResult(world=world, status=ApplyStatus.DUPLICATE)
    if isinstance(event.payload, FieldReport):
        return ApplyResult(world=world, status=ApplyStatus.NOT_STRUCTURED)

    mapped = _updates_for(event)
    if mapped is None:
        return ApplyResult(world=world, status=ApplyStatus.NOT_STRUCTURED)
    kind, entity_id, updates = mapped

    if kind is EntityKind.WEATHER:
        old_entity: Any = world.weather
    else:
        old_entity = world.get_entity(kind, entity_id)
        if old_entity is MISSING:
            return ApplyResult(world=world, status=ApplyStatus.UNKNOWN_ENTITY)

    changes = []
    for attr, new in updates.items():
        old = getattr(old_entity, attr, MISSING)
        if old is MISSING:
            return ApplyResult(world=world, status=ApplyStatus.INVALID)
        if old != new:
            changes.append(Change(entity_kind=kind, entity_id=entity_id, attribute=attr, old=old, new=new, event_id=event.event_id))
    if not changes:
        return ApplyResult(world=world, status=ApplyStatus.NOOP)

    try:
        # Re-validate through the model so entity invariants still hold after the update.
        new_entity = type(old_entity).model_validate({**old_entity.model_dump(), **updates})
    except ValidationError:
        return ApplyResult(world=world, status=ApplyStatus.INVALID)

    if kind is EntityKind.WEATHER:
        assert isinstance(new_entity, WeatherState)
        fields: dict[str, Any] = {"weather": new_entity}
    else:
        coll, id_attr = COLLECTIONS[kind]
        fields = {coll: tuple(new_entity if getattr(e, id_attr) == entity_id else e for e in getattr(world, coll))}

    new_world = WorldState.model_validate(
        {
            **world.model_dump(),
            **{k: v for k, v in fields.items()},
            "version": world.version + 1,
            "parent_hash": world.content_hash,
            "as_of": max(world.as_of, event.observed_at),
            "applied_event_ids": (*world.applied_event_ids, event.event_id),
        }
    )
    return ApplyResult(world=new_world, status=ApplyStatus.APPLIED, changes=tuple(changes))
