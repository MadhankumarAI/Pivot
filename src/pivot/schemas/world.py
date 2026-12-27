"""World state: the single versioned source of truth that models and the simulator read.

Immutable snapshots. Every accepted event produces a new snapshot with
version+1 and `parent_hash` pointing at the previous one, so any plan can be
traced to the exact state it was generated from (via world_state_hash).
"""

from enum import StrEnum
from typing import Any

from pydantic import Field, model_validator

from pivot.schemas.common import (
    Domain,
    EntityKind,
    Geometry,
    Id,
    PivotModel,
    UtcDateTime,
    content_hash,
)
from pivot.schemas.events import FacilityStatus, RoadStatus


class ResourceType(StrEnum):
    FIRE_CREW = "fire_crew"
    AMBULANCE = "ambulance"
    BUS = "bus"
    HELICOPTER = "helicopter"
    AIR_TANKER = "air_tanker"
    POLICE_UNIT = "police_unit"


class Zone(PivotModel):
    zone_id: Id
    name: str = Field(max_length=120)
    geometry: Geometry | None = None
    # Local planar frame in metres (scenario-local). Required by the simulator.
    x_m: float | None = None
    y_m: float | None = None
    population: int = Field(ge=0)
    vulnerable_population: int = Field(default=0, ge=0)
    hazard_severity: float = Field(default=0.0, ge=0.0, le=1.0)


class RoadEdge(PivotModel):
    road_id: Id
    name: str | None = Field(default=None, max_length=120)
    from_zone_id: Id | None = None
    to_zone_id: Id | None = None
    length_m: float = Field(gt=0)
    capacity_vph: int = Field(ge=0)
    status: RoadStatus = RoadStatus.OPEN


class Shelter(PivotModel):
    shelter_id: Id
    zone_id: Id
    capacity: int = Field(ge=0)
    occupancy: int = Field(default=0, ge=0)
    status: FacilityStatus = FacilityStatus.OPEN


class Hospital(PivotModel):
    hospital_id: Id
    zone_id: Id
    beds_total: int = Field(ge=0)
    beds_available: int = Field(ge=0)
    status: FacilityStatus = FacilityStatus.OPEN


class Resource(PivotModel):
    resource_id: Id
    resource_type: ResourceType
    quantity: int = Field(ge=0)
    location_zone_id: Id


class WeatherState(PivotModel):
    wind_speed_ms: float | None = Field(default=None, ge=0.0, le=120.0)
    wind_dir_deg: float | None = Field(default=None, ge=0.0, lt=360.0)
    temp_c: float | None = Field(default=None, ge=-90.0, le=65.0)
    rel_humidity_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    fuel_moisture_pct: float | None = Field(default=None, ge=0.0, le=100.0)


class _Missing:
    def __repr__(self) -> str:
        return "MISSING"


MISSING = _Missing()

# (entity kind -> (collection attribute on WorldState, id attribute on the entity))
COLLECTIONS: dict[EntityKind, tuple[str, str]] = {
    EntityKind.ZONE: ("zones", "zone_id"),
    EntityKind.ROAD: ("roads", "road_id"),
    EntityKind.SHELTER: ("shelters", "shelter_id"),
    EntityKind.HOSPITAL: ("hospitals", "hospital_id"),
    EntityKind.RESOURCE: ("resources", "resource_id"),
}


class WorldState(PivotModel):
    world_state_id: Id
    scenario_id: Id
    domain: Domain = Domain.WILDFIRE
    version: int = Field(ge=0)
    parent_hash: str | None = None
    sim_time_min: int = Field(default=0, ge=0)
    as_of: UtcDateTime
    zones: tuple[Zone, ...] = ()
    roads: tuple[RoadEdge, ...] = ()
    shelters: tuple[Shelter, ...] = ()
    hospitals: tuple[Hospital, ...] = ()
    resources: tuple[Resource, ...] = ()
    weather: WeatherState = WeatherState()
    applied_event_ids: tuple[Id, ...] = ()

    @model_validator(mode="after")
    def _integrity(self) -> "WorldState":
        zone_ids = {z.zone_id for z in self.zones}
        for kind, (coll, id_attr) in COLLECTIONS.items():
            ids = [getattr(e, id_attr) for e in getattr(self, coll)]
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate {kind.value} ids")
        for r in self.roads:
            for z in (r.from_zone_id, r.to_zone_id):
                if z is not None and z not in zone_ids:
                    raise ValueError(f"road {r.road_id} references unknown zone {z}")
        for s in self.shelters:
            if s.zone_id not in zone_ids:
                raise ValueError(f"shelter {s.shelter_id} references unknown zone")
        for h in self.hospitals:
            if h.zone_id not in zone_ids:
                raise ValueError(f"hospital {h.hospital_id} references unknown zone")
        for res in self.resources:
            if res.location_zone_id not in zone_ids:
                raise ValueError(f"resource {res.resource_id} references unknown zone")
        return self

    @property
    def content_hash(self) -> str:
        return content_hash(self)

    def entity_ids(self) -> dict[EntityKind, tuple[str, ...]]:
        return {
            kind: tuple(getattr(e, id_attr) for e in getattr(self, coll))
            for kind, (coll, id_attr) in COLLECTIONS.items()
        }

    def get_entity(self, kind: EntityKind, entity_id: str) -> Any:
        if kind not in COLLECTIONS:
            return MISSING
        coll, id_attr = COLLECTIONS[kind]
        for e in getattr(self, coll):
            if getattr(e, id_attr) == entity_id:
                return e
        return MISSING

    def get_attr(self, kind: EntityKind, entity_id: str, attribute: str) -> Any:
        """Read one attribute for assumption checking. Returns MISSING if absent."""
        if kind is EntityKind.WEATHER:
            return getattr(self.weather, attribute, MISSING)
        entity = self.get_entity(kind, entity_id)
        if entity is MISSING:
            return MISSING
        return getattr(entity, attribute, MISSING)
