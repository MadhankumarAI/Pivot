"""Canonical input events: the one shape every data source is converted into.

Anything a source emits (sensor, satellite, API, CSV, human report) becomes a
CanonicalEvent via an adapter. Downstream code only ever sees this shape.

Design rules:
  * SI / canonical units only; the unit is part of the field name.
  * Every event carries provenance (which adapter, which raw bytes) and a
    confidence, so conflicting sources can be resolved deterministically.
  * `GenericObservation` is the escape hatch for sources with no typed payload.
  * Free text enters as `FieldReport` and is not applied to world state until
    an extractor turns it into typed claims.
"""

from datetime import timedelta
from enum import StrEnum
from typing import Annotated, Literal, Union

from pydantic import Field, model_validator

from pivot.schemas.common import (
    SCHEMA_VERSION,
    Confidence,
    Geometry,
    Id,
    PivotModel,
    Scalar,
    UtcDateTime,
)

MAX_FUTURE_SKEW = timedelta(minutes=5)


class SourceKind(StrEnum):
    SENSOR = "sensor"
    SATELLITE = "satellite"
    API = "api"
    FILE = "file"
    MANUAL = "manual"
    SIMULATION = "simulation"
    FIELD_REPORT = "field_report"
    MODEL = "model"


class SourceRef(PivotModel):
    source_id: Id
    kind: SourceKind
    name: str = Field(max_length=120)
    reliability: Confidence = 0.8  # prior trust in this source, used to break ties


class QualityFlag(StrEnum):
    STALE = "stale"
    LOW_CONFIDENCE = "low_confidence"
    UNIT_CONVERTED = "unit_converted"
    INFERRED = "inferred"
    TEXT_EXTRACTED = "text_extracted"
    CONFLICTS_WITH_STATE = "conflicts_with_state"


class Provenance(PivotModel):
    adapter_id: Id
    adapter_version: str
    raw_sha256: str = Field(min_length=64, max_length=64)
    record_index: int = Field(ge=0, default=0)
    raw_uri: str | None = None


# ----------------------------------------------------------------- payloads


class HazardType(StrEnum):
    FIRE_FRONT = "fire_front"
    HOTSPOT = "hotspot"
    SPOT_FIRE = "spot_fire"
    SMOKE_PLUME = "smoke_plume"


class HazardObservation(PivotModel):
    kind: Literal["hazard"] = "hazard"
    hazard_type: HazardType
    zone_id: Id | None = None
    severity: float | None = Field(default=None, ge=0.0, le=1.0)
    frp_mw: float | None = Field(default=None, ge=0.0)
    area_m2: float | None = Field(default=None, ge=0.0)
    spread_rate_ms: float | None = Field(default=None, ge=0.0)
    spread_bearing_deg: float | None = Field(default=None, ge=0.0, lt=360.0)


class WeatherObservation(PivotModel):
    kind: Literal["weather"] = "weather"
    wind_speed_ms: float | None = Field(default=None, ge=0.0, le=120.0)
    wind_dir_deg: float | None = Field(default=None, ge=0.0, lt=360.0)
    temp_c: float | None = Field(default=None, ge=-90.0, le=65.0)
    rel_humidity_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    fuel_moisture_pct: float | None = Field(default=None, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def _has_value(self) -> "WeatherObservation":
        if all(getattr(self, f) is None for f in type(self).model_fields if f != "kind"):
            raise ValueError("weather observation has no values")
        return self


class RoadStatus(StrEnum):
    OPEN = "open"
    RESTRICTED = "restricted"
    CONGESTED = "congested"
    BLOCKED = "blocked"


class RoadStatusUpdate(PivotModel):
    kind: Literal["road_status"] = "road_status"
    road_id: Id
    status: RoadStatus
    capacity_vph: int | None = Field(default=None, ge=0)
    reason: str | None = Field(default=None, max_length=200)


class PopulationObservation(PivotModel):
    kind: Literal["population"] = "population"
    zone_id: Id
    population: int | None = Field(default=None, ge=0)
    vulnerable_population: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _has_value(self) -> "PopulationObservation":
        if self.population is None and self.vulnerable_population is None:
            raise ValueError("population observation has no values")
        return self


class FacilityStatus(StrEnum):
    OPEN = "open"
    CLOSED = "closed"
    FULL = "full"


class ShelterStatusUpdate(PivotModel):
    kind: Literal["shelter_status"] = "shelter_status"
    shelter_id: Id
    status: FacilityStatus | None = None
    capacity: int | None = Field(default=None, ge=0)
    occupancy: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _has_value(self) -> "ShelterStatusUpdate":
        if self.status is None and self.capacity is None and self.occupancy is None:
            raise ValueError("shelter update has no values")
        return self


class HospitalStatusUpdate(PivotModel):
    kind: Literal["hospital_status"] = "hospital_status"
    hospital_id: Id
    status: FacilityStatus | None = None
    beds_available: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _has_value(self) -> "HospitalStatusUpdate":
        if self.status is None and self.beds_available is None:
            raise ValueError("hospital update has no values")
        return self


class ResourceStatusUpdate(PivotModel):
    kind: Literal["resource_status"] = "resource_status"
    resource_id: Id
    quantity: int | None = Field(default=None, ge=0)
    location_zone_id: Id | None = None

    @model_validator(mode="after")
    def _has_value(self) -> "ResourceStatusUpdate":
        if self.quantity is None and self.location_zone_id is None:
            raise ValueError("resource update has no values")
        return self


class FieldReport(PivotModel):
    """Unstructured text. Kept verbatim; applied to world state only after extraction."""

    kind: Literal["field_report"] = "field_report"
    text: str = Field(min_length=1, max_length=4000)
    language: str | None = Field(default=None, max_length=16)


class GenericObservation(PivotModel):
    """Escape hatch: set one attribute of one entity. Validated when applied to world state."""

    kind: Literal["generic"] = "generic"
    entity_kind: str = Field(max_length=32)
    entity_id: Id
    attribute: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    new_value: Scalar


Payload = Annotated[
    Union[
        HazardObservation,
        WeatherObservation,
        RoadStatusUpdate,
        PopulationObservation,
        ShelterStatusUpdate,
        HospitalStatusUpdate,
        ResourceStatusUpdate,
        FieldReport,
        GenericObservation,
    ],
    Field(discriminator="kind"),
]

PAYLOAD_MODELS: dict[str, type[PivotModel]] = {
    m.model_fields["kind"].default: m
    for m in (
        HazardObservation,
        WeatherObservation,
        RoadStatusUpdate,
        PopulationObservation,
        ShelterStatusUpdate,
        HospitalStatusUpdate,
        ResourceStatusUpdate,
        FieldReport,
        GenericObservation,
    )
}


# ------------------------------------------------------------------- events


class CanonicalEvent(PivotModel):
    event_id: Id  # deterministic from (source, raw bytes, record index): ingest is idempotent
    schema_version: str = SCHEMA_VERSION
    source: SourceRef
    observed_at: UtcDateTime
    received_at: UtcDateTime
    valid_until: UtcDateTime | None = None
    geometry: Geometry | None = None
    confidence: Confidence
    payload: Payload
    provenance: Provenance
    flags: tuple[QualityFlag, ...] = ()

    @model_validator(mode="after")
    def _times(self) -> "CanonicalEvent":
        if self.observed_at > self.received_at + MAX_FUTURE_SKEW:
            raise ValueError("observed_at is in the future relative to received_at")
        if self.valid_until is not None and self.valid_until <= self.observed_at:
            raise ValueError("valid_until must be after observed_at")
        return self


class RejectionCode(StrEnum):
    MALFORMED_RECORD = "malformed_record"
    MISSING_FIELD = "missing_field"
    INVALID_VALUE = "invalid_value"
    UNKNOWN_SOURCE = "unknown_source"
    UNSUPPORTED_CONTENT_TYPE = "unsupported_content_type"
    TIMESTAMP_INVALID = "timestamp_invalid"


class RejectedEvent(PivotModel):
    """Dead-letter record. Bad input is never dropped silently: it is kept and countable."""

    source_id: str = Field(max_length=128)
    raw_sha256: str
    record_index: int | None = None
    code: RejectionCode
    detail: str = Field(max_length=500)
    rejected_at: UtcDateTime
