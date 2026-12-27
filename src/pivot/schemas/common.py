"""Shared primitives: base model, identifiers, time, geometry, hashing.

Every schema in Pivot inherits PivotModel: immutable, no unknown fields.
Unknown fields are rejected on purpose, so a model or adapter that invents a
field fails loudly instead of being silently dropped.
"""

import hashlib
import json
from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Any, Literal, Union

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    StringConstraints,
    model_validator,
)

# Bump on any breaking change to a schema. Stored with every plan and event.
SCHEMA_VERSION = "0.1.0"


class PivotModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class Domain(StrEnum):
    """Domain packs. The envelope is domain-agnostic; actions and entities are per pack."""

    WILDFIRE = "wildfire"


class EntityKind(StrEnum):
    ZONE = "zone"
    ROAD = "road"
    SHELTER = "shelter"
    HOSPITAL = "hospital"
    RESOURCE = "resource"
    WEATHER = "weather"


Id = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:\-]{0,63}$")]
Confidence = Annotated[float, Field(ge=0.0, le=1.0)]
Scalar = Union[StrictBool, StrictInt, StrictFloat, StrictStr]


def _to_utc(v: datetime) -> datetime:
    return v.astimezone(timezone.utc)


# All timestamps are timezone-aware and normalised to UTC. Naive times are rejected.
UtcDateTime = Annotated[AwareDatetime, AfterValidator(_to_utc)]

Lon = Annotated[float, Field(ge=-180.0, le=180.0)]
Lat = Annotated[float, Field(ge=-90.0, le=90.0)]
Position = tuple[Lon, Lat]  # GeoJSON order: (lon, lat), WGS84


class Point(PivotModel):
    type: Literal["Point"] = "Point"
    coordinates: Position


class LineString(PivotModel):
    type: Literal["LineString"] = "LineString"
    coordinates: tuple[Position, ...] = Field(min_length=2)


class Polygon(PivotModel):
    type: Literal["Polygon"] = "Polygon"
    coordinates: tuple[tuple[Position, ...], ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _rings_closed(self) -> "Polygon":
        for ring in self.coordinates:
            if len(ring) < 4 or ring[0] != ring[-1]:
                raise ValueError("polygon rings need >= 4 positions and must be closed")
        return self


Geometry = Annotated[Union[Point, LineString, Polygon], Field(discriminator="type")]


def canonical_json(model: BaseModel) -> str:
    """Stable JSON: sorted keys, no whitespace. The basis of every content hash."""
    return json.dumps(model.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def content_hash(model: BaseModel) -> str:
    return sha256_hex(canonical_json(model))


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


JsonDict = dict[str, Any]
