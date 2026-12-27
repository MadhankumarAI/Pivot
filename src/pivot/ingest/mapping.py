"""Config-driven adapter: plug in a new JSON/NDJSON/CSV/text source with no code.

A MappingSpec says where each canonical field lives in the source record, how
to convert units, how to translate enum values, and how to read the timestamp
and location. One spec produces one event type; a source that emits several
kinds of record gets several specs (several adapters, one per payload kind).

Example (a weather API record):
    MappingSpec(
        spec_id="owm-weather", version="1",
        source=SourceRef(source_id="owm", kind="api", name="OpenWeather"),
        payload_kind="weather",
        observed_at=TimeRule(path="dt", format="epoch_s"),
        fields={
            "wind_speed_ms": FieldRule(path="wind.speed"),
            "wind_dir_deg": FieldRule(path="wind.deg"),
            "temp_c": FieldRule(path="main.temp", convert="k_to_c"),
            "rel_humidity_pct": FieldRule(path="main.humidity"),
        },
        geometry=GeometryRule(lat_path="coord.lat", lon_path="coord.lon"),
    )
"""

import csv
import io
import json
from datetime import datetime, timezone
from typing import Any, Callable, Literal

from pydantic import Field, ValidationError

from pivot.ingest.adapter import RawRecord
from pivot.schemas.common import Id, PivotModel, Point, sha256_hex, utcnow
from pivot.schemas.events import (
    PAYLOAD_MODELS,
    CanonicalEvent,
    Provenance,
    QualityFlag,
    RejectedEvent,
    RejectionCode,
    SourceRef,
)

_MISSING = object()

CONVERSIONS: dict[str, Callable[[float], float]] = {
    "kmh_to_ms": lambda v: v / 3.6,
    "mph_to_ms": lambda v: v * 0.44704,
    "knots_to_ms": lambda v: v * 0.514444,
    "f_to_c": lambda v: (v - 32.0) * 5.0 / 9.0,
    "k_to_c": lambda v: v - 273.15,
    "frac_to_pct": lambda v: v * 100.0,
    "km_to_m": lambda v: v * 1000.0,
    "mi_to_m": lambda v: v * 1609.344,
    "ft_to_m": lambda v: v * 0.3048,
    "ha_to_m2": lambda v: v * 10_000.0,
    "mw_to_mw": lambda v: v,
}


def get_path(doc: Any, path: str) -> Any:
    """Dotted lookup; integer segments index lists. Returns _MISSING if absent."""
    cur = doc
    for seg in path.split("."):
        if isinstance(cur, dict) and seg in cur:
            cur = cur[seg]
        elif isinstance(cur, list) and seg.isdigit() and int(seg) < len(cur):
            cur = cur[int(seg)]
        else:
            return _MISSING
    return cur


class FieldRule(PivotModel):
    path: str
    convert: Literal[tuple(CONVERSIONS)] | None = None  # type: ignore[valid-type]
    value_map: dict[str, str] | None = None  # source value -> canonical enum value
    default: Any = None


class TimeRule(PivotModel):
    path: str
    format: Literal["iso8601", "epoch_s", "epoch_ms", "strptime"] = "iso8601"
    strptime_format: str | None = None
    assume_tz: Literal["UTC"] = "UTC"


class GeometryRule(PivotModel):
    lat_path: str
    lon_path: str


class MappingSpec(PivotModel):
    spec_id: Id
    version: str
    source: SourceRef
    payload_kind: str
    observed_at: TimeRule
    fields: dict[str, FieldRule]
    geometry: GeometryRule | None = None
    confidence_path: str | None = None
    record_path: str | None = Field(default=None, description="Path to the list of records inside a JSON document")
    valid_for_s: float | None = Field(default=None, gt=0, description="Event validity window after observed_at")


def _parse_time(value: Any, rule: TimeRule) -> datetime:
    if rule.format == "epoch_s":
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    if rule.format == "epoch_ms":
        return datetime.fromtimestamp(float(value) / 1000.0, tz=timezone.utc)
    if rule.format == "strptime":
        if not rule.strptime_format:
            raise ValueError("strptime_format required")
        dt = datetime.strptime(str(value), rule.strptime_format)
    else:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


class MappingAdapter:
    def __init__(self, spec: MappingSpec):
        if spec.payload_kind not in PAYLOAD_MODELS:
            raise ValueError(f"unknown payload_kind '{spec.payload_kind}'")
        self.spec = spec
        self.adapter_id = spec.spec_id
        self.version = spec.version
        self.source = spec.source
        self._payload_cls = PAYLOAD_MODELS[spec.payload_kind]

    # ------------------------------------------------------------ record intake
    def _records(self, raw: RawRecord) -> list[Any]:
        text = raw.text()
        ct = raw.content_type
        if ct == "application/json":
            doc = json.loads(text)
            if self.spec.record_path:
                found = get_path(doc, self.spec.record_path)
                if not isinstance(found, list):
                    raise ValueError(f"record_path '{self.spec.record_path}' is not a list")
                return found
            return doc if isinstance(doc, list) else [doc]
        if ct == "application/x-ndjson":
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        if ct == "text/csv":
            return list(csv.DictReader(io.StringIO(text)))
        if ct == "text/plain":
            return [{"text": text}]
        raise ValueError(f"unsupported content type {ct}")

    # ---------------------------------------------------------------- one record
    def _reject(self, raw: RawRecord, idx: int | None, code: RejectionCode, detail: str) -> RejectedEvent:
        return RejectedEvent(
            source_id=raw.source_id,
            raw_sha256=raw.sha256,
            record_index=idx,
            code=code,
            detail=detail[:500],
            rejected_at=utcnow(),
        )

    def _convert_record(self, rec: Any, idx: int, raw: RawRecord) -> CanonicalEvent | RejectedEvent:
        spec = self.spec
        if not isinstance(rec, dict):
            return self._reject(raw, idx, RejectionCode.MALFORMED_RECORD, "record is not an object")

        flags: list[QualityFlag] = []
        values: dict[str, Any] = {}
        for target, rule in spec.fields.items():
            v = get_path(rec, rule.path)
            if v is _MISSING or v is None or v == "":
                if rule.default is not None:
                    values[target] = rule.default
                continue
            if rule.value_map is not None:
                key = str(v)
                if key not in rule.value_map:
                    return self._reject(raw, idx, RejectionCode.INVALID_VALUE, f"{target}: unmapped value {key!r}")
                v = rule.value_map[key]
            if rule.convert:
                try:
                    v = CONVERSIONS[rule.convert](float(v))
                except (TypeError, ValueError):
                    return self._reject(raw, idx, RejectionCode.INVALID_VALUE, f"{target}: not numeric: {v!r}")
                flags.append(QualityFlag.UNIT_CONVERTED)
            values[target] = v

        t = get_path(rec, spec.observed_at.path)
        if t is _MISSING:
            return self._reject(raw, idx, RejectionCode.TIMESTAMP_INVALID, f"missing timestamp at '{spec.observed_at.path}'")
        try:
            observed_at = _parse_time(t, spec.observed_at)
        except (ValueError, TypeError, OverflowError) as e:
            return self._reject(raw, idx, RejectionCode.TIMESTAMP_INVALID, f"{t!r}: {e}")

        try:
            payload = self._payload_cls.model_validate(values)
        except ValidationError as e:
            all_missing = all(err["type"] == "missing" for err in e.errors())
            code = RejectionCode.MISSING_FIELD if all_missing else RejectionCode.INVALID_VALUE
            first = e.errors()[0]
            return self._reject(raw, idx, code, f"{'.'.join(str(x) for x in first['loc'])}: {first['msg']}")

        geometry = None
        if spec.geometry:
            lat = get_path(rec, spec.geometry.lat_path)
            lon = get_path(rec, spec.geometry.lon_path)
            if lat is not _MISSING and lon is not _MISSING:
                try:
                    geometry = Point(coordinates=(float(lon), float(lat)))
                except (ValueError, ValidationError):
                    return self._reject(raw, idx, RejectionCode.INVALID_VALUE, "invalid coordinates")

        confidence = spec.source.reliability
        if spec.confidence_path:
            c = get_path(rec, spec.confidence_path)
            if c is not _MISSING:
                try:
                    confidence = min(1.0, max(0.0, float(c)))
                except (TypeError, ValueError):
                    pass
        if confidence < 0.5:
            flags.append(QualityFlag.LOW_CONFIDENCE)

        valid_until = None
        if spec.valid_for_s is not None:
            from datetime import timedelta

            valid_until = observed_at + timedelta(seconds=spec.valid_for_s)

        event_id = "ev_" + sha256_hex(f"{spec.source.source_id}|{raw.sha256}|{idx}")[:32]
        try:
            return CanonicalEvent(
                event_id=event_id,
                source=spec.source,
                observed_at=observed_at,
                received_at=raw.received_at,
                valid_until=valid_until,
                geometry=geometry,
                confidence=confidence,
                payload=payload,
                provenance=Provenance(
                    adapter_id=self.adapter_id,
                    adapter_version=self.version,
                    raw_sha256=raw.sha256,
                    record_index=idx,
                    raw_uri=raw.uri,
                ),
                flags=tuple(dict.fromkeys(flags)),
            )
        except ValidationError as e:
            first = e.errors()[0]
            return self._reject(raw, idx, RejectionCode.TIMESTAMP_INVALID, first["msg"])

    # ------------------------------------------------------------------ public
    def parse(self, raw: RawRecord) -> list[CanonicalEvent | RejectedEvent]:
        try:
            records = self._records(raw)
        except (ValueError, json.JSONDecodeError, csv.Error, UnicodeDecodeError) as e:
            return [self._reject(raw, None, RejectionCode.MALFORMED_RECORD, str(e))]
        return [self._convert_record(rec, i, raw) for i, rec in enumerate(records)]
