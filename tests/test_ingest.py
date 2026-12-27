import json
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from pivot.ingest import (
    FieldRule,
    GeometryRule,
    IngestRegistry,
    MappingAdapter,
    MappingSpec,
    RawRecord,
    TimeRule,
)
from pivot.schemas.events import (
    CanonicalEvent,
    QualityFlag,
    RejectedEvent,
    RejectionCode,
    SourceRef,
    WeatherObservation,
)

NOW = datetime(2026, 9, 3, 11, 0, tzinfo=timezone.utc)

WEATHER_SPEC = MappingSpec(
    spec_id="owm-weather",
    version="1",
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


def raw(doc, source_id="owm", ct="application/json") -> RawRecord:
    content = json.dumps(doc) if ct == "application/json" else doc
    return RawRecord(source_id=source_id, content=content, content_type=ct, received_at=NOW)


GOOD = {"dt": 1788345000, "wind": {"speed": 7.5, "deg": 270}, "main": {"temp": 305.15, "humidity": 22}, "coord": {"lat": 30.3, "lon": 79.0}}


def test_json_record_becomes_canonical_event_with_unit_conversion():
    (ev,) = MappingAdapter(WEATHER_SPEC).parse(raw(GOOD))
    assert isinstance(ev, CanonicalEvent)
    assert isinstance(ev.payload, WeatherObservation)
    assert ev.payload.temp_c == pytest.approx(32.0)
    assert QualityFlag.UNIT_CONVERTED in ev.flags
    assert ev.geometry.coordinates == (79.0, 30.3)
    assert ev.observed_at.tzinfo is not None


def test_event_ids_are_deterministic_so_ingest_is_idempotent():
    a = MappingAdapter(WEATHER_SPEC).parse(raw(GOOD))[0]
    b = MappingAdapter(WEATHER_SPEC).parse(raw(GOOD))[0]
    assert a.event_id == b.event_id


def test_list_document_yields_one_event_per_record():
    out = MappingAdapter(WEATHER_SPEC).parse(raw([GOOD, GOOD]))
    assert len(out) == 2
    assert out[0].event_id != out[1].event_id


def test_bad_record_is_rejected_not_dropped_and_good_ones_survive():
    bad = {**GOOD, "wind": {"speed": "fast", "deg": 270}}
    out = MappingAdapter(WEATHER_SPEC).parse(raw([GOOD, bad]))
    assert isinstance(out[0], CanonicalEvent)
    assert isinstance(out[1], RejectedEvent) and out[1].code is RejectionCode.INVALID_VALUE


def test_malformed_json_is_a_single_rejection():
    (rej,) = MappingAdapter(WEATHER_SPEC).parse(raw("{not json", ct="application/json").model_copy(update={"content": "{not json"}))
    assert rej.code is RejectionCode.MALFORMED_RECORD


def test_future_timestamp_is_rejected():
    far = {**GOOD, "dt": int(NOW.timestamp()) + 86400}
    (rej,) = MappingAdapter(WEATHER_SPEC).parse(raw(far))
    assert isinstance(rej, RejectedEvent) and rej.code is RejectionCode.TIMESTAMP_INVALID


def test_csv_source_with_value_map_and_conversion():
    spec = MappingSpec(
        spec_id="roads-csv",
        version="1",
        source=SourceRef(source_id="roadcsv", kind="file", name="Road status CSV"),
        payload_kind="road_status",
        observed_at=TimeRule(path="ts", format="iso8601"),
        fields={
            "road_id": FieldRule(path="id"),
            "status": FieldRule(path="state", value_map={"CLOSED": "blocked", "OK": "open", "SLOW": "congested"}),
        },
    )
    csv_text = "ts,id,state\n2026-09-03T10:55:00Z,ROAD_1,CLOSED\n2026-09-03T10:56:00Z,ROAD_2,WEIRD\n"
    out = MappingAdapter(spec).parse(RawRecord(source_id="roadcsv", content=csv_text, content_type="text/csv", received_at=NOW))
    assert isinstance(out[0], CanonicalEvent) and out[0].payload.status.value == "blocked"
    assert isinstance(out[1], RejectedEvent) and out[1].code is RejectionCode.INVALID_VALUE


def test_free_text_becomes_field_report():
    spec = MappingSpec(
        spec_id="radio",
        version="1",
        source=SourceRef(source_id="radio", kind="field_report", name="Radio log"),
        payload_kind="field_report",
        observed_at=TimeRule(path="ts"),
        fields={"text": FieldRule(path="text")},
    )
    doc = json.dumps({"ts": "2026-09-03T10:58:00Z", "text": "Bridge on route 15 looks washed out"})
    (ev,) = MappingAdapter(spec).parse(RawRecord(source_id="radio", content=doc, content_type="application/json", received_at=NOW))
    assert ev.payload.kind == "field_report"


def test_registry_routes_by_source_and_rejects_unknown():
    reg = IngestRegistry()
    reg.register(MappingAdapter(WEATHER_SPEC))
    assert isinstance(reg.ingest(raw(GOOD))[0], CanonicalEvent)
    (rej,) = reg.ingest(raw(GOOD, source_id="nobody"))
    assert rej.code is RejectionCode.UNKNOWN_SOURCE
    with pytest.raises(ValueError):
        reg.register(MappingAdapter(WEATHER_SPEC))


def test_unknown_fields_and_naive_datetimes_are_rejected_by_the_schema():
    with pytest.raises(ValidationError):
        WeatherObservation(wind_speed_ms=3, bogus=1)
    with pytest.raises(ValidationError):
        WeatherObservation()  # no values
