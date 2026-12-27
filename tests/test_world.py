from datetime import datetime, timedelta, timezone

from pivot.schemas.common import EntityKind
from pivot.schemas.events import (
    CanonicalEvent,
    FieldReport,
    GenericObservation,
    Provenance,
    RoadStatus,
    RoadStatusUpdate,
    ShelterStatusUpdate,
    SourceRef,
    WeatherObservation,
)
from pivot.schemas.world import MISSING
from pivot.world import ApplyStatus, apply_event

T = datetime(2026, 9, 3, 10, 40, tzinfo=timezone.utc)
SRC = SourceRef(source_id="s1", kind="sensor", name="s1")


def ev(payload, eid="ev_1", t=T) -> CanonicalEvent:
    return CanonicalEvent(
        event_id=eid,
        source=SRC,
        observed_at=t,
        received_at=t + timedelta(seconds=5),
        confidence=0.9,
        payload=payload,
        provenance=Provenance(adapter_id="a", adapter_version="1", raw_sha256="0" * 64),
    )


def test_road_update_versions_world_and_reports_change(world):
    r = apply_event(world, ev(RoadStatusUpdate(road_id="ROAD_1", status=RoadStatus.BLOCKED)))
    assert r.status is ApplyStatus.APPLIED
    assert r.world.version == 1 and r.world.parent_hash == world.content_hash
    assert r.world.get_attr(EntityKind.ROAD, "ROAD_1", "status") == "blocked"
    (c,) = r.changes
    assert (c.entity_id, c.attribute, c.old, c.new) == ("ROAD_1", "status", "open", "blocked")
    assert world.get_attr(EntityKind.ROAD, "ROAD_1", "status") == "open"  # original untouched
    assert r.world.content_hash != world.content_hash


def test_duplicate_event_is_ignored(world):
    e = ev(RoadStatusUpdate(road_id="ROAD_1", status=RoadStatus.BLOCKED))
    once = apply_event(world, e).world
    again = apply_event(once, e)
    assert again.status is ApplyStatus.DUPLICATE and again.world is once


def test_noop_does_not_bump_version(world):
    r = apply_event(world, ev(RoadStatusUpdate(road_id="ROAD_1", status=RoadStatus.OPEN)))
    assert r.status is ApplyStatus.NOOP and r.world.version == 0


def test_unknown_entity_and_free_text_do_not_change_state(world):
    assert apply_event(world, ev(RoadStatusUpdate(road_id="ROAD_99", status=RoadStatus.BLOCKED))).status is ApplyStatus.UNKNOWN_ENTITY
    assert apply_event(world, ev(FieldReport(text="smoke near ridge"))).status is ApplyStatus.NOT_STRUCTURED


def test_weather_and_shelter_and_generic_updates(world):
    w = apply_event(world, ev(WeatherObservation(wind_speed_ms=12.0, wind_dir_deg=90.0)))
    assert w.world.weather.wind_speed_ms == 12.0
    s = apply_event(w.world, ev(ShelterStatusUpdate(shelter_id="SHELTER_1", occupancy=900), eid="ev_2"))
    assert s.world.get_attr(EntityKind.SHELTER, "SHELTER_1", "occupancy") == 900
    g = apply_event(s.world, ev(GenericObservation(entity_kind="hospital", entity_id="HOSP_1", attribute="beds_available", new_value=5), eid="ev_3"))
    assert g.world.get_attr(EntityKind.HOSPITAL, "HOSP_1", "beds_available") == 5
    assert g.world.version == 3


def test_generic_update_cannot_violate_entity_invariants(world):
    r = apply_event(world, ev(GenericObservation(entity_kind="hospital", entity_id="HOSP_1", attribute="beds_available", new_value=-4)))
    assert r.status is ApplyStatus.INVALID
    r2 = apply_event(world, ev(GenericObservation(entity_kind="hospital", entity_id="HOSP_1", attribute="no_such_field", new_value=1)))
    assert r2.status is ApplyStatus.INVALID


def test_get_attr_missing(world):
    assert world.get_attr(EntityKind.ROAD, "NOPE", "status") is MISSING
