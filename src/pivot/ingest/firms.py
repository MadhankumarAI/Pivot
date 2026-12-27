"""NASA FIRMS (Fire Information for Resource Management System) ingest adapter.

Ingests active fire detections from MODIS and VIIRS satellite instruments (CSV or JSON).
Translates detections into CanonicalEvents with HazardObservation payloads and GeoJSON Point geometries.
Computes calibrated severity from Fire Radiative Power (FRP in MW) and confidence.
Provides spatial association to assign detections to scenario zones.
"""

import csv
import io
import json
import math
from datetime import datetime, timezone
from typing import Any

from pivot.ingest.adapter import ContentType, RawRecord, SourceAdapter
from pivot.schemas.common import Id, Point, sha256_hex, utcnow
from pivot.schemas.events import (
    CanonicalEvent,
    HazardObservation,
    HazardType,
    Provenance,
    QualityFlag,
    RejectedEvent,
    RejectionCode,
    SourceRef,
)
from pivot.schemas.world import WorldState, Zone

FIRMS_SOURCE_REF = SourceRef(
    source_id="nasa_firms",
    kind="satellite",
    name="NASA FIRMS Active Fire",
    reliability=0.85,
)


def _frp_to_severity(frp_mw: float | None, confidence_pct: float | None = None) -> float:
    """Calculate normalized hazard severity [0.0, 1.0] from Fire Radiative Power and detection confidence.
    
    A small surface fire typically has FRP < 10 MW.
    A major crown fire or fire front can exceed 200+ MW.
    """
    if frp_mw is None or frp_mw <= 0:
        base = 0.3
    else:
        # Logarithmic scaling: 5 MW -> ~0.2, 50 MW -> ~0.55, 300 MW -> ~0.85, 1000 MW -> 1.0
        base = min(1.0, max(0.1, math.log10(max(1.0, frp_mw)) / 3.0))
    
    conf = (confidence_pct / 100.0) if confidence_pct is not None else 0.8
    return float(round(min(1.0, max(0.05, base * (0.5 + 0.5 * conf))), 2))


def _parse_acq_datetime(date_str: str, time_str: str) -> datetime | None:
    """Parse FIRMS acq_date ('YYYY-MM-DD') and acq_time ('HHMM' or 'HH:MM') into UTC datetime."""
    try:
        clean_time = time_str.replace(":", "").strip().zfill(4)
        hour = int(clean_time[:2])
        minute = int(clean_time[2:4])
        dt = datetime.strptime(date_str.strip(), "%Y-%m-%d")
        return dt.replace(hour=hour, minute=minute, tzinfo=timezone.utc)
    except Exception:
        return None


class FirmsAdapter:
    """Adapter for NASA FIRMS CSV/JSON active fire feeds."""

    adapter_id = "nasa_firms_v1"
    version = "1.0.0"
    source = FIRMS_SOURCE_REF

    def __init__(self, instrument: str = "VIIRS_MODIS") -> None:
        self.instrument = instrument

    def parse(self, raw: RawRecord) -> list[CanonicalEvent | RejectedEvent]:
        text = raw.text().strip()
        if not text:
            return [
                RejectedEvent(
                    source_id=raw.source_id,
                    raw_sha256=raw.sha256,
                    code=RejectionCode.MALFORMED_RECORD,
                    detail="empty payload",
                    rejected_at=utcnow(),
                )
            ]

        if raw.content_type == "application/json" or (text.startswith("{") or text.startswith("[")):
            return self._parse_json(text, raw)
        return self._parse_csv(text, raw)

    def _parse_csv(self, text: str, raw: RawRecord) -> list[CanonicalEvent | RejectedEvent]:
        results: list[CanonicalEvent | RejectedEvent] = []
        try:
            reader = csv.DictReader(io.StringIO(text))
        except Exception as e:
            return [
                RejectedEvent(
                    source_id=raw.source_id,
                    raw_sha256=raw.sha256,
                    code=RejectionCode.MALFORMED_RECORD,
                    detail=f"CSV parse error: {e}",
                    rejected_at=utcnow(),
                )
            ]

        for idx, row in enumerate(reader):
            res = self._convert_record(row, raw, idx)
            results.append(res)
        return results

    def _parse_json(self, text: str, raw: RawRecord) -> list[CanonicalEvent | RejectedEvent]:
        try:
            doc = json.loads(text)
        except Exception as e:
            return [
                RejectedEvent(
                    source_id=raw.source_id,
                    raw_sha256=raw.sha256,
                    code=RejectionCode.MALFORMED_RECORD,
                    detail=f"JSON decode error: {e}",
                    rejected_at=utcnow(),
                )
            ]
        items = doc if isinstance(doc, list) else [doc]
        results = []
        for idx, item in enumerate(items):
            results.append(self._convert_record(item, raw, idx))
        return results

    def _convert_record(self, row: dict[str, Any], raw: RawRecord, idx: int) -> CanonicalEvent | RejectedEvent:
        # Extract coordinate fields (supports latitude/lat, longitude/lon)
        lat_raw = row.get("latitude") or row.get("lat")
        lon_raw = row.get("longitude") or row.get("lon")
        if lat_raw is None or lon_raw is None:
            return RejectedEvent(
                source_id=raw.source_id,
                raw_sha256=raw.sha256,
                record_index=idx,
                code=RejectionCode.MISSING_FIELD,
                detail="latitude or longitude missing",
                rejected_at=utcnow(),
            )

        try:
            lat = float(lat_raw)
            lon = float(lon_raw)
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                raise ValueError("coordinates out of bounds")
        except Exception as e:
            return RejectedEvent(
                source_id=raw.source_id,
                raw_sha256=raw.sha256,
                record_index=idx,
                code=RejectionCode.INVALID_VALUE,
                detail=f"invalid lat/lon: {e}",
                rejected_at=utcnow(),
            )

        # Timestamps
        acq_date = str(row.get("acq_date", "")).strip()
        acq_time = str(row.get("acq_time", "")).strip()
        observed_at = _parse_acq_datetime(acq_date, acq_time) if acq_date and acq_time else None
        if observed_at is None:
            # Fallback to current time or ISO timestamp field if present
            iso_ts = row.get("timestamp") or row.get("observed_at")
            if iso_ts:
                try:
                    observed_at = datetime.fromisoformat(str(iso_ts)).astimezone(timezone.utc)
                except Exception:
                    pass
            if observed_at is None:
                observed_at = raw.received_at

        # Validate timestamp is not in future
        if observed_at > utcnow() and (observed_at - utcnow()).total_seconds() > 300:
            return RejectedEvent(
                source_id=raw.source_id,
                raw_sha256=raw.sha256,
                record_index=idx,
                code=RejectionCode.TIMESTAMP_INVALID,
                detail="detection timestamp is in the future",
                rejected_at=utcnow(),
            )

        # Parse FRP and confidence
        frp: float | None = None
        if row.get("frp") is not None:
            try:
                frp = max(0.0, float(row["frp"]))
            except (ValueError, TypeError):
                pass

        # Confidence (can be numeric 0-100 or text 'l', 'n', 'h')
        conf_val = row.get("confidence")
        conf_pct: float | None = None
        if conf_val is not None:
            try:
                conf_pct = float(conf_val)
            except (ValueError, TypeError):
                conf_str = str(conf_val).strip().lower()
                if conf_str in ("h", "high"):
                    conf_pct = 90.0
                elif conf_str in ("n", "nominal"):
                    conf_pct = 70.0
                elif conf_str in ("l", "low"):
                    conf_pct = 40.0

        # Scan & Track footprint in km -> area in m^2
        area_m2: float | None = None
        try:
            scan_km = float(row.get("scan", 0.375))
            track_km = float(row.get("track", 0.375))
            area_m2 = round(scan_km * track_km * 1_000_000.0, 1)
        except (ValueError, TypeError):
            area_m2 = 140625.0  # 375m x 375m nominal VIIRS

        severity = _frp_to_severity(frp, conf_pct)
        flags: list[QualityFlag] = []
        if conf_pct is not None and conf_pct < 50.0:
            flags.append(QualityFlag.SUSPICIOUS)

        # Deterministic event ID
        event_key = f"{raw.source_id}:{raw.sha256}:{idx}:{lat:.4f}:{lon:.4f}"
        event_id = f"ev_firms_{sha256_hex(event_key)[:24]}"

        payload = HazardObservation(
            hazard_type=HazardType.FIRE_FRONT if severity >= 0.5 else HazardType.SPOT_FIRE,
            severity=severity,
            frp_mw=frp,
            area_m2=area_m2,
        )

        return CanonicalEvent(
            event_id=event_id,
            source=self.source,
            observed_at=observed_at,
            received_at=raw.received_at,
            confidence=round((conf_pct / 100.0) if conf_pct is not None else 0.8, 2),
            geometry=Point(coordinates=(lon, lat)),
            payload=payload,
            provenance=Provenance(
                adapter_id=self.adapter_id,
                adapter_version=self.version,
                raw_sha256=raw.sha256,
                record_index=idx,
            ),
            flags=tuple(flags),
        )


def associate_hotspots_with_zones(
    events: list[CanonicalEvent],
    world: WorldState,
    max_distance_m: float = 3000.0,
) -> list[CanonicalEvent]:
    """Map hotspot Point geometries to the nearest zone within max_distance_m and stamp zone_id."""
    if not world.zones:
        return events

    # Approximate lat/lon to meters using scenario reference or first zone geometry
    updated_events: list[CanonicalEvent] = []
    zones = [z for z in world.zones if z.geometry is not None or (z.x_m is not None and z.y_m is not None)]
    if not zones:
        return events

    # Build reference mapping
    ref_lon, ref_lat = 0.0, 0.0
    for z in world.zones:
        if z.geometry:
            if z.geometry.type == "Point":
                ref_lon, ref_lat = z.geometry.coordinates
                break
            elif z.geometry.type == "Polygon" and z.geometry.coordinates:
                ref_lon, ref_lat = z.geometry.coordinates[0][0]
                break

    for ev in events:
        if not isinstance(ev.payload, HazardObservation) or ev.geometry is None:
            updated_events.append(ev)
            continue

        lon, lat = ev.geometry.coordinates
        best_zone_id: str | None = None
        min_dist = float("inf")

        for z in world.zones:
            if z.geometry:
                if z.geometry.type == "Point":
                    zlon, zlat = z.geometry.coordinates
                elif z.geometry.type == "Polygon" and z.geometry.coordinates:
                    ring = z.geometry.coordinates[0]
                    zlon = sum(p[0] for p in ring[:-1]) / max(1, len(ring) - 1)
                    zlat = sum(p[1] for p in ring[:-1]) / max(1, len(ring) - 1)
                else:
                    zlon, zlat = ref_lon, ref_lat
                dx = (lon - zlon) * 111320.0 * math.cos(math.radians(lat))
                dy = (lat - zlat) * 110540.0
                dist = math.hypot(dx, dy)
            elif z.x_m is not None and z.y_m is not None and ref_lat != 0.0:
                dx = (lon - ref_lon) * 111320.0 * math.cos(math.radians(lat)) - z.x_m
                dy = (lat - ref_lat) * 110540.0 - z.y_m
                dist = math.hypot(dx, dy)
            else:
                dist = float("inf")

            if dist < min_dist:
                min_dist = dist
                best_zone_id = z.zone_id

        if best_zone_id is not None and min_dist <= max_distance_m:
            new_payload = ev.payload.model_copy(update={"zone_id": best_zone_id})
            updated_events.append(ev.model_copy(update={"payload": new_payload}))
        else:
            updated_events.append(ev)

    return updated_events
