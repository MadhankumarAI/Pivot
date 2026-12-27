"""Weather ingest adapter for Open-Meteo and ERA5-Land weather data.

Ingests surface weather observations and hourly forecasts (JSON / CSV).
Normalizes parameters to canonical SI units:
  * wind speed (m/s)
  * wind direction (degrees, [0, 360))
  * temperature (°C)
  * relative humidity (%)
Calculates equilibrium fuel moisture content (%) using the Fosberg / Nelson equilibrium fuel moisture equation.
Emits CanonicalEvents with WeatherObservation payloads or updates WeatherState directly.
"""

import json
import math
from datetime import datetime, timezone
from typing import Any

from pivot.ingest.adapter import RawRecord
from pivot.schemas.common import Point, sha256_hex, utcnow
from pivot.schemas.events import (
    CanonicalEvent,
    Provenance,
    QualityFlag,
    RejectedEvent,
    RejectionCode,
    SourceRef,
    WeatherObservation,
)
from pivot.schemas.world import WeatherState

WEATHER_SOURCE_REF = SourceRef(
    source_id="open_meteo",
    kind="api",
    name="Open-Meteo Weather API",
    reliability=0.90,
)


def estimate_fuel_moisture_pct(temp_c: float | None, rel_humidity_pct: float | None) -> float:
    """Calculate 1-hour equilibrium fuel moisture percentage (EMC) using the Fosberg fire weather relation.
    
    Reference: Fosberg, M.A. (1978). Weather in wildland fire management: the fire weather index.
    """
    if temp_c is None or rel_humidity_pct is None:
        return 10.0  # Plausible default (moderate dry)

    t_f = temp_c * 9.0 / 5.0 + 32.0
    h = max(1.0, min(100.0, rel_humidity_pct))

    if h < 10.0:
        emc = 0.03229 + 0.281073 * h - 0.000578 * h * t_f
    elif h < 50.0:
        emc = 2.22749 + 0.160107 * h - 0.014784 * t_f
    else:
        emc = 21.0606 + 0.005565 * (h ** 2) - 0.00035 * h * t_f - 0.483199 * h

    return float(round(max(1.0, min(30.0, emc)), 1))


class WeatherAdapter:
    """Adapter for Open-Meteo, ERA5, and general surface weather feeds."""

    adapter_id = "weather_ingest_v1"
    version = "1.0.0"
    source = WEATHER_SOURCE_REF

    def __init__(self, source_ref: SourceRef | None = None) -> None:
        if source_ref:
            self.source = source_ref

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

        # Check if this is an Open-Meteo standard response
        if "current" in doc and isinstance(doc["current"], dict):
            return [self._convert_open_meteo_current(doc, raw)]
        
        # Check if hourly series
        if "hourly" in doc and isinstance(doc["hourly"], dict):
            return self._convert_open_meteo_hourly(doc, raw)

        # Direct dictionary observation
        if isinstance(doc, dict):
            return [self._convert_direct_dict(doc, raw, 0)]
        elif isinstance(doc, list):
            return [self._convert_direct_dict(d, raw, i) for i, d in enumerate(doc)]

        return [
            RejectedEvent(
                source_id=raw.source_id,
                raw_sha256=raw.sha256,
                code=RejectionCode.MALFORMED_RECORD,
                detail="unrecognized weather JSON structure",
                rejected_at=utcnow(),
            )
        ]

    def _convert_open_meteo_current(self, doc: dict[str, Any], raw: RawRecord) -> CanonicalEvent | RejectedEvent:
        curr = doc["current"]
        lat = doc.get("latitude")
        lon = doc.get("longitude")

        # Timestamp
        time_str = curr.get("time")
        try:
            observed_at = datetime.fromisoformat(time_str).replace(tzinfo=timezone.utc) if time_str else raw.received_at
        except Exception:
            observed_at = raw.received_at

        # Wind speed (Open-Meteo default is km/h or m/s based on query)
        wind_units = doc.get("current_units", {}).get("wind_speed_10m", "km/h")
        raw_speed = curr.get("wind_speed_10m")
        if raw_speed is not None:
            speed_ms = float(raw_speed) / 3.6 if "km" in str(wind_units).lower() else float(raw_speed)
        else:
            speed_ms = None

        wind_dir = curr.get("wind_direction_10m")
        wind_dir_deg = float(wind_dir) % 360.0 if wind_dir is not None else None

        temp_c = float(curr["temperature_2m"]) if curr.get("temperature_2m") is not None else None
        rh_pct = float(curr["relative_humidity_2m"]) if curr.get("relative_humidity_2m") is not None else None
        fuel_m = estimate_fuel_moisture_pct(temp_c, rh_pct)

        geom = Point(coordinates=(float(lon), float(lat))) if lat is not None and lon is not None else None

        event_id = f"ev_weather_{sha256_hex(f'{raw.source_id}:{raw.sha256}:current')[:24]}"
        payload = WeatherObservation(
            wind_speed_ms=round(speed_ms, 2) if speed_ms is not None else None,
            wind_dir_deg=round(wind_dir_deg, 1) if wind_dir_deg is not None else None,
            temp_c=round(temp_c, 1) if temp_c is not None else None,
            rel_humidity_pct=round(rh_pct, 1) if rh_pct is not None else None,
            fuel_moisture_pct=fuel_m,
        )

        return CanonicalEvent(
            event_id=event_id,
            source=self.source,
            observed_at=observed_at,
            received_at=raw.received_at,
            confidence=0.95,
            geometry=geom,
            payload=payload,
            provenance=Provenance(adapter_id=self.adapter_id, adapter_version=self.version, raw_sha256=raw.sha256),
        )

    def _convert_open_meteo_hourly(self, doc: dict[str, Any], raw: RawRecord) -> list[CanonicalEvent | RejectedEvent]:
        hourly = doc["hourly"]
        times = hourly.get("time", [])
        speeds = hourly.get("wind_speed_10m", [])
        dirs = hourly.get("wind_direction_10m", [])
        temps = hourly.get("temperature_2m", [])
        rhs = hourly.get("relative_humidity_2m", [])
        lat = doc.get("latitude")
        lon = doc.get("longitude")
        geom = Point(coordinates=(float(lon), float(lat))) if lat is not None and lon is not None else None

        wind_units = doc.get("hourly_units", {}).get("wind_speed_10m", "km/h")
        is_kmh = "km" in str(wind_units).lower()

        events: list[CanonicalEvent | RejectedEvent] = []
        for idx, t in enumerate(times):
            try:
                obs_at = datetime.fromisoformat(t).replace(tzinfo=timezone.utc)
            except Exception:
                obs_at = raw.received_at

            raw_s = speeds[idx] if idx < len(speeds) else None
            speed_ms = (float(raw_s) / 3.6 if is_kmh else float(raw_s)) if raw_s is not None else None

            raw_d = dirs[idx] if idx < len(dirs) else None
            wind_dir = float(raw_d) % 360.0 if raw_d is not None else None

            temp_c = float(temps[idx]) if idx < len(temps) and temps[idx] is not None else None
            rh_pct = float(rhs[idx]) if idx < len(rhs) and rhs[idx] is not None else None
            fuel_m = estimate_fuel_moisture_pct(temp_c, rh_pct)

            event_id = f"ev_weather_{sha256_hex(f'{raw.source_id}:{raw.sha256}:{idx}:{t}')[:24]}"
            payload = WeatherObservation(
                wind_speed_ms=round(speed_ms, 2) if speed_ms is not None else None,
                wind_dir_deg=round(wind_dir, 1) if wind_dir is not None else None,
                temp_c=round(temp_c, 1) if temp_c is not None else None,
                rel_humidity_pct=round(rh_pct, 1) if rh_pct is not None else None,
                fuel_moisture_pct=fuel_m,
            )

            events.append(
                CanonicalEvent(
                    event_id=event_id,
                    source=self.source,
                    observed_at=obs_at,
                    received_at=raw.received_at,
                    confidence=0.90,
                    geometry=geom,
                    payload=payload,
                    provenance=Provenance(adapter_id=self.adapter_id, adapter_version=self.version, raw_sha256=raw.sha256, record_index=idx),
                )
            )
        return events

    def _convert_direct_dict(self, d: dict[str, Any], raw: RawRecord, idx: int) -> CanonicalEvent | RejectedEvent:
        try:
            speed = float(d["wind_speed_ms"]) if "wind_speed_ms" in d else None
            wdir = float(d["wind_dir_deg"]) % 360.0 if "wind_dir_deg" in d else None
            temp = float(d["temp_c"]) if "temp_c" in d else None
            rh = float(d["rel_humidity_pct"]) if "rel_humidity_pct" in d else None
            fm = float(d["fuel_moisture_pct"]) if "fuel_moisture_pct" in d else estimate_fuel_moisture_pct(temp, rh)
            
            payload = WeatherObservation(
                wind_speed_ms=speed,
                wind_dir_deg=wdir,
                temp_c=temp,
                rel_humidity_pct=rh,
                fuel_moisture_pct=fm,
            )
            event_id = f"ev_weather_{sha256_hex(f'{raw.source_id}:{raw.sha256}:{idx}')[:24]}"
            return CanonicalEvent(
                event_id=event_id,
                source=self.source,
                observed_at=raw.received_at,
                received_at=raw.received_at,
                confidence=0.90,
                payload=payload,
                provenance=Provenance(adapter_id=self.adapter_id, adapter_version=self.version, raw_sha256=raw.sha256, record_index=idx),
            )
        except Exception as e:
            return RejectedEvent(
                source_id=raw.source_id,
                raw_sha256=raw.sha256,
                record_index=idx,
                code=RejectionCode.INVALID_VALUE,
                detail=f"failed to parse weather dict: {e}",
                rejected_at=utcnow(),
            )


def weather_state_from_event(event: CanonicalEvent) -> WeatherState:
    """Build a WeatherState model directly from a canonical weather event."""
    if not isinstance(event.payload, WeatherObservation):
        raise ValueError(f"expected WeatherObservation payload, got {type(event.payload)}")
    p = event.payload
    return WeatherState(
        wind_speed_ms=p.wind_speed_ms,
        wind_dir_deg=p.wind_dir_deg,
        temp_c=p.temp_c,
        rel_humidity_pct=p.rel_humidity_pct,
        fuel_moisture_pct=p.fuel_moisture_pct,
    )
