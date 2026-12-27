"""Model view: the compact, deterministic text the strategy model reads.

The same function is used to build training data and at inference. Fixed
field order, fixed units, stable ids. Includes the deterministic fire-arrival
forecast (what a forecast tool would return) per zone.

A token budget is enforced by the dataset builder. Estimates use a
conservative chars-per-token ratio; pass a real tokenizer's `count` function
to `count_tokens` for exact numbers (the builder CLI accepts --tokenizer).
"""

import json
import math
from collections.abc import Callable

from pivot.schemas.strategy import PlanProposal
from pivot.schemas.world import WorldState

SYSTEM_PROMPT = (
    "[TASK:plan] You are Pivot, a wildfire response planner. Read the situation and propose ONE evacuation and resource "
    "plan as JSON matching the provided schema. Think in `rationale` first, then give `assumptions` (facts the "
    "plan relies on) and `actions`. Use only ids listed in the situation. Respect shelter capacity, road status and "
    "resource counts. Times are minutes from now. The plan is tested by a simulator; a human makes the final decision."
)

CHARS_PER_TOKEN = 2.8  # conservative for id-heavy text; exact counts come from a real tokenizer


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def render_world(world: WorldState, fire_eta_min: dict[str, float], hide: frozenset[str] = frozenset()) -> str:
    """`hide` withholds aspects the agent must fetch with a tool: weather, roads, shelters, forecast."""
    w = world.weather
    if "weather" in hide:
        weather_line = "WEATHER <not loaded: call get_weather>"
    else:
        weather_line = None
    lines = [
        f"SITUATION {world.world_state_id} v{world.version} t={world.sim_time_min}min",
        f"WEATHER wind={w.wind_speed_ms:.1f}m/s from {w.wind_dir_deg:.0f}deg temp={w.temp_c:.0f}C rh={w.rel_humidity_pct:.0f}% fuel_moisture={w.fuel_moisture_pct:.0f}%"
        if None not in (w.wind_speed_ms, w.wind_dir_deg, w.temp_c, w.rel_humidity_pct, w.fuel_moisture_pct)
        else "WEATHER unknown",
        "ZONES id pop vulnerable fire_now fire_eta_min(-1=not within horizon)",
    ]
    for z in world.zones:
        eta = "?" if "forecast" in hide else f"{fire_eta_min.get(z.zone_id, -1):.0f}"
        lines.append(f"{z.zone_id} {z.population} {z.vulnerable_population} {int(z.hazard_severity > 0)} {eta}")
    lines.append("ROADS id from to length_m capacity_vph status")
    for r in world.roads:
        status = "?" if "roads" in hide else r.status.value
        lines.append(f"{r.road_id} {r.from_zone_id} {r.to_zone_id} {r.length_m:.0f} {r.capacity_vph} {status}")
    lines.append("SHELTERS id zone free_capacity status")
    for s in world.shelters:
        free, st = ("?", "?") if "shelters" in hide else (s.capacity - s.occupancy, s.status.value)
        lines.append(f"{s.shelter_id} {s.zone_id} {free} {st}")
    lines.append("HOSPITALS id zone beds_available status")
    for h in world.hospitals:
        lines.append(f"{h.hospital_id} {h.zone_id} {h.beds_available} {h.status.value}")
    lines.append("RESOURCES id type quantity zone")
    for r in world.resources:
        lines.append(f"{r.resource_id} {r.resource_type.value} {r.quantity} {r.location_zone_id}")
    if weather_line is not None:
        lines[1] = weather_line
    return "\n".join(lines)


def build_messages(world: WorldState, fire_eta_min: dict[str, float], hide: frozenset[str] = frozenset(), system: str | None = None) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system or SYSTEM_PROMPT},
        {"role": "user", "content": render_world(world, fire_eta_min, hide)},
    ]


def render_plan(proposal: PlanProposal) -> str:
    """Compact JSON, `rationale` first (field order follows the model definition)."""
    return json.dumps(proposal.model_dump(mode="json"), separators=(",", ":"))


def count_tokens(messages: list[dict[str, str]], target: str, counter: Callable[[str], int] | None = None) -> int:
    counter = counter or estimate_tokens
    return sum(counter(m["content"]) + 4 for m in messages) + counter(target)
