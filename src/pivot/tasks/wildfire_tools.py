"""The data tools the agent can call at inference, and that training transcripts are built from.

In production these handlers read live sources (weather API, road feed, shelter
registry, forecast model). Here they read a world state, which is exactly what
the simulator treats as ground truth. The registry, argument validation and
typed results are the real runtime components, not mocks.
"""

from pydantic import Field

from pivot.baselines import _eta
from pivot.schemas.common import PivotModel
from pivot.schemas.tools import ToolKind, ToolPayload
from pivot.schemas.world import WorldState
from pivot.sim import SimParams
from pivot.tools import ToolRegistry

TOOL_ORDER = ("get_weather", "get_road_status", "get_shelter_status", "get_fire_forecast")
ASPECT_OF_TOOL = {"get_weather": "weather", "get_road_status": "roads", "get_shelter_status": "shelters", "get_fire_forecast": "forecast"}
TOOL_OF_ASPECT = {v: k for k, v in ASPECT_OF_TOOL.items()}


class NoArgs(PivotModel):
    pass


class RoadArgs(PivotModel):
    road_ids: list[str] | None = Field(default=None, description="Only these roads; omit for all roads")


class WeatherResult(ToolPayload):
    wind_speed_ms: float | None
    wind_dir_deg: float | None
    temp_c: float | None
    rel_humidity_pct: float | None
    fuel_moisture_pct: float | None


class RoadResult(ToolPayload):
    roads: list[dict]


class ShelterResult(ToolPayload):
    shelters: list[dict]


class ForecastResult(ToolPayload):
    fire_eta_min: dict[str, float]


def make_registry(world: WorldState, params: SimParams, *, max_calls: int = 8) -> ToolRegistry:
    reg = ToolRegistry(max_calls_per_episode=max_calls, max_workers=2)
    w = world.weather

    reg.register(
        name="get_weather", description="Current wind, temperature, humidity and fuel moisture. Call when wind or fuel conditions are not loaded.",
        kind=ToolKind.DATA, args_model=NoArgs, result_model=WeatherResult, timeout_s=5,
        handler=lambda a: WeatherResult(wind_speed_ms=w.wind_speed_ms, wind_dir_deg=w.wind_dir_deg, temp_c=w.temp_c, rel_humidity_pct=w.rel_humidity_pct, fuel_moisture_pct=w.fuel_moisture_pct, source_ids=("weather",), confidence=0.9),
    )

    def roads(a: RoadArgs) -> RoadResult:
        want = set(a.road_ids) if a.road_ids else None
        return RoadResult(roads=[{"road_id": r.road_id, "status": r.status.value, "capacity_vph": r.capacity_vph} for r in world.roads if want is None or r.road_id in want], source_ids=("roads",), confidence=0.85)

    reg.register(name="get_road_status", description="Current status and capacity of roads. Call when road status shows '?'.", kind=ToolKind.DATA, args_model=RoadArgs, result_model=RoadResult, timeout_s=5, handler=roads)
    reg.register(
        name="get_shelter_status", description="Free capacity and open/closed/full status of every shelter. Call when shelter capacity shows '?'.",
        kind=ToolKind.DATA, args_model=NoArgs, result_model=ShelterResult, timeout_s=5,
        handler=lambda a: ShelterResult(shelters=[{"shelter_id": s.shelter_id, "free_capacity": s.capacity - s.occupancy, "status": s.status.value} for s in world.shelters], source_ids=("shelters",), confidence=0.85),
    )

    def forecast(a: NoArgs) -> ForecastResult:
        eta = _eta(world, params)
        return ForecastResult(fire_eta_min={z: (round(t) if t != float("inf") else -1) for z, t in eta.items()}, source_ids=("fire_forecast",), confidence=0.7)

    reg.register(name="get_fire_forecast", description="Forecast minutes until the fire front reaches each zone (-1 = not within the horizon). Call when fire_eta shows '?'.", kind=ToolKind.FORECAST, args_model=NoArgs, result_model=ForecastResult, timeout_s=10, handler=forecast)
    return reg


def openai_tools(reg: ToolRegistry) -> list[dict]:
    """Function declarations in the chat-template 'tools' format (OpenAI style, used by Qwen3)."""
    return [{"type": "function", "function": d} for d in reg.function_declarations()]

