"""Scenario generation from text: the model writes a small ScenarioSpec, code renders the world.

The LLM never writes a whole world (long, error-prone). It maps a description
("a dry valley town of about 15 zones, westerly wind at 9 m/s, one exit road
blocked...") to this spec; `scenario_from_spec` then builds a validated,
runnable scenario with the same generator the simulator already trusts.
"""

import math
from typing import Literal

import numpy as np
from pydantic import Field

from pivot.scenarios.generator import Family, Scenario, generate_scenario
from pivot.schemas.common import PivotModel
from pivot.schemas.events import FacilityStatus, RoadStatus

Compass = Literal["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
BEARING: dict[str, float] = {"N": 0.0, "NE": 45.0, "E": 90.0, "SE": 135.0, "S": 180.0, "SW": 225.0, "W": 270.0, "NW": 315.0}
MOISTURE = {"very_dry": 4.0, "dry": 7.0, "moderate": 11.0, "wet": 16.0}
POP_FACTOR = {"small": 0.4, "medium": 1.0, "large": 2.2}


class ScenarioSpec(PivotModel):
    family: Family
    n_zones: int = Field(ge=8, le=24)
    population: Literal["small", "medium", "large"]
    wind_speed_ms: float = Field(ge=0.0, le=20.0)
    wind_from: Compass
    fuel_moisture: Literal["very_dry", "dry", "moderate", "wet"]
    ignition_side: Compass
    blocked_roads: int = Field(ge=0, le=4)
    closed_shelters: int = Field(ge=0, le=2)


def scenario_from_spec(spec: ScenarioSpec, seed: int) -> Scenario:
    sc = generate_scenario(spec.family, seed, n_zones=spec.n_zones)
    rng = np.random.default_rng([seed, 5150])
    w = sc.world

    # ignition on the requested side: the zone furthest in that compass direction
    bearing = math.radians(BEARING[spec.ignition_side])
    ux, uy = math.sin(bearing), math.cos(bearing)  # y is north
    proj = [z.x_m * ux + z.y_m * uy for z in w.zones]
    ign = max(range(len(w.zones)), key=lambda i: proj[i])
    zones = tuple(
        z.model_copy(update={"hazard_severity": 0.8 if i == ign else 0.0, "population": max(30, int(z.population * POP_FACTOR[spec.population])), "vulnerable_population": int(max(30, int(z.population * POP_FACTOR[spec.population])) * 0.1)})
        for i, z in enumerate(w.zones)
    )
    roads = list(w.roads)
    for r in range(len(roads)):  # start from a clean network, then apply the requested blockages
        roads[r] = roads[r].model_copy(update={"status": RoadStatus.OPEN})
    for idx in rng.choice(len(roads), size=min(spec.blocked_roads, len(roads)), replace=False):
        roads[int(idx)] = roads[int(idx)].model_copy(update={"status": RoadStatus.BLOCKED})
    shelters = [s.model_copy(update={"status": FacilityStatus.OPEN}) for s in w.shelters]
    for idx in range(min(spec.closed_shelters, max(0, len(shelters) - 1))):
        shelters[idx] = shelters[idx].model_copy(update={"status": FacilityStatus.CLOSED})
    weather = w.weather.model_copy(update={"wind_speed_ms": spec.wind_speed_ms, "wind_dir_deg": BEARING[spec.wind_from], "fuel_moisture_pct": MOISTURE[spec.fuel_moisture]})
    world = w.model_copy(update={"zones": zones, "roads": tuple(roads), "shelters": tuple(shelters), "weather": weather, "scenario_id": f"spec-{seed}", "world_state_id": f"WS-spec-{seed}"})
    return sc.model_copy(update={"world": world, "scenario_id": f"spec-{seed}"})


# ----------------------------------------------------------- text for training pairs

_FAM = {
    Family.GRID_TOWN: ["a gridded town", "a well-connected town", "a town with many cross streets"],
    Family.VALLEY: ["a long valley settlement", "a valley town along a single main road", "a linear valley community"],
    Family.WUI_SPRAWL: ["a scattered wildland-urban sprawl", "clustered hillside villages", "a spread-out interface community"],
}
_POP = {"small": ["small", "sparsely populated", "low-population"], "medium": ["mid-sized", "moderately populated", "average-sized"], "large": ["large", "densely populated", "high-population"]}
_FUEL = {"very_dry": ["bone dry", "very dry", "parched"], "dry": ["dry", "fairly dry", "drying out"], "moderate": ["moderately moist", "average", "neither dry nor wet"], "wet": ["damp", "wet", "recently rained on"]}
_FROM = {"N": ["northerly", "from the north"], "NE": ["north-easterly", "from the north-east"], "E": ["easterly", "from the east"], "SE": ["south-easterly", "from the south-east"], "S": ["southerly", "from the south"], "SW": ["south-westerly", "from the south-west"], "W": ["westerly", "from the west"], "NW": ["north-westerly", "from the north-west"]}
_SIDE = {"N": "northern", "NE": "north-eastern", "E": "eastern", "SE": "south-eastern", "S": "southern", "SW": "south-western", "W": "western", "NW": "north-western"}


def describe(spec: ScenarioSpec, rng: np.random.Generator) -> str:
    """Several phrasings per field so the model learns meaning, not one template."""
    pick = lambda xs: xs[int(rng.integers(0, len(xs)))]  # noqa: E731
    wind_word = "light" if spec.wind_speed_ms < 4 else "moderate" if spec.wind_speed_ms < 9 else "strong" if spec.wind_speed_ms < 14 else "gale-force"
    parts = [
        f"{pick(['Picture', 'Consider', 'Set up', 'Simulate'])} {pick(_FAM[spec.family])} of about {spec.n_zones} zones, {pick(_POP[spec.population])}.",
        f"{pick(['Wind is', 'There is a', 'Expect'])} {pick(_FROM[spec.wind_from])} at {spec.wind_speed_ms:.0f} m/s ({wind_word}).",
        f"Vegetation is {pick(_FUEL[spec.fuel_moisture])}.",
        f"The fire starts on the {_SIDE[spec.ignition_side]} edge.",
    ]
    if spec.blocked_roads:
        parts.append(f"{spec.blocked_roads} road{'s are' if spec.blocked_roads > 1 else ' is'} already blocked.")
    if spec.closed_shelters:
        parts.append(f"{spec.closed_shelters} shelter{'s are' if spec.closed_shelters > 1 else ' is'} closed.")
    return " ".join(parts)


def random_spec(rng: np.random.Generator, families: tuple[Family, ...]) -> ScenarioSpec:
    compass = list(BEARING)
    return ScenarioSpec(
        family=families[int(rng.integers(0, len(families)))],
        n_zones=int(rng.integers(8, 25)),
        population=str(rng.choice(["small", "medium", "large"])),
        wind_speed_ms=float(int(rng.integers(1, 19))),
        wind_from=str(rng.choice(compass)),
        fuel_moisture=str(rng.choice(list(MOISTURE))),
        ignition_side=str(rng.choice(compass)),
        blocked_roads=int(rng.choice([0, 0, 1, 2, 3, 4])),
        closed_shelters=int(rng.choice([0, 0, 1, 2])),
    )
