"""Simulator parameters and score weights.

SimParams are the *uncertain* inputs (spread multiplier, compliance, background
traffic, ...). They are sampled per run so a strategy is judged across many
plausible worlds, not one. `variant` selects a structurally different model
(different spread law and departure behaviour); variant "B" is meant to be
held out of training and used only for evaluation.
"""

from enum import StrEnum

from pydantic import Field

from pivot.schemas.common import PivotModel

SIM_VERSION = "0.1.0"
DT_MIN = 5  # time step, minutes


class SimVariant(StrEnum):
    A = "A"  # wind-biased elliptical spread, logistic departures
    B = "B"  # more isotropic spread, slower/lumpier departures, lower road speeds
    C = "C"  # cosine-law spread, log-normal departures, slow roads: HELD OUT, never used for labels


class SimParams(PivotModel):
    variant: SimVariant = SimVariant.A
    horizon_min: int = Field(default=480, ge=60, le=2880)

    # fire
    base_ros_mpm: float = Field(default=9.0, gt=0, description="Head rate of spread at reference conditions, m/min")
    spread_multiplier: float = Field(default=1.0, gt=0)
    spread_noise_sigma: float = Field(default=0.15, ge=0)
    wind_dir_offset_deg: float = 0.0
    wind_speed_factor: float = Field(default=1.0, gt=0)
    wind_shift_deg_per_hr: float = Field(default=0.0, description="Wind direction rotates by this much per hour (broadens the burned area)")
    ignition_delay_min: float = Field(default=45.0, ge=0, description="Time for the fire to reach the settlement in its ignition zone")
    crew_suppression_gain: float = Field(default=0.12, ge=0, description="Fractional slow-down per crew, diminishing")

    # people
    persons_per_vehicle: float = Field(default=2.4, gt=0)
    free_speed_kmh: float = Field(default=30.0, gt=0)
    background_traffic: float = Field(default=0.2, ge=0, le=0.9, description="Share of road capacity used by non-evacuees")
    compliance: float = Field(default=0.85, ge=0, le=1)
    alert_delay_min: float = Field(default=10.0, ge=0)
    no_alert_delay_min: float = Field(default=35.0, ge=0)
    departure_spread_min: float = Field(default=25.0, gt=0)

    # consequences
    p_casualty_stay: float = Field(default=0.45, ge=0, le=1)
    p_casualty_road: float = Field(default=0.35, ge=0, le=1)
    injured_per_casualty: float = Field(default=2.0, ge=0)


class ScoreWeights(PivotModel):
    """Configuration, not model output. All components are normalised to [0, 1] before weighting."""

    weights_id: str = "default_v1"
    protected: float = 1.0
    casualties: float = 3.0
    resources: float = 0.2
    infrastructure: float = 0.3
    recovery: float = 0.2
    evacuation_time: float = 0.2
    disruption: float = 0.15  # penalty for evacuating people the fire never reaches


DEFAULT_WEIGHTS = ScoreWeights()

# Relative cost of deploying one unit of each resource type (for the resource_consumption metric).
RESOURCE_UNIT_COST: dict[str, float] = {
    "fire_crew": 1.0,
    "ambulance": 1.0,
    "bus": 0.5,
    "helicopter": 4.0,
    "air_tanker": 6.0,
    "police_unit": 0.8,
}
