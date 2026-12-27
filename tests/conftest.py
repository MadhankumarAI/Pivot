from datetime import datetime, timezone

import pytest

from pivot.schemas.common import Domain
from pivot.schemas.events import FacilityStatus, RoadStatus
from pivot.schemas.world import (
    Hospital,
    Resource,
    ResourceType,
    RoadEdge,
    Shelter,
    WorldState,
    Zone,
)

T0 = datetime(2026, 9, 3, 10, 30, tzinfo=timezone.utc)


@pytest.fixture
def world() -> WorldState:
    return WorldState(
        world_state_id="WS_001",
        scenario_id="SC_001",
        domain=Domain.WILDFIRE,
        version=0,
        as_of=T0,
        zones=(
            Zone(zone_id="ZONE_1", name="North", population=800, vulnerable_population=60),
            Zone(zone_id="ZONE_2", name="Centre", population=500),
            Zone(zone_id="ZONE_3", name="South", population=200),
        ),
        roads=(
            RoadEdge(road_id="ROAD_1", from_zone_id="ZONE_1", to_zone_id="ZONE_2", length_m=3000, capacity_vph=1200),
            RoadEdge(road_id="ROAD_2", from_zone_id="ZONE_2", to_zone_id="ZONE_3", length_m=2500, capacity_vph=900),
            RoadEdge(road_id="ROAD_15", from_zone_id="ZONE_1", to_zone_id="ZONE_3", length_m=6000, capacity_vph=600, status=RoadStatus.BLOCKED),
        ),
        shelters=(
            Shelter(shelter_id="SHELTER_1", zone_id="ZONE_3", capacity=1000, occupancy=100),
            Shelter(shelter_id="SHELTER_2", zone_id="ZONE_2", capacity=400, status=FacilityStatus.CLOSED),
        ),
        hospitals=(Hospital(hospital_id="HOSP_1", zone_id="ZONE_2", beds_total=100, beds_available=40),),
        resources=(
            Resource(resource_id="CREW_A", resource_type=ResourceType.FIRE_CREW, quantity=6, location_zone_id="ZONE_2"),
            Resource(resource_id="BUS_A", resource_type=ResourceType.BUS, quantity=10, location_zone_id="ZONE_2"),
        ),
    )
