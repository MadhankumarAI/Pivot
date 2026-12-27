"""OpenStreetMap (OSM) / Overpass ingest adapter and topology extractor.

Extracts real-world road networks, shelters, hospitals, and community boundaries
from OSM Overpass JSON or GeoJSON exports.

Provides:
  * Metric planar projection (equirectangular centering around bbox)
  * Spatial partitioning into discrete simulation zones
  * Inter-zone road graph extraction with highway capacity mapping
  * Facility extraction (shelters from schools/community centres, hospitals from clinics)
"""

import json
import math
from collections import defaultdict
from typing import Any

from pivot.schemas.common import Point, Polygon
from pivot.schemas.events import FacilityStatus, RoadStatus
from pivot.schemas.world import Hospital, Resource, ResourceType, RoadEdge, Shelter, Zone

# Road capacity (vehicles per hour) by OSM highway tag
HIGHWAY_CAPACITY_VPH = {
    "motorway": 2000,
    "trunk": 1600,
    "primary": 1200,
    "secondary": 800,
    "tertiary": 600,
    "unclassified": 400,
    "residential": 350,
    "service": 200,
}

# Amenity capacity defaults if not tagged in OSM
SHELTER_CAPACITY_DEFAULT = {
    "shelter": 300,
    "community_centre": 600,
    "school": 800,
    "sports_centre": 1200,
    "townhall": 400,
}


def project_equirectangular(lon: float, lat: float, lon0: float, lat0: float) -> tuple[float, float]:
    """Convert (lon, lat) to planar metric coordinates (x_m, y_m) relative to (lon0, lat0)."""
    rad = math.pi / 180.0
    r_earth = 6371000.0  # Earth radius in meters
    x_m = (lon - lon0) * rad * r_earth * math.cos(lat0 * rad)
    y_m = (lat - lat0) * rad * r_earth
    return round(x_m, 1), round(y_m, 1)


def unproject_equirectangular(x_m: float, y_m: float, lon0: float, lat0: float) -> tuple[float, float]:
    """Convert planar metric coordinates (x_m, y_m) back to (lon, lat)."""
    rad = math.pi / 180.0
    r_earth = 6371000.0
    lat = lat0 + (y_m / r_earth) / rad
    lon = lon0 + (x_m / (r_earth * math.cos(lat0 * rad))) / rad
    return round(lon, 6), round(lat, 6)


class OsmNetworkExtractor:
    """Extracts zones, roads, shelters, and hospitals from OSM Overpass JSON data."""

    def __init__(self, n_zones_target: int = 12, default_pop_per_zone: int = 800) -> None:
        self.n_zones_target = max(4, min(36, n_zones_target))
        self.default_pop_per_zone = default_pop_per_zone

    def parse_overpass(self, data: dict[str, Any] | str) -> dict[str, Any]:
        """Parse raw Overpass JSON (or string) and produce world components."""
        if isinstance(data, str):
            doc = json.loads(data)
        else:
            doc = data

        elements = doc.get("elements", [])
        nodes: dict[int, dict[str, Any]] = {}
        ways: list[dict[str, Any]] = []

        for elem in elements:
            etype = elem.get("type")
            if etype == "node":
                nodes[elem["id"]] = elem
            elif etype == "way":
                ways.append(elem)

        if not nodes:
            raise ValueError("Overpass document contains no nodes")

        # Compute bounding box and centroid
        lats = [n["lat"] for n in nodes.values()]
        lons = [n["lon"] for n in nodes.values()]
        min_lat, max_lat = min(lats), max(lats)
        min_lon, max_lon = min(lons), max(lons)
        lat0 = (min_lat + max_lat) / 2.0
        lon0 = (min_lon + max_lon) / 2.0

        # Project all nodes to (x_m, y_m)
        proj_nodes: dict[int, tuple[float, float]] = {}
        for nid, n in nodes.items():
            proj_nodes[nid] = project_equirectangular(n["lon"], n["lat"], lon0, lat0)

        # Partition bounding area into a grid of zones
        zones = self._create_grid_zones(min_lon, max_lon, min_lat, max_lat, lon0, lat0)
        zone_by_id = {z.zone_id: z for z in zones}

        # Associate nodes to zones
        node_to_zone: dict[int, str] = {}
        for nid, (xm, ym) in proj_nodes.items():
            node_to_zone[nid] = self._find_closest_zone(xm, ym, zones)

        # Extract road edges from ways tagged with highway
        roads = self._extract_roads(ways, proj_nodes, node_to_zone)

        # Extract shelters and hospitals
        shelters, hospitals = self._extract_facilities(elements, proj_nodes, zones)

        # Seed initial resources at zones with shelters or central zones
        resources = self._seed_resources(zones, shelters)

        return {
            "zones": tuple(zones),
            "roads": tuple(roads),
            "shelters": tuple(shelters),
            "hospitals": tuple(hospitals),
            "resources": tuple(resources),
            "bbox": (min_lon, min_lat, max_lon, max_lat),
            "center": (lon0, lat0),
        }

    def _create_grid_zones(
        self, min_lon: float, max_lon: float, min_lat: float, max_lat: float, lon0: float, lat0: float
    ) -> list[Zone]:
        # Choose grid dimensions nx, ny close to target
        nx = max(2, int(round(math.sqrt(self.n_zones_target * 1.2))))
        ny = max(2, int(round(self.n_zones_target / nx)))
        
        dx_deg = (max_lon - min_lon) / nx if nx > 0 else 0.01
        dy_deg = (max_lat - min_lat) / ny if ny > 0 else 0.01

        zones: list[Zone] = []
        zid_num = 1
        for iy in range(ny):
            for ix in range(nx):
                z_min_lon = min_lon + ix * dx_deg
                z_max_lon = z_min_lon + dx_deg
                z_min_lat = min_lat + iy * dy_deg
                z_max_lat = z_min_lat + dy_deg
                
                c_lon = (z_min_lon + z_max_lon) / 2.0
                c_lat = (z_min_lat + z_max_lat) / 2.0
                xm, ym = project_equirectangular(c_lon, c_lat, lon0, lat0)

                # Create polygon geometry
                poly_coords = (
                    (
                        (z_min_lon, z_min_lat),
                        (z_max_lon, z_min_lat),
                        (z_max_lon, z_max_lat),
                        (z_min_lon, z_max_lat),
                        (z_min_lon, z_min_lat),
                    ),
                )

                zone_id = f"Z{zid_num:02d}"
                name = f"Sector {zone_id} ({ix},{iy})"
                pop = int(self.default_pop_per_zone * (0.6 + 0.8 * ((ix * 7 + iy * 13) % 10) / 10.0))

                zones.append(
                    Zone(
                        zone_id=zone_id,
                        name=name,
                        x_m=xm,
                        y_m=ym,
                        geometry=Polygon(coordinates=poly_coords),
                        population=pop,
                        vulnerable_population=int(pop * 0.12),
                    )
                )
                zid_num += 1

        return zones

    def _find_closest_zone(self, xm: float, ym: float, zones: list[Zone]) -> str:
        best_id = zones[0].zone_id
        min_d = float("inf")
        for z in zones:
            d = math.hypot(xm - z.x_m, ym - z.y_m)
            if d < min_d:
                min_d = d
                best_id = z.zone_id
        return best_id

    def _extract_roads(
        self, ways: list[dict[str, Any]], proj_nodes: dict[int, tuple[float, float]], node_to_zone: dict[int, str]
    ) -> list[RoadEdge]:
        # Aggregate road segments between distinct zones
        edge_connections: dict[tuple[str, str], list[tuple[float, int, str]]] = defaultdict(list)

        for way in ways:
            tags = way.get("tags", {})
            hw = tags.get("highway")
            if not hw or hw not in HIGHWAY_CAPACITY_VPH:
                continue

            vph = HIGHWAY_CAPACITY_VPH[hw]
            name = tags.get("name") or tags.get("ref") or f"{hw.capitalize()} Road"
            wnodes = way.get("nodes", [])
            if len(wnodes) < 2:
                continue

            # Trace through consecutive nodes
            for i in range(len(wnodes) - 1):
                n1, n2 = wnodes[i], wnodes[i + 1]
                if n1 not in proj_nodes or n2 not in proj_nodes:
                    continue
                z1, z2 = node_to_zone.get(n1), node_to_zone.get(n2)
                if not z1 or not z2:
                    continue

                x1, y1 = proj_nodes[n1]
                x2, y2 = proj_nodes[n2]
                seg_len = math.hypot(x2 - x1, y2 - y1)

                if z1 != z2:
                    key = (min(z1, z2), max(z1, z2))
                    edge_connections[key].append((seg_len, vph, name))

        roads: list[RoadEdge] = []
        r_num = 1
        for (z1, z2), segs in edge_connections.items():
            tot_len = sum(s[0] for s in segs)
            avg_cap = int(sum(s[1] for s in segs) / len(segs))
            rep_name = segs[0][2]
            road_id = f"R{r_num:03d}"
            roads.append(
                RoadEdge(
                    road_id=road_id,
                    name=f"{rep_name} ({z1}-{z2})",
                    from_zone_id=z1,
                    to_zone_id=z2,
                    length_m=max(100.0, round(tot_len, 1)),
                    capacity_vph=max(300, avg_cap),
                    status=RoadStatus.OPEN,
                )
            )
            r_num += 1

        # Fallback: if grid zones have disconnected neighbors, connect immediate adjacent zones
        return roads or self._fallback_grid_roads(node_to_zone, proj_nodes)

    def _fallback_grid_roads(self, node_to_zone: dict[int, str], proj_nodes: dict[int, tuple[float, float]]) -> list[RoadEdge]:
        # Minimal connecting network if ways did not span across zone boundaries
        all_zones = sorted(list(set(node_to_zone.values())))
        roads = []
        for i in range(len(all_zones) - 1):
            roads.append(
                RoadEdge(
                    road_id=f"R_fb_{i+1:02d}",
                    name=f"Main Link ({all_zones[i]}-{all_zones[i+1]})",
                    from_zone_id=all_zones[i],
                    to_zone_id=all_zones[i + 1],
                    length_m=2500.0,
                    capacity_vph=800,
                    status=RoadStatus.OPEN,
                )
            )
        return roads

    def _extract_facilities(
        self, elements: list[dict[str, Any]], proj_nodes: dict[int, tuple[float, float]], zones: list[Zone]
    ) -> tuple[list[Shelter], list[Hospital]]:
        shelters: list[Shelter] = []
        hospitals: list[Hospital] = []
        sh_num = 1
        hosp_num = 1

        for elem in elements:
            tags = elem.get("tags", {})
            amenity = tags.get("amenity")
            if not amenity:
                continue

            # Determine coordinates
            if elem.get("type") == "node":
                lon, lat = elem.get("lon"), elem.get("lat")
            elif elem.get("type") == "way" and elem.get("nodes"):
                first_nid = elem["nodes"][0]
                if first_nid in proj_nodes:
                    xm, ym = proj_nodes[first_nid]
                    zone_id = self._find_closest_zone(xm, ym, zones)
                    lon, lat = None, None
                else:
                    continue
            else:
                continue

            if lon is not None and lat is not None:
                xm, ym = project_equirectangular(lon, lat, (zones[0].geometry.coordinates[0][0][0] if zones[0].geometry else 0), (zones[0].geometry.coordinates[0][0][1] if zones[0].geometry else 0))
                zone_id = self._find_closest_zone(xm, ym, zones)

            if amenity in SHELTER_CAPACITY_DEFAULT:
                cap_tag = tags.get("capacity")
                try:
                    cap = int(cap_tag) if cap_tag else SHELTER_CAPACITY_DEFAULT[amenity]
                except ValueError:
                    cap = SHELTER_CAPACITY_DEFAULT[amenity]
                shelters.append(
                    Shelter(
                        shelter_id=f"SHELTER_{sh_num:02d}",
                        zone_id=zone_id,
                        capacity=max(100, cap),
                        occupancy=0,
                        status=FacilityStatus.OPEN,
                    )
                )
                sh_num += 1

            elif amenity in ("hospital", "clinic"):
                beds_tag = tags.get("beds")
                try:
                    beds = int(beds_tag) if beds_tag else (80 if amenity == "hospital" else 25)
                except ValueError:
                    beds = 50
                hospitals.append(
                    Hospital(
                        hospital_id=f"HOSP_{hosp_num:02d}",
                        zone_id=zone_id,
                        beds_total=beds,
                        beds_available=int(beds * 0.4),
                        status=FacilityStatus.OPEN,
                    )
                )
                hosp_num += 1

        # Guarantee at least one shelter exists
        if not shelters:
            shelters.append(
                Shelter(
                    shelter_id="SHELTER_01",
                    zone_id=zones[-1].zone_id,
                    capacity=1200,
                    occupancy=0,
                    status=FacilityStatus.OPEN,
                )
            )

        return shelters, hospitals

    def _seed_resources(self, zones: list[Zone], shelters: list[Shelter]) -> list[Resource]:
        """Seed plausible initial emergency resources at designated zones."""
        resources: list[Resource] = []
        primary_zone = shelters[0].zone_id if shelters else zones[0].zone_id
        secondary_zone = zones[len(zones) // 2].zone_id

        resources.append(
            Resource(
                resource_id="CREW_01",
                resource_type=ResourceType.FIRE_CREW,
                quantity=8,
                location_zone_id=primary_zone,
            )
        )
        resources.append(
            Resource(
                resource_id="BUS_01",
                resource_type=ResourceType.BUS,
                quantity=15,
                location_zone_id=primary_zone,
            )
        )
        resources.append(
            Resource(
                resource_id="AMB_01",
                resource_type=ResourceType.AMBULANCE,
                quantity=6,
                location_zone_id=secondary_zone,
            )
        )
        resources.append(
            Resource(
                resource_id="HELI_01",
                resource_type=ResourceType.HELICOPTER,
                quantity=2,
                location_zone_id=primary_zone,
            )
        )
        return resources
