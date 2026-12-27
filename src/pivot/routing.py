"""Shortest-path routing over the road graph (roads are two-way). Built on networkx."""

import networkx as nx

from pivot.schemas.events import RoadStatus
from pivot.schemas.world import WorldState


def _graph(world: WorldState, avoid_blocked: bool, banned: set[str]) -> nx.MultiGraph:
    g = nx.MultiGraph()
    g.add_nodes_from(z.zone_id for z in world.zones)
    for r in world.roads:
        if r.from_zone_id is None or r.to_zone_id is None or r.road_id in banned:
            continue
        if avoid_blocked and r.status is RoadStatus.BLOCKED:
            continue
        g.add_edge(r.from_zone_id, r.to_zone_id, key=r.road_id, length=r.length_m)
    return g


def shortest_route(
    world: WorldState,
    origin: str,
    destination: str,
    *,
    avoid_blocked: bool = True,
    zone_penalty: dict[str, float] | None = None,
    banned_roads: set[str] | None = None,
) -> list[str] | None:
    """Road ids from origin zone to destination zone, or None if unreachable.

    `zone_penalty` adds metres of cost for entering a zone (steers routes away from
    zones the fire reaches early).
    """
    if origin == destination:
        return None
    penalty = zone_penalty or {}
    g = _graph(world, avoid_blocked, banned_roads or set())

    def cost(u: str, v: str, edges: dict) -> float:  # u = current node, v = node being entered
        return min(e["length"] for e in edges.values()) + penalty.get(v, 0.0)

    try:
        nodes = nx.dijkstra_path(g, origin, destination, weight=cost)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None
    route = []
    for a, b in zip(nodes, nodes[1:]):
        edges = g.get_edge_data(a, b)
        route.append(min(edges, key=lambda k: edges[k]["length"]))
    return route


def route_length_m(world: WorldState, route: list[str]) -> float:
    by_id = {r.road_id: r for r in world.roads}
    return sum(by_id[r].length_m for r in route)
