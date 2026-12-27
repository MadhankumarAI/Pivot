"""The council: several planners compete, the simulator decides, saving lives comes first.

The fine-tuned model's plan is one candidate. Rule-based planners, the min-cost-flow optimiser and a simulator-guided
search are the challengers. Every plan passes the same validator, then runs in the same perturbed worlds. The plan with
the fewest expected casualties wins; the normal plan score only breaks near-ties. (The normal score alone is not used:
it charges for unnecessary evacuation, and was seen to swap a plan for a deadlier one.)

Selection uses simulator variants A and B only. C is measured afterwards and reported, never used to choose.
The search here has moves the dataset's `search_refine` does not (alternative routes, helicopters, airlift). It is kept
separate so the training labels stay reproducible.

Same world, plan and seed always give the same answer.
"""

import math
import time
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import Any

import networkx as nx
import numpy as np

from pivot.airlift import airlift_waves
from pivot.baselines import _eta, alert_only, eta_staged, nearest_shelter_all_now
from pivot.or_baseline import or_assignment
from pivot.schemas.events import FacilityStatus, RoadStatus
from pivot.schemas.quality import Issue, IssueCode, Severity
from pivot.schemas.strategy import AirliftZone, DeployResource, EvacuateZone, PlanProposal, SetRoadRule
from pivot.schemas.world import ResourceType, WorldState
from pivot.sim.engine import simulate
from pivot.sim.evaluator import perturb, score_outcome
from pivot.sim.params import DEFAULT_WEIGHTS, SimParams, SimVariant
from pivot.validation import proposal_issues

SELECT = (SimVariant.A, SimVariant.B)
SEARCH_RUNS = 3  # perturbed worlds per variant while searching
CONFIRM_RUNS = 12  # perturbed worlds per variant for the final decision and the numbers shown
CONFIRM_SEED = 20_000
SCORE_TIE_BREAK = 0.002
FINALISTS = 6
MIN_GAIN = 0.01  # share of the model's casualties a challenger must save before it replaces the model's plan
MAX_ROUTES = 6
POLISH_OPTIONS = 5  # ways to leave tried per zone in the final sweep
THREAT_HORIZON_MIN = 480

LABELS = {
    "model": ("Fine-tuned model", "model"),
    "alert": ("Alert only", "rules"),
    "nearest": ("Nearest shelter, all at once", "rules"),
    "eta": ("Staged by fire arrival", "rules"),
    "or_eta": ("Optimiser, staged", "optimiser"),
    "or_now": ("Optimiser, leave now", "optimiser"),
    "search": ("Simulator-guided search", "search"),
}


@dataclass
class Candidate:
    id: str
    plan: PlanProposal
    issues: list[Issue] = field(default_factory=list)
    casualties: dict[str, float] = field(default_factory=dict)
    search_value: float = -math.inf

    @property
    def ok(self) -> bool:
        return not any(i.severity is Severity.ERROR for i in self.issues)

    @property
    def selection_casualties(self) -> float:
        return (self.casualties["A"] + self.casualties["B"]) / 2


@dataclass
class Explored:
    plan: PlanProposal
    casualties: float  # mean over the search's A and B draws
    accepted: bool


@dataclass
class CouncilResult:
    winner: Candidate
    candidates: list[Candidate]
    explored: list[Explored]
    plans_tested: int
    sims_run: int
    seconds: float
    cut_off_zones: list[str]
    reasons: list[str]


def block_roads(world: WorldState, road_ids: list[str] | tuple[str, ...]) -> WorldState:
    """The same world with these roads physically blocked."""
    if not road_ids:
        return world
    known = {r.road_id for r in world.roads}
    unknown = sorted(set(road_ids) - known)
    if unknown:
        raise ValueError(f"unknown road ids: {', '.join(unknown)}")
    dead = set(road_ids)
    return world.model_copy(update={"roads": tuple(r.model_copy(update={"status": RoadStatus.BLOCKED}) if r.road_id in dead else r for r in world.roads)})


def check(plan: PlanProposal, world: WorldState, blocked: tuple[str, ...] = ()) -> list[Issue]:
    """The normal validator, plus: a road blocked by hand stays blocked.

    The validator lets a plan reopen a blocked road with a road rule (clearing an incident). That must not undo a block
    the operator has just placed.
    """
    issues = proposal_issues(plan, world)
    seen = {(i.path, i.code) for i in issues}
    for n, a in enumerate(plan.actions):
        if isinstance(a, EvacuateZone):
            for j, r in enumerate(a.route_road_ids):
                path = f"/actions/{n}/route_road_ids/{j}"
                if r in blocked and (path, IssueCode.ROUTE_BLOCKED) not in seen:
                    issues.append(Issue(code=IssueCode.ROUTE_BLOCKED, severity=Severity.ERROR, path=path, message=f"{r} is blocked and cannot be reopened by the plan", entity_id=r))
    return issues


class _Bench:
    """Runs plans over a fixed set of perturbed worlds, so every plan faces the same fires."""

    def __init__(self, world: WorldState, params: SimParams, base_seed: int, runs: int) -> None:
        self.world, self.sims = world, 0
        self.draws: dict[SimVariant, list[tuple[SimParams, int, dict[Any, dict[str, float]]]]] = {}
        for v in SimVariant:  # same recipe as evaluate_robust, so its numbers match for equal seed and runs
            p = params.model_copy(update={"variant": v})
            self.draws[v] = [(perturb(p, np.random.default_rng(base_seed * 1_000_003 + k)), base_seed * 1_000_003 + k, {}) for k in range(runs)]

    def run(self, plan: PlanProposal, v: SimVariant) -> tuple[float, float]:
        cas, scores = [], []
        for p, s, fires in self.draws[v]:
            o = simulate(self.world, plan, p, s, arrival_cache=fires)
            cas.append(o.casualties)
            scores.append(score_outcome(self.world, o, p, DEFAULT_WEIGHTS)[1])
        self.sims += len(cas)
        return float(np.mean(cas)), float(np.mean(scores))


def typical_draw(world: WorldState, params: SimParams, plans: list[PlanProposal], seed: int) -> tuple[SimParams, int]:
    """The one run to replay on screen: of the decision's own runs on the scenario's simulator, the one where every
    plan lands closest to its average. Chosen by closeness to the averages, so it favours neither side."""
    bench = _Bench(world, params, seed + CONFIRM_SEED, CONFIRM_RUNS)
    draws = bench.draws[params.variant]
    cas = np.array([[simulate(world, x, p, s, arrival_cache=fires).casualties for x in plans] for p, s, fires in draws])
    p, s, _ = draws[int(np.argmin(np.abs(cas - cas.mean(axis=0)).sum(axis=1)))]
    return p, s


def _value(casualties: float, score: float, pop: float) -> float:
    return -casualties / pop + SCORE_TIE_BREAK * score


class _Routes:
    """Up to MAX_ROUTES simple routes per (zone, shelter), shortest first, never over a blocked road."""

    def __init__(self, world: WorldState) -> None:
        self.g = nx.Graph()
        self.g.add_nodes_from(z.zone_id for z in world.zones)
        for r in world.roads:
            if r.from_zone_id is None or r.to_zone_id is None or r.status is RoadStatus.BLOCKED or r.from_zone_id == r.to_zone_id:
                continue
            old = self.g.get_edge_data(r.from_zone_id, r.to_zone_id)
            if old is None or r.length_m < old["length"]:
                self.g.add_edge(r.from_zone_id, r.to_zone_id, length=r.length_m, road=r.road_id)
        self.cache: dict[tuple[str, str], list[list[str]]] = {}

    def get(self, a: str, b: str) -> list[list[str]]:
        if (a, b) not in self.cache:
            out: list[list[str]] = []
            if a != b and nx.has_path(self.g, a, b):
                for nodes in islice(nx.shortest_simple_paths(self.g, a, b, weight="length"), MAX_ROUTES):
                    if len(nodes) <= 21:
                        out.append([self.g[x][y]["road"] for x, y in zip(nodes, nodes[1:])])
            self.cache[(a, b)] = out
        return self.cache[(a, b)]


def threatened_zones(world: WorldState, params: SimParams) -> dict[str, float]:
    return {z: t for z, t in _eta(world, params).items() if 0 <= t < THREAT_HORIZON_MIN}


def cut_off_zones(world: WorldState, params: SimParams) -> list[str]:
    """Threatened zones with no open road route to an open shelter outside the zone."""
    routes = _Routes(world)
    homes = {s.zone_id for s in world.shelters if s.status is FacilityStatus.OPEN}
    return sorted(z for z in threatened_zones(world, params) if not any(h != z and nx.has_path(routes.g, z, h) for h in homes))


class _Search:
    """Simulated annealing over executable plans."""

    def __init__(self, world: WorldState, params: SimParams, blocked: tuple[str, ...], routes: _Routes) -> None:
        self.w, self.blocked, self.routes = world, blocked, routes
        self.shelters = [s for s in world.shelters if s.status is FacilityStatus.OPEN and s.capacity > s.occupancy]
        self.crews = [r for r in world.resources if r.resource_type is ResourceType.FIRE_CREW and r.quantity > 0]
        self.helis = [r for r in world.resources if r.resource_type is ResourceType.HELICOPTER and r.quantity > 0]
        self.length = {r.road_id: r.length_m for r in world.roads}
        self.eta = threatened_zones(world, params)
        self.threat = {z.zone_id: float(z.population) for z in world.zones if z.zone_id in self.eta}
        cut = set(cut_off_zones(world, params))
        # people roads cannot reach are the airlift's first job
        self.air_weight = {z: n * (6.0 if z in cut else 1.0) for z, n in self.threat.items()}

    def _pick(self, rng: np.random.Generator, weights: dict[str, float]) -> str | None:
        keys = [k for k, v in weights.items() if v > 0]
        if not keys:
            return None
        p = np.array([weights[k] for k in keys])
        return keys[int(rng.choice(len(keys), p=p / p.sum()))]

    def _route(self, rng: np.random.Generator, zone: str, shelter: Any, not_this: list[str] | None = None) -> list[str] | None:
        opts = [r for r in self.routes.get(zone, shelter.zone_id) if r != not_this]
        return opts[min(len(opts) - 1, int(rng.geometric(0.45)) - 1)] if opts else None

    def build(self, actions: list[dict[str, Any]]) -> PlanProposal | None:
        moved = [a["zone_id"] for a in actions if a["type"] in ("evacuate_zone", "airlift_zone")]
        warn = list(dict.fromkeys([*moved, *self.eta]))[:50]
        used = {r for a in actions if a["type"] == "evacuate_zone" for r in a["route_road_ids"]}
        rest = [a for a in actions if a["type"] != "issue_alert" and not (a["type"] == "set_road_rule" and a["road_id"] not in used)]
        if warn:
            rest.insert(0, {"type": "issue_alert", "action_id": "ALERT", "start_min": 0, "zone_ids": warn, "level": "order"})
        count: dict[str, int] = {}
        final = []
        for a in rest:  # tidy, unique, stable ids
            p = {"evacuate_zone": "E", "airlift_zone": "H", "deploy_resource": "D", "set_road_rule": "R", "open_shelter": "O", "issue_alert": "A"}[a["type"]]
            count[p] = count.get(p, 0) + 1
            final.append({**a, "action_id": f"{p}{count[p]}"})
        try:
            plan = PlanProposal.model_validate({"rationale": "Built by testing changes to the best plan in the simulator and keeping those that saved lives.", "strategy_name": "Simulator-guided search", "assumptions": [], "actions": final})
        except ValueError:
            return None
        return plan if not any(i.severity is Severity.ERROR for i in check(plan, self.w, self.blocked)) else None

    def options(self, cur: PlanProposal, zone: str) -> list[PlanProposal]:
        """Every simple way to change one zone's road evacuation: its nearest shelters, leaving now."""
        acts = [a.model_dump(mode="json") for a in cur.actions if not (isinstance(a, EvacuateZone) and a.zone_id == zone)]
        near = []
        for s in self.shelters:
            for r in self.routes.get(zone, s.zone_id)[:2]:
                near.append((sum(self.length[x] for x in r), s.shelter_id, r))
        out = []
        for _, sid, r in sorted(near)[:POLISH_OPTIONS]:
            p = self.build([*acts, {"type": "evacuate_zone", "action_id": "x", "start_min": 0, "zone_id": zone, "shelter_id": sid, "route_road_ids": r}])
            if p is not None and p.actions != cur.actions:
                out.append(p)
        return out

    def propose(self, rng: np.random.Generator, cur: PlanProposal) -> PlanProposal | None:
        acts = [a.model_dump(mode="json") for a in cur.actions]
        ev = [i for i, a in enumerate(acts) if a["type"] == "evacuate_zone"]
        move = str(rng.choice(["shift", "now", "shelter", "reroute", "stop", "add", "crew", "rule", "air"], p=[0.12, 0.05, 0.12, 0.17, 0.04, 0.16, 0.09, 0.09, 0.16]))
        if move == "shift" and ev:
            i = int(rng.choice(ev))
            acts[i]["start_min"] = int(np.clip(acts[i]["start_min"] + rng.choice([-60, -30, -15, -5, 5, 15, 30]), 0, 360))
        elif move == "now" and ev:
            for i in ev:
                acts[i]["start_min"] = 0
        elif move == "shelter" and ev and len(self.shelters) > 1:
            i = int(rng.choice(ev))
            s = self.shelters[int(rng.integers(len(self.shelters)))]
            r = self._route(rng, acts[i]["zone_id"], s)
            if r:
                acts[i].update(shelter_id=s.shelter_id, route_road_ids=r)
        elif move == "reroute" and ev:
            i = int(rng.choice(ev))
            s = next((s for s in self.shelters if s.shelter_id == acts[i]["shelter_id"]), None)
            r = self._route(rng, acts[i]["zone_id"], s, acts[i]["route_road_ids"]) if s else None
            if r:
                acts[i]["route_road_ids"] = r
        elif move == "stop" and ev:
            acts.pop(int(rng.choice(ev)))
        elif move == "add" and self.shelters:
            done = {acts[i]["zone_id"] for i in ev}
            z = self._pick(rng, {k: (self.threat.get(k, 0.0) or 0.1 * v.population) for k, v in ((q.zone_id, q) for q in self.w.zones) if k not in done})
            s = self.shelters[int(rng.integers(len(self.shelters)))]
            r = self._route(rng, z, s) if z else None
            if r:
                acts.append({"type": "evacuate_zone", "action_id": "x", "start_min": int(rng.choice([0, 0, 0, 15, 45])), "zone_id": z, "shelter_id": s.shelter_id, "route_road_ids": r})
        elif move == "crew" and self.crews:
            res = self.crews[int(rng.integers(len(self.crews)))]
            acts = [a for a in acts if not (a["type"] == "deploy_resource" and a["resource_id"] == res.resource_id)]
            z = self._pick(rng, self.threat)
            if z and rng.random() < 0.85:
                acts.append({"type": "deploy_resource", "action_id": "x", "start_min": 0, "resource_id": res.resource_id, "quantity": int(rng.integers(1, res.quantity + 1)), "target_zone_id": z})
        elif move == "rule" and ev:
            rid = str(rng.choice(sorted({r for i in ev for r in acts[i]["route_road_ids"]})))
            had = [a for a in acts if a["type"] == "set_road_rule" and a["road_id"] == rid]
            acts = [a for a in acts if a not in had]
            if not had or rng.random() < 0.4:
                acts.append({"type": "set_road_rule", "action_id": "x", "start_min": 0, "road_id": rid, "rule": str(rng.choice(["evacuation_only", "contraflow"]))})
        elif move == "air" and self.helis:
            res = self.helis[int(rng.integers(len(self.helis)))]
            acts = [a for a in acts if a.get("resource_id") != res.resource_id]
            z = self._pick(rng, self.air_weight)
            if z and rng.random() < 0.6 and self.shelters:
                taken = {a["zone_id"] for a in acts if a["type"] == "airlift_zone"}
                s = self.shelters[int(rng.integers(len(self.shelters)))]
                if z not in taken and s.zone_id != z:
                    acts.append({"type": "airlift_zone", "action_id": "x", "start_min": 0, "zone_id": z, "shelter_id": s.shelter_id, "resource_id": res.resource_id, "quantity": res.quantity})
            elif z and rng.random() < 0.85:
                acts.append({"type": "deploy_resource", "action_id": "x", "start_min": 0, "resource_id": res.resource_id, "quantity": res.quantity, "target_zone_id": z})
        else:
            return None
        plan = self.build(acts)
        return None if plan is None or plan.actions == cur.actions else plan


def convene(world: WorldState, params: SimParams, model_plan: PlanProposal | None, *, seed: int, blocked: tuple[str, ...] = (), iters: int = 110) -> CouncilResult:
    """`world` already has `blocked` applied. `iters` is the number of changes tried from each of the two best starts."""
    t0 = time.perf_counter()
    pop = float(sum(z.population for z in world.zones)) or 1.0
    bench = _Bench(world, params, seed + 10_000, SEARCH_RUNS)

    def quick(plan: PlanProposal) -> tuple[float, float]:
        r = [bench.run(plan, v) for v in SELECT]
        cas = float(np.mean([x[0] for x in r]))
        return cas, _value(cas, float(np.mean([x[1] for x in r])), pop)

    makers = {
        "alert": alert_only,
        "nearest": nearest_shelter_all_now,
        "eta": eta_staged,
        "or_eta": or_assignment,
        "or_now": lambda w, p: or_assignment(w, p, start_mode="now"),
    }
    cands: list[Candidate] = [] if model_plan is None else [Candidate("model", model_plan)]
    for name, fn in makers.items():
        plan = fn(world, params)
        if plan is not None:
            cands.append(Candidate(name, plan))
    explored: list[Explored] = []
    for c in cands:
        c.issues = check(c.plan, world, blocked)
        if c.ok:
            cas, c.search_value = quick(c.plan)
            explored.append(Explored(c.plan, cas, False))
    valid = sorted((c for c in cands if c.ok), key=lambda c: -c.search_value)
    if not valid:
        raise ValueError("no executable plan exists for this world")

    # ---- search from the two best starts
    search = _Search(world, params, blocked, _Routes(world))
    pool: list[tuple[float, PlanProposal]] = []
    tested = len(explored)
    memo: dict[Any, tuple[float, float]] = {}
    for start_no, start in enumerate(valid[:2]):
        rng = np.random.default_rng([seed, 4141, start_no])
        cur, cur_v = start.plan, start.search_value
        best_v = cur_v
        temp0 = 0.004
        for it in range(iters):
            cand = search.propose(rng, cur)
            if cand is None:
                continue
            fresh = cand.actions not in memo
            if fresh:
                memo[cand.actions] = quick(cand)
                tested += 1
            cas, v = memo[cand.actions]
            temp = temp0 * (1.0 - it / iters)
            take = v > cur_v or (temp > 0 and rng.random() < math.exp((v - cur_v) / temp))
            if fresh:
                explored.append(Explored(cand, cas, bool(take)))
            if take:
                cur, cur_v = cand, v
                if v > best_v + 1e-9:
                    best_v = v
                    pool.append((v, cand))

    # ---- final sweep: from the best plan found, try each zone's simplest ways out one by one. Random moves alone can miss
    # an obvious one, which shows up as "blocking a road made the plan better".
    cur_v, cur = max([(valid[0].search_value, valid[0].plan), *pool], key=lambda t: t[0])
    for z in sorted(world.zones, key=lambda q: (search.eta.get(q.zone_id, 1e9), -q.population, q.zone_id)):
        for cand in search.options(cur, z.zone_id):
            if cand.actions in memo:
                continue
            memo[cand.actions] = cas, v = quick(cand)
            tested += 1
            better = v > cur_v + 1e-9
            explored.append(Explored(cand, cas, better))
            if better:
                cur, cur_v = cand, v
                pool.append((v, cand))

    # ---- final decision on fresh worlds the search never saw
    final = _Bench(world, params, seed + CONFIRM_SEED, CONFIRM_RUNS)
    value: dict[int, float] = {}

    def confirm(c: Candidate) -> None:
        r = {v: final.run(c.plan, v) for v in SELECT}
        c.casualties = {v.value: r[v][0] for v in SELECT}
        value[id(c)] = _value(c.selection_casualties, (r[SELECT[0]][1] + r[SELECT[1]][1]) / 2, pop)

    for c in valid:
        confirm(c)
    pool.sort(key=lambda t: -t[0])
    found = [Candidate("search", p) for _, p in pool[: FINALISTS // 2]]
    for c in found:
        confirm(c)
    if found:
        best_found = max(found, key=lambda c: value[id(c)])
        cands.append(best_found)
        valid.append(best_found)
    ceiling = next((c.selection_casualties for c in valid if c.id == "model"), math.inf)
    # Replacing the model needs a real gain: a lead inside the simulator's own noise is not a reason to overrule it.
    allowed = [c for c in valid if c.id == "model" or c.selection_casualties <= ceiling * (1 - MIN_GAIN)]
    winner = max(allowed, key=lambda c: (value[id(c)], c.id == "model"))

    winner = _prune(winner, world, params, blocked, final, confirm, value, pop, cands)
    for c in cands:  # report only: the held-out simulator never influences the choice
        if c.ok:
            c.casualties["C"] = final.run(c.plan, SimVariant.C)[0]
    model = next((c for c in cands if c.id == "model"), None)
    return CouncilResult(
        winner=winner,
        candidates=cands,
        explored=explored,
        plans_tested=tested,
        sims_run=bench.sims + final.sims,
        seconds=time.perf_counter() - t0,
        cut_off_zones=cut_off_zones(world, params),
        reasons=explain(world, params, winner, model, blocked),
    )


def _prune(winner: Candidate, world: WorldState, params: SimParams, blocked: tuple[str, ...], final: _Bench, confirm: Any, value: dict[int, float], pop: float, cands: list[Candidate]) -> Candidate:
    """Drop actions that save nobody, so the plan shown has no decoration left over from the search."""
    if winner.id != "search":
        return winner
    cur = winner
    for a in list(cur.plan.actions):
        if a.type == "issue_alert" or a not in cur.plan.actions or len(cur.plan.actions) <= 1:
            continue
        plan = cur.plan.model_copy(update={"actions": tuple(x for x in cur.plan.actions if x is not a)})
        if any(i.severity is Severity.ERROR for i in check(plan, world, blocked)):
            continue
        trial = replace(cur, plan=plan, casualties={})
        confirm(trial)
        if value[id(trial)] >= value[id(cur)] and trial.selection_casualties <= cur.selection_casualties + 1e-9:
            cur = trial
    if cur is not winner:
        cands[next(i for i, c in enumerate(cands) if c is winner)] = cur
    return cur


# --------------------------------------------------------------------------------- plain-English reasons


def _names(world: WorldState) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    zones = {z.zone_id: z.name or z.zone_id for z in world.zones}
    roads = {r.road_id: f"{r.name} ({r.road_id})" if r.name else r.road_id for r in world.roads}
    shelters = {s.shelter_id: f"shelter {s.shelter_id} in {zones[s.zone_id]}" for s in world.shelters}
    return zones, roads, shelters


def _via(roads: dict[str, str], route: tuple[str, ...]) -> str:
    return " then ".join(roads.get(r, r) for r in route[:3]) + (f" and {len(route) - 3} more" if len(route) > 3 else "")


def explain(world: WorldState, params: SimParams, winner: Candidate, model: Candidate | None, blocked: tuple[str, ...] = ()) -> list[str]:
    """What the winner does that the model's plan did not. Every sentence is read off the two plans."""
    zones, roads, shelters = _names(world)
    pops = {z.zone_id: z.population for z in world.zones}
    eta = threatened_zones(world, params)
    cut = set(cut_off_zones(world, params))
    out: list[str] = []
    if winner.id == "model":
        return ["The model's own plan won: no challenger saved more people."]
    w_ev = {a.zone_id: a for a in winner.plan.actions if isinstance(a, EvacuateZone)}
    m_ev = {a.zone_id: a for a in model.plan.actions if isinstance(a, EvacuateZone)} if model else {}
    if model is not None and not model.ok:
        hit = sorted({r for a in m_ev.values() for r in a.route_road_ids if r in blocked})
        if hit:
            out.append(f"The model's plan drives over {', '.join(roads[r] for r in hit)}, which is now blocked, so it was rejected.")
        else:
            out.append("The model's plan failed validation, so it could not be used.")
    for z, a in sorted(w_ev.items(), key=lambda kv: eta.get(kv[0], 1e9)):
        when = "immediately" if a.start_min == 0 else f"at minute {a.start_min}"
        old = m_ev.get(z)
        if old is None:
            threat = f"the fire is forecast there at minute {eta[z]:.0f}" if z in eta else "the forecast does not reach it, but a wind or speed change could"
            out.append(f"Evacuates {zones[z]} ({pops[z]:,} people) {when} by {_via(roads, a.route_road_ids)}; {threat}. The model left it in place.")
        elif old.route_road_ids != a.route_road_ids:
            why = "the shelter changes to " + shelters[a.shelter_id] if old.shelter_id != a.shelter_id else "same shelter"
            out.append(f"Sends {zones[z]} by {_via(roads, a.route_road_ids)} instead of {_via(roads, old.route_road_ids)}; {why}.")
        elif old.start_min != a.start_min:
            out.append(f"Moves {zones[z]} out {when} instead of at minute {old.start_min}.")
    for z in sorted(set(m_ev) - set(w_ev)):
        out.append(f"Does not evacuate {zones[z]} by road; the model did, and in testing this plan lost fewer people overall.")
    for a in winner.plan.actions:
        if isinstance(a, AirliftZone):
            n = min(pops[a.zone_id], sum(v.seats for v in airlift_waves(world, a, params.horizon_min) if v.pickup_min < eta.get(a.zone_id, 1e9)))
            road = "It has no open road to a shelter elsewhere. " if a.zone_id in cut else ""
            out.append(f"Airlifts up to {n:,} of {pops[a.zone_id]:,} people from {zones[a.zone_id]} to {shelters[a.shelter_id]} before the fire is due, most vulnerable first. {road}".strip())
    m_dep = {(a.resource_id, a.target_zone_id) for a in model.plan.actions if isinstance(a, DeployResource)} if model else set()
    kinds = {r.resource_id: r.resource_type for r in world.resources}
    for a in winner.plan.actions:
        if isinstance(a, DeployResource) and (a.resource_id, a.target_zone_id) not in m_dep:
            heli = kinds[a.resource_id] is ResourceType.HELICOPTER
            unit = ("helicopter" if heli else kinds[a.resource_id].value.replace("_", " ")) + ("s" if a.quantity != 1 else "")
            out.append(f"Sends {a.quantity} {unit} to {'drop water at' if heli else 'slow the fire at'} {zones[a.target_zone_id]}.")
    m_rules = {(a.road_id, a.rule) for a in model.plan.actions if isinstance(a, SetRoadRule)} if model else set()
    rules = [a for a in winner.plan.actions if isinstance(a, SetRoadRule) and (a.road_id, a.rule) not in m_rules]
    for a in rules[:3]:
        out.append(f"Makes {roads[a.road_id]} {'evacuation traffic only' if a.rule.value == 'evacuation_only' else 'one-way outbound (contraflow)' if a.rule.value == 'contraflow' else a.rule.value}.")
    if not out:
        out.append("The two plans take the same kind of actions; this one lost fewer people in testing.")
    return out
