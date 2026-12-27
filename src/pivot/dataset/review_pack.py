"""Expert review pack: a readable sample of the dataset for human domain review.

    python -m pivot.dataset.review_pack data/mix_v2 --n 24

Writes REVIEW_PACK.md: stratified examples (task x difficulty tier x real/synthetic) shown in plain
English with the simulator's measured outcome and a rubric. This is the human-validation step that
numbers alone cannot replace: have the co-guide (or a domain practitioner) score a sample and record
their ratings; disagreement with the labels is a finding to act on.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from pivot.baselines import alert_only, nearest_shelter_all_now
from pivot.scenarios.provider import get_scenario
from pivot.schemas.strategy import DeployResource, EvacuateZone, IssueAlert, OpenShelter, PlanProposal, SetRoadRule
from pivot.sim import SimVariant, evaluate_robust

RUBRIC = """**Rubric (score each 1-5; add comments):**
- World plausibility: does this town/situation look realistic (layout, population, shelters, weather)?
- Plan reasonableness: would an emergency planner consider this plan sensible?
- Safety concerns: anything dangerous, impossible or missing (e.g. a vulnerable zone left last)?
- Would you change the order, timing or shelter choice? How?
"""


def _zone(world, zid: str) -> str:
    z = next(z for z in world.zones if z.zone_id == zid)
    return f"{z.name} ({zid}, pop {z.population:,})"


def describe_plan(world, plan: PlanProposal) -> list[str]:
    roads = {r.road_id: (r.name or r.road_id) for r in world.roads}
    out = []
    for a in sorted(plan.actions, key=lambda a: a.start_min):
        t = f"t+{a.start_min:>3} min"
        if isinstance(a, EvacuateZone):
            route = " -> ".join(roads.get(r, r) for r in a.route_road_ids)
            out.append(f"- {t}: evacuate **{_zone(world, a.zone_id)}** to shelter {a.shelter_id} via {route}")
        elif isinstance(a, IssueAlert):
            out.append(f"- {t}: issue **{a.level.value}** alert to {', '.join(a.zone_ids[:6])}{' ...' if len(a.zone_ids) > 6 else ''}")
        elif isinstance(a, SetRoadRule):
            out.append(f"- {t}: set **{roads.get(a.road_id, a.road_id)}** to {a.rule.value}")
        elif isinstance(a, DeployResource):
            out.append(f"- {t}: deploy {a.quantity} x {a.resource_id} to {a.target_zone_id}")
        elif isinstance(a, OpenShelter):
            out.append(f"- {t}: open shelter {a.shelter_id}")
    return out


def describe_world(world) -> list[str]:
    w = world.weather
    ign = [z for z in world.zones if z.hazard_severity > 0]
    pop = sum(z.population for z in world.zones)
    blocked = [r.name or r.road_id for r in world.roads if r.status.value == "blocked"]
    return [
        f"- {len(world.zones)} zones, population {pop:,}; {len(world.shelters)} shelters (capacity {sum(s.capacity for s in world.shelters):,}); {len(world.hospitals)} hospitals",
        f"- Weather: wind {w.wind_speed_ms:.1f} m/s from {w.wind_dir_deg:.0f} deg, temp {w.temp_c:.0f} C, humidity {w.rel_humidity_pct:.0f}%, fuel moisture {w.fuel_moisture_pct:.1f}%",
        f"- Fire starts in: {', '.join(_zone(world, z.zone_id) for z in ign)}",
        f"- Blocked roads: {', '.join(blocked) if blocked else 'none'}",
    ]


def outcome(world, params, plan, seed) -> str:
    parts = []
    for v in SimVariant:
        e = evaluate_robust(world, plan, plan_id="rp", params=params.model_copy(update={"variant": v}), n_runs=8, base_seed=seed)
        parts.append(f"{v.value}: score {e.robust_score:+.2f}, casualties ~{e.mean_casualties:,.0f}, protected ~{e.mean_protected:,.0f}")
    return " | ".join(parts)


def build_pack(folder: str | Path, n: int = 24, seed: int = 0) -> str:
    d = Path(folder)
    rl = {r["id"]: r for r in (json.loads(line) for line in (d / "rl_train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())}
    sft = [json.loads(line) for line in (d / "sft_train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    plan_rows = [r for r in sft if r["task"] == "plan" and r["id"] in rl]
    groups: dict[tuple, list] = defaultdict(list)
    for r in plan_rows:
        groups[(r.get("tier"), r["family"].startswith("real:"))].append(r)
    rng = np.random.default_rng(seed)
    picks = []
    keys = sorted(groups, key=str)
    while len(picks) < n and any(groups.values()):
        for k in keys:
            if groups[k] and len(picks) < n:
                picks.append(groups[k].pop(int(rng.integers(0, len(groups[k])))))
    L = ["# Expert review pack", "", f"Dataset `{d.name}`. {len(picks)} plan examples, stratified by difficulty tier and real vs synthetic world.", "",
         "The 'label' is the plan the pipeline chose. For comparison, two simple plans are shown with the same measured outcomes. Outcomes are simulator results (variants A, B and held-out C), **not real-world predictions**.", "", RUBRIC, "---"]
    for i, r in enumerate(picks, 1):
        row = rl[r["id"]]
        sc = get_scenario(row["family"], row["seed"])
        plan = PlanProposal.model_validate_json(r["messages"][-1]["content"])
        base = {"Alert only": alert_only(sc.world, sc.params), "Nearest shelter, leave now": nearest_shelter_all_now(sc.world, sc.params)}
        L += [f"## Example {i}: {row['family']} (tier: {r.get('tier')}, id `{r['id']}`)", "", "**Situation**", *describe_world(sc.world), "",
              f"**Label plan** ({json.loads(r['meta_json'])['source']})", *describe_plan(sc.world, plan), "", f"Outcome: {outcome(sc.world, sc.params, plan, row['seed'])}", ""]
        for name, p in base.items():
            if p is not None:
                L.append(f"Comparison, {name}: {outcome(sc.world, sc.params, p, row['seed'])}")
        L += ["", "Reviewer scores: world __/5, plan __/5, safety __/5. Comments:", "", "---"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args()
    text = build_pack(a.folder, a.n)
    (Path(a.folder) / "REVIEW_PACK.md").write_text(text, encoding="utf-8")
    print(f"wrote {Path(a.folder) / 'REVIEW_PACK.md'} ({a.n} examples)")


if __name__ == "__main__":
    main()
