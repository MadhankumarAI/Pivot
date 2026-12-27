"""Noisy English report benchmark: does extraction + gate behave safely?

Generates messy reports from a world's ground truth (typos, partial names,
hedges, missing locations, negations, chatter), runs extract -> gate, and
reports the numbers that matter:

  wrong_accept_rate   accepted with the WRONG entity, or chatter accepted. Must be ~0.
  clear_accept_rate   unambiguous full-name reports that were accepted correctly
  ambiguous_handled   partial/no-location reports that were NOT accepted (asked/provisional)
  junk_reject_rate    chatter rejected
  negation_ask_rate   all-clear claims that triggered confirmation
  location ECE        is "0.8 probability" right about 80% of the time?

The generator knows the answer, so this works as a regression test for any
extractor (rules today, a fine-tuned model later) that implements `extract`.

Run: python -m pivot.nlp.bench --scenarios 30 --reports 20
"""

import argparse
import json
from dataclasses import dataclass

import numpy as np

from pivot.nlp.extractor import extract
from pivot.nlp.gate import decide
from pivot.nlp.gazetteer import Gazetteer
from pivot.scenarios import Family, generate_scenario
from pivot.schemas.claims import ClaimStatus
from pivot.schemas.world import WorldState

SEV_WORDS = {"low": ["small", "minor", "just started", "tiny"], "mid": ["spreading", "growing", "moderate"], "high": ["big", "large", "major", "huge", "out of control", "raging"]}
HEDGES = ["I think ", "maybe ", "not sure but ", "unconfirmed: ", ""]
JUNK = ["thanks, stay safe", "Is there any update?", "what is the weather like today", "ok received", "can someone call me back"]


@dataclass
class Report:
    text: str
    gold_type: str  # hazard | road_status | shelter_status | junk
    gold_entity: str | None
    loc_mode: str  # full | partial | typo | none | junk
    negated: bool = False


def _typo(s: str, rng: np.random.Generator) -> str:
    if len(s) < 5:
        return s
    i = int(rng.integers(1, len(s) - 2))
    return s[:i] + s[i + 1] + s[i] + s[i + 2 :]


def _mention(name: str, mode: str, rng: np.random.Generator) -> str:
    if mode == "partial":
        return name.split()[0]
    if mode == "typo":
        return _typo(name, rng)
    return name


def make_reports(world: WorldState, n: int, rng: np.random.Generator) -> list[Report]:
    out: list[Report] = []
    shelters = {s.shelter_id: next(z.name for z in world.zones if z.zone_id == s.zone_id) for s in world.shelters}
    for _ in range(n):
        kind = rng.choice(["hazard", "hazard", "road_status", "shelter_status", "junk", "negated"], p=[0.3, 0.2, 0.2, 0.1, 0.1, 0.1])
        mode = str(rng.choice(["full", "partial", "typo", "none"], p=[0.5, 0.25, 0.15, 0.1]))
        hedge = str(rng.choice(HEDGES, p=[0.15, 0.1, 0.05, 0.05, 0.65]))
        sev = str(rng.choice(list(SEV_WORDS)))
        word = str(rng.choice(SEV_WORDS[sev]))
        if kind == "junk":
            out.append(Report(str(rng.choice(JUNK)), "junk", None, "junk"))
        elif kind in ("hazard", "negated"):
            z = world.zones[int(rng.integers(0, len(world.zones)))]
            loc = _mention(z.name, mode, rng)
            if kind == "negated":
                text = f"No fire near {loc} now, it is out."
                out.append(Report(text, "hazard", z.zone_id, mode, negated=True))
            else:
                tpl = str(rng.choice(["{h}fire near {loc}, looks {w}.", "{h}Smoke and flames around {loc} - {w}", "{loc}: wildfire spotted, {w}", "{h}there is a {w} fire close to {loc}"]))
                text = tpl.format(h=hedge, loc=loc, w=word) if mode != "none" else f"{hedge}smoke visible and getting worse, {word}, send help"
                out.append(Report(text, "hazard", z.zone_id if mode != "none" else None, mode))
        elif kind == "road_status":
            named = [r for r in world.roads if r.name]
            r = named[int(rng.integers(0, len(named)))]
            loc = _mention(r.name, mode, rng)
            tpl = str(rng.choice(["{loc} is blocked", "tree down on {loc}, road closed", "{h}{loc} impassable", "bridge washed out on {loc}"]))
            text = tpl.format(h=hedge, loc=loc) if mode != "none" else "road is blocked, nobody can get through"
            out.append(Report(text, "road_status", r.road_id if mode != "none" else None, mode))
        else:
            sid = str(rng.choice(list(shelters)))
            loc = _mention(shelters[sid], mode, rng)
            text = f"{loc} shelter is full" if mode != "none" else "the shelter is full"
            out.append(Report(text, "shelter_status", sid if mode != "none" else None, mode))
    return out


def _payload_entity(d) -> str | None:
    p = d.payload
    if p is None:
        return None
    return getattr(p, "zone_id", None) or getattr(p, "road_id", None) or getattr(p, "shelter_id", None)


def evaluate(extractor=extract, scenarios: int = 30, reports_per: int = 20, seed: int = 0) -> dict:
    fams = list(Family)
    rows = []
    for i in range(scenarios):
        sc = generate_scenario(fams[i % len(fams)], seed * 1000 + i)
        gaz = Gazetteer.from_world(sc.world)
        rng = np.random.default_rng([seed, i, 31])
        for rep in make_reports(sc.world, reports_per, rng):
            claims = extractor(rep.text, gaz, "b")
            claim = claims[0]
            d = decide(sc.world, claim)
            ent = _payload_entity(d)
            top = claim.location_candidates[0] if claim.location_candidates else None
            rows.append((rep, claim, d, ent, top))

    def rate(num: int, den: int) -> float | None:
        return round(num / den, 4) if den else None

    real = [r for r in rows if r[0].gold_type != "junk"]
    accepted = [r for r in rows if r[2].status is ClaimStatus.ACCEPTED]
    wrong_accept = [r for r in accepted if r[0].gold_type == "junk" or r[3] != r[0].gold_entity or r[0].negated]
    clear = [r for r in rows if r[0].loc_mode in ("full", "typo") and r[0].gold_type != "junk" and not r[0].negated]
    amb = [r for r in rows if r[0].loc_mode in ("partial", "none") and r[0].gold_type != "junk" and not r[0].negated]
    junk = [r for r in rows if r[0].gold_type == "junk"]
    neg = [r for r in rows if r[0].negated]
    type_ok = sum(1 for r in real if r[1].claim_type.value == r[0].gold_type)
    loc_rows = [r for r in rows if r[0].gold_entity and r[4] is not None and r[0].gold_type != "junk"]
    top1 = sum(1 for r in loc_rows if r[4].entity_id == r[0].gold_entity or (r[0].gold_type == "shelter_status" and r[4].entity_id in (r[0].gold_entity,)))

    # calibration of the top-candidate probability
    bins = np.linspace(0, 1, 6)
    ece, n_cal = 0.0, len(loc_rows)
    for lo, hi in zip(bins[:-1], bins[1:]):
        b = [r for r in loc_rows if lo <= r[4].probability < hi or (hi == 1.0 and r[4].probability == 1.0)]
        if b:
            acc = sum(1 for r in b if r[4].entity_id == r[0].gold_entity) / len(b)
            conf = sum(r[4].probability for r in b) / len(b)
            ece += len(b) / n_cal * abs(acc - conf)

    status_counts = {s.value: sum(1 for r in rows if r[2].status is s) for s in ClaimStatus}
    return {
        "reports": len(rows),
        "status_counts": status_counts,
        "wrong_accept_rate": rate(len(wrong_accept), len(rows)),
        "wrong_accepts_of_accepted": rate(len(wrong_accept), len(accepted)),
        "clear_accept_rate": rate(sum(1 for r in clear if r[2].status is ClaimStatus.ACCEPTED and r[3] == r[0].gold_entity), len(clear)),
        "ambiguous_not_accepted_rate": rate(sum(1 for r in amb if r[2].status is not ClaimStatus.ACCEPTED), len(amb)),
        "junk_reject_rate": rate(sum(1 for r in junk if r[2].status is ClaimStatus.REJECTED), len(junk)),
        "negation_ask_rate": rate(sum(1 for r in neg if r[2].status is ClaimStatus.NEEDS_CLARIFICATION), len(neg)),
        "claim_type_accuracy": rate(type_ok, len(real)),
        "location_top1_accuracy": rate(top1, len(loc_rows)),
        "location_ece": round(ece, 4) if n_cal else None,
        "ask_rate": rate(status_counts["needs_clarification"], len(rows)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", type=int, default=30)
    ap.add_argument("--reports", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(json.dumps(evaluate(scenarios=a.scenarios, reports_per=a.reports, seed=a.seed), indent=2))


if __name__ == "__main__":
    main()


