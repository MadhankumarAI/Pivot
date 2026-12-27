"""English rule-based claim extractor (baseline, and the labeller for synthetic data).

Interface: `extract(text, gazetteer, claim_id) -> list[ExtractedClaim]`. A fine-tuned
model can implement the same interface later; the gate and benchmark do not care.

It handles: report type (hazard / road / shelter / chatter), negation ("fire is
out", "road is clear"), hedging ("maybe", "I think"), severity words and
numbers (hectares, acres, "level 3 of 5"), road/shelter status words, and
location via the gazetteer. Anything it cannot read is listed in `missing`.
"""

import re

from pivot.nlp.gazetteer import Gazetteer
from pivot.schemas.claims import ClaimType, ExtractedClaim
from pivot.schemas.common import EntityKind
from pivot.schemas.events import FacilityStatus, RoadStatus

FIRE = re.compile(r"\b(fire|fires|wildfire|blaze|flames?|burning|burnt|smoke|smoking|smoulder\w*|smolder\w*|embers?|inferno|spot fire)\b", re.I)
ROAD = re.compile(r"\b(road|route|highway|bridge|junction|crossing|lane|street|nh-?\d+|sh-?\d+|traffic|jam|jammed|tree down|landslide)\b", re.I)
SHELTER = re.compile(r"\b(shelter|relief camp|camp|school|hall|community centre|center)\b", re.I)
HOSPITAL = re.compile(r"\b(hospital|clinic|phc|ambulance)\b", re.I)
HEDGE = re.compile(r"\b(maybe|perhaps|possibly|i think|i guess|not sure|unconfirmed|rumou?r\w*|might|could be|seems|apparently|looks like|probably)\b", re.I)
NEG_FIRE = re.compile(r"\b(no fire|fire (?:is |has been |was )?(?:out|extinguished|put out|contained|over)|extinguished|put out|false alarm|not (?:a )?fire|under control)\b", re.I)
NEG_ROAD = re.compile(r"\b(not blocked|is clear|now clear|reopened|re-opened|open again|opened again|is open|now open|passable|cleared)\b", re.I)

ROAD_BLOCKED = re.compile(r"\b(blocked|closed|impassable|washed out|washed away|collapsed|cut off|fallen tree|tree down|landslide|caved in|no access|unusable)\b", re.I)
ROAD_CONGESTED = re.compile(r"\b(jam|jammed|congested|congestion|gridlock|crawling|barely moving|heavy traffic|standstill|slow)\b", re.I)
ROAD_RESTRICTED = re.compile(r"\b(one lane|single lane|partially|restricted|half closed)\b", re.I)
FAC_FULL = re.compile(r"\b(full|at capacity|overcrowded|packed|no space|no beds|overflowing|over capacity)\b", re.I)
FAC_CLOSED = re.compile(r"\b(closed|shut|locked|evacuated|not accepting|damaged)\b", re.I)
FAC_OPEN = re.compile(r"\b(open|accepting|has space|has room|available)\b", re.I)

SEV_WORDS: list[tuple[re.Pattern, float]] = [
    (re.compile(r"\b(out of control|raging|inferno|exploding|massive|huge|enormous|catastrophic|devastating|very large|rapidly spreading|racing)\b", re.I), 0.9),
    (re.compile(r"\b(big|large|major|serious|severe|intense|growing fast|fast.moving|crowning|heavy)\b", re.I), 0.7),
    (re.compile(r"\b(spreading|growing|moderate|medium|building|increasing|getting worse|worsening)\b", re.I), 0.5),
    (re.compile(r"\b(small|minor|little|tiny|just started|starting|beginning|spark|smouldering|smoldering|contained)\b", re.I), 0.2),
]
HA = re.compile(r"(\d+(?:\.\d+)?)\s*(hectares?|ha|acres?|sq\.? ?km|km2)\b", re.I)
LEVEL = re.compile(r"\b(?:severity|level|category|intensity)\s*[:=]?\s*(\d+)(?:\s*(?:/|of|out of)\s*(\d+))?", re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?;\n])\s+")


def _area_ha(value: float, unit: str) -> float:
    u = unit.lower()
    if u.startswith("acre"):
        return value * 0.4047
    if u in ("sq km", "sq. km", "sqkm", "sq.km", "km2"):
        return value * 100.0
    return value


def _sev_from_ha(ha: float) -> float:
    for limit, sev in ((1, 0.15), (10, 0.3), (50, 0.5), (200, 0.7)):
        if ha < limit:
            return sev
    return 0.9


def _classify(sentence: str) -> tuple[ClaimType, float]:
    fire, road, shelter, hosp = (bool(r.search(sentence)) for r in (FIRE, ROAD, SHELTER, HOSPITAL))
    if fire and not (road and not re.search(r"\b(fire|wildfire|blaze|flames?)\b", sentence, re.I)):
        return ClaimType.HAZARD, 0.9
    if road:
        return ClaimType.ROAD_STATUS, 0.85
    if hosp and not shelter:
        return ClaimType.HOSPITAL_STATUS, 0.8
    if shelter:
        return ClaimType.SHELTER_STATUS, 0.8
    if fire:
        return ClaimType.HAZARD, 0.6
    return ClaimType.OTHER, 0.1


def extract(text: str, gazetteer: Gazetteer, claim_id: str = "claim") -> list[ExtractedClaim]:
    sentences = [s.strip() for s in SENT_SPLIT.split(text.strip()) if s.strip()]
    claims: list[ExtractedClaim] = []
    carry_loc: tuple[str | None, tuple] = (None, ())
    for k, sent in enumerate(sentences):
        ctype, conf = _classify(sent)
        hedged = bool(HEDGE.search(sent))
        missing: list[str] = []
        flags: list[str] = []

        if ctype is ClaimType.OTHER:
            if claims and (HA.search(sent) or LEVEL.search(sent) or any(p.search(sent) for p, _ in SEV_WORDS)):
                ctype, conf = claims[-1].claim_type, 0.7  # a follow-up sentence about the same report
            else:
                claims.append(ExtractedClaim(claim_id=f"{claim_id}-{k}", claim_type=ClaimType.OTHER, text=sent, extraction_confidence=0.1))
                continue

        kinds: tuple[EntityKind, ...]
        if ctype is ClaimType.HAZARD:
            kinds = (EntityKind.ZONE,)
        elif ctype is ClaimType.ROAD_STATUS:
            kinds = (EntityKind.ROAD,)
        elif ctype is ClaimType.SHELTER_STATUS:
            kinds = (EntityKind.SHELTER,)
        else:
            kinds = (EntityKind.HOSPITAL,)

        loc_text, cands = gazetteer.best_in_text(sent, kinds)
        if not cands and carry_loc[0] is not None:
            loc_text, cands = carry_loc
            flags.append("location_from_previous_sentence")
        if cands:
            carry_loc = (loc_text, cands)
        else:
            missing.append("location")

        severity = sigma = None
        sev_ev = None
        area_ha = None
        sigma = 0.2
        m = HA.search(sent)
        if m:
            area_ha = _area_ha(float(m.group(1)), m.group(2))
            severity, sigma, sev_ev = _sev_from_ha(area_ha), 0.1, m.group(0)
        else:
            lv = LEVEL.search(sent)
            if lv:
                hi = int(lv.group(2)) if lv.group(2) else 5
                severity, sigma, sev_ev = min(1.0, int(lv.group(1)) / max(hi, 1)), 0.1, lv.group(0)
            else:
                for pat, val in SEV_WORDS:
                    mm = pat.search(sent)
                    if mm:
                        severity, sigma, sev_ev = val, 0.2, mm.group(0)
                        break
        if ctype is ClaimType.HAZARD and severity is None:
            missing.append("severity")
            sigma = 0.3

        negated = False
        road_status = fac_status = None
        if ctype is ClaimType.HAZARD:
            negated = bool(NEG_FIRE.search(sent))
        elif ctype is ClaimType.ROAD_STATUS:
            if NEG_ROAD.search(sent):
                road_status, negated = RoadStatus.OPEN, True
            elif ROAD_BLOCKED.search(sent):
                road_status = RoadStatus.BLOCKED
            elif ROAD_RESTRICTED.search(sent):
                road_status = RoadStatus.RESTRICTED
            elif ROAD_CONGESTED.search(sent):
                road_status = RoadStatus.CONGESTED
            else:
                missing.append("road_status")
        else:
            if FAC_FULL.search(sent):
                fac_status = FacilityStatus.FULL
            elif FAC_CLOSED.search(sent):
                fac_status = FacilityStatus.CLOSED
            elif FAC_OPEN.search(sent):
                fac_status = FacilityStatus.OPEN
            else:
                missing.append("facility_status")

        # a hazard report that only says "smoke" is weaker than one that says "fire"
        if ctype is ClaimType.HAZARD and not re.search(r"\b(fire|wildfire|blaze|flames?|burning)\b", sent, re.I):
            conf = min(conf, 0.7)
            flags.append("smoke_only")
        if hedged:
            conf *= 0.75
        if "?" in sent:
            conf *= 0.5
            flags.append("question")

        claims.append(
            ExtractedClaim(
                claim_id=f"{claim_id}-{k}",
                claim_type=ctype,
                text=sent,
                negated=negated,
                hedged=hedged,
                location_text=loc_text,
                location_candidates=tuple(cands),
                severity=severity,
                severity_sigma=sigma,
                severity_evidence=sev_ev,
                area_ha=area_ha,
                road_status=road_status,
                facility_status=fac_status,
                extraction_confidence=round(min(1.0, conf), 4),
                missing=tuple(missing),
                flags=tuple(flags),
            )
        )
    # drop chatter that follows no real report; keep one OTHER claim if the whole message is chatter
    real = [c for c in claims if c.claim_type is not ClaimType.OTHER]
    return real or claims[:1]
