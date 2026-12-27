"""The gate: decide what a claim may do. Accept, hold as provisional, ask a human, or reject.

Rules, in order:
  1. Chatter / very low confidence                         -> reject
  2. Negated hazard ("fire is out")                        -> ask (a wrong all-clear is the costliest mistake)
  3. Critical field missing (location, status)             -> ask
  4. Clear + unambiguous + not high-impact                 -> accept
  5. Clear but high-impact (blocks a main exit, etc.)      -> ask for confirmation unless corroborated
  6. Unclear but the readings would change decisions       -> ask
  7. Unclear and decision-irrelevant                       -> provisional

"Would change decisions" is estimated by population impact: how much population
sits in the zones the readings disagree about, or loses all shelter access if the
reported road is gone. It is a proxy; the exact test (does the best plan differ
across readings) lives in `hypotheses.decision_relevant`.
"""

from dataclasses import dataclass

from pivot.nlp.gazetteer import Gazetteer
from pivot.routing import shortest_route
from pivot.schemas.claims import (
    ClaimStatus,
    ClaimType,
    ClarificationOption,
    ClarificationRequest,
    ExtractedClaim,
    GateDecision,
    LocationCandidate,
)
from pivot.schemas.common import EntityKind
from pivot.schemas.events import (
    FacilityStatus,
    HazardObservation,
    HazardType,
    Payload,
    RoadStatus,
    RoadStatusUpdate,
    ShelterStatusUpdate,
)
from pivot.schemas.world import WorldState


@dataclass(frozen=True)
class GateConfig:
    reject_below: float = 0.25
    accept_min: float = 0.72  # overall confidence needed to accept
    accept_margin: float = 0.35  # top1 probability minus top2 probability
    provisional_min: float = 0.40
    high_impact_share: float = 0.15
    relevant_share: float = 0.05
    high_impact_accept_min: float = 0.90
    expires_in_min: int = 10


def _population_share(world: WorldState, zone_ids: list[str]) -> float:
    total = sum(z.population for z in world.zones) or 1
    by = {z.zone_id: z.population for z in world.zones}
    return sum(by.get(z, 0) for z in set(zone_ids)) / total


def road_removal_impact(world: WorldState, road_id: str) -> float:
    """Population share that loses all routes to an open shelter if this road is unusable."""
    open_shelter_zones = [s.zone_id for s in world.shelters if s.status is FacilityStatus.OPEN]
    if not open_shelter_zones:
        return 0.0
    lost: list[str] = []
    for z in world.zones:
        if z.zone_id in open_shelter_zones:
            continue
        reachable = any(shortest_route(world, z.zone_id, sz, banned_roads={road_id}) for sz in open_shelter_zones)
        if not reachable:
            lost.append(z.zone_id)
    return _population_share(world, lost)


def _zone_of(world: WorldState, c: LocationCandidate) -> str | None:
    if c.entity_kind is EntityKind.ZONE:
        return c.entity_id
    if c.entity_kind is EntityKind.SHELTER:
        s = world.get_entity(EntityKind.SHELTER, c.entity_id)
        return getattr(s, "zone_id", None)
    return None


def _hazard_type(claim: ExtractedClaim) -> HazardType:
    return HazardType.SMOKE_PLUME if "smoke_only" in claim.flags else HazardType.FIRE_FRONT


def claim_payload(world: WorldState, claim: ExtractedClaim, cand: LocationCandidate | None) -> Payload | None:
    """The event payload this claim implies for its top candidate."""
    if cand is None:
        return None
    if claim.claim_type is ClaimType.HAZARD:
        zone = _zone_of(world, cand)
        if zone is None:
            return None
        sev = 0.0 if claim.negated else (claim.severity if claim.severity is not None else 0.5)
        return HazardObservation(hazard_type=_hazard_type(claim), zone_id=zone, severity=sev, area_m2=claim.area_ha * 10_000 if claim.area_ha else None)
    if claim.claim_type is ClaimType.ROAD_STATUS and cand.entity_kind is EntityKind.ROAD and claim.road_status is not None:
        return RoadStatusUpdate(road_id=cand.entity_id, status=claim.road_status)
    if claim.claim_type is ClaimType.SHELTER_STATUS and cand.entity_kind is EntityKind.SHELTER and claim.facility_status is not None:
        return ShelterStatusUpdate(shelter_id=cand.entity_id, status=claim.facility_status)
    return None


def _impact(world: WorldState, claim: ExtractedClaim) -> tuple[float, float]:
    """(impact if the top reading is true, spread of population across competing readings)."""
    cands = list(claim.location_candidates)
    if not cands:
        return 0.0, 0.0
    if claim.claim_type is ClaimType.ROAD_STATUS and claim.road_status in (RoadStatus.BLOCKED, RoadStatus.RESTRICTED):
        shares = [road_removal_impact(world, c.entity_id) for c in cands if c.entity_kind is EntityKind.ROAD]
        return (shares[0] if shares else 0.0), (max(shares) if shares else 0.0)
    zones = [z for c in cands if (z := _zone_of(world, c))]
    top = _zone_of(world, cands[0])
    top_share = _population_share(world, [top]) if top else 0.0
    spread = _population_share(world, zones) if len(set(zones)) > 1 else 0.0
    return top_share, spread


def _options(world: WorldState, claim: ExtractedClaim) -> tuple[ClarificationOption, ...]:
    opts = [
        ClarificationOption(option_id=f"opt{i}", label=f"{c.name} ({c.entity_id})", entity_id=c.entity_id, probability=c.probability)
        for i, c in enumerate(claim.location_candidates[:3])
    ]
    opts.append(ClarificationOption(option_id="none", label="Neither / I can't tell"))
    return tuple(opts)


def _ask(claim: ExtractedClaim, question: str, options: tuple[ClarificationOption, ...], reason: str, effect: str, *, default: str | None, priority: float, free_text: bool, cfg: GateConfig) -> ClarificationRequest:
    return ClarificationRequest(
        request_id=f"ask-{claim.claim_id}",
        claim_id=claim.claim_id,
        question=question[:300],
        options=options,
        free_text=free_text,
        reason=reason[:300],
        effect_summary=effect[:400],
        default_option_id=default,
        expires_in_min=cfg.expires_in_min,
        priority=round(min(1.0, max(0.0, priority)), 3),
    )


def decide(world: WorldState, claim: ExtractedClaim, *, corroboration: float = 0.0, cfg: GateConfig = GateConfig()) -> GateDecision:
    """`corroboration` in [0,1]: independent evidence already supporting this claim (e.g. a satellite hotspot)."""
    cands = list(claim.location_candidates)
    top = cands[0] if cands else None
    p1 = top.probability if top else 0.0
    p2 = cands[1].probability if len(cands) > 1 else 0.0
    needs_loc = claim.claim_type in (ClaimType.HAZARD, ClaimType.ROAD_STATUS, ClaimType.SHELTER_STATUS, ClaimType.HOSPITAL_STATUS)
    overall = claim.extraction_confidence * (p1 if needs_loc and top else (0.0 if needs_loc else 1.0))
    overall = 1.0 - (1.0 - overall) * (1.0 - 0.6 * corroboration)
    top_share, spread = _impact(world, claim)
    reasons: list[str] = []
    payload = claim_payload(world, claim, top)

    def out(status: ClaimStatus, clar: ClarificationRequest | None = None) -> GateDecision:
        return GateDecision(claim_id=claim.claim_id, status=status, reasons=tuple(reasons), overall_confidence=round(overall, 4), impact_share=round(max(top_share, spread), 4), payload=payload, clarification=clar)

    if claim.claim_type is ClaimType.OTHER or claim.extraction_confidence < cfg.reject_below:
        reasons.append("not an actionable report" if claim.claim_type is ClaimType.OTHER else "extraction confidence too low")
        return out(ClaimStatus.REJECTED)

    # missing critical fields
    if needs_loc and not top:
        reasons.append("no recognisable location")
        q = _ask(claim, "Where is this? Name the nearest zone, road or landmark.", (), "The report has no location that matches a known place.", "Until located, the report cannot affect any plan.", default=None, priority=0.6 + 0.3 * (claim.severity or 0.3), free_text=True, cfg=cfg)
        return out(ClaimStatus.NEEDS_CLARIFICATION, q)
    for field, label in (("road_status", "What is the state of the road?"), ("facility_status", "What is the state of the facility?")):
        if field in claim.missing:
            reasons.append(f"missing {field}")
            opts = tuple(ClarificationOption(option_id=v, label=v) for v in (("blocked", "congested", "open") if field == "road_status" else ("open", "full", "closed")))
            q = _ask(claim, label, opts, f"The report names {top.name if top else 'a place'} but not its state.", "Without a state the report cannot change the situation.", default=None, priority=0.5, free_text=False, cfg=cfg)
            return out(ClaimStatus.NEEDS_CLARIFICATION, q)

    # negated hazard: premature all-clear is the costliest error
    if claim.claim_type is ClaimType.HAZARD and claim.negated and corroboration < 0.5:
        reasons.append("all-clear claims need confirmation")
        opts = (ClarificationOption(option_id="yes", label=f"Yes, the fire near {top.name} is out"), ClarificationOption(option_id="no", label="No, still burning"), ClarificationOption(option_id="unsure", label="Can't confirm"))
        q = _ask(claim, f"Confirm the fire near {top.name} is out?", opts, "A reported all-clear would lower hazard on a zone.", "Believing it wrongly would stop protective actions there.", default="unsure", priority=0.8, free_text=False, cfg=cfg)
        return out(ClaimStatus.NEEDS_CLARIFICATION, q)

    margin = p1 - p2
    high_impact = top_share >= cfg.high_impact_share and claim.claim_type is ClaimType.ROAD_STATUS
    clear = overall >= cfg.accept_min and margin >= cfg.accept_margin

    if clear and not high_impact:
        reasons.append("clear and unambiguous")
        return out(ClaimStatus.ACCEPTED)
    if clear and high_impact:
        if overall >= cfg.high_impact_accept_min or corroboration >= 0.5:
            reasons.append("high impact but strongly supported")
            return out(ClaimStatus.ACCEPTED)
        reasons.append(f"high impact: affects {top_share:.0%} of population")
        opts = (ClarificationOption(option_id="yes", label="Yes, confirmed"), ClarificationOption(option_id="no", label="No"), ClarificationOption(option_id="unsure", label="Can't confirm"))
        q = _ask(claim, f"Confirm {top.name} is {claim.road_status.value if claim.road_status else 'affected'}?", opts, "One unconfirmed message would change the evacuation network.", f"If true, about {top_share:.0%} of the population loses its route to a shelter.", default="unsure", priority=0.5 + top_share, free_text=False, cfg=cfg)
        return out(ClaimStatus.NEEDS_CLARIFICATION, q)

    # unclear
    ambiguous = len(cands) > 1 and margin < cfg.accept_margin
    if overall >= cfg.provisional_min or ambiguous:
        # ask only when the answer can change decisions: competing places that differ in who is
        # threatened, or a high-stakes claim we are not confident in. Otherwise hold as provisional.
        relevant = (ambiguous and spread >= cfg.relevant_share) or (top_share >= cfg.high_impact_share and overall < cfg.accept_min)
        if relevant:
            why = "location is ambiguous between places with different consequences" if ambiguous else "confidence is low and the claim matters"
            reasons.append(why)
            names = " vs ".join(c.name for c in cands[:3])
            shares = ", ".join(f"{_population_share(world, [z]):.0%}" for c in cands[:3] if (z := _zone_of(world, c)))
            effect = f"Readings differ in who is threatened ({names}; population shares {shares})." if claim.claim_type is ClaimType.HAZARD else f"Readings differ in which place is affected ({names})."
            q = _ask(claim, "Which place is meant?" if ambiguous else "Please confirm this report.", _options(world, claim), why, effect, default="opt0" if cands else None, priority=0.4 + max(spread, top_share), free_text=False, cfg=cfg)
            return out(ClaimStatus.NEEDS_CLARIFICATION, q)
        reasons.append("uncertain but low impact: held as provisional")
        return out(ClaimStatus.PROVISIONAL)
    reasons.append("low confidence and low impact")
    return out(ClaimStatus.REJECTED)


def apply_answer_to_claim(claim: ExtractedClaim, option_id: str | None, gaz: Gazetteer, free_text: str | None = None) -> ExtractedClaim:
    """Fold an operator answer back into the claim: the chosen place becomes certain."""
    if option_id and option_id.startswith("opt"):
        idx = int(option_id[3:])
        if idx < len(claim.location_candidates):
            c = claim.location_candidates[idx]
            chosen = c.model_copy(update={"probability": 1.0, "score": 1.0})
            return claim.model_copy(update={"location_candidates": (chosen,), "extraction_confidence": min(1.0, max(claim.extraction_confidence, 0.95)), "missing": tuple(m for m in claim.missing if m != "location")})
    if free_text:
        _, cands = gaz.best_in_text(free_text, tuple({c.entity_kind for c in claim.location_candidates}) or None)
        if cands:
            top = cands[0].model_copy(update={"probability": 1.0})
            return claim.model_copy(update={"location_candidates": (top,), "location_text": free_text, "extraction_confidence": max(claim.extraction_confidence, 0.9), "missing": tuple(m for m in claim.missing if m != "location")})
    return claim
