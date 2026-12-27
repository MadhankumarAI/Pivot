"""Claims: structured readings of messy reports, before they become events.

A claim says what the report seems to say, field by field, with confidence and
an evidence quote. It is *not* world state. The gate decides whether a claim
is accepted, held as provisional, answered by asking a human, or rejected.
"""

from enum import StrEnum

from pydantic import Field

from pivot.schemas.common import Confidence, EntityKind, Id, PivotModel, UtcDateTime
from pivot.schemas.events import FacilityStatus, Payload, RoadStatus


class ClaimType(StrEnum):
    HAZARD = "hazard"
    ROAD_STATUS = "road_status"
    SHELTER_STATUS = "shelter_status"
    HOSPITAL_STATUS = "hospital_status"
    OTHER = "other"  # not an actionable report (chatter, questions)


class LocationCandidate(PivotModel):
    entity_kind: EntityKind
    entity_id: Id
    name: str = Field(max_length=120)
    score: Confidence  # raw text-match score
    probability: Confidence  # share of belief after normalising (the rest is "unknown")


class ExtractedClaim(PivotModel):
    claim_id: Id
    claim_type: ClaimType
    text: str = Field(max_length=4000)
    negated: bool = False  # "fire is out", "road is clear"
    hedged: bool = False  # "maybe", "I think"
    location_text: str | None = None
    location_candidates: tuple[LocationCandidate, ...] = ()
    severity: float | None = Field(default=None, ge=0.0, le=1.0)
    severity_sigma: float = Field(default=0.2, ge=0.0, le=1.0)
    severity_evidence: str | None = None
    area_ha: float | None = Field(default=None, ge=0.0)
    road_status: RoadStatus | None = None
    facility_status: FacilityStatus | None = None
    extraction_confidence: Confidence
    missing: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()


class ClaimStatus(StrEnum):
    ACCEPTED = "accepted"  # apply to world state
    PROVISIONAL = "provisional"  # plausible; shown, tested as a hypothesis, not applied
    NEEDS_CLARIFICATION = "needs_clarification"  # ask a human
    REJECTED = "rejected"


class ClarificationOption(PivotModel):
    option_id: Id
    label: str = Field(max_length=160)
    entity_id: str | None = None
    probability: Confidence | None = None


class ClarificationRequest(PivotModel):
    request_id: Id
    claim_id: Id
    question: str = Field(max_length=300)
    options: tuple[ClarificationOption, ...] = ()
    free_text: bool = False  # true when options cannot be enumerated (e.g. no location at all)
    reason: str = Field(max_length=300)
    effect_summary: str = Field(max_length=400)
    default_option_id: str | None = None
    expires_in_min: int = Field(default=10, ge=1)
    priority: float = Field(default=0.5, ge=0.0, le=1.0)


class ClarificationAnswer(PivotModel):
    request_id: Id
    option_id: str | None = None
    free_text: str | None = None
    answered_by: str = Field(max_length=120)
    answered_at: UtcDateTime


class GateDecision(PivotModel):
    claim_id: Id
    status: ClaimStatus
    reasons: tuple[str, ...]
    overall_confidence: Confidence
    impact_share: float = Field(ge=0.0, le=1.0)  # share of population the claim could affect
    payload: Payload | None = None  # what to apply if accepted (or what was assumed if provisional)
    clarification: ClarificationRequest | None = None
