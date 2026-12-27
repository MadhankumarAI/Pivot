"""Output-quality schemas: validation issues and the simulator's evaluation result.

Quality is gated in layers, cheapest first:
  1. decode-time   constrained JSON schema (ids are enums)
  2. parse-time    Pydantic (types, ranges, closed action vocabulary)
  3. semantic      validate_plan(plan, world) -> QualityReport (this module's types)
  4. simulation    EvaluationResult, produced by the deterministic evaluator
A plan reaches the simulator only if layers 1-3 pass.
"""

from enum import StrEnum

from pydantic import Field

from pivot.schemas.common import Id, PivotModel, UtcDateTime


class Severity(StrEnum):
    ERROR = "error"  # plan must not be simulated
    WARNING = "warning"  # simulate, but surface to the human
    INFO = "info"


class IssueCode(StrEnum):
    STALE_WORLD_STATE = "stale_world_state"
    UNKNOWN_ENTITY = "unknown_entity"
    RESOURCE_OVERBOOKED = "resource_overbooked"
    SHELTER_CAPACITY_EXCEEDED = "shelter_capacity_exceeded"
    SHELTER_UNAVAILABLE = "shelter_unavailable"
    ROUTE_BLOCKED = "route_blocked"
    ROUTE_CLOSED_BY_PLAN = "route_closed_by_plan"
    ROUTE_DISCONTINUOUS = "route_discontinuous"
    CONFLICTING_ACTIONS = "conflicting_actions"
    ASSUMPTION_VIOLATED = "assumption_violated"
    ASSUMPTION_UNCHECKABLE = "assumption_uncheckable"
    ZONE_NOT_COVERED = "zone_not_covered"


class Issue(PivotModel):
    code: IssueCode
    severity: Severity
    path: str = Field(description="JSON-pointer-like path into the proposal, e.g. /actions/2/zone_id")
    message: str = Field(max_length=400)
    entity_id: str | None = None


class QualityReport(PivotModel):
    plan_id: str | None = None
    world_state_hash: str
    checks_run: tuple[str, ...]
    issues: tuple[Issue, ...] = ()

    @property
    def ok(self) -> bool:
        return not any(i.severity is Severity.ERROR for i in self.issues)

    def errors(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.severity is Severity.ERROR)

    def repair_feedback(self) -> str:
        """Compact error list to feed back to the model in the bounded repair loop."""
        lines = [f"- [{i.code.value}] {i.path}: {i.message}" for i in self.errors()]
        return "The plan was rejected. Fix these problems and return the full corrected plan:\n" + "\n".join(lines)


class SafetyFlag(StrEnum):
    SAFE = "safe"
    UNSAFE = "unsafe"  # evacuation success below threshold
    CONSTRAINT_VIOLATION = "constraint_violation"  # e.g. shelter capacity exceeded
    OVERLOADED = "overloaded"  # hospital capacity exceeded
    INVALID = "invalid"  # required route unavailable


class Metrics(PivotModel):
    casualties: float = Field(ge=0)
    population_protected: float = Field(ge=0)
    evacuation_time_min: float = Field(ge=0)
    recovery_time_min: float = Field(ge=0)
    resource_consumption: float = Field(ge=0)
    infrastructure_damage: float = Field(ge=0)
    hospital_overload: float = Field(default=0.0, ge=0)
    shelter_overload: float = Field(default=0.0, ge=0)
    unnecessary_evacuations: float = Field(default=0.0, ge=0, description="People moved out of zones the fire never reached")


class EvaluationResult(PivotModel):
    plan_id: Id
    world_state_hash: str
    simulator_id: str
    simulator_version: str
    seed: int
    metrics: Metrics
    safety_flags: tuple[SafetyFlag, ...] = (SafetyFlag.SAFE,)
    total_score: float
    weights_id: str = Field(description="Id of the weight set used; weights are configuration, not model output")
    evaluated_at: UtcDateTime
