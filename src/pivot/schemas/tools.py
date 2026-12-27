"""Tool-call contracts: what an agent may call and what comes back.

Every capability the agent can use (data source query, fire-risk classifier,
spread forecaster, simulator, text extractor) is a Tool with typed arguments
and a typed result. Results always carry freshness, confidence and source
ids, so the agent and the validators can reason about trust.
"""

from enum import StrEnum

from pydantic import Field, model_validator

from pivot.schemas.common import Confidence, Id, JsonDict, PivotModel, UtcDateTime


class ToolKind(StrEnum):
    DATA = "data"  # fetch from a source (hotspots, weather, road status)
    FORECAST = "forecast"  # predictive model (fire spread, ETA)
    CLASSIFIER = "classifier"  # fast typed decisions with probabilities ("System One")
    SIMULATOR = "simulator"  # deterministic what-if run
    EXTRACTOR = "extractor"  # unstructured text -> typed claims


class ToolSpec(PivotModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    description: str = Field(max_length=600)
    kind: ToolKind
    parameters: JsonDict  # JSON Schema of the arguments
    timeout_s: float = Field(default=10.0, gt=0)
    max_staleness_s: float | None = Field(default=None, gt=0)
    read_only: bool = True
    cost_hint_usd: float = Field(default=0.0, ge=0)


class ToolCall(PivotModel):
    call_id: Id
    tool_name: str
    arguments: JsonDict = {}
    world_state_hash: str | None = None  # state the caller was reasoning about


class ToolStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"
    DENIED = "denied"  # budget exhausted or not allowed
    STALE = "stale"  # data returned, but older than the tool allows


class ToolErrorCode(StrEnum):
    UNKNOWN_TOOL = "unknown_tool"
    INVALID_ARGUMENTS = "invalid_arguments"
    TIMEOUT = "timeout"
    HANDLER_EXCEPTION = "handler_exception"
    INVALID_RESULT = "invalid_result"
    BUDGET_EXCEEDED = "budget_exceeded"
    UPSTREAM_UNAVAILABLE = "upstream_unavailable"


class ToolError(PivotModel):
    code: ToolErrorCode
    message: str = Field(max_length=500)
    retryable: bool = False


class ToolPayload(PivotModel):
    """Base class for every tool result model. Handlers fill what they know."""

    as_of: UtcDateTime | None = None
    confidence: Confidence | None = None
    source_ids: tuple[str, ...] = ()


class ToolResult(PivotModel):
    call_id: str
    tool_name: str
    status: ToolStatus
    data: JsonDict | None = None
    error: ToolError | None = None
    as_of: UtcDateTime | None = None
    freshness_s: float | None = None
    confidence: Confidence | None = None
    source_ids: tuple[str, ...] = ()
    latency_ms: float = Field(ge=0)
    cost_usd: float = Field(default=0.0, ge=0)
    truncated: bool = False


# ----------------------------------------------------------- classifier tools


class QuestionKind(StrEnum):
    CHOICE = "choice"  # pick one of `options`
    SCORE = "score"  # rate on ordered `options` (low -> high)
    BINARY = "binary"  # yes/no; options implied


class ClassifierQuestion(PivotModel):
    question_id: Id
    kind: QuestionKind
    prompt: str = Field(max_length=500)
    options: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _options(self) -> "ClassifierQuestion":
        if self.kind is QuestionKind.BINARY:
            if self.options:
                raise ValueError("binary questions take no options")
        elif len(self.options) < 2:
            raise ValueError("choice/score questions need >= 2 options")
        return self


class ClassifierAnswer(PivotModel):
    """Calibrated answer. Callers act on thresholds of `confidence`, never on a bare label."""

    question_id: Id
    kind: QuestionKind
    probabilities: dict[str, float]
    top_label: str
    confidence: Confidence
    score: float | None = None  # expected value over ordered options, for SCORE

    @model_validator(mode="after")
    def _distribution(self) -> "ClassifierAnswer":
        probs = self.probabilities
        if not probs or any(p < 0 for p in probs.values()) or abs(sum(probs.values()) - 1.0) > 1e-3:
            raise ValueError("probabilities must be non-negative and sum to 1")
        if self.top_label not in self.probabilities:
            raise ValueError("top_label must be one of the probability keys")
        return self


class ClassifierResult(ToolPayload):
    answers: tuple[ClassifierAnswer, ...]
