import time
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import Field

from pivot.schemas.common import PivotModel

from pivot.schemas.tools import (
    ClassifierAnswer,
    ClassifierQuestion,
    QuestionKind,
    ToolCall,
    ToolErrorCode,
    ToolKind,
    ToolPayload,
    ToolStatus,
)
from pivot.tools import ToolRegistry


class HotspotArgs(PivotModel):
    hours: int = Field(ge=1, le=72)


class HotspotResult(ToolPayload):
    count: int


def make(handler, **kw) -> ToolRegistry:
    reg = ToolRegistry(max_calls_per_episode=kw.pop("budget", 5))
    reg.register(name="get_hotspots", description="d", kind=ToolKind.DATA, args_model=HotspotArgs, result_model=HotspotResult, handler=handler, **kw)
    return reg


def call(args, name="get_hotspots", cid="c1") -> ToolCall:
    return ToolCall(call_id=cid, tool_name=name, arguments=args)


def ok_handler(a):
    return HotspotResult(count=3, as_of=datetime.now(timezone.utc), confidence=0.7, source_ids=("firms",))


def test_success_carries_freshness_confidence_and_sources():
    r = make(ok_handler).dispatch(call({"hours": 6}))
    assert r.status is ToolStatus.OK and r.data == {"count": 3}
    assert r.confidence == 0.7 and r.source_ids == ("firms",) and r.freshness_s is not None


def test_invalid_arguments_and_unknown_tool_do_not_raise():
    reg = make(ok_handler)
    assert reg.dispatch(call({"hours": 0})).error.code is ToolErrorCode.INVALID_ARGUMENTS
    assert reg.dispatch(call({"hours": 6, "x": 1})).error.code is ToolErrorCode.INVALID_ARGUMENTS
    assert reg.dispatch(call({}, name="nope")).error.code is ToolErrorCode.UNKNOWN_TOOL


def test_handler_exception_becomes_retryable_error():
    def boom(a):
        raise RuntimeError("upstream 503")

    r = make(boom).dispatch(call({"hours": 6}))
    assert r.status is ToolStatus.ERROR and r.error.code is ToolErrorCode.HANDLER_EXCEPTION and r.error.retryable


def test_timeout():
    def slow(a):
        time.sleep(0.5)
        return HotspotResult(count=1)

    r = make(slow, timeout_s=0.05).dispatch(call({"hours": 6}))
    assert r.status is ToolStatus.TIMEOUT


def test_wrong_result_type_is_rejected():
    r = make(lambda a: ToolPayload()).dispatch(call({"hours": 6}))
    assert r.error.code is ToolErrorCode.INVALID_RESULT


def test_stale_data_is_flagged_but_returned():
    old = lambda a: HotspotResult(count=2, as_of=datetime.now(timezone.utc) - timedelta(hours=3))
    r = make(old, max_staleness_s=600).dispatch(call({"hours": 6}))
    assert r.status is ToolStatus.STALE and r.data == {"count": 2}


def test_episode_budget_denies_calls_and_resets():
    reg = make(ok_handler, budget=2)
    assert reg.dispatch(call({"hours": 1}, cid="a")).status is ToolStatus.OK
    assert reg.dispatch(call({"hours": 1}, cid="b")).status is ToolStatus.OK
    assert reg.dispatch(call({"hours": 1}, cid="c")).status is ToolStatus.DENIED
    reg.reset_episode()
    assert reg.dispatch(call({"hours": 1}, cid="d")).status is ToolStatus.OK


def test_function_declarations_are_provider_agnostic():
    (decl,) = make(ok_handler).function_declarations()
    assert decl["name"] == "get_hotspots" and "hours" in decl["parameters"]["properties"]


def test_classifier_contract_enforces_calibrated_distribution():
    q = ClassifierQuestion(question_id="q1", kind=QuestionKind.BINARY, prompt="Does the update break the plan?")
    assert q.options == ()
    with pytest.raises(ValueError):
        ClassifierQuestion(question_id="q2", kind=QuestionKind.CHOICE, prompt="x", options=("only",))
    ClassifierAnswer(question_id="q1", kind=QuestionKind.BINARY, probabilities={"yes": 0.9, "no": 0.1}, top_label="yes", confidence=0.9)
    with pytest.raises(ValueError):
        ClassifierAnswer(question_id="q1", kind=QuestionKind.BINARY, probabilities={"yes": 0.9, "no": 0.3}, top_label="yes", confidence=0.9)
