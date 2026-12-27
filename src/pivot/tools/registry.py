"""Tool registry and dispatcher.

The only way an agent touches the outside world. For each call it:
  1. checks the tool exists and the per-episode call budget
  2. validates arguments against the tool's Pydantic model
  3. runs the handler under a timeout
  4. validates the handler's result against the tool's result model
  5. stamps latency, freshness and a typed status

Nothing raises to the caller: every failure becomes a ToolResult with a code,
so an agent loop can reason about errors and a harness can log them.

Note: a timed-out handler thread cannot be killed in Python; the call returns
TIMEOUT and the thread finishes in the background. Handlers should do their own
network timeouts.
"""

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from pivot.schemas.common import utcnow
from pivot.schemas.tools import (
    ToolCall,
    ToolError,
    ToolErrorCode,
    ToolKind,
    ToolPayload,
    ToolResult,
    ToolSpec,
    ToolStatus,
)

Handler = Callable[[BaseModel], ToolPayload]


@dataclass(frozen=True)
class _Tool:
    spec: ToolSpec
    args_model: type[BaseModel]
    result_model: type[ToolPayload]
    handler: Handler


class ToolRegistry:
    def __init__(self, *, max_calls_per_episode: int = 50, max_workers: int = 8):
        self._tools: dict[str, _Tool] = {}
        self._max_calls = max_calls_per_episode
        self._calls_made = 0
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="pivot-tool")

    def register(
        self,
        *,
        name: str,
        description: str,
        kind: ToolKind,
        args_model: type[BaseModel],
        result_model: type[ToolPayload],
        handler: Handler,
        timeout_s: float = 10.0,
        max_staleness_s: float | None = None,
        read_only: bool = True,
        cost_hint_usd: float = 0.0,
    ) -> ToolSpec:
        if name in self._tools:
            raise ValueError(f"tool '{name}' already registered")
        spec = ToolSpec(
            name=name,
            description=description,
            kind=kind,
            parameters=args_model.model_json_schema(),
            timeout_s=timeout_s,
            max_staleness_s=max_staleness_s,
            read_only=read_only,
            cost_hint_usd=cost_hint_usd,
        )
        self._tools[name] = _Tool(spec, args_model, result_model, handler)
        return spec

    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values()]

    def function_declarations(self) -> list[dict]:
        """Provider-agnostic function-calling declarations (name, description, JSON-Schema parameters)."""
        return [{"name": s.name, "description": s.description, "parameters": s.parameters} for s in self.specs()]

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def reset_episode(self) -> None:
        self._calls_made = 0

    @property
    def calls_made(self) -> int:
        return self._calls_made

    def dispatch(self, call: ToolCall) -> ToolResult:
        started = time.monotonic()

        def fail(status: ToolStatus, code: ToolErrorCode, msg: str, retryable: bool = False) -> ToolResult:
            return ToolResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                status=status,
                error=ToolError(code=code, message=msg[:500], retryable=retryable),
                latency_ms=(time.monotonic() - started) * 1000,
            )

        tool = self._tools.get(call.tool_name)
        if tool is None:
            return fail(ToolStatus.ERROR, ToolErrorCode.UNKNOWN_TOOL, f"unknown tool '{call.tool_name}'")
        if self._calls_made >= self._max_calls:
            return fail(ToolStatus.DENIED, ToolErrorCode.BUDGET_EXCEEDED, f"call budget of {self._max_calls} exhausted")
        self._calls_made += 1

        try:
            args = tool.args_model.model_validate(call.arguments)
        except ValidationError as e:
            return fail(ToolStatus.ERROR, ToolErrorCode.INVALID_ARGUMENTS, str(e))

        future = self._pool.submit(tool.handler, args)
        try:
            payload = future.result(timeout=tool.spec.timeout_s)
        except FutureTimeout:
            return fail(ToolStatus.TIMEOUT, ToolErrorCode.TIMEOUT, f"exceeded {tool.spec.timeout_s}s", retryable=True)
        except Exception as e:  # handler bug or upstream failure
            return fail(ToolStatus.ERROR, ToolErrorCode.HANDLER_EXCEPTION, f"{type(e).__name__}: {e}", retryable=True)

        if not isinstance(payload, tool.result_model):
            return fail(ToolStatus.ERROR, ToolErrorCode.INVALID_RESULT, f"handler returned {type(payload).__name__}")

        freshness = (utcnow() - payload.as_of).total_seconds() if payload.as_of else None
        stale = tool.spec.max_staleness_s is not None and freshness is not None and freshness > tool.spec.max_staleness_s
        return ToolResult(
            call_id=call.call_id,
            tool_name=call.tool_name,
            status=ToolStatus.STALE if stale else ToolStatus.OK,
            data=payload.model_dump(mode="json", exclude={"as_of", "confidence", "source_ids"}),
            as_of=payload.as_of,
            freshness_s=freshness,
            confidence=payload.confidence,
            source_ids=payload.source_ids,
            latency_ms=(time.monotonic() - started) * 1000,
            cost_usd=tool.spec.cost_hint_usd,
        )
