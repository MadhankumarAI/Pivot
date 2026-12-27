"""Adapter contract and registry: how any data source plugs in.

A source delivers raw bytes (a JSON document, an NDJSON stream chunk, a CSV
file, free text). An adapter turns them into CanonicalEvents and
RejectedEvents. The registry routes raw records to the right adapter by
source_id. Nothing downstream knows which source an event came from except
through `event.source` and `event.provenance`.
"""

from typing import Literal, Protocol, runtime_checkable

from pydantic import Field

from pivot.schemas.common import Id, PivotModel, UtcDateTime, sha256_hex, utcnow
from pivot.schemas.events import CanonicalEvent, RejectedEvent, RejectionCode, SourceRef

ContentType = Literal["application/json", "application/x-ndjson", "text/csv", "text/plain"]


class RawRecord(PivotModel):
    source_id: str = Field(max_length=128)
    content: bytes | str
    content_type: ContentType
    received_at: UtcDateTime
    uri: str | None = None

    @property
    def sha256(self) -> str:
        return sha256_hex(self.content)

    def text(self) -> str:
        return self.content.decode("utf-8") if isinstance(self.content, bytes) else self.content


@runtime_checkable
class SourceAdapter(Protocol):
    adapter_id: str
    version: str
    source: SourceRef

    def parse(self, raw: RawRecord) -> list[CanonicalEvent | RejectedEvent]: ...


class IngestRegistry:
    def __init__(self) -> None:
        self._adapters: dict[str, SourceAdapter] = {}

    def register(self, adapter: SourceAdapter) -> None:
        sid = adapter.source.source_id
        if sid in self._adapters:
            raise ValueError(f"source '{sid}' already has an adapter")
        self._adapters[sid] = adapter

    def ingest(self, raw: RawRecord) -> list[CanonicalEvent | RejectedEvent]:
        adapter = self._adapters.get(raw.source_id)
        if adapter is None:
            return [
                RejectedEvent(
                    source_id=raw.source_id,
                    raw_sha256=raw.sha256,
                    code=RejectionCode.UNKNOWN_SOURCE,
                    detail="no adapter registered for this source",
                    rejected_at=utcnow(),
                )
            ]
        try:
            return adapter.parse(raw)
        except Exception as e:  # an adapter bug must not take down ingestion
            return [
                RejectedEvent(
                    source_id=raw.source_id,
                    raw_sha256=raw.sha256,
                    code=RejectionCode.MALFORMED_RECORD,
                    detail=f"adapter error: {type(e).__name__}: {e}"[:500],
                    rejected_at=utcnow(),
                )
            ]
