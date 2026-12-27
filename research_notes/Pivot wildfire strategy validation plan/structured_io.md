# Input standardization and structured-output design for an LLM-driven decision system (Pivot)

Note: ~15 tool calls used. Items tagged [UNVERIFIED RECALL] come from background knowledge, not fetched this session; each has a pointer URL to check.

## 1. Structured output technology (constrained decoding, provider APIs, accuracy effects)

### Takeaway
Use provider/engine-level schema enforcement for syntax, but keep the schema in the "simple subset" (closed enums, discriminated unions via anyOf, no recursion, no numeric bounds) and enforce semantics in your own validator. Engine choice matters: llguidance/Guidance had best coverage and compliance on JSONSchemaBench; XGrammar is fast but under-constrains some keywords. Reasoning-quality loss from format constraints is task-dependent; safest pattern is reason first (free text, or a rationale field placed before answer fields), then structured emission.

### Cited Findings
- JSONSchemaBench: 10K real-world schemas; evaluates Guidance, Outlines, llama.cpp, XGrammar, OpenAI, Gemini on efficiency, coverage, quality. Authors report Guidance best overall — [arXiv 2501.10868](https://arxiv.org/abs/2501.10868); code [github.com/guidance-ai/jsonschemabench](https://github.com/guidance-ai/jsonschemabench)
- Coverage/compliance (Llama-3.2-1B etc.): Guidance empirical coverage 0.86 on GitHub-Easy, 0.41 on GitHub-Hard; OpenAI/Gemini near-perfect compliance but accept only a narrow subset of schemas (OpenAI 0.29, Gemini 0.07 coverage on GitHub-Easy; not directly comparable models); Outlines lowest open-source compliance due to timeouts (40 s to 10 min on minItems/maxItems/enum/array schemas) — [arXiv HTML v2](https://arxiv.org/html/2501.10868v2)
- Speed (Llama-3.1-8B median): unconstrained ~15-17 ms/token; Guidance ~6-9 ms (faster, via fast-forwarding); llama.cpp ~27-30 ms; Outlines ~30-47 ms. Compile time: Guidance ~0 s, llama.cpp ~0.05 s, XGrammar 0.1-0.3 s, Outlines 3.5-8 s — [arXiv HTML v2](https://arxiv.org/html/2501.10868v2)
- JSON Schema Test Suite: XGrammar had fewest compile errors (3 categories) but most under-constrained failures (38 categories, i.e. permits invalid output); Guidance 1 under-constrained category — [arXiv HTML v2](https://arxiv.org/html/2501.10868v2)
- Downstream accuracy: constrained decoding gave up to ~4% gains even on GSM8K (80.1% LM-only to 83.7% XGrammar, 83.8% Guidance) — [arXiv HTML v2](https://arxiv.org/html/2501.10868v2)
- XGrammar: splits vocabulary into context-independent tokens (precomputed) and context-dependent (runtime check); claims up to 100x speedup over prior engines, up to 80x end-to-end on Llama-3.1/H100; MLSys 2025 — [arXiv 2411.15100](https://arxiv.org/html/2411.15100v3)
- XGrammar 2 (Jan 2026): targets agentic/dynamic formats; TagDispatch (switch structure when a tag appears), cross-grammar cache, Earley-based adaptive mask cache, JIT compilation; claims >6x faster compilation and near-zero serving overhead — [arXiv 2601.04426](https://arxiv.org/abs/2601.04426)
- llguidance (Rust; C/C++/Python bindings): CFG + large JSON Schema subset + regex; authors claim ~50 us CPU/token mask for 128k vocab, negligible startup; used by OpenAI Structured Outputs; merged in vLLM (v0.8.2), SGLang (v0.4.4), llama.cpp, LLGTRT (TensorRT-LLM), mistral.rs, onnxruntime-genai. Comparisons with Outlines/XGrammar are the authors' own — [GitHub llguidance](https://github.com/guidance-ai/llguidance)
- vLLM structured outputs: backends xgrammar and guidance (default `auto`); modes choice, regex, json, grammar (EBNF), structural_tag; `guided_json`/`guided_decoding_backend` removed in v0.12.0 in favour of `structured_outputs`; with reasoning models enforcement may be disabled inside reasoning unless `enable_in_reasoning=True` (v0.11.2+) — [vLLM docs](https://docs.vllm.ai/en/latest/features/structured_outputs.html)
- Anthropic structured outputs: `output_config.format` json_schema and `strict: true` tool use; GA on Claude API. Supported: object/array/string/integer/number/boolean/null, enum (primitives only), const, anyOf, allOf (not with $ref), internal $ref/$defs, additionalProperties must be false, string formats (date-time, date, uuid, uri...), minItems 0 or 1 only. NOT supported: recursive schemas, minimum/maximum/multipleOf, minLength/maxLength, external $ref. Limits: 20 strict tools/request, 24 optional params, 16 union-typed params; "Schema is too complex" 400; 180 s compile timeout; grammars cached 24 h; refusal or max_tokens stop can break compliance; enum casing may be altered (compare case-insensitively). SDK helpers (Pydantic `messages.parse`) strip unsupported constraints into descriptions and re-validate client-side — [Anthropic docs](https://platform.claude.com/docs/en/docs/build-with-claude/structured-outputs)
- OpenAI Structured Outputs: `text.format` json_schema with `strict: true`; all fields required, additionalProperties false, nullable via type array; recursion via $ref supported; refusals appear as a separate `refusal` content part; first request with a new schema has extra latency — [OpenAI docs](https://developers.openai.com/api/docs/guides/structured-outputs) (page truncated; full subset list and size limits not read)
- "Let Me Speak Freely?" (Tam et al., EMNLP 2024 Industry): format restrictions degrade reasoning, stricter constraints cause larger drops; classification tasks may improve; looser formats reduce variance; two-step (answer in NL then convert) is a compared strategy; key order in the structure can interfere with reasoning — [arXiv 2408.02442](https://arxiv.org/pdf/2408.02442); secondary [alphaXiv](https://alphaxiv.org/overview/2408.02442v3). Only abstract/conclusion-level content seen; model-specific numbers not verified. The paper was criticised (dottxt "Say What You Mean" rebuttal) for weak prompting of the constrained arm [UNVERIFIED RECALL; search that title].

### Inferences
- Keep the Pivot strategy schema in the intersection of Anthropic/OpenAI/llguidance subsets: closed enums, anyOf discriminated unions with a `type` const, no recursion, no min/max. Enforce numeric ranges and cross-field rules in a post-validator.
- Put a `rationale`/`analysis` string field BEFORE action fields, or run a free-reasoning pass then a structuring pass; this addresses the Let Me Speak Freely concern while keeping syntax guaranteed.
- Self-hosted: vLLM + guidance backend for complex/exact schemas, xgrammar for throughput, with a validator backstop.
- Remaining syntactic failure modes under provider enforcement: truncation (`max_tokens`) and refusal; check stop_reason.

### Gaps
- How labs train for schema adherence (SFT/RL on structured data plus constrained decoding at inference) not verified; OpenAI's "Introducing Structured Outputs" post describes both: https://openai.com/index/introducing-structured-outputs-in-the-api/ [UNVERIFIED RECALL].
- Not fetched: Outlines, lm-format-enforcer, SGLang, llama.cpp GBNF (https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md), TensorRT-LLM, Google Gemini structured output (https://ai.google.dev/gemini-api/docs/structured-output) docs.
- No independent 2026 re-benchmark of engines found; JSONSchemaBench is Jan 2025.

## 2. Schema design for plans/strategies and standards alignment

### Takeaway
No single standard covers machine-executable response plans. For credibility: align alerts/envelope with OASIS CAP 1.2 (already used by India's SACHET), use GeoJSON for geometry, borrow ICS/NIMS vocabulary and resource typing for naming, and keep the action vocabulary a Pivot-defined closed discriminated union with PDDL-style preconditions/effects, with export adapters to EDXL-RM / ICS-style outputs.

### Cited Findings
- CAP 1.2 is an OASIS XML standard with digital signatures, geolocation, multilingual alerts and extensibility; backward compatible with 1.1 — [WMO ETRP copy of CAP 1.2](https://etrp.wmo.int/mod/resource/view.php?id=10864); summary [thejeshgn blog](https://thejeshgn.com/2025/05/28/common-alerting-protocol-cap-in-the-indian-context/) (secondary)
- India: SACHET is NDMA's CAP-based alert platform built/maintained by C-DOT; National Disaster Alert Portal and Sachet app launched March 2023; ingests alerts from IMD, NDMA, state SDMAs, INCOIS; RSS feeds link to CAP 1.2 XML — [NIDM report](https://nidm.gov.in/PDF/TrgReports/2025/February/Report_07February2025pk.pdf), [A&N DDM CAP SACHET](https://ddm.andamannicobar.gov.in/CAPSACHET). Coverage (34 vs 36 states/UTs) differs across secondary sources; verify with NDMA.
- EDXL (OASIS): EDXL-RM (request/commit/deploy resources; carried inside EDXL-DE wrapper; v1.0 errata Dec 2009), EDXL-SitRep (situation reports), EDXL-TEP (patient tracking). No incident-action-plan schema found — [EDXL-RM spec](https://docs.oasis-open.org/emergency/edxl-rm/v1.0/cd01/EDXL-RM-SPEC-V1.0.html), [EDXL-SitRep](https://docs.oasis-open.org/emergency/edxl-sitrep/v1.0/edxl-sitrep-v1.0.html), [OASIS EM overview](https://www.oasis-open.org/technology/emergency/page/3/)
- FEMA NIMS: six ICS functional areas (Command, Operations, Planning, Logistics, Intelligence/Investigations, Finance/Admin); NIMS resource typing is the common language for mobilization; links an Incident Action Planning Process PDF but page does not list ICS form numbers — [FEMA NIMS components](https://www.fema.gov/emergency-managers/nims/components)

### Inferences
- Suggested design [Pivot-specific]: `PlanEnvelope{schema_version, domain, domain_pack_version, world_state_id/hash, issued_at, assumptions[], actions[], rationale}`; `Action` = anyOf discriminated by `type` const (deploy_crew, close_road, request_air_tanker, evacuate_zone, backburn, hold...) with typed params; entity references as enums generated per request from world-state IDs (hallucinated IDs cannot be emitted); `start_offset`/`end_offset` as ISO 8601 durations or absolute UTC; preconditions/assumptions as structured predicates `{entity, attribute, op, value}` re-evaluated by the validator against world state.
- Export adapters rather than native formats: ICS-204-like assignment lists, EDXL-RM resource requests, CAP 1.2 for public alerts, GeoJSON (RFC 7946) geometry.
- Domain pack = per-domain enum of action types, units, entity kinds, constraint rules; envelope stays domain-agnostic.

### Gaps
- Not verified this session: NIEM (https://www.niem.gov/), Sendai Framework Monitor data (https://sendaiframework-mm.undrr.org/), OGC SensorThings (https://www.ogc.org/standard/sensorthings/), STAC (https://stacspec.org/), GeoJSON RFC 7946 (https://datatracker.ietf.org/doc/html/rfc7946), PDDL (https://planning.wiki/), OpenAPI/MCP schema details.
- ICS form numbers (201, 202, 203, 204, 205, 215) are recall only [UNVERIFIED RECALL]; check https://training.fema.gov/icsresource/icsforms.aspx
- No existing machine-executable IAP schema standard found.

## 3. Input standardization: adapters, canonical events, versioned world state, model view

### Takeaway
Adapter -> validated canonical event (Pydantic v2) -> append-only event log -> versioned world-state snapshots -> deterministic model-view serializer. No sources were fetched for this question; content is design guidance from recall.

### Cited Findings
- None fetched this session.

### Inferences
- Canonical event fields: event_id, source_id, source_type, observed_at (tz-aware UTC), received_at, geometry (WGS84/EPSG:4326 GeoJSON), value + unit (SI-normalised), confidence (0-1 + method), missing_reason enum (not_measured / sensor_fault / out_of_range / stale), provenance (raw payload hash, adapter_version), schema_version.
- Libraries [UNVERIFIED RECALL; check docs for Oct 2026 versions]: Pydantic v2 (https://docs.pydantic.dev/) for event models and JSON Schema generation (can also generate the LLM output schema); pandera (https://pandera.readthedocs.io/) for CSV/DataFrame validation; Great Expectations (https://greatexpectations.io/) for batch data-quality suites; pint (https://pint.readthedocs.io/) for units; pyproj (https://pyproj4.github.io/pyproj/) for CRS with `always_xy=True`; xarray (https://docs.xarray.dev/) for gridded weather/raster.
- Event sourcing: world state = fold(events up to T); snapshot content-hash recorded in each plan for reproducibility; conflicts resolved by deterministic policy (source reliability rank, recency, quorum) and surfaced as `conflicts[]` in the model view rather than silently merged.
- Model view serializer: stable ordering, fixed rounding, units in field names, scenario time not wall-clock, golden-file tested.

### Gaps
- No sources fetched; all library claims are recall.

## 4. Context-size management for large grids/maps

### Takeaway
Give the model summaries plus retrieval tools rather than raw grids.

### Cited Findings
- None fetched this session.

### Inferences
- Patterns: spatial aggregation into H3/S2 cells (https://h3geo.org/) with min/max/mean, top-k hotspots plus count of omitted items, delta encoding against previous world-state version, ROI crops around fire perimeter, coarse summary + `query_cells(bbox, layer)` tool, run-length encoding of masks. Always declare in the view what was aggregated or truncated.

### Gaps
- No empirical study of spatial tokenisation for LLMs located.

## 5. Tool/MCP design for data-source selection

### Takeaway
Expose each source as a typed tool with output schema and reliability metadata; evaluate selection with labelled scenarios.

### Cited Findings
- MCP revision 2025-06-18 added tool `outputSchema` and `structuredContent` (server must return conforming structured content; recommended also to include serialized JSON text block); also elicitation and resource links — secondary only: [Cisco blog](https://blogs.cisco.com/developer/whats-new-in-mcp-elicitation-structured-content-and-oauth-enhancements), [azukiazusa](https://azukiazusa.dev/en/blog/mcp-structured-output). Official spec not fetched: https://modelcontextprotocol.io/specification/2025-06-18/server/tools
- Anthropic strict tool use guarantees tool input schema conformance (max 20 strict tools/request) — [Anthropic docs](https://platform.claude.com/docs/en/docs/build-with-claude/structured-outputs)
- XGrammar-2 TagDispatch targets tool-call format switching — [arXiv 2601.04426](https://arxiv.org/abs/2601.04426)

### Inferences
- Put source metadata in tool descriptions and results: latency, update cadence, spatial resolution, known biases (e.g. satellite hotspot revisit time, false positives), reliability tier, last_updated; return `freshness` and `confidence` in every result. MCP readOnlyHint annotations [UNVERIFIED RECALL].
- Evaluate with golden scenarios: tool precision/recall, unnecessary calls, argument validity, final-plan quality; reference BFCL (https://gorilla.cs.berkeley.edu/leaderboard.html) and tau-bench [UNVERIFIED RECALL].

### Gaps
- Official MCP spec text and tool-selection eval literature not retrieved.

## 6. Validation-and-repair loops and testing

### Takeaway
Layered fail-closed gate: schema-enforced decoding -> Pydantic parse -> semantic validators (IDs exist, time windows, resource availability, preconditions true against world state, domain-pack constraints) -> simulator dry-run. Failures return structured error lists to the model for bounded repair (2-3 tries), else safe default or human review. Nothing reaches the simulator unvalidated.

### Cited Findings
- Provider enforcement is not absolute: refusal and max_tokens truncation can yield non-conforming output; Anthropic enum casing may change; unsupported numeric/length constraints only validated client-side by SDK helpers — [Anthropic docs](https://platform.claude.com/docs/en/docs/build-with-claude/structured-outputs); OpenAI refusal/incomplete handling — [OpenAI docs](https://developers.openai.com/api/docs/guides/structured-outputs)
- Engines differ in under-constraining (XGrammar 38 categories failing in JSON Schema Test Suite) — [arXiv HTML v2](https://arxiv.org/html/2501.10868v2); a post-decode validator is required regardless of engine.
- Let Me Speak Freely: corrective prompting can reduce errors; parsing failures were not the main driver of gaps — [arXiv 2408.02442](https://arxiv.org/pdf/2408.02442)

### Inferences
- Testing [UNVERIFIED RECALL on tools; check links]: Hypothesis (https://hypothesis.readthedocs.io/) with hypothesis-jsonschema (https://github.com/python-jsonschema/hypothesis-jsonschema) or Pydantic-derived strategies to generate plans and assert invariants (no accepted plan references unknown ID, times monotone, resources not double-booked); mutation/fuzz tests corrupting valid plans; property tests that the model-view serializer is deterministic and idempotent.
- Metamorphic tests: permute source order, change units via adapter, assert identical model view or equivalent plans.

### Gaps
- No source on repair-loop success rates; no literature search on LLM plan validation (e.g. PDDL validator VAL, https://github.com/KCL-Planning/VAL [UNVERIFIED RECALL]).
