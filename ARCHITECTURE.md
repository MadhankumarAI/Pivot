# Pivot architecture: contracts first

Principle: **AI proposes, simulation tests, evaluation measures, human decides.**
Everything between components is a typed, versioned, immutable schema (`src/pivot/schemas/`, schema version `0.1.0`).

## Scope of this repo (decided)
- Schemas, ingestion, validation, tool architecture and **dataset creation** live here.
- **Training is not done here.** The dataset builder will export training files (SFT / preference / RL scenarios); you train on your own GPUs.
- Everything runs in `.venv` (`.venv\Scripts\python -m pytest`).

## Data flow

```
 any source ──raw bytes──▶ IngestRegistry ──▶ SourceAdapter (MappingSpec config, or custom)
                                                   │
                         ┌─────────────────────────┴───────────────┐
                         ▼                                          ▼
                  CanonicalEvent                              RejectedEvent (dead letter, kept)
                         │
                  world.apply_event  (pure reducer, idempotent by event_id)
                         ▼
                  WorldState vN  (immutable; parent_hash chain; content_hash)
                         │  + Changes (entity, attribute, old, new)  ──▶ change detection / replanning
                         ▼
        model view ──▶ strategy model ──▶ PlanProposal (decode-constrained JSON)
                                              │
                              validate_proposal(proposal, world) ──▶ QualityReport
                                              │ ok?        └─ errors ─▶ bounded repair loop
                                              ▼
                         Plan (system-stamped) ──▶ simulator ──▶ EvaluationResult
```

## 1. Input: plug in any source
- `CanonicalEvent` is the only shape downstream sees: `source`, `observed_at` / `received_at` (UTC), `confidence`, `geometry` (GeoJSON, WGS84), typed `payload`, `provenance` (adapter, raw hash, record index), quality `flags`.
- Typed payloads (discriminated on `kind`): hazard, weather, road_status, population, shelter_status, hospital_status, resource_status, field_report (free text), generic (escape hatch for any attribute).
- **Adding a source = writing a `MappingSpec`** (JSON/NDJSON/CSV/text): field paths, unit conversion, enum value maps, timestamp format, lat/lon paths, validity window. No code. Custom parsing = implement the `SourceAdapter` protocol.
- Units are canonical SI and live in the field name (`wind_speed_ms`, `temp_c`). Adapters convert; conversions are flagged `unit_converted`.
- Ingest is **idempotent**: `event_id = hash(source, raw bytes, record index)`. Re-delivering a file changes nothing.
- Bad records are never silently dropped: they become `RejectedEvent` with a code (`missing_field`, `invalid_value`, `timestamp_invalid`, `malformed_record`, `unknown_source`).
- Free text enters as `field_report` and is **not applied** to the world until an extractor tool turns it into typed claims.

## 2. World state
Immutable snapshots, `version`, `parent_hash`, `content_hash`. Referential integrity is enforced on construction (roads/shelters/hospitals/resources must point at real zones). `apply_event` re-validates the changed entity, so a bad update cannot corrupt state. Statuses: `applied | noop | duplicate | unknown_entity | not_structured | invalid`.

## 3. Output: two layers
- `PlanProposal` is what the model emits: `rationale` (first, reason before structure), `strategy_name`, `assumptions`, `actions`.
- `Plan` adds system-stamped fields the model never writes: `plan_id`, `world_state_hash`, `generator` (model id, prompt version, seed, repair attempts).
- Closed action vocabulary (discriminated on `type`): `evacuate_zone`, `set_road_rule`, `deploy_resource`, `open_shelter`, `issue_alert`. A new hazard adds a domain pack of actions; the envelope does not change.
- `assumptions` are machine-checkable predicates (`entity.attribute op value`). Replanning re-evaluates them on each new world state.

## 4. Output quality: four gates, cheapest first
1. **Decode time:** `proposal_json_schema(world)` makes every entity id an enum of ids that exist in this world, so the decoder cannot emit a fake id (use with vLLM structured outputs / XGrammar / Outlines).
2. **Parse time:** Pydantic: closed vocabulary, ranges, unique action ids, no unknown fields.
3. **Semantic:** `validate_proposal` returns *all* problems at once: ids exist, resources not overbooked, shelter open and within capacity, routes not blocked / not closed by the plan / continuous, no contradictory actions, assumptions true now, world hash current. `QualityReport.repair_feedback()` produces the text for the bounded repair loop.
4. **Simulation:** `EvaluationResult` (metrics, safety flags, score, seed, simulator version, weights id). Weights are configuration, not model output.

Only plans passing gates 1-3 reach the simulator. Fail closed.

## 5. Tool-call architecture
- Tool kinds: `data`, `forecast`, `classifier`, `simulator`, `extractor`. One registry; the agent has no other path to the outside world.
- Each tool has a Pydantic args model (extend `PivotModel`: unknown arguments are rejected) and a result model extending `ToolPayload` (`as_of`, `confidence`, `source_ids`).
- `ToolRegistry.dispatch` never raises. It validates arguments, enforces a per-episode call budget, runs the handler under a timeout, validates the result, stamps latency and freshness, and returns a typed `ToolResult` (`ok | error | timeout | denied | stale`) with an error code and `retryable`.
- `function_declarations()` exports provider-agnostic function-calling schemas.
- **System One** (fast classifiers, Jev-style or self-trained) uses `ClassifierQuestion` / `ClassifierAnswer`: choice, score or binary, with a calibrated probability distribution and confidence. Callers act on confidence thresholds, never on a bare label. The backend is behind the tool interface, so Jev, a self-trained model and a rule baseline are interchangeable.

## 6. Versioning and reproducibility
`SCHEMA_VERSION` is stored on events and plans. Content hashes use canonical JSON. A plan records the hash of the exact world state it was generated for. Simulation results record seed and simulator version.

## 7. Simulator and evaluator (`pivot.sim`)
- Zone-graph wildfire model: Rothermel-lineage elliptical spread (Alexander length-to-breadth ratio, mid-flame wind), isotropic flank/spotting floor, wind shift over time, lognormal noise, crew suppression with diminishing returns. Fire arrival time per zone by Dijkstra.
- Evacuation: cohorts depart on a logistic curve after an alert delay, queue on capacity-limited roads, travel, and fill shelters. Fire catches people at home, on burning roads, or at burning shelters. Casualties, stranded, sheltered, hospital overload, burned infrastructure, unnecessary evacuations.
- **Conservation invariant (tested):** protected + casualties + stranded = total population.
- `evaluate_robust` scores a plan over perturbed worlds and ranks by `0.5*mean + 0.5*CVaR10`. Weights are configuration (`ScoreWeights`).
- **Variant B** is a structurally different spread/departure model, never used for training labels. Test/OOD data carry both scores, so ranking stability across model variants is measured (Kendall tau in `report.json`).
- **This is a relative-comparison model, not a predictor of real fires.** Parameters are plausible, not calibrated to a real incident.

## 8. Scenarios and dataset (`pivot.scenarios`, `pivot.dataset`)
- Three layout families (`grid_town`, `valley`, `wui_sprawl`). Splits are disjoint by seed; `ood` uses a family absent from train.
- Candidate teachers (no LLM): random valid, alert-only, nearest-shelter-all-now, ETA-staged, and a simulator-guided local search. Teacher plans from frontier models can be imported (`--import-candidates`), validated and scored the same way.
- Outputs (JSONL): `sft`, `dpo` (preference pairs), `rl_scenarios` (seeds to regenerate worlds with the same simulator), `prompts` (messages + per-world decode schema), `candidates`, `scenarios`, `report.json`, `manifest.json` (hashes).
- Training is done outside this repo. Run: `python -m pivot.dataset.build --out data/v0 --train 400 --workers 8 --tokenizer <HF id>`.

## 9. Live reports: extraction, gate, hypotheses (`pivot.nlp`, `pivot.hypotheses`)
- **English only for now.** `extract()` (rules) turns a message into claims: type, negation, hedging, severity (words, hectares, levels), road/shelter status, location via the gazetteer. A fine-tuned model can implement the same interface.
- **Gazetteer** (built from the world) returns ranked place candidates with calibrated probabilities. "Tara" splits between two places instead of guessing; an exact name is near-certain.
- **Gate** returns `accepted | provisional | needs_clarification | rejected`. Asks carry a question, options with probabilities, the reason, the effect, a default and a deadline. Rules: chatter rejected; any all-clear needs confirmation; missing location/status asks; high-impact road claims need confirmation unless corroborated; ask only when ambiguity or stakes can change decisions.
- **Hypotheses**: weighted world variants ("fire in Z07" / "fire in Z03" / "noise"), reweighted by each report, merged, pruned, capped at K (`choose_k` from the compute budget) and tempered as evidence goes stale. Plans are generated once, then scored against every hypothesis in parallel; `decide_relevance` returns the no-regret evacuations all material hypotheses agree on.
- **Benchmark** (`python -m pivot.nlp.bench`): generates noisy reports from ground truth and reports wrong-accept rate (must be 0), clear-accept, ambiguity handling, chatter rejection, all-clear confirmation, calibration (ECE), ask rate. Pinned as a regression test.

## 10. Open source we use, and what we deliberately keep
| Need | Use | Status |
|---|---|---|
| Schemas, validation, JSON Schema | Pydantic v2 | in use |
| Fuzzy text matching | rapidfuzz | in use |
| Graph routing | networkx | in use |
| Numerics | NumPy | in use |
| Tests | pytest, jsonschema | in use |
| Constrained decoding (inference) | vLLM structured outputs / XGrammar / Outlines (consume `proposal_json_schema`) | planned, on the serving box |
| Training | TRL (SFT / DPO / GRPO), Unsloth; exports already match TRL formats | planned, your GPUs |
| OR baseline | OR-Tools min-cost flow | planned |
| Second simulator for docking | SUMO (traffic), Cell2Fire / SimFire (fire spread) | planned |
| Real-data worlds | osmnx, geopandas, shapely, rasterio, cdsapi | planned |
| Agent loop with human-in-the-loop "ask" | LangGraph (interrupts + checkpoints) | evaluate |
| Statistics for the proof | rliable, scipy | planned |
| Place NER beyond the gazetteer | spaCy | evaluate |

Kept as our own code because nothing off the shelf provides it: the event / world / plan contracts, plan validation against world state, the gate, hypotheses, the dataset builder. The zone-graph simulator is deliberately small: a relative-comparison model that real simulators (SUMO, Cell2Fire) are used to check.

## 11. Fine-tuning plan (`pivot.tasks`, `pivot.dataset.mixture`, `train/`)
One multitask LoRA on Qwen3-8B (QLoRA on 2x16 GB, data parallel). Tasks, selected by a `[TASK:...]` tag in the system prompt:
`plan` 40%, `replan` 20%, `hedge` 15%, `tools` 15%, `scenario` 10%.

**The context loop without heavy latency.** Events and world-state updates are deterministic code (milliseconds). A cheap change-detection step decides whether to call the model at all. When it does, the prompt is the original situation (a cacheable prefix) + the plan in force + a CHANGES list, not the event history. The answer is `keep` or `revise` with a plan valid on the *current* world.

**Tool and source selection.** The agent sees the situation with some parts withheld and calls only tools whose data changes the plan. Labels come from a value-of-information oracle: for every subset of withheld parts, plan with defaults for the rest and score on the true world; the label is the smallest subset within epsilon of the best.

**Scenario generation.** The model writes a small `ScenarioSpec` from text; `scenario_from_spec` renders a validated, runnable world. The model never writes a whole world.

**Labels** are simulator-scored: best of baselines + local search + any imported teacher plans (`--import-candidates`). DPO pairs include the stale `keep` decision as a rejected answer. `pivot.rl.reward` rebuilds the world from a row and scores a completion (hard gates, then the robust simulator score); it is the GRPO reward and the offline evaluator (`pivot.eval.score`), reported under the training simulator (A) and a held-out one (B).

**Format facts verified against the real Qwen3 tokenizer:** tool calls render as `<tool_call>` blocks, results as `<tool_response>`, the final assistant turn carries an empty think block that the `enable_thinking=False` generation prompt also ends with. Loss masking (`train/data.py`) is therefore exact: assistant tokens and `<|im_end|>` only. Covered by tests.

Training is run on your GPUs: see `train/README.md`.

## Known gaps (next)
- Real-data worlds (OSM roads, WorldPop population, ERA5 weather, real fire perimeters) behind the same `Scenario` interface.
- Calibration of the simulator against historical fires (Camp Fire, Kincade) and docking against a second simulator.
- Teacher quality: heuristics plus local search cap label quality; frontier-model teacher plans and expert-written rationales are needed for headroom.
- Per-entity staleness and multi-source conflict resolution in the reducer.
- Spatial join for hazard observations that only have geometry; field-report extractor tool; domain packs for other hazards.
- Tool-call transcripts in the training data (source routing, classifier gating).
