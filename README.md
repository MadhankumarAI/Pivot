<p align="center">
  <img src="logo.png" width="96" alt="Pivot logo" />
</p>

<h1 align="center">PIVOT</h1>
<p align="center">
  <i>An AI that drafts evacuation plans. Plain code that refuses plans that cannot work.<br/>
  A simulator that tests the rest. A person who decides.</i>
</p>

<p align="center">
  <a href="#results-measured-not-claimed"><img alt="tests" src="https://img.shields.io/badge/tests-113%20passing-2ea043?style=flat-square" /></a>
  <a href="#results-measured-not-claimed"><img alt="validator" src="https://img.shields.io/badge/validator-3%2C482%2F3%2C482%20faults%20caught-2ea043?style=flat-square" /></a>
  <a href="#results-measured-not-claimed"><img alt="invented ids" src="https://img.shields.io/badge/invented%20ids-0%25-2ea043?style=flat-square" /></a>
  <a href="#"><img alt="model" src="https://img.shields.io/badge/model-Qwen3--8B%20%2B%20LoRA-orange?style=flat-square" /></a>
  <a href="#"><img alt="stack" src="https://img.shields.io/badge/stack-FastAPI%20%2B%20React-blue?style=flat-square" /></a>
  <a href="#"><img alt="status" src="https://img.shields.io/badge/status-phase%201%20%E2%80%94%20wildfire-ember?style=flat-square&color=d35400" /></a>
</p>

---

## The idea, in one paragraph

Most "AI for emergencies" systems memorise one domain — a wildfire model, a flood model, an inflation model — and are useless the moment the event changes. **Pivot's bet is that chaotic situations, whatever triggers them, share the same underlying structure**: a changing state that's only partly observed, scarce resources to allocate, hard constraints, actions with timing and dependencies, uncertainty that has to be hedged, and a constant need to decide *keep the plan, or revise it*. If a model can be taught that structure — not memorised answers for one disaster — it should transfer to a new kind of chaos with little or no new teaching.

This repo is **phase one**: wildfire evacuation, built end to end, because it's the domain where every step can actually be measured. Macro-economics is the planned second domain — the real test of the idea.

```
observe  →  propose  →  verify  →  simulate  →  adapt  →  a human decides
```

**Nothing the model writes is trusted until it is checked.** A plan that *sounds* right isn't a plan that works — a language model can send 4,000 people to a shelter with 1,800 beds and say so with total confidence. So every plan passes through a deterministic validator (plain code, no AI) before it ever reaches a simulator or a screen, and if nothing passes, the system **fails closed** to an alert-only plan instead of showing a bad plan as good.

---

## See it

<p align="center">
  <img src="assets/screenshots/landing.png" width="100%" alt="Landing page — the page is the simulation, a fire front advances as you scroll" />
</p>

<table>
<tr>
<td width="50%">
<img src="assets/screenshots/simulation.png" width="100%" alt="Simulation page — live fire and evacuation on a real town" />
<p align="center"><sub><b>Simulation</b> — a real town (Estes Park), fire front, planned routes, shelters filling, replayed minute by minute.</sub></p>
</td>
<td width="50%">
<img src="assets/screenshots/plan-draft.png" width="100%" alt="The model drafting a plan as strict JSON" />
<p align="center"><sub><b>Propose</b> — the fine-tuned model writes the plan as strict JSON: rationale first, closed action vocabulary, zero invented ids.</sub></p>
</td>
</tr>
<tr>
<td width="50%">
<img src="assets/screenshots/validator.png" width="100%" alt="Validator page — deterministic checks and a try-your-own-plan editor" />
<p align="center"><sub><b>Validator</b> — plain code rejects anything that can't run, and lets you edit a plan live to see it get rejected.</sub></p>
</td>
<td width="50%">
<img src="assets/screenshots/incoming.png" width="100%" alt="Incoming data page — free-text field reports turned into structured, gated claims" />
<p align="center"><sub><b>Incoming</b> — messy field reports become structured claims, gated on confidence, held as competing hypotheses.</sub></p>
</td>
</tr>
<tr>
<td width="50%">
<img src="assets/screenshots/overview.png" width="100%" alt="Overview page — measured results against pre-set bars" />
<p align="center"><sub><b>Overview</b> — every headline number, against a bar fixed before results were seen.</sub></p>
</td>
<td width="50%">
<img src="assets/screenshots/data-and-model.png" width="100%" alt="Data & Model page — how the dataset and the model were built" />
<p align="center"><sub><b>Data & Model</b> — how the dataset was built, and why the numbers can be trusted.</sub></p>
</td>
</tr>
</table>

---

## How it works

```
 any source ──raw bytes──▶ Ingest (OSM, weather, satellite hotspots, free text)
                                │
                        CanonicalEvent ──▶ WorldState  (immutable, versioned, hash-chained)
                                │
                model view ──▶ fine-tuned model ──▶ PlanProposal  (strict JSON, rationale first)
                                                        │
                                     ┌──────────────────┴──────────────────┐
                                     ▼                                     ▼
                         ❌ validator rejects               ✅ validator passes
                      (fake id · overfull shelter ·                 │
                       broken route · contradiction)                ▼
                                     │                     🔥 fire + evacuation simulator
                              retry, up to 4 tries                   │
                                     │                                ▼
                              still failing? ──────▶ fail closed to  scored outcome
                                                      ALERT ONLY           │
                                                                           ▼
                                                                   a human decides
```

| Layer | What it does |
|---|---|
| **Schemas** | Typed, versioned contracts for every event, world state, plan and tool call. A new hazard adds a *domain pack* of actions — the envelope never changes. |
| **Ingest** | Adapters for OpenStreetMap, historical weather, satellite fire hotspots. Re-delivering the same data changes nothing; bad records are kept, never silently dropped. |
| **Validator** | Deterministic code. Checks ids exist, shelters aren't overbooked, routes connect, nothing contradicts. Audited with **3,482 injected faults — all caught.** |
| **Simulator** | A zone-graph wildfire + evacuation model, in **three independent variants** — one of which is *never* used to choose training labels, so we can tell the model hasn't just learned one simulator's quirks. |
| **Dataset** | Every training label is a plan that was *measured* by the simulator, not written by hand. |
| **Fine-tuned model** | Qwen3-8B + LoRA, trained on five tasks: plan, replan (keep/revise), hedge (plan under an uncertain report), tools (when to fetch data), scenario (text → runnable world). |
| **Dashboard** | FastAPI backend + React frontend. A flat, north-up tactical map, live generation on a real GPU, and an evidence trail for every number shown. |

---

## Results (measured, not claimed)

Pass/fail bars were fixed **before** any results were seen.

| Measure | Result | Bar | |
|---|---:|---:|:--:|
| Invented a road, zone or shelter that doesn't exist | **0%** | ≤ 2% | ✅ |
| Keep/revise decision matches the simulator's verdict | **84%** | ≥ 80% | ✅ |
| Text description → correct runnable scenario | **100%** | ≥ 60% | ✅ |
| Plans clearly worse than the safe fallback (held-out sim) | **2.5%** | ≤ 5% | ✅ |
| Plans fully valid, first try | 55% | ≥ 95% | ❌ |
| Plans valid with validate-and-retry (up to 4 tries) | 80% | ≥ 95% | ❌ |
| Gain over best simple baseline, held-out simulator | −0.046 | > 0 | ❌ |
| Tool-choice F1 | 0.40 | ≥ 0.80 | ❌ |

**vs. Claude Opus, same 80 prompts:** Opus writes more valid plans (95%). Our tuned model is far better at knowing *when not to change a plan* (84% vs. 56%) and almost never makes things worse (0–3% vs. 30%) — and it runs on our own hardware, open, checked by the same validator. We do **not** claim to beat frontier models overall.

The misses are reported alongside the wins on purpose. See [`out/eval/`](out/eval) for every scorecard and [`PIVOT_STORY.md`](PIVOT_STORY.md) for the full, honest write-up.

---

## Try it

```bash
# backend
pip install -e .
python -m pivot.api.server          # http://127.0.0.1:8000

# frontend
cd web && npm install && npm run dev   # http://127.0.0.1:5173

# tests
python -m pytest -q                 # 113 passed
```

Live model generation needs a GPU server — see [`README_LIVE_MODEL.md`](README_LIVE_MODEL.md). Without one, the dashboard still runs fully against pre-computed scorecards and cached runs.

To rebuild the dataset from scratch:
```bash
python -m pivot.dataset.build_mix --out data/mix_v2 --workers 10 --tokenizer Qwen/Qwen3-8B
```

To fine-tune on your own GPUs, see [`finetune_kit/README_HOW_TO_RUN.txt`](finetune_kit/README_HOW_TO_RUN.txt) or [`train/README.md`](train/README.md).

---

## Tech stack

`Python` · `Pydantic` · `NumPy` · `NetworkX` · `pytest` — core engine
`FastAPI` — API layer
`React` · `TypeScript` · `Vite` · `Tailwind` — dashboard
`Qwen3-8B` · `LoRA / QLoRA` · `TRL` — fine-tuning
`OpenStreetMap` · `Open-Meteo` — real-world grounding for 12 towns

---

## What's honest about this

- **Cross-domain transfer is the hypothesis, not a result yet.** Only wildfire is built. The decisive experiment — train on two domains, test on a third, unseen one — hasn't been run.
- **Simulator-verified, not field-validated.** It's internally consistent and rank-stable across variants, but not calibrated against real fires.
- **Plan validity tops out at 80% with retries**, against a 95% bar. The system fails closed for the rest, by design.
- **Tool-use policy is weak** (F1 0.40) — the model over-calls tools and almost never abstains.

Full honest limits: [`PIVOT_STORY.md §11`](PIVOT_STORY.md).

---

## Project structure

```
src/pivot/        the core engine — schemas, ingest, validator, simulator, dataset builder, eval
web/               React dashboard + landing page
finetune_kit/      a self-contained fine-tuning kit (ship this to any GPU box)
train/             in-repo training scripts (TRL / LoRA / QLoRA / DPO / GRPO)
data/              cached real-world data + dataset manifests (large files rebuilt, not stored)
out/eval/          every scorecard, with pass/fail bars fixed in advance
tests/             113 tests
```

---

## What's next

The headline goal: **build the macro-economic environment, co-train one model on both domains, and run the transfer test** — hold out a third domain entirely, and see whether the mixed model needs less data to learn it than a model trained on that domain alone. Pre-register the bars. Publish the result either way.

See [`PIVOT_STORY.md §12`](PIVOT_STORY.md) for the full roadmap.

---

<p align="center"><i>AI proposes. Simulation tests. Evaluation measures. A human decides.</i></p>
