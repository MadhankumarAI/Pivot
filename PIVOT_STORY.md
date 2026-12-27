# Pivot: the full story

*An AI that drafts evacuation plans. Plain code that refuses plans that cannot work. A simulator that tests the rest. A person who decides.*

Written for: a demo audience and reviewers (faculty, industry guide, anyone technical or not). Every number below is copied from a scorecard or log in this repository; the file named beside it is where to check.

---

## 0. The big idea: teach a model how plans are made, not what to do for one disaster

Most "AI for emergencies" systems memorise one domain: a wildfire model, a flood model, an inflation model. Change the event and they are useless.

**Pivot's aim is different.** Chaotic situations, whether a fire front, a tsunami, a war-driven supply shock or an inflation spiral, share the same underlying structure:

| Shared structure | In a wildfire evacuation | In a macro-economic shock |
|---|---|---|
| A changing state, partly observed | fire front, wind, road status | prices, supply, rates, reports |
| Scarce resources to allocate | buses, crews, shelter beds | budget, reserves, fuel, aid |
| Hard constraints | shelter capacity, road connectivity | budget limits, legal and supply limits |
| Actions with timing and dependencies | evacuate zone Z3 by road R5 at T+10 | release reserves, set a rate, ration on day 3 |
| Uncertainty that must be hedged | an unconfirmed fire report | a conflicting data release |
| New information that may break the plan | a road closes | a market moves |
| A need to decide *keep or revise* | keep the plan or replan | hold the policy or change it |

The idea is to fine-tune one model across **both** environments, so that what it learns is the **abstract skill**: read a state, respect constraints, allocate scarce resources over time, hedge uncertainty, notice when the plan has broken, and revise. It should learn the *mathematics of constructing a plan*, not memorise the answer to one issue. The long-term goal is a model that already understands how plans are built, so a new kind of chaos needs little or no new teaching.

This is exactly what the synopsis proposes: one framework with a strategy generator, an environment simulator and a deterministic evaluator, **domain-extensible**, with wildfires and tsunamis and, in the same framework, macro-economic disruptions such as inflation and war.

### What this phase shows
For this phase we demonstrate the idea on **wildfire evacuation**, because it is the domain where every step can be measured end to end: a simulator exists, a plan can be validated, and outcomes can be scored.

### Why the design already points at the bigger idea
- **Domain-independent envelope.** Every plan is the same shape (rationale, assumptions, actions with timing). A new hazard adds a *domain pack* of actions; the envelope, validator and loop do not change (ARCHITECTURE.md, sections 3 and 5).
- **The five tasks are domain-neutral skills,** not wildfire facts: `plan`, `replan` (keep or revise), `hedge` (plan under an uncertain report), `tools` (which information is worth fetching) and `scenario` (turn a description into a testable world).
- **Labels come from a verifier, not from a human's memory.** Anything with a simulator and a validator can generate the same kind of data. Economics needs its own simulator and constraint checker, then the same recipe applies.
- **Held-out structure, not just held-out cases.** We already test on an unseen layout family and an unseen simulator variant; the bigger test is an unseen *domain*.

### What has and has not been shown (say this plainly)
- **Shown:** the recipe works end to end in one domain. The model learned the plan format (the untuned base model produced a valid plan 0% of the time) and the keep-or-revise judgment (84%), and the verifier-in-the-loop design makes it safe.
- **Not yet shown:** that learning transfers across domains. No macro-economic environment exists in the repository yet, and no experiment trains on one domain and tests on another. Held-out towns and an unseen layout family are a weak proxy; they are the same domain.
- **The decisive experiment (next phase):** train on wildfire plus macro-economics, then test on a third, unseen chaotic domain (for example flood response), against a model trained on that domain alone. If the mixed model starts better or needs far less data, that is evidence of abstract planning ability. If not, we learn that now, cheaply.

---

## 0b. The one-minute version (wildfire phase)

When a wildfire moves toward a town, someone has to decide, within minutes, who leaves, by which road, to which shelter, with how many buses and crews, and when to revise that plan because a road just burned. People do this under stress with incomplete information.

Language models can write plans fast, but a plan that *sounds* right is not a plan that *works*. A model can send 4,000 people to a shelter with 1,800 beds, or route a convoy over a road that does not connect to its destination, and it will say so confidently.

**Pivot's idea: nothing the AI writes is trusted until it is checked.**

1. **Observe**: reports and sensor data become a structured picture of the world.
2. **Propose**: a fine-tuned open model (Qwen3-8B) writes a plan as strict JSON.
3. **Verify**: a deterministic validator (plain code, no AI) rejects any plan that cannot run: invented roads, overfull shelters, broken routes, contradictions. A rejected plan is sent back for another attempt. If nothing passes, the system **fails closed**: it shows an alert-only plan, never a bad plan presented as good.
4. **Simulate**: a fire and evacuation simulator plays the plan forward and scores it.
5. **Adapt**: when the world changes, the model decides whether to **keep** the plan or **revise** it.
6. **Decide**: a human makes the final call. Pivot is decision support, not a replacement for emergency managers.

---

## 1. The problem

### Why evacuation planning is hard
- **Fire spreads faster than committees meet.** Wind shifts, spotting and fuel dryness change the front hour by hour.
- **Everything is coupled.** One road closing changes every route, every shelter load, every bus schedule.
- **Constraints are hard, not soft.** A shelter either has room or it does not. A road either connects two places or it does not.
- **Information arrives messy.** "Maybe a fire near Tara, looks like it's spreading" is a real kind of report. Acting on a wrong one wastes lives and trust; ignoring a right one costs more.
- **Evidence is thin.** Real evacuations cannot be rerun to test an idea. Only a simulator lets you try a plan a thousand times.

### Where today's AI falls short (from our own synopsis literature survey)
The survey of 25 national and international papers (our synopsis, Tables 1 and 2) finds the same gap again and again: prototypes and reviews exist for fire-risk prediction, GIS decision support, evacuation-time estimation and humanitarian logistics, but **none provides an end-to-end loop where AI-generated strategies are executed in a representative environment and scored objectively.** Models produce plausible text; nobody checks whether it would work.

### The problem statement (from the synopsis)
> Develop a framework that can generate strategies for complex disruptive events, test those strategies within suitable mathematical or simulation-based environment models, and objectively evaluate their effectiveness using predefined performance metrics and constraints, while keeping the final decision with a human.

Pivot is that framework, built first for wildfire evacuation and designed so other event types can be added.

---

## 2. Why it matters (the benefit to the world)

**Direct benefit**
- **Faster first drafts.** A plan in seconds (4 to 30 s on our GPU when idle) instead of an hour of manual work, so the human spends their time judging, not typing.
- **Safer by construction.** Plans that violate capacity, routing or status rules never reach a screen as "recommended". The system says "I could not produce a valid plan" instead.
- **Testable before it is acted on.** A planner can see the fire front, convoys and shelter loads play out and compare alternatives in a controlled setting.
- **Honest about uncertainty.** Unverified reports are *held* for a second source rather than acted on. Hedged claims stay hedged.
- **Adapts when the world changes.** Blocked road, full shelter, wind shift, new ignition: the system decides whether the current plan still holds.

**Why it is a safe way to use AI in a high-stakes setting**
**The larger benefit is a new way to build planning AI.** If one model learns the structure of planning under chaos instead of one disaster's answers, every new crisis (a flood, a supply-chain break, an inflation shock) starts from a model that already knows how to build a plan, rather than from nothing. That lowers the cost of covering the long tail of rare disasters, which are exactly the ones nobody has enough data for.

The pattern is general: *let the model propose, let verifiable code and simulation dispose.* The verifier works around any model, including a larger commercial one. That makes it a template for putting AI into other safety-critical planning problems (flood response, supply-chain disruption, resource allocation) without trusting the model blindly.

**Alignment with global goals (synopsis)**
- **SDG 11, Sustainable Cities and Communities**: Target 11.5 (reduce deaths and people affected by disasters), Target 11.b (disaster resilience and risk management).
- **SDG 13, Climate Action**: Target 13.1 (resilience and adaptive capacity to climate-related hazards).

**Context.** Fast-moving wildland-urban fires such as Paradise (California, 2018), Mati (Greece, 2018), Pedrógão Grande (Portugal, 2017) and Lahaina (Hawaii, 2023) killed dozens to over a hundred people each, in towns where evacuation time was the deciding factor. We use these real town layouts to test Pivot. (Check exact casualty figures from an authoritative source before quoting them on a slide.)

**What we are not claiming.** Pivot has not been validated on real fires and is not an operational system. See section 11.

---

## 3. What we built (system overview)

```
 reports / sensors ─► ingest ─► WORLD STATE ─► MODEL ─► PlanProposal (JSON)
                                    ▲                          │
                          changes ──┘                    VALIDATOR (code)
                                                  ok? ──no──► retry (up to 4 tries)
                                                   │            └─ still no ► ALERT-ONLY (fail closed)
                                                  yes
                                                   ▼
                                            SIMULATOR ─► EVALUATOR ─► score
                                                   ▼
                                       DASHBOARD ─► HUMAN DECIDES
```

Principle (ARCHITECTURE.md): **AI proposes, simulation tests, evaluation measures, human decides.**

### The five parts
| Part | What it is | Where |
|---|---|---|
| Ingest and world state | Any source becomes a typed `CanonicalEvent`; the world is an immutable, hash-chained snapshot. Bad records are kept as rejected events, never silently dropped. | `src/pivot/schemas`, ingest |
| Strategy model | Qwen3-8B fine-tuned with QLoRA; writes `PlanProposal` JSON | `finetune_kit/` |
| Validator | Deterministic gate; returns *all* problems at once with error codes | `src/pivot/...validate_proposal` |
| Simulator and evaluator | Zone-graph fire spread plus evacuation model; robust scoring | `src/pivot/sim` |
| Dashboard and API | FastAPI backend, React frontend, live link to the model | `src/pivot/api`, `web/` |

### Real design decisions worth noting
- **Closed vocabulary of actions**: only `evacuate_zone`, `set_road_rule`, `deploy_resource`, `open_shelter`, `issue_alert`. The model cannot invent a new kind of action.
- **Rationale comes first** in the JSON, so the reasoning is on the record before the structure.
- **Machine-checkable assumptions**: each plan lists predicates ("road R04 is open") that are re-checked whenever the world changes.
- **The model never writes a whole world.** For scenario generation it writes a small spec; code renders a validated, runnable world.
- **Free text is never applied directly.** An extractor turns it into typed, hedged claims, and a gate decides: accept, provisional, ask for clarification, or reject.

---

## 4. How we collected and built the dataset

There was no public dataset of "situation → verified evacuation plan", so we built one. Principle: **a plan is only a label if it was measured.**

### 4.1 The worlds
- **Synthetic layouts**: `grid_town`, `valley`, and `wui_sprawl` (wildland-urban interface, held out entirely for out-of-distribution testing).
- **Real towns** built from **OpenStreetMap** roads, buildings and facilities, with population from census tags (dasymetric allocation by building density) and **historical hourly weather from the Open-Meteo reanalysis archive**; fuel moisture from the Fosberg/Simard equilibrium relation.
  - Train: Paradise, Lahaina, Mati, Gatlinburg, Pedrógão Grande, Big Bear, Mussoorie, Shimla
  - Dev: Kullu
  - Test: Almora, Estes Park
- Raw OSM and weather responses are stored verbatim with SHA-256 hashes, so every real world is reproducible offline.
- Ignition location is synthetic; towns are as mapped today, not on the historical fire date.

### 4.2 How labels were made (and why they can be trusted)
1. **Many candidate plans per world**: simple baselines (alert-only, nearest-shelter-all-now, ETA-staged), a **min-cost-flow optimum** (OR-Tools, the standard evacuation formulation), random valid plans, and **multi-start simulator-guided search**.
2. **Validation first**: every candidate must pass schema and semantic validation.
3. **Simulator scoring over perturbed worlds** (random spread rate, wind, compliance, traffic, delays) using mean plus CVaR, so a label is not one lucky draw.
4. **Best candidate becomes the label**, chosen using two structurally different simulators (A and B).
5. **A third simulator (C) is never used to choose labels.** It is the held-out check that labels (and later, the model) do not just exploit one simulator's quirks.
6. **Stratified by difficulty** (do-nothing casualty fraction): trivial, moderate, serious, severe, so the data is not dominated by easy cases where doing nothing wins.

This follows established practice: verifier-grounded synthetic data, rejection-sampling fine-tuning, execution-verified data generation. We do not claim it as new.

### 4.3 Dataset specifications (`data/mix_v2`, from `report.json`)
| Item | Value |
|---|---|
| SFT training rows | **7,000** (about **9.8 million** tokens, Qwen3 tokenizer) |
| SFT dev rows | 500 |
| Preference pairs (DPO) | 4,996 |
| RL scenario seeds | 7,000 |
| Held-out test prompts | 400 (towns never seen in training) |
| Out-of-distribution test prompts | 400 (unseen `wui_sprawl` layout) |
| Token budget per example | 4,096 (mean ~1,400; nothing dropped) |
| Real-geometry share | train 43%, dev 49%, test 60%, OOD 0% |
| Difficulty (train worlds) | trivial 201, moderate 1,024, serious 1,244, severe 892 |
| Duplicates | 0 repeated prompts in 7,000 |

**Five tasks in one model** (selected by a `[TASK:...]` tag):
| Task | Share | What the model does |
|---|---|---|
| `plan` | 40% | Situation → full evacuation and resource plan |
| `replan` | 20% | Something changed → keep or revise the plan in force |
| `hedge` | 15% | Plan well when a report is uncertain |
| `tools` | 15% | Call data tools only when they would change the plan |
| `scenario` | 10% | Text description → runnable scenario spec |

**Label quality, measured honestly.** On held-out simulator C, the labels beat the best simple baseline by **+0.049** (95% CI 0.035 to 0.062); better in 47% of worlds, worse in 9%. The labels are good but not miraculous; this caps what imitation can teach.

**Independent audit** (`python -m pivot.dataset.audit`): integrity hashes match, splits are disjoint, 200 of 200 sampled labels re-score as valid, no leakage. See `data/mix_v2/DATASHEET.md` and `REVIEW_PACK.md` (24 plain-English examples for an expert to review).

### 4.4 The simulator and why it is credible *for what it does*
- Zone-graph wildfire model in the Rothermel tradition (elliptical spread, Alexander length-to-breadth ratio, wind shifts, lognormal noise, crew suppression with diminishing returns). Fire arrival per zone by Dijkstra.
- Evacuation: cohorts depart on a logistic curve after an alert delay, queue on capacity-limited roads, fill shelters; fire can catch people at home, on burning roads or at burning shelters.
- **Conservation invariant (tested): protected + casualties + stranded = total population.**
- **Checks** (`data/validation/validation_report.md`): 143 runs, zero violations of conservation, determinism, non-negativity or monotonicity. Evacuating beats doing nothing in 100% of 36 threatened scenarios.
- **Rank stability:** across the three structurally different simulators the ordering of plans agrees (mean Kendall tau about 0.63 to 0.68; the top plan from the A+B ensemble is also top under held-out C in 72% of scenarios).
- **Its stated purpose is relative comparison of plans, not predicting casualties.** It is not calibrated to a real incident.

---

## 5. How we trained the model

| Item | Value |
|---|---|
| Base model | **Qwen3-8B** (open weights) |
| Method | **QLoRA**: 4-bit NF4 base with double quantization, LoRA adapter on all linear layers |
| LoRA | rank 32, alpha 64, dropout 0.05 |
| Kit defaults | 2 epochs, learning rate 1e-4 with cosine schedule and 3% warm-up, effective batch = 8 × number of GPUs |
| Loss masking | Only the assistant's answer tokens (plus the end token) are trained on, verified against the real Qwen3 tokenizer and covered by tests |
| Hardware | Our own GPUs (training); one A100-class GPU for serving |
| Result | Dev loss 0.0452 → 0.0429 |
| Extra stage tried | DPO on 800 simulator-scored preference pairs (no improvement; see section 8) |

Why these choices: **open-source where possible; train and run on our own hardware**, so there is no dependency on a commercial API and the whole pipeline is inspectable and reproducible.

*(Learning rate and epochs are the kit defaults recorded in `finetune_kit/train.py`; confirm against the server's `outputs/train_log.txt` if asked for the exact run.)*

---

## 6. What the model takes in and returns

### Input (a text situation, produced from the world state)
```
[TASK:plan] You are Pivot, a wildfire response planner. ... Use only ids listed in the situation.
SITUATION WS-real:almora_in:200736 v0 t=0min
WEATHER wind=5.4m/s from 279deg temp=31C rh=21% fuel_moisture=4%
ZONES id pop vulnerable fire_now fire_eta_min(-1=not within horizon)
Z06 2518 302 1 49        <- fire is already in Z06, 49 min
ROADS id from to length_m capacity_vph status
R04 Z01 Z06 1386 2400 blocked
SHELTERS id zone free_capacity status
S00 Z07 8117 open
HOSPITALS ... RESOURCES id type quantity zone ...
```
In plain words: zones with populations and fire arrival times, roads with capacity and status, shelters with free space, hospitals, resources, weather.

### Output (strict JSON, `PlanProposal`)
```json
{
  "rationale": "Warn every threatened zone and take no further action.",
  "strategy_name": "Alert only",
  "assumptions": [],
  "actions": [
    {"action_id": "A1", "start_min": 0, "type": "issue_alert", "zone_ids": ["Z16","Z17"], "level": "order"}
  ]
}
```
That example is a real answer from our pipeline's fail-closed fallback. A full plan also contains `evacuate_zone` actions with zone, shelter, route road ids and start time; `deploy_resource`; `set_road_rule`; `open_shelter`; and machine-checkable `assumptions`.

### Other outputs
- **replan**: `keep` or `revise` (plus a revised plan valid on the *current* world).
- **tools**: which data tools to call (or none).
- **scenario**: a small `ScenarioSpec` that code turns into a runnable world.

### What the model can never do
It never executes anything and never writes system-stamped fields (`plan_id`, world hash, generator info). It sees only ids that exist in the world, and every answer is validated before use.

---

## 7. How we validate: four gates, cheapest first

1. **Decode time.** `proposal_json_schema(world)` makes every zone, road and shelter id an enum of ids that *exist in this world*, so the decoder cannot emit a fake id. Invented ids in the tuned model's plans: **0%**.
2. **Parse time (Pydantic).** Closed vocabulary, value ranges, unique action ids, no unknown fields.
3. **Semantic validator (deterministic code).** Returns *all* problems at once:
   ids exist · resources not overbooked · shelter open and big enough · route not blocked · route continuous and ends at the right place · plan does not close its own route · no contradictory actions · assumptions currently true · world hash is current.
4. **Simulation.** Only plans passing gates 1–3 are run, producing metrics, safety flags and a score (seed and simulator version recorded).

**Fail closed.** Up to four attempts (greedy, then sampled at T=0.7). If none validate, the output is an alert-only plan, clearly labelled.

### Why anyone should trust the validator (we audited it, then audited the audit)
`out/eval/validator_audit/AUDIT.md`
1. **Mutation test:** we injected **3,482 faults of 17 kinds** (unknown ids, overbooked resources, over-capacity shelters, blocked or gapped routes, contradictions, stale world hash…) into 280 valid plans over 40 held-out worlds. **All 3,482 were caught, with the right error code.** All 280 unmodified good plans were accepted (false-reject rate 0%).
2. **Independent reference checker:** a separately written checker on plain dicts, run on **3,000 random plans**: same accept/reject on **100%**; identical error-code sets on 99.97% (one edge case in an already-rejected plan).
3. **Against the simulator (outside view):** of 749 plans × 3 seeds, plans the validator passed on capacity had **0** simulated shelter overflow; plans it flagged overflowed in 70% of runs.
4. **Can the audit fail?** We blinded the validator to one rule at a time; the audit noticed every time (10 of 10). A clean pass is not automatic.

**Limits, stated plainly:** the reference checker shares an author with the validator; the faults are ones we thought of; the rules need review by an emergency-management expert.

---

## 8. Results (what actually came out, including misses)

We fixed pass/fail bars *before* seeing results. Source: `out/eval/*/SCORECARD.md`, `WORKLOG.md`.

| Measure | Result | Bar | Verdict |
|---|---|---|---|
| Plans fully valid, first try | 55% | 95% | miss |
| Plans valid with validate-and-retry (up to 4 tries) | **80%** | 95% | miss, but +25 points |
| Invented zone, road or shelter ids | **0%** | ≤ 2% | pass |
| Keep/revise decision correct | **84%** (80% with retry set) | 80% | pass |
| Text to runnable scenario, every field right | **100%** | 60% | pass |
| Plans clearly worse than the safe fallback (held-out C) | **2.5%** | ≤ 5% | pass |
| Gain over best simple baseline (held-out C) | −0.046 [−0.083, −0.010] | CI above 0 | miss |
| Tracking across changing moments vs never adapting | **0.29 vs 0.17** | — | better |
| Tool-choice F1 | 0.40 | 0.80 | miss |

### Compared with Claude Opus on the same 80 prompts
| | Tuned (greedy) | Tuned + retry | Claude Opus (given the schema) |
|---|---|---|---|
| Plan valid | 55% | 80% | **95%** |
| Replan keep/revise accuracy | **84%** | 80% | 56% |
| Needless revisions | **17%** | — | 75% |
| Plan made things worse than doing nothing | **0%** | 3% | 30% |

**Reading it honestly.** The frontier model writes more valid plans and scores higher on average. Our model is much better at knowing *when not to change* a plan and almost never makes things worse, and it runs on our own hardware, is open, and is checked by the same validator. We do **not** claim to beat frontier models overall.

### What we tried that did not help (and said so)
- **Schema-constrained decoding** fixed parsing (90% → 100%) but not validity: the bottleneck is semantic (capacity, route topology), not format.
- **DPO on 800 offline pairs**: validity 53% (SFT 55%), gain on C −0.082 (SFT −0.084). No improvement.
- **A bug we found and fixed:** tool-call F1 looked like 0.33 because the evaluation forced an empty thinking block on the tool-call turn that training never had. Fixed; the true weakness is that the model never abstains from calling a tool.

### Live demo measurement
Of 15 deliberately hard worlds (serious and severe first), **8 produced a valid plan within four tries; 7 failed closed to alert-only.** Failures cluster in `valley` and `wui_sprawl` layouts. Latency: 4 to 30 s typical, up to ~95 s when all retries run.

### What the numbers mean together
The **validator is the reliable part** (3,482/3,482 faults caught). The **model is helpful but not yet trustworthy alone**, which is exactly why the architecture puts the validator, the simulator and the human around it. A modest model inside a strict harness is safer than a strong model trusted blindly.

---

## 9. Reading the dashboard and the landing page

### Landing page
It *is* a simulation. As you scroll, a map burns: the amber front advances and leaves ash. The clock in the top bar (**T+00:00 → T+44:00**) is simulation time, tied to scroll. Scenes: **Observe → Propose → Verify → Simulate → Adapt → Proof**. The big faint numerals 01–06 mark the scene. In **Proof**, huge numbers are the real measured results, including misses (green = hit, red = miss, amber = split).

### Dashboard top bar
Four lights: **api · validator · simulator · model** (green = working). If `model` is not green, live generation replays the last real answer and says so on screen.

### 01 Overview
- **Four headline numbers** against pre-set bars, each labelled *meets bar / close / below bar*. Read them as: plans valid, gain over best baseline, keep/revise accuracy, tracking across changing moments.
- **Decoding-strategy card**: bars for how often plans pass validation under greedy, schema-constrained, retry, and DPO. Longer bar = more valid plans.
- **Simulator variants A / B / C**: three structurally different simulators. **C is held out** from training, so it is the honest one. Higher score = better outcome; "worst" shows the worst case.

### 02 Simulation (the main screen)
A north-up tactical map.
| What you see | What it means |
|---|---|
| **Amber line with sparks** | The live fire front at the current time; sparks drift downwind |
| **Dashed rings labelled "60 min", "120 min"…** | Isochrones: where the simulator says the fire will have arrived by that hour |
| **Orange/red shaded area** | Burned area, interpolated between zone arrival times |
| **Green dots with trails** | Evacuation convoys moving along planned routes |
| **Planned routes with flow** | Roads the plan uses; thickness shows volume |
| **Shelter gauges** | How full each shelter is getting |
| **Zone circles** | Sized by population |
| **Road colour** | Open, congested or blocked |
| **Compass arrow** | Wind direction from the weather data |
| **Grid and scale bar** | Kilometres |
| **Transport bar** | Play/pause (Space), scrub through time |

**How to interpret it:** a good plan has green convoys leaving a zone *before* the fire front and isochrone reach it, shelters filling without overflowing, and no convoy on a road the fire has already crossed. The map is schematic (zone centres and road links, no terrain or road shapes).

**Generate with live model** sends the world to our GPU. The "attempts" panel lists each try and its validator error codes; **valid / fail-closed** shows the outcome. A "replayed from an earlier live run" label means the cache was used.

### 03 Validator
- **Try your own plan**: edit a plan (e.g. change a shelter id to one that does not exist) and press Check; it lists every violated rule.
- **Audit card**: the 3,482 faults, the independent checker, the simulator cross-check. This is the "why trust it" evidence.

### 04 Incoming
Paste a field report. It becomes a **structured claim** (type, negation, hedging, severity, location). A gate then says **accepted / provisional / needs clarification / rejected**. An all-clear or a high-impact road claim is **held** for a second source rather than acted on. Place names like "Tara" that match two places produce a question with probabilities, not a guess.

### 05 Evaluation
The full scorecard with confidence intervals and the head-to-head table (tuned / tuned + retry / Claude Opus). Bars were fixed before results; misses are shown.

### Colour language (consistent everywhere)
**Ember/amber** = fire and warnings · **green** = safe routes and passed checks · **red** = failure or danger · **bone/white** = neutral data.

---

## 10. Tech stack (and why)

| Layer | Choice | Why |
|---|---|---|
| Frontend | React 19, TypeScript, Vite, Tailwind, motion, react-router | Interactive dashboards; confirmed by the team |
| Visuals | Canvas 2D tactical map; WebGL shader (three.js / react-three-fiber) for the landing; Vanta halo and fog | Realistic, non-rotating map; atmosphere only where it adds meaning |
| Backend | FastAPI (Python) | Natural fit with the AI and simulation code |
| Structured output | Pydantic v2 | Validates model output into a predictable contract |
| Strategy model | **Qwen3-8B + QLoRA (open source)**, merged bf16 for serving | Own the model, run on own GPU, no API dependency |
| Training | PyTorch, Hugging Face Transformers, PEFT, bitsandbytes, TRL (DPO) | Standard open stack |
| Constrained decoding | xgrammar | Makes invented ids impossible at decode time |
| Simulator and evaluator | Python + NumPy, custom zone-graph model; networkx for routing | Maximum control; deterministic and repeatable |
| Optimisation baseline | OR-Tools min-cost flow | Standard evacuation formulation, strong label source |
| Real-world data | OpenStreetMap (roads, buildings), census tags, Open-Meteo weather archive | Open data, reproducible |
| Text matching | rapidfuzz gazetteer | Place resolution with calibrated ambiguity |
| Serving | stdlib HTTP model server on the GPU box, SSH tunnel to the laptop | Laptop (GTX 1650, 4 GB) cannot run an 8B model; this keeps the model on our hardware |
| Reliability | Disk cache of real live answers, fail-closed fallback | A demo and a real tool both need graceful failure |
| Testing | pytest (113 tests passing) | Contracts, conservation, validator, API |

*The original synopsis tech-stack proposed an LLM API. We changed it deliberately to train and host an open model ourselves, which is the largest departure from the plan and the main source of the project's value: reproducible, inspectable, and independent of a vendor.*

---

## 11. Honest limits (say these out loud; they build credibility)

- **Cross-domain learning is the hypothesis, not a result.** Only wildfire is built. Macro-economics is in the synopsis and the design, not in the code or the data yet, and nothing here proves the model has learned domain-independent planning.
- **Simulator-verified, not field-validated.** The simulator is plausible and internally consistent, rank-stable across variants, but not calibrated to real incidents. It compares plans; it does not predict casualties.
- **Plan validity is 80% with retries, against a 95% bar.** The system fails closed for the rest.
- **The average plan score is still below the best simple baseline on the held-out simulator** (−0.046, with the severe tier worst at −0.13).
- **Claude Opus is better at producing valid plans.** We beat it on stability, not overall.
- **Tool-choice policy is weak** (F1 0.40): the model over-calls tools.
- **Validator rules need review by an emergency-management expert.**
- **Real towns use today's OSM,** not the map on the day of the fire; ignition points are synthetic.
- **Demo caveats:** only plan generation is live; replans and tool calls replay stored answers; latency varies with GPU load.
- Scope boundaries from the synopsis still hold: no direct deployment, no replacement of human decision-makers, no guaranteed prediction.

---

## 12. What we plan next

**Headline goal: the second domain and the transfer test.**
- **Build a macro-economic environment** with the same three parts as wildfire: a world state (prices, supply, reserves, rates), a deterministic simulator, and a validator for hard constraints (budgets, reserves, legal limits). Reuse the same plan envelope and validator architecture.
- **Co-train one model on both domains** with the same five tasks, so it is rewarded for the shared skill (allocate, schedule, hedge, keep-or-revise) and not for domain trivia.
- **Run the transfer experiment:** hold out a third domain (e.g. flooding) and compare against single-domain models on validity, plan quality and data needed. Pre-register the bars, as we did here, and publish the result whichever way it goes.
- **Measure abstraction directly:** probes such as whether performance on wildfire drops when the economic domain is added (it should not), and whether a plan's structure (ordering, constraint handling) is similar across domains.

**Making the wildfire phase stronger along the way:**

1. **Close the validity gap (80% → 95%).** More on-policy preference data, then reinforcement learning (GRPO) using the validator and simulator as the reward. The validator is already a ready-made, trustworthy reward signal.
2. **Beat the best baseline on severe fires.** Add stronger teacher plans (frontier-model plans, expert-written rationales) so the labels have more headroom.
3. **Fix tool use.** Train the abstain decision explicitly.
4. **Make the simulator more credible.** Dock it against an independent simulator (Cell2Fire, SimFire for spread; SUMO for traffic) and calibrate against historical fires (Camp Fire, Kincade).
5. **Expert review** of the validator rules and the review pack by emergency-management professionals; a pilot on a real local plan.
6. **Go live end to end:** replans and tool calls live, faster serving (vLLM), and a smaller model that can run on a laptop.
7. **Other hazards.** The domain-pack design (new actions, same envelope) is built for floods, tsunamis and, as in the synopsis, macro-economic disruptions.
8. **Real data feeds** (satellite hotspots, live weather) into the ingest layer.

---

## 13. Why you should trust Pivot (the five-line answer)

1. **The model is never trusted.** Every answer is checked by code that audited clean on 3,482 injected faults, an independent checker, and the simulator.
2. **It fails safe.** When it cannot produce a valid plan it says so.
3. **Everything was measured against bars set in advance,** on held-out towns and a held-out simulator, and the misses are published.
4. **It is open and reproducible:** open model, open data, hashed datasets, deterministic simulator, 113 passing tests.
5. **A human decides.**

---

## 14. Demo cheat sheet

- **Launch:** `powershell -ExecutionPolicy Bypass -File scripts/demo.ps1` (after confirming the `serve` tmux session on the GPU box). Full script and Q&A: `DEMO.md`.
- **Good live runs:** estes park #9 (4 s), estes park #115 (10 s), almora #143 (10 s), grid town #96 (21 s).
- **Deliberate fail-closed moment:** valley #74. "This is the point: the system refuses to show a bad plan as good."
- **Do not run the pre-warm script during the demo.**

### Where each fact lives
| Topic | File |
|---|---|
| Architecture and contracts | `ARCHITECTURE.md` |
| Everything we did, in order | `WORKLOG.md` |
| Dataset design and quality | `data/mix_v2/DATASHEET.md`, `REVIEW_PACK.md` |
| Simulator validation | `data/validation/validation_report.md` |
| Model scorecards | `out/eval/tuned_bon/SCORECARD.md`, `out/eval/cmp_*` |
| Validator audit | `out/eval/validator_audit/AUDIT.md` |
| Training kit | `finetune_kit/README_HOW_TO_RUN.txt` |
| Live model setup | `README_LIVE_MODEL.md` |
| Demo script | `DEMO.md` |
| Original plan | `Pivot Synopsis.docx`, `Tech-Stack.docx` |
