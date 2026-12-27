# Pivot work log

Running record of what was done, why, and what came out. Newest entries at the bottom. Numbers are copied from the
scorecard files named in each entry.

## Up to 2026-10-31 (summary)
- Built the dataset (data/mix_v2: simulator-verified multi-task rows, real-town worlds, held-out simulator C), the
  QLoRA fine-tune kit (finetune_kit/), and trained Qwen3-8B on the server (dev loss 0.0452 -> 0.0429).

## 2026-10-31 evaluation tooling (src/pivot/eval/)
- doctrine.py: 7 rule-based soundness checks. Labels themselves pass only ~2/3 (they hedge against forecast error),
  so the pass threshold was set to 0.55 instead of 0.80, with the reason written next to it.
- scorecard.py: validity, gain over best simple baseline on simulators A/B/C (C held out), share of achievable
  gain captured, keep/revise accuracy, adaptation gain, hedge, tools F1, scenario accuracy; bootstrap CIs; pass
  thresholds fixed before results.
- episodes.py: moment sweep, 20 worlds x 3 successive changes, closed loop, scored against never-adapt,
  alert-only and best-found plan per moment.
- selftest.py + `episodes selftest`: perfect answerer ~100%, alert-only ~0%. Scorecard is not the thing at fault.
- Server (~/pivot_train/pv): shipped src + data/raw_cache, python 3.10 StrEnum shim, prompts verified byte-identical.

## 2026-10-31 results, tuned model (out/eval/tuned/SCORECARD.md, out/eval/episodes/tuned/EPISODES.md)
- Plans fully valid 55% (need 95%); main failure shelter_capacity_exceeded (12/40), then route_discontinuous (7).
- Gain over best simple baseline on C: -0.084 overall; valid-plans-only +0.014 [-0.02, +0.05] (not significant).
- keep/revise accuracy 84% PASS; scenario 100% PASS; tools F1 0.33 FAIL (model writes a plan instead of calling tools).
- Episodes: tracking ratio 0.29 vs never-adapt 0.17 (C); difference +0.02 [0.004, 0.041]; decision accuracy 53%.
- Base model (untuned, 39 prompts): 0% schema-valid. Shows fine-tuning taught format, not that it beats generic LLMs.

## 2026-11-01..03 constrained decoding (out/eval/tuned_con/SCORECARD.md)
- lm-format-enforcer too slow and broken on transformers 5; switched to xgrammar (finetune_kit/generate_eval.py --constrained).
- Result: parses 90% -> 100%, but fully-valid plans stay 55%; route_discontinuous 7 -> 11. Gain unchanged (-0.084).
- Conclusion: format was not the bottleneck; capacity and route topology are semantic constraints.

## 2026-11-03 next: best-of-N with validator (propose, validate, retry)
- (entries below)
- 2026-11-03: wrote src/pivot/eval/bestofn.py (greedy answer kept if valid; otherwise up to 8 samples at T=0.7, first
  valid wins; unsolved rows fail closed). Launched on the server in tmux pivot_bon -> outputs/quick_tuned_bon.jsonl.
- 2026-11-03: user asked for a dashboard/website like the Cortex screenshot (shadcn, motion graphics, 3D, clear
  simulation view) with the simulator, validator and incoming data connected and shown in the sidebars.
  Decision: FastAPI backend (src/pivot/api) exposing the real code (scenarios, baselines, model answers, validator,
  simulator, incoming reports/changes); Vite + React + TS + Tailwind + shadcn-style components + motion + react-three-fiber
  frontend in web/. Fire/evacuee replay is derived from the simulator's fire arrival times and the plan's schedule;
  all outcome numbers come straight from simulate().
- 2026-11-03: src/pivot/api/server.py written and tested (catalog, world, plans incl. model answers, validate, simulate with
  replay cohorts, report -> extraction/gate/hypotheses, episode, scorecards). Bug fixed: Issue has entity_id not entity.
  Note: killing a stale server needs Get-CimInstance (pkill missing; two servers can share a Windows port).
- Glassmorphic, highly interactive design with smooth motion requested; frontend in web/ (Vite+React+TS+Tailwind+shadcn+motion+r3f).
- 2026-11-03: new brief: Stripe-style separate dashboard page + glass-morphism landing page (features, what Pivot does, additions,
  impact) with the user's Spline bot embedded (iframe, chat messages cropped out). Frontend scaffolded in web/ (tailwind tokens,
  glass utilities, shadcn-style primitives, api client, routing "/" landing and "/dashboard", r3f SimScene with fire, evacuees, shelters).
- 2026-11-03: web deps installed (tailwind3, motion, three, r3f, drei, radix, lucide, router). Wrote state/workspace.tsx (shared run/plan/validation/
  simulation/event-feed state), pages/Dashboard.tsx (Stripe-like shell: glass nav, topbar, right rail), next: RightRail, dashboard views, Landing.
- 2026-11-03: Landing.tsx (glass hero with Spline iframe cropped via CROP const, floating parallax chips, flow, bento features, honest evidence
  numbers, impact, roadmap) and dashboard views (Overview, Simulation 3D with transport, Validator, Incoming, Evaluation) + RightRail written.
  Fixed lucide-react/react-router-dom missing from interrupted npm installs. tsc clean, vite build ok. Headless screenshots in out/shots/.
  Fixes after first look: Radix ScrollArea table-width overflow, CountUp initial value, scene camera/label sizing.
  Run: API `python -m pivot.api.server` (port 8000) + `cd web && npm run dev` (port 5173, proxies /api).
- 2026-11-03: Landing bento gap fixed; sim camera pulled back. Spline iframe shows blank grey in headless Chrome (third-party scene, WebGL);
  must be checked in a normal browser and CROP adjusted. Best-of-N run was 17/31 retry rows done at 18:17 IST (check outputs/bon.log).

## 2026-11-03 - Best-of-N validate-and-retry measured
- Server run finished (105 min). Greedy valid on 84/115 rows; the other 31 got up to 8 samples (T=0.7), first validator-passing one wins. 18/31 solved (13 never valid in 8 tries). Output: out/eval/quick_tuned_bon.jsonl, scorecard in out/eval/tuned_bon/.
- Plans fully valid 55% -> 80% (bar 95%, still FAIL). Replan executed-valid 64% -> 84%. Keep/revise 80% (PASS, borderline).
- Share of achievable gain on held-out C: 0.255 -> 0.49 (bar 0.5, just under). Gain over best baseline on C still negative (-0.046 [-0.083,-0.010]), driven by the severe tier (-0.13); this includes fallback to alert-only for the 20% that never validate.
- Needless-revision rate 0.167 (bar 0.15) FAIL. Tools F1 0.33 FAIL (unchanged).
- Takeaway: validator-in-the-loop helps validity a lot but does not make the strategies beat the best simple baseline. Next lever: DPO/RL with validator+simulator reward, and fix tool-call behaviour.

## 2026-11-03 - Tool-call protocol fix, frontier comparison
- ROOT CAUSE for tools F1 0.33: eval forced an empty <think></think> block on the tool-call turn, but in training only the FINAL answer turn has it (the tool-call turn starts straight after "assistant\n"). Fixed in finetune_kit/generate_eval.py (tool rows no longer force think; --legacy-think restores old behaviour). Verified by rendering the Qwen3 template on the server.
- Re-run on all 60 tool rows of eval_test (30 need a call, 30 need none): F1 0.40, exact set 28%, called an unneeded tool 65%, missed a needed one 12%, abstained correctly 0/30. So the model now calls tools but never declines; need-for-a-tool is not derivable from '?'/'not loaded' markers (409 of 1043 training rows with markers have no call), so this is a decision-policy weakness, not a format bug. Still FAIL (bar 0.8). Output out/eval/tools60_tuned.jsonl.
- Frontier comparison: Claude Opus (8 subagents, single attempt, given same messages PLUS the json schema, told not to run code/read files) on the same 80 plan/replan/hedge rows. Files out/eval/frontier/, scored in out/eval/cmp_{frontier,tuned,tuned_bon}/.
  - frontier: plan valid 95%, hedge 100%, replan valid 100%; gain over best baseline on C +0.047 [-0.025,+0.123]; replan keep/revise accuracy 56%, needless revisions 75%; harm rate 30%; doctrine all-pass 25%.
  - tuned (greedy): plan valid 55%; C gain -0.084; replan acc 84%; needless 17%; harm 0%.
  - tuned + retry: plan valid 80%; C gain -0.046; replan acc 80%; harm 3%.
  - Reading: the frontier model is better at producing valid, higher-mean plans; the tuned model is better at knowing when NOT to change a plan and almost never makes things worse. "Better than generic LLMs" is NOT established overall. Caveats: n=80, wide CIs; subagents had tool access (instructed not to use); frontier saw the schema.
- Dashboard Evaluation page now has a head-to-head card (tuned / tuned+retry / Claude Opus on the same 80 rows); API /api/scorecards serves cmp_* files.

## 2026-11-03 - Validator audit (src/pivot/eval/validator_audit.py -> out/eval/validator_audit/{AUDIT.md,audit.json})
- Mutation test: 3482 injected faults of 17 types into 280 valid plans over 40 held-out worlds; all caught with the right code; 280/280 good plans accepted.
- Reference checker (separate code path, plain dicts): 3000 random plans, same accept/reject on 100%, identical error-code sets on 99.97%. The 1 difference is an edge case in an already-rejected plan (zone evacuated twice, first shelter id unknown); production left unchanged.
- Versus the simulator (749 plans x 3 seeds): plans the validator passed on capacity (699) had 0 simulator shelter overflow; flagged ones (50) overflowed in 70% of runs. Plans with route flags score 0.424 vs 0.460; valid 0.454 vs invalid 0.429 (small differences).
- Sensitivity: blinding the validator to any one rule is noticed by the audit (10/10), so the clean pass is not automatic.
- Limits: same author/rule list for the reference checker; faults are ones we thought of; rules still need expert review. Dashboard Validator page has a "Can the validator be trusted?" card; /api/scorecards serves validator_audit.

## 2026-11-04 - DPO result, landing redesign
- DPO (800 simulator-scored pairs, lr 2e-5, beta 0.1, 1 epoch from the SFT-merged model; 2h08m; train reward accuracy 0.925) scored on the 115-prompt quick set (out/eval/dpo/): plans valid 53% (SFT 55%), replan executed-valid 64% (same), hedge valid 80% (73%), gain over best baseline on C -0.082 [-0.151,-0.018] (SFT -0.084), share of achievable gain 0.28 (0.25), keep/revise 84% (same). Tools F1 0.54 on the 15 quick tool rows (SFT 0.33 under the old, mismatched prompt; not like-for-like). Conclusion: DPO on 800 offline pairs did not improve validity or plan quality; validator-in-the-loop retry (80%) remains the best lever. Not run: more pairs, on-policy pairs, or RL.
- Landing page redesigned after user feedback ("cards with no purpose"): Stripe-style homepage built with Claude's Design canvas, https://claude.ai/artifact/Tbxs6r8z4DGWvbJfJPbar8 (private). Uses logo.png (project root). Not yet ported into web/src/pages/Landing.tsx.

## 2026-11-04 - Immersive landing page (web/src/pages/Landing.tsx, landing/ShaderBg.tsx, landing/landing.css)
- Replaced the card-based landing after user feedback. Concept: the page IS the simulation. A fixed WebGL shader draws a topographic map; a fire front (ignition lower-left, uphill burns faster, noise-bent edge) advances with scroll progress, leaving ash; a lamp follows the cursor. HUD clock reads scroll as simulation time T+00:00 to T+44:00.
- Type: Big Shoulders Display (signage), Instrument Serif italic (voice), Martian Mono (data). Palette: ink, ember, amber, bone, route-green; no purple. Final scene flips to a bone "paper" section with a burnt top edge and a magnetic "Open the dashboard" orb. Uses logo.png (web/public/logo.png).
- Scenes: Observe (typed reports + parsed claims), Propose (plan JSON streaming), Verify (counter + scanning check list), Simulate (outlined T+44, variant bars), Adapt (KEEP/REVISE flip), Proof (huge honest numbers, hits and misses). All numbers are from the scorecards/audit; examples are labelled illustrative.
- Bug found and fixed: R3F gave the ShaderMaterial a copy of the uniforms object, so mutating my object did nothing (fire never advanced). Fix: write through the material ref.
- Verified with headless Chrome driven over CDP (scripts in the scratchpad, not in the repo): hero, observe, propose, verify, simulate, adapt, proof and paper sections render; tsc and vite build clean. Not verified: real-GPU frame rate, mobile widths, reduced-motion appearance, the logo on a real display.

## 2026-11-04 - Dashboard redesign ("command room")
- Same brief as the landing (distinctive type, committed palette, atmosphere, orchestrated motion, no generic cards). Scoped theme `.pvd` in web/src/pages/dashboard/dashboard.css; shell rewritten in Dashboard.tsx; primitives restyled (square, uppercase, thin bars); PageHead/Stat rewritten in views.tsx.
- Look: Big Shoulders Display for page titles, nav and numerals; Instrument Serif italic for subtitles; Martian Mono (condensed via its width axis) for data. Ink theme by default (ember accent, route-green OK, amber warn) and a bone "paper" theme toggle; hairline panels with ember corner marks; staggered CSS page reveals; status LEDs (api, validator, simulator) and a T+ clock in the top bar.
- Atmosphere: the landing's WebGL fire map sits behind the dashboard and its fire front follows the simulation playback time (t / horizon). Toggle in the nav; falls back to CSS contours without WebGL. 3D simulation stage recoloured (dark ground, bone zones, ember rings).
- Overview now also lists the DPO run (API serves out/eval/dpo).
- Verified by headless Chrome screenshots of all five pages plus the paper theme; tsc and vite build clean. Not verified: real-GPU performance with two WebGL contexts on the Simulation page, narrow screens, the live fire-front sync while playing.

## 2026-11-04 - Tactical map replaces 3D scene; dashboard calmed; Vanta halo + fog on landing
- User feedback: the 3D simulation looked unrealistic and auto-rotated for no reason; the dashboard had too much happening to focus on. Videos shared (titles only retrievable, no transcripts): "4 Foundational UI Design Principles | C.R.A.P." and "The UX Psychology Behind Apps People Can't Stop Using". Applied C.R.A.P. (contrast, repetition, alignment, proximity) and cognitive-load reduction; no claim about what the videos say beyond their titles.
- New web/src/components/sim/TacticalMap.tsx (2D canvas, north-up, fixed unless the viewer pans/zooms): metric grid in km, scale bar, wind arrow from weather, zones sized by population, roads by status, planned routes with flow, convoys, shelter fill gauges, burning area interpolated (inverse-distance) from per-zone fire arrival times. Roads/zone positions are schematic (no terrain or road shapes); the page says so. SimScene.tsx (3D, auto-rotate) is no longer used.
- Dashboard simplified: atmosphere shader off by default, live panel closed by default, run list replaced by one Run select, plan tabs replaced by one Plan select, three HUD boxes merged into one line, duplicate validator card and held-out-run table removed, quieter card titles, smaller page titles (no kicker/serif subtitle), ember corner marks only on the focus panel, shorter stagger animation, solid bars.
- Landing: closing "Step inside" scene with Vanta HALO (ember palette) and Vanta FOG behind the paper section. Vanta needs three r134, so it runs on an aliased copy (three-r134) passed via the THREE option, mounted only while the section is near the viewport and destroyed after; reduced-motion/no-WebGL keep the CSS fallback. Bug fixed on the way: Vanta registers on window.VANTA instead of exporting a function.
- Verified with headless Chrome screenshots; tsc and vite build clean. Not verified: real-GPU performance of three simultaneous WebGL contexts near the page end, narrow screens.
- Halo repositioned: instead of Vanta xOffset/yOffset (tuned for one viewport), the halo now lives in a square stage that wraps the button (web/src/pages/landing/landing.css .halo-stage), so it stays centred at any size. Checked at 1440x900, 1763x1000 and 390x844; footer links wrap on phones.

## 2026-11-04 - Live model path (laptop dashboard -> A100 model)
- Laptop is an HP Victus: GTX 1650 4 GB, 7.3 GB RAM, so Qwen3-8B (about 5 GB at 4-bit) cannot run locally at usable speed. Model served on the GPU box instead: finetune_kit/serve_model.py (stdlib HTTP server, merged SFT model in bf16, localhost only), reached via SSH tunnel (scripts/connect_model.ps1|sh).
- API: src/pivot/api/live.py adds GET /api/model/status and POST /api/generate (greedy, then up to 3 sampled retries, validator on every answer, fail closed to alert only). Enabled with PIVOT_MODEL_URL.
- UI: "Generate with live model" on the Simulation page, model status light in the top bar, attempts listed. Tested end to end through the browser: grid_town plan-test-127 produced a valid plan in 27.9 s; via the API on 4 held-out worlds: 3 valid on the first (greedy) try, 1 failed all 4 tries and failed closed.
- Not yet done: re-score the quick set through the served bf16 model; replans/tools live; vLLM for speed.
- Landing: closing scene now has glassmorphism over the Vanta halo (frosted disc button and floating chips; halo ring passes behind them).

## 2026-11-04 - Demo hardening (day before the demo)
- One port: the API now serves the built web app (web/dist) with SPA deep links, so the demo is a single process. scripts/demo.ps1 builds if needed, opens the SSH tunnel, starts the API with the project venv, checks model + scorecards, opens the browser. (When run through a captured pipe it appears to hang because the spawned API/tunnel inherit the pipe; in a normal terminal it returns.)
- Safety net: every finished live generation is cached (out/live_cache.json). If the model server or tunnel is down, the same request replays the last real answer, flagged "cached" and labelled in the UI; an uncached request returns a clear error. Tested with a dead model URL. scripts/prewarm_live.py runs real generations for a spread of held-out worlds to fill the cache.
- Map: hourly fire-arrival isochrones (marching squares on the interpolated arrival field), a crisp live fire-front line, downwind sparks, convoy trails; label declutter; card height now fits the viewport (checked at 1366x768 and 1920x1080). Autoplay starts after a live generation; Space toggles playback.
- DEMO.md: 6-minute script, quotable numbers, honest answers to hard questions, known rough edges.
- Tests: 113 passed. tsc and vite build clean.
- Live latency depends on GPU load: 4-28 s typical per plan when idle, up to 95 s when all retries run, 74 s observed while the pre-warm job shared the GPU. Do not run the pre-warm during the demo.

## 2026-12-27 - Planner council and the 3D page
- Why: in 11 of the 19 cached live answers the plan moved no one, 9 of those with open roads, and aircraft were almost never used. No time to retrain.
- Council (src/pivot/council.py, api/council.py, POST /api/council): the model's plan competes with alert-only, two rule planners, two optimiser plans and a simulator-guided search. Fewest expected casualties on simulators A and B wins, all plans pass the validator, C is reported only. The model's plan is replaced only if another saves at least 1% more.
- New action airlift_zone (src/pivot/airlift.py), left out of the model's own schema. Seats, speed and start-up time are assumptions. Engine gained trace, airlift log and an arrival cache. Existing plans score the same on all 1,006 compared values.
- Results over the 19 worlds, model to council: A 28,708 to 16,148, B 42,833 to 25,489, C 69,262 to 42,509 (measured before the 1% rule).
- 3D page (/live, web/src/pages/live): MapLibre terrain and imagery, OpenStreetMap streets and buildings, three.js layer for smoke, people, plan arcs and helicopter. Four acts: model alone, many futures, two outcomes, break it. The camera moves only on a user action. Tiles are cached for offline use (scripts/cache_tiles.py, api/geo.py).
- Found on the way: one simulator link near Estes Park (via area Z03) has no mapped through street, so it is drawn dashed. One web build came out blank with two copies of React. The cause was not found; vite now dedupes React and demo.ps1 rebuilds if it sees two copies.
- demo.ps1: -Offline and -NoBrowser, rebuild when stale, memory warning, council warm-up, opens /live.
- People and roads: the engine can log who enters each road per step (road_log, observes only). The 3D page draws people leaving homes, escorted convoys timed by the simulated departures, arrivals, a convoy ride, roads coloured by load and a traffic panel per road. Figures, vehicle types and escorts are illustration, and the page says so.
- An independent check found the 'Close another road' button dead, act 4 stuck after leaving it mid-computation, stale fire at 0h 00m and closed roads drawn under open routes. All four fixed.
