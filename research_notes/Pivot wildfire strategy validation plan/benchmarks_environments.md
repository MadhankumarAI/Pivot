# Benchmarks, environments and reference test suites for Pivot Phase 1 (LLM proposes wildfire evacuation/resource strategies; deterministic simulator scores them)

Method note: found via web search plus page fetches (Oct 2026). Items marked "snippet only" were not opened in full. Several arXiv IDs of 2026 papers (26xx.xxxxx) came from search results and were only partly verified. Verify before citing externally.

## 1. RL/gym environments and benchmarks for wildfire and disaster

### Takeaway
No standard, widely adopted benchmark exists for LLM-proposed wildfire evacuation/resource strategies. The closest building blocks are PyroRL (evacuation, MIT), SimFire/SimHarness (suppression, Apache-2.0), OpenEnv Wildfire (suppression, LLM-oriented), CREW-Wildfire (LLM multi-agent), RoboCup Rescue (mature multi-agent city disaster sim, BSD-3), and DORA (LLM disaster agent benchmark, geospatial). Pivot will need its own scenario suite on top of its own simulator.

### Cited Findings
- **PyroRL** (Guman, O'Brien, Pondoc, Kochenderfer, JOSS 2024): Gymnasium environment for wildfire evacuation on a grid with populated areas, paths and fire spread; `pip install pyrorl`; README documents no baselines or observation/action detail. Repo has MIT licence, 17 stars, 210 commits (last commit date not visible). Fit: closest to Pivot's evacuation objective, but a small grid world; low integration effort; good as sanity/toy reference. — [JOSS](https://joss.theoj.org/papers/10.21105/joss.06739), [GitHub](https://github.com/sisl/PyroRL)
- **SimFire + SimHarness** (MITRE Fireline, NeurIPS 2023 Climate Change AI workshop, arXiv 2311.15925): Python Rothermel-based wildfire simulator with PyGame; SimHarness wraps it for RLlib training of mitigation agents. SimFire Apache-2.0, 55 stars, 1,009 commits, `pip install simfire`; SimHarness Apache-2.0. Also BurnMD historical fire data. Last-push dates in third-party trackers were 2024, so maintenance may be stale. Fit: realistic fire-spread physics for suppression; medium integration. — [SimFire](https://github.com/mitrefireline/simfire), [SimHarness](https://github.com/mitrefireline/simharness), [paper page](https://climatechange.ai/papers/neurips2023/31), [Fireline](https://fireline.mitre.org/)
- **OpenEnv Wildfire environment** (Hugging Face OpenEnv): containment env with water and firebreak budgets, 8-neighbour ignition with wind/humidity, explicit documented reward table, default 16x16 grid, 128 steps, seed 3407, Docker/WebSocket server; described as inspired by Rothermel and SimFire. Fully specified deterministic-given-seed structure; easy to prompt an LLM against. Licence not stated on the docs page (check the OpenEnv repo). Fit: good template for a reproducible, containerised env API. — [docs](https://huggingface.co/docs/openenv/main/environments/wildfire), [repo](https://github.com/huggingface/OpenEnv)
- **CREW-Wildfire** (Hyun, Waytowich, Chen; arXiv 2507.05178, v2 Dec 2025): open-source benchmark on the CREW human-AI teaming sim; procedurally generated large maps, heterogeneous agents (firefighters, bulldozers, drones, helicopters), partial observability, natural-language and low-level control; evaluates LLM multi-agent frameworks and reports large gaps in coordination, spatial reasoning and long-horizon planning. Abstract says code "will be released"; no repo link or licence confirmed. Fit: the nearest published precedent for "LLM agents + wildfire sim"; check release status. — [arXiv](https://arxiv.org/abs/2507.05178), [HTML](https://arxiv.org/html/2507.05178v2), project site http://generalroboticslab.com/CREW-Wildfire
- **FireCommander** (Seraj et al., arXiv 2011.00165, 2020): interactive probabilistic multi-agent environment for heterogeneous robot teams (perception and action agents, dropping water on fire spots); aimed at RL, LfD, HRI. Could not find a GitHub repo in search. — [arXiv](https://arxiv.org/pdf/2011.00165)
- **FireCoopBench** (Tuñón Laguna, Comillas bachelor's thesis, 2026): 22x38 gridworld cooperative drone suppression benchmark with MAPPO reference and IPPO plus classical-heuristic baselines. No code link found; licence CC BY-NC-ND 3.0 US (thesis). Fit: design reference only (fixed env + KPIs, open policy), not a dependency. — [Comillas](https://repositorio.comillas.edu/items/d95a90be-c92a-43f9-9d4f-c71d5cda6f97)
- **Ignis** (GitHub, Tyronita/ignis): pure-NumPy Gymnasium fire sim, author-described hackathon MVP v0.1; prototype only. — [GitHub](https://github.com/Tyronita/ignis) (snippet only)
- **RoboCup Rescue Simulation (RCRS)**: agent-simulation league where Fire Brigade, Ambulance and Police agents handle a post-earthquake city; rounds on several maps varying agent counts, blockages and communication; teams build on a shared agent framework. Official server `rcrs-server`: BSD-3-Clause, 54 stars, 1,596 commits, requires Java 21, Gradle build, map tools (GML editor, osm2gml OpenStreetMap converter, validateMap), random scenario generator, log viewer; no releases published. The 2026 World Competition was held at RoboCup JapanOpen (Otsu, Apr 24-27, 2026). Fit: mature, 20+ years of baselines and scoring; heavy Java stack and earthquake-flavoured (fires are secondary); high integration effort, but the strongest "reference suite" precedent for task allocation under disaster. — [competition page](https://rescuesim.robocup.org/competitions/agent-simulation-competition/), [2026 CFP](https://lists.robocup.org/archives/list/robocup-worldwide@lists.robocup.org/thread/FUAAQ6PPH4DGUOBWUEKOGICOX42IAT6C/), [rcrs-server](https://github.com/roborescue/rcrs-server), [2015 rules PDF](https://cdn.robocup.org/rsim/public/competitions/2015-RSL/info/agent/rsl15-rules.pdf)
- **DORA** (Wang et al., arXiv 2605.11633, NeurIPS 2026 oral per search result): 515 expert-written tasks, 45 real disasters, 10 hazard types, 108 MCP tools, gold trajectories (3,500 tool-call steps); typed-field scoring (scalar closeness, polygon IoU gate), trajectory metrics and efficiency; best of 13 LLMs (Gemini-3.0-Flash) 53.74% vs 80.48% gold ceiling. This is geospatial analysis/perception tool use, not strategy optimisation; data/tools "released" but no repo/licence confirmed. Fit: good design analogue (gold trajectories, typed scoring, tool/MCP interface). — [arXiv summary](https://www.emergentmind.com/papers/2605.11633), [NeurIPS page](https://neurips.cc/virtual/2026/oral/139775)
- **DisasterBench** (arXiv 2605.27957): LLM planning under typed tool-interface constraints for disaster-response workflows; authors caution results are diagnostic. Only title/summary seen. — [arXiv](https://arxiv.org/pdf/2605.27957) (snippet only)
- **Knowledge/perception benchmarks (not strategy)**: DisasterQA (QA, arXiv 2410.20707), RESPONSE (commonsense in crisis images, arXiv 2503.11348), CrisisBench (tweet classification, ~166k informativeness / ~141k humanitarian-label tweets, CC BY-NC-SA 4.0). xBD/FloodNet (damage segmentation) not researched here: not verified. — [DisasterQA](https://arxiv.org/pdf/2410.20707), [RESPONSE](https://arxiv.org/pdf/2503.11348), [CrisisBench](https://crisisnlp.qcri.org/crisis_datasets_benchmarks)
- **Traffic evacuation sim pipeline**: open SUMO pipeline applied to Paradise (Camp Fire) and Mill Valley (Chen, Shafi, Chen, Transp. Res. Interdisc. Perspectives 2020, arXiv 2002.06198); no packaged openly released Camp Fire benchmark scenario or MATSim wildfire benchmark found. — [arXiv](https://arxiv.org/abs/2002.06198v1), [Google Research post](https://www.research.google/blog/improving-traffic-evacuations-a-case-study/)

### Inferences
- Gym-style wildfire envs are mostly toy grids (16x16 to 22x38); none provides real road networks plus population. Pivot's simulator is likely already richer; these are useful as external cross-checks and API templates (OpenEnv, Gymnasium).
- RCRS is the only long-running community "competition" format for disaster response and is the best prior art for scoring protocols and held-out maps.

### Gaps
- Licences and maintenance dates not confirmed for OpenEnv Wildfire, CREW-Wildfire, FireCommander; GitHub last-commit dates not visible via fetch for any repo.
- FireCoopBench and Ignis code availability unverified; xBD/FloodNet not checked.
- Did not find "SimFire-LLM" style evaluations or a "Fire-Ant" environment; "WildfireGym" / "Gym-wildfire" not confirmed to exist as a named project (not found, not invented).

## 2. "JEV"/"JEE"/Gym/JaxMARL/Jumanji-style reference suite

### Takeaway
Nothing named "JEV" or "JEE" was found; the closest matches are Jumanji and JaxMARL (generic JAX RL suites, no wildfire/disaster content). Best interpretation: a standard, versioned, fast reference environment suite with baselines. Pivot can emulate that format rather than adopt either.

### Cited Findings
- Search for "JEV" benchmark returned nothing by that name, only Jumanji (InstaDeep, ICLR 2024; JAX combinatorial-optimisation-style environments with actor-critic baselines per environment, supports customised initial-state distribution and difficulty). — [Jumanji arXiv](https://arxiv.org/pdf/2306.09884), [ICLR page](https://proceedings.iclr.cc/paper_files/paper/2024/hash/d6c38e81801a8d10afeabdb0a32fca8a-Abstract-Conference.html)
- JaxMARL (NeurIPS 2024 Datasets and Benchmarks): GPU-accelerated MARL environments plus baseline algorithms, SMAX (JAX StarCraft reimplementation); speedup claims vary across versions (up to 12,500x with vectorised training runs). — [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5aee125f052c90e326dcf6f380df94f6-Abstract.html), [arXiv v5](https://arxiv.org/html/2311.10090v5)
- Jumanji and JaxMARL are separate suites; Jumanji lists multi-agent as future work. — [Jumanji arXiv](https://arxiv.org/pdf/2306.09884)

### Inferences
- The "engineering excellence" signal of these suites = pip-installable, seeded, vectorised/fast, per-environment baselines, documented metrics, a Datasets and Benchmarks-style paper. Pivot-Bench should copy that packaging.
- "JEV" may be a typo, internal name or a different abbreviation; ask the user (possibly "JEE" = JAX Environment/Evaluation, unverified).

### Gaps
- No disaster/wildfire JAX environment found. Meaning of "JEV" unresolved.

## 3. LLM planning/agent benchmarks as design analogues

### Takeaway
TravelPlanner, NATURAL PLAN, PlanBench, tau-bench and BFCL all use programmatic ground-truth checkers (not LLM judges) and separate hard constraints from soft/common-sense ones; this is exactly the evaluation design Pivot needs. Copy: constraint-level pass rates, final-state checks, pass^k reliability.

### Cited Findings
- **TravelPlanner** (Xie et al., 2024): 1,225 intents with reference plans, sandbox of ~4M records, evaluates feasibility under constraints; GPT-4 got 0.6% final pass rate at publication. — [arXiv 2402.01622](https://arxiv.org/pdf/2402.01622)
- **NATURAL PLAN** (Zheng et al., Google DeepMind, 2024): trip, meeting, calendar planning with tool outputs in context; constructed so that constraints make solutions near-unique for easy checking; GPT-4 31.1% and Gemini 1.5 Pro 34.8% on trip planning; under 5% at 10 cities (difficulty scaling). — [arXiv 2406.04520](https://arxiv.org/pdf/2406.04520)
- **PlanBench** (Valmeekam et al.): IPC-domain planning (Blocksworld, Mystery Blocksworld obfuscation) with automated plan validation; details of its own paper not fetched. — [secondary mention](https://arxiv.org/pdf/2505.02322)
- **tau-bench** (Yao et al., Sierra, 2024): LLM-simulated user, domain APIs and policy; success = final database state equals annotated goal state; introduces pass^k (success on all k trials); GPT-4o under 50%, pass^8 under 25% in retail. — [arXiv 2406.12045](https://arxiv.org/pdf/2406.12045)
- **BFCL** (Berkeley, ICML 2025): function-call benchmark with AST matching plus executable checks; agentic datasets with ~1,000 queries across eight API suites (Dec 2025 report). — [leaderboard](https://sky.cs.berkeley.edu/project/berkeley-function-calling-leaderboard/), [tech report](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/31680.html)
- **MM-Bench** (per aggregator listing): open-ended modelling tasks including wildfire resource allocation, evacuation routing; LLMs struggle with formalisation. Low-confidence source. — [alphaXiv listing](https://www.alphaxiv.org/benchmarks/shanghai-jiao-tong-university/mm-bench)

### Inferences
- Design to copy: (a) strict JSON/typed plan schema + deterministic validator (BFCL/DORA); (b) hard-constraint pass rate reported separately from objective quality (TravelPlanner); (c) difficulty axis (NATURAL PLAN city count -> Pivot fire size/population); (d) pass^k over repeated samples because LLM output is stochastic (tau-bench).
- ALFWorld, WebArena, AgentBench, ToolBench, SWE-bench were not researched; relevance is low (not constraint-optimisation).

### Gaps
- PlanBench primary paper and ALFWorld/WebArena/AgentBench/ToolBench not checked.

## 4. Operations-research baselines for evacuation/resource allocation

### Takeaway
Accepted baselines are network-flow formulations (min-cost / earliest-arrival / time-expanded flow), contraflow MILP, joint shelter-assignment MILPs, and greedy/nearest-shelter heuristics. OR-Tools provides free solvers for min-cost flow and MILP.

### Cited Findings
- OR-Tools `SimpleMinCostFlow`: arc capacities and unit costs, node supply/demand, outputs optimal cost and per-arc flows; examples use integer data; docs CC BY 4.0, code samples Apache-2.0. — [OR-Tools docs](https://developers.google.com/optimization/flow/mincostflow)
- Joint shelter assignment + contraflow as one MILP with earliest-arrival flow, solved by accelerated Benders decomposition, outperforms sequential decisions. — [Springer, Netw Spat Econ / IDEAS listing](https://ideas.repec.org/a/kap/netspa/v14y2014i3p505-530.html) (snippet only; authors/title not confirmed)
- Contraflow problem NP-complete (Kim et al.), greedy heuristic proposed (cited in BB_Evac). — [BB_Evac](https://arxiv.org/pdf/2002.08114)
- MIP for evacuation network design (shelter location, routes, flows) with exact and heuristic Benders methods. — [GERAD G-2024-55](https://gerad.ca/papers/G-2024-55.pdf)
- 2026 cost-aware contraflow paper accounting for switching costs. — [Operations Research and Decisions 2026](https://ord.pwr.edu.pl/assets/papers_archive/ord2026vol36no3_3.pdf)
- Optimization models and approximation algorithms for dynamic contraflow. — [thesis listing](https://elibrary.tucl.edu.np/items/e6988a3f-5725-421a-b1c8-fd12a16de56b/full)

### Inferences
- For Pivot, an "OR optimum" baseline = time-expanded min-cost flow (OR-Tools) or MILP (OR-Tools CP-SAT/PuLP/HiGHS) on the same road graph and fire-arrival times; this gives an upper bound/oracle gap metric. Greedy baselines: nearest-shelter, highest-risk-first, fixed zone-priority.
- Wildfire-specific moving-hazard constraints (roads becoming impassable) mean OR optimum may be only an optimum given a fixed forecast; flag this in the benchmark.

### Gaps
- Titles/authors of several OR papers not confirmed (snippets only); classic references (e.g., Hamacher/Tjandra, Lu et al. CCRP) not verified via search.

## 5. LLM-for-disaster work evaluated in simulators (2023-2026)

### Takeaway
Work is early and mostly small-scale: LLM agents steering evacuation in synthetic cities, geospatially grounded resource-allocation suggestions, and tool-use benchmarks. Validation is typically against RL or heuristic baselines in custom sims, with little standardisation.

### Cited Findings
- **LLM Commander** (AAMAS 2026 demo): high-level LLM issues routing to 150 agents on a synthetic city; zero-shot 82.5% evacuation rate with episodic memory vs 67.1% for an RL baseline under a fire shift. — [AAMAS](https://ifaamas.org/Proceedings/aamas2026/pdfs/SEYR5220.pdf)
- **Geospatial awareness layer for wildfire response** (arXiv 2510.12061): LLM agents with infrastructure/demographic/terrain/weather context suggest resource allocation; evaluated on real wildfire scenarios vs physical-model and LSTM baselines. — [arXiv](https://arxiv.org/pdf/2510.12061)
- **Hierarchical Generative Agents for evacuation** (arXiv 2606.14989): persona-conditioned LLM agents in a lightweight urban sim (snippet only). — [arXiv](https://arxiv.org/pdf/2606.14989)
- **Li, Das, Shirado** design study: LLM agent sim of campus gathering, 13,000 agents, used for policy practice not prediction. — [arXiv 2509.21868](https://arxiv.org/html/2509.21868v2)
- **EGU26-3725**: LLM-embedded agent-based evacuation model; no quantitative benchmark seen. — [EGU](https://meetingorganizer.copernicus.org/EGU26/EGU26-3725.html)
- Zero-shot LLMs on CrisisBench: reasonable on informativeness, sharp drop on humanitarian labels (secondary review). — [review](https://themoonlight.io/review/zero-shot-classification-of-crisis-tweets-using-instruction-finetuned-large-language-models)

### Inferences
- Common validation pattern: held-out scenarios, comparison to RL/heuristic/ML baselines, no real-world deployment. This matches Pivot's Phase 1; a rigorous differentiator would be OR-oracle gap and hard-constraint violation rate.

### Gaps
- Did not find a "DisasterLLM"-named evacuation-strategy paper; full texts of items above not read; validation details beyond abstracts unknown.

## 6. Recommended minimal Pivot-Bench (design proposal, not sourced facts)

- **Scenario suite**: ~30-100 seeded scenarios = (road graph x population x ignition x wind/humidity x resource budget). Difficulty tiers by population/graph size and fire speed (NATURAL PLAN-style scaling). Optionally 1-3 real-fire replays (e.g., Paradise via the SUMO pipeline) as an out-of-distribution test. Splits: train / dev / hidden test, with held-out maps and held-out ignition/weather regimes; keep test seeds private (leaderboard on a server) to prevent contamination.
- **Interface**: strict JSON plan schema, validator returns per-constraint pass/fail (hard: capacity, road passability, resource limits, schema; soft: cost, equity). Gymnasium/OpenEnv-style API, Docker, pinned seeds, pip-installable.
- **Metrics**: hard-constraint pass rate; evacuated fraction / casualties proxy / clearance time; normalised score = (LLM - random)/(OR optimum - random) i.e. optimality gap; pass^k across samples (tau-bench); invalid-plan rate; latency and cost per plan; robustness under perturbed forecasts.
- **Baselines**: random-valid; greedy (nearest shelter / highest-risk-first); OR optimum (time-expanded min-cost flow or MILP with OR-Tools); prompted frontier LLM (zero/few-shot, with and without self-repair loop using validator feedback); fine-tuned/RL-tuned model; optionally an RL policy (PyroRL/SimHarness-style) and human-expert plans if available.
- **Cross-checks**: run Pivot's strategy generator on PyroRL and OpenEnv Wildfire as external sanity; consider RCRS format as aspirational ("competition") reference.
- **Packaging**: versioned release, per-scenario baseline numbers, leaderboard, datasheet and licence (Jumanji/JaxMARL-style).

## Overall gaps
- "JEV" unresolved; clarify with user.
- Maintenance status/licences of several repos unconfirmed; arXiv IDs 2605/2606/2607 items rely on search results and should be re-verified.
