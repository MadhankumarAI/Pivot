# Evaluation protocol and reproducibility blueprint for a simulator-verified AI strategy generator (Pivot, wildfire evacuation first)

Research date: 2026-10-15. Method: ~16 web searches (snippets and summaries only; no full-page fetches). Items tagged **[UNVERIFIED RECALL]** come from my background knowledge and were not confirmed in this session. Items tagged **[search-confirmed]** were returned by search results.

## 1. Which trustworthy-AI evidence frameworks can a student project credibly adopt (lightweight)?

### Takeaway
Adopt "alignment, not compliance": map your evidence to NIST AI RMF (Govern/Map/Measure/Manage) plus the GenAI Profile, keep a model card and a dataset datasheet, and write a small GSN assurance case that is explicitly scoped as decision support evaluated in simulation. Do not claim ISO/IEC 42001 certification or EU AI Act conformity. Both are organisation-level or legal regimes, and you can honestly say your design "is informed by" them.

### Cited Findings
- NIST AI 600-1 (Generative AI Profile) was finalised July 2024, is voluntary, identifies 12 risks unique to or exacerbated by generative AI, and ties suggested actions to Govern, Map, Measure and Manage. It is not a certification checklist. — [Anaconda summary](https://www.anaconda.com/blog/nist-ai-600-1-generative-ai-profile-guide); [NIST draft PDF](https://airc.nist.gov/docs/NIST.AI.600-1.GenAI-Profile.ipd.pdf) (the draft is superseded; use the final from nist.gov)
- ISO/IEC 42001:2023 is a certifiable AI management-system standard (Harmonised Structure, Clauses 4-10, plus Annex controls). It applies to organisations that provide or use AI, and it covers AI risk assessment, impact assessment and documentation. The clause breakdown comes from vendor blogs, and the official text is paywalled. — [AFNOR listing](https://www.boutique.afnor.org/en-gb/standard/iso-iec-420012023/information-technology-artificial-intelligence-management-system/xs142381/355348); [Compliance Council](https://www.compliancecouncil.com.au/insights/iso-42001-artificial-intelligence-ai-management-systems)
- EU AI Act Annex III point 5(d) lists AI used to evaluate and classify emergency calls and to dispatch or prioritise emergency first-response services (including emergency healthcare triage) as high-risk. The classification is functional. — [EENA](https://eena.org/blog/how-the-ai-act-will-shape-the-future-of-emergency-services/); [Rayvn summary](https://rayvn.global/blog/eu-ai-act-emergency-dispatch-high-risk)
- A "Digital Omnibus" agreement reportedly moves standalone Annex III obligations from 2 Aug 2026 to 2 Dec 2027. It was provisionally agreed on 6 May 2026 and confirmed by member states on 13 May 2026. Only a vendor blog reported this, and I did not find the final Official Journal text. Treat the date as provisional. — [Rayvn](https://rayvn.global/?p=16691)
- The Commission has circulated draft guidelines on Annex III classification. I saw only a table of contents. — [draft PDF](https://www.dirittobancario.it/wp-content/uploads/2026/05/Draft-Guidelines-on-the-classification-of-high-risk-AI-Annex-III.pdf)
- Model Cards (Mitchell et al., FAT* 2019) are short documents covering intended use, evaluation conditions and performance breakdowns. They complement Datasheets for Datasets (Gebru et al.). — [arXiv 1810.03993](https://arxiv.org/pdf/1810.03993). The Datasheets arXiv ID was not confirmed in search. I recall arXiv 1803.09010 **[UNVERIFIED RECALL]**.
- AMLAS (Assurance of Machine Learning for use in Autonomous Systems, University of York) provides safety-case patterns in GSN, with a process that produces about 34 evidence artefacts. — [AMLAS arXiv 2102.01564](https://arxiv.org/pdf/2102.01564)
- SMIRK is a worked, open example of an AMLAS-style safety case for an ML component (pedestrian emergency braking), written by an academic team. It is a good template for the shape of a student safety case. — [arXiv 2204.07874](https://arxiv.org/pdf/2204.07874)
- Assurance 2.0 (Bloomfield and Rushby) argues for continuous, incremental assurance, with an emphasis on defeaters (confirmation-bias mitigation). Only the abstract was seen. — [search result via arXiv listing](https://arxiv.org/pdf/2204.07874) (the Assurance 2.0 manifesto URL was not returned; search "Assurance 2.0 manifesto Bloomfield Rushby arXiv")
- A reproducibility checklist from NeurIPS (Pineau et al.) is a ready-made lightweight artefact to adopt. — [JMLR v22/20-303](https://www.jmlr.org/beta/papers/v22/20-303.html); [arXiv 2003.12206](https://arxiv.org/abs/2003.12206v1)

### Inferences
- Because Pivot is advisory, simulation-only, and not deployed, it likely falls outside high-risk obligations for now. Any DEWA or NDMA operational deployment would change that, and Dubai/India are outside EU jurisdiction anyway. State this in the limitations rather than claiming compliance. This is a legal judgement and needs confirmation from someone qualified.
- Suggested minimum evidence pack (about 1-2 weeks of work):
  1. A one-page NIST RMF mapping table. Map each Map/Measure/Manage subcategory to a repo artefact (tests, eval reports, risk register). The Govern function becomes a short roles and decision log.
  2. A model card and a scenario-dataset datasheet.
  3. A GSN-style assurance case with 4-5 top-level claims:
     - the simulator is fit for relative comparison;
     - the evaluator is correct;
     - the generator output is valid and safe to execute in the sim;
     - the generated strategies beat baselines robustly;
     - the limits are communicated honestly.
     Each claim links to a CI-produced evidence file. Include explicit defeaters (Assurance 2.0 style) listing what would falsify each claim.
  4. A risk register covering automation bias, out-of-scope use, simulator misspecification and data privacy.

### Gaps
- The primary EU AI Act text (Annex III, Arts. 9-15) was not fetched. The AI Act Service Desk or EUR-Lex should be checked, as should the final omnibus text.
- I did not retrieve the NIST RMF Playbook subcategory IDs or the final AI 600-1 PDF.
- I found no student-scale, published GSN case for a decision-support LLM. SMIRK is the closest.

## 2. Experimental design, baselines, ablations and statistics

### Takeaway
Treat each scenario x seed as a unit and report paired differences with bootstrap CIs, effect sizes and probability of improvement. Prefer interquartile mean and performance profiles over means with a p-value. Hold out whole scenario families and compare against random, heuristic, optimisation and prompted-LLM baselines.

### Cited Findings
- Agarwal et al. (NeurIPS 2021 outstanding paper) show that point estimates from few runs mislead. They recommend stratified-bootstrap confidence intervals, performance profiles, interquartile mean (IQM), optimality gap and probability of improvement, all implemented in the `rliable` library (`pip install rliable`). — [Google Research](https://research.google/pubs/deep-reinforcement-learning-at-the-edge-of-the-statistical-precipice/); [arXiv 2108.13264](https://arxiv.org/abs/2108.13264v3); [rliable on PyPI](https://pypi.python.org/project/rliable/1.0.4/)
- Henderson et al. (AAAI 2018) show that non-determinism and intrinsic variance, plus implementation and hyperparameter differences, make reported baselines hard to interpret, and they give reporting guidelines. — [arXiv 1709.06560](https://arxiv.org/pdf/1709.06560); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/11694)
- MORDM (Kasprzyk et al. lineage) combines multi-objective search, re-evaluation under deep uncertainty, and scenario discovery of vulnerabilities. It shows that expected-utility framing can hide trade-offs. Multi-scenario MORDM and MORO build robustness into the search. — [Eker and Kwakkel 2018 postprint](https://iiasa-9.eprints-hosting.org/id/eprint/15236/1/Eker_Kwakkel_2018_PostPrint.pdf); [TU Delft comparison](https://research.tudelft.nl/en/publications/on-considering-robustness-in-the-search-phase-of-robust-decision-)
- Contamination: Xu et al. 2024 survey (four severity levels) and Chen et al. EMNLP 2025 (static vs dynamic benchmarks). — [arXiv 2406.04244](https://arxiv.org/pdf/2406.04244); [arXiv 2502.17521](https://arxiv.org/html/2502.17521v2)

### Inferences (design recommendations)
**Baselines (the ladder):**
- B0 random valid strategy.
- B1 hand-written heuristic. For wildfire: evacuate by fire proximity, zone-staged, nearest-shelter routing, "all-at-once".
- B2 OR/optimisation solution. Examples: MILP or greedy for staging/routing, or CMA-ES / NSGA-II search directly against the simulator with the same sim-call budget as the LLM system. This is the key "fair compute" baseline.
- B3 prompted frontier LLM, zero-shot and few-shot, with the same tool and schema access, the same validator, and the same number of sim calls.
- B4 fine-tuned model, then B5 full system (fine-tuned + validator + replanning).
- Optionally an oracle upper bound (best-of-N from the search) to report normalised score = (x - random)/(oracle - random).

**Ablations:** remove validator, remove replanning, remove fine-tuning, remove tools. Vary the sim-call budget.

**Statistics:**
- Use at least 5 independent seeds for training/sampling, plus N≥30-50 scenarios per family, plus M Monte Carlo sim seeds per (strategy, scenario). Fix the unit of analysis as the scenario, not the sim seed, to avoid pseudo-replication.
- Paired bootstrap CI over scenarios for mean/IQM difference. Wilcoxon signed-rank as a secondary test. Report effect sizes (paired Cohen's d_z or the rank-biserial coefficient), probability of improvement P(A>B), and Holm-Bonferroni correction across the baseline family. The reporting guidelines are standard.
- The Berg-Kirkpatrick paired-bootstrap-for-NLP paper was not retrieved. Recall: "An Empirical Investigation of Statistical Significance in NLP" (EMNLP 2012) **[UNVERIFIED RECALL]**.
- Pre-register the analysis plan (metrics, tests, scenario splits) in the repo before running the final test set.

**Splits:**
- Family-level holdout: hold out entire scenario generators or terrain/wind/road-network families. Never split within family.
- OOD tiers: parameter extrapolation (wind speed beyond the training range), structural change (new road network, blocked arterial), and a real-geometry case study (a held-out town).
- Stress and adversarial scenarios: fire arriving earlier than the forecast, bridge closure, shelter at capacity, comms failure. Also noisy or missing inputs (drop or perturb 10-30% of fields) to test input robustness.

### Gaps
- No search result for a published simulator-in-the-loop LLM planning benchmark with a full statistical protocol. This design is synthesized from RL-evaluation practice.
- Power analysis for the scenario count was not researched. Do a pilot-based bootstrap power estimate instead.

## 3. Uncertainty and robustness of strategies

### Takeaway
Score each strategy as a distribution over stochastic sim runs and scenario uncertainty, not as one number. Report the Pareto front across objectives, tail metrics (CVaR/worst-case), regret versus the per-scenario best, and rank stability under weight perturbation.

### Cited Findings
- MORDM / scenario discovery provides the established decision-under-deep-uncertainty (DMDU) workflow: generate candidates, re-evaluate across many plausible futures, find the conditions under which a strategy fails. — [Eker and Kwakkel](https://iiasa-9.eprints-hosting.org/id/eprint/15236/1/Eker_Kwakkel_2018_PostPrint.pdf)
- Conformal prediction gives distribution-free, finite-sample coverage guarantees, given exchangeability, for any black-box model. The tutorial includes code. — [Angelopoulos and Bates, arXiv 2107.07511](https://arxiv.org/pdf/2107.07511)
- Search did not return CVaR-in-DMDU sources.

### Inferences
- Metrics per (strategy, scenario): mean, P5/P95, CVaR_α (mean of the worst α=10% of Monte Carlo runs on people-unsafe or clearance time), and max regret = max over scenarios of (strategy loss minus best known loss). Use enough MC replications to make CVaR stable. Report the MC standard error.
- Pareto reporting: casualties-proxy (people trapped or exposed), clearance time, and fairness/coverage (vulnerable zones) as separate axes. Show the hypervolume of each method and its dominated fraction. A single weighted score should appear only as a sensitivity analysis.
- Rank stability: draw weight vectors from a Dirichlet around the nominal weights, recompute method rankings, report mean Kendall tau (scipy.stats.kendalltau) and top-1 frequency. Claim superiority only if the ranking is stable.
- Conformal use, with care: a conformal interval on the surrogate-predicted score, or on the LLM's self-predicted score versus the sim score, gives a calibrated claim such as "the sim score of a new strategy is within ±δ of the predicted one with 90% coverage under exchangeable scenarios." It does not make a real-world claim. It requires scenarios in calibration and test sets to be exchangeable, which a held-out family violates. State this.

### Gaps
- No source found on CVaR for evacuation-strategy scoring specifically. CVaR originates from Rockafellar and Uryasev (2000) **[UNVERIFIED RECALL]**.

## 4. Validating the evaluator (the simulator and scorer) itself

### Takeaway
The evaluator is the single point of trust, so it needs the most testing: unit tests, invariants, metamorphic relations, property-based tests, known-answer cases, and ideally a second independent simulator. Be honest that even the best published WUI evacuation tools have thin external validation.

### Cited Findings
- WUI-NITY has a published verification protocol of 24 tests (4 pedestrian, 15 traffic, 5 inter-layer, 5 wildfire-spread/trigger-buffer) re-run on each code update. External validation rests on a single 2020 Roxborough Park drill plus Kincade Fire traffic data, with documented gaps (smoke effects on traffic, shelter capacity). — [Springer 10.1007/s10694-023-01371-1](https://link.springer.com/article/10.1007/s10694-023-01371-1); [RMIT verification paper](https://research-repository.rmit.edu.au/articles/journal_contribution/The_verification_of_wildland_urban_interface_fire_evacuation_models/27567774); [NIST WUI-NITY 3](https://www.nist.gov/document/wui-nity-3-multi-method-traffic-movement-data-collection-wui-fire-evacuation-modeling)
- A 2022 Lund thesis compared WUI-NITY to three California fires (24 runs) and was limited by data quality. — [Lund student paper](https://lup.lub.lu.se/student-papers/record/9081515)
- Metamorphic testing: surveys by Segura et al. (IEEE TSE 2016) and Chen et al. (ACM CSUR 2018). Applications in simulation and modelling are comparatively few. — [Segura TSE 2016](https://eprints.whiterose.ac.uk/110335/1/segura16-tse.pdf); [Nottingham eprint](https://eprints.nottingham.ac.uk/51607); [MT in autonomous system simulations](https://arxiv.org/pdf/2209.11031)
- Hypothesis (Python property-based testing), citable as MacIver et al., JOSS 2019. — [JOSS](https://joss.theoj.org/papers/10.21105/joss.01891)

### Inferences (concrete test plan)
- **Conservation invariants:** the total population at every timestep (evacuated + in transit + sheltered + trapped + lost) must equal the initial total. The number of vehicles on a road ≤ capacity. Fire perimeter monotone non-decreasing absent suppression.
- **Metamorphic relations (MRs):** (a) adding resources (buses, shelters, wardens) never worsens expected outcome, using paired common random numbers and a tolerance; (b) permuting the IDs/order of zones leaves the score unchanged; (c) mirroring or rotating the map plus the wind gives an equal score; (d) scaling the population and road capacity together keeps the evacuation fraction similar; (e) an earlier evacuation order should not increase exposure; (f) a zero-fire scenario yields zero harm. Violations are reported as evaluator bugs or documented model artefacts.
- **Property-based tests (Hypothesis):** random generators of valid scenarios and strategies; assert the invariants and MRs for hundreds of examples in CI.
- **Known-answer cases:** a single road with analytic clearance time = N/flow-capacity + travel time; a two-route toy with a hand-computed optimum; a fire spread case against Rothermel textbook values (Rothermel 1972 **[UNVERIFIED RECALL]**).
- **Independent second simulator ("docking")**: reproduce key scenario outcomes in a second tool (e.g. WUI-NITY or SUMO/MATSim for traffic, FARSITE/ELMFIRE for spread) and compare rankings, not absolute values. Docking is a recognised term from agent-based modelling **[UNVERIFIED RECALL: Axtell et al. 1996]**. The success criterion is rank agreement (Kendall tau) on strategies, which is what the claim depends on.
- Determinism test: the same seed gives bit-identical output across two runs and across CI machines.

### Gaps
- I did not retrieve the content of the WUI-NITY verification suite (which could be re-used as test templates). Fetch the Fire Technology paper or the RMIT item.
- No published ML-for-evacuation work that used a metamorphic suite was found.

## 5. LLM-specific evaluation

### Takeaway
Report generator-quality metrics separately from strategy-quality metrics: they diagnose different failures. Check contamination at the scenario-family level, and verify explanations against sim outputs mechanically rather than by judging fluency.

### Cited Findings
- Faithfulness of reasoning can be tested by intervention (early answering, adding mistakes, paraphrasing, filler tokens). Lanham et al. found that reliance on the stated reasoning varies by task and that post-hoc reasoning can worsen with scale. — [arXiv 2307.13702](https://arxiv.org/pdf/2307.13702); [Anthropic](https://anthropic.com/research/measuring-faithfulness-in-chain-of-thought-reasoning)
- Benchmark contamination taxonomy and the move to dynamic benchmarks. — [Xu et al.](https://arxiv.org/pdf/2406.04244); [Chen et al.](https://arxiv.org/html/2502.17521v2)

### Inferences (metrics)
- Schema validity rate (JSON/pydantic parse success on first try and after repair). Constraint-violation rate (capacity, budget, unreachable routes). Hallucinated-ID rate (zone/road/shelter IDs not in the scenario). Tool-selection accuracy (against a gold tool trace, or via a precision/recall of required calls). Report each with Wilson or bootstrap CIs.
- Diversity: pairwise strategy distance (e.g. normalised edit distance over zone-to-route assignments) and the number of distinct Pareto-relevant strategies. Check that diversity does not come at the expense of validity.
- Explanation faithfulness, mechanical: extract claims from the explanation (numbers, orderings, "route X is faster") and check each against sim output. Report the supported / contradicted / unverifiable claim rates. An intervention test (alter the sim result, see if the explanation changes) follows the Lanham style.
- Contamination/leakage: scenarios are generated by a seeded procedural generator; keep a hash of the parameters plus a near-duplicate check (distance in parameter space) between fine-tune and test sets; hold out entire families; keep a private test set, regenerated with a secret seed at release time (dynamic-benchmark idea). For frontier LLM baselines, public scenario text could be in pretraining, so use fresh generated scenarios that were never published.
- LLM-as-judge: avoid it for correctness. Use it only for readability and always against a human-labelled subset **[UNVERIFIED RECALL: Zheng et al. 2023 MT-Bench judge study]**.

### Gaps
- No standard benchmark for hallucinated-ID rates in tool-using planners was found. Treat the definition as your own and publish it.

## 6. Reproducibility and engineering practice

### Takeaway
Make the whole result regenerable with one command from a tagged commit: lockfile, container, pinned seeds, versioned data, tracked experiments, CI. The NeurIPS checklist is the simplest external standard to cite.

### Cited Findings
- The NeurIPS reproducibility program introduced a checklist, a code submission policy and a reproducibility challenge. — [JMLR](https://www.jmlr.org/beta/papers/v22/20-303.html); [Pineau checklist PDF](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf); [Meta AI blog](https://ai.meta.com/blog/new-code-completeness-checklist-and-reproducibility-updates)
- Henderson et al. recommend reporting seeds, number of runs, and hyperparameters, and exact implementations. — [arXiv 1709.06560](https://arxiv.org/pdf/1709.06560)
- rliable provides the statistical reporting code. — [PyPI](https://pypi.python.org/project/rliable/1.0.4/)
- WUI-NITY re-runs its verification suite on each code update (an example of CI for a simulator). — [Springer](https://link.springer.com/article/10.1007/s10694-023-01371-1)

### Inferences (checklist)
- Environment: `uv.lock` (or pip-tools) plus a Dockerfile pinned by image digest. Record the CPU/GPU, library versions and the LLM API model snapshot ID and date (API models drift; cache all responses).
- Seeds: a single master seed fans out to named sub-seeds (scenario gen, sim, sampler). Log them with every run. Use common random numbers across methods for paired tests.
- Tracking and data: DVC (data/scenarios, outputs) and MLflow or W&B (runs, configs, metrics). I did not research these in this session **[UNVERIFIED RECALL]**. Version scenario sets by content hash and publish a manifest.
- CI (GitHub Actions): pytest with unit, invariant, metamorphic and Hypothesis tests on each PR; a small "smoke benchmark" (5 scenarios) with a regression threshold; nightly full eval. Add a `make reproduce` target that rebuilds all figures and tables.
- Release: open-source licence, tagged release with a Zenodo DOI, datasheet and model card, the benchmark generator plus a public dev split and a private/rotating test split, the analysis notebook, and a "claims to evidence" table.
- Exemplars: SMIRK (open ML safety case) and WUI-NITY (open verification protocol), both above. Other student or academic examples were not confirmed in search. Candidates from memory, **[UNVERIFIED RECALL]**: Stable-Baselines3 and CleanRL for RL reproducibility practice, and ML Reproducibility Challenge reports.

### Gaps
- No MLflow/DVC/W&B sources were retrieved. Verify the current features before committing to a tool.

## 7. Human expert validation (planners at DEWA, NDMA, forest department)

### Takeaway
A small, structured two-round Delphi or rubric review with 5-9 domain experts is feasible and defensible if you report the process using the CREDES checklist, use blinded randomized-order ratings, and report agreement with bootstrap CIs. Frame it as face and content validity of the scenarios and strategies, not validation of casualty prediction.

### Cited Findings
- CREDES (Jünger et al., Palliative Medicine 2017; 31(8):684-706) is a reporting standard for Delphi studies. It asks for justification of the Delphi design, expert-selection criteria and recruitment, round-by-round response rates, piloting, and changes between rounds. It treats stable non-consensus as informative and recommends external review of the final guidance. — [EQUATOR Network](https://www.equator-network.org/reporting-guidelines/credes/)
- Krippendorff's alpha handles ordinal ratings and missing ratings, and its CI is typically bootstrapped. One source's thresholds (0.667 acceptable, 0.800 high) are one convention, not a universal standard. — [Appen overview](https://www.appen.com/blog/krippendorffs-alpha) (low-quality vendor source); [CASRAI guide](https://casrai.org/guides/krippendorffs-alpha)
- I found no source giving a minimum number of raters for alpha.

### Inferences (a small credible study)
- Panel: 5-9 practitioners with documented selection criteria (role, years of experience, wildfire or evacuation involvement). Record non-response.
- Round 1: blind, randomised-order comparison of anonymised strategies (Pivot vs heuristic vs LLM baseline vs a human-written plan if obtainable) for 6-10 scenarios. Rubric (1-5 anchors): feasibility, safety of sequencing, resource realism, clarity, and "would you use it as a starting point". Add a free-text field and a "unrealistic scenario assumption" flag.
- Round 2: share anonymised group summaries; experts revise. Report medians, IQR, % agreement ≥4, Krippendorff's alpha (ordinal) with a bootstrap CI, and pairwise preference rates (Bradley-Terry optional).
- Also ask the experts to review the scenario library and the sim assumptions (content validity), because that is where they add the most value.
- Ethics and bias: get informed consent, no personal data, a short institutional ethics note. Disclose the co-guide's affiliation and potential conflict. Avoid experts rating their own team's baseline. Disclose that raters see only simulated cases.

### Gaps
- No sources for sample-size justification in small expert panels. Say "pilot-scale, not powered" explicitly.

## 8. Wording claims honestly

### Takeaway
Claim relative improvement under a stated model on stated scenario families, with intervals. Never claim lives saved or real-world casualty prediction.

### Cited Findings
- The model-card tradition requires stating intended use, evaluation conditions and known limitations. — [Mitchell et al.](https://arxiv.org/pdf/1810.03993)
- Existing WUI evacuation simulators have narrow external validation, so absolute outputs from Pivot's sim should not be presented as predictive. — [NIST WUI-NITY 3](https://www.nist.gov/document/wui-nity-3-multi-method-traffic-movement-data-collection-wui-fire-evacuation-modeling); [Springer](https://link.springer.com/article/10.1007/s10694-023-01371-1)

### Inferences (templates)
Allowed claims:
- "On the 40 held-out scenarios from family F, Pivot's strategies reduced simulated mean clearance time by X% (95% bootstrap CI [a, b]) relative to the best heuristic baseline, with the same sim-call budget."
- "Strategy rankings were stable under ±20% objective-weight perturbation (mean Kendall tau = 0.8x)."
- "The evaluator passed N invariants and M metamorphic relations; K discrepancies versus the second simulator are documented."

Limitation statements:
- "Results are relative comparisons between strategies inside our simulator. They are not predictions of real casualties, evacuation times or fire behaviour."
- "The simulator has not been validated against observed events for the study regions. Rankings could change under a different model."
- "Scenarios are procedurally generated and may not capture human behaviour such as non-compliance, shadow evacuation, or communication failure."
- "Expert review involved N practitioners judging simulated cases; it supports plausibility, not operational readiness."
- "Pivot is a decision-support research prototype. It is not an operational system and must not replace trained incident commanders."
- "Conformal coverage holds only for scenarios exchangeable with the calibration set."

Avoid: "validated", "safe", "optimal", "saves lives", "compliant with EU AI Act / ISO 42001".

### Gaps
- No peer-reviewed wording guide specific to simulation-based AI decision support was found. These templates are my synthesis.

## Source reliability notes
- Strong primary sources: arXiv papers (Agarwal, Henderson, Mitchell, Lanham, Angelopoulos, AMLAS, SMIRK), JMLR/JOSS, Springer, EQUATOR.
- Weak or secondary sources, used only for context: vendor blogs for the ISO 42001 and EU AI Act timing, Appen for Krippendorff's alpha. Verify these against the primary text before citing in the final report.
- Not retrieved, flagged above: the primary EU AI Act text and omnibus final text, Datasheets for Datasets ID, Assurance 2.0 manifesto URL, Berg-Kirkpatrick, Rockafellar-Uryasev, MLflow/DVC/W&B documentation.
