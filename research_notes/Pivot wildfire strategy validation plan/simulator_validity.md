# Simulator verification, validation and calibration (VV&A) for LLM-proposed wildfire evacuation strategies

Evidence labels: [S] = seen in a web-search result summary this session (search snippets only, no full-text fetch, so numbers not independently re-checked in the primary PDF). [R] = recalled from background knowledge, NOT verified this session, so check before citing. Many claims below are [R] and say so. Gaps are listed at the end of each section.

## 1. Fire-spread models: which are standard and which fits a Python MVP

### Takeaway
Rothermel (1972) surface-spread is the common kernel underneath FARSITE/FlamMap, ELMFIRE and most cellular-automaton (CA) tools. For a NumPy MVP the best choice is a Rothermel- or simplified-ellipse-driven raster CA (or a Cell2Fire-style cell model), calibrated loosely. Do not claim absolute perimeter accuracy. Published validations show systematic bias in both directions and a need for local calibration.

### Cited Findings
- Rothermel, R.C. (1972), "A mathematical model for predicting fire spread in wildland fuels", USDA Forest Service Research Paper INT-115. This is the foundational surface-spread model. [R] (no URL verified; findable on the USFS Treesearch site).
- FARSITE and a Portuguese FARSITE vs HFire comparison found good agreement between simulated and observed perimeters on the Sørensen metric. FARSITE progressively underestimated time of arrival when started from the reported ignition point, while HFire overestimated it. [S] — via search result pointing to https://ap1.sib.uc.pt/handle/10316.2/34307?mode=full (primary paper not opened)
- A 2025 FARSITE vs ForeFire comparison on a 2022 Spanish fire (rate of spread, perimeter, plume) found FARSITE underestimated and ForeFire overestimated propagation, and both needed rate-of-spread adjustment. [S] — https://ddd.uab.cat/pub/artpub/2025/c5b5ede69bd1/Paugam_2025_J._Phys._Conf._Ser._3121_012031.pdf
- Older FARSITE technical documentation says Rothermel rates tended to be over-predicted across fuel models, with causes listed as fuel moisture, fuel description, weather input error and coarse averaging. This is the opposite direction to the 2025 result, so the bias is case dependent. [S] — https://owfflammaphelp62.firenet.gov/LegacyFARSITE/Tech_Limitations_and_Assumptions.htm
- A Mediterranean FARSITE study says local calibration is required outside the model's origin region. A Sardinian FARSITE validation reported about 95% accuracy of burned-area estimates after calibration (calibration was done on the same event, so this is not predictive skill). [S] — snippets via the WebSearch results (CSIRO Int. J. Wildland Fire WF06070 and Cerne; primary papers not opened)
- A CA study based on the Rothermel formula reported area error 9.42–15.63% and perimeter error 4.21–8.99%. [S] — single abstract, source not identified in the result; treat as an illustration only.
- Cell2Fire (Pais, Carrasco, Martell, Weintraub, Woodruff, arXiv 2019): a cell-based fire-growth model in C++ with a Python interface. Spread within a cell is elliptical and driven by a spread model such as the Canadian FBP system, and it was compared against Prometheus. Code is stated as research use. [S] — https://arxiv.org/pdf/1905.09317 and https://cell2fire.readthedocs.io/en/latest/ (I could not confirm a journal venue.)
- ELMFIRE (Lautenberger): open-source Eulerian level-set model in Fortran, EPL-2.0, used for forecasting and historical reconstruction, formulation in Fire Safety Journal 2013 (doi 10.1016/j.firesaf.2013.08.014). Not Python. [S] — https://ost.ecosyste.ms/projects/175594 and the repository README linked there
- WRF-SFIRE coupled fire-atmosphere model was used retrospectively for the Mati fire, with ECMWF ensemble inputs at 16 km and validation against Copernicus EMS perimeters (Giannaros, abstract at ECMWF UEF2019). This shows it needs HPC and weather-model inputs, so it is out of scope for a student MVP. [S] — https://events.ecmwf.int/event/119/contributions/565
- Sorensen (Dice) and Jaccard are related by J = S/(2 - S). This is a standard identity and my own note, not from a source.
- Prometheus (Canadian, FBP-based) and FlamMap/FARSITE (USFS Missoula Fire Sciences Lab) exist as standard operational tools. [R] — no verified citation this session. FlamMap and FARSITE are free to download and could be run as a docking reference if the team can get fuel/landscape (LANDFIRE) files. [R]

### Inferences
- Because published error runs in both directions, the MVP should treat spread-rate multiplier, wind and fuel moisture as uncertain inputs sampled in Monte Carlo, not as fixed truth.
- A NumPy ellipse-CA seeded with Rothermel-type rate-of-spread tables is defensible as "a simplified, Rothermel-lineage model". The claim should be limited to qualitative behaviours (wind-driven elongation, slope, ember-spotting probability) and to relative comparisons.
- Docking: reproducing a few scenarios in FlamMap/FARSITE or Cell2Fire (both free) and reporting Sørensen/Jaccard of burned area is the cheapest meaningful external check.

### Gaps
- I did not find reported Jaccard values for Rothermel-based perimeters. No verified numeric "typical accuracy" for FARSITE exists in my notes beyond the case studies above.
- Prometheus and FlamMap sources not retrieved. Fujioka's FARSITE error-bounds method is mentioned in a result snippet only [S].

## 2. Wildfire evacuation simulators and what they model

### Takeaway
WUI-NITY (fire + pedestrian + traffic, Unity3D) and agent-based or SUMO pipelines are the main published tools. All of them report that validation data are scarce. Verification protocols exist (Natural Hazards 2023), which is a template the team can copy.

### Cited Findings
- WUI-NITY couples fire, pedestrian and traffic models on Unity3D. Validation efforts: a Roxborough Park, Colorado evacuation drill (departure times, routes, arrival times); a Kincade Fire 2019 traffic-data effort (~186,000 evacuees) in progress; speed-density curves compared to Highway Capacity Manual. [S] — https://ghd.com/projects/wui-nity and https://www.nist.gov/document/wui-nity-3-multi-method-traffic-movement-data-collection-wui-fire-evacuation-modeling
- Verification protocol and reporting template for WUI evacuation models, using WUI-NITY and its trigger-buffer sub-model (k-PERIL) as worked example: Ronchi, Gwynne, Benichou, Kuligowski et al., "The verification of wildland-urban interface fire evacuation models", Natural Hazards, 2023. Author list taken from a search summary. [S] — https://link.springer.com/article/10.1007/s11069-023-05913-2
- WUI-NITY 4 (NIST-funded) aims for a tested, calibrated, configurable model. [S] — https://brand.lth.se/article/wui-nity-4-project-on-wildfire-evacuation-modelling/?L=0
- A 2022 Lund thesis compared WUI-NITY with three California events, running 24 simulations varying route choice and response curve. A student-level precedent. [S] — https://lup.lub.lu.se/student-papers/record/9081515
- Intini, Ronchi, Gwynne, Pel (2019), systematic review of 22 traffic models for WUI evacuation, J. Transportation Engineering Part A. It stresses dynamic modelling, behavioural variability, route choice, activity-based models for short notice, macroscopic for real-time management. [S] — https://research.tudelft.nl/en/publications/traffic-modeling-for-wildland-urban-interface-fire-evacuation
- Chen, Shafi, Chen (2020), "Simulation pipeline for traffic evacuation in urban areas...", Transportation Research Interdisciplinary Perspectives; SUMO-based, applied to Paradise and Mill Valley. They note validation is hard because of rare events and missing data. [S] — https://arxiv.org/abs/2002.06198v1
- Soga et al. (UC Berkeley, 2021) policy brief: framework combining fire progression, communication systems and traffic, applied to Paradise (Camp Fire) and Bolinas. [S] — https://geomechanics.berkeley.edu/news/new-report-on-wildfire-evacuations-for-paradise-and-bolinas-ca
- Siam, Wang, Lindell, Chen, Vlahogianni, Axhausen (2022), "An interdisciplinary agent-based multimodal wildfire evacuation model", Transportation Research Part D (doi 10.1016/j.trd.2021.103147). Applied to Mati 2018; covers wildfire propagation, response (decision and delay), mode and shelters. Scenarios found no children, multimodal travel, staged evacuation and more shelter capacity helped. [S] — https://par.nsf.gov/servlets/purl/10313601
- Trigger buffer / lead-time ranking of households (Julian, California, 2015). Closest published pattern to strategy-ranking by lead time. [S] — snippet from search; I did not identify the authors or venue (likely Cova and colleagues, Fire / Natural Hazards; [R] unverified).
- MATSim, PERIL (Wolshon / Cova group), Aguirre et al.: not retrieved. [R] only. Name PERIL's k-PERIL trigger-buffer link comes from the verification paper above [S].

### Inferences
- The cleanest MVP structure (departure time distribution, road network capacity, shelter capacity, fire arrival time at each route) matches the elements of WUI-NITY and the Siam et al. ABM. This supports face validity of the model structure.
- Citing the 2023 verification protocol and following its reporting template is a direct way to show VV discipline.

### Gaps
- No quantitative error metrics from WUI-NITY validation were found in the snippets. MATSim and Aguirre et al. not covered.

## 3. Real events and post-event data

### Takeaway
Camp Fire has the best public dataset (NIST TN 2135 and 2252). Lahaina has an FSRI report and traffic counts. Mati has court and committee material and modelling papers. The Black Summer evacuation data was not located. Real-event data can anchor plausibility (order of magnitude of departure delays, gridlock), not train or fully validate the simulator.

### Cited Findings
- NIST TN 2135 (2021), Camp Fire fire progression timeline, hour-by-hour maps for 8 Nov 2018. [S] — https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2135.pdf
- NIST TN 2252 (2023), Camp Fire Notification, Evacuation, Traffic and Temporary Refuge Areas (NETTRA): 31 temporary refuge areas serving over 1,200 people, 198 rescue/assistance events involving at least 1,000 civilians; supplement with appendices. [S] — https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2252.pdf
- NIST summary: more than 40,000 people tried to leave Paradise area, widespread gridlock, hundreds experienced burnover. [S] — https://www.nist.gov/node/1822131
- Lahaina: FSRI "Lahaina Fire Incident Analysis Report" (Phase Two, released 13 Sept 2024 for the Hawaii AG) covers 2:55 pm 8 Aug to 8:30 am 9 Aug 2023; no single cause; siloed command; at least 102 deaths; nearly 80% of fatalities in central Lahaina; evacuees were found on average 800 ft from home; traffic jams from downed poles, accidents, dead signals, poor visibility; locked gates on back roads. [S] — https://www.usfa.fema.gov/blog/lahaina-fire-incident-analysis-report-released/ and https://www.pbs.org/newshour/nation/lahaina-wildfire-victims-made-it-just-blocks-before-becoming-trapped-by-flames-report-says
- Wolshon, Parr, Parida, Wong, "Roadway Traffic Assessment of the 2023 Maui Wildfires" (Natural Hazards Review, doi 10.1061/nhrefo.nheng-2502): FHWA traffic counts before, during and after the fire. [S] — https://www.citedrive.com/en/discovery/roadway-traffic-assessment-of-the-2023-maui-wildfires/
- Mati 2018: 104 confirmed deaths per Wikipedia (other sources 101 or 102); Greek court convicted six and cleared 15 for the evacuation failures (2024 verdict), later 2025 jailing of four officials reported by AP; 2018 expert committee led by Johann Goldammer; early reports found no proper warning. A 152-household survey on evacuation-time components is listed on NSF PAR. [S] — https://en.wikipedia.org/wiki/2018_Attica_wildfires , https://www.tovima.gr/2018/08/23/international/tsipras-meets-with-fires-expert-professor-johann-goldammer/amp/ , https://greekherald.com.au/?p=131054
- Black Summer: Royal Commission into National Natural Disaster Arrangements and a Bushfire and Natural Hazards CRC research programme (summary doc by Natural Hazards Research Australia, Jan 2023). No evacuation-timing dataset confirmed. [S] — https://naturalhazards.com.au/sites/default/files/2023-01/Understanding the Black Summer bushfires through research_final_web_NHRA.pdf
- Kincade 2019 evacuation study using 400 m buffers for departure detection (arXiv 2402.06639), citing data-accuracy issues from Cova et al. 2023. [S] — https://arxiv.org/pdf/2402.06639
- Uttarakhand: nothing found. [R] only.

### Inferences
- A defensible "calibration" claim for the MVP: the simulator reproduces order-of-magnitude phenomena seen in these events (e.g. gridlock on a single-egress town when ~40k vehicles leave; shelter and refuge overflow; late-notification fatalities), not individual timelines.

### Gaps
- Uttarakhand, Black Summer evacuation timing, and the Mati official committee report text (I could not fetch it) are missing. Camp Fire and Lahaina numbers are from summaries, not the PDFs.

## 4. Methods: sensitivity, Monte Carlo, rank stability, docking, and claiming ranking validity

### Takeaway
The claim to make is "relative ranking validity under uncertainty": strategy A beats B in a stated fraction of sampled worlds, and rankings are stable across variants. Do not claim predicted outcomes.

### Cited Findings
- KC et al. (2021), Environmental Modelling & Software: compared Morris, Sobol, FAST and PAWN on Dry Eucalypt and Rothermel spread models. Morris or PAWN are preferred under compute limits and Sobol when detailed indices are needed. [S] — summary only, primary paper not opened; I have no URL (search for the title)
- Firebench documents Sobol first- and total-order indices on Rothermel ROS with N(2D+2) model calls. [S] — https://firebench.readthedocs.io/en/stable/benchmarks/fire_submodels/rate_of_spread/Global_sensitivity_env/index.html
- Fuel moisture, fuel load and wind speed most often rank as most influential on ROS, though rank varies by model. [S] — https://arxiv.org/pdf/1402.6187 and the Firebench page
- Kendall tau as a concordance/rank statistic. [S] — generic documentation, not an evacuation source.
- SALib (Python), Saltelli sampling, Spearman/Kendall rank correlation, Top-k overlap, probability-of-superiority across seeds, and common random numbers: standard practice [R]; no citation verified.

### Inferences (my proposed protocol)
1. Morris screening over about 15-20 inputs (spread multiplier, wind speed and direction, moisture, ignition time and place, notification delay mean/variance, departure compliance, background traffic, capacity loss, shelter capacity), then Sobol on the top 5-6.
2. Monte Carlo with common random numbers: evaluate every strategy on the same N sampled scenarios, report paired differences and P(A beats B).
3. Rank stability: compute Kendall tau and top-k overlap of strategy rankings across (a) input uncertainty, (b) alternative simulator variants (different spread model, different traffic model, different behaviour model), (c) alternative scoring weights. Report the fraction of scenarios where the top strategy is unchanged.
4. Docking: compare with Cell2Fire or FlamMap burned area and with a SUMO run on one road network for ranking agreement.
5. Face validity: expert review (a fire-service or emergency-management contact) of assumptions and of strategy rankings, recorded with a structured checklist.
6. Negative controls: a "do nothing" and "evacuate late" baseline must rank worst; monotonicity tests (longer warning lowers casualties; more capacity lowers clearance time). These are verification tests, consistent with the 2023 protocol style.

### Gaps
- No published example of rank-stability analysis specifically for wildfire evacuation strategies was found.

## 5. VV&A frameworks and honest limitations

### Cited Findings
- ASME V&V 40 (released Nov 2018) is a risk-informed credibility framework with 13 credibility factors; it defines the level of rigour from the context of use; companion VVUQ 40.1 gives a worked example. [S] — https://www.asme.org/topics-resources/content/bioengineering-blog-an-emerging-regulatory-framework-for-medical-device-simulation and https://nafems.org/blog/posts/credibility-is-everything-or-how-to-get-the-most-from-verification-and-validation
- NASA-STD-7009 (current B, 2024) prescribes V&V and credibility assessment per risk level; the A version defines a Credibility Assessment Scale. [S] for B and its existence — https://standards.nasa.gov/node/263 ; details of the A-version scale are [R].
- Sargent (e.g. "Verification and validation of simulation models", J. Simulation 2013): conceptual model validation, computerized model verification, operational validity, data validity. [R] — not retrieved; search returned nothing on Sargent.

### Inferences
- Present a one-page "Context of Use" statement: the simulator is used to rank candidate strategies in synthetic scenarios, not to predict real outcomes. Use V&V 40 style: define risk (an LLM may learn simulator quirks), list credibility factors, state which are achieved (code verification, sensitivity, docking, expert review) and which are not (validation against real outcomes).
- Limitations to state plainly: simplified fire spread, no smoke or ember physics unless implemented, behavioural parameters from literature not local data, no real-world trial, results valid only within the tested parameter ranges.

### Gaps
- Sargent and NASA-STD-7009A scale details need primary retrieval.

## 6. Risks of training an LLM on simulator output

### Cited Findings
- LOGIGEN (arXiv 2603.00540): training agents with an LLM user simulator risks simulator hacking, where reward rises without real generalisation. A diverse simulator held up better at evaluation than a deterministic low-temperature one. [S] — https://arxiv.org/pdf/2603.00540
- Policy-aware simulator learning and aligned simulators (arXiv 2605.29032, 2605.26403) frame the sim-to-real gap and simulator-approval optimisation. [S] — https://arxiv.org/pdf/2605.29032 , https://arxiv.org/pdf/2605.26403
- DrEureka: an LLM generates reward functions and domain randomisation ranges for sim-to-real transfer. [S] (secondary summary) — https://www.promptlayer.com/research-papers/dreureka-language-model-guided-sim-to-real-transfer
- Reward hacking in sim-to-real robotics; remedy was a learned actuator model from real data. [S] — https://arxiv.org/pdf/2502.10894
- Domain randomisation (Tobin et al. 2017) as the classic mitigation. [R]

### Inferences / mitigations
- Randomise simulator parameters and structure (spread model, traffic model, behaviour model) during generation, and hold out entire simulator variants and scenario families for test only.
- Use an evaluator that cannot be edited by the LLM; log and inspect top-ranked strategies for exploits (e.g. strategies relying on unrealistic capacity or instant compliance); add constraint and plausibility checks.
- Report performance on held-out variants as the headline figure, and report the gap between in-distribution and held-out results as an estimate of simulator-bias sensitivity.
- Keep a human review of the highest-scoring strategies against doctrine (trigger buffers, staged evacuation, shelter-in-place options).

### Gaps
- No evacuation-specific study of LLMs trained on simulator output was found.

## Verified vs recalled summary
Verified only at the level of search-result summaries (no PDF read). Everything marked [R] is recalled. Items that most need primary-source confirmation before publication: KC et al. 2021 citation details, the CA error ranges, WUI-NITY validation metrics, NIST TN figures, and Sargent / NASA-STD-7009A details.
