# Datasheet: Pivot wildfire response-planning dataset (`mix_v2`)

- Schema version `0.1.0`, simulator version `0.1.0`, code fingerprint (sha256 of `src/pivot`): `def9efd5712fa47e...`
- Build seed `0`; token budget 4096 (Qwen/Qwen3-8B).

## 1. Motivation and intended use
Training data for an LLM that proposes wildfire evacuation and resource plans, replans when conditions change, plans under uncertain reports, selects data tools, and turns text into runnable scenarios. The plans are *tested in a simulator* and labelled by measured outcome. **Decision-support research only; not validated for operational use.**

## 2. Methodology (why the labels can be trusted)
The pipeline composes established practices; none is claimed as new.
1. **Verifier-grounded labels (execution-verified synthetic data).** A plan is a label only if it passes schema and semantic validation and is then measured by a deterministic simulator. Cf. execution-verified data generation (APIGen) and rejection-sampling fine-tuning (RFT / ReST-EM).
2. **Multi-method candidate generation, best-of-N.** Candidates: simple baselines, an operations-research optimum (min-cost-flow zone-to-shelter assignment, the standard evacuation formulation, solved with OR-Tools), random valid plans, and multi-start simulator-guided search. Optional imported teacher plans are scored identically.
3. **Robust scoring.** Each plan is scored over perturbed worlds (random draws of spread rate, wind, compliance, traffic, delays) using mean and CVaR, so a label is not one lucky draw.
4. **Structural ensemble and a held-out structure.** Labels are chosen by the mean over two structurally different simulator variants (A, B), with a non-regression guard against any single variant. A third variant (C: different spread law, departure distribution, road speeds) is **never used to choose labels** and is used only to report label quality. This is the guard against labels that exploit one simulator's quirks.
5. **Stratified experimental design.** Worlds are chosen by difficulty tier (do-nothing casualty fraction) and wind regime, not plain random sampling, which would be dominated by benign cases where doing nothing wins.
6. **Real-data grounding.** A share of worlds are real towns: OpenStreetMap roads, facilities and buildings; population distributed over zones by building density and scaled to the census figure in OSM's own `place` tag where one exists and agrees with the building count within a factor of 0.4-3 (dasymetric disaggregation); where buildings are sparsely mapped but a census tag exists, road density is the settlement proxy (`census_tag_roads_proxy`, lower confidence); otherwise population is buildings x an assumed household size; historical hourly weather from the Open-Meteo reanalysis archive; fuel moisture from the Fosberg/Simard equilibrium-moisture relation. Ignition location is synthetic.
7. **Contamination controls.** Splits are disjoint by seed; real towns are split by town (a town is wholly in one split); the `ood` split is a synthetic layout family never seen in training; held-out evaluation also uses held-out simulator variant C.
8. **Simulator verification and validation** in the spirit of V&V practice (context of use stated first; verification, sensitivity, rank-stability, plausibility). See the validation report. No calibration against real outcomes is claimed.
9. **Independent audit.** `python -m pivot.dataset.audit` rebuilds a sample of labels from scratch and re-scores them; integrity, split-leak, duplicate and token checks.

## 3. Composition
| file | rows |
|---|---|
| sft_train.jsonl | 7000 |
| sft_dev.jsonl | 500 |
| dpo_train.jsonl | 4996 |
| rl_train.jsonl | 7000 |
| eval_test.jsonl | 400 |
| eval_ood.jsonl | 400 |

Tasks (train rows): plan 2800, replan 1400, hedge 1050, tools 1050, scenario 700

Difficulty tiers realised per split (worlds): train: {'moderate': 1024, 'serious': 1244, 'severe': 892, 'trivial': 201}; dev: {'serious': 92, 'severe': 67, 'moderate': 79, 'trivial': 9}; test: {'severe': 55, 'serious': 74, 'trivial': 12, 'moderate': 61}; ood: {'serious': 73, 'severe': 51, 'trivial': 18, 'moderate': 61}

Share of real-geometry worlds per split: train 43%, dev 49%, test 60%, ood 0%

### Label quality (plan task, train)
**Unbiased estimate** (baseline chosen on separate draws; label vs baseline compared on fresh draws; n=300). Label minus the best simple baseline:
- simulator A (used to choose labels): mean **+0.0355**, 95% CI [0.0253, 0.0463], label better in 48%, worse in 11%
- simulator B (used to choose labels): mean **+0.0417**, 95% CI [0.0318, 0.0521], label better in 49%, worse in 9%
- simulator C (**held out**): mean **+0.0486**, 95% CI [0.0352, 0.0617], label better in 47%, worse in 9%
- By group (mean over A and B): real towns: +0.046 (n=117); synthetic: +0.034 (n=183); tier trivial: +0.003 (n=19); tier moderate: +0.016 (n=96); tier serious: +0.042 (n=105); tier severe: +0.070 (n=80)

Build-time comparison (optimistic: the label was the best of many candidates on the same random draws it is scored on, so it overstates the gain; use the unbiased figures above):
- A+B (used to choose labels): n=2800, mean +0.0407, CI [0.038, 0.0435], strictly better in 50%
- C (held out, never used): n=2800, mean +0.0484, CI [0.0444, 0.0525], strictly better in 43%
- Label sources: {'search': 837, 'or': 574, 'baseline': 1389}

## 4. Real data provenance
| town | split | buildings | zones | population (used) | population basis | census tag | OSM building coverage* | OSM snapshot |
|---|---|---|---|---|---|---|---|---|
| almora_in | test | 528 | 8 | 34117 | census_tag_dasymetric | 34122 (None) | 0.041 | 2026-10-26T05:34:40Z |
| big_bear_us | train | 6465 | 16 | 5040 | census_tag_dasymetric | 5046 (2020) | 1.853 | 2026-10-26T05:14:20Z |
| estes_park_us | test | 5166 | 16 | 6024 | census_tag_dasymetric | 6006 (2006) | 1.429 | 2026-10-26T05:37:51Z |
| gatlinburg_us | train | 1201 | 8 | 3574 | census_tag_dasymetric | 3577 (2020) | 1.11 | 2026-10-26T05:10:15Z |
| kullu_in | dev | 43 | 14 | 17994 | census_tag_roads_proxy | 18000 (None) | None | 2026-10-26T05:25:18Z |
| lahaina_us | train | 1503 | 9 | 12391 | census_tag_dasymetric | 12702 (2020) | 0.234 | 2026-10-26T05:04:09Z |
| mati_gr | train | 2997 | 16 | 4938 | buildings_assumed | - () | None | 2026-10-26T05:06:55Z |
| mussoorie_in | train | 155 | 14 | 26603 | census_tag_roads_proxy | 26609 (None) | None | 2026-10-26T05:18:21Z |
| paradise_us | train | 1254 | 8 | 4760 | census_tag_dasymetric | 4764 (2020) | 0.484 | 2026-10-26T04:51:51Z |
| pedrogao_pt | train | 476 | 8 | 1052 | census_tag_dasymetric | 1046 (2021) | 0.657 | 2026-10-26T05:12:14Z |
| shimla_in | train | 6644 | 16 | 169993 | census_tag_dasymetric | 170000 (None) | 0.094 | 2026-10-26T05:22:13Z |

*OSM building coverage = people the mapped buildings would house (buildings x household size) / census population. Values far below 1 mean OpenStreetMap is under-mapped there; the census total is used and buildings only set the spatial distribution. Towns with no census tag and sparse buildings are excluded (e.g. Nainital).

Raw OSM and weather responses are stored verbatim with SHA-256 hashes (see `manifest.json`), so each real world is reproducible offline.

## 5. Quality assurance
| check | result | detail |
|---|---|---|
| integrity | PASS | 6 files match the manifest (schema 0.1.0, sim 0.1.0) |
| format | PASS | all SFT rows well-formed |
| tasks | PASS | 7000 train rows, shares {'plan': 0.4, 'replan': 0.2, 'hedge': 0.15, 'tools': 0.15, 'scenario': 0.1} |
| splits | PASS | disjoint; train families ['grid_town', 'real:big_bear_us', 'real:gatlinburg_us', 'real:lahaina_us', 'real:mati_gr', 'real:mussoorie_in', 'real:paradise_us', 'real:pedrogao_pt', 'real:shimla_in', 'valley'], held-out ood ['wui_sprawl'] |
| duplicates | PASS | 0 repeated prompts, 0 fully identical examples of 7000 |
| labels | PASS | 200/200 sampled labels valid under the simulator reward; mean reward scenario 1.00, hedge -0.07, replan 0.28, plan 0.52 |
| headroom | PASS | label minus best simple baseline on fresh draws (n=300): A +0.035, B +0.042, held-out C +0.049 (95% CI [0.0352, 0.0617], better in 47%, worse in 9%) |
| dpo | PASS | 4996 pairs; chosen scores higher in 144/150 sampled (rest are ties/stale-choice pairs) |
| tokens | INFO | stored counts: mean 1403, max 4055 (recorded with the builder's tokenizer setting) |

Simulator validation: verification PASS; mean Kendall tau of plan rankings A/B 0.676, A/C 0.669; top plan of the label ensemble equals top plan under held-out C in 72% of scenarios.

## 6. Known limitations and risks
- Labels are the best candidate by mean robust score over simulator variants A and B (OR optimum, multi-start search, baselines, optional teacher plans), subject to a non-regression guard.
- Variant C is never used to choose labels; label_headroom_*_C_heldout is the unbiased estimate of label quality.
- Real-geometry worlds use today's OpenStreetMap, so towns are as mapped now (e.g. post-fire Paradise), not as on a historical fire date.
- Replan worlds do not advance time; plans have no decision points; the simulator is not calibrated to a real incident.
- Fire spread and evacuation are simplified zone-graph models; parameters are plausible, not fitted to real incidents.
- Reanalysis weather (about 9-25 km grid) smooths local extremes and understates gusts; a 'documented event' day does not reproduce the extreme local winds of that fire.
- Population is a dasymetric estimate from OSM buildings and a census tag; OSM building coverage is incomplete in some places. Ratios above are the plausibility check.
- Shelter capacities use OSM tags or defaults per facility type; temporary refuge areas are an assumption added when tagged capacity is small.
- Ignition location is synthetic; no real fire perimeter or evacuation record is used.
- Labels are the best plan the search/optimiser found, not a proven optimum; they are tuned to simulator variants A and B.
- Templated rationales on non-LLM plans are formulaic.

## 7. Distribution, licences and attribution
Contains data from OpenStreetMap (c) OpenStreetMap contributors, ODbL 1.0; weather from Open-Meteo (CC BY 4.0), derived from ERA5 (Copernicus). Check the terms of each source before redistributing the raw caches or derived worlds.

## 8. Reproduce
```
python -m pivot.dataset.build_mix --out data/mix_v2 --workers 10 --tokenizer Qwen/Qwen3-8B
python -m pivot.dataset.audit data/mix_v2 --tokenizer Qwen/Qwen3-8B
python -m pivot.sim.validate --scenarios 30 --out data/validation
python -m pivot.dataset.datasheet data/mix_v2 --validation data/validation/validation_report.json --audit
```
