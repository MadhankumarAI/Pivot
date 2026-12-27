# Scorecard: tuned + DPO

Rows analysed: {'plan': 40, 'replan': 25, 'hedge': 15, 'tools': 15, 'scenario': 20}

Plan quality is measured in the simulator under A and B (used to choose training labels) and C (held out, never used). Answers that fail validation are replaced by the safe fallback (alert only). Thresholds below were proposed before any results were seen.

## Pass/fail against the proposed thresholds

| criterion | value | threshold | result |
|---|---|---|---|
| plans pass full validation (unconstrained decoding) | 0.525 | >= 0.95 | **FAIL** |
| plans reference a zone/road/shelter that does not exist | 0.000 | <= 0.02 | **PASS** |
| gain over best simple baseline, held-out simulator C: lower 95% bound above 0 | -0.151 | > 0.0 | **FAIL** |
| share of the achievable gain captured, held-out simulator C | 0.281 | >= 0.5 | **FAIL** |
| plans clearly worse than the safe fallback, held-out simulator C | 0.025 | <= 0.05 | **PASS** |
| plans passing every applicable doctrine check (nominal forecast; the simulator-chosen labels themselves pass only ~2/3 because they hedge against forecast error) | 0.543 | >= 0.55 | **FAIL** |
| keep/revise decision matches the simulator's verdict | 0.840 | >= 0.8 | **PASS** |
| plan changed when the old one was fine, and the change hurt | 0.167 | <= 0.15 | **FAIL** |
| plan in force after the answer is valid on the changed world | 0.640 | >= 0.95 | **FAIL** |
| tool selection F1 against the value-of-information oracle | 0.540 | >= 0.8 | **FAIL** |
| text-to-scenario: every field right | 1.000 | >= 0.6 | **PASS** |

## Validity (is the answer well-formed and consistent with the world?)

| task | n | parses | schema ok | fully valid | invented ids | most common problems |
|---|---|---|---|---|---|---|
| plan | 40 | 88% | 88% | 52% | 0% | {'shelter_capacity_exceeded': 12, 'route_discontinuous': 5} |
| hedge | 15 | 100% | 100% | 80% | 0% | {'shelter_capacity_exceeded': 3, 'route_discontinuous': 1} |
| replan | 25 | 100% | 100% | 64% | 0% | {'shelter_capacity_exceeded': 9, 'route_discontinuous': 2, 'shelter_unavailable': 1} |

## Plan quality (score difference vs the best simple baseline; higher is better)

| simulator | mean gain [95% CI] | wins / losses | harmful | share of achievable gain captured [CI] |
|---|---|---|---|---|
| A | -0.088 [-0.1428, -0.0421] | 15% / 55% | 2.5% | 0.1589 [0.0347, 0.3607] |
| B | -0.087 [-0.144, -0.0381] | 15% / 55% | 2.5% | 0.1818 [0.0384, 0.3781] |
| C (held out) | -0.082 [-0.151, -0.0177] | 15% / 55% | 2.5% | 0.2805 [0.0719, 0.623] |

For reference, the training labels themselves gain +0.038 over the same baseline on C: that is the ceiling this model is trained toward.

Gain on C by group: real towns -0.092 (n=15); synthetic -0.076 (n=25); tier trivial -0.010 (n=8); tier moderate +0.027 (n=11); tier serious -0.095 (n=11); tier severe -0.247 (n=10)

## Logical soundness (rule-based doctrine audit; no simulator involved)

| check | applicable | pass rate |
|---|---|---|
| capacity_and_status_respected | 35 | 60% |
| threatened_zones_addressed | 35 | 100% |
| departs_before_fire_arrival | 23 | 100% |
| routes_clear_of_fire_in_time | 23 | 96% |
| shelters_not_overrun_by_fire | 23 | 100% |
| resources_sent_to_threatened_zones | 13 | 100% |
| no_needless_evacuation | 23 | 70% |

Plans passing every applicable check: **54%** (training labels: 77%, best simple baseline: 100%)

## Adaptation to changed moments of the same world

- 25 changes tested (a road blocked, a shelter full or closed, a wind shift, a new fire). In 52% the simulator says the old plan must be revised; the old plan was still fully valid in 68%.
- keep/revise decision accuracy: **84%**; confusion (simulator verdict / model): {'revise/revise': 12, 'keep/keep': 9, 'revise/keep': 1, 'keep/revise': 3}
- needless revisions (old plan fine, change made it worse): 0.1667
- plan in force after the answer is valid on the changed world: **64%**

| simulator | adaptation gain vs keeping the stale plan [CI] | gain the best plan would give | share of that recovered [CI] |
|---|---|---|---|
| A | -0.0896 [-0.2078, 0.0287] | 0.1723 | -0.5334 [-1.7921, 0.1202] |
| B | -0.0874 [-0.208, 0.0375] | 0.1492 | -0.3337 [-1.4059, 0.3541] |
| C (held out) | -0.0673 [-0.217, 0.0843] | 0.1229 | -0.4605 [-2.21, 0.4769] |

## Planning under an uncertain report (score across all live hypotheses)

| simulator | gain over betting on the single most likely reading [CI] | gain over alert only [CI] |
|---|---|---|
| A | 0.0346 [-0.0435, 0.1057] | 0.0472 [-0.0199, 0.1366] |
| B | 0.0751 [0.0057, 0.1436] | 0.035 [-0.0299, 0.1215] |
| C | 0.0464 [-0.0133, 0.1186] | 0.007 [-0.0578, 0.0915] |

## Tool selection

F1 0.54; exactly the right set 33%; called an unneeded tool 67%; missed a needed one 7%; made no call when none was needed 0.0.

## Text to scenario

schema ok 100%; every field right 100%; per field {'family': 1.0, 'n_zones': 1.0, 'population': 1.0, 'wind_speed_ms': 1.0, 'wind_from': 1.0, 'fuel_moisture': 1.0, 'ignition_side': 1.0, 'blocked_roads': 1.0, 'closed_shelters': 1.0}

## What this does and does not show
Numbers come from a simulator that ranks plans; it is not calibrated to real incidents. Held-out simulator C and held-out towns guard against the model merely learning one simulator's quirks. Pair these numbers with expert review (data/REVIEW_PACK.md).
