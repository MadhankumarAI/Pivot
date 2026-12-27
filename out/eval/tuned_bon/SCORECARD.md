# Scorecard: tuned + validate-and-retry

Rows analysed: {'plan': 40, 'replan': 25, 'hedge': 15, 'tools': 15, 'scenario': 20}

Plan quality is measured in the simulator under A and B (used to choose training labels) and C (held out, never used). Answers that fail validation are replaced by the safe fallback (alert only). Thresholds below were proposed before any results were seen.

## Pass/fail against the proposed thresholds

| criterion | value | threshold | result |
|---|---|---|---|
| plans pass full validation (unconstrained decoding) | 0.800 | >= 0.95 | **FAIL** |
| plans reference a zone/road/shelter that does not exist | 0.000 | <= 0.02 | **PASS** |
| gain over best simple baseline, held-out simulator C: lower 95% bound above 0 | -0.083 | > 0.0 | **FAIL** |
| share of the achievable gain captured, held-out simulator C | 0.490 | >= 0.5 | **FAIL** |
| plans clearly worse than the safe fallback, held-out simulator C | 0.025 | <= 0.05 | **PASS** |
| plans passing every applicable doctrine check (nominal forecast; the simulator-chosen labels themselves pass only ~2/3 because they hedge against forecast error) | 0.676 | >= 0.55 | **PASS** |
| keep/revise decision matches the simulator's verdict | 0.800 | >= 0.8 | **PASS** |
| plan changed when the old one was fine, and the change hurt | 0.167 | <= 0.15 | **FAIL** |
| plan in force after the answer is valid on the changed world | 0.840 | >= 0.95 | **FAIL** |
| tool selection F1 against the value-of-information oracle | 0.333 | >= 0.8 | **FAIL** |
| text-to-scenario: every field right | 1.000 | >= 0.6 | **PASS** |

## Validity (is the answer well-formed and consistent with the world?)

| task | n | parses | schema ok | fully valid | invented ids | most common problems |
|---|---|---|---|---|---|---|
| plan | 40 | 92% | 92% | 80% | 0% | {'route_discontinuous': 4, 'shelter_capacity_exceeded': 3} |
| hedge | 15 | 100% | 100% | 93% | 0% | {'shelter_capacity_exceeded': 1} |
| replan | 25 | 100% | 100% | 84% | 0% | {'shelter_capacity_exceeded': 4, 'route_discontinuous': 1, 'shelter_unavailable': 1} |

## Plan quality (score difference vs the best simple baseline; higher is better)

| simulator | mean gain [95% CI] | wins / losses | harmful | share of achievable gain captured [CI] |
|---|---|---|---|---|
| A | -0.035 [-0.0744, 0.003] | 32% / 38% | 5.0% | 0.4858 [0.271, 0.7235] |
| B | -0.017 [-0.0551, 0.0228] | 35% / 35% | 2.5% | 0.6157 [0.3805, 0.8339] |
| C (held out) | -0.046 [-0.0825, -0.0101] | 28% / 42% | 2.5% | 0.4905 [0.2874, 0.6941] |

For reference, the training labels themselves gain +0.038 over the same baseline on C: that is the ceiling this model is trained toward.

Gain on C by group: real towns -0.034 (n=15); synthetic -0.052 (n=25); tier trivial +0.000 (n=8); tier moderate -0.008 (n=11); tier serious -0.039 (n=11); tier severe -0.132 (n=10)

## Logical soundness (rule-based doctrine audit; no simulator involved)

| check | applicable | pass rate |
|---|---|---|
| capacity_and_status_respected | 37 | 86% |
| threatened_zones_addressed | 37 | 89% |
| departs_before_fire_arrival | 21 | 100% |
| routes_clear_of_fire_in_time | 21 | 100% |
| shelters_not_overrun_by_fire | 21 | 100% |
| resources_sent_to_threatened_zones | 12 | 100% |
| no_needless_evacuation | 21 | 86% |

Plans passing every applicable check: **68%** (training labels: 76%, best simple baseline: 100%)

## Adaptation to changed moments of the same world

- 25 changes tested (a road blocked, a shelter full or closed, a wind shift, a new fire). In 52% the simulator says the old plan must be revised; the old plan was still fully valid in 68%.
- keep/revise decision accuracy: **80%**; confusion (simulator verdict / model): {'revise/revise': 11, 'keep/keep': 9, 'revise/keep': 2, 'keep/revise': 3}
- needless revisions (old plan fine, change made it worse): 0.1667
- plan in force after the answer is valid on the changed world: **84%**

| simulator | adaptation gain vs keeping the stale plan [CI] | gain the best plan would give | share of that recovered [CI] |
|---|---|---|---|
| A | -0.0066 [-0.1086, 0.096] | 0.1723 | -0.0478 [-0.9198, 0.4252] |
| B | 0.0168 [-0.082, 0.1185] | 0.1492 | 0.0876 [-0.7773, 0.6053] |
| C (held out) | 0.0461 [-0.072, 0.1724] | 0.1229 | 0.3151 [-0.6658, 1.1601] |

## Planning under an uncertain report (score across all live hypotheses)

| simulator | gain over betting on the single most likely reading [CI] | gain over alert only [CI] |
|---|---|---|
| A | 0.0294 [-0.0265, 0.0813] | 0.0419 [-0.0129, 0.1041] |
| B | 0.0505 [0.0006, 0.0993] | 0.0104 [-0.0366, 0.0767] |
| C | 0.0448 [-0.005, 0.1021] | 0.0054 [-0.0484, 0.0767] |

## Tool selection

F1 0.33; exactly the right set 33%; called an unneeded tool 0%; missed a needed one 67%; made no call when none was needed 1.0.

## Text to scenario

schema ok 100%; every field right 100%; per field {'family': 1.0, 'n_zones': 1.0, 'population': 1.0, 'wind_speed_ms': 1.0, 'wind_from': 1.0, 'fuel_moisture': 1.0, 'ignition_side': 1.0, 'blocked_roads': 1.0, 'closed_shelters': 1.0}

## What this does and does not show
Numbers come from a simulator that ranks plans; it is not calibrated to real incidents. Held-out simulator C and held-out towns guard against the model merely learning one simulator's quirks. Pair these numbers with expert review (data/REVIEW_PACK.md).
