# Scorecard: tuned + schema-constrained decoding

Rows analysed: {'plan': 40, 'replan': 25, 'hedge': 15, 'tools': 15, 'scenario': 20}

Plan quality is measured in the simulator under A and B (used to choose training labels) and C (held out, never used). Answers that fail validation are replaced by the safe fallback (alert only). Thresholds below were proposed before any results were seen.

## Pass/fail against the proposed thresholds

| criterion | value | threshold | result |
|---|---|---|---|
| plans pass full validation (unconstrained decoding) | 0.550 | >= 0.95 | **FAIL** |
| plans reference a zone/road/shelter that does not exist | 0.000 | <= 0.02 | **PASS** |
| gain over best simple baseline, held-out simulator C: lower 95% bound above 0 | -0.147 | > 0.0 | **FAIL** |
| share of the achievable gain captured, held-out simulator C | 0.255 | >= 0.5 | **FAIL** |
| plans clearly worse than the safe fallback, held-out simulator C | 0.000 | <= 0.05 | **PASS** |
| plans passing every applicable doctrine check (nominal forecast; the simulator-chosen labels themselves pass only ~2/3 because they hedge against forecast error) | 0.475 | >= 0.55 | **FAIL** |
| keep/revise decision matches the simulator's verdict | 0.840 | >= 0.8 | **PASS** |
| plan changed when the old one was fine, and the change hurt | 0.167 | <= 0.15 | **FAIL** |
| plan in force after the answer is valid on the changed world | 0.640 | >= 0.95 | **FAIL** |
| tool selection F1 against the value-of-information oracle | 0.333 | >= 0.8 | **FAIL** |
| text-to-scenario: every field right | 1.000 | >= 0.6 | **PASS** |

## Validity (is the answer well-formed and consistent with the world?)

| task | n | parses | schema ok | fully valid | invented ids | most common problems |
|---|---|---|---|---|---|---|
| plan | 40 | 100% | 100% | 55% | 0% | {'shelter_capacity_exceeded': 12, 'route_discontinuous': 11} |
| hedge | 15 | 100% | 100% | 73% | 0% | {'shelter_capacity_exceeded': 4, 'route_discontinuous': 1} |
| replan | 25 | 100% | 100% | 64% | 0% | {'shelter_capacity_exceeded': 9, 'route_discontinuous': 2, 'shelter_unavailable': 1} |

## Plan quality (score difference vs the best simple baseline; higher is better)

| simulator | mean gain [95% CI] | wins / losses | harmful | share of achievable gain captured [CI] |
|---|---|---|---|---|
| A | -0.078 [-0.1338, -0.0303] | 22% / 45% | 0.0% | 0.2089 [0.0685, 0.4382] |
| B | -0.079 [-0.1383, -0.0301] | 22% / 45% | 0.0% | 0.212 [0.0604, 0.4032] |
| C (held out) | -0.084 [-0.1473, -0.0306] | 22% / 45% | 0.0% | 0.2549 [0.0785, 0.4762] |

For reference, the training labels themselves gain +0.038 over the same baseline on C: that is the ceiling this model is trained toward.

Gain on C by group: real towns -0.064 (n=15); synthetic -0.096 (n=25); tier trivial +0.000 (n=8); tier moderate -0.008 (n=11); tier serious -0.070 (n=11); tier severe -0.251 (n=10)

## Logical soundness (rule-based doctrine audit; no simulator involved)

| check | applicable | pass rate |
|---|---|---|
| capacity_and_status_respected | 40 | 55% |
| threatened_zones_addressed | 40 | 100% |
| departs_before_fire_arrival | 27 | 100% |
| routes_clear_of_fire_in_time | 27 | 93% |
| shelters_not_overrun_by_fire | 27 | 100% |
| resources_sent_to_threatened_zones | 10 | 100% |
| no_needless_evacuation | 27 | 78% |

Plans passing every applicable check: **48%** (training labels: 78%, best simple baseline: 100%)

## Adaptation to changed moments of the same world

- 25 changes tested (a road blocked, a shelter full or closed, a wind shift, a new fire). In 52% the simulator says the old plan must be revised; the old plan was still fully valid in 68%.
- keep/revise decision accuracy: **84%**; confusion (simulator verdict / model): {'revise/revise': 12, 'keep/keep': 9, 'revise/keep': 1, 'keep/revise': 3}
- needless revisions (old plan fine, change made it worse): 0.1667
- plan in force after the answer is valid on the changed world: **64%**

| simulator | adaptation gain vs keeping the stale plan [CI] | gain the best plan would give | share of that recovered [CI] |
|---|---|---|---|
| A | -0.0921 [-0.2079, 0.0236] | 0.1723 | -0.5483 [-1.7931, 0.0899] |
| B | -0.085 [-0.208, 0.0443] | 0.1492 | -0.3171 [-1.3978, 0.3926] |
| C (held out) | -0.0614 [-0.2133, 0.0994] | 0.1229 | -0.42 [-2.21, 0.5591] |

## Planning under an uncertain report (score across all live hypotheses)

| simulator | gain over betting on the single most likely reading [CI] | gain over alert only [CI] |
|---|---|---|
| A | 0.0038 [-0.0758, 0.0674] | 0.0163 [-0.0284, 0.0732] |
| B | 0.0494 [-0.0107, 0.1044] | 0.0093 [-0.0364, 0.0746] |
| C | 0.0218 [-0.0272, 0.0827] | -0.0176 [-0.0607, 0.0474] |

## Tool selection

F1 0.33; exactly the right set 33%; called an unneeded tool 0%; missed a needed one 67%; made no call when none was needed 1.0.

## Text to scenario

schema ok 100%; every field right 100%; per field {'family': 1.0, 'n_zones': 1.0, 'population': 1.0, 'wind_speed_ms': 1.0, 'wind_from': 1.0, 'fuel_moisture': 1.0, 'ignition_side': 1.0, 'blocked_roads': 1.0, 'closed_shelters': 1.0}

## What this does and does not show
Numbers come from a simulator that ranks plans; it is not calibrated to real incidents. Held-out simulator C and held-out towns guard against the model merely learning one simulator's quirks. Pair these numbers with expert review (data/REVIEW_PACK.md).
