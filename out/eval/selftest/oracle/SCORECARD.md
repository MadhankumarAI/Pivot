# Scorecard: selftest oracle

Rows analysed: {'plan': 6, 'replan': 6, 'hedge': 6, 'tools': 6, 'scenario': 6}

Plan quality is measured in the simulator under A and B (used to choose training labels) and C (held out, never used). Answers that fail validation are replaced by the safe fallback (alert only). Thresholds below were proposed before any results were seen.

## Pass/fail against the proposed thresholds

| criterion | value | threshold | result |
|---|---|---|---|
| plans pass full validation (unconstrained decoding) | 1.000 | >= 0.95 | **PASS** |
| plans reference a zone/road/shelter that does not exist | 0.000 | <= 0.02 | **PASS** |
| gain over best simple baseline, held-out simulator C: lower 95% bound above 0 | 0.011 | > 0.0 | **PASS** |
| share of the achievable gain captured, held-out simulator C | 1.000 | >= 0.5 | **PASS** |
| plans clearly worse than the safe fallback, held-out simulator C | 0.000 | <= 0.05 | **PASS** |
| plans passing every applicable doctrine check | 0.667 | >= 0.8 | **FAIL** |
| keep/revise decision matches the simulator's verdict | 1.000 | >= 0.8 | **PASS** |
| plan changed when the old one was fine, and the change hurt | 0.000 | <= 0.15 | **PASS** |
| plan in force after the answer is valid on the changed world | 1.000 | >= 0.95 | **PASS** |
| tool selection F1 against the value-of-information oracle | 1.000 | >= 0.8 | **PASS** |
| text-to-scenario: every field right | 1.000 | >= 0.6 | **PASS** |

## Validity (is the answer well-formed and consistent with the world?)

| task | n | parses | schema ok | fully valid | invented ids | most common problems |
|---|---|---|---|---|---|---|
| plan | 6 | 100% | 100% | 100% | 0% | {} |
| hedge | 6 | 100% | 100% | 100% | 0% | {} |
| replan | 6 | 100% | 100% | 100% | 0% | {} |

## Plan quality (score difference vs the best simple baseline; higher is better)

| simulator | mean gain [95% CI] | wins / losses | harmful | share of achievable gain captured [CI] |
|---|---|---|---|---|
| A | -0.003 [-0.0792, 0.0732] | 50% / 33% | 16.7% | 1.0 [1.0, 1.0] |
| B | +0.049 [-0.0114, 0.1315] | 50% / 33% | 0.0% | 1.0 [1.0, 1.0] |
| C (held out) | +0.103 [0.0105, 0.2186] | 67% / 17% | 0.0% | 1.0 [1.0, 1.0] |

For reference, the training labels themselves gain +0.103 over the same baseline on C: that is the ceiling this model is trained toward.

Gain on C by group: real towns +0.185 (n=3); synthetic +0.021 (n=3); tier trivial +0.000 (n=1); tier moderate +0.001 (n=2); tier serious +0.278 (n=2); tier severe +0.060 (n=1)

## Logical soundness (rule-based doctrine audit; no simulator involved)

| check | applicable | pass rate |
|---|---|---|
| capacity_and_status_respected | 6 | 100% |
| threatened_zones_addressed | 6 | 100% |
| departs_before_fire_arrival | 5 | 80% |
| routes_clear_of_fire_in_time | 5 | 80% |
| shelters_not_overrun_by_fire | 5 | 100% |
| resources_sent_to_threatened_zones | 0 | n/a |
| no_needless_evacuation | 5 | 60% |

Plans passing every applicable check: **67%** (training labels: 67%, best simple baseline: 100%)

## Adaptation to changed moments of the same world

- 6 changes tested (a road blocked, a shelter full or closed, a wind shift, a new fire). In 83% the simulator says the old plan must be revised; the old plan was still fully valid in 33%.
- keep/revise decision accuracy: **100%**; confusion (simulator verdict / model): {'revise/revise': 5, 'keep/keep': 1}
- needless revisions (old plan fine, change made it worse): 0.0
- plan in force after the answer is valid on the changed world: **100%**

| simulator | adaptation gain vs keeping the stale plan [CI] | gain the best plan would give | share of that recovered [CI] |
|---|---|---|---|
| A | 0.1256 [0.0427, 0.2551] | 0.1256 | 1.0 [1.0, 1.0] |
| B | 0.1085 [0.0325, 0.2414] | 0.1085 | 1.0 [1.0, 1.0] |
| C (held out) | 0.1121 [0.0422, 0.2293] | 0.1121 | 1.0 [1.0, 1.0] |

## Planning under an uncertain report (score across all live hypotheses)

| simulator | gain over betting on the single most likely reading [CI] | gain over alert only [CI] |
|---|---|---|
| A | 0.0193 [-0.3039, 0.3266] | 0.0905 [-0.1048, 0.3864] |
| B | 0.0514 [-0.2147, 0.3551] | 0.0792 [-0.1004, 0.3477] |
| C | 0.1357 [-0.0802, 0.4115] | 0.0938 [-0.0967, 0.3793] |

## Tool selection

F1 1.00; exactly the right set 100%; called an unneeded tool 0%; missed a needed one 0%; made no call when none was needed 1.0.

## Text to scenario

schema ok 100%; every field right 100%; per field {'family': 1.0, 'n_zones': 1.0, 'population': 1.0, 'wind_speed_ms': 1.0, 'wind_from': 1.0, 'fuel_moisture': 1.0, 'ignition_side': 1.0, 'blocked_roads': 1.0, 'closed_shelters': 1.0}

## What this does and does not show
Numbers come from a simulator that ranks plans; it is not calibrated to real incidents. Held-out simulator C and held-out towns guard against the model merely learning one simulator's quirks. Pair these numbers with expert review (data/REVIEW_PACK.md).
