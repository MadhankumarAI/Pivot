# Scorecard: selftest alert

Rows analysed: {'plan': 6, 'replan': 6, 'hedge': 6, 'tools': 6, 'scenario': 6}

Plan quality is measured in the simulator under A and B (used to choose training labels) and C (held out, never used). Answers that fail validation are replaced by the safe fallback (alert only). Thresholds below were proposed before any results were seen.

## Pass/fail against the proposed thresholds

| criterion | value | threshold | result |
|---|---|---|---|
| plans pass full validation (unconstrained decoding) | 1.000 | >= 0.95 | **PASS** |
| plans reference a zone/road/shelter that does not exist | 0.000 | <= 0.02 | **PASS** |
| gain over best simple baseline, held-out simulator C: lower 95% bound above 0 | -0.215 | > 0.0 | **FAIL** |
| share of the achievable gain captured, held-out simulator C | 0.000 | >= 0.5 | **FAIL** |
| plans clearly worse than the safe fallback, held-out simulator C | 0.000 | <= 0.05 | **PASS** |
| plans passing every applicable doctrine check | 1.000 | >= 0.8 | **PASS** |
| keep/revise decision matches the simulator's verdict | 0.833 | >= 0.8 | **PASS** |
| plan changed when the old one was fine, and the change hurt | 0.000 | <= 0.15 | **PASS** |
| plan in force after the answer is valid on the changed world | 1.000 | >= 0.95 | **PASS** |
| tool selection F1 against the value-of-information oracle | 0.500 | >= 0.8 | **FAIL** |
| text-to-scenario: every field right | 0.000 | >= 0.6 | **FAIL** |

## Validity (is the answer well-formed and consistent with the world?)

| task | n | parses | schema ok | fully valid | invented ids | most common problems |
|---|---|---|---|---|---|---|
| plan | 6 | 100% | 100% | 100% | 0% | {} |
| hedge | 6 | 100% | 100% | 100% | 0% | {} |
| replan | 6 | 100% | 100% | 100% | 0% | {} |

## Plan quality (score difference vs the best simple baseline; higher is better)

| simulator | mean gain [95% CI] | wins / losses | harmful | share of achievable gain captured [CI] |
|---|---|---|---|---|
| A | -0.100 [-0.2233, -0.006] | 0% / 67% | 0.0% | 0.0 [0.0, 0.0] |
| B | -0.069 [-0.1678, 0.0034] | 17% / 50% | 0.0% | 0.0 [0.0, 0.0] |
| C (held out) | -0.092 [-0.2147, -0.002] | 17% / 50% | 0.0% | 0.0 [0.0, 0.0] |

For reference, the training labels themselves gain +0.103 over the same baseline on C: that is the ceiling this model is trained toward.

Gain on C by group: real towns -0.052 (n=3); synthetic -0.131 (n=3); tier trivial +0.000 (n=1); tier moderate -0.009 (n=2); tier serious -0.078 (n=2); tier severe -0.377 (n=1)

## Logical soundness (rule-based doctrine audit; no simulator involved)

| check | applicable | pass rate |
|---|---|---|
| capacity_and_status_respected | 6 | 100% |
| threatened_zones_addressed | 6 | 100% |
| departs_before_fire_arrival | 0 | n/a |
| routes_clear_of_fire_in_time | 0 | n/a |
| shelters_not_overrun_by_fire | 0 | n/a |
| resources_sent_to_threatened_zones | 0 | n/a |
| no_needless_evacuation | 0 | n/a |

Plans passing every applicable check: **100%** (training labels: 67%, best simple baseline: 100%)

## Adaptation to changed moments of the same world

- 6 changes tested (a road blocked, a shelter full or closed, a wind shift, a new fire). In 83% the simulator says the old plan must be revised; the old plan was still fully valid in 33%.
- keep/revise decision accuracy: **83%**; confusion (simulator verdict / model): {'revise/revise': 5, 'keep/revise': 1}
- needless revisions (old plan fine, change made it worse): 0.0
- plan in force after the answer is valid on the changed world: **100%**

| simulator | adaptation gain vs keeping the stale plan [CI] | gain the best plan would give | share of that recovered [CI] |
|---|---|---|---|
| A | -0.168 [-0.3808, 0.1154] | 0.1256 | -1.1072 [-5.3995, 0.6905] |
| B | -0.1596 [-0.3882, 0.1624] | 0.1085 | -0.5768 [-5.8714, 0.8261] |
| C (held out) | -0.189 [-0.4382, 0.1385] | 0.1121 | -1.686 [-9.8032, 0.3721] |

## Planning under an uncertain report (score across all live hypotheses)

| simulator | gain over betting on the single most likely reading [CI] | gain over alert only [CI] |
|---|---|---|
| A | -0.0712 [-0.2285, 0.0444] | 0.0 [0.0, 0.0] |
| B | -0.0277 [-0.1234, 0.0313] | 0.0 [0.0, 0.0] |
| C | 0.0419 [-0.0073, 0.096] | 0.0 [0.0, 0.0] |

## Tool selection

F1 0.50; exactly the right set 50%; called an unneeded tool 0%; missed a needed one 50%; made no call when none was needed 1.0.

## Text to scenario

schema ok 0%; every field right 0%; per field {}

## What this does and does not show
Numbers come from a simulator that ranks plans; it is not calibrated to real incidents. Held-out simulator C and held-out towns guard against the model merely learning one simulator's quirks. Pair these numbers with expert review (data/REVIEW_PACK.md).
