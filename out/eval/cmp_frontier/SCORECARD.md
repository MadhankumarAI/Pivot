# Scorecard: cmp frontier (80 strategy rows)

Rows analysed: {'replan': 25, 'plan': 40, 'hedge': 15}

Plan quality is measured in the simulator under A and B (used to choose training labels) and C (held out, never used). Answers that fail validation are replaced by the safe fallback (alert only). Thresholds below were proposed before any results were seen.

## Pass/fail against the proposed thresholds

| criterion | value | threshold | result |
|---|---|---|---|
| plans pass full validation (unconstrained decoding) | 0.950 | >= 0.95 | **PASS** |
| plans reference a zone/road/shelter that does not exist | 0.000 | <= 0.02 | **PASS** |
| gain over best simple baseline, held-out simulator C: lower 95% bound above 0 | -0.025 | > 0.0 | **FAIL** |
| share of the achievable gain captured, held-out simulator C | 1.081 | >= 0.5 | **PASS** |
| plans clearly worse than the safe fallback, held-out simulator C | 0.300 | <= 0.05 | **FAIL** |
| plans passing every applicable doctrine check (nominal forecast; the simulator-chosen labels themselves pass only ~2/3 because they hedge against forecast error) | 0.250 | >= 0.55 | **FAIL** |
| keep/revise decision matches the simulator's verdict | 0.560 | >= 0.8 | **FAIL** |
| plan changed when the old one was fine, and the change hurt | 0.750 | <= 0.15 | **FAIL** |
| plan in force after the answer is valid on the changed world | 1.000 | >= 0.95 | **PASS** |
| tool selection F1 against the value-of-information oracle | None | >= 0.8 | **n/a** |
| text-to-scenario: every field right | None | >= 0.6 | **n/a** |

## Validity (is the answer well-formed and consistent with the world?)

| task | n | parses | schema ok | fully valid | invented ids | most common problems |
|---|---|---|---|---|---|---|
| plan | 40 | 100% | 100% | 95% | 0% | {'shelter_capacity_exceeded': 1, 'assumption_violated': 1} |
| hedge | 15 | 100% | 100% | 100% | 0% | {} |
| replan | 25 | 100% | 100% | 100% | 0% | {} |

## Plan quality (score difference vs the best simple baseline; higher is better)

| simulator | mean gain [95% CI] | wins / losses | harmful | share of achievable gain captured [CI] |
|---|---|---|---|---|
| A | -0.104 [-0.1749, -0.0222] | 20% / 80% | 52.5% | 0.6763 [0.289, 1.001] |
| B | -0.041 [-0.1127, 0.0335] | 38% / 62% | 47.5% | 0.8007 [0.4626, 1.1172] |
| C (held out) | +0.047 [-0.0254, 0.1233] | 52% / 48% | 30.0% | 1.0815 [0.7838, 1.5531] |

For reference, the training labels themselves gain +0.038 over the same baseline on C: that is the ceiling this model is trained toward.

Gain on C by group: real towns +0.188 (n=15); synthetic -0.038 (n=25); tier trivial -0.016 (n=8); tier moderate +0.063 (n=11); tier serious +0.070 (n=11); tier severe +0.053 (n=10)

## Logical soundness (rule-based doctrine audit; no simulator involved)

| check | applicable | pass rate |
|---|---|---|
| capacity_and_status_respected | 40 | 95% |
| threatened_zones_addressed | 40 | 100% |
| departs_before_fire_arrival | 38 | 100% |
| routes_clear_of_fire_in_time | 39 | 100% |
| shelters_not_overrun_by_fire | 39 | 100% |
| resources_sent_to_threatened_zones | 40 | 45% |
| no_needless_evacuation | 39 | 26% |

Plans passing every applicable check: **25%** (training labels: 78%, best simple baseline: 100%)

## Adaptation to changed moments of the same world

- 25 changes tested (a road blocked, a shelter full or closed, a wind shift, a new fire). In 52% the simulator says the old plan must be revised; the old plan was still fully valid in 68%.
- keep/revise decision accuracy: **56%**; confusion (simulator verdict / model): {'revise/revise': 12, 'keep/revise': 10, 'revise/keep': 1, 'keep/keep': 2}
- needless revisions (old plan fine, change made it worse): 0.75
- plan in force after the answer is valid on the changed world: **100%**

| simulator | adaptation gain vs keeping the stale plan [CI] | gain the best plan would give | share of that recovered [CI] |
|---|---|---|---|
| A | 0.1045 [0.0206, 0.2116] | 0.1723 | 0.6436 [0.1692, 1.5403] |
| B | 0.0921 [0.0091, 0.1918] | 0.1492 | 0.5966 [0.0348, 1.2135] |
| C (held out) | 0.1294 [0.0272, 0.2396] | 0.1229 | 0.8847 [0.2275, 1.8178] |

## Planning under an uncertain report (score across all live hypotheses)

| simulator | gain over betting on the single most likely reading [CI] | gain over alert only [CI] |
|---|---|---|
| A | -0.0682 [-0.1507, 0.0119] | -0.0557 [-0.1588, 0.0516] |
| B | -0.0415 [-0.1247, 0.045] | -0.0816 [-0.1757, 0.0197] |
| C | 0.0154 [-0.0572, 0.0933] | -0.024 [-0.105, 0.062] |

## What this does and does not show
Numbers come from a simulator that ranks plans; it is not calibrated to real incidents. Held-out simulator C and held-out towns guard against the model merely learning one simulator's quirks. Pair these numbers with expert review (data/REVIEW_PACK.md).
