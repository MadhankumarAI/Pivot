# Scorecard: base Qwen3-8B (untuned, 39 prompts)

Rows analysed: {'plan': 13, 'replan': 9, 'hedge': 5, 'tools': 5, 'scenario': 7}

Plan quality is measured in the simulator under A and B (used to choose training labels) and C (held out, never used). Answers that fail validation are replaced by the safe fallback (alert only). Thresholds below were proposed before any results were seen.

## Pass/fail against the proposed thresholds

| criterion | value | threshold | result |
|---|---|---|---|
| plans pass full validation (unconstrained decoding) | 0.000 | >= 0.95 | **FAIL** |
| plans reference a zone/road/shelter that does not exist | 0.000 | <= 0.02 | **PASS** |
| gain over best simple baseline, held-out simulator C: lower 95% bound above 0 | -0.295 | > 0.0 | **FAIL** |
| share of the achievable gain captured, held-out simulator C | 0.000 | >= 0.5 | **FAIL** |
| plans clearly worse than the safe fallback, held-out simulator C | 0.000 | <= 0.05 | **PASS** |
| plans passing every applicable doctrine check (nominal forecast; the simulator-chosen labels themselves pass only ~2/3 because they hedge against forecast error) | None | >= 0.55 | **n/a** |
| keep/revise decision matches the simulator's verdict | 0.111 | >= 0.8 | **FAIL** |
| plan changed when the old one was fine, and the change hurt | 0.000 | <= 0.15 | **PASS** |
| plan in force after the answer is valid on the changed world | 0.111 | >= 0.95 | **FAIL** |
| tool selection F1 against the value-of-information oracle | 0.860 | >= 0.8 | **PASS** |
| text-to-scenario: every field right | 0.000 | >= 0.6 | **FAIL** |

## Validity (is the answer well-formed and consistent with the world?)

| task | n | parses | schema ok | fully valid | invented ids | most common problems |
|---|---|---|---|---|---|---|
| plan | 13 | 85% | 0% | 0% | 0% | {} |
| hedge | 5 | 100% | 0% | 0% | 0% | {} |
| replan | 9 | 100% | 11% | 11% | 0% | {} |

## Plan quality (score difference vs the best simple baseline; higher is better)

| simulator | mean gain [95% CI] | wins / losses | harmful | share of achievable gain captured [CI] |
|---|---|---|---|---|
| A | -0.162 [-0.2818, -0.0674] | 0% / 62% | 0.0% | 0.0 [0.0, 0.0] |
| B | -0.161 [-0.2951, -0.0584] | 0% / 62% | 0.0% | 0.0 [0.0, 0.0] |
| C (held out) | -0.162 [-0.2948, -0.06] | 0% / 62% | 0.0% | 0.0 [0.0, 0.0] |

For reference, the training labels themselves gain +0.041 over the same baseline on C: that is the ceiling this model is trained toward.

Gain on C by group: real towns -0.110 (n=6); synthetic -0.207 (n=7); tier trivial +0.000 (n=3); tier moderate -0.030 (n=3); tier serious -0.130 (n=3); tier severe -0.407 (n=4)

## Adaptation to changed moments of the same world

- 9 changes tested (a road blocked, a shelter full or closed, a wind shift, a new fire). In 33% the simulator says the old plan must be revised; the old plan was still fully valid in 78%.
- keep/revise decision accuracy: **11%**; confusion (simulator verdict / model): {'revise/None': 3, 'keep/keep': 1, 'keep/None': 5}
- needless revisions (old plan fine, change made it worse): 0.0
- plan in force after the answer is valid on the changed world: **11%**

| simulator | adaptation gain vs keeping the stale plan [CI] | gain the best plan would give | share of that recovered [CI] |
|---|---|---|---|
| A | 0.1539 [0.0275, 0.3746] | 0.1539 | 1.0 [1.0, 1.0] |
| B | 0.1573 [0.042, 0.3703] | 0.1573 | 1.0 [1.0, 1.0] |
| C (held out) | 0.0279 [-0.3033, 0.3461] | 0.0279 | 1.0 [1.0, 1.0] |

## Planning under an uncertain report (score across all live hypotheses)

| simulator | gain over betting on the single most likely reading [CI] | gain over alert only [CI] |
|---|---|---|
| A | 0.0123 [-0.227, 0.1858] | 0.0 [0.0, 0.0] |
| B | 0.0719 [-0.0982, 0.217] | 0.0 [0.0, 0.0] |
| C | 0.0571 [-0.0072, 0.1311] | 0.0 [0.0, 0.0] |

## Tool selection

F1 0.86; exactly the right set 60%; called an unneeded tool 40%; missed a needed one 20%; made no call when none was needed None.

## Text to scenario

schema ok 0%; every field right 0%; per field {}

## What this does and does not show
Numbers come from a simulator that ranks plans; it is not calibrated to real incidents. Held-out simulator C and held-out towns guard against the model merely learning one simulator's quirks. Pair these numbers with expert review (data/REVIEW_PACK.md).
