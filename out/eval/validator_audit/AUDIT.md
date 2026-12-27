# Validator audit

Worlds: 40 held-out scenarios. Seeds fixed; rerun with `python -m pivot.eval.validator_audit`.

## 1. Mutation test (inject one known fault into a valid plan)

Control: 280/280 valid plans accepted (false-reject rate 0.0%).

| injected fault | mutants | named the right code | recall |
|---|---|---|---|
| unknown zone id | 229 | 229 (+0 by schema) | 100.0% |
| unknown shelter id | 229 | 229 (+0 by schema) | 100.0% |
| unknown road id in route | 229 | 229 (+0 by schema) | 100.0% |
| unknown resource id | 40 | 40 (+0 by schema) | 100.0% |
| unknown zone in alert | 221 | 221 (+0 by schema) | 100.0% |
| resource overbooked | 40 | 40 (+0 by schema) | 100.0% |
| shelter over capacity | 50 | 50 (+0 by schema) | 100.0% |
| shelter closed or full | 229 | 229 (+0 by schema) | 100.0% |
| road blocked on route | 204 | 204 (+0 by schema) | 100.0% |
| route has a gap | 219 | 219 (+0 by schema) | 100.0% |
| route ends at wrong zone | 214 | 214 (+0 by schema) | 100.0% |
| zone evacuated twice | 229 | 229 (+0 by schema) | 100.0% |
| contradictory road rules | 280 | 280 (+0 by schema) | 100.0% |
| plan closes its own route | 229 | 229 (+0 by schema) | 100.0% |
| false assumption | 280 | 280 (+0 by schema) | 100.0% |
| assumption about unknown entity | 280 | 280 (+0 by schema) | 100.0% |
| stale world hash | 280 | 280 (+0 by schema) | 100.0% |

Total mutants 3482; caught with the right code 3482; **missed 0**.

## 2. Reference checker (separately written) vs production validator

3000 random plans; same accept/reject verdict on 3000 (100.00%); identical error-code sets on 2999 (99.97%); 20% of the plans pass (so both the accept and reject paths are exercised).

Known code-set difference: when a zone is evacuated twice and the first action names a shelter that does not exist, production counts the second action's shelter for capacity and the reference ignores it. The plan is rejected either way (conflicting actions and unknown id), so no verdict changes.

Disagreements (first few): prod ['conflicting_actions', 'route_blocked', 'route_discontinuous', 'shelter_capacity_exceeded', 'unknown_entity'] vs ref ['conflicting_actions', 'route_blocked', 'route_discontinuous', 'unknown_entity']

## 3. Validator vs the simulator (an outside view)

749 plans simulated (3 seeds each).

- Capacity rule: when the validator flags capacity (50 plans) the simulator reports shelter overflow in 0.7 of runs; when it does not (699 plans) overflow occurs in 0.0.
- Route rules: plans flagged for route problems (457) score 0.4244 on average vs 0.4602 for the rest.
- Overall: valid plans (280) score 0.4536 vs invalid plans (469) 0.4292.

## 4. Can the audit fail? (blind the validator to one rule at a time)

| rule removed | mutants missed | fuzz disagreements | audit noticed (either test) |
|---|---|---|---|
| unknown_entity | 160 | 54 | yes |
| resource_overbooked | 6 | 5 | yes |
| shelter_capacity_exceeded | 8 | 27 | yes |
| shelter_unavailable | 29 | 13 | yes |
| route_blocked | 21 | 4 | yes |
| route_closed_by_plan | 29 | 11 | yes |
| route_discontinuous | 55 | 55 | yes |
| conflicting_actions | 65 | 27 | yes |
| assumption_violated | 36 | 7 | yes |
| stale_world_state | 36 | 0 | yes |

## What this does not show

- The reference checker has the same author and rule list: it finds implementation slips, not a wrong rule.
- The faults are ones we thought of; unknown unknowns are not covered.
- The simulator's overflow counts only people who actually arrive, so it is a looser test than the validator's static sum; low overflow on flagged plans does not make the rule wrong.
- Domain-expert review of the rules (data/REVIEW_PACK.md) is still required.
