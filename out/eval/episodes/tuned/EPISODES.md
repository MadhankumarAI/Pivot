# Moment sweep: tuned Qwen3-8B

20 worlds, 60 successive moments. The model's own plan carries from one moment to the next (closed loop). Failed answers fail closed (keep the old plan if still valid, else alert only).

- answers that parse: 93%; plan in force valid on the changed world: **100%**; outcomes: {'fallback_alert': 7, 'fallback_keep': 18, 'keep': 27, 'revise': 8}
- the first plan was still valid at 62% of moments; the simulator says a revision was warranted at 72%
- keep/revise matches the simulator's verdict: **53%**; false alarms (changed a plan that was fine): 0.0; missed revisions: 0.6512

Tracking ratio = (plan in force - alert only) / (best plan found for that moment - alert only). 1.0 means as good as the best known plan for that exact moment.

| simulator | tracking ratio, model [CI] | tracking ratio, never adapt (first plan forever) [CI] | model minus never-adapt [CI] | worse than alert-only |
|---|---|---|---|---|
| A | 0.203 [0.08, 0.3442] | 0.1296 [0.0167, 0.2567] | 0.0159 [0.0035, 0.0307] | 3.3% |
| B | 0.2416 [0.0636, 0.4517] | 0.1602 [0.0171, 0.3484] | 0.0155 [-0.0011, 0.0364] | 5.0% |
| C (held out) | 0.2916 [0.1093, 0.5199] | 0.172 [0.0204, 0.363] | 0.0207 [0.0043, 0.0413] | 1.7% |

By moment (simulator C): moment 1: model 0.5225, never-adapt 0.3137 (n=20); moment 2: model 0.2499, never-adapt 0.1279 (n=20); moment 3: model 0.1637, never-adapt 0.1139 (n=20)

If the model's tracking ratio stays high and clearly above never-adapt as moments accumulate, it is adapting to the world, not replaying one plan.
