# Simulator validation report

**Context of use.** Compare candidate response plans on a shared world and generate training labels. Not a predictor of real casualties.

Worlds covered: grid_town, valley, wui_sprawl, real:paradise_us, real:lahaina_us, real:mati_gr, real:gatlinburg_us, real:pedrogao_pt, real:big_bear_us, real:mussoorie_in, real:shimla_in, real:kullu_in, real:almora_in, real:estes_park_us

## 1. Verification (does the code do what it says?)
143 plan runs checked. Violations: {'conservation': 0, 'determinism': 0, 'negative_values': 0, 'casualties_exceed_population': 0, 'faster_fire_helps': 0}. **PASS**

## 2. Sensitivity (which uncertain inputs matter, and do they flip plan rankings?)
18 scenarios, each input perturbed one at a time (low and high).

| input | mean abs score change | rank agreement (Kendall tau) |
|---|---|---|
| spread_multiplier | 0.2839 | 0.837 |
| wind_dir_offset_deg | 0.2737 | 0.798 |
| wind_speed_factor | 0.1747 | 0.885 |
| ignition_delay_min | 0.1417 | 0.794 |
| p_casualty_stay | 0.0764 | 0.957 |
| departure_spread_min | 0.035 | 0.883 |
| alert_delay_min | 0.0195 | 0.935 |
| compliance | 0.0169 | 1.0 |
| p_casualty_road | 0.0104 | 0.991 |
| background_traffic | 0.0058 | 1.0 |
| free_speed_kmh | 0.0048 | 0.991 |

Worst-case mean rank agreement across inputs: 0.794. High rank agreement means the *ordering* of plans survives even when absolute scores move.

## 3. Structural robustness (rankings under three structurally different simulators)
36 scenarios.

- Mean Kendall tau: {'A_vs_B': 0.676, 'A_vs_C': 0.669, 'B_vs_C': 0.628}
- Minimum: {'A_vs_B': -1.0, 'A_vs_C': -1.0, 'B_vs_C': -1.0}
- Top plan agrees between A and B: 75%
- Top plan of the A+B label ensemble is also top under held-out C: 72%

## 4. Plausibility
- 36 scenarios with a fire threat.
- Evacuating beats doing nothing on casualties: 1.0
- Median casualties, evacuate / do nothing: 0.538
- Leaving now is at least as good as staged departure: 0.833

## What this does not show
No calibration against real fire or evacuation outcomes is claimed. Parameters are plausible, not fitted. Rankings are what the dataset relies on, and rankings are what is tested here.
