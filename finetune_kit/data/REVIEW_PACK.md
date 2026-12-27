# Expert review pack

Dataset `mix_v2`. 24 plan examples, stratified by difficulty tier and real vs synthetic world.

The 'label' is the plan the pipeline chose. For comparison, two simple plans are shown with the same measured outcomes. Outcomes are simulator results (variants A, B and held-out C), **not real-world predictions**.

**Rubric (score each 1-5; add comments):**
- World plausibility: does this town/situation look realistic (layout, population, shelters, weather)?
- Plan reasonableness: would an emergency planner consider this plan sensible?
- Safety concerns: anything dangerous, impossible or missing (e.g. a vulnerable zone left last)?
- Would you change the order, timing or shelter choice? How?

---
## Example 1: valley (tier: moderate, id `plan-train-236`)

**Situation**
- 11 zones, population 24,257; 3 shelters (capacity 19,599); 1 hospitals
- Weather: wind 7.2 m/s from 314 deg, temp 32 C, humidity 19%, fuel moisture 10.7%
- Fire starts in: Pine Hollow Village (Z00, pop 580)
- Blocked roads: Shivpur Road

**Label plan** (baseline)
- t+  0 min: issue **order** alert to Z00, Z01

Outcome: A: score +0.73, casualties ~802, protected ~22,475 | B: score +0.71, casualties ~975, protected ~22,090 | C: score +0.42, casualties ~1,581, protected ~20,744

Comparison, Alert only: A: score +0.73, casualties ~802, protected ~22,475 | B: score +0.71, casualties ~975, protected ~22,090 | C: score +0.42, casualties ~1,581, protected ~20,744
Comparison, Nearest shelter, leave now: A: score +0.73, casualties ~802, protected ~22,475 | B: score +0.71, casualties ~975, protected ~22,090 | C: score +0.42, casualties ~1,581, protected ~20,744

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 2: real:lahaina_us (tier: moderate, id `plan-train-1467`)

**Situation**
- 9 zones, population 12,360; 12 shelters (capacity 9,500); 0 hospitals
- Weather: wind 9.1 m/s from 63 deg, temp 31 C, humidity 48%, fuel moisture 8.6%
- Fire starts in: Mākila (Z04, pop 640)
- Blocked roads: none

**Label plan** (baseline)
- t+  0 min: issue **order** alert to Z04
- t+  0 min: evacuate **Mākila (Z04, pop 640)** to shelter S07 via HI-30

Outcome: A: score +0.65, casualties ~244, protected ~11,798 | B: score +0.57, casualties ~469, protected ~11,303 | C: score -0.02, casualties ~957, protected ~10,220

Comparison, Alert only: A: score +0.62, casualties ~413, protected ~11,442 | B: score +0.57, casualties ~538, protected ~11,164 | C: score -0.05, casualties ~1,086, protected ~9,946
Comparison, Nearest shelter, leave now: A: score +0.65, casualties ~244, protected ~11,798 | B: score +0.57, casualties ~469, protected ~11,303 | C: score -0.02, casualties ~957, protected ~10,220

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 3: grid_town (tier: serious, id `plan-train-614`)

**Situation**
- 17 zones, population 33,278; 2 shelters (capacity 22,256); 2 hospitals
- Weather: wind 3.6 m/s from 219 deg, temp 35 C, humidity 44%, fuel moisture 9.2%
- Fire starts in: Sundar Market (Z03, pop 1,435)
- Blocked roads: NH-65

**Label plan** (baseline)
- t+  0 min: issue **order** alert to Z03

Outcome: A: score +0.28, casualties ~1,814, protected ~29,248 | B: score -0.01, casualties ~2,904, protected ~26,825 | C: score -1.10, casualties ~7,608, protected ~16,371

Comparison, Alert only: A: score +0.28, casualties ~1,814, protected ~29,248 | B: score -0.01, casualties ~2,904, protected ~26,825 | C: score -1.10, casualties ~7,608, protected ~16,371
Comparison, Nearest shelter, leave now: A: score +0.28, casualties ~1,650, protected ~29,513 | B: score -0.03, casualties ~2,848, protected ~26,913 | C: score -1.11, casualties ~7,475, protected ~16,598

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 4: real:big_bear_us (tier: serious, id `plan-train-595`)

**Situation**
- 16 zones, population 4,891; 7 shelters (capacity 4,800); 1 hospitals
- Weather: wind 3.7 m/s from 223 deg, temp 16 C, humidity 9%, fuel moisture 2.2%
- Fire starts in: Fawnskin II (Z14, pop 551)
- Blocked roads: none

**Label plan** (search)
- t+  0 min: issue **order** alert to Z14, Z12, Z00, Z01
- t+  0 min: evacuate **Fawnskin II (Z14, pop 551)** to shelter S01 via North Shore Drive -> North Shore Drive -> North Shore Drive
- t+  0 min: evacuate **Fawnskin (Z12, pop 55)** to shelter S05 via North Shore Drive
- t+  0 min: evacuate **Big Bear Lake area 1 (Z00, pop 81)** to shelter S01 via North Shore Drive -> North Shore Drive
- t+  0 min: set **North Shore Drive** to evacuation_only
- t+  0 min: set **North Shore Drive** to evacuation_only
- t+  0 min: evacuate **Boulder Bay (Z01, pop 403)** to shelter S03 via Shady Lane -> Wildrose Lane -> Cameron Drive

Outcome: A: score +0.75, casualties ~106, protected ~4,645 | B: score -0.09, casualties ~433, protected ~3,907 | C: score -1.04, casualties ~1,179, protected ~2,251

Comparison, Alert only: A: score +0.51, casualties ~342, protected ~4,130 | B: score -0.34, casualties ~697, protected ~3,342 | C: score -1.33, casualties ~1,481, protected ~1,600
Comparison, Nearest shelter, leave now: A: score +0.65, casualties ~148, protected ~4,552 | B: score -0.26, casualties ~580, protected ~3,581 | C: score -1.20, casualties ~1,326, protected ~1,925

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 5: grid_town (tier: severe, id `plan-train-521`)

**Situation**
- 10 zones, population 24,828; 2 shelters (capacity 15,129); 1 hospitals
- Weather: wind 13.7 m/s from 89 deg, temp 32 C, humidity 9%, fuel moisture 8.0%
- Fire starts in: Bhimtal Heights (Z02, pop 263)
- Blocked roads: Route 21

**Label plan** (or)
- t+  0 min: issue **order** alert to Z00, Z01, Z02, Z03, Z05
- t+  0 min: evacuate **Bhimtal Heights (Z02, pop 263)** to shelter S01 via Tara Road -> NH-43 -> Route 50 -> Nandi Road
- t+  0 min: evacuate **Rampur Valley (Z01, pop 1,425)** to shelter S01 via Gauri Ridge Road -> Bhimtal Road -> Lakshman Ridge Road
- t+  0 min: evacuate **Sundar Chowk (Z05, pop 4,292)** to shelter S01 via NH-43 -> Route 50 -> Nandi Road
- t+  0 min: evacuate **Pine Hollow Market (Z03, pop 951)** to shelter S00 via Lakshman Ridge Road -> Route 28
- t+  0 min: set **NH-43** to evacuation_only
- t+  0 min: set **Route 50** to evacuation_only
- t+  0 min: set **Nandi Road** to evacuation_only
- t+  0 min: set **Lakshman Ridge Road** to evacuation_only

Outcome: A: score -0.44, casualties ~4,040, protected ~15,843 | B: score -0.69, casualties ~5,189, protected ~13,285 | C: score -1.30, casualties ~7,415, protected ~8,242

Comparison, Alert only: A: score -0.92, casualties ~6,334, protected ~10,752 | B: score -1.15, casualties ~7,494, protected ~8,175 | C: score -1.71, casualties ~10,105, protected ~2,372
Comparison, Nearest shelter, leave now: A: score -0.63, casualties ~4,336, protected ~14,995 | B: score -0.87, casualties ~5,565, protected ~12,213 | C: score -1.44, casualties ~8,049, protected ~6,429

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 6: real:mussoorie_in (tier: severe, id `plan-train-2272`)

**Situation**
- 14 zones, population 25,289; 15 shelters (capacity 11,500); 3 hospitals
- Weather: wind 3.5 m/s from 263 deg, temp 26 C, humidity 30%, fuel moisture 5.9%
- Fire starts in: Mussoorie area 10 (Z09, pop 559)
- Blocked roads: none

**Label plan** (baseline)
- t+  0 min: issue **order** alert to Z07, Z13, Z12, Z01, Z05, Z09
- t+  0 min: evacuate **Mussoorie area 6 (Z05, pop 1,098)** to shelter S04 via Dehradun-Mussoorie Road -> Dehradun-Mussoorie Road
- t+  0 min: evacuate **Mussoorie area 10 (Z09, pop 559)** to shelter S02 via Dehradun-Mussoorie Road -> Dehradun-Mussoorie Road -> Dehradun-Mussoorie Road

Outcome: A: score -1.14, casualties ~5,539, protected ~12,951 | B: score -1.40, casualties ~7,580, protected ~8,417 | C: score -1.73, casualties ~10,334, protected ~2,291

Comparison, Alert only: A: score -1.22, casualties ~6,083, protected ~11,771 | B: score -1.46, casualties ~8,047, protected ~7,408 | C: score -1.79, casualties ~10,827, protected ~1,229
Comparison, Nearest shelter, leave now: A: score -1.14, casualties ~5,539, protected ~12,951 | B: score -1.40, casualties ~7,580, protected ~8,417 | C: score -1.73, casualties ~10,334, protected ~2,291

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 7: valley (tier: trivial, id `plan-train-1423`)

**Situation**
- 19 zones, population 21,574; 2 shelters (capacity 13,800); 1 hospitals
- Weather: wind 4.3 m/s from 121 deg, temp 40 C, humidity 45%, fuel moisture 15.2%
- Fire starts in: Mall Colony (Z17, pop 233)
- Blocked roads: Chamba Ridge Road

**Label plan** (baseline)
- t+  0 min: issue **order** alert to Z17

Outcome: A: score +0.94, casualties ~105, protected ~21,341 | B: score +0.94, casualties ~105, protected ~21,341 | C: score +0.82, casualties ~395, protected ~20,696

Comparison, Alert only: A: score +0.94, casualties ~105, protected ~21,341 | B: score +0.94, casualties ~105, protected ~21,341 | C: score +0.82, casualties ~395, protected ~20,696
Comparison, Nearest shelter, leave now: A: score +0.94, casualties ~105, protected ~21,341 | B: score +0.94, casualties ~105, protected ~21,341 | C: score +0.82, casualties ~395, protected ~20,696

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 8: real:big_bear_us (tier: trivial, id `plan-train-59`)

**Situation**
- 16 zones, population 6,158; 7 shelters (capacity 4,800); 1 hospitals
- Weather: wind 4.6 m/s from 207 deg, temp 25 C, humidity 13%, fuel moisture 3.2%
- Fire starts in: Minnelusa II (Z11, pop 57)
- Blocked roads: Golden Oak Road

**Label plan** (baseline)
- t+  0 min: issue **order** alert to Z08, Z11
- t+  0 min: evacuate **Minnelusa (Z08, pop 95)** to shelter S00 via Catalina Road
- t+  0 min: evacuate **Minnelusa II (Z11, pop 57)** to shelter S01 via North Shore Drive

Outcome: A: score +0.68, casualties ~51, protected ~6,042 | B: score +0.23, casualties ~266, protected ~5,566 | C: score -0.77, casualties ~956, protected ~4,031

Comparison, Alert only: A: score +0.66, casualties ~77, protected ~5,988 | B: score +0.22, casualties ~309, protected ~5,472 | C: score -0.79, casualties ~1,009, protected ~3,916
Comparison, Nearest shelter, leave now: A: score +0.68, casualties ~51, protected ~6,042 | B: score +0.23, casualties ~266, protected ~5,566 | C: score -0.77, casualties ~956, protected ~4,031

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 9: grid_town (tier: moderate, id `plan-train-1136`)

**Situation**
- 18 zones, population 48,805; 4 shelters (capacity 54,379); 2 hospitals
- Weather: wind 1.8 m/s from 3 deg, temp 24 C, humidity 23%, fuel moisture 14.1%
- Fire starts in: Kedar Chowk (Z16, pop 769)
- Blocked roads: Route 33

**Label plan** (or)
- t+  0 min: issue **order** alert to Z12, Z16
- t+  0 min: evacuate **Kedar Chowk (Z16, pop 769)** to shelter S03 via Route 17 -> Deodar Road -> NH-60 -> Cedar Road -> Route 8
- t+  0 min: evacuate **Lakshman Market (Z12, pop 2,092)** to shelter S03 via Deodar Road -> NH-60 -> Cedar Road -> Route 8
- t+  0 min: set **Deodar Road** to evacuation_only
- t+  0 min: set **NH-60** to evacuation_only
- t+  0 min: set **Cedar Road** to evacuation_only
- t+  0 min: set **Route 8** to evacuation_only

Outcome: A: score +0.74, casualties ~427, protected ~47,824 | B: score +0.42, casualties ~2,017, protected ~44,291 | C: score +0.25, casualties ~2,036, protected ~44,253

Comparison, Alert only: A: score +0.71, casualties ~1,283, protected ~45,955 | B: score +0.40, casualties ~2,665, protected ~42,883 | C: score +0.21, casualties ~2,961, protected ~42,224
Comparison, Nearest shelter, leave now: A: score +0.74, casualties ~427, protected ~47,824 | B: score +0.41, casualties ~2,017, protected ~44,291 | C: score +0.24, casualties ~2,036, protected ~44,253

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 10: real:big_bear_us (tier: moderate, id `plan-train-2685`)

**Situation**
- 16 zones, population 4,222; 7 shelters (capacity 4,800); 1 hospitals
- Weather: wind 4.6 m/s from 229 deg, temp 19 C, humidity 16%, fuel moisture 3.8%
- Fire starts in: Big Bear Lake area 7 (Z06, pop 55)
- Blocked roads: Golden Oak Road

**Label plan** (search)
- t+  0 min: issue **order** alert to Z08, Z06, Z11
- t+  0 min: evacuate **Minnelusa (Z08, pop 65)** to shelter S00 via Catalina Road
- t+  0 min: evacuate **Big Bear Lake area 7 (Z06, pop 55)** to shelter S00 via Mc Alister Road
- t+  0 min: evacuate **Minnelusa II (Z11, pop 39)** to shelter S01 via North Shore Drive
- t+  0 min: set **Catalina Road** to evacuation_only
- t+  0 min: deploy 3 x RES00 to Z06

Outcome: A: score +0.63, casualties ~37, protected ~4,138 | B: score +0.12, casualties ~308, protected ~3,535 | C: score -1.09, casualties ~975, protected ~2,053

Comparison, Alert only: A: score +0.47, casualties ~109, protected ~3,980 | B: score +0.01, casualties ~361, protected ~3,419 | C: score -1.05, casualties ~992, protected ~2,018
Comparison, Nearest shelter, leave now: A: score +0.51, casualties ~58, protected ~4,091 | B: score +0.04, casualties ~314, protected ~3,522 | C: score -1.02, casualties ~942, protected ~2,125

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 11: grid_town (tier: serious, id `plan-train-132`)

**Situation**
- 13 zones, population 19,367; 3 shelters (capacity 15,968); 1 hospitals
- Weather: wind 12.5 m/s from 272 deg, temp 41 C, humidity 23%, fuel moisture 13.3%
- Fire starts in: Gauri Market (Z00, pop 463)
- Blocked roads: Route 37, Gauri Ridge Road

**Label plan** (baseline)
- t+  0 min: issue **order** alert to Z01, Z00
- t+  0 min: evacuate **Nandi Colony (Z01, pop 576)** to shelter S00 via Route 6 -> Deodar Ridge Road -> Route 43 -> Bhimtal Ridge Road
- t+  0 min: evacuate **Gauri Market (Z00, pop 463)** to shelter S00 via NH-46 -> Route 26 -> Route 14 -> Route 48

Outcome: A: score +0.61, casualties ~389, protected ~18,470 | B: score +0.44, casualties ~606, protected ~18,006 | C: score -0.66, casualties ~3,273, protected ~12,071

Comparison, Alert only: A: score +0.56, casualties ~699, protected ~17,813 | B: score +0.42, casualties ~862, protected ~17,450 | C: score -0.69, casualties ~3,563, protected ~11,448
Comparison, Nearest shelter, leave now: A: score +0.61, casualties ~389, protected ~18,470 | B: score +0.44, casualties ~606, protected ~18,006 | C: score -0.66, casualties ~3,273, protected ~12,071

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 12: real:shimla_in (tier: serious, id `plan-train-1906`)

**Situation**
- 16 zones, population 156,583; 28 shelters (capacity 133,835); 30 hospitals
- Weather: wind 5.6 m/s from 309 deg, temp 23 C, humidity 28%, fuel moisture 5.6%
- Fire starts in: Boilelganj (Z11, pop 1,222)
- Blocked roads: none

**Label plan** (search)
- t+  0 min: issue **order** alert to Z11, Z09, Z15, Z12, Z05, Z01
- t+  0 min: evacuate **Tutikandi (Z09, pop 4,327)** to shelter S27 via R05 -> Shimla Bypass
- t+  0 min: evacuate **Badhai (Z12, pop 3,434)** to shelter S27 via R22 -> R05 -> Shimla Bypass
- t+  0 min: evacuate **The Retreat (Z05, pop 10,396)** to shelter S27 via Shimla Bypass -> Cart Road -> Cart Road
- t+  0 min: evacuate **New Shimla (Z01, pop 16,793)** to shelter S27 via Shimla Bypass
- t+  0 min: set **Shimla Bypass** to evacuation_only
- t+  0 min: set **R05** to evacuation_only
- t+  0 min: set **Shimla Bypass** to evacuation_only
- t+  0 min: set **Shimla Bypass** to evacuation_only
- t+  0 min: set **Cart Road** to evacuation_only
- t+  0 min: set **Cart Road** to evacuation_only
- t+  0 min: set **Circular Road** to evacuation_only
- t+  0 min: deploy 9 x RES00 to Z01
- t+  0 min: set **Cart Road** to contraflow
- t+  0 min: set **R22** to contraflow
- t+  0 min: deploy 1 x RES00 to Z05
- t+  5 min: evacuate **Boilelganj (Z11, pop 1,222)** to shelter S26 via Cart Road -> Shimla Bypass -> Cart Road -> Cart Road -> Circular Road
- t+ 15 min: evacuate **Chaura Maidan (Z15, pop 3,057)** to shelter S27 via Shimla Bypass -> Shimla Bypass -> Cart Road -> Cart Road

Outcome: A: score +0.38, casualties ~5,757, protected ~142,185 | B: score -0.02, casualties ~11,585, protected ~129,064 | C: score -1.25, casualties ~38,668, protected ~67,529

Comparison, Alert only: A: score +0.22, casualties ~15,604, protected ~121,907 | B: score -0.42, casualties ~24,558, protected ~102,010 | C: score -1.45, casualties ~49,703, protected ~46,131
Comparison, Nearest shelter, leave now: A: score +0.30, casualties ~7,485, protected ~136,526 | B: score -0.24, casualties ~15,502, protected ~118,379 | C: score -1.28, casualties ~40,715, protected ~61,323

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 13: valley (tier: severe, id `plan-train-2283`)

**Situation**
- 10 zones, population 21,388; 4 shelters (capacity 24,333); 2 hospitals
- Weather: wind 3.8 m/s from 105 deg, temp 38 C, humidity 35%, fuel moisture 9.6%
- Fire starts in: Gauri Market (Z09, pop 578)
- Blocked roads: NH-49

**Label plan** (baseline)
- t+  0 min: issue **order** alert to Z09, Z08, Z07, Z06
- t+  0 min: deploy 8 x RES00 to Z06

Outcome: A: score +0.32, casualties ~1,300, protected ~18,498 | B: score +0.51, casualties ~1,314, protected ~18,469 | C: score +0.30, casualties ~1,492, protected ~18,072

Comparison, Alert only: A: score +0.24, casualties ~2,374, protected ~16,113 | B: score +0.24, casualties ~2,387, protected ~16,084 | C: score -0.01, casualties ~2,767, protected ~15,239
Comparison, Nearest shelter, leave now: A: score +0.24, casualties ~2,374, protected ~16,113 | B: score +0.24, casualties ~2,387, protected ~16,084 | C: score -0.01, casualties ~2,767, protected ~15,239

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 14: real:lahaina_us (tier: severe, id `plan-train-556`)

**Situation**
- 9 zones, population 14,734; 12 shelters (capacity 9,500); 0 hospitals
- Weather: wind 8.2 m/s from 48 deg, temp 29 C, humidity 55%, fuel moisture 9.7%
- Fire starts in: Pu‘unoa (Z03, pop 884)
- Blocked roads: none

**Label plan** (baseline)
- t+  0 min: issue **order** alert to Z06, Z03, Z04
- t+  0 min: evacuate **Pu‘unoa (Z03, pop 884)** to shelter S11 via HI-30
- t+  0 min: evacuate **Mākila (Z04, pop 763)** to shelter S07 via HI-30

Outcome: A: score -0.47, casualties ~1,398, protected ~11,516 | B: score -1.11, casualties ~2,985, protected ~7,944 | C: score -1.58, casualties ~5,481, protected ~2,433

Comparison, Alert only: A: score -0.57, casualties ~1,614, protected ~11,146 | B: score -1.13, casualties ~3,135, protected ~7,768 | C: score -1.66, casualties ~5,822, protected ~1,795
Comparison, Nearest shelter, leave now: A: score -0.47, casualties ~1,398, protected ~11,516 | B: score -1.11, casualties ~2,985, protected ~7,944 | C: score -1.58, casualties ~5,481, protected ~2,433

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 15: valley (tier: trivial, id `plan-train-758`)

**Situation**
- 18 zones, population 25,781; 4 shelters (capacity 25,720); 1 hospitals
- Weather: wind 3.7 m/s from 7 deg, temp 35 C, humidity 39%, fuel moisture 9.5%
- Fire starts in: Kedar Village (Z16, pop 216)
- Blocked roads: Route 38

**Label plan** (baseline)
- t+  0 min: issue **order** alert to Z16

Outcome: A: score +0.95, casualties ~97, protected ~25,565 | B: score +0.95, casualties ~97, protected ~25,565 | C: score +0.81, casualties ~446, protected ~24,790

Comparison, Alert only: A: score +0.95, casualties ~97, protected ~25,565 | B: score +0.95, casualties ~97, protected ~25,565 | C: score +0.81, casualties ~446, protected ~24,790
Comparison, Nearest shelter, leave now: A: score +0.95, casualties ~97, protected ~25,565 | B: score +0.95, casualties ~97, protected ~25,565 | C: score +0.81, casualties ~446, protected ~24,790

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 16: real:big_bear_us (tier: trivial, id `plan-train-1201`)

**Situation**
- 16 zones, population 5,253; 7 shelters (capacity 4,800); 1 hospitals
- Weather: wind 7.1 m/s from 200 deg, temp 12 C, humidity 32%, fuel moisture 6.6%
- Fire starts in: Minnelusa II (Z11, pop 49)
- Blocked roads: none

**Label plan** (baseline)
- t+  0 min: issue **order** alert to Z11

Outcome: A: score +0.54, casualties ~91, protected ~5,050 | B: score -0.30, casualties ~315, protected ~4,553 | C: score -0.99, casualties ~855, protected ~3,352

Comparison, Alert only: A: score +0.54, casualties ~91, protected ~5,050 | B: score -0.30, casualties ~315, protected ~4,553 | C: score -0.99, casualties ~855, protected ~3,352
Comparison, Nearest shelter, leave now: A: score +0.53, casualties ~81, protected ~5,072 | B: score -0.31, casualties ~312, protected ~4,560 | C: score -1.01, casualties ~847, protected ~3,369

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 17: valley (tier: moderate, id `plan-train-577`)

**Situation**
- 20 zones, population 9,107; 2 shelters (capacity 4,237); 1 hospitals
- Weather: wind 2.6 m/s from 297 deg, temp 38 C, humidity 24%, fuel moisture 13.6%
- Fire starts in: Gauri Heights (Z00, pop 155)
- Blocked roads: none

**Label plan** (baseline)
- t+  0 min: issue **order** alert to Z00

Outcome: A: score +0.94, casualties ~70, protected ~8,952 | B: score +0.94, casualties ~70, protected ~8,952 | C: score +0.94, casualties ~70, protected ~8,952

Comparison, Alert only: A: score +0.94, casualties ~70, protected ~8,952 | B: score +0.94, casualties ~70, protected ~8,952 | C: score +0.94, casualties ~70, protected ~8,952
Comparison, Nearest shelter, leave now: A: score +0.88, casualties ~42, protected ~9,006 | B: score +0.88, casualties ~58, protected ~8,973 | C: score +0.88, casualties ~53, protected ~8,980

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 18: real:gatlinburg_us (tier: moderate, id `plan-train-1167`)

**Situation**
- 8 zones, population 3,908; 6 shelters (capacity 3,200); 1 hospitals
- Weather: wind 6.0 m/s from 156 deg, temp 12 C, humidity 72%, fuel moisture 13.8%
- Fire starts in: Cartertown (Z07, pop 329)
- Blocked roads: none

**Label plan** (baseline)
- t+  0 min: issue **order** alert to Z07
- t+  0 min: evacuate **Cartertown (Z07, pop 329)** to shelter S03 via Old Cartertown Road -> Brownsridge Road

Outcome: A: score +0.82, casualties ~44, protected ~3,801 | B: score +0.73, casualties ~114, protected ~3,641 | C: score +0.57, casualties ~120, protected ~3,625

Comparison, Alert only: A: score +0.73, casualties ~148, protected ~3,579 | B: score +0.73, casualties ~148, protected ~3,579 | C: score +0.50, casualties ~186, protected ~3,495
Comparison, Nearest shelter, leave now: A: score +0.82, casualties ~44, protected ~3,801 | B: score +0.73, casualties ~114, protected ~3,641 | C: score +0.57, casualties ~120, protected ~3,625

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 19: valley (tier: serious, id `plan-train-1776`)

**Situation**
- 18 zones, population 32,821; 4 shelters (capacity 38,623); 1 hospitals
- Weather: wind 10.2 m/s from 64 deg, temp 28 C, humidity 33%, fuel moisture 6.1%
- Fire starts in: Sundar Chowk (Z16, pop 707)
- Blocked roads: Route 7

**Label plan** (search)
- t+  0 min: issue **order** alert to Z16, Z15, Z14, Z17, Z12
- t+  0 min: evacuate **Sundar Chowk (Z16, pop 707)** to shelter S03 via NH-24 -> Cedar Road -> Mall Road -> Sundar Ridge Road -> Route 46 -> Bhimtal Ridge Road -> Route 20 -> Route 42 -> Shivpur Ridge Road -> Pine Hollow Ridge Road -> Bhimtal Road
- t+  0 min: evacuate **Tara Chowk (Z15, pop 737)** to shelter S03 via Cedar Road -> Mall Road -> Sundar Ridge Road -> Route 46 -> Bhimtal Ridge Road -> Route 20 -> Route 42 -> Shivpur Ridge Road -> Pine Hollow Ridge Road -> Bhimtal Road
- t+  0 min: evacuate **Tara Village (Z14, pop 1,245)** to shelter S03 via Mall Road -> Sundar Ridge Road -> Route 46 -> Bhimtal Ridge Road -> Route 20 -> Route 42 -> Shivpur Ridge Road -> Pine Hollow Ridge Road -> Bhimtal Road
- t+  0 min: evacuate **Chamba Camp (Z17, pop 1,785)** to shelter S03 via Route 19 -> NH-24 -> Cedar Road -> Mall Road -> Sundar Ridge Road -> Route 46 -> Bhimtal Ridge Road -> Route 20 -> Route 42 -> Shivpur Ridge Road -> Pine Hollow Ridge Road -> Bhimtal Road
- t+  0 min: set **Mall Road** to evacuation_only
- t+  0 min: set **Sundar Ridge Road** to evacuation_only
- t+  0 min: set **Route 46** to evacuation_only
- t+  0 min: set **Bhimtal Ridge Road** to evacuation_only
- t+  0 min: set **Route 20** to evacuation_only
- t+  0 min: set **Route 42** to evacuation_only
- t+  0 min: set **Shivpur Ridge Road** to evacuation_only
- t+  0 min: set **Pine Hollow Ridge Road** to evacuation_only
- t+  0 min: set **Bhimtal Road** to evacuation_only
- t+  0 min: deploy 4 x RES00 to Z17
- t+  0 min: deploy 2 x RES03 to Z14
- t+  0 min: set **NH-24** to evacuation_only
- t+  0 min: evacuate **Ashok Bazaar (Z12, pop 2,574)** to shelter S01 via Route 46 -> Bhimtal Ridge Road -> Route 20 -> Route 42 -> Shivpur Ridge Road -> Pine Hollow Ridge Road -> Bhimtal Road -> Route 34 -> Deodar Ridge Road
- t+  0 min: set **Deodar Ridge Road** to evacuation_only

Outcome: A: score +0.21, casualties ~1,470, protected ~29,228 | B: score +0.17, casualties ~1,685, protected ~28,714 | C: score -0.16, casualties ~4,051, protected ~23,442

Comparison, Alert only: A: score +0.14, casualties ~2,974, protected ~26,212 | B: score +0.05, casualties ~3,961, protected ~24,018 | C: score -0.33, casualties ~6,396, protected ~18,608
Comparison, Nearest shelter, leave now: A: score +0.20, casualties ~1,945, protected ~28,157 | B: score +0.09, casualties ~2,983, protected ~25,837 | C: score -0.29, casualties ~5,418, protected ~20,412

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 20: real:lahaina_us (tier: serious, id `plan-train-90`)

**Situation**
- 9 zones, population 12,458; 12 shelters (capacity 9,500); 0 hospitals
- Weather: wind 5.2 m/s from 54 deg, temp 31 C, humidity 43%, fuel moisture 7.8%
- Fire starts in: Kapunakea (Z01, pop 1,960)
- Blocked roads: none

**Label plan** (baseline)
- t+  0 min: issue **order** alert to Z01

Outcome: A: score +0.03, casualties ~1,442, protected ~9,254 | B: score -0.72, casualties ~2,712, protected ~6,432 | C: score -1.72, casualties ~5,252, protected ~788

Comparison, Alert only: A: score +0.03, casualties ~1,442, protected ~9,254 | B: score -0.72, casualties ~2,712, protected ~6,432 | C: score -1.72, casualties ~5,252, protected ~788
Comparison, Nearest shelter, leave now: A: score +0.03, casualties ~1,442, protected ~9,254 | B: score -0.72, casualties ~2,712, protected ~6,432 | C: score -1.72, casualties ~5,252, protected ~788

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 21: grid_town (tier: severe, id `plan-train-26`)

**Situation**
- 11 zones, population 11,171; 4 shelters (capacity 13,078); 2 hospitals
- Weather: wind 13.8 m/s from 356 deg, temp 30 C, humidity 18%, fuel moisture 5.6%
- Fire starts in: Cedar Heights (Z10, pop 665)
- Blocked roads: none

**Label plan** (search)
- t+  0 min: issue **order** alert to Z10, Z07, Z08, Z04, Z02, Z05 ...
- t+  0 min: evacuate **Cedar Heights (Z10, pop 665)** to shelter S00 via Rampur Road -> NH-46 -> Mall Road
- t+  0 min: evacuate **Nandi Market (Z07, pop 956)** to shelter S03 via Bhimtal Ridge Road -> Route 9
- t+  0 min: evacuate **Bhimtal Camp (Z08, pop 1,015)** to shelter S00 via Deodar Road -> NH-61 -> Mall Road
- t+  0 min: evacuate **Ashok Bazaar (Z04, pop 366)** to shelter S00 via Mall Road
- t+  0 min: evacuate **Lakshman Valley (Z02, pop 1,035)** to shelter S00 via Shivpur Road
- t+  0 min: evacuate **Pine Hollow Valley (Z05, pop 1,160)** to shelter S01 via Tara Road
- t+  0 min: evacuate **Rampur Heights (Z06, pop 800)** to shelter S03 via Route 9
- t+  0 min: evacuate **Rampur Camp (Z09, pop 338)** to shelter S03 via Pine Hollow Road -> Route 9
- t+  0 min: set **Mall Road** to evacuation_only
- t+  0 min: set **Route 9** to evacuation_only
- t+  0 min: evacuate **Tara Bazaar (Z01, pop 430)** to shelter S03 via Rampur Ridge Road -> Route 52
- t+  0 min: set **Rampur Road** to evacuation_only

Outcome: A: score -0.32, casualties ~1,272, protected ~8,321 | B: score -0.47, casualties ~1,659, protected ~7,454 | C: score -0.68, casualties ~2,214, protected ~6,198

Comparison, Alert only: A: score -1.42, casualties ~3,483, protected ~3,430 | B: score -1.54, casualties ~3,944, protected ~2,407 | C: score -1.78, casualties ~4,755, protected ~604
Comparison, Nearest shelter, leave now: A: score -0.49, casualties ~1,524, protected ~7,677 | B: score -0.65, casualties ~1,949, protected ~6,713 | C: score -0.86, casualties ~2,531, protected ~5,392

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 22: real:lahaina_us (tier: severe, id `plan-train-24`)

**Situation**
- 9 zones, population 14,313; 12 shelters (capacity 9,500); 0 hospitals
- Weather: wind 9.1 m/s from 63 deg, temp 31 C, humidity 48%, fuel moisture 8.6%
- Fire starts in: Kapunakea (Z01, pop 2,251)
- Blocked roads: HI-30

**Label plan** (search)
- t+  0 min: issue **order** alert to Z01, Z02
- t+  0 min: deploy 2 x RES00 to Z02

Outcome: A: score -0.76, casualties ~2,435, protected ~8,902 | B: score -1.10, casualties ~4,205, protected ~4,968 | C: score -1.76, casualties ~6,046, protected ~878

Comparison, Alert only: A: score -0.78, casualties ~2,695, protected ~8,325 | B: score -1.14, casualties ~4,551, protected ~4,200 | C: score -1.76, casualties ~6,142, protected ~663
Comparison, Nearest shelter, leave now: A: score -0.78, casualties ~2,695, protected ~8,325 | B: score -1.14, casualties ~4,551, protected ~4,200 | C: score -1.76, casualties ~6,142, protected ~663

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 23: grid_town (tier: trivial, id `plan-train-1774`)

**Situation**
- 14 zones, population 37,768; 2 shelters (capacity 29,466); 1 hospitals
- Weather: wind 9.6 m/s from 28 deg, temp 35 C, humidity 18%, fuel moisture 15.3%
- Fire starts in: Bhimtal Village (Z12, pop 321)
- Blocked roads: Chamba Road, Route 19, NH-50, Gauri Ridge Road, Shivpur Ridge Road

**Label plan** (baseline)
- t+  0 min: issue **order** alert to Z12

Outcome: A: score +0.89, casualties ~220, protected ~37,279 | B: score +0.95, casualties ~144, protected ~37,447 | C: score +0.59, casualties ~1,461, protected ~34,521

Comparison, Alert only: A: score +0.89, casualties ~220, protected ~37,279 | B: score +0.95, casualties ~144, protected ~37,447 | C: score +0.59, casualties ~1,461, protected ~34,521
Comparison, Nearest shelter, leave now: A: score +0.86, casualties ~133, protected ~37,464 | B: score +0.92, casualties ~109, protected ~37,515 | C: score +0.56, casualties ~1,404, protected ~34,637

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
## Example 24: real:big_bear_us (tier: trivial, id `plan-train-839`)

**Situation**
- 16 zones, population 4,559; 7 shelters (capacity 4,800); 1 hospitals
- Weather: wind 6.6 m/s from 198 deg, temp 13 C, humidity 47%, fuel moisture 8.9%
- Fire starts in: Minnelusa II (Z11, pop 42)
- Blocked roads: North Shore Drive

**Label plan** (baseline)
- t+  0 min: issue **order** alert to Z11

Outcome: A: score +0.53, casualties ~97, protected ~4,343 | B: score +0.09, casualties ~203, protected ~4,108 | C: score -0.41, casualties ~488, protected ~3,475

Comparison, Alert only: A: score +0.53, casualties ~97, protected ~4,343 | B: score +0.09, casualties ~203, protected ~4,108 | C: score -0.41, casualties ~488, protected ~3,475
Comparison, Nearest shelter, leave now: A: score +0.52, casualties ~86, protected ~4,368 | B: score +0.08, casualties ~198, protected ~4,118 | C: score -0.42, casualties ~479, protected ~3,493

Reviewer scores: world __/5, plan __/5, safety __/5. Comments:

---
