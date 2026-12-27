# Pivot: demo script (about 7 minutes)

**The one-line pitch:** an AI drafts an evacuation plan, other planners challenge it, a simulator burns every plan and counts, and the plan that saves the most people wins. A person still decides.

## Before you start (5 minutes, do this first)

1. Close VS Code, Teams and spare browser windows. The laptop has 7.5 GB of memory and the 3D map needs about 1.5 GB free. Plug in the charger.
2. Run `powershell -ExecutionPolicy Bypass -File scripts/demo.ps1`. Add `-Offline` to skip the GPU box. Wait for "council ready": it warms up the main town.
3. The browser opens http://127.0.0.1:8000/live. Use Chrome, 100% zoom, full screen (F11).
4. The 3D demo needs **no internet and no GPU box**. Both towns are saved on the laptop (`data/tile_cache`, 85 MB, not in git). On another laptop, run `python scripts/cache_tiles.py` once while online.
5. Only for generating a new model answer live in the dashboard: the GPU box must be serving (`tmux ls` shows `serve`). If not: `cd ~/pivot_train && . .venv/bin/activate && tmux new -s serve`, then `PYTHONPATH=shim python serve_model.py --model outputs/merged --port 8765`.

## The 3D demo (4 minutes): Estes Park, fire 9

Keys: right and left arrows change act, Space plays and pauses. Drag to pan, right-drag to turn, the compass resets the view.

**1. The model alone (40 s).** Press Space. "This is Estes Park, Colorado: real terrain, real streets. Our fine-tuned model was asked for a plan. It sent a warning and moved no one." Let the count climb to about 94. "We found this in our own model, and we built the next part because of it."

**2. Many futures (50 s).** Right arrow. "The model's plan now has to compete, against rule planners, an optimiser and a search. Every arc is a plan the simulator really ran, about 1,900 fires in a few seconds, on this laptop." When it lands: "58 lives lost on average instead of 247." Point at **Winning plan written by**: "it says who wrote it. This time it was the search, not the model."

**Ride with a convoy (60 s, the best minute of the demo).** Press the button under the 58. People walk out of their homes and board, then you travel with the escorted convoy to the shelter. "When they leave, which roads they take and when they arrive come from the simulation. The single figures, buses and escort cars are drawn on top." **Back to the whole town** or Escape ends it.

**Road traffic (30 s, optional).** Press play, pause at about 35 minutes, then click Moraine Avenue. "1,800 vehicles an hour, 24% already taken by everyday traffic, 1,365 spare. Thirty vehicles on it now, one every 55 metres." Roads turn from green to amber to red as they fill.

**3. Two outcomes (60 s).** Right arrow. Same town, wind and fire. Wait for the card: **73 more people alive**.

**4. Break it (60 s).** Right arrow. Hover over the lower-left green road until it says **Moraine Avenue**, and click. "That road just closed. It thinks again, now." Five to ten seconds later it answers: 106 on average, worse than 58 because a road is gone, still far better than 247. Then let the examiner close one.

**Helicopter:** choose *Estes Park, fire 137*, go to Two outcomes, press play. The clock slows while the helicopter flies people out of an area whose road is closed. Average 300 instead of 655. Here every plan the model wrote failed the validator.

**Avoid:** closing West Elkhorn Avenue. The detour is drawn dashed over a ridge, because the simulator has a link there and we found no mapped street. Almora fire 149: in that one replay the council's plan loses 106 more, although it is better on average. Other Almora fires work, but the satellite image is soft up close and there is no helicopter.

**If the 3D page fails:** open Dashboard, Simulation. The 2D map is still there and works as before. Do not show both on fire 9: the 2D page replays one fire, the 3D page averages many, so their numbers differ.

## The dashboard (3 minutes)

**Overview (30 s).** "Four headline numbers against bars we fixed before seeing results. Two meet or nearly meet them, two don't, and we show both."

**Simulation (60 s, only with the GPU box).** Pick *estes park #115* or *almora #143* and press **Generate with live model**. The validator checks each answer. If none pass, it fails closed to alert-only.

**Validator (60 s).** "Why trust the checker?" Scroll to the audit card: 3,482 injected faults, all caught; a second, separately written checker agrees on 3,000 random plans; the simulator independently agrees on shelter overflow. Use **Try your own plan**: change a shelter id to one that does not exist and press Check.

**Incoming (30 s).** Send "maybe a fire near <zone>, looks like it's spreading". It becomes a structured claim, hedged, and is *held* for a second source rather than acted on.

**Evaluation (30 s).** The head-to-head table. Be straight about it (see below).

## Which runs to use for live generation (measured on the pre-warm generations, hardest tiers first)

Pick these for the success path:

| run | world | tier | result | time |
|---|---|---|---|---|
| plan-test-92 | grid_town | serious | sample 1 | 75.0 s |
| plan-test-96 | grid_town | severe | greedy | 21.1 s |
| plan-test-77 | grid_town | severe | greedy | 40.4 s |
| plan-test-115 | real:estes_park_us | serious | greedy | 9.6 s |
| plan-test-9 | real:estes_park_us | serious | greedy (valid, but alert-only: moves no one) | 4.0 s |
| plan-test-143 | real:almora_in | serious | greedy | 9.5 s |
| plan-test-14 | real:almora_in | severe | sample 3 | 63.8 s |
| plan-ood-99 | wui_sprawl | serious | sample 2 | 29.8 s |

These fail all four tries and fall back to alert-only (use one to show the safety net, not as the headline):

| run | world | tier | result | time |
|---|---|---|---|---|
| plan-test-137 | real:estes_park_us | serious | fail-closed | 62.1 s |
| plan-test-109 | valley | serious | fail-closed | 60.3 s |
| plan-test-74 | valley | severe | fail-closed | 91.8 s |
| plan-test-79 | valley | severe | fail-closed | 159.0 s |
| plan-test-139 | real:almora_in | serious | fail-closed | 63.3 s |
| plan-ood-92 | wui_sprawl | serious | fail-closed | 122.0 s |
| plan-ood-115 | wui_sprawl | serious | fail-closed | 106.5 s |

So 8 of 15 of these deliberately hard picks (serious and severe tiers first) produced a valid plan within four tries. The failures cluster in the valley and wui_sprawl worlds. Say so if asked: it is consistent with 80% overall being an average over easier and harder worlds. Times are with an idle GPU except where the pre-warm shared it.

## Numbers you can quote (all in the scorecards)

| Claim | Number |
|---|---|
| Plans valid, first try | 55% (bar 95%) |
| Plans valid with up to 4 tries | 80% |
| Keep/revise decisions right | 84% (bar 80%) |
| Invented zone, road or shelter ids | 0% |
| Validator: injected faults caught | 3,482 of 3,482 |
| Across changing moments, tracking vs never adapting | 0.29 vs 0.17 |
| Tool-choice F1 | 0.40 (bar 0.80, a miss) |

The council, on the 19 worlds where we have a real answer from the model (total simulated lives lost, 12 runs each):

| Simulator | Model alone | Council | Change |
|---|---|---|---|
| A (used to choose) | 28,708 | 16,148 | -44% |
| B (used to choose) | 42,833 | 25,489 | -40% |
| C (never used to choose) | 69,262 | 42,509 | -39% |

Plans that move no one: 11 of 19 for the model, 1 of 19 for the council. Quote C if challenged: the council never sees it. (Measured before one last rule was added: the council now keeps the model's plan unless another saves at least 1% more.)

## Hard questions, honest answers

- **"So is it the AI or the search that decides?"** The simulator decides. The model proposes first, the others challenge, and the screen names the author. In the main demo the search wins. The model is one voice, not the judge.
- **"Is this hard-coded for the demo?"** No. Close any road and it recomputes in front of you. Nothing is stored except the model's own answer and the map pictures.
- **"The simulator picks the plan and then marks it. Isn't that circular?"** Partly, so we keep a third simulator, C, out of the choice. The gain there is 39%. It is still a simulator, not a real fire.
- **"Why move seven areas the fire never reaches?"** As a precaution: the fires vary, and in some of them it does. The screen says how many leave as a precaution. A real planner would weigh the cost of moving them.
- **"Only 178 people are in the fire's path. How can 247 die?"** The path is one forecast. The averages run many fires with different wind and speed, and some of them reach more of the town.
- **"How accurate is the traffic?"** Each road has an hourly limit from its type on the map, reduced by everyday traffic and by half if congested. If more people arrive than fit, they queue. It moves in 5-minute steps at a fixed driving speed. It does not model junctions, single drivers or crashes.
- **"What did you assume about the helicopter?"** 10 seats, 180 km/h, 15 minutes to start, no flying above 20 m/s wind. Our assumptions, not a real operator's figures.

- **"Is it better than GPT or Claude?"** Split. On the same 80 prompts, Claude Opus (given the schema) writes more valid plans (95%) and scores higher on average. Our tuned model is better at knowing when *not* to change a plan (84% vs 56%) and rarely lands worse than doing nothing (0 to 3% vs 30%). It also runs on our own GPU, is open, and the verifier works around any model, including Opus. We do not claim it beats frontier models overall.
- **"How accurate are the plans?"** Not yet good enough to trust unattended: 80% valid with retries against a 95% bar, and the average score is still below the best simple baseline on the held-out simulator. That is exactly why the validator and the human are in the loop.
- **"Is it validated on real fires?"** No. It is simulator-verified, not field-validated. Two of the towns use real geometry and weather (Estes Park, Almora) but the simulator is not calibrated to real incidents. An emergency planner should review the rules.
- **"Did you try to improve it?"** Yes: constrained decoding (fixed parsing, not validity), validate-and-retry (55% to 80%), and preference training on 800 pairs (no improvement). The next lever is more on-policy preference data or RL with the validator and simulator as the reward.
- **"What if the model or the connection dies?"** Live generation replays the last real answer for that world and labels it as cached; if nothing is cached it says so. The model never executes anything.
- **"What does the AI actually add?"** Speed and breadth: it proposes a plan in seconds and can adapt to changes, while the deterministic checks keep it honest.

## Known rough edges (so nothing surprises you)

- A first live generation can take 5 to 95 s; retries are the slow part.
- The 2D dashboard map is schematic. On the 3D map the terrain, streets and building positions are real, but the fire's shape between areas and the exact streets a convoy takes are estimates. Press **What is real here**.
- On the 3D map a new route can share part of a street with a road you closed, because one simulator road can stand for several streets.
- Large synthetic worlds take 15 to 40 s in the council. The 3D page only offers the two real towns.
- Only plan generation is live. Replans and tool calls replay stored answers.
- If something looks stuck, the activity feed in the side panel (toggle top right) shows what the system is doing.

## Stopping afterwards

GPU box: `tmux kill-session -t serve` (frees about 17 GB of GPU memory). Laptop: close the hidden `ssh` and `python` processes or just reboot the API with `scripts/demo.ps1`.
