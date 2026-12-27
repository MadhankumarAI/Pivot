# Pivot: demo script (about 6 minutes)

**The one-line pitch:** an AI drafts evacuation plans, plain code rejects anything that cannot run, a fire simulator tests the rest, and a person decides. Nothing is trusted until it is checked.

## Before you start (2 minutes, do this first)

1. GPU box: the model server should still be running (`tmux ls` on the box shows `serve`). If not:
   `cd ~/pivot_train && . .venv/bin/activate && tmux new -s serve` then
   `PYTHONPATH=shim python serve_model.py --model outputs/merged --port 8765`
2. Laptop: `powershell -ExecutionPolicy Bypass -File scripts/demo.ps1`. It builds, opens the tunnel, starts the API and opens the browser. Look for "model server reachable".
3. Dashboard top bar: `api`, `validator`, `simulator`, `model` should all be green. If `model` is not green the demo still works: live generation replays the last real answer and says so on screen.
4. Browser at 100% zoom, full screen, sound off. Open http://127.0.0.1:8000/.

## The flow

**1. Landing page (60 s).** Scroll slowly. Say: "this page is the simulation. The map behind it burns as you scroll, and the clock in the top bar is simulation time." Pause at **Proof**: "these are our measured results, including the misses. We say what failed." End on the halo: "Open the dashboard".

**2. Overview (30 s).** "Four headline numbers against bars we fixed before seeing results. Two meet or nearly meet them, two don't, and we show both."

**3. Simulation, the live part (2 min).**
- Run: pick one from the success table below: *estes park #9* (4 s), *estes park #115* (10 s) or *almora #143* (10 s) for a quick one, *grid town #96* (21 s) for a bigger one. Press **Generate with live model**.
- Narrate while it works: "the model on our own GPU writes the plan as JSON. Then the validator checks it. If it fails, the model gets more attempts. If none pass, we fail closed to alert-only."
- When it finishes the simulation plays by itself (Space pauses). Point at: the amber fire front and the hourly isochrones (from the simulator's arrival times), green convoys on the planned routes, shelter gauges filling, the wind arrow, the scale bar.
- **Show a failure on purpose:** pick *valley, severe, #74*. It fails all four tries and falls back to alert-only. "This is the point. The system refuses to show a bad plan as good."
- Open "attempts" to show each try and its error codes.

**4. Validator (60 s).** "Why trust the checker?" Scroll to the audit card: 3,482 injected faults, all caught; a second, separately written checker agrees on 3,000 random plans; the simulator independently agrees on shelter overflow. Use **Try your own plan**: change a shelter id to one that does not exist and press Check.

**5. Incoming (30 s).** Send "maybe a fire near <zone>, looks like it's spreading". It becomes a structured claim, hedged, and is *held* for a second source rather than acted on.

**6. Evaluation (30 s).** The head-to-head table. Be straight about it (see below).

## Which runs to use (measured on the pre-warm generations, hardest tiers first)

Pick these for the success path:

| run | world | tier | result | time |
|---|---|---|---|---|
| plan-test-92 | grid_town | serious | sample 1 | 75.0 s |
| plan-test-96 | grid_town | severe | greedy | 21.1 s |
| plan-test-77 | grid_town | severe | greedy | 40.4 s |
| plan-test-115 | real:estes_park_us | serious | greedy | 9.6 s |
| plan-test-9 | real:estes_park_us | serious | greedy | 4.0 s |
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

## Hard questions, honest answers

- **"Is it better than GPT or Claude?"** Split. On the same 80 prompts, Claude Opus (given the schema) writes more valid plans (95%) and scores higher on average. Our tuned model is better at knowing when *not* to change a plan (84% vs 56%) and rarely lands worse than doing nothing (0 to 3% vs 30%). It also runs on our own GPU, is open, and the verifier works around any model, including Opus. We do not claim it beats frontier models overall.
- **"How accurate are the plans?"** Not yet good enough to trust unattended: 80% valid with retries against a 95% bar, and the average score is still below the best simple baseline on the held-out simulator. That is exactly why the validator and the human are in the loop.
- **"Is it validated on real fires?"** No. It is simulator-verified, not field-validated. Two of the towns use real geometry and weather (Estes Park, Almora) but the simulator is not calibrated to real incidents. An emergency planner should review the rules.
- **"Did you try to improve it?"** Yes: constrained decoding (fixed parsing, not validity), validate-and-retry (55% to 80%), and preference training on 800 pairs (no improvement). The next lever is more on-policy preference data or RL with the validator and simulator as the reward.
- **"What if the model or the connection dies?"** Live generation replays the last real answer for that world and labels it as cached; if nothing is cached it says so. The model never executes anything.
- **"What does the AI actually add?"** Speed and breadth: it proposes a plan in seconds and can adapt to changes, while the deterministic checks keep it honest.

## Known rough edges (so nothing surprises you)

- A first live generation can take 5 to 95 s; retries are the slow part.
- The map is schematic: zone centres and road links, no terrain or road shapes. The burning area is interpolated between zone arrival times.
- Only plan generation is live. Replans and tool calls replay stored answers.
- If something looks stuck, the activity feed in the side panel (toggle top right) shows what the system is doing.

## Stopping afterwards

GPU box: `tmux kill-session -t serve` (frees about 17 GB of GPU memory). Laptop: close the hidden `ssh` and `python` processes or just reboot the API with `scripts/demo.ps1`.
