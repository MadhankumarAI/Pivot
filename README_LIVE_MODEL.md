# Running the fine-tuned model "for real"

The dashboard can ask the fine-tuned model for a plan on any held-out world. The model runs on the GPU box; your
laptop (GTX 1650 4 GB, 7 GB RAM) is too small for an 8B model at a usable speed, so it connects through an SSH tunnel.

```
laptop: dashboard (5173) -> API (8000) --tunnel--> GPU box: serve_model.py (127.0.0.1:8765) -> Qwen3-8B + LoRA (merged, bf16)
```

## 1. Start the model server on the GPU box (once)

```bash
ssh <user>@<gpu-host>      # the same value goes in scripts/.gpu_host (not committed) or $env:PIVOT_GPU_HOST
cd ~/pivot_train && . .venv/bin/activate
tmux new -s serve
PYTHONPATH=shim python serve_model.py --model outputs/merged --port 8765     # ~15 s to load, ~17 GB of GPU memory
```
Stop it with `tmux kill-session -t serve` when you are done (it keeps the GPU memory otherwise).

## 2. Open the tunnel on your laptop (keep it running)

```powershell
./scripts/connect_model.ps1        # or: bash scripts/connect_model.sh
```

## 3. Start the API with the model address, then the web app

```powershell
$env:PYTHONPATH = "src"; $env:PIVOT_MODEL_URL = "http://127.0.0.1:8765"
python -m pivot.api.server          # http://127.0.0.1:8000
cd web; npm run dev                 # http://127.0.0.1:5173
```
Dashboard > Simulation > **Generate with live model**. The top bar shows a `model` light (green = reachable).

## What happens when you click it

1. The world is rendered into the same prompt the model was trained on, with the world's own JSON schema.
2. Greedy answer first. The validator checks it. If it passes, that is the plan.
3. If not, up to 3 sampled answers (T=0.7) are generated together; the first that passes the validator wins.
4. If none pass, the plan fails closed to **alert only** and the dashboard says so. Every attempt and its error codes are listed.
5. The chosen plan goes through the normal validator and simulator views.

## Honest caveats

- The earlier scorecards were measured with a 4-bit base + adapter; the server uses the merged model in bf16. Same weights,
  different precision, so live validity is expected to be similar but has not been re-scored through this path yet.
  Measured so far with 4 tries (greedy + 3 samples): 80% of quick-set plans valid (the 95% bar is not met).
- Latency is 4 to 95 s per request on the A100 (plain transformers, no vLLM); a failed run with all retries is the slow case.
- Only plan generation is live. Replans and tool calls still replay stored answers.
- To run locally on the laptop you would need a smaller model (e.g. a Qwen3-4B fine-tune at 4-bit is about 2.5 GB), which would have to be trained and re-evaluated.
