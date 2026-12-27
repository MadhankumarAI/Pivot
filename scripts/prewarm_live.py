"""Run real live generations for a spread of held-out worlds so the demo has a cache to fall back on.

    python scripts/prewarm_live.py [--per-family 3] [--api http://127.0.0.1:8000]

Each call goes to the live model (greedy + validated retries) and is stored by the API in out/live_cache.json.
"""
import argparse
import json
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--per-family", type=int, default=3)
ap.add_argument("--api", default="http://127.0.0.1:8000")
a = ap.parse_args()

rows = [json.loads(x) for x in (Path(__file__).resolve().parents[1] / "finetune_kit" / "data" / "eval_quick.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
by: dict[str, list[dict]] = defaultdict(list)
for r in rows:
    if r["task"] == "plan":
        by[r["family"]].append(r)
order = {"serious": 0, "severe": 1, "moderate": 2, "trivial": 3}
picks = []
for fam, rs in by.items():
    rs.sort(key=lambda r: order.get(r.get("tier"), 9))
    picks += rs[: a.per_family]

ok = 0
for i, r in enumerate(picks, 1):
    t0 = time.time()
    req = urllib.request.Request(a.api + "/api/generate", data=json.dumps({"family": r["family"], "seed": r["seed"], "attempts": 4}).encode(), headers={"Content-Type": "application/json"})
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=900).read())
        ok += 1
        print(f"[{i}/{len(picks)}] {r['id']:16s} {r['family']:20s} {str(r.get('tier')):9s} valid={d['valid']} src={d['source']} {d['seconds']}s (wall {time.time() - t0:.0f}s)", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[{i}/{len(picks)}] {r['id']} FAILED: {e}", flush=True)
print(f"done: {ok}/{len(picks)} cached")
