"""Live model: the dashboard asks the fine-tuned model for a plan, for real.

The model runs on the GPU box (finetune_kit/serve_model.py) and is reached through an SSH tunnel; set
PIVOT_MODEL_URL (e.g. http://127.0.0.1:8765) before starting the API. Nothing here trusts the model:
every answer is parsed, then checked by the same validator the scorecards use, and anything that fails is
retried (sampling) and finally replaced by the safe fallback (alert only), exactly like the evaluation.
"""

import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from pivot.baselines import _eta, alert_only
from pivot.scenarios.provider import get_scenario
from pivot.schemas.strategy import PlanProposal, proposal_json_schema
from pivot.validation import validate_proposal
from pivot.view import build_messages

router = APIRouter()

# Every finished live generation is kept on disk. If the GPU box or the tunnel is down later (say, mid-demo), the same
# request replays the last real answer, clearly marked as cached, instead of failing.
CACHE_FILE = Path(__file__).resolve().parents[3] / "out" / "live_cache.json"
_cache_lock = threading.Lock()


def _cache_key(req: "GenReq") -> str:
    return f"{req.family}|{req.seed}|{req.attempts}|{int(req.constrained)}"


def _cache_get(key: str) -> dict[str, Any] | None:
    with _cache_lock:
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8")).get(key)
        except (OSError, ValueError):
            return None


def _cache_put(key: str, value: dict[str, Any]) -> None:
    with _cache_lock:
        try:
            data = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}
        except (OSError, ValueError):
            data = {}
        data[key] = {**value, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(data), encoding="utf-8")


def model_url() -> str:
    return os.environ.get("PIVOT_MODEL_URL", "").rstrip("/")


def _call(path: str, payload: dict[str, Any] | None = None, timeout: float = 900) -> dict[str, Any]:
    url = model_url()
    if not url:
        raise HTTPException(503, "No model server configured. Open the tunnel (scripts/connect_model.ps1) and start the API with PIVOT_MODEL_URL=http://127.0.0.1:8765")
    req = urllib.request.Request(url + path, data=None if payload is None else json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise HTTPException(502, f"Model server error: {e.read().decode()[:300]}") from e
    except urllib.error.URLError as e:
        raise HTTPException(502, f"Model server unreachable ({e.reason}). Is the tunnel open?") from e
    except TimeoutError as e:
        raise HTTPException(504, "Model server timed out") from e


@router.get("/api/model/status")
def model_status() -> dict[str, Any]:
    if not model_url():
        return {"configured": False, "ok": False}
    try:
        return {"configured": True, "ok": True, **_call("/health", timeout=4)}
    except HTTPException as e:
        return {"configured": True, "ok": False, "error": str(e.detail)}


class GenReq(BaseModel):
    family: str
    seed: int
    attempts: int = Field(4, ge=1, le=8, description="total tries: one greedy answer, then sampled retries")
    constrained: bool = False


def _check(text: str, world) -> tuple[PlanProposal | None, dict[str, Any]]:
    try:
        plan = PlanProposal.model_validate_json(text)
    except Exception as e:  # noqa: BLE001
        return None, {"parsed": False, "ok": False, "codes": ["unparseable"], "detail": str(e)[:160]}
    rep = validate_proposal(plan, world)
    return plan, {"parsed": True, "ok": rep.ok, "codes": sorted({i.code.value for i in rep.errors()})}


@router.post("/api/generate")
def generate(req: GenReq) -> dict[str, Any]:
    key = _cache_key(req)
    try:
        out = _generate_live(req)
    except HTTPException as e:
        cached = _cache_get(key)
        if cached is not None:
            return {**cached, "cached": True, "cache_reason": str(e.detail)[:160]}
        raise
    _cache_put(key, out)
    return {**out, "cached": False}


def _generate_live(req: GenReq) -> dict[str, Any]:
    sc = get_scenario(req.family, req.seed)
    w, p = sc.world, sc.params
    msgs = build_messages(w, _eta(w, p))
    schema = json.dumps(proposal_json_schema(w), separators=(",", ":"))
    t0 = time.time()
    tries: list[dict[str, Any]] = []
    chosen: PlanProposal | None = None
    source = "fail-closed"
    model = None

    r = _call("/generate", {"messages": msgs, "n": 1, "temperature": 0.0, "constrained": req.constrained, "schema_json": schema})
    model = r.get("model")
    plan, meta = _check(r["completions"][0], w)
    tries.append({"kind": "greedy", "seconds": r["seconds"], "tokens": r["new_tokens"][0], **meta})
    if meta["ok"]:
        chosen, source = plan, "greedy"
    elif req.attempts > 1:
        r2 = _call("/generate", {"messages": msgs, "n": req.attempts - 1, "temperature": 0.7, "top_p": 0.95})
        for k, text in enumerate(r2["completions"], 1):
            plan, meta = _check(text, w)
            tries.append({"kind": f"sample {k}", "seconds": None, "tokens": r2["new_tokens"][k - 1], **meta})
            if meta["ok"] and chosen is None:
                chosen, source = plan, f"sample {k}"
        tries[-1]["note"] = f"samples were generated together in {r2['seconds']}s"

    fallback = chosen is None
    final = chosen if chosen is not None else alert_only(w, p)
    return {
        "valid": chosen is not None,
        "source": source,
        "fallback": fallback,
        "plan": final.model_dump(mode="json") if final is not None else None,
        "attempts": tries,
        "model": model,
        "seconds": round(time.time() - t0, 1),
    }
