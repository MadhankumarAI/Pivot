"""Moment sweep: does the model keep a plan that fits the world as the world keeps changing?

An episode is one world followed through K successive changes (road blocked, shelter full, wind shift, ...).
The change sequence is fixed in advance from the reference plan, so every model sees the same moments. The model
runs closed-loop: the plan it ends up with after moment t is the plan in force at moment t+1.

    python -m pivot.eval.episodes make  --out out/eval/episodes/specs.jsonl --n 24 --steps 3
    python -m pivot.eval.episodes run   --specs ... --out ... --adapter ~/pivot_train/out/sft/adapter   (GPU)
    python -m pivot.eval.episodes score --specs ... --records ... --out out/eval/episodes/tuned

At each moment the plan in force is scored in the simulator against: keeping the first plan forever (stale),
alert only, and the best plan the search can find for that exact moment (oracle). Tracking ratio =
(model - alert) / (oracle - alert): 1.0 means the model's plan was as good as the best known for that moment.
An answer that fails validation fails closed: keep the old plan if it is still valid, else alert only.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
from pydantic import ValidationError

from pivot.baselines import _eta, alert_only
from pivot.eval.scorecard import GAP_MIN, KEEP_MARGIN, VARS, _ratio_ci, ev, mean_ci
from pivot.rl.reward import _PAYLOADS, _json
from pivot.scenarios.provider import get_scenario
from pivot.schemas.strategy import PlanProposal, ReplanResponse
from pivot.tasks.common import SYSTEMS, rank_candidates
from pivot.tasks.perturb import apply_all, render_changes, sample_payloads
from pivot.validation import validate_proposal
from pivot.view import render_plan, render_world

FAMILIES = ["grid_town", "valley", "wui_sprawl", "real:estes_park_us", "real:almora_in"]  # both towns are held out of training
EP_SEED = 777_000


def _fail_closed(resp, prev: PlanProposal, w, params) -> tuple[PlanProposal, str]:
    """The plan in force after an answer. Invalid answers never reach the field."""
    if resp is not None:
        plan = resp.plan if resp.decision == "revise" else prev
        if validate_proposal(plan, w).ok:
            return plan, resp.decision
    if validate_proposal(prev, w).ok:
        return prev, "fallback_keep"
    return alert_only(w, params), "fallback_alert"


def parse_response(text: str) -> ReplanResponse | None:
    try:
        return ReplanResponse.model_validate(_json(text))
    except (ValidationError, ValueError, TypeError):
        return None


def prompt_for(w_prev, w_now, changes, plan: PlanProposal, params) -> list[dict[str, str]]:
    user = "\n".join([render_world(w_prev, _eta(w_prev, params)), "PLAN IN FORCE", render_plan(plan), render_changes(w_prev, w_now, changes, params)])
    return [{"role": "system", "content": SYSTEMS["replan"]}, {"role": "user", "content": user}]


def worlds_for(spec: dict[str, Any]):
    sc = get_scenario(spec["family"], spec["seed"])
    worlds, steps = [sc.world], []
    for step in spec["steps"]:
        payloads = [_PAYLOADS[x["kind"]].model_validate(x) for x in step]
        w, ch = apply_all(worlds[-1], payloads)
        worlds.append(w)
        steps.append(ch)
    return sc, worlds, steps


def make_specs(n: int, n_steps: int, families: list[str] = FAMILIES) -> list[dict[str, Any]]:
    specs = []
    i = 0
    while len(specs) < n and i < n * 6:
        fam = families[i % len(families)]
        seed = EP_SEED + i
        i += 1
        try:
            sc = get_scenario(fam, seed)
            ranked = rank_candidates(sc.world, sc.params, seed)
        except Exception as e:  # noqa: BLE001
            print(f"  skip {fam}/{seed}: {type(e).__name__}", flush=True)
            continue
        if not ranked:
            continue
        plan0 = ranked[0]["plan"]
        rng = np.random.default_rng([seed, 5])
        w, steps = sc.world, []
        for _ in range(n_steps):
            for _try in range(5):
                payloads = sample_payloads(w, plan0, rng)
                w2, ch = apply_all(w, payloads)
                if ch:
                    break
            else:
                break
            steps.append([p.model_dump(mode="json") for p in payloads])
            w = w2
        if len(steps) == n_steps:
            specs.append({"episode_id": f"ep-{len(specs):03d}", "family": fam, "seed": seed, "initial_plan": plan0.model_dump(mode="json"), "steps": steps})
            print(f"  made {specs[-1]['episode_id']} {fam}", flush=True)
    return specs


def run_episode(spec: dict[str, Any], model_fn: Callable[[list[dict[str, str]]], str]) -> dict[str, Any]:
    sc, worlds, steps = worlds_for(spec)
    plan = PlanProposal.model_validate(spec["initial_plan"])
    recs = []
    for t, ch in enumerate(steps, 1):
        msgs = prompt_for(worlds[t - 1], worlds[t], ch, plan, sc.params)
        text = model_fn(msgs)
        resp = parse_response(text)
        plan, how = _fail_closed(resp, plan, worlds[t], sc.params)
        recs.append({"t": t, "completion": text, "outcome": how, "parsed": resp is not None, "plan": plan.model_dump(mode="json")})
    return {"episode_id": spec["episode_id"], "steps": recs}


def score_episode(spec: dict[str, Any], rec: dict[str, Any]) -> list[dict[str, Any]]:
    sc, worlds, _ = worlds_for(spec)
    p = sc.params
    plan0 = PlanProposal.model_validate(spec["initial_plan"])
    out = []
    prev_plan = plan0
    for r in rec["steps"]:
        t, w = r["t"], worlds[r["t"]]
        cur = PlanProposal.model_validate(r["plan"])
        stale_ok = validate_proposal(prev_plan, w).ok
        ranked = rank_candidates(w, p, spec["seed"] + 100 * t, extras=(prev_plan,))
        alert = alert_only(w, p)
        if not ranked or alert is None:
            prev_plan = cur
            continue
        best = ranked[0]
        pr = next((c for c in ranked if c["plan"] == prev_plan), None)
        oracle_keep = bool(stale_ok and pr is not None and pr["robust"] >= best["robust"] - KEEP_MARGIN)
        first_ok = validate_proposal(plan0, w).ok
        fresh = 900_000 + spec["seed"] % 1000 + t
        row: dict[str, Any] = {"episode": spec["episode_id"], "family": spec["family"], "t": t, "outcome": r["outcome"], "parsed": r["parsed"], "oracle_decision": "keep" if oracle_keep else "revise",
                               "model_changed": cur != prev_plan, "in_force_valid": validate_proposal(cur, w).ok, "first_plan_valid": first_ok}
        for v in VARS:
            al, orc = ev(w, alert, p, v, fresh), ev(w, best["plan"], p, v, fresh)
            row[v.value] = {"alert": al, "oracle": orc, "model": ev(w, cur, p, v, fresh),
                            "first_plan": ev(w, plan0, p, v, fresh) if first_ok else al, "prev_plan": ev(w, prev_plan, p, v, fresh) if stale_ok else al}
        out.append(row)
        prev_plan = cur
    return out


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    card: dict[str, Any] = {"n_moments": n, "n_episodes": len({r["episode"] for r in rows})}
    card["parsed_rate"] = round(float(np.mean([r["parsed"] for r in rows])), 4)
    card["in_force_valid_rate"] = round(float(np.mean([r["in_force_valid"] for r in rows])), 4)
    card["first_plan_still_valid_rate"] = round(float(np.mean([r["first_plan_valid"] for r in rows])), 3)
    card["outcomes"] = {k: sum(1 for r in rows if r["outcome"] == k) for k in sorted({r["outcome"] for r in rows})}
    model_keeps = [not r["model_changed"] for r in rows]
    card["decision_accuracy"] = round(float(np.mean([(("keep" if k else "revise") == r["oracle_decision"]) for k, r in zip(model_keeps, rows)])), 4)
    needs = [r for r in rows if r["oracle_decision"] == "revise"]
    fine = [r for r in rows if r["oracle_decision"] == "keep"]
    card["moments_needing_revision_share"] = round(len(needs) / n, 3)
    card["false_alarm_rate"] = round(float(np.mean([r["model_changed"] for r in fine])), 4) if fine else None
    card["missed_revision_rate"] = round(float(np.mean([not r["model_changed"] for r in needs])), 4) if needs else None
    for v in VARS:
        k = v.value
        gap = [r for r in rows if r[k]["oracle"] - r[k]["alert"] > GAP_MIN]
        card[k] = {
            "tracking_ratio": _ratio_ci([r[k]["model"] - r[k]["alert"] for r in gap], [r[k]["oracle"] - r[k]["alert"] for r in gap]),
            "stale_forever_ratio": _ratio_ci([r[k]["first_plan"] - r[k]["alert"] for r in gap], [r[k]["oracle"] - r[k]["alert"] for r in gap]),
            "gain_over_stale_forever": mean_ci([r[k]["model"] - r[k]["first_plan"] for r in rows]),
            "gain_over_stale_when_revision_needed": mean_ci([r[k]["model"] - r[k]["prev_plan"] for r in needs]),
            "worse_than_alert_share": round(float(np.mean([r[k]["model"] < r[k]["alert"] - 0.05 for r in rows])), 4),
        }
    card["by_moment"] = {}
    for t in sorted({r["t"] for r in rows}):
        rt = [r for r in rows if r["t"] == t]
        g = [r for r in rt if r["C"]["oracle"] - r["C"]["alert"] > GAP_MIN]
        card["by_moment"][t] = {"n": len(rt), "tracking_ratio_C": _ratio_ci([r["C"]["model"] - r["C"]["alert"] for r in g], [r["C"]["oracle"] - r["C"]["alert"] for r in g])["value"], "stale_forever_ratio_C": _ratio_ci([r["C"]["first_plan"] - r["C"]["alert"] for r in g], [r["C"]["oracle"] - r["C"]["alert"] for r in g])["value"]}
    return card


def render_markdown(card: dict[str, Any], title: str) -> str:
    L = [f"# Moment sweep: {title}", "", f"{card['n_episodes']} worlds, {card['n_moments']} successive moments. The model's own plan carries from one moment to the next (closed loop). Failed answers fail closed (keep the old plan if still valid, else alert only).", "",
         f"- answers that parse: {card['parsed_rate']:.0%}; plan in force valid on the changed world: **{card['in_force_valid_rate']:.0%}**; outcomes: {card['outcomes']}",
         f"- the first plan was still valid at {card['first_plan_still_valid_rate']:.0%} of moments; the simulator says a revision was warranted at {card['moments_needing_revision_share']:.0%}",
         f"- keep/revise matches the simulator's verdict: **{card['decision_accuracy']:.0%}**; false alarms (changed a plan that was fine): {card['false_alarm_rate']}; missed revisions: {card['missed_revision_rate']}", "",
         "Tracking ratio = (plan in force - alert only) / (best plan found for that moment - alert only). 1.0 means as good as the best known plan for that exact moment.", "",
         "| simulator | tracking ratio, model [CI] | tracking ratio, never adapt (first plan forever) [CI] | model minus never-adapt [CI] | worse than alert-only |", "|---|---|---|---|---|"]
    for k in ("A", "B", "C"):
        c = card[k]
        L.append(f"| {k}{' (held out)' if k == 'C' else ''} | {c['tracking_ratio']['value']} {c['tracking_ratio']['ci95']} | {c['stale_forever_ratio']['value']} {c['stale_forever_ratio']['ci95']} | {c['gain_over_stale_forever']['mean']} {c['gain_over_stale_forever']['ci95']} | {c['worse_than_alert_share']:.1%} |")
    L += ["", "By moment (simulator C): " + "; ".join(f"moment {t}: model {v['tracking_ratio_C']}, never-adapt {v['stale_forever_ratio_C']} (n={v['n']})" for t, v in card["by_moment"].items()),
          "", "If the model's tracking ratio stays high and clearly above never-adapt as moments accumulate, it is adapting to the world, not replaying one plan."]
    return "\n".join(L) + "\n"


def _load(path: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _hf_model_fn(model_name: str, adapter: str | None, max_new: int):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_name)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, quantization_config=q, device_map={"": 0}, attn_implementation="sdpa")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    def fn(msgs: list[dict[str, str]]) -> str:
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        return tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=False).replace("<|im_end|>", "").strip()

    return fn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "run", "score", "selftest"])
    ap.add_argument("--specs")
    ap.add_argument("--records")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter")
    ap.add_argument("--max-new", type=int, default=1536)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--title", default="")
    a = ap.parse_args()

    if a.cmd == "make":
        specs = make_specs(a.n, a.steps)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("\n".join(json.dumps(s) for s in specs) + "\n", encoding="utf-8")
        print(f"wrote {len(specs)} episodes to {a.out}")
    elif a.cmd == "run":
        specs = _load(a.specs)[: a.limit or None]
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        done = {r["episode_id"] for r in _load(str(out))} if out.exists() else set()
        fn = _hf_model_fn(a.model, a.adapter, a.max_new)
        t0 = time.time()
        with open(out, "a", encoding="utf-8") as f:
            for i, s in enumerate(specs, 1):
                if s["episode_id"] in done:
                    continue
                rec = run_episode(s, fn)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"[{time.strftime('%H:%M:%S')}] {s['episode_id']} ({i}/{len(specs)}) outcomes {[r['outcome'] for r in rec['steps']]} | {(time.time() - t0) / 60:.1f} min elapsed", flush=True)
    elif a.cmd == "score":
        specs = {s["episode_id"]: s for s in _load(a.specs)}
        rows: list[dict[str, Any]] = []
        for rec in _load(a.records):
            rows += score_episode(specs[rec["episode_id"]], rec)
        card = aggregate(rows)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "episodes.json").write_text(json.dumps(card, indent=2, default=str), encoding="utf-8")
        (out / "per_moment.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in rows), encoding="utf-8")
        md = render_markdown(card, a.title or Path(a.records).stem)
        (out / "EPISODES.md").write_text(md, encoding="utf-8")
        print(md)
    else:  # selftest: scripted answerers, no GPU
        specs = _load(a.specs)[: a.limit or 4]
        for name in ("never_adapt", "oracle"):
            recs = []
            for s in specs:
                sc, worlds, steps = worlds_for(s)

                def fn(msgs, _s=s, _name=name, _state={}):  # noqa: B006
                    return ""

                plan = PlanProposal.model_validate(s["initial_plan"])
                out_steps = []
                for t, ch in enumerate(steps, 1):
                    w = worlds[t]
                    if name == "never_adapt":
                        resp = ReplanResponse(reason="no change", decision="keep", plan=None)
                    else:
                        ranked = rank_candidates(w, sc.params, s["seed"] + 100 * t, extras=(plan,))
                        pr = next((c for c in ranked if c["plan"] == plan), None)
                        keep = validate_proposal(plan, w).ok and pr is not None and pr["robust"] >= ranked[0]["robust"] - KEEP_MARGIN
                        resp = ReplanResponse(reason="oracle", decision="keep" if keep else "revise", plan=None if keep else ranked[0]["plan"])
                    plan, how = _fail_closed(resp, plan, w, sc.params)
                    out_steps.append({"t": t, "completion": resp.model_dump_json(), "outcome": how, "parsed": True, "plan": plan.model_dump(mode="json")})
                recs.append({"episode_id": s["episode_id"], "steps": out_steps})
            rows = [r for s, rec in zip(specs, recs) for r in score_episode(s, rec)]
            print(f"\n===== {name} =====")
            print(render_markdown(aggregate(rows), name))


if __name__ == "__main__":
    main()
