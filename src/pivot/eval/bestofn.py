"""Propose, validate, retry: sample more answers for rows whose first (greedy) answer fails validation.

    python -m pivot.eval.bestofn --rows data/eval_quick.jsonl --first outputs/quick_tuned.jsonl \
        --adapter out/sft/adapter --out outputs/quick_tuned_bon.jsonl --n 8 --batch 4

For plan, hedge and replan rows whose greedy answer is not fully valid on that world, draw up to --n samples
(temperature 0.7) in batches and keep the first valid one. Rows with no valid sample keep the greedy answer and
are scored as failures (fail closed) by the scorecard. Output has the same shape as generate_eval.py's, plus
`attempts` (how many tries it took, 0 = greedy already valid) so the cost of retrying is reported honestly.
"""

import argparse
import json
import time
from pathlib import Path

from pivot.eval.scorecard import _parse, _plan_diag
from pivot.rl.reward import _PAYLOADS
from pivot.scenarios.provider import get_scenario
from pivot.schemas.strategy import PlanProposal, ReplanResponse
from pivot.tasks.perturb import apply_all


def is_valid(row: dict, text: str) -> bool:
    sc = get_scenario(row["family"], row["seed"])
    if row["task"] in ("plan", "hedge"):
        plan, _ = _parse(text, PlanProposal)
        return _plan_diag(plan, sc.world)[0]
    payloads = [_PAYLOADS[x["kind"]].model_validate(x) for x in json.loads(row["payloads_json"])]
    w1, _ = apply_all(sc.world, payloads)
    resp, _ = _parse(text, ReplanResponse)
    if resp is None:
        return False
    plan = resp.plan if resp.decision == "revise" else PlanProposal.model_validate_json(row["previous_plan"])
    return _plan_diag(plan, w1)[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--first", required=True, help="greedy completions to start from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-new", type=int, default=1536)
    a = ap.parse_args()

    rows = {r["id"]: r for r in (json.loads(x) for x in Path(a.rows).read_text(encoding="utf-8").splitlines() if x.strip())}
    first = {d["id"]: d for d in (json.loads(x) for x in Path(a.first).read_text(encoding="utf-8").splitlines() if x.strip())}
    todo = [i for i, d in first.items() if rows[i]["task"] in ("plan", "hedge", "replan") and not is_valid(rows[i], d["completion"])]
    print(f"{len(first)} greedy answers; {len(todo)} need retries", flush=True)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(a.model)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, quantization_config=q, device_map={"": 0}, attn_implementation="sdpa")
    if a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    torch.manual_seed(0)

    out = Path(a.out)
    done = {json.loads(x)["id"]: json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()} if out.exists() else {}
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for i in first:
            if i in done:
                continue
            rec = {"id": i, "task": first[i]["task"], "completion": first[i]["completion"], "attempts": 0, "solved": i not in todo}
            if i in todo:
                row = rows[i]
                enc = tok.apply_chat_template(row["prompt"], add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True).to(model.device)
                tries = 0
                while tries < a.n and not rec["solved"]:
                    with torch.no_grad():
                        gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=True, temperature=a.temp, top_p=0.95, num_return_sequences=a.batch, pad_token_id=tok.pad_token_id or tok.eos_token_id)
                    for g in gen:
                        tries += 1
                        text = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=False).replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                        if is_valid(row, text):
                            rec.update({"completion": text, "solved": True, "attempts": tries})
                            break
                if not rec["solved"]:
                    rec["attempts"] = tries
                print(f"[{time.strftime('%H:%M:%S')}] {i} solved={rec['solved']} attempts={rec['attempts']} | {(time.time() - t0) / 60:.1f} min", flush=True)
            f.write(json.dumps(rec) + "\n")
            f.flush()
    print("finished", flush=True)


if __name__ == "__main__":
    main()
