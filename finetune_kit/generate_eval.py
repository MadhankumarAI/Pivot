"""Generate the model's answers for the held-out evaluation prompts (so they can be scored in the simulator).

    python generate_eval.py --adapter outputs/sft/adapter --rows data/eval_test.jsonl --out outputs/test_completions.jsonl
    python generate_eval.py --adapter outputs/sft/adapter --rows data/eval_ood.jsonl  --out outputs/ood_completions.jsonl

Greedy decoding, one prompt at a time on GPU 0. Resumable: ids already in --out are skipped.
Output lines: {"id": ..., "completion": ...}. Copy the file to the dev machine and score it there
(README_HOW_TO_RUN.txt, section 7). Scoring needs the simulator, which is not part of this kit.
"""

import argparse
import json
import time
from pathlib import Path

from data_utils import load_jsonl


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter", default=None, help="LoRA adapter folder (omit to evaluate the untuned base model)")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=1536)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--legacy-think", action="store_true", help="old behaviour: force an empty <think> block on tool rows too (mismatches how the tool-call turn was trained)")
    ap.add_argument("--constrained", action="store_true", help="force output to match each row's schema_json (xgrammar); skipped for tool-call rows")
    a = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    say(f"loading tokenizer and model {a.model} (adapter: {a.adapter or 'none, base model'}) ...")
    tok = AutoTokenizer.from_pretrained(a.model)
    quant = None if a.no_4bit else BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    kw = dict(quantization_config=quant, device_map={"": 0}, attn_implementation="sdpa")
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, **kw)
    if a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter)
        say("adapter attached")
    model.eval()

    rows = load_jsonl(a.rows, a.limit)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()} if out.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    say(f"{len(rows)} prompts, {len(done)} already done, {len(todo)} to generate")
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            tools = json.loads(r["tools_json"]) if r.get("tools_json") else None
            # In training the first (tool-call) assistant turn has NO <think></think> block; only a final answer turn has one.
            # So for tool rows the prompt must end right after the assistant header and let the model choose: call a tool, or emit think+plan.
            think = {} if (r.get("task") == "tools" and not a.legacy_think) else {"enable_thinking": False}
            enc = tok.apply_chat_template(r["prompt"], tools=tools, add_generation_prompt=True, **think, return_tensors="pt", return_dict=True).to(model.device)
            extra = {}
            if a.constrained and r.get("schema_json") and r.get("task") != "tools":
                import xgrammar as xgr
                from xgrammar.contrib.hf import LogitsProcessor

                if "compiler" not in globals():
                    globals()["compiler"] = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok, vocab_size=model.config.vocab_size))
                extra["logits_processor"] = [LogitsProcessor(globals()["compiler"].compile_json_schema(r["schema_json"]))]
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id, **extra)
            text = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=False).replace("<|im_end|>", "").strip()
            f.write(json.dumps({"id": r["id"], "task": r.get("task"), "completion": text}) + "\n")
            f.flush()
            if i % 5 == 0 or i == len(todo):
                per = (time.time() - t0) / i
                say(f"{i}/{len(todo)} done | {per:.1f}s per prompt | ETA {(len(todo) - i) * per / 60:.1f} min | last task: {r.get('task')} | {len(text)} chars")
    say(f"finished. wrote {out}")


if __name__ == "__main__":
    main()
