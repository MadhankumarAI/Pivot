"""Generate model outputs for the held-out eval prompts, then score them with pivot.eval.score.

    python train/generate.py --rows data/mix_v1/eval_test.jsonl --model Qwen/Qwen3-8B \
        --adapter out/sft/adapter --out out/test_completions.jsonl
    python -m pivot.eval.score --rows data/mix_v1/eval_test.jsonl --completions out/test_completions.jsonl

Backends:
  hf    plain transformers generate (4-bit base + adapter). Simple; output is NOT schema-constrained.
  vllm  fast, with JSON-schema-constrained decoding (the per-world decode schema in each row) for plan/
        replan/hedge/scenario. Serve a merged model, or load the adapter with LoRA support.
Report both the unconstrained validity rate (how well the model learned the format) and the
constrained one (what production would see).

Prompts use enable_thinking=False so generation starts where training loss started.
"""

import argparse
import json
from pathlib import Path

from data import load_jsonl


def hf_generate(a, rows):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(a.model)
    quant = None if a.no_4bit else BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=quant, torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    if a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    for r in rows:
        tools = json.loads(r["tools_json"]) if r.get("tools_json") else None
        ids = tok.apply_chat_template(r["prompt"], tools=tools, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        yield r["id"], tok.decode(out[0, ids["input_ids"].shape[1] :], skip_special_tokens=False).replace("<|im_end|>", "").strip()


def vllm_generate(a, rows):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(a.model)
    llm = LLM(model=a.model, enable_lora=bool(a.adapter), max_model_len=6144, gpu_memory_utilization=0.9, quantization="bitsandbytes" if not a.no_4bit else None)
    lora = None
    if a.adapter:
        from vllm.lora.request import LoRARequest

        lora = LoRARequest("pivot", 1, a.adapter)
    for r in rows:
        tools = json.loads(r["tools_json"]) if r.get("tools_json") else None
        prompt = tok.apply_chat_template(r["prompt"], tools=tools, add_generation_prompt=True, enable_thinking=False, tokenize=False)
        sp = SamplingParams(temperature=0.0, max_tokens=a.max_new)
        if r.get("schema_json") and r["task"] != "tools":
            schema = json.loads(r["schema_json"])
            try:  # parameter name differs across vLLM releases
                from vllm.sampling_params import StructuredOutputsParams

                sp.structured_outputs = StructuredOutputsParams(json=schema)
            except Exception:  # noqa: BLE001
                from vllm.sampling_params import GuidedDecodingParams

                sp.guided_decoding = GuidedDecodingParams(json=schema)
        res = llm.generate([prompt], sp, lora_request=lora)
        yield r["id"], res[0].outputs[0].text.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--max-new", type=int, default=1536)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-4bit", action="store_true")
    a = ap.parse_args()
    rows = load_jsonl(a.rows)
    if a.limit:
        rows = rows[: a.limit]
    gen = hf_generate if a.backend == "hf" else vllm_generate
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for rid, text in gen(a, rows):
            f.write(json.dumps({"id": rid, "completion": text}) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
