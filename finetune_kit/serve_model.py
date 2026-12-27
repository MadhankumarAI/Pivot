"""Serve the fine-tuned Pivot model over HTTP so the dashboard's API can call it for real.

    python serve_model.py --model outputs/merged --port 8765

Standard library HTTP server (no extra packages). It binds to 127.0.0.1 only: reach it from your laptop through an SSH
tunnel (see scripts/connect_model.sh), never expose it directly. One GPU, so requests are handled one at a time.

POST /generate  {"messages": [...], "n": 1, "temperature": 0.0, "top_p": 0.95, "max_new_tokens": 1536,
                 "schema_json": "<json schema string>", "constrained": false}
             -> {"completions": ["..."], "seconds": 12.3, "new_tokens": [812], "model": "..."}
GET  /health -> {"ok": true, "model": "...", "dtype": "bfloat16"}

The prompt is rendered exactly as in evaluation (Qwen3 chat template, thinking off), so numbers measured with
generate_eval.py describe this server too, apart from the weight precision (bf16 here, 4-bit NF4 in the earlier evals).
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="merged model folder, or a base model id when --adapter is given")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--max-new", type=int, default=1536)
    ap.add_argument("--4bit", dest="four_bit", action="store_true", help="load in 4-bit NF4 (same precision as the earlier evals)")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    say(f"loading {a.model} ({'4-bit' if a.four_bit else 'bf16'}) ...")
    tok = AutoTokenizer.from_pretrained(a.model)
    kw: dict = {"device_map": {"": 0}, "attn_implementation": "sdpa"}
    if a.four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, **kw)
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    say("model ready")

    compiler = {}
    lock = threading.Lock()
    info = {"ok": True, "model": a.model + (f" + {a.adapter}" if a.adapter else ""), "dtype": "nf4" if a.four_bit else "bfloat16"}

    def generate(req: dict) -> dict:
        msgs = req["messages"]
        n = max(1, min(8, int(req.get("n", 1))))
        temperature = float(req.get("temperature", 0.0))
        top_p = float(req.get("top_p", 0.95))
        max_new = min(int(req.get("max_new_tokens", a.max_new)), a.max_new)
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True).to(model.device)
        gen_kw: dict = {"max_new_tokens": max_new, "pad_token_id": tok.pad_token_id or tok.eos_token_id}
        if temperature > 0 or n > 1:
            gen_kw.update(do_sample=True, temperature=max(temperature, 0.05), top_p=top_p, num_return_sequences=n)
        else:
            gen_kw.update(do_sample=False)
        if req.get("constrained") and req.get("schema_json") and n == 1:
            import xgrammar as xgr
            from xgrammar.contrib.hf import LogitsProcessor

            if "c" not in compiler:
                compiler["c"] = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok, vocab_size=model.config.vocab_size))
            gen_kw["logits_processor"] = [LogitsProcessor(compiler["c"].compile_json_schema(req["schema_json"]))]
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**enc, **gen_kw)
        start = enc["input_ids"].shape[1]
        texts, lens = [], []
        for o in out:
            new = o[start:]
            lens.append(int((new != (tok.pad_token_id or tok.eos_token_id)).sum()))
            texts.append(tok.decode(new, skip_special_tokens=False).replace("<|im_end|>", "").replace("<|endoftext|>", "").strip())
        return {"completions": texts, "seconds": round(time.time() - t0, 2), "new_tokens": lens, "model": info["model"]}

    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict) -> None:
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):  # noqa: N802
            self._send(200, info) if self.path == "/health" else self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path != "/generate":
                return self._send(404, {"error": "not found"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                with lock:
                    res = generate(req)
                say(f"generate n={req.get('n', 1)} T={req.get('temperature', 0)} -> {res['seconds']}s, tokens {res['new_tokens']}")
                self._send(200, res)
            except Exception as e:  # noqa: BLE001
                say(f"error: {e!r}")
                self._send(500, {"error": str(e)[:500]})

        def log_message(self, *args):  # silence the default per-request log line
            pass

    say(f"listening on http://{a.host}:{a.port}")
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
