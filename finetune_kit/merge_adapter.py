"""Merge the trained LoRA adapter into the base model (on CPU, bf16) for serving or for a second training stage.

    python merge_adapter.py --adapter outputs/sft/adapter --out outputs/merged

Needs about 20 GB of free system RAM for an 8B model (no GPU used). The result is a normal Hugging Face model folder.
"""

import argparse
import time


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    say(f"loading {a.model} in bf16 on CPU (this takes a few minutes and ~16 GB RAM) ...")
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": "cpu"})
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map={"": "cpu"})
    say(f"attaching adapter {a.adapter} and merging ...")
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    say(f"saving merged model to {a.out} ...")
    model.save_pretrained(a.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.model).save_pretrained(a.out)
    say("done.")


if __name__ == "__main__":
    main()
