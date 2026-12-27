"""Merge a LoRA adapter into the base model on CPU (bf16) so the next stage can start from it.

    python train/merge.py --base Qwen/Qwen3-8B --adapter out/sft/adapter --out out/sft_merged

Needs about 20 GB of system RAM for an 8B model. A merged model is also what vLLM serves.
"""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16, device_map={"": "cpu"})
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
    print("merged ->", a.out)


if __name__ == "__main__":
    main()
