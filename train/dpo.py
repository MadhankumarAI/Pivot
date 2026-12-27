"""Stage 2: DPO on simulator preference pairs (chosen = higher simulator score).

    accelerate launch --config_file train/accelerate_2gpu.yaml train/dpo.py \
        --data data/mix_v1 --model out/sft_merged --out out/dpo

Start from the MERGED SFT model; TRL then uses that model with adapters disabled as the reference
policy, which is what you want (reference = the SFT model, not the raw base).

TRL's DPO config names change between releases. If an argument below is rejected, run
`python train/check_env.py`, read the installed DPOConfig signature, and adjust: only `beta`,
`max_length` and the usual TrainingArguments are used.
"""

import argparse
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

from data import load_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True, help="merged SFT model directory")
    ap.add_argument("--out", default="out/dpo")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--no-4bit", action="store_true")
    a = ap.parse_args()

    rows = load_jsonl(Path(a.data) / "dpo_train.jsonl")
    ds = Dataset.from_list([{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows])
    print(f"[dpo] {len(ds)} pairs")

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    quant = None if a.no_4bit else BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=quant, torch_dtype=torch.bfloat16, device_map={"": local_rank}, attn_implementation="sdpa")

    cfg = DPOConfig(
        output_dir=a.out, beta=a.beta, learning_rate=a.lr, num_train_epochs=a.epochs, max_length=a.max_len,
        per_device_train_batch_size=1, gradient_accumulation_steps=a.grad_accum, bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10, save_steps=100, save_total_limit=2, report_to="none", remove_unused_columns=False,
    )
    peft_cfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_cfg)
    trainer.train()
    if trainer.is_world_process_zero():
        trainer.save_model(a.out + "/adapter")


if __name__ == "__main__":
    main()
