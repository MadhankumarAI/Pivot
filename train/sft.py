"""Stage 1: multi-task SFT with LoRA / QLoRA on 2 GPUs (data parallel, one process per GPU).

    accelerate launch --config_file train/accelerate_2gpu.yaml train/sft.py \
        --data data/mix_v1 --model Qwen/Qwen3-8B --out out/sft

Standard stack only: transformers Trainer + peft + bitsandbytes (QLoRA, 4-bit NF4). Loss is on
assistant tokens only (train/data.py). Each GPU holds its own copy of the 4-bit base (~6 GB for 8B)
plus LoRA and activations (gradient checkpointing), which fits 16 GB at 4096 tokens.

Not run on the build machine. The first thing to do on the GPU box is `python train/check_env.py`.
"""

import argparse
import os
import random
from functools import partial
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

from data import build_sft_dataset, collate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset dir from pivot.dataset.build_mix")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--out", default="out/sft")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--bs", type=int, default=1, help="per-device micro batch")
    ap.add_argument("--grad-accum", type=int, default=8, help="effective batch = bs * grad_accum * n_gpus")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--no-4bit", action="store_true", help="bf16 LoRA instead of QLoRA (only for models that fit, e.g. Qwen3-4B)")
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-train-rows", type=int, default=0, help="debug: use only the first N rows")
    a = ap.parse_args()

    random.seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    train = build_sft_dataset(Path(a.data) / "sft_train.jsonl", tok, a.max_len)
    dev = build_sft_dataset(Path(a.data) / "sft_dev.jsonl", tok, a.max_len)
    if a.max_train_rows:
        train = train[: a.max_train_rows]
    print(f"[sft] train={len(train)} dev={len(dev)} examples")

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    quant = None
    if not a.no_4bit:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, quantization_config=quant, torch_dtype=torch.bfloat16,
        device_map={"": local_rank}, attn_implementation="sdpa",
    )
    model.config.use_cache = False
    if quant is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, target_modules="all-linear", task_type="CAUSAL_LM", bias="none"))
    if local_rank == 0:
        model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.03,
        per_device_train_batch_size=a.bs, per_device_eval_batch_size=a.bs, gradient_accumulation_steps=a.grad_accum,
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10, eval_strategy="steps", eval_steps=a.eval_steps, save_strategy="steps", save_steps=a.save_steps,
        save_total_limit=3, optim="paged_adamw_8bit" if quant is not None else "adamw_torch", weight_decay=0.0, max_grad_norm=1.0,
        group_by_length=False, remove_unused_columns=False, ddp_find_unused_parameters=False, report_to="none", seed=a.seed,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=dev, data_collator=partial(collate, pad_id=tok.pad_token_id))
    trainer.train()
    if trainer.is_world_process_zero():
        trainer.save_model(a.out + "/adapter")
        tok.save_pretrained(a.out + "/adapter")


if __name__ == "__main__":
    main()
