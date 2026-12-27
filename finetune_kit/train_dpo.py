"""OPTIONAL stage 2: DPO on simulator-scored preference pairs (chosen = the better plan).

Run ONLY after stage 1 looks good in evaluation. Start from the MERGED stage-1 model:

    python merge_adapter.py --adapter outputs/sft/adapter --out outputs/merged
    python train_dpo.py --model outputs/merged --out outputs/dpo
    (2 GPUs:  python -m torch.distributed.run --nproc_per_node=2 train_dpo.py --model outputs/merged --out outputs/dpo)

WARNING: TRL's DPO option names change between releases and this script could not be tested without a GPU.
If it complains about an argument, run `python -c "import trl; print(trl.__version__)"` and adjust DPOConfig below.
"""

import argparse
import os
import time
from pathlib import Path

from data_utils import load_jsonl

RANK = int(os.environ.get("RANK", 0))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))


def say(msg: str) -> None:
    if RANK == 0:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", required=True, help="merged stage-1 model folder")
    ap.add_argument("--out", default="outputs/dpo")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only the first N pairs")
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    rows = load_jsonl(Path(a.data) / "dpo_train.jsonl", a.limit)
    say(f"{len(rows):,} preference pairs loaded")
    ds = Dataset.from_list([{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows])

    say(f"loading {a.model} in 4-bit ...")
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    kw = dict(quantization_config=quant, device_map={"": LOCAL_RANK}, attn_implementation="sdpa")
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, **kw)

    cfg = DPOConfig(
        output_dir=a.out, beta=a.beta, learning_rate=a.lr, num_train_epochs=a.epochs, max_length=a.max_len,
        per_device_train_batch_size=1, gradient_accumulation_steps=a.grad_accum, bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5, save_steps=100, save_total_limit=2, report_to="none", remove_unused_columns=False,
    )
    peft_cfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    say("starting DPO training (loss lines come from TRL; 'rewards/accuracies' should rise above 0.5) ...")
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_cfg)
    trainer.train()
    if trainer.is_world_process_zero():
        trainer.save_model(a.out + "/adapter")
        say(f"DPO adapter saved to {a.out}/adapter")


if __name__ == "__main__":
    main()
