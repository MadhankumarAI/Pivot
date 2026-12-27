"""Supervised fine-tuning (QLoRA) of Qwen3 on the Pivot multi-task dataset.

Normally started by `python run.py` (which launches this under torch.distributed for 2 GPUs).
Can also be run directly:   python train.py --data data --out outputs/sft

What it does, step by step (every step prints what it is doing):
  1. environment report (GPUs, memory, library versions)
  2. data integrity check and tokenization with assistant-only loss; statistics; a rendered example
  3. model load in 4-bit (QLoRA) and LoRA adapter setup
  4. training with a readable progress line, periodic dev-set evaluation and checkpoints
  5. saves the adapter and a summary, and prints the next commands

Use --dry-run to do steps 1-2 only (no GPU or torch needed).
"""

import argparse
import json
import os
import platform
import sys
import time
from functools import partial
from pathlib import Path

from data_utils import build_dataset, collate, render_masked, verify_data_integrity

RANK = int(os.environ.get("RANK", 0))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
WORLD = int(os.environ.get("WORLD_SIZE", 1))
T_START = time.time()


def log(msg: str = "", all_ranks: bool = False) -> None:
    """Timestamped, flushed print. Only rank 0 prints unless all_ranks (keeps 2-GPU logs readable)."""
    if RANK == 0 or all_ranks:
        prefix = f"[{time.strftime('%H:%M:%S')} +{time.time() - T_START:6.0f}s]" + (f"[r{RANK}]" if all_ranks and WORLD > 1 else "")
        print(f"{prefix} {msg}", flush=True)


def banner(title: str) -> None:
    log("")
    log("=" * 78)
    log(f"  {title}")
    log("=" * 78)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="folder with sft_train.jsonl and sft_dev.jsonl")
    ap.add_argument("--out", default="outputs/sft", help="where checkpoints and the final adapter go")
    ap.add_argument("--model", default="Qwen/Qwen3-8B", help="Hugging Face model id (try Qwen/Qwen3-4B if memory is tight)")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=4096, help="examples longer than this are dropped")
    ap.add_argument("--bs", type=int, default=1, help="per-GPU micro batch")
    ap.add_argument("--grad-accum", type=int, default=8, help="effective batch = bs * grad_accum * n_gpus")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--no-4bit", action="store_true", help="bf16 LoRA instead of QLoRA (only if the model fits, e.g. Qwen3-4B on 24GB+)")
    ap.add_argument("--log-every", type=int, default=10, help="print a progress line every N optimizer steps")
    ap.add_argument("--eval-every", type=int, default=100, help="evaluate on the dev set every N steps")
    ap.add_argument("--save-every", type=int, default=200, help="save a checkpoint every N steps")
    ap.add_argument("--resume", action="store_true", help="resume from the latest checkpoint in --out")
    ap.add_argument("--smoke", action="store_true", help="tiny run (64 train rows, ~10 steps) to check everything works")
    ap.add_argument("--dry-run", action="store_true", help="check data + tokenizer only; no model, no GPU needed")
    ap.add_argument("--limit-train", type=int, default=0, help="debug: only use the first N training rows")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def env_report(a: argparse.Namespace) -> dict:
    banner("1/5  ENVIRONMENT")
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    log(f"python {info['python']} on {info['platform']}")
    log(f"rank {RANK} / world size {WORLD} / local rank {LOCAL_RANK}")
    for name in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "trl"):
        try:
            mod = __import__(name)
            info[name] = getattr(mod, "__version__", "installed")
        except Exception as e:  # noqa: BLE001
            info[name] = f"MISSING ({type(e).__name__})"
        log(f"  {name:13s} {info[name]}")
    if a.dry_run:
        log("dry run: GPU and model checks skipped")
        return info
    import torch

    if not torch.cuda.is_available():
        log("ERROR: CUDA is not available to PyTorch. Install the CUDA build of torch (see README_HOW_TO_RUN.txt).", all_ranks=True)
        sys.exit(2)
    n = torch.cuda.device_count()
    log(f"CUDA {torch.version.cuda}; {n} GPU(s) visible")
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        log(f"  gpu{i}: {p.name} | {p.total_memory / 2**30:.1f} GiB | compute capability sm_{p.major}{p.minor}")
        if p.total_memory / 2**30 < 14.0 and "8B" in a.model and not a.no_4bit:
            log(f"  WARNING: gpu{i} has under 14 GiB; Qwen3-8B QLoRA may run out of memory. Consider --model Qwen/Qwen3-4B or --max-len 3072")
    major, minor = torch.cuda.get_device_capability(0)
    arch = torch.cuda.get_arch_list()
    log(f"torch compiled for: {arch}")
    if f"sm_{major}{minor}" not in arch and f"compute_{major}{minor}" not in arch:
        log(f"  WARNING: this torch build has no kernels for sm_{major}{minor}. You need a newer CUDA build (cu128 or later).", all_ranks=True)
    if WORLD > 1:
        log(f"data parallel over {WORLD} GPUs (each GPU holds its own copy of the 4-bit model; GPUs do not pool memory)")
    return info


def load_data(a: argparse.Namespace, tok):
    banner("2/5  DATA")
    data_dir = Path(a.data)
    log(f"data folder: {data_dir.resolve()}")
    log("integrity check against manifest.json:")
    if not verify_data_integrity(data_dir, log):
        log("ERROR: a data file does not match its recorded hash. Re-copy the data folder.", all_ranks=True)
        sys.exit(3)
    limit = 64 if a.smoke else a.limit_train
    train, tstats = build_dataset(data_dir / "sft_train.jsonl", tok, a.max_len, log, limit=limit, name="train")
    dev, dstats = build_dataset(data_dir / "sft_dev.jsonl", tok, a.max_len, log, limit=40 if a.smoke else 0, name="dev  ")
    for name, s in (("TRAIN", tstats), ("DEV", dstats)):
        log("")
        log(f"{name}: kept {s['kept']:,} of {s['rows']:,} rows ({s['dropped']} dropped for length > {a.max_len} or no trainable tokens)")
        log(f"  per task:            {s['by_task']}")
        log(f"  tokens per example:  mean {s['len_mean']}, median {s['len_p50']}, 95th pct {s['len_p95']}, max {s['len_max']}")
        log(f"  total tokens:        {s['tokens_total']:,} ({s['tokens_supervised']:,} trained on = {100 * s['supervised_fraction']:.1f}%)")
    log("")
    log("What the loss covers: text inside [[ ]] is trained on, everything else is context. One example per task:")
    seen = set()
    for ex in train:
        if ex["task"] not in seen:
            seen.add(ex["task"])
            log("")
            log(f"--- task: {ex['task']} ({len(ex['input_ids'])} tokens) ---")
            for line in render_masked(ex, tok).splitlines():
                log("   " + line)
        if len(seen) >= 5:
            break
    return train, dev, tstats


def estimate_steps(a: argparse.Namespace, n_train: int) -> tuple[int, int]:
    per_step = a.bs * a.grad_accum * WORLD
    steps_per_epoch = max(1, n_train // per_step)
    return per_step, int(steps_per_epoch * a.epochs) if not a.smoke else min(10, steps_per_epoch * 2)


def load_model(a: argparse.Namespace):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    banner("3/5  MODEL")
    log(f"loading {a.model} ({'bf16 + LoRA' if a.no_4bit else '4-bit NF4 QLoRA'}) onto GPU {LOCAL_RANK}. First run downloads ~16 GB; please wait ...")
    t0 = time.time()
    quant = None
    if not a.no_4bit:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    kwargs = dict(quantization_config=quant, device_map={"": LOCAL_RANK}, attn_implementation="sdpa")
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, **kwargs)
    except TypeError:  # older transformers name
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, **kwargs)
    log(f"model loaded in {time.time() - t0:.0f}s; GPU {LOCAL_RANK} memory now {torch.cuda.memory_allocated(LOCAL_RANK) / 2**30:.1f} GiB")
    model.config.use_cache = False
    if quant is not None:
        log("preparing the 4-bit model for training (gradient checkpointing, norm layers in fp32) ...")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, target_modules="all-linear", task_type="CAUSAL_LM", bias="none")
    model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"LoRA adapter attached: r={a.lora_r}, alpha={a.lora_alpha}, dropout={a.lora_dropout}, on all linear layers")
    log(f"trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")
    return model


def make_training_args(a: argparse.Namespace, max_steps: int):
    """Build TrainingArguments, dropping any option the installed transformers version does not know (and saying so)."""
    import dataclasses

    from transformers import TrainingArguments

    wanted = dict(
        output_dir=a.out, max_steps=max_steps if a.smoke else -1, num_train_epochs=a.epochs, learning_rate=a.lr,
        lr_scheduler_type="cosine", warmup_ratio=0.03,
        per_device_train_batch_size=a.bs, per_device_eval_batch_size=a.bs, gradient_accumulation_steps=a.grad_accum,
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=a.log_every, logging_first_step=True, eval_strategy="steps", eval_steps=a.eval_every,
        save_strategy="steps", save_steps=a.save_every, save_total_limit=3,
        optim="adamw_torch" if a.no_4bit else "paged_adamw_8bit", weight_decay=0.0, max_grad_norm=1.0,
        remove_unused_columns=False, ddp_find_unused_parameters=False, report_to="none", disable_tqdm=True, seed=a.seed,
    )
    known = {f.name for f in dataclasses.fields(TrainingArguments)}
    dropped = [k for k in wanted if k not in known]
    for k in dropped:
        log(f"  note: this transformers version has no TrainingArguments.{k}; skipping it")
        wanted.pop(k)
    if "warmup_ratio" in dropped and "warmup_steps" in known:
        wanted["warmup_steps"] = max(1, int(0.03 * max_steps))
    return TrainingArguments(**wanted)


def make_callback(max_steps_hint: int):
    import torch
    from transformers import TrainerCallback

    class PrettyLog(TrainerCallback):
        def __init__(self):
            self.t_train = time.time()
            self.last_t, self.last_step, self.ema = time.time(), 0, None

        def on_train_begin(self, args, state, control, **kw):
            banner("4/5  TRAINING")
            log(f"total optimizer steps: {state.max_steps:,} | logging every {args.logging_steps} | eval every {args.eval_steps} | checkpoint every {args.save_steps}")
            log("each progress line = one logging interval. 'loss' should fall quickly in the first ~100 steps, then slowly.")

        def on_log(self, args, state, control, logs=None, **kw):
            if not logs or "loss" not in logs:
                return
            now = time.time()
            dsteps = max(1, state.global_step - self.last_step)
            per = (now - self.last_t) / dsteps
            self.ema = per if self.ema is None else 0.8 * self.ema + 0.2 * per
            self.last_t, self.last_step = now, state.global_step
            eta = (state.max_steps - state.global_step) * (self.ema or per)
            mem = torch.cuda.max_memory_allocated(LOCAL_RANK) / 2**30
            tot = torch.cuda.get_device_properties(LOCAL_RANK).total_memory / 2**30
            h, m = int(eta // 3600), int(eta % 3600 // 60)
            log(
                f"step {state.global_step:>5}/{state.max_steps} | epoch {state.epoch or 0:4.2f} | loss {logs['loss']:.4f} | "
                f"lr {logs.get('learning_rate', 0):.2e} | grad_norm {logs.get('grad_norm', float('nan')):.2f} | "
                f"{per:5.1f}s/step | ETA {h}h{m:02d}m | gpu mem peak {mem:.1f}/{tot:.0f} GiB"
            )

        def on_evaluate(self, args, state, control, metrics=None, **kw):
            if metrics and "eval_loss" in metrics:
                import math

                log(f">>> DEV EVAL at step {state.global_step}: eval_loss {metrics['eval_loss']:.4f} (perplexity {math.exp(min(20, metrics['eval_loss'])):.2f})  "
                    "<- if this rises while train loss falls, you are overfitting")

        def on_save(self, args, state, control, **kw):
            log(f">>> checkpoint saved at step {state.global_step} -> {args.output_dir}/checkpoint-{state.global_step}")

        def on_train_end(self, args, state, control, **kw):
            log(f"training finished in {(time.time() - self.t_train) / 60:.1f} minutes")

    return PrettyLog()


def latest_checkpoint(out: Path) -> str | None:
    cks = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])) if out.exists() else []
    return str(cks[-1]) if cks else None


def main() -> None:
    a = parse_args()
    banner("PIVOT FINE-TUNING (QLoRA SFT)")
    log("args: " + json.dumps({k: v for k, v in vars(a).items()}, default=str))
    if a.smoke:
        a.log_every, a.eval_every, a.save_every = 1, 4, 8  # exercise logging, dev evaluation and checkpointing within a few steps
        log("SMOKE MODE: 64 training rows, a handful of steps; evaluates every 4 steps and checkpoints every 8. This only checks that everything works.")
    info = env_report(a)

    from transformers import AutoTokenizer

    log(f"loading tokenizer for {a.model} ...")
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    log(f"tokenizer ready (vocab {len(tok):,}, pad id {tok.pad_token_id}, eos '{tok.eos_token}')")

    train, dev, tstats = load_data(a, tok)
    per_step, max_steps = estimate_steps(a, len(train))
    banner("PLAN")
    log(f"{len(train):,} training examples x {a.epochs} epochs; effective batch {per_step} (= {a.bs} x {a.grad_accum} accum x {WORLD} GPU)")
    log(f"=> about {max_steps:,} optimizer steps. Checkpoints go to {Path(a.out).resolve()}")
    if a.dry_run:
        log("   (a dry run assumes 1 GPU; with 2 GPUs the effective batch doubles and the step count halves)")

    if a.dry_run:
        banner("DRY RUN COMPLETE")
        log("Data, tokenizer and masking all work. Nothing was trained. Remove --dry-run to train.")
        return

    import torch
    from transformers import Trainer

    torch.manual_seed(a.seed)
    model = load_model(a)
    args = make_training_args(a, max_steps)
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=dev, data_collator=partial(collate, pad_id=tok.pad_token_id), callbacks=[make_callback(max_steps)])

    resume = latest_checkpoint(Path(a.out)) if a.resume else None
    log(f"resume from checkpoint: {resume or 'no (starting fresh)'}")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    result = trainer.train(resume_from_checkpoint=resume)

    banner("5/5  SAVING")
    if trainer.is_world_process_zero():
        final = Path(a.out) / "adapter"
        trainer.save_model(str(final))
        tok.save_pretrained(str(final))
        summary = {"train_loss_final_avg": result.training_loss, "steps": result.global_step, "args": vars(a), "env": info, "data_stats": tstats, "minutes": round((time.time() - T_START) / 60, 1)}
        (Path(a.out) / "training_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        log(f"LoRA adapter saved to: {final.resolve()}")
        log(f"summary saved to:      {(Path(a.out) / 'training_summary.json').resolve()}")
        log("")
        log("NEXT STEPS:")
        log(f"  1) generate answers for the held-out prompts:  python generate_eval.py --adapter {final} --rows data/eval_test.jsonl --out outputs/test_completions.jsonl")
        log("  2) copy outputs/test_completions.jsonl back to the dev machine and score it with the simulator (see README_HOW_TO_RUN.txt, section 7)")
        log(f"  3) (optional) merge the adapter into the model:  python merge_adapter.py --adapter {final} --out outputs/merged")
    log("ALL DONE.")


if __name__ == "__main__":
    main()
