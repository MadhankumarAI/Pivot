"""Stage 3 (optional): GRPO with the Pivot simulator as the reward.

Recommended on Qwen3-4B (fits 16 GB with room for generation). For the 8B model, rollouts with plain
HF generate are slow and a bf16 8B copy does not fit one 16 GB GPU for vLLM; see README.

    # terminal 1: rollout server on GPU 0
    CUDA_VISIBLE_DEVICES=0 trl vllm-serve --model out/sft4b_merged --gpu-memory-utilization 0.85
    # terminal 2: training on GPU 1
    CUDA_VISIBLE_DEVICES=1 python train/grpo.py --data data/mix_v1 --model out/sft4b_merged --out out/grpo

The reward is `pivot.rl.score_completion` (hard gates: invalid output -> -1; valid -> robust simulator
score under simulator variant A). Report results under held-out variant B with `pivot.eval.score`.
Reward hacking guard: watch reward on train vs. the held-out-variant score; if they diverge, stop.

TRL's GRPOConfig names change between releases; check `python train/check_env.py` output if rejected.
"""

import argparse
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from data import rl_dataset_rows
from pivot.rl.reward import score_completion


def pivot_reward(prompts, completions, **cols):
    """TRL reward function: one float per completion. Dataset columns arrive as lists in `cols`."""
    out = []
    for i, comp in enumerate(completions):
        text = comp[0]["content"] if isinstance(comp, list) else comp
        row = {k: v[i] for k, v in cols.items() if isinstance(v, list)}
        out.append(float(score_completion(row, text, variant="A", n_runs=2)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True, help="merged SFT (or DPO) model directory")
    ap.add_argument("--out", default="out/grpo")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--max-completion", type=int, default=1536)
    ap.add_argument("--vllm-server", action="store_true", help="use a running `trl vllm-serve` for rollouts")
    a = ap.parse_args()

    rows = rl_dataset_rows(Path(a.data) / "rl_train.jsonl")
    ds = Dataset.from_list(rows)
    print(f"[grpo] {len(ds)} prompts; tasks: { {t: sum(r['task'] == t for r in rows) for t in sorted({r['task'] for r in rows})} }")

    cfg = GRPOConfig(
        output_dir=a.out, learning_rate=a.lr, num_generations=a.group_size, max_completion_length=a.max_completion,
        per_device_train_batch_size=a.group_size, gradient_accumulation_steps=4, max_steps=a.max_steps, bf16=True,
        gradient_checkpointing=True, logging_steps=5, save_steps=50, report_to="none",
        use_vllm=a.vllm_server, vllm_mode="server" if a.vllm_server else None,
    )
    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = GRPOTrainer(model=a.model, reward_funcs=pivot_reward, args=cfg, train_dataset=ds, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(a.out + "/adapter")


if __name__ == "__main__":
    main()
