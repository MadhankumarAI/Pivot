=====================================================================
 PIVOT FINE-TUNING KIT  -  how to run it
=====================================================================

WHAT THIS DOES
--------------
Fine-tunes Qwen3-8B (QLoRA: 4-bit base model + small trainable LoRA adapter)
on the Pivot wildfire dataset, so the model learns to:
  - write evacuation/resource plans from a situation       (task "plan")
  - keep or revise a plan when conditions change           (task "replan")
  - plan well when a report is uncertain                   (task "hedge")
  - call data tools only when they matter                  (task "tools")
  - turn a text description into a runnable scenario       (task "scenario")
Every training label is a plan that was MEASURED in a simulator (see data/DATASHEET.md).

ONE COMMAND TO TRAIN
--------------------
    python run.py

That is the whole thing. It checks the machine, uses all GPUs it finds,
prints what it is doing, and saves the same text to outputs/train_log.txt.
(Before the full run, do the quick checks in section 4. They take minutes.)


---------------------------------------------------------------------
1. WHAT IS IN THIS FOLDER
---------------------------------------------------------------------
  run.py              the launcher. Run this.
  train.py            the training code (heavily commented, heavy logging)
  data_utils.py       reads the data, builds "train only on the answer" masks
  generate_eval.py    after training: write the model's answers for the test prompts
  merge_adapter.py    after training: merge the adapter into the base model (optional)
  train_dpo.py        OPTIONAL second stage (preference training). Read the warning inside it.
  requirements.txt    Python packages
  data/               the dataset (about 100 MB), with integrity hashes
      sft_train.jsonl     7,000 training examples
      sft_dev.jsonl       500 examples used to monitor training
      dpo_train.jsonl     4,996 preference pairs (only for the optional DPO stage)
      eval_test.jsonl     400 held-out test prompts   (towns never seen in training)
      eval_ood.jsonl      400 held-out prompts from an unseen layout family
      DATASHEET.md        how the data was made, how good it is, and its limits. READ IT.
      REVIEW_PACK.md      24 plain-English examples for a human expert to review
      validation_report.md  evidence about the simulator
      manifest.json, report.json, headroom.json   hashes and statistics


---------------------------------------------------------------------
2. WHAT YOU NEED
---------------------------------------------------------------------
  Hardware   NVIDIA GPU(s), 16 GB or more EACH. The kit uses every GPU it finds
             (data parallel: each GPU holds its own copy of the model, so two
             16 GB cards do NOT behave like one 32 GB card). Two GPUs is about
             twice as fast as one.
  Disk       about 60 GB free (16 GB model download + checkpoints + outputs)
  RAM        16 GB+ (20 GB+ if you run merge_adapter.py)
  Internet   needed the FIRST time, to download Qwen3-8B (~16 GB) from Hugging Face
  System     LINUX or WSL2 (Windows Subsystem for Linux) for 2 GPUs.
             Native Windows works with ONE GPU only (multi-GPU needs NCCL, which
             Windows does not have). If you are on Windows, use WSL2:
             install Ubuntu from the Microsoft Store and the NVIDIA driver for WSL.
  Python     3.10, 3.11 or 3.12
  RTX 50-series (Blackwell) cards need a CUDA 12.8+ build of PyTorch and a recent
  bitsandbytes. The steps below handle that.


---------------------------------------------------------------------
3. INSTALL (once)
---------------------------------------------------------------------
Open a terminal in this folder, then:

    python -m venv .venv
    source .venv/bin/activate              (Windows PowerShell: .venv\Scripts\Activate.ps1)

    pip install --upgrade pip
    pip install torch --index-url https://download.pytorch.org/whl/cu128
    pip install -r requirements.txt

Check that PyTorch sees your GPUs:

    python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"

You want:  <version> True <number of GPUs>.   If it says False, fix this first
(NVIDIA driver / CUDA build of torch) before anything else.

When it all works, save the exact versions:   pip freeze > requirements-lock.txt


---------------------------------------------------------------------
4. RUN: three steps, smallest first
---------------------------------------------------------------------
STEP A - check the data (no GPU needed, ~30 seconds):

    python run.py --dry-run

  It verifies the data files against their hashes, tokenizes all 7,500 examples,
  and prints statistics plus one example per task with the text the model will be
  trained on marked  >>> TRAINED ON >>>  [[ ... ]]  . Everything else is context.
  It must end with "DRY RUN COMPLETE".

STEP B - smoke test (a few minutes; proves the GPU pipeline works):

    python run.py --smoke

  Trains on 64 examples for ~10 steps. Look for: the model loads, the loss lines
  appear, "checkpoint saved" or "ALL DONE", and the GPU memory number. If this
  works, the full run will work.

STEP C - the full training run:

    python run.py

  Default settings: 2 passes over the 7,000 examples, learning rate 1e-4,
  LoRA rank 32, effective batch 16 on two GPUs (8 on one), sequences up to 4,096 tokens.
  About 875 optimizer steps on two GPUs. The progress line prints an ETA after the
  first few steps; the smoke test tells you roughly how long the real run will take.

IF IT STOPS (power cut, Ctrl+C, crash), continue from the last checkpoint:

    python run.py --resume


---------------------------------------------------------------------
5. WHAT YOU WILL SEE
---------------------------------------------------------------------
Section banners:  1/5 ENVIRONMENT, 2/5 DATA, PLAN, 3/5 MODEL, 4/5 TRAINING, 5/5 SAVING.

During training, one line every 10 steps:

  step   120/875 | epoch 0.27 | loss 0.4123 | lr 9.9e-05 | grad_norm 0.41 | 14.2s/step | ETA 3h34m | gpu mem peak 12.3/16 GiB

  loss        should drop fast over the first ~100 steps, then slowly. It will not reach 0.
  grad_norm   should stay roughly 0.1 - 2. Repeated huge values (>10) or "nan" = a problem.
  ETA         estimated time left.
  gpu mem     if the peak is close to the total, you are near an out-of-memory error.

Every 100 steps:   >>> DEV EVAL at step 100: eval_loss 0.38 (perplexity 1.46)
  This is the loss on 500 examples the model never trains on. If it starts
  RISING while the training loss keeps falling, the model is over-fitting.
  Every 200 steps:   >>> checkpoint saved ...

The same text is written to outputs/train_log.txt.


---------------------------------------------------------------------
6. WHERE THE RESULTS GO
---------------------------------------------------------------------
  outputs/sft/adapter/            THE RESULT: the trained LoRA adapter (+ tokenizer). ~300-600 MB.
  outputs/sft/checkpoint-*/       intermediate checkpoints (the last 3 are kept)
  outputs/sft/training_summary.json   settings, data statistics, final loss, minutes taken
  outputs/train_log.txt           everything that was printed


---------------------------------------------------------------------
7. AFTER TRAINING: measure it (do not skip this)
---------------------------------------------------------------------
Training loss alone does not say whether the plans are good. The real test is:
run the model on the held-out prompts, then SCORE its plans in the simulator.

  7a. On the GPU machine, generate answers (about 400 prompts; slow: one at a time):

      python generate_eval.py --adapter outputs/sft/adapter --rows data/eval_test.jsonl --out outputs/test_completions.jsonl
      python generate_eval.py --adapter outputs/sft/adapter --rows data/eval_ood.jsonl  --out outputs/ood_completions.jsonl

      (add --limit 40 to try a small number first; it can be resumed if interrupted)

  7b. Copy outputs/test_completions.jsonl to the machine that has the Pivot project
      (the one with src/pivot and data/raw_cache), and score it there:

      python -m pivot.eval.score --rows data/mix_v2/eval_test.jsonl --completions test_completions.jsonl

      The scorer needs the simulator, which is NOT inside this kit. It reports, per
      task, under three simulator structures (A, B and the held-out C):
        - the share of valid outputs
        - the mean simulator score
        - for plans: the difference against simple baselines with a 95% confidence interval
      The dataset's label quality is in data/DATASHEET.md (labels beat the best simple
      baseline by about +0.05 on the held-out simulator). A model trained on these labels
      can at best approach that; compare your numbers to it. Also run the UNTUNED base
      model (omit --adapter) and a frontier model through the same scorer for a fair comparison.

  7c. Optional: merge the adapter into the base model (CPU, ~20 GB RAM):

      python merge_adapter.py --adapter outputs/sft/adapter --out outputs/merged

  7d. Optional second stage (preference training):

      python train_dpo.py --model outputs/merged --out outputs/dpo
      Only if stage 1 looks good. Read the warning at the top of train_dpo.py.


---------------------------------------------------------------------
8. TROUBLESHOOTING
---------------------------------------------------------------------
"CUDA out of memory"
    Make it lighter, in this order:
      python run.py --max-len 3072
      python run.py --lora-r 16
      python run.py --model Qwen/Qwen3-4B          (smaller model; much lighter)
    (--bs is already 1.)  Close other programs using the GPU (nvidia-smi shows them).

Hangs at start with 2 GPUs / "NCCL" errors
    run.py already sets NCCL_P2P_DISABLE=1 (consumer GPUs have no NVLink). If it
    still hangs, use one GPU:   python run.py --gpus 1
    Native Windows cannot do 2-GPU training: use WSL2 or Linux.

"no kernel image is available" / sm_120 / bitsandbytes errors on an RTX 50-series
    Your PyTorch or bitsandbytes is too old for the card:
      pip install -U torch --index-url https://download.pytorch.org/whl/cu128
      pip install -U bitsandbytes
    run.py prints the compute capability and the architectures torch was built for.

The model download is slow or fails
    It is ~16 GB from huggingface.co. Re-run; it resumes. If you are behind a
    firewall, set a mirror (for example  export HF_ENDPOINT=https://hf-mirror.com )
    or download the model beforehand with:  huggingface-cli download Qwen/Qwen3-8B

"Killed" with no other message
    The machine ran out of system RAM (not GPU memory). Close programs, or add swap.

A TrainingArguments option is "unknown" / a TypeError from transformers or TRL
    Library versions move quickly. train.py skips options your transformers does not
    know and tells you ("note: this transformers version has no ..."). For
    train_dpo.py, check your TRL version and adjust DPOConfig in the file.

Training is much slower than the ETA
    The first steps include warm-up. Check nvidia-smi: both GPUs should be busy.

"data/... does not match its recorded hash"
    A data file was changed or the copy was interrupted. Copy the data folder again.


---------------------------------------------------------------------
9. HONEST NOTES
---------------------------------------------------------------------
 * The data and tokenization code was tested on the build machine (--dry-run).
   The GPU training code was written carefully but could NOT be run there (no
   suitable GPU), so expect to fix a small thing on first contact. That is
   what step B is for.
 * Hyperparameters (lr 1e-4, LoRA r=32, 2 epochs) are common starting values,
   not tuned for this task.
 * The labels come from a simulator, not from real incidents. The simulator is
   not calibrated to real fires, and ranks plans, it does not predict real
   casualties. See data/DATASHEET.md, section 6 "Known limitations".
 * This is research decision-support. It is not validated for real emergencies.
 * Please give the 24 examples in data/REVIEW_PACK.md to a domain expert
   (for example your co-guide) and record what they disagree with.
