"""ONE COMMAND to start training:   python run.py

It checks the machine, picks the number of GPUs, launches train.py (under torch.distributed for 2+ GPUs),
shows everything on screen, and saves the same output to outputs/train_log.txt.

    python run.py --dry-run     check data + tokenizer only (no GPU needed)
    python run.py --smoke       tiny run to prove the whole pipeline works (minutes)
    python run.py               the full training run
    python run.py --resume      continue after an interruption
    python run.py --model Qwen/Qwen3-4B --max-len 3072      smaller/lighter if you run out of memory
Any other options are passed straight to train.py (see: python train.py --help).
"""

import argparse
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def say(msg: str = "") -> None:
    print(f"[run.py {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def count_gpus() -> int:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.device_count()
    except Exception as e:  # noqa: BLE001
        say(f"could not query GPUs through torch ({type(e).__name__}); trying nvidia-smi")
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20).stdout
        return sum(1 for line in out.splitlines() if line.startswith("GPU"))
    except Exception:  # noqa: BLE001
        return 0


def preflight_imports() -> bool:
    """Tell the user exactly what is missing instead of crashing with a traceback inside train.py."""
    import importlib.util

    need = {"torch": "pip install torch --index-url https://download.pytorch.org/whl/cu128", "transformers": "pip install -r requirements.txt",
            "peft": "pip install -r requirements.txt", "accelerate": "pip install -r requirements.txt", "bitsandbytes": "pip install -r requirements.txt"}
    missing = [k for k in need if importlib.util.find_spec(k) is None]
    for k in need:
        say(f"  {k:13s} {'MISSING  -> ' + need[k] if k in missing else 'found'}")
    if missing:
        say("ERROR: install the missing packages first (see README_HOW_TO_RUN.txt, section 3), then run this again.")
    return not missing


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--gpus", type=int, default=0, help="number of GPUs to use (default: all)")
    ap.add_argument("-h", "--help", action="store_true")
    known, passthrough = ap.parse_known_args()
    if known.help:
        print(__doc__)
        return 0

    dry = "--dry-run" in passthrough
    say("=" * 70)
    say("PIVOT fine-tuning launcher")
    say(f"folder: {HERE}")
    say(f"python {sys.version.split()[0]} on {platform.platform()}")

    # --- sanity: data present
    for f in ("sft_train.jsonl", "sft_dev.jsonl", "manifest.json"):
        if not (HERE / "data" / f).exists():
            say(f"ERROR: data/{f} is missing. Copy the whole 'data' folder next to run.py.")
            return 1
    say("data folder found")

    # --- libraries
    if not dry:
        say("checking installed libraries:")
        if not preflight_imports():
            return 3

    # --- GPUs
    n = 0 if dry else (known.gpus or count_gpus())
    if not dry and n == 0:
        say("ERROR: no NVIDIA GPU found (or PyTorch cannot see it). Try:  python -c \"import torch; print(torch.cuda.is_available())\"")
        say("       To only check the data without a GPU, run:  python run.py --dry-run")
        return 2
    if not dry:
        say(f"GPUs to use: {n}")
    if platform.system() == "Windows" and n > 1:
        say("WARNING: multi-GPU training needs NCCL, which is not available on native Windows. Using ONE GPU.")
        say("         For 2 GPUs use Linux or WSL2 (see README_HOW_TO_RUN.txt).")
        n = 1

    env = os.environ.copy()
    env.setdefault("NCCL_P2P_DISABLE", "1")  # GeForce cards have no NVLink / peer access; avoids hangs
    env.setdefault("NCCL_IB_DISABLE", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if n > 1:
        env.setdefault("OMP_NUM_THREADS", "4")

    if dry or n <= 1:
        cmd = [sys.executable, "train.py", *passthrough]
    else:
        cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={n}", "--master_port=29511", "train.py", *passthrough]
    say("launching: " + " ".join(cmd))

    out_dir = HERE / "outputs"
    out_dir.mkdir(exist_ok=True)
    log_path = out_dir / ("dry_run_log.txt" if dry else "train_log.txt")
    say(f"everything below is also saved to {log_path}")
    say("=" * 70)

    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as logf:
        logf.write(f"\n\n===== run started {time.strftime('%Y-%m-%d %H:%M:%S')} : {' '.join(cmd)} =====\n")
        proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                logf.write(line)
                logf.flush()
        except KeyboardInterrupt:
            say("Ctrl+C received: stopping training. Re-run with --resume to continue from the last checkpoint.")
            proc.terminate()
        code = proc.wait()
    say("=" * 70)
    say(f"finished with exit code {code} after {(time.time() - t0) / 60:.1f} minutes")
    if code != 0:
        say("Something failed. The last lines above say why. Common fixes are in README_HOW_TO_RUN.txt, section 8.")
    return code


if __name__ == "__main__":
    sys.exit(main())
