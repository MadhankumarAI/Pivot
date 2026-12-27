"""Run this first on the GPU machine: python train/check_env.py

Checks the things that usually break on new GPUs (Blackwell sm_120 builds, bitsandbytes, NCCL
peer access) and prints installed versions of the training stack so API differences are easy to see.
"""

import importlib
import sys


def ver(name: str) -> str:
    try:
        m = importlib.import_module(name)
        return getattr(m, "__version__", "installed")
    except Exception as e:  # noqa: BLE001
        return f"MISSING ({type(e).__name__}: {str(e)[:80]})"


def main() -> int:
    print("python", sys.version.split()[0])
    for n in ("torch", "transformers", "peft", "trl", "accelerate", "bitsandbytes", "datasets", "vllm", "pydantic", "numpy", "networkx", "rapidfuzz"):
        print(f"{n:14s}", ver(n))
    try:
        import torch
    except Exception:
        print("torch missing: install the CUDA 12.8+ build first (see train/README.md)")
        return 1
    ok = True
    if not torch.cuda.is_available():
        print("CUDA NOT AVAILABLE")
        return 1
    n = torch.cuda.device_count()
    print("cuda", torch.version.cuda, "| gpus:", n)
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        print(f"  gpu{i}: {p.name} | {p.total_memory / 2**30:.1f} GiB | sm_{p.major}{p.minor}")
    arch = torch.cuda.get_arch_list()
    print("torch arch list:", arch)
    major, minor = torch.cuda.get_device_capability(0)
    if f"sm_{major}{minor}" not in arch and f"compute_{major}{minor}" not in arch:
        print(f"WARNING: this torch build has no kernels for sm_{major}{minor}. Install a newer CUDA build (cu128 or later).")
        ok = False
    if n >= 2:
        print("peer access gpu0<->gpu1:", torch.cuda.can_device_access_peer(0, 1), "(False is normal for GeForce; the run scripts set NCCL_P2P_DISABLE=1)")
    try:
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        print("bf16 matmul ok:", float((x @ x).sum()) == float((x @ x).sum()))
    except Exception as e:  # noqa: BLE001
        print("bf16 matmul FAILED:", e)
        ok = False
    try:
        import bitsandbytes as bnb

        lin = bnb.nn.Linear4bit(64, 64, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
        lin(torch.randn(2, 64, device="cuda", dtype=torch.bfloat16))
        print("bitsandbytes 4-bit forward ok")
    except Exception as e:  # noqa: BLE001
        print("bitsandbytes 4-bit FAILED:", str(e)[:200])
        ok = False
    try:
        import pivot  # noqa: F401

        print("pivot package importable")
    except Exception as e:  # noqa: BLE001
        print("pivot NOT importable (pip install -e . from the repo root):", e)
        ok = False
    print("\nENV OK" if ok else "\nENV HAS PROBLEMS (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
