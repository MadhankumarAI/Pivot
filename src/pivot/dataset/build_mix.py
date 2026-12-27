"""CLI: python -m pivot.dataset.build_mix --out data/mix_v1 --workers 8 [--tokenizer Qwen/Qwen3-8B]"""

import argparse
import json

from pivot.dataset.mixture import DEFAULT_SIZES, MixConfig, build_mixture


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the multi-task training mixture (no training happens here)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", type=int, default=DEFAULT_SIZES["train"])
    ap.add_argument("--dev", type=int, default=DEFAULT_SIZES["dev"])
    ap.add_argument("--test", type=int, default=DEFAULT_SIZES["test"])
    ap.add_argument("--ood", type=int, default=DEFAULT_SIZES["ood"])
    ap.add_argument("--search-iters", type=int, default=20)
    ap.add_argument("--runs", type=int, default=5, help="perturbed simulator runs per candidate")
    ap.add_argument("--token-budget", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tokenizer", default=None, help="HF tokenizer id for exact chat-template token counts")
    ap.add_argument("--import-candidates", default=None, help="JSONL of teacher plans to score and include")
    a = ap.parse_args()
    cfg = MixConfig(
        out_dir=a.out, seed=a.seed, sizes={"train": a.train, "dev": a.dev, "test": a.test, "ood": a.ood},
        search_iters=a.search_iters, n_runs=a.runs, token_budget=a.token_budget, workers=a.workers,
        tokenizer=a.tokenizer, imported_candidates=a.import_candidates,
    )
    print(json.dumps(build_mixture(cfg), indent=2))


if __name__ == "__main__":
    main()
