"""CLI: python -m pivot.dataset.build --out data/v0 --train 200 --workers 8"""

import argparse
import json

from pivot.dataset.builder import DatasetConfig, build_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Pivot training datasets (no training is done here)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", type=int, default=200)
    ap.add_argument("--dev", type=int, default=30)
    ap.add_argument("--test", type=int, default=30)
    ap.add_argument("--ood", type=int, default=30)
    ap.add_argument("--random-plans", type=int, default=3)
    ap.add_argument("--runs", type=int, default=6, help="perturbed simulator runs per candidate")
    ap.add_argument("--search-iters", type=int, default=30, help="simulator-guided search iterations for the search teacher (0 = off)")
    ap.add_argument("--token-budget", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tokenizer", default=None, help="HF tokenizer id for exact token counts, e.g. Qwen/Qwen3-8B")
    ap.add_argument("--import-candidates", default=None, help="JSONL of teacher plans to score and include")
    a = ap.parse_args()
    cfg = DatasetConfig(
        out_dir=a.out, seed=a.seed, n_train=a.train, n_dev=a.dev, n_test=a.test, n_ood=a.ood,
        n_random_plans=a.random_plans, n_runs=a.runs, search_iters=a.search_iters, token_budget=a.token_budget, workers=a.workers,
        tokenizer=a.tokenizer, imported_candidates=a.import_candidates,
    )
    report = build_dataset(cfg)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
