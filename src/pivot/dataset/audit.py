"""Audit a training-mixture folder: is this data correct, and is it ready to train on?

    python -m pivot.dataset.audit data/mix_v1 [--sample 300] [--tokenizer Qwen/Qwen3-8B]

Checks (each prints PASS / WARN / FAIL):
  integrity   manifest sha256 matches the files on disk
  format      every line parses; messages end with an assistant turn; tool calls well-formed
  tasks       all five tasks present in roughly the intended shares
  splits      train / dev / test / ood are disjoint; ood uses a layout family absent from train
  duplicates  identical prompts or identical prompt+answer pairs
  labels      a sample of labels is rebuilt from scratch and scored by the simulator reward:
              every one must be valid (this is what catches world/generator drift)
  headroom    label quality vs the simple baselines on that sample
  dpo         chosen != rejected, chosen scores higher on a sample
  tokens      exact token counts and loss-mask fractions with the real tokenizer (if available)
Exit code 1 if anything FAILs.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

EXPECTED_SHARES = {"plan": 0.40, "replan": 0.20, "hedge": 0.15, "tools": 0.15, "scenario": 0.10}
results: list[tuple[str, str, str]] = []


def report(level: str, name: str, msg: str) -> None:
    results.append((level, name, msg))
    print(f"[{level:4s}] {name:11s} {msg}")


def read(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_integrity(d: Path) -> None:
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    bad = [n for n, meta in man["files"].items() if hashlib.sha256((d / n).read_bytes()).hexdigest() != meta["sha256"]]
    rows_bad = [n for n, meta in man["files"].items() if len(read(d / n)) != meta["rows"]]
    if bad or rows_bad:
        report("FAIL", "integrity", f"files changed since build: hash mismatch {bad}, row-count mismatch {rows_bad}")
    else:
        report("PASS", "integrity", f"{len(man['files'])} files match the manifest (schema {man['schema_version']}, sim {man['sim_version']})")


def check_format(rows: dict[str, list[dict]]) -> None:
    problems: Counter = Counter()
    for name, rs in rows.items():
        if not name.startswith("sft"):
            continue
        for r in rs:
            m = r["messages"]
            if m[-1]["role"] != "assistant" or not m[-1].get("content"):
                problems["last turn not a non-empty assistant message"] += 1
            if [x["role"] for x in m][:2] != ["system", "user"]:
                problems["does not start with system,user"] += 1
            if not m[0]["content"].startswith("[TASK:"):
                problems["system prompt missing [TASK:] tag"] += 1
            for x in m:
                for tc in x.get("tool_calls", []):
                    if not isinstance(tc["function"]["arguments"], str):
                        problems["tool-call arguments not a JSON string"] += 1
            if r["task"] == "tools" and not r.get("tools_json"):
                problems["tools row without tools_json"] += 1
            try:
                json.loads(m[-1]["content"])
            except Exception:
                problems["final answer is not valid JSON"] += 1
    report("FAIL" if problems else "PASS", "format", f"{dict(problems)}" if problems else "all SFT rows well-formed")


def check_tasks(sft_train: list[dict]) -> None:
    c = Counter(r["task"] for r in sft_train)
    n = sum(c.values())
    shares = {t: round(c.get(t, 0) / n, 3) for t in EXPECTED_SHARES}
    missing = [t for t in EXPECTED_SHARES if c.get(t, 0) == 0]
    off = {t: s for t, s in shares.items() if abs(s - EXPECTED_SHARES[t]) > 0.05}
    if missing:
        report("FAIL", "tasks", f"missing tasks: {missing}")
    elif off:
        report("WARN", "tasks", f"shares off target by >5pts: {off} (actual {shares})")
    else:
        report("PASS", "tasks", f"{n} train rows, shares {shares}")


def _key(r: dict) -> tuple:
    return (r.get("family"), r.get("seed"), r["task"])


def check_splits(d: Path, rows: dict[str, list[dict]]) -> None:
    ids = {k: {r["id"] for r in v} for k, v in rows.items() if k in ("sft_train", "sft_dev", "eval_test", "eval_ood")}
    names = list(ids)
    overlaps = [(a, b, len(ids[a] & ids[b])) for i, a in enumerate(names) for b in names[i + 1 :] if ids[a] & ids[b]]
    train_fams = {r["family"] for r in rows["sft_train"] if r["task"] != "scenario"}
    ood_fams = {r["family"] for r in rows["eval_ood"] if r["task"] != "scenario"}
    # scenario leakage: the same world (family, seed) used for training and for held-out evaluation
    seeds = {k: {(r["family"], r["seed"]) for r in rows[k] if "seed" in r and r["task"] != "scenario"} for k in ("rl_train", "eval_test", "eval_ood")}
    leaks = {f"{a}~{b}": len(seeds[a] & seeds[b]) for a, b in (("rl_train", "eval_test"), ("rl_train", "eval_ood"), ("eval_test", "eval_ood")) if seeds[a] & seeds[b]}
    if overlaps or leaks:
        report("FAIL", "splits", f"id overlaps {overlaps}, world leaks {leaks}")
    elif train_fams & ood_fams:
        report("FAIL", "splits", f"ood family {ood_fams & train_fams} also appears in train")
    else:
        report("PASS", "splits", f"disjoint; train families {sorted(train_fams)}, held-out ood {sorted(ood_fams)}")


def check_duplicates(sft_train: list[dict]) -> None:
    prompts = Counter(json.dumps(r["messages"][:-1], sort_keys=True) for r in sft_train)
    dup_prompts = sum(v - 1 for v in prompts.values() if v > 1)
    pairs = Counter(json.dumps(r["messages"], sort_keys=True) for r in sft_train)
    dup_pairs = sum(v - 1 for v in pairs.values() if v > 1)
    lvl = "FAIL" if dup_pairs > 0.02 * len(sft_train) else "WARN" if dup_prompts else "PASS"
    report(lvl, "duplicates", f"{dup_prompts} repeated prompts, {dup_pairs} fully identical examples of {len(sft_train)}")


def check_labels(sft_train: list[dict], rl_train: list[dict], sample: int) -> None:
    from pivot.rl.reward import evaluate_completion
    from pivot.scenarios.provider import get_scenario

    sft = {r["id"]: r for r in sft_train}
    rng = np.random.default_rng(0)
    rows = [r for r in rl_train if r["id"] in sft and r["task"] != "tools"]
    picks = [rows[i] for i in rng.choice(len(rows), size=min(sample, len(rows)), replace=False)]
    bad: Counter = Counter()
    scores: dict[str, list[float]] = {}
    for r in picks:
        label = sft[r["id"]]["messages"][-1]["content"]
        score, ok = evaluate_completion(r, label, n_runs=2)
        if not ok:
            bad[r["task"]] += 1
            continue
        scores.setdefault(r["task"], []).append(score)
    if bad:
        report("FAIL", "labels", f"{sum(bad.values())}/{len(picks)} sampled labels are INVALID when the world is rebuilt: {dict(bad)} (generator or schema changed since the data was built?)")
    else:
        report("PASS", "labels", f"{len(picks)}/{len(picks)} sampled labels valid under the simulator reward; mean reward " + ", ".join(f"{t} {np.mean(v):.2f}" for t, v in scores.items()))


def check_headroom(d: Path, n: int = 120) -> None:
    """Unbiased label quality (see pivot.dataset.headroom). WARN if the lower CI bound on the held-out simulator is not above zero."""
    from pivot.dataset.headroom import unbiased_headroom

    cached = d / "headroom.json"
    res = json.loads(cached.read_text(encoding="utf-8")) if cached.exists() else unbiased_headroom(d, n, workers=4)
    c = res["by_variant"]["C"]
    msg = (
        f"label minus best simple baseline on fresh draws (n={res['n']}): A {res['by_variant']['A']['mean']:+.3f}, "
        f"B {res['by_variant']['B']['mean']:+.3f}, held-out C {c['mean']:+.3f} (95% CI {c['ci95']}, better in {c['share_better']:.0%}, worse in {c['share_worse']:.0%})"
    )
    report("PASS" if c["ci95"][0] > 0 else "WARN", "headroom", msg)


def check_dpo(dpo: list[dict], rl_train: list[dict], sample: int) -> None:
    from pivot.rl.reward import evaluate_completion

    rlmap = {r["id"]: r for r in rl_train}
    same = sum(1 for r in dpo if r["chosen"][0]["content"] == r["rejected"][0]["content"])
    rng = np.random.default_rng(1)
    picks = [dpo[i] for i in rng.choice(len(dpo), size=min(sample, len(dpo)), replace=False)]
    wins = valid_c = 0
    for r in picks:
        row = rlmap.get(r["id"])
        if row is None:
            continue
        c, okc = evaluate_completion(row, r["chosen"][0]["content"], n_runs=2)
        j, _ = evaluate_completion(row, r["rejected"][0]["content"], n_runs=2)
        valid_c += okc
        wins += c > j
    n = len(picks)
    if same or valid_c < n:
        report("FAIL", "dpo", f"{same} pairs with identical answers; chosen invalid in {n - valid_c}/{n} sampled")
    elif wins / n < 0.85:
        report("WARN", "dpo", f"chosen beats rejected in only {wins}/{n} sampled pairs")
    else:
        report("PASS", "dpo", f"{len(dpo)} pairs; chosen scores higher in {wins}/{n} sampled (rest are ties/stale-choice pairs)")


def check_tokens(sft: list[dict], tokenizer: str | None, budget: int = 4096) -> None:
    if not tokenizer:
        t = [r["tokens"] for r in sft]
        report("INFO", "tokens", f"stored counts: mean {np.mean(t):.0f}, max {max(t)} (recorded with the builder's tokenizer setting)")
        return
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "train"))
        from data import IGNORE, encode_example
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tokenizer)
    except Exception as e:  # noqa: BLE001
        report("WARN", "tokens", f"could not load tokenizer/train code: {type(e).__name__}: {str(e)[:80]}")
        return
    over = empty = 0
    fr = []
    for r in sft[:600]:
        ex = encode_example(r, tok, budget)
        if ex is None:
            over += 1
            continue
        k = sum(1 for x in ex["labels"] if x != IGNORE)
        empty += k == 0
        fr.append(k / len(ex["labels"]))
    lvl = "FAIL" if over or empty else "PASS"
    report(lvl, "tokens", f"checked {min(600, len(sft))} rows: {over} over {budget} tokens, {empty} with no trainable tokens; supervised share mean {np.mean(fr):.3f}")


def run_audit(folder: str | Path, sample: int = 300, tokenizer: str | None = None) -> list[tuple[str, str, str]]:
    """Run every check and return [(level, name, message)]. Prints as it goes."""
    results.clear()
    d = Path(folder)
    if not (d / "sft_train.jsonl").exists():
        report("FAIL", "layout", f"{d} is not a mixture folder (no sft_train.jsonl). Old single-task datasets are not usable by train/sft.py")
        return list(results)
    check_integrity(d)
    rows = {n: read(d / f"{n}.jsonl") for n in ("sft_train", "sft_dev", "dpo_train", "rl_train", "eval_test", "eval_ood")}
    check_format(rows)
    check_tasks(rows["sft_train"])
    check_splits(d, rows)
    check_duplicates(rows["sft_train"])
    check_labels(rows["sft_train"], rows["rl_train"], sample)
    check_headroom(d)
    check_dpo(rows["dpo_train"], rows["rl_train"], min(sample, 150))
    check_tokens(rows["sft_train"], tokenizer)
    return list(results)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--tokenizer", default=None)
    a = ap.parse_args()
    run_audit(a.folder, a.sample, a.tokenizer)
    fails = [r for r in results if r[0] == "FAIL"]
    warns = [r for r in results if r[0] == "WARN"]
    print(f"\n{'NOT READY' if fails else 'READY'}: {len(fails)} fail, {len(warns)} warn")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
