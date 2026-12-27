"""Data loading, tokenization with assistant-only loss, and statistics.

Verified against the real Qwen3 chat template: the loss covers every assistant turn (plain answers and
tool calls) up to and including <|im_end|>, and nothing else: not the system prompt, the user text, the
tool results, or the empty <think></think> block that the template puts on the final assistant turn
(the generation prompt used at inference ends with that same block, so training matches inference).

This module does NOT import torch at module level, so `python run.py --dry-run` works on any machine.
"""

import copy
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

ASSISTANT_START = "<|im_start|>assistant\n"
IM_END = "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"
IGNORE = -100


def load_jsonl(path: str | Path, limit: int = 0) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_data_integrity(data_dir: Path, log: Callable[[str], None]) -> bool:
    """Check every data file listed in manifest.json that is present in this folder."""
    manifest = data_dir / "manifest.json"
    if not manifest.exists():
        log("  manifest.json not found: skipping integrity check")
        return True
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    ok = True
    for name, meta in files.items():
        p = data_dir / name
        if not p.exists():
            log(f"  {name:22s} not in this kit (not needed for training)")
            continue
        good = sha256_file(p) == meta["sha256"]
        ok &= good
        log(f"  {name:22s} {'OK  sha256 matches manifest' if good else 'MISMATCH: file changed or corrupted'}")
    return ok


def template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows store tool-call arguments as JSON strings; the chat template wants dicts."""
    out = copy.deepcopy(messages)
    for m in out:
        for tc in m.get("tool_calls", []):
            if isinstance(tc["function"]["arguments"], str):
                tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
    return out


def assistant_spans(text: str) -> list[tuple[int, int]]:
    spans, pos = [], 0
    while (i := text.find(ASSISTANT_START, pos)) != -1:
        start = i + len(ASSISTANT_START)
        end = text.find(IM_END, start)
        if end == -1:
            break
        if text.startswith(EMPTY_THINK, start):
            start += len(EMPTY_THINK)
        spans.append((start, end + len(IM_END)))
        pos = end + len(IM_END)
    return spans


def encode_example(row: dict[str, Any], tok, max_len: int) -> dict[str, Any] | None:
    tools = json.loads(row["tools_json"]) if row.get("tools_json") else None
    text = tok.apply_chat_template(template_messages(row["messages"]), tools=tools, tokenize=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    if len(ids) > max_len:
        return None
    spans = assistant_spans(text)
    labels = [IGNORE] * len(ids)
    for k, (a, b) in enumerate(enc["offset_mapping"]):
        if b > a and any(s <= a and b <= e for s, e in spans):
            labels[k] = ids[k]
    if all(x == IGNORE for x in labels):
        return None
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels, "task": row.get("task", "?")}


def build_dataset(path: Path, tok, max_len: int, log: Callable[[str], None], limit: int = 0, name: str = "data") -> tuple[list[dict], dict]:
    """Tokenize a jsonl file. Returns (examples, stats)."""
    t0 = time.time()
    rows = load_jsonl(path, limit)
    log(f"  [{name}] read {len(rows):,} rows from {path.name}")
    out, dropped = [], 0
    for i, r in enumerate(rows, 1):
        ex = encode_example(r, tok, max_len)
        if ex is None:
            dropped += 1
        else:
            out.append(ex)
        if i % 1000 == 0 or i == len(rows):
            log(f"  [{name}] tokenized {i:,}/{len(rows):,} ({time.time() - t0:.0f}s)")
    return out, compute_stats(out, dropped, len(rows))


def compute_stats(examples: list[dict], dropped: int, total_rows: int) -> dict:
    import statistics

    lens = [len(e["input_ids"]) for e in examples]
    sup = [sum(1 for x in e["labels"] if x != IGNORE) for e in examples]
    by_task = Counter(e["task"] for e in examples)
    lens_sorted = sorted(lens)
    return {
        "rows": total_rows, "kept": len(examples), "dropped": dropped, "by_task": dict(by_task),
        "tokens_total": sum(lens), "tokens_supervised": sum(sup),
        "len_mean": round(statistics.mean(lens), 1) if lens else 0, "len_p50": lens_sorted[len(lens) // 2] if lens else 0,
        "len_p95": lens_sorted[int(len(lens) * 0.95)] if lens else 0, "len_max": max(lens) if lens else 0,
        "supervised_fraction": round(sum(sup) / max(1, sum(lens)), 4),
    }


def render_masked(example: dict, tok, max_context: int = 260, max_trained: int = 700) -> str:
    """Show an example with the trained span wrapped in [[ ... ]] so you can SEE what the loss covers.
    Context (not trained) is abbreviated; the trained text is always shown."""
    ids, labels = example["input_ids"], example["labels"]
    parts, i = [], 0
    while i < len(ids):
        j = i
        trained = labels[i] != IGNORE
        while j < len(ids) and (labels[j] != IGNORE) == trained:
            j += 1
        piece = tok.decode(ids[i:j])
        if trained:
            if len(piece) > max_trained:
                piece = piece[: max_trained // 2] + " ...(trained text continues)... " + piece[-max_trained // 2 :]
            parts.append("\n>>> TRAINED ON >>>\n[[" + piece + "]]\n<<< end trained <<<\n")
        else:
            if len(piece) > max_context:
                piece = piece[: max_context // 2] + f" ...({len(piece) - max_context} chars of context not shown)... " + piece[-max_context // 2 :]
            parts.append(piece)
        i = j
    return "".join(parts)


def collate(batch: list[dict], pad_id: int):
    import torch

    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    lab = torch.full((len(batch), n), IGNORE, dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        att[i, :k] = 1
        lab[i, :k] = torch.tensor(b["labels"])
    return {"input_ids": ids, "attention_mask": att, "labels": lab}
