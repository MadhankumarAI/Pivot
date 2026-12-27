"""Training data loading and tokenization with assistant-only loss.

Works with the Qwen3 ChatML template (checked against the real tokenizer): loss is applied to
every assistant turn's content/tool-call and its <|im_end|>, and not to the system/user/tool
text, nor to the empty <think></think> block the template puts on the final assistant turn
(the generation prompt with enable_thinking=False ends with that same block, so inference
matches training).

No torch import at module level: tokenization can be tested on any machine.
"""

import copy
import json
from pathlib import Path
from typing import Any

ASSISTANT_START = "<|im_start|>assistant\n"
IM_END = "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"
IGNORE = -100


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows store tool-call arguments as JSON strings (Arrow-safe); the chat template wants dicts."""
    out = copy.deepcopy(messages)
    for m in out:
        for tc in m.get("tool_calls", []):
            if isinstance(tc["function"]["arguments"], str):
                tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
    return out


def assistant_spans(text: str) -> list[tuple[int, int]]:
    """Character spans to train on: after the assistant marker (and empty think block) through <|im_end|>."""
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


def encode_example(row: dict[str, Any], tok, max_len: int = 4096) -> dict[str, list[int]] | None:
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
    if all(label == IGNORE for label in labels):
        return None
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def build_sft_dataset(path: str | Path, tok, max_len: int = 4096) -> list[dict[str, list[int]]]:
    rows = load_jsonl(path)
    out = [ex for r in rows if (ex := encode_example(r, tok, max_len)) is not None]
    dropped = len(rows) - len(out)
    if dropped:
        print(f"[data] dropped {dropped}/{len(rows)} rows (over {max_len} tokens or no assistant tokens)")
    return out


def collate(batch: list[dict[str, list[int]]], pad_id: int):
    """Right-pad to the longest example in the batch (torch imported lazily)."""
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


def rl_dataset_rows(path: str | Path, tasks: tuple[str, ...] = ("plan", "replan", "hedge", "scenario")) -> list[dict[str, Any]]:
    """GRPO rows: `prompt` (messages) plus every column the reward needs; missing keys filled with None."""
    rows = [r for r in load_jsonl(path) if r["task"] in tasks]
    keys = sorted({k for r in rows for k in r})
    return [{k: r.get(k) for k in keys} for r in rows]
