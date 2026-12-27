"""Tokenization / loss-masking checks against the real Qwen3 tokenizer (skipped if it cannot be loaded)."""

import json
from pathlib import Path

import pytest

transformers = pytest.importorskip("transformers")

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
from data import EMPTY_THINK, IGNORE, assistant_spans, encode_example  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    except Exception as e:  # offline CI
        pytest.skip(f"tokenizer unavailable: {e}")


def msgs(final):
    return [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER TEXT"}, {"role": "assistant", "content": final}]


def trained_text(row, tok):
    ex = encode_example(row, tok)
    return tok.decode([i for i, l in zip(ex["input_ids"], ex["labels"]) if l != IGNORE])


def test_only_assistant_content_and_end_token_are_trained(tok):
    text = trained_text({"messages": msgs('{"a":1}')}, tok)
    assert text == '{"a":1}<|im_end|>'  # no system/user text, no empty think block


def test_tool_transcript_trains_the_tool_call_and_the_final_answer_only(tok):
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "d", "parameters": {"type": "object", "properties": {}}}}]
    messages = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USER TEXT"},
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]},
        {"role": "tool", "name": "get_weather", "content": '{"wind":5}'},
        {"role": "assistant", "content": '{"plan":1}'},
    ]
    text = trained_text({"messages": messages, "tools_json": json.dumps(tools)}, tok)
    assert "get_weather" in text and '{"plan":1}<|im_end|>' in text
    assert "wind" not in text and "USER TEXT" not in text and "SYS" not in text and "tool_response" not in text


def test_inference_prompt_matches_training_prefix(tok):
    """With enable_thinking=False the generation prompt must end exactly where training loss starts."""
    messages = msgs('{"a":1}')
    full = tok.apply_chat_template(messages, tokenize=False)
    prompt = tok.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert full.startswith(prompt)
    (start, _end), = assistant_spans(full)
    assert full[:start] == prompt and full[start - len(EMPTY_THINK) : start] == EMPTY_THINK


def test_over_length_rows_are_dropped(tok):
    assert encode_example({"messages": msgs("x " * 500)}, tok, max_len=50) is None


def test_real_mixture_rows_encode(tok):
    p = Path(__file__).resolve().parents[1] / "data" / "mix_smoke" / "sft_train.jsonl"
    if not p.exists():
        pytest.skip("run the mixture builder first")
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows[:40]:
        ex = encode_example(r, tok, max_len=4096)
        assert ex is not None
        frac = sum(1 for label in ex["labels"] if label != IGNORE) / len(ex["labels"])
        assert 0.005 < frac < 0.9  # the loss covers some, but not all, of each example ('keep' replans are very short)
