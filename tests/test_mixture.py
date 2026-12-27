import json
from pathlib import Path

import pytest

from pivot.dataset.mixture import MixConfig, build_mixture
from pivot.eval.score import score_rows
from pivot.rl.reward import INVALID, evaluate_completion


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def mix(tmp_path_factory):
    out = tmp_path_factory.mktemp("mix")
    cfg = MixConfig(out_dir=str(out), sizes={"train": 40, "dev": 8, "test": 10, "ood": 10}, search_iters=3, hedge_search_iters=2, n_runs=2, workers=1)
    return out, build_mixture(cfg)


def test_all_tasks_present_and_within_budget(mix):
    out, report = mix
    assert set(report["per_task"]) == {"plan", "replan", "hedge", "tools", "scenario"}
    assert report["dropped_over_budget"] == {} and report["build_errors"] == {}
    sft = read(out / "sft_train.jsonl")
    assert {r["task"] for r in sft} == {"plan", "replan", "hedge", "tools", "scenario"}
    assert all(r["tokens"] <= 4096 for r in sft)


def test_rows_are_arrow_safe_flat_json(mix):
    """Nested/ragged objects must be strings so `datasets` can load every file."""
    out, _ = mix
    for r in read(out / "sft_train.jsonl"):
        assert "tools" not in r and "json_schema" not in r
        if r["task"] == "tools":
            assert isinstance(r["tools_json"], str) and json.loads(r["tools_json"])
        assert r["messages"][-1]["role"] == "assistant"
        for m in r["messages"]:
            for tc in m.get("tool_calls", []):
                assert isinstance(tc["function"]["arguments"], str)


def test_splits_do_not_share_scenarios(mix):
    out, _ = mix
    ids = {name: {r["id"] for r in read(out / f"{name}.jsonl")} for name in ("sft_train", "sft_dev", "eval_test", "eval_ood")}
    assert not (ids["sft_train"] & ids["sft_dev"]) and not (ids["sft_train"] & ids["eval_test"]) and not (ids["eval_test"] & ids["eval_ood"])
    fam_train = {r["family"] for r in read(out / "sft_train.jsonl") if r["task"] != "scenario"}
    fam_ood = {r["family"] for r in read(out / "sft_dev.jsonl")}
    assert fam_train.isdisjoint({"wui_sprawl"}) and "wui_sprawl" not in fam_ood


def test_every_training_label_scores_as_valid_under_the_reward(mix):
    """The reward must rebuild the same world the label was made for, or RL/eval would mis-score."""
    out, _ = mix
    sft = {r["id"]: r for r in read(out / "sft_train.jsonl")}
    checked = 0
    for row in read(out / "rl_train.jsonl"):
        label = sft[row["id"]]["messages"][-1]["content"]
        score, ok = evaluate_completion(row, label, n_runs=2)
        assert ok, (row["task"], score)
        assert score > INVALID
        checked += 1
    assert checked > 20


def test_garbage_and_invalid_outputs_are_gated(mix):
    out, _ = mix
    row = next(r for r in read(out / "rl_train.jsonl") if r["task"] == "plan")
    assert evaluate_completion(row, "not json") == (INVALID, False)
    bad = json.dumps({"rationale": "x", "strategy_name": "y", "assumptions": [], "actions": [{"type": "open_shelter", "action_id": "A", "start_min": 0, "shelter_id": "S99"}]})
    score, ok = evaluate_completion(row, bad)
    assert not ok and score < 0


def test_eval_scorer_reports_baseline_comparison(mix):
    out, _ = mix
    rows = read(out / "eval_test.jsonl")
    sft_like = {}
    for r in rows:
        from pivot.eval.score import baseline_completion

        c = baseline_completion(r, "eta_staged")
        if c:
            sft_like[r["id"]] = c
    rows = [r for r in rows if r["id"] in sft_like]
    rep = score_rows(rows, sft_like, n_runs=2)
    assert rep and all(t in ("plan", "hedge") for t in rep)
    for t in rep.values():
        assert t["variant_A"]["valid_rate"] == 1.0 and "vs_eta_staged" in t["variant_A"]
        assert t["variant_A"]["vs_eta_staged"]["mean_diff"] == 0.0
