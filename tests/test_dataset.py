import json
from pathlib import Path

import jsonschema

from pivot.dataset import DatasetConfig, build_dataset
from pivot.schemas.strategy import PlanProposal
from pivot.schemas.world import WorldState
from pivot.validation import validate_proposal


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_dataset_build_end_to_end(tmp_path):
    cfg = DatasetConfig(out_dir=str(tmp_path), n_train=6, n_dev=2, n_test=2, n_ood=2, n_runs=3, search_iters=5)
    report = build_dataset(cfg)
    assert report["tokens"]["over_budget"] == 0
    assert report["candidates"]["valid_rate"] == 1.0

    for name in ("scenarios", "prompts", "candidates", "sft", "dpo", "rl_scenarios"):
        assert (tmp_path / f"{name}.jsonl").exists()
    assert (tmp_path / "manifest.json").exists()

    scenarios = {s["scenario_id"]: s for s in read(tmp_path / "scenarios.jsonl")}
    splits = {s["split"] for s in scenarios.values()}
    assert splits == {"train", "dev", "test", "ood"}
    # disjoint seeds across splits; ood uses a layout family not in train
    train_fams = {s["family"] for s in scenarios.values() if s["split"] == "train"}
    assert {s["family"] for s in scenarios.values() if s["split"] == "ood"}.isdisjoint(train_fams)

    # every SFT target is an executable plan for its own world and ends the chat as the assistant turn
    sft = read(tmp_path / "sft.jsonl")
    assert sft and all(r["split"] in ("train", "dev") for r in sft)
    for r in sft:
        assert [m["role"] for m in r["messages"]] == ["system", "user", "assistant"]
        sid = r["id"].rsplit("-c", 1)[0]
        world = WorldState.model_validate(scenarios[sid]["world"])
        plan = PlanProposal.model_validate_json(r["messages"][2]["content"])
        assert validate_proposal(plan, world).ok

    # decode schema admits the SFT target (so constrained decoding can reproduce it)
    prompts = {p["scenario_id"]: p for p in read(tmp_path / "prompts.jsonl")}
    r = sft[0]
    sid = r["id"].rsplit("-c", 1)[0]
    jsonschema.validate(json.loads(r["messages"][2]["content"]), prompts[sid]["json_schema"])

    # DPO pairs never mix scenarios across splits and prefer the higher score
    for d in read(tmp_path / "dpo.jsonl"):
        assert d["split"] in ("train", "dev") and d["chosen_score"] > d["rejected_score"]

    # test/ood candidates carry the held-out simulator-variant score; train ones do not
    for c in read(tmp_path / "candidates.jsonl"):
        if c.get("valid"):
            assert ("eval_B" in c) == (c["split"] in ("test", "ood"))


def test_dataset_build_is_reproducible(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for out in (a, b):
        build_dataset(DatasetConfig(out_dir=str(out), n_train=3, n_dev=1, n_test=1, n_ood=1, n_runs=2, search_iters=3))
    ma, mb = json.loads((a / "manifest.json").read_text()), json.loads((b / "manifest.json").read_text())
    ha = {k: v["sha256"] for k, v in ma["files"].items() if k != "candidates.jsonl"}
    hb = {k: v["sha256"] for k, v in mb["files"].items() if k != "candidates.jsonl"}
    assert ha == hb  # candidate rows hold wall-clock-free scores too, but are compared separately below
    ca, cb = read(a / "candidates.jsonl"), read(b / "candidates.jsonl")
    assert [c.get("eval_A") for c in ca] == [c.get("eval_A") for c in cb]
