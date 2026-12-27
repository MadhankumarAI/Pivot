"""Task: text spec -> runnable scenario.

The model reads a description and writes a ScenarioSpec (a handful of fields).
Deterministic code renders it into a validated world the simulator can run.
Labels are exact because the text is generated from the spec.
"""

import json
from typing import Any

import numpy as np

from pivot.scenarios import Family
from pivot.scenarios.spec import ScenarioSpec, describe, random_spec, scenario_from_spec
from pivot.tasks.common import SYSTEMS
from pivot.view import estimate_tokens


def build(cfg: dict[str, Any], split: str, seed: int, families: tuple[Family, ...], counter=None) -> dict[str, Any] | None:
    rng = np.random.default_rng([cfg["seed"], seed, 41])
    spec = random_spec(rng, families)
    text = describe(spec, rng)
    scenario_from_spec(spec, cfg["seed"] * 1_000_000 + seed)  # must render into a valid world
    target = json.dumps(spec.model_dump(mode="json"), separators=(",", ":"))
    messages = [{"role": "system", "content": SYSTEMS["scenario"]}, {"role": "user", "content": text}]
    count = counter or estimate_tokens
    return {
        "task": "scenario", "split": split, "scenario_id": f"spec-{cfg['seed']}-{seed}", "family": spec.family.value,
        "tokens": sum(count(m["content"]) + 4 for m in messages) + count(target),
        "messages": [*messages, {"role": "assistant", "content": target}],
        "json_schema": ScenarioSpec.model_json_schema(),
        "dpo": None,
        "rl": {"task": "scenario", "seed": cfg["seed"] * 1_000_000 + seed, "gold_spec": spec.model_dump(mode="json"), "prompt": messages},
        "meta": {},
    }
