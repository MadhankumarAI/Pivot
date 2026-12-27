"""Generate DATASHEET.md for a mixture folder: methodology, composition, provenance, QA and limitations.

    python -m pivot.dataset.datasheet data/mix_v2 [--validation data/validation/validation_report.json] [--audit]

Follows the structure of "Datasheets for Datasets" (Gebru et al.): motivation, composition, collection
process, preprocessing, uses, distribution, maintenance, plus a methodology section and an explicit
limitations section. Every number is computed from the dataset folder, so the document cannot drift
from the data. Methods named here are established practices this pipeline composes; no novelty is claimed.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def _read(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def code_hash() -> str:
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        h.update(f.relative_to(root).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def bootstrap_ci(x: list[float], n: int = 4000, seed: int = 0) -> tuple[float, float]:
    if not x:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    a = np.asarray(x)
    m = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _headroom(rows: list[dict]) -> dict:
    ab, c = [], []
    for r in rows:
        if r["task"] != "plan" or not r.get("meta_json"):
            continue
        m = json.loads(r["meta_json"])
        if m.get("best_baseline") is not None:
            ab.append(m["robust"] - m["best_baseline"])
        if m.get("heldout_C_best_baseline") is not None:
            c.append(m["heldout_C_label"] - m["heldout_C_best_baseline"])
    out = {}
    for name, x in (("A+B (used to choose labels)", ab), ("C (held out, never used)", c)):
        if x:
            lo, hi = bootstrap_ci(x)
            out[name] = {"n": len(x), "mean": round(float(np.mean(x)), 4), "ci95": [round(lo, 4), round(hi, 4)], "share_strictly_better": round(float(np.mean([v > 1e-9 for v in x])), 3)}
    return out


def build_datasheet(folder: str | Path, validation: str | Path | None = None, run_audit_checks: bool = False) -> str:
    d = Path(folder)
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    design = json.loads((d / "design.json").read_text(encoding="utf-8")) if (d / "design.json").exists() else {}
    sft = _read(d / "sft_train.jsonl")
    cfg = man["config"]
    head = _headroom(sft)
    L: list[str] = []
    A = L.append

    A(f"# Datasheet: Pivot wildfire response-planning dataset (`{d.name}`)")
    A("")
    A(f"- Schema version `{man['schema_version']}`, simulator version `{man['sim_version']}`, code fingerprint (sha256 of `src/pivot`): `{code_hash()[:16]}...`")
    A(f"- Build seed `{cfg['seed']}`; token budget {cfg['token_budget']} ({rep['token_counter']}).")
    A("")
    A("## 1. Motivation and intended use")
    A("Training data for an LLM that proposes wildfire evacuation and resource plans, replans when conditions change, plans under uncertain reports, selects data tools, and turns text into runnable scenarios. The plans are *tested in a simulator* and labelled by measured outcome. **Decision-support research only; not validated for operational use.**")
    A("")
    A("## 2. Methodology (why the labels can be trusted)")
    A("The pipeline composes established practices; none is claimed as new.")
    A("1. **Verifier-grounded labels (execution-verified synthetic data).** A plan is a label only if it passes schema and semantic validation and is then measured by a deterministic simulator. Cf. execution-verified data generation (APIGen) and rejection-sampling fine-tuning (RFT / ReST-EM).")
    A("2. **Multi-method candidate generation, best-of-N.** Candidates: simple baselines, an operations-research optimum (min-cost-flow zone-to-shelter assignment, the standard evacuation formulation, solved with OR-Tools), random valid plans, and multi-start simulator-guided search. Optional imported teacher plans are scored identically.")
    A("3. **Robust scoring.** Each plan is scored over perturbed worlds (random draws of spread rate, wind, compliance, traffic, delays) using mean and CVaR, so a label is not one lucky draw.")
    A("4. **Structural ensemble and a held-out structure.** Labels are chosen by the mean over two structurally different simulator variants (A, B), with a non-regression guard against any single variant. A third variant (C: different spread law, departure distribution, road speeds) is **never used to choose labels** and is used only to report label quality. This is the guard against labels that exploit one simulator's quirks.")
    A("5. **Stratified experimental design.** Worlds are chosen by difficulty tier (do-nothing casualty fraction) and wind regime, not plain random sampling, which would be dominated by benign cases where doing nothing wins.")
    A("6. **Real-data grounding.** A share of worlds are real towns: OpenStreetMap roads, facilities and buildings; population distributed over zones by building density and scaled to the census figure in OSM's own `place` tag where one exists and agrees with the building count within a factor of 0.4-3 (dasymetric disaggregation); where buildings are sparsely mapped but a census tag exists, road density is the settlement proxy (`census_tag_roads_proxy`, lower confidence); otherwise population is buildings x an assumed household size; historical hourly weather from the Open-Meteo reanalysis archive; fuel moisture from the Fosberg/Simard equilibrium-moisture relation. Ignition location is synthetic.")
    A("7. **Contamination controls.** Splits are disjoint by seed; real towns are split by town (a town is wholly in one split); the `ood` split is a synthetic layout family never seen in training; held-out evaluation also uses held-out simulator variant C.")
    A("8. **Simulator verification and validation** in the spirit of V&V practice (context of use stated first; verification, sensitivity, rank-stability, plausibility). See the validation report. No calibration against real outcomes is claimed.")
    A("9. **Independent audit.** `python -m pivot.dataset.audit` rebuilds a sample of labels from scratch and re-scores them; integrity, split-leak, duplicate and token checks.")
    A("")
    A("## 3. Composition")
    A("| file | rows |\n|---|---|")
    for n, m in man["files"].items():
        A(f"| {n} | {m['rows']} |")
    A("")
    A("Tasks (train rows): " + ", ".join(f"{t} {v['rows'].get('train', 0)}" for t, v in rep["per_task"].items()))
    des = rep.get("design", {})
    if des:
        A("")
        A("Difficulty tiers realised per split (worlds): " + "; ".join(f"{s}: {t}" for s, t in des["tier_counts_by_split"].items()))
        A("")
        A("Share of real-geometry worlds per split: " + ", ".join(f"{s} {v:.0%}" for s, v in des["real_world_share_by_split"].items()))
    A("")
    A("### Label quality (plan task, train)")
    hp = d / "headroom.json"
    if hp.exists():
        h = json.loads(hp.read_text(encoding="utf-8"))
        A(f"**Unbiased estimate** ({h['method']}; n={h['n']}). Label minus the best simple baseline:")
        for k, desc in (("A", "simulator A (used to choose labels)"), ("B", "simulator B (used to choose labels)"), ("C", "simulator C (**held out**)")):
            v = h["by_variant"][k]
            A(f"- {desc}: mean **{v['mean']:+.4f}**, 95% CI {v['ci95']}, label better in {v['share_better']:.0%}, worse in {v['share_worse']:.0%}")
        A("- By group (mean over A and B): " + "; ".join(f"{g}: {v['mean_AB']:+.3f} (n={v['n']})" for g, v in h["by_group"].items()))
        A("")
    A("Build-time comparison (optimistic: the label was the best of many candidates on the same random draws it is scored on, so it overstates the gain; use the unbiased figures above):")
    for k, v in head.items():
        A(f"- {k}: n={v['n']}, mean {v['mean']:+.4f}, CI {v['ci95']}, strictly better in {v['share_strictly_better']:.0%}")
    A(f"- Label sources: {rep['label_headroom_plan_train']['label_source_counts']}")
    A("")
    raw = man.get("raw_data", {})
    if raw:
        A("## 4. Real data provenance")
        A("| town | split | buildings | zones | population (used) | population basis | census tag | OSM building coverage* | OSM snapshot |\n|---|---|---|---|---|---|---|---|---|")
        for s, v in raw.items():
            st = v["stats"]
            tag = st.get("population_census_tag")
            A(f"| {s} | {v['split']} | {st['residential_buildings']} | {st['zones']} | {st['population_total']} | {st['population_basis']} | {tag['population'] if tag else '-'} ({tag['date'] if tag else ''}) | {st.get('osm_building_coverage')} | {v['overpass_timestamp']} |")
        A("")
        A("*OSM building coverage = people the mapped buildings would house (buildings x household size) / census population. Values far below 1 mean OpenStreetMap is under-mapped there; the census total is used and buildings only set the spatial distribution. Towns with no census tag and sparse buildings are excluded (e.g. Nainital).")
        A("")
        A("Raw OSM and weather responses are stored verbatim with SHA-256 hashes (see `manifest.json`), so each real world is reproducible offline.")
        A("")
    A("## 5. Quality assurance")
    if run_audit_checks:
        from pivot.dataset.audit import run_audit

        A("| check | result | detail |\n|---|---|---|")
        for lvl, name, msg in run_audit(d, 200):
            A(f"| {name} | {lvl} | {msg} |")
    else:
        A("Run `python -m pivot.dataset.audit <folder> --tokenizer <id>`; or regenerate this sheet with `--audit`.")
    if validation and Path(validation).exists():
        v = json.loads(Path(validation).read_text(encoding="utf-8"))
        A("")
        A(f"Simulator validation: verification {'PASS' if v['verification']['passed'] else 'FAIL'}; mean Kendall tau of plan rankings A/B {v['structural_robustness']['mean_kendall_tau']['A_vs_B']}, A/C {v['structural_robustness']['mean_kendall_tau']['A_vs_C']}; top plan of the label ensemble equals top plan under held-out C in {v['structural_robustness']['share_top1_of_AB_ensemble_equals_top1_of_C']:.0%} of scenarios.")
    A("")
    A("## 6. Known limitations and risks")
    for x in rep.get("notes", []):
        A(f"- {x}")
    A("- Fire spread and evacuation are simplified zone-graph models; parameters are plausible, not fitted to real incidents.")
    A("- Reanalysis weather (about 9-25 km grid) smooths local extremes and understates gusts; a 'documented event' day does not reproduce the extreme local winds of that fire.")
    A("- Population is a dasymetric estimate from OSM buildings and a census tag; OSM building coverage is incomplete in some places. Ratios above are the plausibility check.")
    A("- Shelter capacities use OSM tags or defaults per facility type; temporary refuge areas are an assumption added when tagged capacity is small.")
    A("- Ignition location is synthetic; no real fire perimeter or evacuation record is used.")
    A("- Labels are the best plan the search/optimiser found, not a proven optimum; they are tuned to simulator variants A and B.")
    A("- Templated rationales on non-LLM plans are formulaic.")
    A("")
    A("## 7. Distribution, licences and attribution")
    A("Contains data from OpenStreetMap (c) OpenStreetMap contributors, ODbL 1.0; weather from Open-Meteo (CC BY 4.0), derived from ERA5 (Copernicus). Check the terms of each source before redistributing the raw caches or derived worlds.")
    A("")
    A("## 8. Reproduce")
    A("```\npython -m pivot.dataset.build_mix --out data/mix_v2 --workers 10 --tokenizer Qwen/Qwen3-8B\npython -m pivot.dataset.audit data/mix_v2 --tokenizer Qwen/Qwen3-8B\npython -m pivot.sim.validate --scenarios 30 --out data/validation\npython -m pivot.dataset.datasheet data/mix_v2 --validation data/validation/validation_report.json --audit\n```")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--validation", default=None)
    ap.add_argument("--audit", action="store_true")
    a = ap.parse_args()
    text = build_datasheet(a.folder, a.validation, a.audit)
    (Path(a.folder) / "DATASHEET.md").write_text(text, encoding="utf-8")
    print(f"wrote {Path(a.folder) / 'DATASHEET.md'}")


if __name__ == "__main__":
    main()
