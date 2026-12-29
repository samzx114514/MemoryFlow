#!/usr/bin/env python3
"""Wave 2B Part B: Pure-CPU Decoupled Abstention Gate (MemoryFlow + MiniCheck FullDoc Gate).

Combines saved MemoryFlow (Qwen2.5-7B & Qwen3-8B) attribution predictions with saved
Bespoke-MiniCheck-7B FullDoc verification scores (P_fulldoc >= 0.5, exact same threshold as
MiniCheck Gated) and evaluates under score_module_a.py across all 3 datasets + GenMem-Blind.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

SCRIPTS_DIR = Path("/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mf_common import (
    DATA_DIR,
    PRED_DIR,
    SCORES_DIR,
    format_brief_line,
    run_scorer,
    score_module_b_subdomains,
)

DATASETS = [
    ("genmem100", DATA_DIR / "genmem_100_gold_v1.json", DATA_DIR / "genmem_blind_gold_v1.json"),
    ("dr2_100", DATA_DIR / "dr2_100_gold_v1.json", None),
    ("moduleb150", DATA_DIR / "module_b_150_gold_v1.json", None),
]

THRESH = 0.5


def compact_rep(rep: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "counts": rep["counts"],
        "final_metrics": rep["final_metrics"],
        "intermediate_metrics": rep["intermediate_metrics"],
        "unsupported_metrics": rep["unsupported_metrics"],
    }


def main() -> None:
    t0 = time.perf_counter()
    summary: Dict[str, Any] = {"threshold": THRESH, "models": {}}

    # Load FullDoc probabilities per dataset
    fulldoc_map: Dict[str, Dict[str, float]] = {}
    for ds_tag, _, _ in DATASETS:
        diag_path = SCORES_DIR / f"minicheck7b_{ds_tag}_diagnostics.json"
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        fulldoc_map[ds_tag] = {
            str(row["target_id"]): float(row["p_fulldoc"])
            for row in diag["diagnostics"]
        }
        print(f"[Gate] Loaded {len(fulldoc_map[ds_tag])} FullDoc scores for {ds_tag}", flush=True)

    for mf_key in ("mf_qwen25", "mf_qwen3"):
        summary["models"][mf_key] = {}
        for ds_tag, gold_path, blind_gold_path in DATASETS:
            summary["models"][mf_key][ds_tag] = {}
            fd_scores = fulldoc_map[ds_tag]
            for variant in ("forest_nat", "flat_top5", "flat_top10"):
                src_pred_path = PRED_DIR / f"{mf_key}_{ds_tag}_{variant}.json"
                src_obj = json.loads(src_pred_path.read_text(encoding="utf-8"))
                gated_preds: List[Dict[str, Any]] = []
                n_abstained = 0
                for p in src_obj["predictions"]:
                    tid = str(p["target_id"])
                    if tid not in fd_scores:
                        raise KeyError(f"Missing FullDoc score for {tid} in {ds_tag}")
                    p_fd = fd_scores[tid]
                    sup = p_fd >= THRESH
                    if not sup:
                        n_abstained += 1
                    hops = p.get("intermediate_predicted_hops")
                    gated_preds.append({
                        "target_id": tid,
                        "is_supported": sup,
                        "final_predicted_sources": p["final_predicted_sources"] if sup else [],
                        "intermediate_predicted_hops": (hops if sup else ([] if hops is not None else None)),
                    })

                out_pred = PRED_DIR / f"{mf_key}_mcgate_{ds_tag}_{variant}.json"
                out_eval = SCORES_DIR / f"{mf_key}_mcgate_{ds_tag}_{variant}_eval.json"
                out_meta = dict(
                    src_obj.get("meta", {}),
                    decoupled_gate="Bespoke-MiniCheck-7B FullDoc Gate",
                    gate_threshold=THRESH,
                    n_abstained=n_abstained,
                    variant=f"{variant}_mcgate",
                )
                out_pred.write_text(
                    json.dumps({"meta": out_meta, "predictions": gated_preds}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                rep = run_scorer(gold_path, out_pred, out_eval)
                print(format_brief_line(f"{mf_key}+MCGate {ds_tag} {variant}", rep), flush=True)
                entry = {"main": compact_rep(rep), "n_abstained": n_abstained}

                if blind_gold_path is not None:
                    out_blind_eval = SCORES_DIR / f"{mf_key}_mcgate_genmem_blind_{variant}_eval.json"
                    rep_blind = run_scorer(blind_gold_path, out_pred, out_blind_eval)
                    print(format_brief_line(f"{mf_key}+MCGate genmem_blind {variant}", rep_blind), flush=True)
                    entry["genmem_blind"] = compact_rep(rep_blind)

                if ds_tag == "moduleb150":
                    sub = score_module_b_subdomains(gold_path, out_pred)
                    sub_path = SCORES_DIR / f"{mf_key}_mcgate_moduleb150_{variant}_subdomains.json"
                    sub_path.write_text(json.dumps(sub, ensure_ascii=False, indent=2), encoding="utf-8")
                    entry["subdomains"] = sub

                summary["models"][mf_key][ds_tag][variant] = entry

    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    out_summary = SCORES_DIR / "mf_mcgate_wave2b_summary.json"
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Gate DONE] Saved {out_summary} in {summary['elapsed_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
