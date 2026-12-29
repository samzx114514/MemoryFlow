#!/usr/bin/env python3
"""Pure-CPU Stage 5b: Decoupled MiniCheck-7B FullDoc Gate (P_fulldoc >= 0.5)
on MemoryFlow (Qwen2.5-7B & Qwen3-8B) for WideSearch-80 and ModuleD-100."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path("/data1/songzhengxing_intern_dccv2/mf_main_350_20261219")
SCRIPTS_DIR = BASE_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mf_common import DATA_DIR, PRED_DIR, SCORES_DIR, format_brief_line, run_scorer
from run_final180_243 import compact_rep, score_moduled_breakdowns

DATASETS = [
    ("widesearch80", DATA_DIR / "widesearch_80_gold_v1.json"),
    ("moduled100", DATA_DIR / "module_d_100_gold_v1.json"),
]
THRESH = 0.5


def main() -> None:
    for ds_tag, gold_path in DATASETS:
        t0 = time.perf_counter()
        diag_path = SCORES_DIR / f"minicheck7b_{ds_tag}_diagnostics.json"
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        fd_scores = {str(row["target_id"]): float(row["p_fulldoc"]) for row in diag["diagnostics"]}
        print(f"[Gate] Loaded {len(fd_scores)} FullDoc scores for {ds_tag}", flush=True)

        summary: Dict[str, Any] = {"stage": "gate", "dataset": ds_tag, "threshold": THRESH, "models": {}}
        for mf_key in ("mf_qwen25", "mf_qwen3"):
            summary["models"][mf_key] = {}
            for variant in ("forest_nat", "flat_top5", "flat_top10"):
                src_pred_path = PRED_DIR / f"{mf_key}_{ds_tag}_{variant}.json"
                src_obj = json.loads(src_pred_path.read_text(encoding="utf-8"))
                gated_preds: List[Dict[str, Any]] = []
                n_abstained = 0
                for p in src_obj["predictions"]:
                    tid = str(p["target_id"])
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
                bd = score_moduled_breakdowns(gold_path, out_pred) if ds_tag == "moduled100" else {}
                if bd:
                    (SCORES_DIR / f"{mf_key}_mcgate_{ds_tag}_{variant}_breakdowns.json").write_text(
                        json.dumps(bd, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                summary["models"][mf_key][variant] = {
                    "main": compact_rep(rep),
                    "n_abstained": n_abstained,
                    "breakdowns": bd,
                }

        summary["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
        out_sum = SCORES_DIR / f"mf_mcgate_{ds_tag}_summary.json"
        out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[STAGE gate {ds_tag} DONE] saved {out_sum} in {summary['elapsed_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
