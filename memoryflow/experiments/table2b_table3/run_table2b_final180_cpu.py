#!/usr/bin/env python3
"""Pure-CPU Table 2b Decoupled Forest Ablation on WideSearch-80 + ModuleD-100
using the saved Qwen2.5-7B 5-head caches (0 GPU usage)."""
from __future__ import annotations

import gzip
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path("/data/pkuiti/songzhengxing_intern/mf_final_180_20261221")
SCRIPTS_DIR = BASE_DIR / "scripts"
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = BASE_DIR / "cache"
PRED_DIR = BASE_DIR / "predictions"
SCORES_DIR = BASE_DIR / "scores"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mf_common import (
    LEAF_SOURCE_TYPES,
    format_brief_line,
    index_trajectory,
    load_dataset,
    rank_score_dict,
    run_scorer,
)
from run_table2b_ablation import FOREST_VARIANTS, extract_metrics, trace_forest_variant

DATASETS = [
    ("widesearch80", DATA_DIR / "widesearch_80_gold_v1.json"),
    ("moduled100", DATA_DIR / "module_d_100_gold_v1.json"),
]


def run_cpu_t2b(ds_tag: str, gold_path: Path) -> Dict[str, Any]:
    cache_path = CACHE_DIR / f"qwen25_5head_cache_{ds_tag}.pkl.gz"
    with gzip.open(cache_path, "rb") as f:
        call_cache = pickle.load(f)
    print(f"[T2b CPU] Loaded {cache_path} ({len(call_cache)} calls)", flush=True)

    data = load_dataset(gold_path)
    preds_by_variant: Dict[str, List[Dict[str, Any]]] = {
        "m1_flat_top5": [],
        "m1_flat_top10": [],
        **{v: [] for v in FOREST_VARIANTS},
    }
    conv = {
        "total_supported_targets": 0,
        "targets_with_any_multipath_leaf": 0,
        "targets_with_gold_multipath_leaf": 0,
        "total_gold_leaves_reached": 0,
        "gold_leaves_reached_via_ge2_paths": 0,
    }
    missing_calls = 0

    for traj in data.get("trajectories", []):
        traj_id = traj["trajectory_id"]
        unit_map, call_map, unit_to_call = index_trajectory(traj)
        for target in traj.get("targets", []):
            tid = target["target_id"]
            cid = target["call_id"]
            uid = target["unit_id"]

            def local_fn(dst_uid: str, dst_cid: str) -> Dict[str, float]:
                nonlocal missing_calls
                cdict = call_cache.get((traj_id, dst_cid))
                if cdict is None:
                    missing_calls += 1
                    return {}
                return cdict.get(dst_uid, ({}, 0.0))[0]

            raw = local_fn(uid, cid)
            leaf_only = {
                u: s for u, s in raw.items()
                if unit_map.get(u, {}).get("source_type") in LEAF_SOURCE_TYPES
            }
            ranked_flat = rank_score_dict(leaf_only)
            preds_by_variant["m1_flat_top5"].append({
                "target_id": tid,
                "is_supported": True,
                "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked_flat[:5]],
                "intermediate_predicted_hops": None,
            })
            preds_by_variant["m1_flat_top10"].append({
                "target_id": tid,
                "is_supported": True,
                "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked_flat[:10]],
                "intermediate_predicted_hops": None,
            })

            for vname, kwargs in FOREST_VARIANTS.items():
                tr = trace_forest_variant(uid, cid, unit_map, unit_to_call, local_fn, **kwargs)
                preds_by_variant[vname].append({
                    "target_id": tid,
                    "is_supported": True,
                    "final_predicted_sources": tr["final_predicted_sources"],
                    "intermediate_predicted_hops": tr["intermediate_predicted_hops"],
                })
                if vname == "full_decoupled_forest" and target.get("is_supported", True):
                    conv["total_supported_targets"] += 1
                    hits = tr["leaf_hit_counts"]
                    if any(c >= 2 for c in hits.values()):
                        conv["targets_with_any_multipath_leaf"] += 1
                    gold_leaves = {
                        u for gs in target.get("final_labels", {}).get("gold_source_sets", [])
                        for u in gs
                    }
                    gold_multi = False
                    for gl in gold_leaves:
                        if gl in hits:
                            conv["total_gold_leaves_reached"] += 1
                            if hits[gl] >= 2:
                                conv["gold_leaves_reached_via_ge2_paths"] += 1
                                gold_multi = True
                    if gold_multi:
                        conv["targets_with_gold_multipath_leaf"] += 1

    print(f"[T2b CPU {ds_tag}] missing_calls={missing_calls} | conv={conv}", flush=True)
    results: Dict[str, Any] = {}
    for vname, preds in preds_by_variant.items():
        p_out = PRED_DIR / f"t2b_qwen25_{ds_tag}_{vname}.json"
        s_out = SCORES_DIR / f"t2b_qwen25_{ds_tag}_{vname}_eval.json"
        p_out.write_text(
            json.dumps({"meta": {"variant": vname, "dataset": ds_tag}, "predictions": preds}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        rep = run_scorer(gold_path, p_out, s_out)
        print(format_brief_line(f"T2b/{ds_tag}/{vname}", rep), flush=True)
        results[vname] = extract_metrics(rep)

    # Bit-exact check against Stage 1 mf_qwen25 evals
    parity = {}
    for t2b_v, s1_v in [
        ("m1_flat_top5", "flat_top5"),
        ("m1_flat_top10", "flat_top10"),
        ("wide_noleaf_cap10", "forest_top10"),
        ("full_decoupled_forest", "forest_nat"),
    ]:
        s1_rep = json.loads((SCORES_DIR / f"mf_qwen25_{ds_tag}_{s1_v}_eval.json").read_text(encoding="utf-8"))
        s1_m = extract_metrics(s1_rep)
        diff = max(abs(results[t2b_v][k] - s1_m[k]) for k in ("p", "r", "f1", "c10"))
        parity[t2b_v] = round(diff, 8)
    print(f"[T2b Parity {ds_tag}] max_abs_diff={parity}", flush=True)
    return {"variants": results, "convergence": conv, "missing_calls": missing_calls, "parity_max_diff": parity}


def main() -> None:
    t0 = time.perf_counter()
    out = {"datasets": {}}
    for ds_tag, gpath in DATASETS:
        out["datasets"][ds_tag] = run_cpu_t2b(ds_tag, gpath)
    out["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    out_path = SCORES_DIR / "table2b_final180_summary.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[T2b CPU DONE] saved {out_path} in {out['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
