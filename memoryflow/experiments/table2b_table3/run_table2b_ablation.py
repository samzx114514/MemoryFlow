#!/usr/bin/env python3
"""Table 2b: Module 2 Decoupled Forest Ablation across all 350 targets (Qwen2.5-7B-Instruct).

Strictly isolated under /data1/songzhengxing_intern_dccv2/mf_ablation_t2b_t3_20261219/.
Reuses read-only datasets, mf_common, and score_module_a from mf_main_350_20261219/.
Extracts the frozen 5 cross-role Diff Shapley heads once (caching every touched call),
verifies bit-for-bit reproduction of Wave 1 (flat_top5, flat_top10, forest_nat, forest_top10),
and evaluates all orthogonal Module 2 ablation variants cleanly.
"""
from __future__ import annotations

import gc
import gzip
import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

MAIN_SCRIPTS = Path("/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/scripts")
MAIN_DATA = Path("/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/data")
MAIN_SCORES = Path("/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/scores")

if str(MAIN_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(MAIN_SCRIPTS))

from mf_common import (  # type: ignore
    LEAF_SOURCE_TYPES,
    check_gpu_idle_or_fail,
    compute_oproj_sha256,
    format_brief_line,
    index_trajectory,
    load_dataset,
    rank_score_dict,
    run_scorer,
)
from run_memoryflow_wave1 import MemoryFlowScorer  # type: ignore

OUT_BASE = Path("/data1/songzhengxing_intern_dccv2/mf_ablation_t2b_t3_20261219")
PRED_DIR = OUT_BASE / "predictions"
SCORES_DIR = OUT_BASE / "scores"
CACHE_DIR = OUT_BASE / "cache"


def trace_forest_variant(
    root_unit_id: str,
    root_call_id: str,
    unit_map: Dict[str, Dict[str, Any]],
    unit_to_call: Dict[str, str],
    local_scorer: Callable[[str, str], Dict[str, float]],
    *,
    hop_top_k: int = 8,
    hop_rel_floor: float = 0.25,
    max_depth: int = 12,
    leaf_top_k: int = 10,
    leaf_cum_mass: Optional[float] = 0.90,
    leaf_rel_max: Optional[float] = 0.10,
    min_branch_mass: float = 0.01,
    agg_mode: str = "sum",  # "sum" or "max"
) -> Dict[str, Any]:
    """Parameterized Module 2 Forest matching mf_common.trace_forest bit-for-bit on default settings."""
    leaf_scores: Dict[str, float] = {}
    leaf_hit_counts: Dict[str, int] = {}
    intermediate_hops: List[Dict[str, Any]] = []
    queue: deque[Tuple[str, str, float, int]] = deque([(root_unit_id, root_call_id, 1.0, 0)])
    expanded: Set[str] = set()

    while queue:
        dst_uid, dst_cid, mass, depth = queue.popleft()
        if dst_uid in expanded or depth >= max_depth or (depth > 0 and mass < min_branch_mass):
            continue
        expanded.add(dst_uid)

        raw_scores = local_scorer(dst_uid, dst_cid)
        pos_items = [(u, max(0.0, float(s))) for u, s in raw_scores.items() if u != dst_uid and math.isfinite(float(s))]
        pos_items = [(u, s) for u, s in pos_items if s > 0.0]
        if not pos_items:
            finite = [(u, float(s)) for u, s in raw_scores.items() if u != dst_uid and math.isfinite(float(s))]
            if not finite:
                continue
            finite.sort(key=lambda kv: (-kv[1], kv[0]))
            top_f = finite[:hop_top_k]
            mn = min(s for _, s in top_f)
            pos_items = [(u, s - mn + 1e-6) for u, s in top_f]

        pos_items.sort(key=lambda kv: (-kv[1], kv[0]))
        top_score = pos_items[0][1]
        selected = [
            (u, s) for u, s in pos_items[:hop_top_k]
            if s >= hop_rel_floor * top_score
        ]
        if not selected:
            selected = pos_items[:1]

        denom = sum(s for _, s in selected)
        norm_edges = [(u, s / denom) for u, s in selected]

        intermediate_hops.append({
            "dst_unit_id": dst_uid,
            "dst_call_id": dst_cid,
            "predicted_sources": [{"unit_id": u, "score": round(w, 6)} for u, w in norm_edges],
        })

        for src_uid, w in norm_edges:
            u_obj = unit_map.get(src_uid)
            if u_obj is None:
                continue
            contrib = mass * w
            if u_obj.get("source_type") in LEAF_SOURCE_TYPES:
                leaf_hit_counts[src_uid] = leaf_hit_counts.get(src_uid, 0) + 1
                if agg_mode == "sum":
                    leaf_scores[src_uid] = leaf_scores.get(src_uid, 0.0) + contrib
                elif agg_mode == "max":
                    prev = leaf_scores.get(src_uid, 0.0)
                    if contrib > prev:
                        leaf_scores[src_uid] = contrib
                else:
                    raise ValueError(f"Unknown agg_mode: {agg_mode}")
            else:
                src_cid = unit_to_call.get(src_uid)
                if src_cid is not None and src_uid not in expanded:
                    queue.append((src_uid, src_cid, contrib, depth + 1))

    ranked_leaves = rank_score_dict(leaf_scores)
    if ranked_leaves and (leaf_cum_mass is not None or leaf_rel_max is not None):
        total = sum(s for _, s in ranked_leaves)
        top_s = ranked_leaves[0][1]
        kept: List[Tuple[str, float]] = []
        cum = 0.0
        for u, s in ranked_leaves[:leaf_top_k]:
            if leaf_rel_max is not None and kept and s < leaf_rel_max * top_s:
                continue
            kept.append((u, s))
            cum += s / max(total, 1e-12)
            if leaf_cum_mass is not None and cum >= leaf_cum_mass:
                break
        final_ranked = kept
    else:
        final_ranked = ranked_leaves[:leaf_top_k] if leaf_top_k is not None else ranked_leaves

    return {
        "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in final_ranked],
        "all_leaf_scores": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked_leaves],
        "intermediate_predicted_hops": intermediate_hops,
        "leaf_hit_counts": leaf_hit_counts,
        "n_expanded": len(expanded),
    }


# Orthogonal Module 2 variants (all share identical frozen 5-head local_fn!)
FOREST_VARIANTS = {
    # 3a. Narrow greedy 1-best recursion (hard pruning k=1, max-path, no leaf pruning)
    "naive_hard_k1": dict(
        hop_top_k=1, hop_rel_floor=0.0, max_depth=12,
        leaf_top_k=10, leaf_cum_mass=None, leaf_rel_max=None,
        min_branch_mass=0.01, agg_mode="max",
    ),
    # 3b. Narrow hard-pruning recursion (k=2 per hop, max-path, no adaptive leaf pruning, cap 10)
    "naive_hard_k2_noleaf": dict(
        hop_top_k=2, hop_rel_floor=0.25, max_depth=12,
        leaf_top_k=10, leaf_cum_mass=None, leaf_rel_max=None,
        min_branch_mass=0.01, agg_mode="max",
    ),
    # 3c. Narrow hard-pruning recursion (k=2 per hop, max-path, WITH adaptive leaf pruning)
    "naive_hard_k2_lp": dict(
        hop_top_k=2, hop_rel_floor=0.25, max_depth=12,
        leaf_top_k=10, leaf_cum_mass=0.90, leaf_rel_max=0.10,
        min_branch_mass=0.01, agg_mode="max",
    ),
    # 3d. Narrow hard-pruning recursion (k=3 per hop, max-path, WITH adaptive leaf pruning)
    "naive_hard_k3_lp": dict(
        hop_top_k=3, hop_rel_floor=0.25, max_depth=12,
        leaf_top_k=10, leaf_cum_mass=0.90, leaf_rel_max=0.10,
        min_branch_mass=0.01, agg_mode="max",
    ),
    # 4a. Wide exploration only (no leaf pruning, return ALL reached leaves)
    "wide_noleaf_all": dict(
        hop_top_k=8, hop_rel_floor=0.25, max_depth=12,
        leaf_top_k=100000, leaf_cum_mass=None, leaf_rel_max=None,
        min_branch_mass=0.01, agg_mode="sum",
    ),
    # 4b. Wide exploration only (no leaf pruning, cap 10 -> matches Wave 1 forest_top10)
    "wide_noleaf_cap10": dict(
        hop_top_k=8, hop_rel_floor=0.25, max_depth=12,
        leaf_top_k=10, leaf_cum_mass=None, leaf_rel_max=None,
        min_branch_mass=0.01, agg_mode="sum",
    ),
    # 5. Decoupled Forest w/o Path Aggregation (Max-Path Only: wide beam + leaf pruning, max instead of sum)
    "decoupled_maxpath": dict(
        hop_top_k=8, hop_rel_floor=0.25, max_depth=12,
        leaf_top_k=10, leaf_cum_mass=0.90, leaf_rel_max=0.10,
        min_branch_mass=0.01, agg_mode="max",
    ),
    # 6. Full Decoupled Forest (MemoryFlow Default -> bit-for-bit match with Wave 1 forest_nat)
    "full_decoupled_forest": dict(
        hop_top_k=8, hop_rel_floor=0.25, max_depth=12,
        leaf_top_k=10, leaf_cum_mass=0.90, leaf_rel_max=0.10,
        min_branch_mass=0.01, agg_mode="sum",
    ),
}


def extract_metrics(rep: Dict[str, Any]) -> Dict[str, Any]:
    fm = rep["final_metrics"]["overall_supported"]
    fb = rep["final_metrics"]["by_source_bucket"]
    im = rep["intermediate_metrics"]["overall"]
    um = rep["unsupported_metrics"]
    return {
        "p": fm["macro_precision"] * 100.0,
        "r": fm["macro_recall"] * 100.0,
        "f1": fm["macro_f1"] * 100.0,
        "avg_k": fm["avg_pred_sources"],
        "c5": fm["complete_at_k"]["@5"] * 100.0,
        "c10": fm["complete_at_k"]["@10"] * 100.0,
        "b1": fb["1_source"].get("complete_at_k", {}).get("@10", 0.0) * 100.0,
        "b2": fb["2_source"].get("complete_at_k", {}).get("@10", 0.0) * 100.0,
        "b3": fb["3plus_source"].get("complete_at_k", {}).get("@10", 0.0) * 100.0,
        "hop_f1": im["micro_edge_f1"] * 100.0 if im.get("target_count", 0) > 0 else None,
        "path_c": im["path_completeness"] * 100.0 if im.get("target_count", 0) > 0 else None,
        "ur": (um.get("unsupported_rejection_rate") or 0.0) * 100.0,
        "fa": (um.get("false_abstention_rate_on_supported") or 0.0) * 100.0,
    }


def macro3(a: Dict[str, Any], b: Dict[str, Any], c: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k in ("p", "r", "f1", "avg_k", "c5", "c10", "b1", "b2", "b3", "ur", "fa"):
        out[k] = (a[k] + b[k] + c[k]) / 3.0
    if a["hop_f1"] is not None and b["hop_f1"] is not None and c["hop_f1"] is not None:
        out["hop_f1"] = (a["hop_f1"] + b["hop_f1"] + c["hop_f1"]) / 3.0
        out["path_c"] = (a["path_c"] + b["path_c"] + c["path_c"]) / 3.0
    else:
        out["hop_f1"] = None
        out["path_c"] = None
    return out


def run_dataset_ablation(scorer: MemoryFlowScorer, ds_tag: str, gold_path: Path) -> Dict[str, Any]:
    data = load_dataset(gold_path)
    cache_path = CACHE_DIR / f"qwen25_5head_cache_{ds_tag}.pkl.gz"
    loaded_cache = None
    if cache_path.exists():
        print(f"[Cache HIT] Loading {cache_path}", flush=True)
        with gzip.open(cache_path, "rb") as f:
            loaded_cache = pickle.load(f)

    scorer.reset_stats(preserve_call_cache=loaded_cache)
    t0 = time.perf_counter()

    preds_by_variant: Dict[str, List[Dict[str, Any]]] = {
        "m1_flat_top5": [],
        "m1_flat_top10": [],
    }
    for vname in FOREST_VARIANTS:
        preds_by_variant[vname] = []

    convergence_stats = {
        "total_supported_targets": 0,
        "targets_with_any_multipath_leaf": 0,
        "targets_with_gold_multipath_leaf": 0,
        "total_gold_leaves_reached": 0,
        "gold_leaves_reached_via_ge2_paths": 0,
    }

    trajs = data.get("trajectories", [])
    n_trajs = len(trajs)
    for ti, traj in enumerate(trajs, 1):
        unit_map, call_map, unit_to_call = index_trajectory(traj)
        referenced_calls: Set[str] = {
            unit_to_call[u]
            for c in traj.get("calls", [])
            for u in c.get("visible_unit_ids", [])
            if u in unit_to_call
        }
        targets_by_call: Dict[str, Set[str]] = defaultdict(set)
        for t in traj.get("targets", []):
            targets_by_call[t["call_id"]].add(t["unit_id"])

        for target in traj.get("targets", []):
            tid = target["target_id"]
            cid = target["call_id"]
            uid = target["unit_id"]

            def local_fn(dst_uid: str, dst_cid: str) -> Dict[str, float]:
                is_tgt_call = (dst_cid in targets_by_call)
                only_u = targets_by_call[dst_cid] if (is_tgt_call and dst_cid not in referenced_calls) else None
                res = scorer.score_call(traj, dst_cid, unit_map, call_map, only_uids=only_u)
                return res.get(dst_uid, ({}, 0.0))[0]

            # 1 & 2. M1 Flat
            raw = local_fn(uid, cid)
            leaf_only = {u: s for u, s in raw.items() if unit_map.get(u, {}).get("source_type") in LEAF_SOURCE_TYPES}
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

            # 3..6. All Forest Variants (sharing exact scorer.call_cache!)
            for vname, vkwargs in FOREST_VARIANTS.items():
                tr = trace_forest_variant(uid, cid, unit_map, unit_to_call, local_fn, **vkwargs)
                preds_by_variant[vname].append({
                    "target_id": tid,
                    "is_supported": True,
                    "final_predicted_sources": tr["final_predicted_sources"],
                    "intermediate_predicted_hops": tr["intermediate_predicted_hops"],
                })
                if vname == "full_decoupled_forest" and target.get("is_supported", True):
                    convergence_stats["total_supported_targets"] += 1
                    hits = tr["leaf_hit_counts"]
                    if any(c >= 2 for c in hits.values()):
                        convergence_stats["targets_with_any_multipath_leaf"] += 1
                    gold_srcs = set(target.get("gold_source_unit_ids", []))
                    if gold_srcs:
                        reached_gold = [g for g in gold_srcs if g in hits]
                        multi_gold = [g for g in gold_srcs if hits.get(g, 0) >= 2]
                        convergence_stats["total_gold_leaves_reached"] += len(reached_gold)
                        convergence_stats["gold_leaves_reached_via_ge2_paths"] += len(multi_gold)
                        if multi_gold:
                            convergence_stats["targets_with_gold_multipath_leaf"] += 1

        if ti % 10 == 0 or ti == n_trajs:
            print(
                f"[T2b | {ds_tag}] {ti}/{n_trajs} trajs | fwds={scorer.forward_passes} "
                f"cached_calls={len(scorer.call_cache)} t={time.perf_counter()-t0:.1f}s "
                f"peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB",
                flush=True,
            )

    # Save exact 5-head call cache to our isolated cache dir!
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache_path, "wb") as f:
        pickle.dump(scorer.call_cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Cache SAVED] {cache_path} ({len(scorer.call_cache)} calls, {cache_path.stat().st_size/1024/1024:.2f} MiB)", flush=True)

    elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    meta = {
        "dataset": ds_tag,
        "backbone": scorer.model_path,
        "frozen_heads": [list(h) for h in scorer.heads],
        "forward_passes": scorer.forward_passes,
        "cached_calls": len(scorer.call_cache),
        "runtime_seconds": round(elapsed, 3),
        "peak_vram_gib": round(peak_vram, 3),
        "convergence_stats": convergence_stats,
    }

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    ds_scores: Dict[str, Any] = {"meta": meta, "variants": {}}
    if ds_tag == "genmem100":
        ds_scores["blind_variants"] = {}

    for vname, preds in preds_by_variant.items():
        p_out = PRED_DIR / f"t2b_qwen25_{ds_tag}_{vname}.json"
        s_out = SCORES_DIR / f"t2b_qwen25_{ds_tag}_{vname}_eval.json"
        p_out.write_text(json.dumps({"meta": dict(meta, variant=vname), "predictions": preds}, ensure_ascii=False, indent=2), encoding="utf-8")
        rep = run_scorer(gold_path, p_out, s_out)
        print(format_brief_line(f"t2b/{ds_tag}/{vname}", rep), flush=True)
        ds_scores["variants"][vname] = extract_metrics(rep)

        if ds_tag == "genmem100":
            blind_gold = MAIN_DATA / "genmem_blind_gold_v1.json"
            s_blind = SCORES_DIR / f"t2b_qwen25_genmem_blind_{vname}_eval.json"
            rep_b = run_scorer(blind_gold, p_out, s_blind)
            print(format_brief_line(f"t2b/genmem_blind/{vname}", rep_b), flush=True)
            ds_scores["blind_variants"][vname] = extract_metrics(rep_b)

    gc.collect()
    torch.cuda.empty_cache()
    return ds_scores


def verify_wave1_reproduction(all_res: Dict[str, Any]) -> Dict[str, Any]:
    """Compare reproduced flat_top5, flat_top10, wide_noleaf_cap10 (forest_top10), and full_decoupled_forest (forest_nat)
    against Wave 1 official score JSONs."""
    mapping = [
        ("m1_flat_top5", "flat_top5"),
        ("m1_flat_top10", "flat_top10"),
        ("wide_noleaf_cap10", "forest_top10"),
        ("full_decoupled_forest", "forest_nat"),
    ]
    checks = {}
    for t2b_v, w1_v in mapping:
        max_diff = 0.0
        for ds_key, w1_ds in [("genmem_blind", "genmem_blind"), ("genmem100", "genmem100"), ("dr2_100", "dr2_100"), ("moduleb150", "moduleb150")]:
            w1_rep = json.loads((MAIN_SCORES / f"mf_qwen25_{w1_ds}_{w1_v}_eval.json").read_text(encoding="utf-8"))
            w1_m = extract_metrics(w1_rep)
            our_m = all_res["genmem100"]["blind_variants"][t2b_v] if ds_key == "genmem_blind" else all_res[ds_key]["variants"][t2b_v]
            for k in ("p", "r", "f1", "avg_k", "c5", "c10", "b1", "b2", "b3"):
                max_diff = max(max_diff, abs(w1_m[k] - our_m[k]))
            if w1_m["hop_f1"] is not None and our_m["hop_f1"] is not None:
                max_diff = max(max_diff, abs(w1_m["hop_f1"] - our_m["hop_f1"]))
        checks[f"{t2b_v}=={w1_v}"] = round(max_diff, 8)
        print(f"[Wave 1 Bit-Exact Verify] {t2b_v} vs {w1_v}: max_abs_diff = {max_diff:.8f}", flush=True)
    return checks


def main() -> None:
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        gpu_idx = check_gpu_idle_or_fail(7)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        print(f"[Table 2b] Locked strictly idle GPU {gpu_idx}", flush=True)
    else:
        gpu_idx = int(os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0])
        check_gpu_idle_or_fail(gpu_idx)
        print(f"[Table 2b] Verified pre-locked GPU {gpu_idx} is strictly idle", flush=True)

    scorer = MemoryFlowScorer("qwen25")
    print(f"[Table 2b] Loaded Qwen2.5-7B in {scorer.load_seconds:.2f}s | sha256={scorer.sha256_before[:16]}...", flush=True)

    all_res = {}
    for ds_tag, fname in [
        ("genmem100", "genmem_100_gold_v1.json"),
        ("dr2_100", "dr2_100_gold_v1.json"),
        ("moduleb150", "module_b_150_gold_v1.json"),
    ]:
        print(f"\n=== Table 2b: {ds_tag} ===", flush=True)
        all_res[ds_tag] = run_dataset_ablation(scorer, ds_tag, MAIN_DATA / fname)

    sha_after = compute_oproj_sha256(scorer.model)
    assert sha_after == scorer.sha256_before, "CRITICAL: o_proj weights changed!"
    print(f"\n[Table 2b] o_proj SHA-256 verified unchanged: {sha_after}", flush=True)

    checks = verify_wave1_reproduction(all_res)

    # Load Wave 2B MiniCheck Gate (read-only) for completeness in Table 2b
    mcgate = {}
    for ds_key in ("genmem_blind", "genmem100", "dr2_100", "moduleb150"):
        rep = json.loads((MAIN_SCORES / f"mf_qwen25_mcgate_{ds_key}_forest_nat_eval.json").read_text(encoding="utf-8"))
        mcgate[ds_key] = extract_metrics(rep)

    # Aggregate 3-dataset Macro (Blind & Full) for every variant
    variant_order = [
        "m1_flat_top5",
        "m1_flat_top10",
        "naive_hard_k1",
        "naive_hard_k2_noleaf",
        "naive_hard_k2_lp",
        "naive_hard_k3_lp",
        "wide_noleaf_all",
        "wide_noleaf_cap10",
        "decoupled_maxpath",
        "full_decoupled_forest",
    ]
    summary_rows = []
    print("\n=== TABLE 2B SUMMARY (3-DATASET LEAK-FREE MACRO: GenMem-Blind + DR2-100 + ModB-150) ===", flush=True)
    for v in variant_order:
        gb = all_res["genmem100"]["blind_variants"][v]
        g1 = all_res["genmem100"]["variants"][v]
        dr = all_res["dr2_100"]["variants"][v]
        mb = all_res["moduleb150"]["variants"][v]
        m_blind = macro3(gb, dr, mb)
        m_full = macro3(g1, dr, mb)
        summary_rows.append({
            "variant": v,
            "genmem_blind": gb,
            "genmem100": g1,
            "dr2_100": dr,
            "moduleb150": mb,
            "macro_blind": m_blind,
            "macro_full": m_full,
        })
        hf_s = f"{m_blind['hop_f1']:5.2f}%" if m_blind["hop_f1"] is not None else "   —  "
        print(
            f"{v:24s} | GB={gb['f1']:5.2f}% DR2={dr['f1']:5.2f}% MB={mb['f1']:5.2f}% | "
            f"Macro P/R/F1={m_blind['p']:5.2f}/{m_blind['r']:5.2f}/{m_blind['f1']:5.2f}% | "
            f"C@10={m_blind['c10']:5.2f}% (1s={m_blind['b1']:5.1f}/2s={m_blind['b2']:5.1f}/3+s={m_blind['b3']:4.1f}) | "
            f"Hop={hf_s} | Avg#={m_blind['avg_k']:5.2f} | UR/FA={m_blind['ur']:4.1f}/{m_blind['fa']:4.1f}%",
            flush=True,
        )

    m_mc_blind = macro3(mcgate["genmem_blind"], mcgate["dr2_100"], mcgate["moduleb150"])
    m_mc_full = macro3(mcgate["genmem100"], mcgate["dr2_100"], mcgate["moduleb150"])
    summary_rows.append({
        "variant": "full_decoupled_forest_mcgate",
        "genmem_blind": mcgate["genmem_blind"],
        "genmem100": mcgate["genmem100"],
        "dr2_100": mcgate["dr2_100"],
        "moduleb150": mcgate["moduleb150"],
        "macro_blind": m_mc_blind,
        "macro_full": m_mc_full,
    })
    print(
        f"{'full_decoupled_mcgate':24s} | GB={mcgate['genmem_blind']['f1']:5.2f}% DR2={mcgate['dr2_100']['f1']:5.2f}% MB={mcgate['moduleb150']['f1']:5.2f}% | "
        f"Macro P/R/F1={m_mc_blind['p']:5.2f}/{m_mc_blind['r']:5.2f}/{m_mc_blind['f1']:5.2f}% | "
        f"C@10={m_mc_blind['c10']:5.2f}% (1s={m_mc_blind['b1']:5.1f}/2s={m_mc_blind['b2']:5.1f}/3+s={m_mc_blind['b3']:4.1f}) | "
        f"Hop={m_mc_blind['hop_f1']:5.2f}% | Avg#={m_mc_blind['avg_k']:5.2f} | UR/FA={m_mc_blind['ur']:4.1f}/{m_mc_blind['fa']:4.1f}%",
        flush=True,
    )

    out_summary = SCORES_DIR / "table2b_ablation_summary.json"
    out_summary.write_text(
        json.dumps(
            {
                "sha256_verified": sha_after,
                "wave1_reproduction_max_abs_diff": checks,
                "per_dataset_meta": {k: v["meta"] for k, v in all_res.items()},
                "rows": summary_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[Table 2b] Saved master summary to {out_summary}", flush=True)

    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    print("[Table 2b DONE]", flush=True)


if __name__ == "__main__":
    main()
