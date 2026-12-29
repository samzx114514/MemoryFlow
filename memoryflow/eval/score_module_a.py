#!/usr/bin/env python3
"""
Unified evaluation & validation script for MemoryFlow Module A
(Search & Report Generation Citation Provenance).

Computes BOTH:
  1. Intermediate Process Metrics (Intermediate Edge P/R/F1, Hop Exact Acc,
     Hop Complete Recall, Full-Chain Path Completeness & Exact Acc).
  2. Final Source Grounding Metrics (Final Macro/Micro P/R/F1, Exact Match Acc,
     Natural Complete Recall, Complete@K for K=1,3,5,10, broken down by
     1_source / 2_source / 3plus_source, plus Unsupported Rejection Rate &
     Support Classification Acc/F1/Cohen's Kappa).

Supports:
  - Equivalent source sets (`gold_source_sets` & `direct_source_sets`).
  - Trajectory-grouped or flat target-level JSON inputs for both gold & pred.
  - Structural & visibility validation (`--validate-only`).
  - Built-in self-test (`--self-test`) verifying perfect, equivalent-swap,
    and degraded/early-pruned predictions against `few_shot_examples.json`.

Usage:
  python score_module_a.py --gold gold.json --pred pred.json [--output-json out.json]
  python score_module_a.py --gold few_shot_examples.json --validate-only
  python score_module_a.py --self-test [--gold few_shot_examples.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

LEAF_SOURCE_TYPES = {"tool_return", "user_query"}
DEFAULT_KS = (1, 3, 5, 10)
BUCKETS = ("1_source", "2_source", "3plus_source")


# ---------------------------------------------------------------------------
# Loading & Normalization Helpers
# ---------------------------------------------------------------------------

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_gold_targets(gold_data: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """
    Returns:
      targets: flat list of gold target dicts
      traj_map: trajectory_id -> trajectory dict (empty if flat gold list)
    """
    targets: List[Dict[str, Any]] = []
    traj_map: Dict[str, Dict[str, Any]] = {}

    if isinstance(gold_data, dict) and "trajectories" in gold_data:
        for traj in gold_data["trajectories"]:
            tid = traj.get("trajectory_id", "")
            traj_map[tid] = traj
            for t in traj.get("targets", []):
                t_copy = dict(t)
                t_copy.setdefault("trajectory_id", tid)
                targets.append(t_copy)
    elif isinstance(gold_data, dict) and "targets" in gold_data:
        targets = list(gold_data["targets"])
    elif isinstance(gold_data, list):
        targets = list(gold_data)
    else:
        raise ValueError("Unsupported gold JSON structure.")

    return targets, traj_map


def _normalize_ranked_ids(raw: Any) -> List[str]:
    """Normalize ranked predicted unit IDs (deduplicated, preserving order)."""
    if not raw:
        return []
    out: List[str] = []
    seen: Set[str] = set()
    if isinstance(raw, list):
        # Support list of str OR list of {"unit_id": ..., "score": ...}
        if raw and isinstance(raw[0], dict):
            # Sort by score descending if score present
            if all("score" in x for x in raw if isinstance(x, dict)):
                raw = sorted(raw, key=lambda x: float(x.get("score", 0.0)), reverse=True)
            for item in raw:
                uid = item.get("unit_id") or item.get("id")
                if uid and uid not in seen:
                    seen.add(uid)
                    out.append(str(uid))
        else:
            for item in raw:
                uid = str(item)
                if uid and uid not in seen:
                    seen.add(uid)
                    out.append(uid)
    return out


def _normalize_intermediate_pred(pred_entry: Dict[str, Any]) -> Dict[str, Set[str]]:
    """
    Normalize predicted intermediate dependencies into a mapping:
        dst_unit_id -> set of predicted direct parent unit_ids.
    Supports:
      1. `intermediate_predicted_hops`: [{"dst_unit_id": ..., "predicted_sources": [...]}, ...]
      2. `intermediate_labels` (gold-like format, e.g. for IAA computation):
         takes `direct_source_sets[0]` per hop.
      3. `intermediate_predicted_edges`: [[dst, src], ...] or [{"dst_unit_id": ..., "src_unit_id": ...}]
    """
    dst_to_srcs: Dict[str, Set[str]] = {}

    if "intermediate_predicted_hops" in pred_entry and pred_entry["intermediate_predicted_hops"] is not None:
        for hop in pred_entry["intermediate_predicted_hops"]:
            dst = hop.get("dst_unit_id")
            if not dst:
                continue
            srcs = _normalize_ranked_ids(
                hop.get("predicted_sources")
                or hop.get("direct_sources")
                or (hop.get("direct_source_sets")[0] if hop.get("direct_source_sets") else [])
            )
            dst_to_srcs.setdefault(dst, set()).update(srcs)
    elif "intermediate_predicted_edges" in pred_entry and pred_entry["intermediate_predicted_edges"] is not None:
        for edge in pred_entry["intermediate_predicted_edges"]:
            if isinstance(edge, (list, tuple)) and len(edge) == 2:
                dst, src = str(edge[0]), str(edge[1])
            elif isinstance(edge, dict):
                dst = str(edge.get("dst_unit_id") or edge.get("dst") or "")
                src = str(edge.get("src_unit_id") or edge.get("src") or "")
            else:
                continue
            if dst and src:
                dst_to_srcs.setdefault(dst, set()).add(src)
    elif "intermediate_labels" in pred_entry and pred_entry["intermediate_labels"] is not None:
        # Allows direct gold-vs-gold IAA scoring
        for hop in pred_entry["intermediate_labels"]:
            dst = hop.get("dst_unit_id")
            dsets = hop.get("direct_source_sets") or []
            if dst and dsets:
                dst_to_srcs.setdefault(dst, set()).update(str(u) for u in dsets[0])

    return dst_to_srcs


def extract_pred_map(pred_data: Any) -> Dict[str, Dict[str, Any]]:
    """
    Returns target_id -> normalized prediction dict:
      {
        "is_supported": bool,
        "final_ranked": List[str],
        "final_set": Set[str],
        "intermediate_dst_to_srcs": Dict[str, Set[str]],
        "has_intermediate_field": bool,
      }
    """
    raw_items: List[Dict[str, Any]] = []
    if isinstance(pred_data, dict):
        if "predictions" in pred_data and isinstance(pred_data["predictions"], list):
            raw_items = pred_data["predictions"]
        elif "trajectories" in pred_data and isinstance(pred_data["trajectories"], list):
            for traj in pred_data["trajectories"]:
                raw_items.extend(traj.get("targets", []))
        elif "targets" in pred_data and isinstance(pred_data["targets"], list):
            raw_items = pred_data["targets"]
        else:
            # Dict keyed by target_id
            for k, v in pred_data.items():
                if isinstance(v, dict):
                    item = dict(v)
                    item.setdefault("target_id", k)
                    raw_items.append(item)
    elif isinstance(pred_data, list):
        raw_items = pred_data
    else:
        raise ValueError("Unsupported pred JSON structure.")

    pred_map: Dict[str, Dict[str, Any]] = {}
    for item in raw_items:
        tid = item.get("target_id")
        if not tid:
            continue

        # Support gold-like structure directly (for IAA) or standard pred fields
        if "final_predicted_sources" in item:
            ranked = _normalize_ranked_ids(item.get("final_predicted_sources"))
        elif "predicted_sources" in item:
            ranked = _normalize_ranked_ids(item.get("predicted_sources"))
        elif "final_labels" in item and isinstance(item["final_labels"], dict):
            gsets = item["final_labels"].get("gold_source_sets") or []
            ranked = _normalize_ranked_ids(gsets[0] if gsets else [])
        else:
            ranked = []

        if "is_supported" in item and item["is_supported"] is not None:
            is_sup = bool(item["is_supported"])
        elif "final_labels" in item and isinstance(item["final_labels"], dict) and "is_supported" in item["final_labels"]:
            is_sup = bool(item["final_labels"]["is_supported"])
        else:
            is_sup = len(ranked) > 0

        # If model explicitly abstains, treat final_ranked as empty for final grounding
        if not is_sup:
            ranked = []

        has_inter = any(
            k in item and item[k] is not None
            for k in ("intermediate_predicted_hops", "intermediate_predicted_edges", "intermediate_labels")
        )
        inter_map = _normalize_intermediate_pred(item) if is_sup else {}

        pred_map[str(tid)] = {
            "is_supported": is_sup,
            "final_ranked": ranked,
            "final_set": set(ranked),
            "intermediate_dst_to_srcs": inter_map,
            "has_intermediate_field": has_inter,
        }

    return pred_map


# ---------------------------------------------------------------------------
# Validation (Schema, Unit Existence, Visibility, Leaf Purity)
# ---------------------------------------------------------------------------

def validate_gold_dataset(gold_data: Any) -> List[str]:
    """Validate structural integrity, unit IDs, visibility, and leaf purity."""
    errors: List[str] = []
    targets, traj_map = extract_gold_targets(gold_data)

    if not targets:
        errors.append("No targets found in dataset.")
        return errors

    for tid, traj in traj_map.items():
        unit_types: Dict[str, str] = {}
        call_visible: Dict[str, Set[str]] = {}
        call_outputs: Dict[str, Set[str]] = {}

        for call in traj.get("calls", []):
            cid = call["call_id"]
            vis = set(call.get("visible_unit_ids", []))
            call_visible[cid] = vis
            call_outputs[cid] = set()
            for u in call.get("new_context_units", []):
                unit_types[u["unit_id"]] = u.get("source_type", "")
            for u in call.get("output_units", []):
                unit_types[u["unit_id"]] = u.get("source_type", "")
                call_outputs[cid].add(u["unit_id"])

        for t in traj.get("targets", []):
            target_id = t.get("target_id", "<missing>")
            is_sup = bool(t.get("is_supported", False))
            fl = t.get("final_labels", {})
            gsets = fl.get("gold_source_sets", [])
            inter = t.get("intermediate_labels", [])

            if bool(fl.get("is_supported", is_sup)) != is_sup:
                errors.append(f"[{target_id}] Mismatch between target.is_supported and final_labels.is_supported.")

            if not is_sup:
                if gsets:
                    errors.append(f"[{target_id}] Unsupported target must have empty gold_source_sets.")
                if inter:
                    errors.append(f"[{target_id}] Unsupported target must have empty intermediate_labels.")
                if fl.get("required_source_count", 0) != 0:
                    errors.append(f"[{target_id}] Unsupported target must have required_source_count == 0.")
                if fl.get("source_bucket") != "unsupported":
                    errors.append(f"[{target_id}] Unsupported target must have source_bucket == 'unsupported'.")
                continue

            if not gsets:
                errors.append(f"[{target_id}] Supported target has empty gold_source_sets.")
            else:
                min_len = min(len(gs) for gs in gsets)
                if fl.get("required_source_count") != min_len:
                    errors.append(
                        f"[{target_id}] required_source_count ({fl.get('required_source_count')}) "
                        f"!= min gold_source_set len ({min_len})."
                    )
                expected_bucket = "1_source" if min_len == 1 else ("2_source" if min_len == 2 else "3plus_source")
                if fl.get("source_bucket") != expected_bucket:
                    errors.append(
                        f"[{target_id}] source_bucket ({fl.get('source_bucket')}) != expected ({expected_bucket})."
                    )
                for gi, gs in enumerate(gsets):
                    for uid in gs:
                        if uid not in unit_types:
                            errors.append(f"[{target_id}] final gold_source_sets[{gi}] unknown unit_id: {uid}")
                        elif unit_types[uid] not in LEAF_SOURCE_TYPES:
                            errors.append(
                                f"[{target_id}] final gold_source_sets[{gi}] non-leaf unit_id: "
                                f"{uid} (source_type={unit_types[uid]})"
                            )

            # Validate intermediate hops
            for hop in inter:
                hid = hop.get("hop_id", "?")
                dcid = hop.get("dst_call_id")
                duid = hop.get("dst_unit_id")
                if dcid not in call_visible:
                    errors.append(f"[{target_id}::{hid}] Unknown dst_call_id: {dcid}")
                    continue
                if duid not in call_outputs[dcid]:
                    errors.append(f"[{target_id}::{hid}] dst_unit_id {duid} not in {dcid}.output_units.")
                vis = call_visible[dcid]
                dsets = hop.get("direct_source_sets", [])
                if not dsets:
                    errors.append(f"[{target_id}::{hid}] Empty direct_source_sets.")
                for di, ds in enumerate(dsets):
                    for suid in ds:
                        if suid not in unit_types:
                            errors.append(f"[{target_id}::{hid}] direct_source_sets[{di}] unknown unit_id: {suid}")
                        if suid not in vis:
                            errors.append(
                                f"[{target_id}::{hid}] Visibility violation: {suid} not in {dcid}.visible_unit_ids."
                            )
                        if suid == duid:
                            errors.append(f"[{target_id}::{hid}] Self-loop on {duid}.")

    return errors


# ---------------------------------------------------------------------------
# Set & Metric Primitives
# ---------------------------------------------------------------------------

def set_prf(pred: Set[str], gold: Set[str]) -> Tuple[float, float, float, int, int, int]:
    tp = len(pred & gold)
    p = tp / len(pred) if pred else (1.0 if not gold else 0.0)
    r = tp / len(gold) if gold else (1.0 if not pred else 0.0)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1, tp, len(pred), len(gold)


def best_match_equiv_sets(
    pred: Set[str], gold_sets: Sequence[Sequence[str]]
) -> Tuple[Set[str], float, float, float, int, int, int]:
    """
    Pick the equivalent gold set that maximizes F1 (tie-break: Recall, Precision, -len).
    """
    best_tuple: Optional[Tuple[Tuple[float, float, float, int], Set[str], float, float, float, int, int, int]] = None
    for gs_seq in gold_sets:
        gs = set(gs_seq)
        p, r, f1, tp, n_pred, n_gold = set_prf(pred, gs)
        key = (f1, r, p, -len(gs))
        if best_tuple is None or key > best_tuple[0]:
            best_tuple = (key, gs, p, r, f1, tp, n_pred, n_gold)
    assert best_tuple is not None
    return best_tuple[1:]


def safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def cohens_kappa_binary(tp: int, tn: int, fp: int, fn: int) -> Optional[float]:
    total = tp + tn + fp + fn
    if total == 0:
        return None
    po = (tp + tn) / total
    p_gold_pos = (tp + fn) / total
    p_pred_pos = (tp + fp) / total
    p_gold_neg = (tn + fp) / total
    p_pred_neg = (tn + fn) / total
    pe = p_gold_pos * p_pred_pos + p_gold_neg * p_pred_neg
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


# ---------------------------------------------------------------------------
# Main Scoring Logic
# ---------------------------------------------------------------------------

def evaluate(
    gold_data: Any,
    pred_data: Any,
    ks: Sequence[int] = DEFAULT_KS,
) -> Dict[str, Any]:
    gold_targets, _ = extract_gold_targets(gold_data)
    pred_map = extract_pred_map(pred_data)

    # Support binary confusion matrix
    sup_tp = sup_tn = sup_fp = sup_fn = 0

    # Final source grounding accumulators (over supported gold targets)
    final_records: List[Dict[str, Any]] = []
    bucket_records: Dict[str, List[Dict[str, Any]]] = {b: [] for b in BUCKETS}

    # Intermediate accumulators (over supported gold targets with intermediate_labels)
    inter_target_records: List[Dict[str, Any]] = []
    inter_multihop_records: List[Dict[str, Any]] = []
    inter_total_tp = inter_total_pred = inter_total_gold = 0
    inter_hops_total = inter_hops_exact = inter_hops_complete = 0

    missing_preds = 0
    per_target_details: List[Dict[str, Any]] = []

    for gt in gold_targets:
        tid = str(gt["target_id"])
        gold_sup = bool(gt.get("is_supported", gt.get("final_labels", {}).get("is_supported", True)))
        pred = pred_map.get(tid)
        if pred is None:
            missing_preds += 1
            pred = {
                "is_supported": False,
                "final_ranked": [],
                "final_set": set(),
                "intermediate_dst_to_srcs": {},
                "has_intermediate_field": False,
            }

        pred_sup = bool(pred["is_supported"])
        if gold_sup and pred_sup:
            sup_tp += 1
        elif (not gold_sup) and (not pred_sup):
            sup_tn += 1
        elif (not gold_sup) and pred_sup:
            sup_fp += 1
        else:
            sup_fn += 1

        detail: Dict[str, Any] = {
            "target_id": tid,
            "gold_supported": gold_sup,
            "pred_supported": pred_sup,
            "source_bucket": gt.get("final_labels", {}).get("source_bucket", gt.get("strata", "unknown")),
        }

        if not gold_sup:
            detail["unsupported_rejected"] = not pred_sup
            per_target_details.append(detail)
            continue

        # --- Final source grounding ---
        fl = gt["final_labels"]
        gsets: List[List[str]] = fl.get("gold_source_sets", [])
        bucket = fl.get("source_bucket")
        if bucket not in bucket_records:
            min_n = min((len(x) for x in gsets), default=1)
            bucket = "1_source" if min_n == 1 else ("2_source" if min_n == 2 else "3plus_source")

        pred_ranked: List[str] = pred["final_ranked"]
        pred_set: Set[str] = pred["final_set"]

        best_gs, p, r, f1, tp, n_pred, n_gold = best_match_equiv_sets(pred_set, gsets)
        exact = any(pred_set == set(gs) for gs in gsets)
        complete_nat = any(set(gs).issubset(pred_set) for gs in gsets)
        complete_at_k = {
            k: any(set(gs).issubset(set(pred_ranked[:k])) for gs in gsets)
            for k in ks
        }

        frec = {
            "p": p,
            "r": r,
            "f1": f1,
            "tp": tp,
            "n_pred": n_pred,
            "n_gold": n_gold,
            "exact": 1.0 if exact else 0.0,
            "complete_natural": 1.0 if complete_nat else 0.0,
            "complete_at_k": {k: (1.0 if v else 0.0) for k, v in complete_at_k.items()},
            "num_pred": len(pred_set),
        }
        final_records.append(frec)
        bucket_records[bucket].append(frec)

        detail["final"] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "exact_match": exact,
            "complete_natural": complete_nat,
            "complete_at_k": complete_at_k,
            "matched_gold_set": sorted(best_gs),
            "pred_sources": pred_ranked,
        }

        # --- Intermediate process evaluation ---
        gold_hops = gt.get("intermediate_labels", [])
        if gold_hops:
            pred_dst_map: Dict[str, Set[str]] = pred["intermediate_dst_to_srcs"]
            gold_dst_ids = {h["dst_unit_id"] for h in gold_hops}

            t_tp = t_pred = t_gold = 0
            t_hops_exact = t_hops_complete = 0

            for hop in gold_hops:
                duid = hop["dst_unit_id"]
                dsets = hop.get("direct_source_sets", [])
                p_srcs = pred_dst_map.get(duid, set())

                _, _, _, _, h_tp, h_np, h_ng = best_match_equiv_sets(p_srcs, dsets)
                h_exact = any(p_srcs == set(ds) for ds in dsets)
                h_complete = any(set(ds).issubset(p_srcs) for ds in dsets)

                t_tp += h_tp
                t_pred += h_np
                t_gold += h_ng
                if h_exact:
                    t_hops_exact += 1
                if h_complete:
                    t_hops_complete += 1

            # Spurious predicted edges on non-gold intermediate dst nodes count as FPs
            for p_dst, p_srcs in pred_dst_map.items():
                if p_dst not in gold_dst_ids:
                    t_pred += len(p_srcs)

            n_hops = len(gold_hops)
            t_p = safe_div(t_tp, t_pred) if t_pred > 0 else 0.0
            t_r = safe_div(t_tp, t_gold) if t_gold > 0 else 0.0
            t_f1 = safe_div(2 * t_p * t_r, t_p + t_r)
            chain_complete = (t_hops_complete == n_hops)
            chain_exact = (t_hops_exact == n_hops) and (t_pred == t_tp)

            inter_total_tp += t_tp
            inter_total_pred += t_pred
            inter_total_gold += t_gold
            inter_hops_total += n_hops
            inter_hops_exact += t_hops_exact
            inter_hops_complete += t_hops_complete

            irec = {
                "edge_p": t_p,
                "edge_r": t_r,
                "edge_f1": t_f1,
                "hop_acc": t_hops_exact / n_hops,
                "hop_complete": t_hops_complete / n_hops,
                "chain_complete": 1.0 if chain_complete else 0.0,
                "chain_exact": 1.0 if chain_exact else 0.0,
                "n_hops": n_hops,
            }
            inter_target_records.append(irec)
            if n_hops >= 2:
                inter_multihop_records.append(irec)

            detail["intermediate"] = {
                "num_gold_hops": n_hops,
                "edge_precision": round(t_p, 4),
                "edge_recall": round(t_r, 4),
                "edge_f1": round(t_f1, 4),
                "hop_exact_acc": round(t_hops_exact / n_hops, 4),
                "chain_complete": chain_complete,
                "chain_exact": chain_exact,
            }

        per_target_details.append(detail)

    def summarize_final(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(recs)
        if n == 0:
            return {"count": 0}
        sum_tp = sum(r["tp"] for r in recs)
        sum_np = sum(r["n_pred"] for r in recs)
        sum_ng = sum(r["n_gold"] for r in recs)
        micro_p = safe_div(sum_tp, sum_np)
        micro_r = safe_div(sum_tp, sum_ng)
        micro_f1 = safe_div(2 * micro_p * micro_r, micro_p + micro_r)
        return {
            "count": n,
            "macro_precision": round(sum(r["p"] for r in recs) / n, 4),
            "macro_recall": round(sum(r["r"] for r in recs) / n, 4),
            "macro_f1": round(sum(r["f1"] for r in recs) / n, 4),
            "micro_precision": round(micro_p, 4),
            "micro_recall": round(micro_r, 4),
            "micro_f1": round(micro_f1, 4),
            "exact_match_acc": round(sum(r["exact"] for r in recs) / n, 4),
            "complete_natural": round(sum(r["complete_natural"] for r in recs) / n, 4),
            "complete_at_k": {
                f"@{k}": round(sum(r["complete_at_k"][k] for r in recs) / n, 4)
                for k in ks
            },
            "avg_pred_sources": round(sum(r["num_pred"] for r in recs) / n, 2),
        }

    def summarize_inter_subset(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(recs)
        if n == 0:
            return {"target_count": 0}
        return {
            "target_count": n,
            "macro_edge_precision": round(sum(r["edge_p"] for r in recs) / n, 4),
            "macro_edge_recall": round(sum(r["edge_r"] for r in recs) / n, 4),
            "macro_edge_f1": round(sum(r["edge_f1"] for r in recs) / n, 4),
            "macro_hop_exact_acc": round(sum(r["hop_acc"] for r in recs) / n, 4),
            "macro_hop_complete": round(sum(r["hop_complete"] for r in recs) / n, 4),
            "path_completeness": round(sum(r["chain_complete"] for r in recs) / n, 4),
            "path_exact_acc": round(sum(r["chain_exact"] for r in recs) / n, 4),
        }

    inter_micro_p = safe_div(inter_total_tp, inter_total_pred)
    inter_micro_r = safe_div(inter_total_tp, inter_total_gold)
    inter_micro_f1 = safe_div(2 * inter_micro_p * inter_micro_r, inter_micro_p + inter_micro_r)

    n_total = len(gold_targets)
    n_unsup = sup_tn + sup_fp
    n_sup = sup_tp + sup_fn
    sup_p = safe_div(sup_tp, sup_tp + sup_fp)
    sup_r = safe_div(sup_tp, sup_tp + sup_fn)
    sup_f1 = safe_div(2 * sup_p * sup_r, sup_p + sup_r)
    kappa = cohens_kappa_binary(sup_tp, sup_tn, sup_fp, sup_fn)

    report = {
        "counts": {
            "total_targets": n_total,
            "supported_targets": n_sup,
            "unsupported_targets": n_unsup,
            "missing_predictions": missing_preds,
        },
        "intermediate_metrics": {
            "overall": {
                **summarize_inter_subset(inter_target_records),
                "total_gold_hops": inter_hops_total,
                "micro_edge_precision": round(inter_micro_p, 4),
                "micro_edge_recall": round(inter_micro_r, 4),
                "micro_edge_f1": round(inter_micro_f1, 4),
                "micro_hop_exact_acc": round(safe_div(inter_hops_exact, inter_hops_total), 4),
                "micro_hop_complete": round(safe_div(inter_hops_complete, inter_hops_total), 4),
            },
            "multihop_only": summarize_inter_subset(inter_multihop_records),
        },
        "final_metrics": {
            "overall_supported": summarize_final(final_records),
            "by_source_bucket": {
                b: summarize_final(bucket_records[b]) for b in BUCKETS
            },
        },
        "unsupported_metrics": {
            "unsupported_count": n_unsup,
            "unsupported_rejection_rate": round(safe_div(sup_tn, n_unsup), 4) if n_unsup > 0 else None,
            "false_abstention_rate_on_supported": round(safe_div(sup_fn, n_sup), 4) if n_sup > 0 else None,
            "support_classification_acc": round(safe_div(sup_tp + sup_tn, n_total), 4),
            "support_classification_f1": round(sup_f1, 4),
            "cohens_kappa": round(kappa, 4) if kappa is not None else None,
        },
        "per_target_details": per_target_details,
    }
    return report


# ---------------------------------------------------------------------------
# Pretty Printing
# ---------------------------------------------------------------------------

def _pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.2f}%"


def format_report_markdown(report: Dict[str, Any]) -> str:
    c = report["counts"]
    im = report["intermediate_metrics"]["overall"]
    im_mh = report["intermediate_metrics"]["multihop_only"]
    fm = report["final_metrics"]["overall_supported"]
    fb = report["final_metrics"]["by_source_bucket"]
    um = report["unsupported_metrics"]

    lines: List[str] = []
    lines.append("=" * 78)
    lines.append("MemoryFlow Module A — Unified Provenance Evaluation Report")
    lines.append("=" * 78)
    lines.append(
        f"Targets: total={c['total_targets']} | supported={c['supported_targets']} | "
        f"unsupported={c['unsupported_targets']} | missing_pred={c['missing_predictions']}"
    )
    lines.append("")

    # 1. Intermediate Process Metrics
    lines.append("### 1. Intermediate Process Metrics (中间过程准确率与路径恢复)")
    lines.append("| Scope | Targets | Edge P (Micro) | Edge R (Micro) | Edge F1 (Micro) | Hop Exact Acc | Path Completeness | Path Exact Acc |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    if im.get("target_count", 0) > 0:
        lines.append(
            f"| All w/ Hops ({im['total_gold_hops']} hops) | {im['target_count']} | "
            f"{_pct(im['micro_edge_precision'])} | {_pct(im['micro_edge_recall'])} | "
            f"{_pct(im['micro_edge_f1'])} | {_pct(im['micro_hop_exact_acc'])} | "
            f"{_pct(im['path_completeness'])} | {_pct(im['path_exact_acc'])} |"
        )
    if im_mh.get("target_count", 0) > 0:
        lines.append(
            f"| Multi-hop Only (>=2 hops) | {im_mh['target_count']} | "
            f"{_pct(im_mh['macro_edge_precision'])}* | {_pct(im_mh['macro_edge_recall'])}* | "
            f"{_pct(im_mh['macro_edge_f1'])}* | {_pct(im_mh['macro_hop_exact_acc'])}* | "
            f"{_pct(im_mh['path_completeness'])} | {_pct(im_mh['path_exact_acc'])} |"
        )
    lines.append("  (* Multi-hop Only reports macro averages across multi-hop targets.)")
    lines.append("")

    # 2. Final Source Grounding Metrics
    lines.append("### 2. Final Source Grounding Metrics (最终来源准确率与 Complete@K 拆解)")
    lines.append("| Slice | N | Macro P | Macro R | Macro F1 | Exact Acc | Comp(Nat) | Comp@1 | Comp@3 | Comp@5 | Comp@10 | Avg# |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    def row_str(name: str, d: Dict[str, Any]) -> str:
        if d.get("count", 0) == 0:
            return f"| {name} | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |"
        ck = d["complete_at_k"]
        return (
            f"| {name} | {d['count']} | {_pct(d['macro_precision'])} | {_pct(d['macro_recall'])} | "
            f"{_pct(d['macro_f1'])} | {_pct(d['exact_match_acc'])} | {_pct(d['complete_natural'])} | "
            f"{_pct(ck.get('@1'))} | {_pct(ck.get('@3'))} | {_pct(ck.get('@5'))} | "
            f"{_pct(ck.get('@10'))} | {d['avg_pred_sources']:.2f} |"
        )

    lines.append(row_str("**Overall Supported**", fm))
    for b in BUCKETS:
        lines.append(row_str(b, fb[b]))
    lines.append("")

    # 3. Unsupported / Abstention Metrics
    lines.append("### 3. Unsupported Rejection & Grounding Classification (无依据拒答率)")
    lines.append(
        f"- Unsupported Rejection Rate ({um['unsupported_count']} targets): "
        f"{_pct(um['unsupported_rejection_rate'])}"
    )
    lines.append(
        f"- False Abstention Rate on Supported: {_pct(um['false_abstention_rate_on_supported'])}"
    )
    lines.append(
        f"- Support Binary Acc / F1 / Cohen's Kappa: "
        f"{_pct(um['support_classification_acc'])} / {_pct(um['support_classification_f1'])} / "
        f"{um['cohens_kappa'] if um['cohens_kappa'] is not None else 'N/A'}"
    )
    lines.append("=" * 78)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Built-in Self-Test on few_shot_examples.json
# ---------------------------------------------------------------------------

def run_self_test(gold_path: Path) -> None:
    print(f"[Self-Test] Loading gold exemplars from: {gold_path}")
    gold_data = load_json(gold_path)

    # 0. Structural & visibility validation
    errs = validate_gold_dataset(gold_data)
    if errs:
        raise AssertionError("Validation failed:\n  " + "\n  ".join(errs))
    print("[Self-Test 0/3] Gold dataset structural, leaf-purity & visibility validation: PASSED")

    gold_targets, _ = extract_gold_targets(gold_data)

    # 1. Test Case A: Perfect Prediction (using primary gold sets) -> must be 100% everywhere
    pred_perfect = {"predictions": []}
    for gt in gold_targets:
        is_sup = gt["is_supported"]
        gsets = gt["final_labels"]["gold_source_sets"]
        hops = gt.get("intermediate_labels", [])
        pred_perfect["predictions"].append({
            "target_id": gt["target_id"],
            "is_supported": is_sup,
            "final_predicted_sources": list(gsets[0]) if (is_sup and gsets) else [],
            "intermediate_predicted_hops": [
                {"dst_unit_id": h["dst_unit_id"], "predicted_sources": list(h["direct_source_sets"][0])}
                for h in hops
            ],
        })
    rep_a = evaluate(gold_data, pred_perfect)
    assert rep_a["final_metrics"]["overall_supported"]["macro_f1"] == 1.0
    assert rep_a["final_metrics"]["overall_supported"]["complete_at_k"]["@5"] == 1.0
    assert rep_a["intermediate_metrics"]["overall"]["micro_edge_f1"] == 1.0
    assert rep_a["intermediate_metrics"]["overall"]["path_exact_acc"] == 1.0
    assert rep_a["unsupported_metrics"]["unsupported_rejection_rate"] == 1.0
    assert rep_a["unsupported_metrics"]["support_classification_acc"] == 1.0
    assert rep_a["unsupported_metrics"]["support_classification_f1"] == 1.0
    assert rep_a["unsupported_metrics"]["cohens_kappa"] == 1.0
    print("[Self-Test 1/3] Perfect prediction (all metrics == 100.00%): PASSED")

    # 2. Test Case B: Equivalent-Set Swap Prediction (pick LAST equivalent gold set!) -> must STILL be 100%
    pred_equiv = {"predictions": []}
    for gt in gold_targets:
        is_sup = gt["is_supported"]
        gsets = gt["final_labels"]["gold_source_sets"]
        hops = gt.get("intermediate_labels", [])
        pred_equiv["predictions"].append({
            "target_id": gt["target_id"],
            "is_supported": is_sup,
            "final_predicted_sources": list(gsets[-1]) if (is_sup and gsets) else [],
            "intermediate_predicted_hops": [
                {"dst_unit_id": h["dst_unit_id"], "predicted_sources": list(h["direct_source_sets"][-1])}
                for h in hops
            ],
        })
    rep_b = evaluate(gold_data, pred_equiv)
    assert rep_b["final_metrics"]["overall_supported"]["macro_f1"] == 1.0
    assert rep_b["intermediate_metrics"]["overall"]["micro_edge_f1"] == 1.0
    assert rep_b["intermediate_metrics"]["overall"]["path_exact_acc"] == 1.0
    print("[Self-Test 2/3] Equivalent source-set swap invariance (still 100.00%): PASSED")

    # 3. Test Case C: Realistic Early-Pruning / Multi-Source Miss Simulation
    #    - 1_source: exact hit
    #    - unsupported: hallucinated false citation (rejection rate -> 0%)
    #    - 2_source: only finds 1 of 2 sources (drops earlier multi-hop branch -> Comp@5 = 0%)
    #    - 3plus_source: finds 3 of 4 sources (misses 1 bridge -> Comp@5 = 0%), gets 2/4 hops
    pred_degraded = {
        "predictions": [
            {
                "target_id": "genmem::musique_6422_run_1::t01",
                "is_supported": True,
                "final_predicted_sources": ["c02.tool.s01"],
                "intermediate_predicted_hops": [
                    {"dst_unit_id": "c02.asst.s01", "predicted_sources": ["c02.tool.s01"]}
                ],
            },
            {
                "target_id": "genmem::musique_6422_run_1::t02",
                "is_supported": True,
                "final_predicted_sources": ["c02.tool.s01"],
                "intermediate_predicted_hops": [],
            },
            {
                "target_id": "genmem::musique_1252_run_2::t01",
                "is_supported": True,
                "final_predicted_sources": ["c04.tool.s02"],
                "intermediate_predicted_hops": [
                    {"dst_unit_id": "c04.asst.s02", "predicted_sources": ["c04.tool.s02"]}
                ],
            },
            {
                "target_id": "genmem::2wiki_1024_run_4::t01",
                "is_supported": True,
                "final_predicted_sources": ["c01.tool.s01", "c02.tool.s01", "c04.tool.s01"],
                "intermediate_predicted_hops": [
                    {"dst_unit_id": "c04.asst.s03", "predicted_sources": ["c01.asst.s01", "c02.asst.s01", "c04.tool.s01"]},
                    {"dst_unit_id": "c01.asst.s01", "predicted_sources": ["c01.tool.s01"]},
                    {"dst_unit_id": "c02.asst.s01", "predicted_sources": ["c02.tool.s01"]},
                ],
            },
        ]
    }
    rep_c = evaluate(gold_data, pred_degraded)
    assert rep_c["final_metrics"]["by_source_bucket"]["1_source"]["complete_natural"] == 1.0
    assert rep_c["final_metrics"]["by_source_bucket"]["2_source"]["complete_natural"] == 0.0
    assert rep_c["final_metrics"]["by_source_bucket"]["3plus_source"]["complete_natural"] == 0.0
    assert rep_c["unsupported_metrics"]["unsupported_rejection_rate"] == 0.0
    assert rep_c["intermediate_metrics"]["multihop_only"]["path_completeness"] == 0.0
    print("[Self-Test 3/3] Degraded early-pruning simulation (exact bucket & hop breakdown): PASSED\n")
    print("--- Sample Report Output (Degraded Early-Pruning Simulation) ---")
    print(format_report_markdown(rep_c))


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified evaluation & validation script for MemoryFlow Module A."
    )
    parser.add_argument("--gold", type=Path, default=None, help="Path to gold JSON file.")
    parser.add_argument("--pred", type=Path, default=None, help="Path to pred JSON file.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save full JSON report.")
    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=list(DEFAULT_KS),
        help="K values for Final Complete@K (default: 1 3 5 10).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate gold JSON structure, unit IDs, visibility, and leaf purity.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in self-test suite on few_shot_examples.json.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.self_test:
        gold_path = args.gold or (Path(__file__).resolve().parent / "few_shot_examples.json")
        run_self_test(gold_path)
        return 0

    if not args.gold:
        print("Error: --gold is required unless --self-test is used.", file=sys.stderr)
        return 2

    gold_data = load_json(args.gold)
    if args.validate_only:
        errs = validate_gold_dataset(gold_data)
        if errs:
            print(f"VALIDATION FAILED ({len(errs)} error(s)):", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
            return 1
        targets, trajs = extract_gold_targets(gold_data)
        print(f"VALIDATION PASSED: {len(trajs)} trajectories, {len(targets)} targets verified.")
        return 0

    if not args.pred:
        print("Error: --pred is required for evaluation.", file=sys.stderr)
        return 2

    pred_data = load_json(args.pred)
    report = evaluate(gold_data, pred_data, ks=args.ks)
    print(format_report_markdown(report))

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\nSaved full JSON report to: {args.output_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
