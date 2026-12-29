#!/usr/bin/env python3
"""Zero-leakage structural & schema validator for DeepSeek Harness annotation outputs.

Usage:
    python validate_output.py --input calib_15_blind_input.json --pred output/deepseek_calib_15.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple


LEAF_ROLES = {"tool", "tool_return", "user", "user_query"}
ASST_ROLES = {"assistant", "intermediate_assistant", "final_assistant"}
VALID_STRATA = {"1_source", "2_source", "3plus_source", "unsupported"}
VALID_HOP_TYPES = {
    "direct_extract",
    "paraphrase_rewrite",
    "multi_source_synthesis",
    "carry_forward",
}


def load_json_tolerant(path: Path) -> Any:
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return json.loads(text)


def extract_annotations(pred_obj: Any) -> List[Dict[str, Any]]:
    if isinstance(pred_obj, list):
        return pred_obj
    if isinstance(pred_obj, dict):
        if isinstance(pred_obj.get("annotations"), list):
            return pred_obj["annotations"]
        if isinstance(pred_obj.get("batches"), list):
            out: List[Dict[str, Any]] = []
            for b in pred_obj["batches"]:
                out.extend(b.get("annotations", []))
            return out
        if isinstance(pred_obj.get("trajectories"), list):
            out = []
            for tr in pred_obj["trajectories"]:
                for t in tr.get("targets", tr.get("target_units", [])):
                    item = dict(t)
                    item.setdefault("trajectory_id", tr.get("trajectory_id"))
                    out.append(item)
            return out
    raise ValueError("Unsupported prediction JSON structure. Expected {'annotations': [...]} or list.")


def expected_bucket(count: int, is_supported: bool) -> str:
    if not is_supported or count == 0:
        return "unsupported"
    if count == 1:
        return "1_source"
    if count == 2:
        return "2_source"
    return "3plus_source"


def validate(input_path: Path, pred_path: Path) -> Tuple[List[str], Dict[str, Any]]:
    blind = load_json_tolerant(input_path)
    pred_obj = load_json_tolerant(pred_path)
    annots = extract_annotations(pred_obj)

    trajs: Dict[str, Dict[str, Any]] = {
        tr["trajectory_id"]: tr for tr in blind["trajectories"]
    }
    expected_targets: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for tr in blind["trajectories"]:
        tid_traj = tr["trajectory_id"]
        for t in tr.get("targets", tr.get("target_units", [])):
            expected_targets[t["target_id"]] = (tid_traj, t)

    errors: List[str] = []
    seen_tids: Set[str] = set()
    strata_counts: Dict[str, int] = {}

    for idx, a in enumerate(annots):
        tid = a.get("target_id")
        if not tid:
            errors.append(f"[item {idx}] Missing target_id")
            continue
        if tid in seen_tids:
            errors.append(f"[{tid}] Duplicate target_id")
            continue
        seen_tids.add(tid)

        if tid not in expected_targets:
            errors.append(f"[{tid}] Unknown target_id (not in blind input)")
            continue

        exp_traj_id, exp_t = expected_targets[tid]
        traj_id = a.get("trajectory_id")
        if traj_id != exp_traj_id:
            errors.append(f"[{tid}] trajectory_id mismatch: got {traj_id!r}, expected {exp_traj_id!r}")

        for key in ("call_id", "unit_id"):
            if a.get(key) != exp_t.get(key):
                errors.append(f"[{tid}] {key} mismatch: got {a.get(key)!r}, expected {exp_t.get(key)!r}")

        tr = trajs[exp_traj_id]
        call_order = {c["call_id"]: i for i, c in enumerate(tr["calls"])}
        unit_info: Dict[str, Tuple[str, str, str]] = {}
        for c in tr["calls"]:
            cid = c["call_id"]
            for u in c.get("new_context_units", []):
                unit_info[u["unit_id"]] = (cid, u["role"], "input")
            for u in c.get("output_units", []):
                unit_info[u["unit_id"]] = (cid, u["role"], "output")

        strata = a.get("strata")
        if strata not in VALID_STRATA:
            errors.append(f"[{tid}] Invalid strata: {strata!r}")
        else:
            strata_counts[strata] = strata_counts.get(strata, 0) + 1

        fl = a.get("final_labels")
        if not isinstance(fl, dict):
            errors.append(f"[{tid}] Missing or non-dict final_labels")
            continue

        is_sup = a.get("is_supported")
        fl_sup = fl.get("is_supported")
        if not isinstance(is_sup, bool) or not isinstance(fl_sup, bool) or is_sup != fl_sup:
            errors.append(f"[{tid}] is_supported mismatch between top-level ({is_sup!r}) and final_labels ({fl_sup!r})")
            continue

        hops = a.get("intermediate_labels")
        if not isinstance(hops, list):
            errors.append(f"[{tid}] intermediate_labels must be a list")
            hops = []

        g_sets = fl.get("gold_source_sets")
        if not isinstance(g_sets, list):
            errors.append(f"[{tid}] final_labels.gold_source_sets must be a list")
            g_sets = []

        if not is_sup:
            if hops:
                errors.append(f"[{tid}] Unsupported target must have empty intermediate_labels (got {len(hops)})")
            if g_sets:
                errors.append(f"[{tid}] Unsupported target must have empty gold_source_sets (got {len(g_sets)})")
            if strata != "unsupported" or fl.get("source_bucket") != "unsupported":
                errors.append(f"[{tid}] Unsupported target must have strata & source_bucket == 'unsupported'")
            if fl.get("required_source_count", 0) != 0:
                errors.append(f"[{tid}] Unsupported target must have required_source_count == 0")
            continue

        # Supported target checks
        if not hops:
            errors.append(f"[{tid}] Supported target must have at least 1 hop in intermediate_labels")
        if not g_sets:
            errors.append(f"[{tid}] Supported target must have at least 1 set in final_labels.gold_source_sets")

        traced_dsts: Set[str] = set()
        hop_referenced_assts: Set[str] = set()
        root_traced = False

        for h_i, h in enumerate(hops):
            dst_c = h.get("dst_call_id")
            dst_u = h.get("dst_unit_id")
            if dst_u == exp_t.get("unit_id") and dst_c == exp_t.get("call_id"):
                root_traced = True
            if dst_u not in unit_info:
                errors.append(f"[{tid}] hop[{h_i}] unknown dst_unit_id: {dst_u!r}")
                continue
            traced_dsts.add(dst_u)
            if unit_info[dst_u][0] != dst_c:
                errors.append(f"[{tid}] hop[{h_i}] dst_call_id {dst_c!r} != actual call {unit_info[dst_u][0]!r} for {dst_u}")
            dst_idx = call_order.get(dst_c, -1)

            htype = h.get("hop_type")
            if htype not in VALID_HOP_TYPES:
                errors.append(f"[{tid}] hop[{h_i}] invalid hop_type: {htype!r}")

            d_sets = h.get("direct_source_sets")
            if not isinstance(d_sets, list) or not d_sets:
                errors.append(f"[{tid}] hop[{h_i}] direct_source_sets must be a non-empty list of lists")
                continue

            for s_i, s in enumerate(d_sets):
                if not isinstance(s, list) or not s:
                    errors.append(f"[{tid}] hop[{h_i}] direct_source_sets[{s_i}] must be a non-empty list")
                    continue
                if len(set(s)) != len(s):
                    errors.append(f"[{tid}] hop[{h_i}] duplicate unit_id inside direct_source_sets[{s_i}]: {s}")
                for uid in s:
                    if uid not in unit_info:
                        errors.append(f"[{tid}] hop[{h_i}] unknown source unit_id: {uid!r}")
                        continue
                    uc, urole, utype = unit_info[uid]
                    uidx = call_order[uc]
                    if utype == "input" and uidx > dst_idx:
                        errors.append(f"[{tid}] hop[{h_i}] VISIBILITY VIOLATION: future input {uid} ({uc}) cited at {dst_c}")
                    if utype == "output" and uidx >= dst_idx:
                        errors.append(f"[{tid}] hop[{h_i}] VISIBILITY VIOLATION: same/future output {uid} ({uc}) cited at {dst_c}")
                    if urole in ASST_ROLES:
                        hop_referenced_assts.add(uid)

        if hops and not root_traced:
            errors.append(f"[{tid}] No hop in intermediate_labels has dst_unit_id == target unit_id ({exp_t.get('unit_id')})")

        untraced = hop_referenced_assts - traced_dsts
        for u_asst in sorted(untraced):
            errors.append(f"[{tid}] TRACE INCOMPLETE: intermediate assistant {u_asst} cited as parent but never traced further to leaves")

        # BFS hop_depth check (root target = depth 1; parallel parents from depth d share depth d+1)
        if hops and root_traced:
            root_uid = exp_t.get("unit_id")
            adj: Dict[str, Set[str]] = {}
            for h in hops:
                du = h.get("dst_unit_id")
                if not du:
                    continue
                parents: Set[str] = set()
                for s in h.get("direct_source_sets") or []:
                    for uid in s:
                        if uid in unit_info and unit_info[uid][1] in ASST_ROLES:
                            parents.add(uid)
                adj[du] = adj.get(du, set()) | parents
            bfs_depth: Dict[str, int] = {root_uid: 1}
            queue = [root_uid]
            while queue:
                cur = queue.pop(0)
                for nxt in adj.get(cur, set()):
                    if nxt not in bfs_depth:
                        bfs_depth[nxt] = bfs_depth[cur] + 1
                        queue.append(nxt)
            for h_i, h in enumerate(hops):
                du = h.get("dst_unit_id")
                hd = h.get("hop_depth")
                if du in bfs_depth and hd != bfs_depth[du]:
                    errors.append(
                        f"[{tid}] hop[{h_i}] ({du}) hop_depth={hd} != BFS depth {bfs_depth[du]} "
                        f"(parallel assistant parents from same hop share the same hop_depth)"
                    )

        # Leaf purity & count consistency
        valid_set_lens: List[int] = []
        for s_i, s in enumerate(g_sets):
            if not isinstance(s, list) or not s:
                errors.append(f"[{tid}] gold_source_sets[{s_i}] must be a non-empty list")
                continue
            if len(set(s)) != len(s):
                errors.append(f"[{tid}] duplicate unit_id inside gold_source_sets[{s_i}]: {s}")
            valid_set_lens.append(len(s))
            for uid in s:
                if uid not in unit_info:
                    errors.append(f"[{tid}] unknown leaf unit_id: {uid!r}")
                else:
                    _, urole, _ = unit_info[uid]
                    if urole not in LEAF_ROLES:
                        errors.append(f"[{tid}] LEAF PURITY VIOLATION: {uid} has role {urole!r}, must be tool/user leaf")

        if valid_set_lens:
            min_len = min(valid_set_lens)
            req_cnt = fl.get("required_source_count")
            if req_cnt != min_len:
                errors.append(f"[{tid}] required_source_count={req_cnt} != min(len(gold_source_sets))={min_len}")
            exp_bkt = expected_bucket(min_len, True)
            if fl.get("source_bucket") != exp_bkt:
                errors.append(f"[{tid}] source_bucket={fl.get('source_bucket')!r} != expected {exp_bkt!r}")
            if strata != exp_bkt:
                errors.append(f"[{tid}] strata={strata!r} != expected {exp_bkt!r}")

    missing = sorted(set(expected_targets.keys()) - seen_tids)
    for m in missing:
        errors.append(f"[{m}] MISSING target annotation")

    summary = {
        "expected_targets": len(expected_targets),
        "annotated_targets": len(seen_tids),
        "missing_targets": len(missing),
        "strata_counts": strata_counts,
        "error_count": len(errors),
    }
    return errors, summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate MemoryFlow Module A Harness annotation output.")
    ap.add_argument("--input", required=True, type=Path, help="Path to blind input JSON (e.g. calib_15_blind_input.json)")
    ap.add_argument("--pred", required=True, type=Path, help="Path to annotation output JSON")
    args = ap.parse_args()

    errors, summary = validate(args.input, args.pred)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if errors:
        print(f"\nFAIL: {len(errors)} structural/schema error(s) found:")
        for e in errors[:50]:
            print("  -", e)
        if len(errors) > 50:
            print(f"  ... ({len(errors) - 50} more errors omitted)")
        sys.exit(1)
    print(f"\nPASS: 0 errors across {summary['annotated_targets']}/{summary['expected_targets']} targets!")


if __name__ == "__main__":
    main()
