#!/usr/bin/env python3
"""Lossless, reproducible converter for Yuxuan's Module D raw_yx_v2 archive.

Inputs (untouched):
  - raw_yx_v2/input.json
  - raw_yx_v2/annotations.json

Outputs:
  - module_d_dual_layer_v1.json              (canonical memoryflow.module_a.v1, compact UTF-8)
  - scoring_only/module_d_extra_meta.json    (isolated host paths, original_line spans, diff log)

Applies ONLY 100% objective/unambiguous schema normalizations:
  1. Merges input.json trajectories + annotations.json into canonical trajectories[].targets.
  2. Unifies trajectory `task_prompt` -> `query` (49 trajectories).
  3. Unifies call `call_index` -> `step_index` (245 calls).
  4. Isolates non-canonical / leaky metadata (`raw_result_path`, `source_dataset`,
     `original_line`, `original_span_start`, `original_span_end`) into `scoring_only/`.
  5. Fixes 16 unambiguous `hop_type` violations (`multi_source_synthesis` -> `direct_extract`
     where every set in `direct_source_sets` has size 1 and cites `tool_return`).
  6. Leaves all calls, visible_unit_ids, unit texts, target texts, strata, is_supported,
     gold_source_sets, and direct_source_sets 100% untouched pending lead review.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_d_pipeline")
RAW_DIR = BASE_DIR / "raw_yx_v2"
OUT_JSON = BASE_DIR / "module_d_dual_layer_v1.json"
META_JSON = BASE_DIR / "scoring_only" / "module_d_extra_meta.json"


def infer_dataset(trajectory_id: str, raw_source_dataset: Any) -> str:
    if raw_source_dataset:
        return str(raw_source_dataset)
    if "deep-research-bench" in trajectory_id:
        return "DeepResearchBench"
    if "browsecomp_plus" in trajectory_id:
        return "BrowseComp-Plus"
    return "unknown"


def main() -> None:
    inp = json.loads((RAW_DIR / "input.json").read_text(encoding="utf-8"))
    ann = json.loads((RAW_DIR / "annotations.json").read_text(encoding="utf-8"))
    ann_map: Dict[str, Dict[str, Any]] = {a["target_id"]: a for a in ann["annotations"]}

    diff_log: Dict[str, Any] = {
        "task_prompt_to_query_trajectories": [],
        "call_index_to_step_index_calls": 0,
        "raw_result_path_isolated_trajectories": [],
        "hop_type_fixes": [],
    }
    traj_extra_meta: Dict[str, Any] = {}
    target_extra_meta: Dict[str, Any] = {}

    out_trajs: List[Dict[str, Any]] = []

    for tr in inp["trajectories"]:
        tid = tr["trajectory_id"]

        # 1. Unify query
        if "query" in tr:
            query_val = tr["query"]
            query_src = "query"
        elif "task_prompt" in tr:
            query_val = tr["task_prompt"]
            query_src = "task_prompt"
            diff_log["task_prompt_to_query_trajectories"].append(tid)
        else:
            raise ValueError(f"Trajectory {tid} missing both query and task_prompt")

        # Record trajectory-level extra metadata
        raw_path = tr.get("raw_result_path")
        if raw_path is not None:
            diff_log["raw_result_path_isolated_trajectories"].append(tid)
        traj_extra_meta[tid] = {
            "raw_source_dataset": tr.get("source_dataset"),
            "inferred_dataset": infer_dataset(tid, tr.get("source_dataset")),
            "query_source_field": query_src,
            "raw_result_path": raw_path,
        }

        # 2. Unify calls (call_index -> step_index), build unit type map
        unit_types: Dict[str, str] = {}
        out_calls: List[Dict[str, Any]] = []
        for idx, c in enumerate(tr["calls"], start=1):
            if "step_index" in c:
                step_idx = c["step_index"]
            elif "call_index" in c:
                step_idx = c["call_index"]
                diff_log["call_index_to_step_index_calls"] += 1
            else:
                step_idx = idx

            new_units = [
                {
                    "unit_id": u["unit_id"],
                    "source_type": u["source_type"],
                    "role": u["role"],
                    "text": u["text"],
                }
                for u in c.get("new_context_units", [])
            ]
            out_units = [
                {
                    "unit_id": u["unit_id"],
                    "source_type": u["source_type"],
                    "role": u["role"],
                    "text": u["text"],
                }
                for u in c.get("output_units", [])
            ]
            for u in new_units + out_units:
                unit_types[u["unit_id"]] = u["source_type"]

            out_calls.append({
                "call_id": c["call_id"],
                "step_index": step_idx,
                "visible_unit_ids": list(c.get("visible_unit_ids", [])),
                "new_context_units": new_units,
                "output_units": out_units,
            })

        # 3. Merge annotated targets & apply objective hop_type fixes
        out_targets: List[Dict[str, Any]] = []
        for t in tr.get("targets", []):
            target_id = t["target_id"]
            if target_id not in ann_map:
                raise KeyError(f"Target {target_id} missing from annotations.json")
            a = ann_map[target_id]

            # Assert lossless alignment between input.json and annotations.json
            for k in ("call_id", "unit_id", "text", "target_role"):
                if t.get(k) != a.get(k):
                    raise ValueError(f"[{target_id}] field {k} mismatch between input.json and annotations.json")
            if a.get("trajectory_id") != tid:
                raise ValueError(f"[{target_id}] trajectory_id mismatch: {a.get('trajectory_id')} != {tid}")

            # Record target-level extra metadata
            target_extra_meta[target_id] = {
                "trajectory_id": tid,
                "call_id": t["call_id"],
                "unit_id": t["unit_id"],
                "original_line": t.get("original_line"),
                "original_span_start": t.get("original_span_start"),
                "original_span_end": t.get("original_span_end"),
                "selection_tier": a.get("annotation_meta", {}).get("selection_tier"),
            }

            # Copy & fix unambiguous hop_type anomalies
            out_hops: List[Dict[str, Any]] = []
            for h in a.get("intermediate_labels", []):
                h_copy = dict(h)
                dsets = h_copy.get("direct_source_sets", [])
                if (
                    h_copy.get("hop_type") == "multi_source_synthesis"
                    and dsets
                    and max(len(ds) for ds in dsets) == 1
                    and all(unit_types.get(u) == "tool_return" for ds in dsets for u in ds)
                ):
                    h_copy["hop_type"] = "direct_extract"
                    diff_log["hop_type_fixes"].append({
                        "target_id": target_id,
                        "hop_id": h_copy["hop_id"],
                        "dst_unit_id": h_copy["dst_unit_id"],
                        "before": "multi_source_synthesis",
                        "after": "direct_extract",
                        "direct_source_sets_count": len(dsets),
                    })
                out_hops.append(h_copy)

            out_targets.append({
                "target_id": target_id,
                "call_id": a["call_id"],
                "unit_id": a["unit_id"],
                "target_role": a["target_role"],
                "text": a["text"],
                "strata": a["strata"],
                "is_supported": a["is_supported"],
                "unsupported_reason": a["unsupported_reason"],
                "intermediate_labels": out_hops,
                "final_labels": dict(a["final_labels"]),
                "annotation_meta": dict(a["annotation_meta"]),
            })

        out_trajs.append({
            "trajectory_id": tid,
            "source_domain": tr["source_domain"],
            "query": query_val,
            "execution_env": dict(tr["execution_env"]),
            "calls": out_calls,
            "targets": out_targets,
        })

    out_doc = {
        "schema_version": "memoryflow.module_a.v1",
        "dataset_split": inp.get("dataset_split", "multiturn_three_source_full"),
        "trajectories": out_trajs,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    META_JSON.parent.mkdir(parents=True, exist_ok=True)

    # Compact UTF-8 (matches DR2-100 clean convention)
    OUT_JSON.write_text(
        json.dumps(out_doc, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    META_JSON.write_text(
        json.dumps(
            {
                "source_archive": "module_a_multiturn_three_source_full_v2.zip",
                "converted_output": str(OUT_JSON),
                "schema_fix_summary": {
                    "task_prompt_to_query_count": len(diff_log["task_prompt_to_query_trajectories"]),
                    "call_index_to_step_index_count": diff_log["call_index_to_step_index_calls"],
                    "raw_result_path_isolated_count": len(diff_log["raw_result_path_isolated_trajectories"]),
                    "hop_type_fixes_count": len(diff_log["hop_type_fixes"]),
                },
                "schema_fix_log": diff_log,
                "trajectory_metadata": traj_extra_meta,
                "target_metadata": target_extra_meta,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    raw_bytes = (RAW_DIR / "input.json").stat().st_size + (RAW_DIR / "annotations.json").stat().st_size
    out_bytes = OUT_JSON.stat().st_size
    print(f"Wrote {OUT_JSON} ({out_bytes:,} bytes / {out_bytes/1024/1024:.2f} MB; raw combined={raw_bytes:,} bytes / {raw_bytes/1024/1024:.2f} MB, delta={(out_bytes-raw_bytes)/raw_bytes*100:+.1f}%)")
    print(f"Wrote {META_JSON} ({META_JSON.stat().st_size:,} bytes)")
    print("Schema fix summary:", json.dumps({
        "task_prompt_to_query": len(diff_log["task_prompt_to_query_trajectories"]),
        "call_index_to_step_index": diff_log["call_index_to_step_index_calls"],
        "raw_result_path_isolated": len(diff_log["raw_result_path_isolated_trajectories"]),
        "hop_type_fixes": len(diff_log["hop_type_fixes"]),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
