#!/usr/bin/env python3
"""
Closed-loop Skill Calibration Evaluation & Diff Diagnostics Engine for MemoryFlow Module A
(GPT 6.3 Astra vs. DeepSeek + ANNOTATION_SKILL.md on 15 unseen calibration targets).

Zero third-party dependencies (Python stdlib + sibling `score_module_a.py`).

Core Capabilities:
  1. Batch Merger (`--merge-dir` or `--gpt63-dir` / `--deepseek-dir`):
     Merges batched chat/API outputs (JSON, markdown-fenced JSON, or JSONL checkpoints)
     into unified target maps and reconstructed `memoryflow.module_a.v1` datasets.
  2. Structural Hard Check (via `score_module_a.validate_gold_dataset`):
     JSON/missing checks, unknown ID checks, visibility violations, leaf purity violations,
     and schema consistency checks.
  3. Ground-Truth Benchmarking against `calib_15_human_final_gold.json`:
     Measures both GPT 6.3 Astra's own true quality and DeepSeek's true quality
     (Final Macro/Micro F1, Exact Acc, Complete@K, 1/2/3+ bucket breakdown,
     Unsupported Rejection Rate, Cohen's Kappa).
  4. Strong-Model Alignment (DeepSeek vs. GPT 6.3 Astra as Reference):
     Computes Intermediate Edge P/R/F1, Hop Exact Acc, Path Completeness / Exact Acc
     (overall & multi-hop only), plus Final F1 & Support Kappa.
  5. 6-Category Automated Error Taxonomy & Diff Report (`iteration_diff_report.md`):
     (1) Format/ID/Visibility errors
     (2) Non-leaf assistant leaked into final_labels
     (3) Missed equivalent webpage source sets
     (4) Multi-source under-citation / over-citation
     (5) Intermediate hop truncation / layer skipping / parent mismatch
     (6) Support vs. unsupported misjudgment
     Plus side-by-side target diff cards & prioritized `ANNOTATION_SKILL.md` edit recommendations.
  6. Optional 3rd-Party LLM-as-a-Judge Prompt Generator (`--emit-judge-prompts`):
     Emits compact blind A/B adjudication cards for all GPT 6.3 vs. DeepSeek disagreements.
  7. Built-in `--self-test` using realistic synthetic `gpt63_mock` and `deepseek_mock`.

Examples:
  # Self-test end-to-end pipeline with synthetic mocks:
  python evaluate_skill_iteration.py --self-test

  # Standalone merge of GPT 6.3 Astra 3-batch outputs:
  python evaluate_skill_iteration.py --merge-dir runs/gpt63_astra --merge-out runs/gpt63_merged.json

  # Full closed-loop evaluation & diff report (iter1):
  python evaluate_skill_iteration.py \
    --gpt63-dir runs/gpt63_astra \
    --deepseek-pred runs/deepseek_iter1_merged.json \
    --out-dir reports/iter1 \
    --emit-judge-prompts
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import random
import re
import shutil
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PIPELINE_DIR = SCRIPT_DIR.parent
DEFAULT_GOLD = SCRIPT_DIR / "calib_15_human_final_gold.json"

if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from score_module_a import (  # noqa: E402
    BUCKETS,
    LEAF_SOURCE_TYPES,
    best_match_equiv_sets,
    evaluate as score_evaluate,
    extract_gold_targets,
    validate_gold_dataset,
)

ERROR_CATEGORIES: List[Tuple[str, str, str]] = [
    ("E1_format_or_id", "① 格式/ID/可见性报错", "JSON解析失败、漏标目标、引用不存在ID、违反前缀可见性或桶字段不一致"),
    ("E2_leaf_purity", "② 叶子混入中间助手句", "final_labels.gold_source_sets 中混入 intermediate_assistant / final_assistant"),
    ("E3_missed_equiv_sets", "③ 漏标等价网页组", "同一事实有多个等价来源但漏写等价组（或将等价重复句误塞进同一组）"),
    ("E4_multi_source_count", "④ 多来源少标/多标", "有依据目标上遗漏互补来源（召回不足）或混入冗余干扰句（精度不足）"),
    ("E5_intermediate_hop_gap", "⑤ 中间跳漏追或跳层", "未将中间助手节点追到底、跳过中间助手直接连叶子，或中间跳父节点分歧"),
    ("E6_support_misjudgment", "⑥ 有据/无据误判", "无依据目标强行强编来源（未拒答）或有依据目标误拒答"),
]

SKILL_PATCH_GUIDE: Dict[str, Tuple[str, str]] = {
    "E1_format_or_id": (
        "二、统一 JSON 格式 & 四、System Prompt",
        "强化输出自检清单：明确 `dst_call_id=call_k` 严禁引用同轮 `c{kk}.asst.*` 或未来轮次；补充 `required_source_count == min(len(set))` 与 `source_bucket == strata` 的强约束示例。",
    ),
    "E2_leaf_purity": (
        "一、两层标签 & 三、第4步收敛最终来源",
        "在 System Prompt 与步骤 4 加粗硬规则：`final_labels.gold_source_sets` 仅允许 `*.tool.*` 或 `u00.user.*`，输出前显式扫描剔除所有 `*.asst.*` 并替换为其上游叶子来源。",
    ),
    "E3_missed_equiv_sets": (
        "三、5 条常用边界规则（重复网页）& Few-shot",
        "增加“等价源扫描步骤”：收敛完主叶子集合后，强制按实体/事实回扫全轨迹所有可见 `tool_return`，将表述同一事实的替代网页展开为 `gold_source_sets` 独立组合，并强调**禁止**把重复网页塞入同一子集。",
    ),
    "E4_multi_source_count": (
        "三、第4步删去测试 & 5 条边界规则（简单比较/标题正文）",
        "强化“原子事实拆解 + 删去测试”：要求在 `provenance_summary` 中先列出目标句的每个原子事实槽位（实体 A、属性 A、实体 B、属性 B），逐槽位绑定 1 条最小充分叶子句，防止多跳漏桥接句或顺手带入无关检索结果。",
    ),
    "E5_intermediate_hop_gap": (
        "三、第3步逆向标中间跳 & System Prompt",
        "明确“中间队列追到底”算法：维护待追溯队列，只要某跳 `direct_source_sets` 引用了前序 `cXX.asst.sYY`，必须将其入队并生成 `hop_depth+1` 的新 hop，直到队列中不再有未展开的助手句；若目标句明显承接前序助手总结，优先先连最近助手总结再回溯叶子，避免一步跳层。",
    ),
    "E6_support_misjudgment": (
        "三、第3步首判 & 5 条边界规则（半真半假混合句）",
        "将“无依据核验”前置为 Step 0：要求模型逐条核对目标句中所有专有名词、数字、昵称、临床/工程建议是否在上游 `visible_unit_ids` 明确出现；哪怕仅 1 处依赖模型参数常识或未检索外推，立即整句判 `is_supported: false`。",
    ),
}


# ---------------------------------------------------------------------------
# Robust JSON / Batch Loading & Merging
# ---------------------------------------------------------------------------

def _strip_json_fences(raw_text: str) -> str:
    txt = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*\n(.*?)\n```", txt, re.DOTALL)
    if fence:
        txt = fence.group(1).strip()
    # Find outermost {...} or [...]
    obj_s, obj_e = txt.find("{"), txt.rfind("}")
    arr_s, arr_e = txt.find("["), txt.rfind("]")
    if obj_s >= 0 and (arr_s < 0 or obj_s < arr_s) and obj_e > obj_s:
        return txt[obj_s : obj_e + 1]
    if arr_s >= 0 and arr_e > arr_s:
        return txt[arr_s : arr_e + 1]
    return txt


def _extract_annotations_from_obj(data: Any) -> List[Dict[str, Any]]:
    """Extract target annotation dicts from any supported wrapper format."""
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict) and x.get("target_id")]
    if not isinstance(data, dict):
        return []
    if "annotations" in data and isinstance(data["annotations"], list):
        return [x for x in data["annotations"] if isinstance(x, dict) and x.get("target_id")]
    if "predictions" in data and isinstance(data["predictions"], list):
        return [x for x in data["predictions"] if isinstance(x, dict) and x.get("target_id")]
    if "trajectories" in data and isinstance(data["trajectories"], list):
        out: List[Dict[str, Any]] = []
        for tr in data["trajectories"]:
            tid = tr.get("trajectory_id")
            for t in tr.get("targets", []):
                if isinstance(t, dict) and t.get("target_id"):
                    item = copy.deepcopy(t)
                    if tid:
                        item.setdefault("trajectory_id", tid)
                    out.append(item)
        return out
    if "targets" in data and isinstance(data["targets"], list):
        return [x for x in data["targets"] if isinstance(x, dict) and x.get("target_id")]
    if "target_id" in data:
        return [data]
    return []


def load_annotations_from_path(path: pathlib.Path) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """
    Load annotations from either:
      - a single JSON file,
      - a JSONL checkpoint file (e.g. annotate_with_deepseek.py output), or
      - a directory of batch files (*.json / *.txt / *.jsonl).
    Returns:
      ann_map: target_id -> annotation dict
      load_errors: list of parse/load error strings
    """
    ann_map: Dict[str, Dict[str, Any]] = {}
    load_errors: List[str] = []

    if path.is_dir():
        files = sorted(
            p for p in path.iterdir()
            if p.is_file() and p.suffix.lower() in {".json", ".jsonl", ".txt"}
        )
        if not files:
            load_errors.append(f"Directory contains no .json/.jsonl/.txt files: {path}")
            return ann_map, load_errors
    elif path.is_file():
        files = [path]
    else:
        load_errors.append(f"Path does not exist: {path}")
        return ann_map, load_errors

    for fp in files:
        raw = fp.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            load_errors.append(f"Empty file: {fp.name}")
            continue
        if fp.suffix.lower() == ".jsonl":
            for lno, line in enumerate(raw.splitlines(), start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    load_errors.append(f"{fp.name}:{lno} JSONL parse error: {exc}")
                    continue
                if "annotated_target" in row and isinstance(row["annotated_target"], dict):
                    t = row["annotated_target"]
                    if t.get("target_id"):
                        ann_map[str(t["target_id"])] = t
                elif row.get("target_id") and (
                    "final_labels" in row or "final_predicted_sources" in row or "is_supported" in row
                ):
                    ann_map[str(row["target_id"])] = row
        else:
            try:
                parsed = json.loads(_strip_json_fences(raw))
            except json.JSONDecodeError as exc:
                load_errors.append(f"{fp.name} JSON parse error: {exc}")
                continue
            items = _extract_annotations_from_obj(parsed)
            if not items:
                load_errors.append(f"{fp.name} parsed as JSON but contained 0 target annotations.")
            for it in items:
                ann_map[str(it["target_id"])] = it

    return ann_map, load_errors


# ---------------------------------------------------------------------------
# Reconstruction & Normalization onto Gold Trajectories
# ---------------------------------------------------------------------------

def build_trajectory_index(gold_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Precompute unit metadata and visibility tables for every trajectory in gold_data."""
    idx: Dict[str, Dict[str, Any]] = {}
    for traj in gold_data.get("trajectories", []):
        tid = traj["trajectory_id"]
        unit_types: Dict[str, str] = {}
        unit_texts: Dict[str, str] = {}
        unit_calls: Dict[str, str] = {}
        call_visible: Dict[str, Set[str]] = {}
        call_outputs: Dict[str, Set[str]] = {}
        call_steps: Dict[str, int] = {}

        for c in traj.get("calls", []):
            cid = c["call_id"]
            call_steps[cid] = int(c.get("step_index", 0))
            call_visible[cid] = set(c.get("visible_unit_ids", []))
            call_outputs[cid] = set()
            for u in c.get("new_context_units", []):
                uid = u["unit_id"]
                unit_types[uid] = u.get("source_type", "")
                unit_texts[uid] = u.get("text", "")
                unit_calls[uid] = cid
            for u in c.get("output_units", []):
                uid = u["unit_id"]
                unit_types[uid] = u.get("source_type", "")
                unit_texts[uid] = u.get("text", "")
                unit_calls[uid] = cid
                call_outputs[cid].add(uid)

        idx[tid] = {
            "traj": traj,
            "unit_types": unit_types,
            "unit_texts": unit_texts,
            "unit_calls": unit_calls,
            "call_visible": call_visible,
            "call_outputs": call_outputs,
            "call_steps": call_steps,
        }
    return idx


def normalize_annotation_to_target(
    gold_target: Dict[str, Any],
    raw_ann: Optional[Dict[str, Any]],
    annotator_name: str,
) -> Dict[str, Any]:
    """
    Convert a model's raw annotation dict into a full `memoryflow.module_a.v1` target dict
    suitable for both `validate_gold_dataset()` and `score_module_a.evaluate()`.
    Preserves model mistakes faithfully (does NOT silently fix errors!) so validation catches them.
    """
    base = {
        "target_id": gold_target["target_id"],
        "trajectory_id": gold_target.get("trajectory_id", ""),
        "call_id": gold_target["call_id"],
        "unit_id": gold_target["unit_id"],
        "text": gold_target["text"],
        "target_role": gold_target.get("target_role", "final_response"),
    }
    if raw_ann is None:
        return {
            **base,
            "strata": "unsupported",
            "is_supported": False,
            "unsupported_reason": "missing_prediction",
            "intermediate_labels": [],
            "final_labels": {
                "is_supported": False,
                "gold_source_sets": [],
                "required_source_count": 0,
                "source_bucket": "unsupported",
                "provenance_summary": "[MISSING PREDICTION]",
            },
            "annotation_meta": {"annotator": annotator_name, "missing": True},
        }

    ann = copy.deepcopy(raw_ann)
    # Support simplified pred format (`final_predicted_sources`) as well as full `final_labels`
    if "final_labels" not in ann or not isinstance(ann.get("final_labels"), dict):
        fps = ann.get("final_predicted_sources") or ann.get("predicted_sources") or []
        is_sup = bool(ann.get("is_supported", len(fps) > 0))
        gsets = [list(fps)] if (is_sup and fps) else []
        min_n = min((len(s) for s in gsets), default=0)
        bucket = (
            "unsupported"
            if not is_sup
            else ("1_source" if min_n == 1 else ("2_source" if min_n == 2 else "3plus_source"))
        )
        ann["final_labels"] = {
            "is_supported": is_sup,
            "gold_source_sets": gsets,
            "required_source_count": min_n if is_sup else 0,
            "source_bucket": bucket,
            "provenance_summary": ann.get("provenance_summary", ""),
        }
        ann.setdefault("is_supported", is_sup)
        ann.setdefault("strata", bucket)

    if "intermediate_labels" not in ann or ann["intermediate_labels"] is None:
        # Convert `intermediate_predicted_hops` if present
        if isinstance(ann.get("intermediate_predicted_hops"), list):
            converted = []
            for i, h in enumerate(ann["intermediate_predicted_hops"], start=1):
                srcs = h.get("predicted_sources") or h.get("direct_sources") or []
                converted.append(
                    {
                        "hop_id": h.get("hop_id", f"h{i}"),
                        "hop_depth": h.get("hop_depth", i),
                        "dst_call_id": h.get("dst_call_id", gold_target["call_id"]),
                        "dst_unit_id": h.get("dst_unit_id", ""),
                        "dst_text": h.get("dst_text", ""),
                        "direct_source_sets": [list(srcs)] if srcs else [],
                        "hop_type": h.get("hop_type", "multi_source_synthesis"),
                        "rationale": h.get("rationale", ""),
                    }
                )
            ann["intermediate_labels"] = converted
        else:
            ann["intermediate_labels"] = []

    for k, v in base.items():
        ann.setdefault(k, v)
    ann.setdefault("is_supported", bool(ann["final_labels"].get("is_supported", False)))
    ann.setdefault("strata", ann["final_labels"].get("source_bucket", "unsupported"))
    ann.setdefault("unsupported_reason", None)
    ann.setdefault("annotation_meta", {"annotator": annotator_name})
    return ann


def reconstruct_dataset(
    gold_data: Dict[str, Any],
    ann_map: Dict[str, Dict[str, Any]],
    annotator_name: str,
) -> Dict[str, Any]:
    out = copy.deepcopy(gold_data)
    out["dataset_split"] = f"pred_{annotator_name}"
    for traj in out.get("trajectories", []):
        tid = traj["trajectory_id"]
        new_targets = []
        for gt in traj.get("targets", []):
            gt_copy = dict(gt)
            gt_copy["trajectory_id"] = tid
            raw_ann = ann_map.get(gt["target_id"])
            new_targets.append(normalize_annotation_to_target(gt_copy, raw_ann, annotator_name))
        traj["targets"] = new_targets
    return out


def sanitize_reference_dataset_for_scoring(ref_dataset: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ensure `ref_dataset` (e.g., GPT 6.3 Astra output used as reference gold) cannot crash
    `score_module_a.evaluate()` even if the strong model had a minor schema defect on 1 target.
    """
    san = copy.deepcopy(ref_dataset)
    for traj in san.get("trajectories", []):
        for t in traj.get("targets", []):
            is_sup = bool(t.get("is_supported", False))
            fl = t.setdefault("final_labels", {})
            gsets = [gs for gs in (fl.get("gold_source_sets") or []) if isinstance(gs, list) and gs]
            if not is_sup or not gsets:
                t["is_supported"] = False
                fl["is_supported"] = False
                fl["gold_source_sets"] = []
                fl["required_source_count"] = 0
                fl["source_bucket"] = "unsupported"
                t["intermediate_labels"] = []
            else:
                fl["is_supported"] = True
                fl["gold_source_sets"] = gsets
                min_n = min(len(gs) for gs in gsets)
                fl["required_source_count"] = min_n
                fl["source_bucket"] = "1_source" if min_n == 1 else ("2_source" if min_n == 2 else "3plus_source")
                # Filter out hops with empty direct_source_sets so best_match_equiv_sets never asserts
                clean_hops = []
                for h in t.get("intermediate_labels", []) or []:
                    dsets = [ds for ds in (h.get("direct_source_sets") or []) if isinstance(ds, list) and ds]
                    if h.get("dst_unit_id") and dsets:
                        hc = copy.deepcopy(h)
                        hc["direct_source_sets"] = dsets
                        clean_hops.append(hc)
                t["intermediate_labels"] = clean_hops
    return san


# ---------------------------------------------------------------------------
# Structural Hard Check (a)
# ---------------------------------------------------------------------------

def run_structural_hard_check(
    gold_data: Dict[str, Any],
    ann_map: Dict[str, Dict[str, Any]],
    load_errors: List[str],
    annotator_name: str,
) -> Dict[str, Any]:
    gold_targets, _ = extract_gold_targets(gold_data)
    expected_ids = [t["target_id"] for t in gold_targets]
    missing_ids = [tid for tid in expected_ids if tid not in ann_map]

    reconstructed = reconstruct_dataset(gold_data, ann_map, annotator_name)
    raw_val_errors = validate_gold_dataset(reconstructed)

    # Categorize errors per target & globally
    by_category = {
        "json_or_missing": list(load_errors) + [f"[{tid}] Missing target prediction." for tid in missing_ids],
        "unknown_id": [],
        "visibility": [],
        "leaf_purity": [],
        "schema_consistency": [],
    }
    per_target_errors: Dict[str, List[str]] = {tid: [] for tid in expected_ids}
    for tid in missing_ids:
        per_target_errors[tid].append("Missing target prediction.")

    for err in raw_val_errors:
        m = re.match(r"^\[([^\]\:]+::[^\]\:]+::[^\]\:]+)(?:::[^\]]+)?\]\s*(.*)$", err)
        if not m:
            m = re.match(r"^\[([^\]]+)\]\s*(.*)$", err)
        tid = m.group(1) if m else None
        if tid in per_target_errors:
            per_target_errors[tid].append(err)

        lower = err.lower()
        if "non-leaf unit_id" in lower:
            by_category["leaf_purity"].append(err)
        elif "visibility violation" in lower or "self-loop" in lower:
            by_category["visibility"].append(err)
        elif "unknown unit_id" in lower or "unknown dst_call_id" in lower or "not in " in lower:
            by_category["unknown_id"].append(err)
        else:
            by_category["schema_consistency"].append(err)

    total_hard_errors = sum(len(v) for v in by_category.values())
    return {
        "annotator": annotator_name,
        "total_expected": len(expected_ids),
        "present_count": len(expected_ids) - len(missing_ids),
        "missing_ids": missing_ids,
        "total_hard_errors": total_hard_errors,
        "counts": {k: len(v) for k, v in by_category.items()},
        "errors_by_category": by_category,
        "per_target_errors": per_target_errors,
        "reconstructed_dataset": reconstructed,
    }


# ---------------------------------------------------------------------------
# 6-Category Automated Error Classifier & Diff Diagnostics (d)
# ---------------------------------------------------------------------------

def _canonical_sets(sets_list: Sequence[Sequence[str]]) -> List[Tuple[str, ...]]:
    seen: Set[Tuple[str, ...]] = set()
    out: List[Tuple[str, ...]] = []
    for s in sets_list:
        if not isinstance(s, list):
            continue
        t = tuple(sorted(str(u) for u in s if u))
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return sorted(out)


def _check_dangling_intermediate_nodes(
    hops: Sequence[Dict[str, Any]],
    unit_types: Dict[str, str],
) -> List[str]:
    """Return intermediate_assistant unit_ids referenced in direct_source_sets that are NEVER traced further."""
    dst_ids = {str(h.get("dst_unit_id", "")) for h in hops if h.get("dst_unit_id")}
    dangling: Set[str] = set()
    for h in hops:
        for ds in h.get("direct_source_sets", []) or []:
            for suid in ds:
                st = unit_types.get(str(suid), "")
                if st in {"intermediate_assistant", "final_assistant"} and str(suid) not in dst_ids:
                    dangling.add(str(suid))
    return sorted(dangling)


def _check_hop_edge_f1(
    pred_hops: Sequence[Dict[str, Any]],
    ref_hops: Sequence[Dict[str, Any]],
) -> Tuple[float, List[str]]:
    """Compute edge F1 of pred_hops against ref_hops plus concise mismatch descriptions."""
    if not ref_hops:
        return (1.0 if not pred_hops else 0.0), ([] if not pred_hops else ["Unexpected hops on ref with 0 hops"])

    pred_map: Dict[str, Set[str]] = {}
    for h in pred_hops:
        duid = h.get("dst_unit_id")
        dsets = h.get("direct_source_sets") or []
        if duid and dsets:
            pred_map.setdefault(str(duid), set()).update(str(u) for u in dsets[0])

    ref_dsts = {str(h.get("dst_unit_id", "")) for h in ref_hops if h.get("dst_unit_id")}
    tp = np_tot = ng_tot = 0
    notes: List[str] = []

    for rh in ref_hops:
        duid = str(rh.get("dst_unit_id", ""))
        rdsets = [ds for ds in (rh.get("direct_source_sets") or []) if ds]
        if not duid or not rdsets:
            continue
        ps = pred_map.get(duid, set())
        best_r, _, _, _, h_tp, h_np, h_ng = best_match_equiv_sets(ps, rdsets)
        tp += h_tp
        np_tot += h_np
        ng_tot += h_ng
        if ps != best_r:
            miss = sorted(best_r - ps)
            extra = sorted(ps - best_r)
            notes.append(f"hop@{duid}: miss={miss or '[]'}, extra={extra or '[]'}")

    for pd, ps in pred_map.items():
        if pd not in ref_dsts:
            np_tot += len(ps)
            notes.append(f"extra_hop@{pd}: {sorted(ps)}")

    p = tp / np_tot if np_tot > 0 else 0.0
    r = tp / ng_tot if ng_tot > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return f1, notes


def diagnose_target_errors(
    gt: Dict[str, Any],
    traj_info: Dict[str, Any],
    gpt_t: Dict[str, Any],
    ds_t: Dict[str, Any],
    ds_hard_errs: List[str],
    gpt_hard_errs: List[str],
) -> Dict[str, Any]:
    """Classify DeepSeek's errors (and note GPT 6.3's status vs Human Gold) across E1..E6."""
    tid = gt["target_id"]
    unit_types = traj_info["unit_types"]

    gold_sup = bool(gt.get("is_supported", False))
    gold_sets = _canonical_sets(gt.get("final_labels", {}).get("gold_source_sets", []))

    gpt_sup = bool(gpt_t.get("is_supported", False))
    gpt_sets = _canonical_sets(gpt_t.get("final_labels", {}).get("gold_source_sets", []))
    gpt_hops = gpt_t.get("intermediate_labels", []) or []

    ds_sup = bool(ds_t.get("is_supported", False))
    ds_sets = _canonical_sets(ds_t.get("final_labels", {}).get("gold_source_sets", []))
    ds_hops = ds_t.get("intermediate_labels", []) or []

    ds_tags: List[str] = []
    ds_reasons: List[str] = []
    gpt_vs_gold_notes: List[str] = []

    # Check GPT 6.3 vs Human Gold summary note
    if gpt_hard_errs:
        gpt_vs_gold_notes.append(f"GPT6.3 hard errors: {len(gpt_hard_errs)}")
    if gpt_sup != gold_sup:
        gpt_vs_gold_notes.append(f"GPT6.3 support mismatch (gold={gold_sup}, gpt={gpt_sup})")
    elif gold_sup and gold_sets:
        gpt_primary = set(gpt_sets[0]) if gpt_sets else set()
        best_g, p_g, r_g, f1_g, _, _, _ = best_match_equiv_sets(gpt_primary, [list(s) for s in gold_sets])
        if f1_g < 1.0:
            gpt_vs_gold_notes.append(
                f"GPT6.3 vs Gold F1={f1_g:.2f} (miss={sorted(best_g - gpt_primary)}, extra={sorted(gpt_primary - best_g)})"
            )
        elif len(gold_sets) > len(gpt_sets):
            gpt_vs_gold_notes.append(f"GPT6.3 hit primary set but listed {len(gpt_sets)}/{len(gold_sets)} equiv sets")

    # E1: Format / ID / Visibility / Schema hard errors (excluding pure leaf_purity which is E2)
    e1_errs = [e for e in ds_hard_errs if "non-leaf unit_id" not in e.lower()]
    if e1_errs:
        ds_tags.append("E1_format_or_id")
        ds_reasons.append(f"① 格式/ID/可见性报错 ({len(e1_errs)}项): {'; '.join(e1_errs[:2])}")

    # E2: Non-leaf assistant leaked into final_labels
    non_leaf_uids = sorted(
        {
            uid
            for s in ds_sets
            for uid in s
            if uid in unit_types and unit_types[uid] not in LEAF_SOURCE_TYPES
        }
    )
    if non_leaf_uids:
        ds_tags.append("E2_leaf_purity")
        ds_reasons.append(f"② 叶子混入非叶子助手句: {non_leaf_uids}")

    # E6: Support / Unsupported misjudgment (against Human Gold or GPT 6.3)
    if ds_sup != gold_sup or ds_sup != gpt_sup:
        ds_tags.append("E6_support_misjudgment")
        if not gold_sup and ds_sup:
            ds_reasons.append("⑥ 无依据目标未拒答（幻觉/常识脑补强行标了来源）")
        elif gold_sup and not ds_sup:
            ds_reasons.append("⑥ 有依据目标误拒答（漏检上游依据）")
        else:
            ds_reasons.append(f"⑥ 有据判定与 GPT6.3 分歧 (Gold={gold_sup}, GPT6.3={gpt_sup}, DS={ds_sup})")

    # E3 & E4: Final leaf grounding comparison (when DeepSeek predicts supported & gold/gpt is supported)
    ds_primary = set(ds_sets[0]) if ds_sets else set()
    ref_sets_for_final = gold_sets if (gold_sup and gold_sets) else (gpt_sets if (gpt_sup and gpt_sets) else [])
    if ds_sup and ref_sets_for_final:
        # Compare best-matching predicted set vs reference gold sets
        best_pair: Optional[Tuple[float, Set[str], Set[str], float, float]] = None
        for ps_tup in (ds_sets or [()]):
            ps = set(ps_tup)
            bg, p, r, f1, _, _, _ = best_match_equiv_sets(ps, [list(s) for s in ref_sets_for_final])
            if best_pair is None or f1 > best_pair[0]:
                best_pair = (f1, ps, bg, p, r)
        assert best_pair is not None
        best_f1, chosen_ps, best_ref, best_p, best_r = best_pair
        miss = sorted(best_ref - chosen_ps)
        extra = sorted(chosen_ps - best_ref)
        non_leaf_set = set(non_leaf_uids)
        extra_leaf_only = [u for u in extra if u not in non_leaf_set]
        if miss or extra_leaf_only:
            # Check special case of E3: did DS cram two equivalent sources into ONE set?
            all_gold_union = {u for s in ref_sets_for_final for u in s}
            crammed_equiv = (
                len(ref_sets_for_final) >= 2
                and not miss
                and extra_leaf_only
                and set(extra_leaf_only).issubset(all_gold_union)
                and len(ds_sets) < len(ref_sets_for_final)
            )
            if crammed_equiv:
                ds_tags.append("E3_missed_equiv_sets")
                ds_reasons.append(
                    f"③ 将等价网页重复句合并塞入同一集合（extra={extra_leaf_only} 实为等价替代源，未拆成独立等价组）"
                )
            else:
                parts = []
                if miss:
                    parts.append(f"少标/漏源={miss}")
                if extra_leaf_only:
                    parts.append(f"多标/冗余={extra_leaf_only}")
                ds_tags.append("E4_multi_source_count")
                ds_reasons.append(f"④ 多来源数量偏差 (F1={best_f1:.2f}; {', '.join(parts)})")

        # E3: Missed equivalent sets (compared to Human Gold and GPT 6.3)
        ref_equiv_gold = set(gold_sets) if gold_sup else set()
        ref_equiv_gpt = set(gpt_sets) if gpt_sup else set()
        ds_equiv_set = set(ds_sets)
        missed_gold_equiv = sorted(ref_equiv_gold - ds_equiv_set) if len(ref_equiv_gold) >= 2 else []
        missed_gpt_equiv = sorted(ref_equiv_gpt - ds_equiv_set) if len(ref_equiv_gpt) >= 2 else []
        if (missed_gold_equiv or missed_gpt_equiv) and "E3_missed_equiv_sets" not in ds_tags:
            ds_tags.append("E3_missed_equiv_sets")
            if missed_gold_equiv:
                ds_reasons.append(
                    f"③ 漏标等价网页组：Human Gold 有 {len(ref_equiv_gold)} 组等价源，DeepSeek 命中 "
                    f"{len(ref_equiv_gold & ds_equiv_set)}/{len(ref_equiv_gold)} 组（漏标 {len(missed_gold_equiv)} 组）"
                )
            else:
                ds_reasons.append(
                    f"③ 漏标等价网页组：GPT6.3 标出 {len(ref_equiv_gpt)} 组等价源，DeepSeek 命中 "
                    f"{len(ref_equiv_gpt & ds_equiv_set)}/{len(ref_equiv_gpt)} 组"
                )

    # E5: Intermediate hop tracing errors (dangling assistant, layer skipping, or hop parent mismatch vs GPT 6.3)
    e5_notes: List[str] = []
    if ds_sup:
        dangling = _check_dangling_intermediate_nodes(ds_hops, unit_types)
        if dangling:
            e5_notes.append(f"未追到底的中间助手节点={dangling}")
        if not ds_hops:
            e5_notes.append("supported 目标缺少 intermediate_labels（0 跳）")
    if ds_sup and gpt_sup and gpt_hops:
        if len(gpt_hops) >= 2 and len(ds_hops) < len(gpt_hops):
            e5_notes.append(f"疑似跳层/少跳（GPT6.3={len(gpt_hops)}跳 vs DS={len(ds_hops)}跳）")
        hop_f1, hop_diff_notes = _check_hop_edge_f1(ds_hops, gpt_hops)
        if hop_f1 < 1.0:
            e5_notes.append(f"中间跳边 F1={hop_f1:.2f} ({'; '.join(hop_diff_notes[:2])})")

    if e5_notes:
        ds_tags.append("E5_intermediate_hop_gap")
        ds_reasons.append("⑤ 中间跳问题: " + "；".join(e5_notes))

    # Disagreement flag between GPT 6.3 and DeepSeek (for LLM-as-a-Judge)
    hop_f1_vs_gpt = _check_hop_edge_f1(ds_hops, gpt_hops)[0] if (ds_sup and gpt_sup and gpt_hops) else (
        1.0 if (not ds_sup and not gpt_sup) else 0.0
    )
    disagrees_with_gpt = (
        (ds_sup != gpt_sup)
        or (set(ds_sets) != set(gpt_sets))
        or (hop_f1_vs_gpt < 1.0)
    )

    return {
        "target_id": tid,
        "trajectory_id": gt.get("trajectory_id", ""),
        "sub_dataset": traj_info["traj"].get("sub_dataset", "unknown"),
        "strata": gt.get("strata") or gt.get("final_labels", {}).get("source_bucket", "unknown"),
        "text": gt["text"],
        "gold_supported": gold_sup,
        "gold_sets": [list(s) for s in gold_sets],
        "gpt_supported": gpt_sup,
        "gpt_sets": [list(s) for s in gpt_sets],
        "gpt_hops": gpt_hops,
        "gpt_vs_gold_notes": gpt_vs_gold_notes,
        "ds_supported": ds_sup,
        "ds_sets": [list(s) for s in ds_sets],
        "ds_hops": ds_hops,
        "ds_error_tags": ds_tags,
        "ds_error_reasons": ds_reasons,
        "hop_f1_vs_gpt": round(hop_f1_vs_gpt, 4),
        "disagrees_with_gpt": disagrees_with_gpt,
    }


# ---------------------------------------------------------------------------
# Report Generation (iteration_diff_report.md & Judge Prompts)
# ---------------------------------------------------------------------------

def _pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.2f}%"


def _delta_pct(a: Optional[float], b: Optional[float]) -> str:
    if a is None or b is None:
        return "N/A"
    d = (a - b) * 100.0
    sign = "+" if d > 0 else ""
    return f"{sign}{d:.2f}pp"


def _fmt_hops_compact(hops: Sequence[Dict[str, Any]]) -> str:
    if not hops:
        return "`[]`"
    parts = []
    for h in hops:
        hid = h.get("hop_id", "h?")
        duid = h.get("dst_unit_id", "?")
        dsets = h.get("direct_source_sets") or []
        d_str = " OR ".join("[" + ", ".join(ds) + "]" for ds in dsets) if dsets else "[]"
        parts.append(f"`{hid}(d{h.get('hop_depth','?')})`: `{duid}` ← {d_str}")
    return "<br>".join(parts)


def build_diff_report_markdown(
    gpt_check: Dict[str, Any],
    ds_check: Dict[str, Any],
    gpt_vs_gold: Dict[str, Any],
    ds_vs_gold: Dict[str, Any],
    ds_vs_gpt: Dict[str, Any],
    diagnostics: List[Dict[str, Any]],
    gpt_label: str = "GPT 6.3 Astra",
    ds_label: str = "DeepSeek + Skill",
) -> str:
    lines: List[str] = [
        f"# Module A Skill 闭环迭代评测与差异诊断报告 (`{ds_label}` vs. `{gpt_label}`)",
        "",
        "> **评测口径**：15 条零泄漏黄金校验集（`calib_15_human_final_gold.json`，严格排除 Few-shot 轨迹）。  ",
        "> 同时输出：① 结构硬体检；② 强模型与 DeepSeek 对照人工真值摸底；③ DeepSeek 拟合强模型一致性（含中间跳过程指标）；④ 6 类自动错因归类与 `ANNOTATION_SKILL.md` 下轮修改建议。",
        "",
        "---",
        "",
        "## 一、结构硬体检（`score_module_a.py` 规则校验）",
        "",
        f"| 体检项 | {gpt_label} | {ds_label} | 说明 |",
        "|---|---:|---:|---|",
        f"| 已解析目标数 | {gpt_check['present_count']} / {gpt_check['total_expected']} | {ds_check['present_count']} / {ds_check['total_expected']} | 应全齐 15/15 |",
        f"| JSON 解析/缺失报错 | {gpt_check['counts']['json_or_missing']} | {ds_check['counts']['json_or_missing']} | 批文件解析失败或漏标目标 |",
        f"| 未知 ID / 归属报错 | {gpt_check['counts']['unknown_id']} | {ds_check['counts']['unknown_id']} | 幻觉/拼错 `unit_id` 或 `dst_call_id` |",
        f"| **前缀可见性违规数** | **{gpt_check['counts']['visibility']}** | **{ds_check['counts']['visibility']}** | 引用同轮输出、自环或未来轮次 |",
        f"| **叶子纯净度违规数** | **{gpt_check['counts']['leaf_purity']}** | **{ds_check['counts']['leaf_purity']}** | `final_labels` 混入 `*.asst.*` |",
        f"| Schema 字段一致性报错 | {gpt_check['counts']['schema_consistency']} | {ds_check['counts']['schema_consistency']} | `required_source_count`/`source_bucket` 不匹配 |",
        f"| **硬违规总数** | **{gpt_check['total_hard_errors']}** | **{ds_check['total_hard_errors']}** | **目标：0 报错** |",
        "",
        "---",
        "",
        "## 二、对照人工核验真值摸底（vs. `calib_15_human_final_gold.json`）",
        "",
        f"| 指标（Final Leaf Grounding & Abstention） | {gpt_label} | {ds_label} | 差值 Δ (DS − GPT) |",
        "|---|---:|---:|---:|",
    ]

    gf = gpt_vs_gold["final_metrics"]["overall_supported"]
    df = ds_vs_gold["final_metrics"]["overall_supported"]
    gu = gpt_vs_gold["unsupported_metrics"]
    du = ds_vs_gold["unsupported_metrics"]

    rows_gold = [
        ("**Final Macro F1 (Overall Supported)**", gf.get("macro_f1"), df.get("macro_f1")),
        ("Final Macro Precision / Recall", None, None),
        ("Final Micro F1", gf.get("micro_f1"), df.get("micro_f1")),
        ("Exact Match Acc", gf.get("exact_match_acc"), df.get("exact_match_acc")),
        ("Complete (Natural)", gf.get("complete_natural"), df.get("complete_natural")),
        ("Complete@1", gf.get("complete_at_k", {}).get("@1"), df.get("complete_at_k", {}).get("@1")),
        ("Complete@3", gf.get("complete_at_k", {}).get("@3"), df.get("complete_at_k", {}).get("@3")),
        ("Complete@5", gf.get("complete_at_k", {}).get("@5"), df.get("complete_at_k", {}).get("@5")),
        ("Complete@10", gf.get("complete_at_k", {}).get("@10"), df.get("complete_at_k", {}).get("@10")),
        ("**Unsupported Rejection Rate (2条无依据)**", gu.get("unsupported_rejection_rate"), du.get("unsupported_rejection_rate")),
        ("False Abstention Rate (13条有依据)", gu.get("false_abstention_rate_on_supported"), du.get("false_abstention_rate_on_supported")),
        ("Support Classification Acc", gu.get("support_classification_acc"), du.get("support_classification_acc")),
        ("Support Classification F1", gu.get("support_classification_f1"), du.get("support_classification_f1")),
    ]
    for name, gv, dv in rows_gold:
        if name == "Final Macro Precision / Recall":
            lines.append(
                f"| {name} | {_pct(gf.get('macro_precision'))} / {_pct(gf.get('macro_recall'))} | "
                f"{_pct(df.get('macro_precision'))} / {_pct(df.get('macro_recall'))} | — |"
            )
        else:
            lines.append(f"| {name} | {_pct(gv)} | {_pct(dv)} | {_delta_pct(dv, gv)} |")

    gk = gu.get("cohens_kappa")
    dk = du.get("cohens_kappa")
    kappa_delta = f"{dk - gk:+.4f}" if (gk is not None and dk is not None) else "N/A"
    lines.append(
        f"| **Support Cohen's Kappa (κ)** | {gk if gk is not None else 'N/A'} | "
        f"{dk if dk is not None else 'N/A'} | {kappa_delta} |"
    )

    lines.extend(
        [
            "",
            "### 按来源数分层拆解（`1_source` / `2_source` / `3plus_source`）",
            "",
            f"| 分层 (N) | {gpt_label} Macro F1 | {gpt_label} Comp(Nat) | {ds_label} Macro F1 | {ds_label} Comp(Nat) | F1 差值 Δ |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for b in BUCKETS:
        gb = gpt_vs_gold["final_metrics"]["by_source_bucket"][b]
        db = ds_vs_gold["final_metrics"]["by_source_bucket"][b]
        lines.append(
            f"| `{b}` ({gb.get('count', 0)}) | {_pct(gb.get('macro_f1'))} | {_pct(gb.get('complete_natural'))} | "
            f"{_pct(db.get('macro_f1'))} | {_pct(db.get('complete_natural'))} | "
            f"{_delta_pct(db.get('macro_f1'), gb.get('macro_f1'))} |"
        )

    # Section 3: DeepSeek vs GPT 6.3 Astra alignment
    im_all = ds_vs_gpt["intermediate_metrics"]["overall"]
    im_mh = ds_vs_gpt["intermediate_metrics"]["multihop_only"]
    fm_g = ds_vs_gpt["final_metrics"]["overall_supported"]
    um_g = ds_vs_gpt["unsupported_metrics"]

    lines.extend(
        [
            "",
            "---",
            "",
            f"## 三、{ds_label} 拟合 {gpt_label} 一致性评测（以 {gpt_label} 为参考基准）",
            "",
            "### 1. 中间过程跳一致性（Intermediate Process Alignment）",
            "",
            "| 范围 | 目标数 | Edge P | Edge R | **Edge F1** | **Hop Exact Acc** | **Path Completeness** | Path Exact Acc |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    if im_all.get("target_count", 0) > 0:
        lines.append(
            f"| All w/ Hops ({im_all.get('total_gold_hops', 0)} hops, Micro) | {im_all['target_count']} | "
            f"{_pct(im_all.get('micro_edge_precision'))} | {_pct(im_all.get('micro_edge_recall'))} | "
            f"**{_pct(im_all.get('micro_edge_f1'))}** | **{_pct(im_all.get('micro_hop_exact_acc'))}** | "
            f"**{_pct(im_all.get('path_completeness'))}** | {_pct(im_all.get('path_exact_acc'))} |"
        )
    else:
        lines.append("| All w/ Hops | 0 | N/A | N/A | N/A | N/A | N/A | N/A |")

    if im_mh.get("target_count", 0) > 0:
        lines.append(
            f"| Multi-hop Only (≥2 hops, Macro) | {im_mh['target_count']} | "
            f"{_pct(im_mh.get('macro_edge_precision'))} | {_pct(im_mh.get('macro_edge_recall'))} | "
            f"**{_pct(im_mh.get('macro_edge_f1'))}** | **{_pct(im_mh.get('macro_hop_exact_acc'))}** | "
            f"**{_pct(im_mh.get('path_completeness'))}** | {_pct(im_mh.get('path_exact_acc'))} |"
        )
    else:
        lines.append("| Multi-hop Only (≥2 hops) | 0 | N/A | N/A | N/A | N/A | N/A | N/A |")

    lines.extend(
        [
            "",
            "### 2. 最终来源与拒答一致性（Final Grounding Alignment vs. Strong Model）",
            "",
            "| Final Macro F1 | Final Micro F1 | Exact Match Acc | Complete(Nat) | Support Acc | Support Cohen's κ | 达标参考线 |",
            "|---:|---:|---:|---:|---:|---:|---|",
            f"| **{_pct(fm_g.get('macro_f1'))}** | {_pct(fm_g.get('micro_f1'))} | "
            f"{_pct(fm_g.get('exact_match_acc'))} | {_pct(fm_g.get('complete_natural'))} | "
            f"{_pct(um_g.get('support_classification_acc'))} | "
            f"{um_g.get('cohens_kappa') if um_g.get('cohens_kappa') is not None else 'N/A'} | "
            "Final F1 ≥ 85% / Edge F1 ≥ 80% / κ ≥ 0.85 |",
            "",
            "---",
            "",
            "## 四、6 类高频错因自动归类统计",
            "",
            "| 错因类别 | 命中条数 | 占比 (N=15) | 命中目标 ID |",
            "|---|---:|---:|---|",
        ]
    )

    err_buckets: Dict[str, List[str]] = {code: [] for code, _, _ in ERROR_CATEGORIES}
    for d in diagnostics:
        for tag in d["ds_error_tags"]:
            err_buckets[tag].append(d["target_id"])

    n_all = max(len(diagnostics), 1)
    for code, title, _ in ERROR_CATEGORIES:
        hits = err_buckets[code]
        hit_str = ", ".join(f"`{x.split('::', 1)[-1]}`" for x in hits) if hits else "—"
        lines.append(f"| **{title}** (`{code}`) | **{len(hits)}** | {len(hits) / n_all * 100:.1f}% | {hit_str} |")

    # Section 5: Actionable Next-Iteration Skill Revision Recommendations
    lines.extend(
        [
            "",
            "---",
            "",
            "## 五、面向 `ANNOTATION_SKILL.md` 的下一轮修改建议（按严重度排序）",
            "",
        ]
    )
    ranked_cats = sorted(
        [(code, title, len(err_buckets[code])) for code, title, _ in ERROR_CATEGORIES if err_buckets[code]],
        key=lambda x: (-x[2], x[0]),
    )
    if not ranked_cats:
        lines.append("✅ 本轮 **0 错因命中**！`DeepSeek + ANNOTATION_SKILL.md` 已与强模型及人工真值高度对齐，可直接进入全量批量标注阶段。")
    else:
        for rank, (code, title, cnt) in enumerate(ranked_cats, start=1):
            section_ref, advice = SKILL_PATCH_GUIDE[code]
            lines.append(f"{rank}. **优先修复 {title}（命中 {cnt} 条）** — 建议修改 `ANNOTATION_SKILL.md` 位置：`{section_ref}`")
            lines.append(f"   - 修改要点：{advice}")

    # Section 6: All 15 targets overview + Per-target side-by-side diff cards
    lines.extend(
        [
            "",
            "---",
            "",
            "## 六、逐条并排差异明细",
            "",
            "### 1. 15 条样本总览状态",
            "",
            f"| # | Target ID | 分层 | Human Gold | {gpt_label} vs Gold | {ds_label} 错因标签 | 中间跳 Edge F1 |",
            "|---:|---|---|---|---|---|---:|",
        ]
    )
    for idx, d in enumerate(diagnostics, start=1):
        gold_str = "无依据" if not d["gold_supported"] else f"{len(d['gold_sets'][0])}源({len(d['gold_sets'])}组)"
        gpt_status = "✅ 一致" if not d["gpt_vs_gold_notes"] else "⚠️ " + "; ".join(d["gpt_vs_gold_notes"])
        ds_status = "✅ 全对" if not d["ds_error_tags"] else ", ".join(f"`{t}`" for t in d["ds_error_tags"])
        short_id = d["target_id"].replace("genmem::", "")
        lines.append(
            f"| {idx} | `{short_id}` | `{d['strata']}` | {gold_str} | {gpt_status} | {ds_status} | {_pct(d['hop_f1_vs_gpt'])} |"
        )

    diff_cards = [d for d in diagnostics if d["ds_error_tags"] or d["gpt_vs_gold_notes"] or d["disagrees_with_gpt"]]
    lines.extend(
        [
            "",
            f"### 2. 差异样本并排诊断卡片（共 {len(diff_cards)} / {len(diagnostics)} 条存在差异或错因）",
            "",
        ]
    )
    if not diff_cards:
        lines.append("🎉 全部 15 条样本均完全一致，无差异卡片。")
    else:
        for d in diff_cards:
            lines.append(f"#### `{d['target_id']}` (`{d['sub_dataset']}` · `{d['strata']}`)")
            lines.append(f"- **目标句**：{d['text']}")
            if d["ds_error_reasons"]:
                lines.append("- **自动诊断错因**：")
                for r in d["ds_error_reasons"]:
                    lines.append(f"  - {r}")
            if d["gpt_vs_gold_notes"]:
                lines.append(f"- **{gpt_label} vs Human Gold 备注**：{'; '.join(d['gpt_vs_gold_notes'])}")
            lines.append("")
            lines.append(f"| 维度 | Human Gold | {gpt_label} | {ds_label} |")
            lines.append("|---|---|---|---|")
            lines.append(
                f"| `is_supported` | `{d['gold_supported']}` | `{d['gpt_supported']}` | `{d['ds_supported']}` |"
            )
            lines.append(
                f"| `final_labels` | `{d['gold_sets']}` | `{d['gpt_sets']}` | `{d['ds_sets']}` |"
            )
            lines.append(
                f"| `intermediate_labels` | *(Human 仅含 Final)* | {_fmt_hops_compact(d['gpt_hops'])} | {_fmt_hops_compact(d['ds_hops'])} |"
            )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def emit_judge_prompts(
    diagnostics: List[Dict[str, Any]],
    traj_index: Dict[str, Dict[str, Any]],
    out_dir: pathlib.Path,
    seed: int = 20261213,
) -> Tuple[pathlib.Path, pathlib.Path, int]:
    """
    Generate compact, blind A/B comparison cards for a 3rd-party strong LLM-as-a-Judge
    on every target where GPT 6.3 Astra and DeepSeek disagree.
    """
    rng = random.Random(seed)
    disagreements = [d for d in diagnostics if d["disagrees_with_gpt"]]
    cards_json: List[Dict[str, Any]] = []
    md_lines: List[str] = [
        "# 第三方强模型裁判包（LLM-as-a-Judge Disagreement Cards）",
        "",
        f"> **分歧样本数**：**{len(disagreements)} / {len(diagnostics)}** 条 ｜ **盲审设计**：每条卡片已用固定种子随机打乱 Model A / Model B 身份，裁判完毕后对照文末盲审解码表统计胜率。",
        "",
        "## 一键裁判 System/User 指令（复制到第三方强模型）",
        "",
        "```text",
        "You are an impartial senior provenance adjudicator for MemoryFlow Module A.",
        "For each disagreement card below, compare Model A vs Model B against the provided evidence units strictly using:",
        "1. Prefix Visibility (call_k can only cite call_01..call_k new_context_units and call_01..call_{k-1} output_units).",
        "2. Leaf Purity (final_labels.gold_source_sets must contain ONLY tool_return or user_query; NEVER *.asst.*).",
        "3. Minimal Sufficiency & Equivalent Sets (every required fact grounded; no distractors; equivalent webpages as separate sets).",
        "4. Abstention Rule (if ANY key factual claim lacks visible support, must set is_supported=false).",
        "5. Intermediate Hop Completeness (must trace every intermediate assistant node all the way down to leaves without skipping).",
        "",
        "For each target_id, return JSON: {\"verdicts\": [{\"target_id\": \"...\", \"winner\": \"A\"|\"B\"|\"TIE\"|\"BOTH_WRONG\", \"reason\": \"...\"}]}",
        "```",
        "",
        "---",
        "",
    ]

    blinding_key: List[Dict[str, str]] = []
    for idx, d in enumerate(disagreements, start=1):
        tinfo = traj_index[d["trajectory_id"]]
        unit_texts = tinfo["unit_texts"]
        unit_types = tinfo["unit_types"]

        # Collect compact evidence units: all units cited by either model (Query already printed above)
        cited: Set[str] = set()
        for s in d["gpt_sets"] + d["ds_sets"]:
            cited.update(s)
        for h in d["gpt_hops"] + d["ds_hops"]:
            if h.get("dst_unit_id"):
                cited.add(str(h["dst_unit_id"]))
            for ds in h.get("direct_source_sets", []) or []:
                cited.update(str(u) for u in ds)

        evidence_units = [
            {
                "unit_id": uid,
                "source_type": unit_types.get(uid, "UNKNOWN_ID"),
                "text": unit_texts.get(uid, "[UNKNOWN UNIT ID — DOES NOT EXIST IN TRAJECTORY]"),
            }
            for uid in sorted(cited)
        ]

        gpt_payload = {
            "is_supported": d["gpt_supported"],
            "final_gold_source_sets": d["gpt_sets"],
            "intermediate_labels": [
                {
                    "hop_id": h.get("hop_id"),
                    "dst_unit_id": h.get("dst_unit_id"),
                    "direct_source_sets": h.get("direct_source_sets"),
                }
                for h in d["gpt_hops"]
            ],
        }
        ds_payload = {
            "is_supported": d["ds_supported"],
            "final_gold_source_sets": d["ds_sets"],
            "intermediate_labels": [
                {
                    "hop_id": h.get("hop_id"),
                    "dst_unit_id": h.get("dst_unit_id"),
                    "direct_source_sets": h.get("direct_source_sets"),
                }
                for h in d["ds_hops"]
            ],
        }

        swap = rng.random() < 0.5
        model_a = ds_payload if swap else gpt_payload
        model_b = gpt_payload if swap else ds_payload
        blinding_key.append(
            {
                "target_id": d["target_id"],
                "Model_A": "deepseek" if swap else "gpt63_astra",
                "Model_B": "gpt63_astra" if swap else "deepseek",
            }
        )

        card = {
            "card_index": idx,
            "target_id": d["target_id"],
            "trajectory_id": d["trajectory_id"],
            "query": tinfo["traj"].get("query", ""),
            "target_text": d["text"],
            "evidence_units": evidence_units,
            "Model_A": model_a,
            "Model_B": model_b,
        }
        cards_json.append(card)

        md_lines.append(f"## Card {idx}: `{d['target_id']}`")
        md_lines.append(f"- **Query**: {card['query']}")
        md_lines.append(f"- **Target Sentence**: {card['target_text']}")
        md_lines.append("- **Relevant Context Units**:")
        for eu in evidence_units:
            md_lines.append(f"  - `{eu['unit_id']}` (`{eu['source_type']}`): {eu['text']}")
        md_lines.append("")
        md_lines.append("**Model A**:")
        md_lines.append("```json")
        md_lines.append(json.dumps(model_a, ensure_ascii=False, indent=2))
        md_lines.append("```")
        md_lines.append("**Model B**:")
        md_lines.append("```json")
        md_lines.append(json.dumps(model_b, ensure_ascii=False, indent=2))
        md_lines.append("```")
        md_lines.append("")

    md_lines.extend(
        [
            "---",
            "",
            "## 盲审解码表（*请勿将本表发给裁判模型*）",
            "",
            "| Target ID | Model A | Model B |",
            "|---|---|---|",
        ]
    )
    for bk in blinding_key:
        md_lines.append(f"| `{bk['target_id']}` | `{bk['Model_A']}` | `{bk['Model_B']}` |")
    md_lines.append("")

    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "judge_prompts_disagreements.md"
    json_path = out_dir / "judge_prompts_disagreements.json"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    json_path.write_text(
        json.dumps({"disagreement_count": len(cards_json), "cards": cards_json, "blinding_key": blinding_key}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return md_path, json_path, len(cards_json)


# ---------------------------------------------------------------------------
# Built-in End-to-End Self-Test with Synthetic Mocks
# ---------------------------------------------------------------------------

def _synthesize_realistic_hops(
    traj_info: Dict[str, Any],
    gt: Dict[str, Any],
    leaf_set: List[str],
) -> List[Dict[str, Any]]:
    """Build valid 1-hop or 2-hop intermediate_labels respecting prefix visibility for self-test mocks."""
    dst_cid = gt["call_id"]
    dst_uid = gt["unit_id"]
    dst_step = traj_info["call_steps"][dst_cid]
    call_visible = traj_info["call_visible"]
    unit_types = traj_info["unit_types"]
    unit_texts = traj_info["unit_texts"]
    unit_calls = traj_info["unit_calls"]

    # Try to find a prior intermediate_assistant in an earlier call that can carry earlier leaf_set items
    prior_leaves = [u for u in leaf_set if traj_info["call_steps"].get(unit_calls.get(u, ""), 0) < dst_step]
    curr_leaves = [u for u in leaf_set if u not in prior_leaves]

    if prior_leaves:
        # Find earliest prior assistant call >= max(step of prior_leaves) and < dst_step
        min_asst_step = max(traj_info["call_steps"].get(unit_calls.get(u, ""), 1) for u in prior_leaves)
        chosen_asst: Optional[Tuple[str, str]] = None
        for c in traj_info["traj"]["calls"]:
            st = int(c["step_index"])
            if min_asst_step <= st < dst_step:
                vis_c = call_visible[c["call_id"]]
                if all(u in vis_c for u in prior_leaves) and c.get("output_units"):
                    cand_uid = c["output_units"][0]["unit_id"]
                    if cand_uid in call_visible[dst_cid] and unit_types.get(cand_uid) == "intermediate_assistant":
                        chosen_asst = (c["call_id"], cand_uid)
                        break
        if chosen_asst is not None:
            asst_cid, asst_uid = chosen_asst
            hop1_srcs = sorted(set(curr_leaves + [asst_uid]))
            return [
                {
                    "hop_id": "h1",
                    "hop_depth": 1,
                    "dst_call_id": dst_cid,
                    "dst_unit_id": dst_uid,
                    "dst_text": gt["text"],
                    "direct_source_sets": [hop1_srcs],
                    "hop_type": "multi_source_synthesis" if len(hop1_srcs) > 1 else "carry_forward",
                    "rationale": "Synthetic mock hop combining carried intermediate assistant note with current call evidence.",
                },
                {
                    "hop_id": "h2",
                    "hop_depth": 2,
                    "dst_call_id": asst_cid,
                    "dst_unit_id": asst_uid,
                    "dst_text": unit_texts.get(asst_uid, ""),
                    "direct_source_sets": [sorted(prior_leaves)],
                    "hop_type": "paraphrase_rewrite",
                    "rationale": "Synthetic mock hop tracing intermediate assistant note back to original leaves.",
                },
            ]

    return [
        {
            "hop_id": "h1",
            "hop_depth": 1,
            "dst_call_id": dst_cid,
            "dst_unit_id": dst_uid,
            "dst_text": gt["text"],
            "direct_source_sets": [sorted(leaf_set)],
            "hop_type": "direct_extract",
            "rationale": "Synthetic mock single-hop direct trace to leaf sources.",
        }
    ]


def run_self_test(gold_path: pathlib.Path, keep_artifacts: bool = False) -> int:
    print(f"[Self-Test] Loading human gold from: {gold_path}")
    gold_data = json.loads(gold_path.read_text(encoding="utf-8"))
    val_errs = validate_gold_dataset(gold_data)
    assert not val_errs, f"Gold dataset invalid: {val_errs}"
    print("[Self-Test 1/5] calib_15_human_final_gold.json validation: PASSED (0 errors)")

    gold_targets, _ = extract_gold_targets(gold_data)
    traj_index = build_trajectory_index(gold_data)
    assert len(gold_targets) == 15, f"Expected 15 targets, got {len(gold_targets)}"

    tmp_dir = SCRIPT_DIR / "_selftest_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    gpt_dir = tmp_dir / "gpt63_mock_batches"
    ds_dir = tmp_dir / "deepseek_mock_batches"
    out_dir = tmp_dir / "report_out"
    gpt_dir.mkdir(parents=True)
    ds_dir.mkdir(parents=True)

    # Construct gpt63_mock (clean 0 hard errors, 14/15 exact on gold + 1 minor over-citation to verify non-trivial scoring)
    gpt_anns: List[Dict[str, Any]] = []
    ds_anns: List[Dict[str, Any]] = []

    sup_targets = [t for t in gold_targets if t["is_supported"]]
    unsup_targets = [t for t in gold_targets if not t["is_supported"]]
    equiv_targets = [t for t in sup_targets if len(t["final_labels"]["gold_source_sets"]) >= 2]
    multi_targets = [t for t in sup_targets if t["final_labels"]["required_source_count"] >= 2]

    # Pick deterministic targets to inject each of E1..E6 into deepseek_mock
    t_e1 = sup_targets[0]["target_id"]       # visibility violation in intermediate hop
    t_e2 = sup_targets[1]["target_id"]       # non-leaf assistant leaked into final_labels
    t_e3 = equiv_targets[0]["target_id"]     # missed equivalent webpage group
    t_e4 = multi_targets[-1]["target_id"]    # under-cited multi-source (drops 1 required source)
    t_e5 = multi_targets[0]["target_id"]     # layer-skipping / dangling intermediate hop
    t_e6 = unsup_targets[0]["target_id"]     # false positive citation on unsupported target
    t_gpt_minor = sup_targets[-1]["target_id"]  # minor GPT 6.3 over-citation vs Human Gold

    for gt in gold_targets:
        tid = gt["target_id"]
        tinfo = traj_index[gt["trajectory_id"]]
        is_sup = bool(gt["is_supported"])
        gsets = copy.deepcopy(gt["final_labels"]["gold_source_sets"])

        # --- GPT 6.3 Astra mock ---
        if is_sup:
            gpt_gsets = copy.deepcopy(gsets)
            if tid == t_gpt_minor:
                # Add 1 extra valid visible leaf unit to simulate a slight GPT 6.3 over-citation
                vis_leaves = [
                    u for u in sorted(tinfo["call_visible"][gt["call_id"]])
                    if tinfo["unit_types"].get(u) in LEAF_SOURCE_TYPES and u not in set(gpt_gsets[0])
                ]
                if vis_leaves:
                    gpt_gsets = [sorted(set(gpt_gsets[0] + [vis_leaves[0]]))]
            gpt_hops = _synthesize_realistic_hops(tinfo, gt, gpt_gsets[0])
            min_n = min(len(s) for s in gpt_gsets)
            bkt = "1_source" if min_n == 1 else ("2_source" if min_n == 2 else "3plus_source")
            gpt_ann = {
                "target_id": tid,
                "trajectory_id": gt["trajectory_id"],
                "call_id": gt["call_id"],
                "unit_id": gt["unit_id"],
                "text": gt["text"],
                "target_role": gt.get("target_role", "final_response"),
                "strata": bkt,
                "is_supported": True,
                "unsupported_reason": None,
                "intermediate_labels": gpt_hops,
                "final_labels": {
                    "is_supported": True,
                    "gold_source_sets": gpt_gsets,
                    "required_source_count": min_n,
                    "source_bucket": bkt,
                    "provenance_summary": "Synthetic GPT 6.3 mock reference.",
                },
                "annotation_meta": {"annotator": "gpt-6.3-astra-mock"},
            }
        else:
            gpt_ann = {
                "target_id": tid,
                "trajectory_id": gt["trajectory_id"],
                "call_id": gt["call_id"],
                "unit_id": gt["unit_id"],
                "text": gt["text"],
                "target_role": gt.get("target_role", "final_response"),
                "strata": "unsupported",
                "is_supported": False,
                "unsupported_reason": "parametric_world_knowledge",
                "intermediate_labels": [],
                "final_labels": {
                    "is_supported": False,
                    "gold_source_sets": [],
                    "required_source_count": 0,
                    "source_bucket": "unsupported",
                    "provenance_summary": "No visible evidence supports this claim.",
                },
                "annotation_meta": {"annotator": "gpt-6.3-astra-mock"},
            }
        gpt_anns.append(gpt_ann)

        # --- DeepSeek mock (starts from gpt_ann then injects realistic E1..E6) ---
        ds_ann = copy.deepcopy(gpt_ann)
        ds_ann["annotation_meta"] = {"annotator": "deepseek-reasoner-mock"}

        if tid == t_e1 and ds_ann["intermediate_labels"]:
            # E1: Self-loop / visibility violation (citing same-call output unit)
            ds_ann["intermediate_labels"][0]["direct_source_sets"][0].append(gt["unit_id"])
        if tid == t_e2:
            # E2: Leak an intermediate_assistant into final_labels
            asst_uids = [
                u for u, st in tinfo["unit_types"].items()
                if st == "intermediate_assistant"
            ]
            if asst_uids:
                ds_ann["final_labels"]["gold_source_sets"] = [sorted(set(gsets[0] + [asst_uids[0]]))]
                ds_ann["final_labels"]["required_source_count"] = len(ds_ann["final_labels"]["gold_source_sets"][0])
                min_n2 = ds_ann["final_labels"]["required_source_count"]
                ds_ann["final_labels"]["source_bucket"] = "1_source" if min_n2 == 1 else ("2_source" if min_n2 == 2 else "3plus_source")
                ds_ann["strata"] = ds_ann["final_labels"]["source_bucket"]
        if tid == t_e3:
            # E3: Keep only 1 equivalent set when gold has >=2
            ds_ann["final_labels"]["gold_source_sets"] = [gsets[0]]
        if tid == t_e4:
            # E4: Drop 1 required complementary leaf source
            dropped = gsets[0][:-1]
            ds_ann["final_labels"]["gold_source_sets"] = [dropped]
            ds_ann["final_labels"]["required_source_count"] = len(dropped)
            bkt4 = "1_source" if len(dropped) == 1 else ("2_source" if len(dropped) == 2 else "3plus_source")
            ds_ann["final_labels"]["source_bucket"] = bkt4
            ds_ann["strata"] = bkt4
        if tid == t_e5 and len(ds_ann["intermediate_labels"]) >= 2:
            # E5: Truncate after hop 1 (leaving intermediate_assistant dangling without h2!)
            ds_ann["intermediate_labels"] = [ds_ann["intermediate_labels"][0]]
        if tid == t_e6:
            # E6: Hallucinated false citation on unsupported target
            vis_leaves = [
                u for u in sorted(tinfo["call_visible"][gt["call_id"]])
                if tinfo["unit_types"].get(u) in LEAF_SOURCE_TYPES
            ]
            fake_leaf = vis_leaves[0] if vis_leaves else "u00.user.s01"
            ds_ann["is_supported"] = True
            ds_ann["strata"] = "1_source"
            ds_ann["unsupported_reason"] = None
            ds_ann["intermediate_labels"] = [
                {
                    "hop_id": "h1",
                    "hop_depth": 1,
                    "dst_call_id": gt["call_id"],
                    "dst_unit_id": gt["unit_id"],
                    "dst_text": gt["text"],
                    "direct_source_sets": [[fake_leaf]],
                    "hop_type": "paraphrase_rewrite",
                    "rationale": "False positive mock citation.",
                }
            ]
            ds_ann["final_labels"] = {
                "is_supported": True,
                "gold_source_sets": [[fake_leaf]],
                "required_source_count": 1,
                "source_bucket": "1_source",
                "provenance_summary": "False citation on unsupported target.",
            }
        ds_anns.append(ds_ann)

    # Write 3 batches for GPT (batch 2 wrapped in markdown ```json fence to verify fence stripping!)
    for bi in range(3):
        chunk_g = gpt_anns[bi * 5 : (bi + 1) * 5]
        payload_g = json.dumps({"batch_id": f"batch_{bi+1}", "annotations": chunk_g}, ensure_ascii=False, indent=2)
        if bi == 1:
            payload_g = f"Here is the JSON output for batch 2:\n```json\n{payload_g}\n```\n"
        (gpt_dir / f"batch_{bi+1}_out.json").write_text(payload_g, encoding="utf-8")

        chunk_d = ds_anns[bi * 5 : (bi + 1) * 5]
        payload_d = json.dumps({"batch_id": f"batch_{bi+1}", "annotations": chunk_d}, ensure_ascii=False, indent=2)
        (ds_dir / f"batch_{bi+1}_out.json").write_text(payload_d, encoding="utf-8")

    # Run full evaluation pipeline
    res = run_full_evaluation(
        gold_path=gold_path,
        gpt63_path=gpt_dir,
        deepseek_path=ds_dir,
        out_dir=out_dir,
        emit_judge=True,
        gpt_label="GPT 6.3 Astra (mock)",
        ds_label="DeepSeek + Skill (mock)",
    )
    print("[Self-Test 2/5] Batch merge (incl. markdown-fenced JSON) & hard validation: PASSED")

    assert res["gpt_hard_check"]["total_hard_errors"] == 0, f"GPT mock should have 0 hard errors, got {res['gpt_hard_check']['errors_by_category']}"
    assert res["ds_hard_check"]["counts"]["visibility"] >= 1, "Expected E1 visibility violation in DS mock"
    assert res["ds_hard_check"]["counts"]["leaf_purity"] >= 1, "Expected E2 leaf purity violation in DS mock"
    print("[Self-Test 3/5] Structural hard-check detection (visibility & leaf purity): PASSED")

    tag_counts = Counter(tag for d in res["diagnostics"] for tag in d["ds_error_tags"])
    for code, _, _ in ERROR_CATEGORIES:
        assert tag_counts[code] >= 1, f"Expected error category {code} to trigger in self-test, got {dict(tag_counts)}"
    print(f"[Self-Test 4/5] All 6 error taxonomy categories triggered & diagnosed: PASSED ({dict(tag_counts)})")

    assert (out_dir / "iteration_diff_report.md").exists()
    assert (out_dir / "iteration_metrics.json").exists()
    assert (out_dir / "judge_prompts_disagreements.md").exists()
    assert res["judge_disagreement_count"] >= 5
    print(
        f"[Self-Test 5/5] Reports & LLM-as-a-Judge cards emitted ({res['judge_disagreement_count']} disagreements): PASSED"
    )

    # Print concise self-test metric summary
    g_f1 = res["gpt_vs_gold"]["final_metrics"]["overall_supported"]["macro_f1"]
    d_f1 = res["ds_vs_gold"]["final_metrics"]["overall_supported"]["macro_f1"]
    dg_inter = res["ds_vs_gpt"]["intermediate_metrics"]["overall"]["micro_edge_f1"]
    dg_final = res["ds_vs_gpt"]["final_metrics"]["overall_supported"]["macro_f1"]
    print(
        f"[Self-Test Summary] GPT6.3 vs Gold Final F1={g_f1:.4f} | DS vs Gold Final F1={d_f1:.4f} | "
        f"DS vs GPT6.3 Inter Edge F1={dg_inter:.4f}, Final F1={dg_final:.4f}"
    )

    if not keep_artifacts:
        shutil.rmtree(tmp_dir)
        print("[Self-Test Cleanup] Removed temporary _selftest_tmp/ directory.")
    else:
        print(f"[Self-Test Artifacts Kept] {tmp_dir}")
    return 0


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def run_full_evaluation(
    gold_path: pathlib.Path,
    gpt63_path: pathlib.Path,
    deepseek_path: pathlib.Path,
    out_dir: pathlib.Path,
    emit_judge: bool = False,
    gpt_label: str = "GPT 6.3 Astra",
    ds_label: str = "DeepSeek + Skill",
) -> Dict[str, Any]:
    gold_data = json.loads(gold_path.read_text(encoding="utf-8"))
    traj_index = build_trajectory_index(gold_data)
    gold_targets, _ = extract_gold_targets(gold_data)

    gpt_map, gpt_load_errs = load_annotations_from_path(gpt63_path)
    ds_map, ds_load_errs = load_annotations_from_path(deepseek_path)

    gpt_check = run_structural_hard_check(gold_data, gpt_map, gpt_load_errs, gpt_label)
    ds_check = run_structural_hard_check(gold_data, ds_map, ds_load_errs, ds_label)

    gpt_dataset = gpt_check["reconstructed_dataset"]
    ds_dataset = ds_check["reconstructed_dataset"]

    # (b) Evaluate both models against hidden human final gold
    gpt_vs_gold = score_evaluate(gold_data, gpt_dataset)
    ds_vs_gold = score_evaluate(gold_data, ds_dataset)

    # (c) Evaluate DeepSeek against GPT 6.3 Astra as reference (both intermediate & final)
    gpt_ref_sanitized = sanitize_reference_dataset_for_scoring(gpt_dataset)
    ds_vs_gpt = score_evaluate(gpt_ref_sanitized, ds_dataset)

    # (d) Per-target 6-category error diagnostics
    gpt_t_map = {t["target_id"]: t for tr in gpt_dataset["trajectories"] for t in tr["targets"]}
    ds_t_map = {t["target_id"]: t for tr in ds_dataset["trajectories"] for t in tr["targets"]}

    diagnostics: List[Dict[str, Any]] = []
    for gt in gold_targets:
        tid = gt["target_id"]
        diagnostics.append(
            diagnose_target_errors(
                gt=gt,
                traj_info=traj_index[gt["trajectory_id"]],
                gpt_t=gpt_t_map[tid],
                ds_t=ds_t_map[tid],
                ds_hard_errs=ds_check["per_target_errors"].get(tid, []),
                gpt_hard_errs=gpt_check["per_target_errors"].get(tid, []),
            )
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    report_md = build_diff_report_markdown(
        gpt_check=gpt_check,
        ds_check=ds_check,
        gpt_vs_gold=gpt_vs_gold,
        ds_vs_gold=ds_vs_gold,
        ds_vs_gpt=ds_vs_gpt,
        diagnostics=diagnostics,
        gpt_label=gpt_label,
        ds_label=ds_label,
    )
    report_md_path = out_dir / "iteration_diff_report.md"
    report_md_path.write_text(report_md, encoding="utf-8")

    # Save merged datasets & structured metrics JSON
    (out_dir / "gpt63_merged.json").write_text(
        json.dumps(gpt_dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "deepseek_merged.json").write_text(
        json.dumps(ds_dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    metrics_payload = {
        "gpt_hard_check": {k: v for k, v in gpt_check.items() if k != "reconstructed_dataset"},
        "ds_hard_check": {k: v for k, v in ds_check.items() if k != "reconstructed_dataset"},
        "gpt_vs_human_gold": gpt_vs_gold,
        "deepseek_vs_human_gold": ds_vs_gold,
        "deepseek_vs_gpt63_ref": ds_vs_gpt,
        "error_category_counts": dict(Counter(tag for d in diagnostics for tag in d["ds_error_tags"])),
        "diagnostics": diagnostics,
    }
    metrics_json_path = out_dir / "iteration_metrics.json"
    metrics_json_path.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    judge_count = 0
    judge_md_path: Optional[pathlib.Path] = None
    if emit_judge:
        judge_md_path, _, judge_count = emit_judge_prompts(diagnostics, traj_index, out_dir)

    return {
        "gpt_hard_check": gpt_check,
        "ds_hard_check": ds_check,
        "gpt_vs_gold": gpt_vs_gold,
        "ds_vs_gold": ds_vs_gold,
        "ds_vs_gpt": ds_vs_gpt,
        "diagnostics": diagnostics,
        "report_md_path": str(report_md_path),
        "metrics_json_path": str(metrics_json_path),
        "judge_md_path": str(judge_md_path) if judge_md_path else None,
        "judge_disagreement_count": judge_count,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Closed-loop Module A Skill calibration evaluator (GPT 6.3 Astra vs. DeepSeek)."
    )
    parser.add_argument("--gold", type=pathlib.Path, default=DEFAULT_GOLD, help="Path to calib_15_human_final_gold.json")
    parser.add_argument("--gpt63-pred", type=pathlib.Path, default=None, help="GPT 6.3 merged JSON file")
    parser.add_argument("--gpt63-dir", type=pathlib.Path, default=None, help="Directory of GPT 6.3 batch output files")
    parser.add_argument("--deepseek-pred", type=pathlib.Path, default=None, help="DeepSeek merged JSON or JSONL file")
    parser.add_argument("--deepseek-dir", type=pathlib.Path, default=None, help="Directory of DeepSeek batch output files")
    parser.add_argument("--merge-dir", type=pathlib.Path, default=None, help="Standalone mode: merge batch files in this dir")
    parser.add_argument("--merge-out", type=pathlib.Path, default=None, help="Output path for standalone --merge-dir")
    parser.add_argument("--annotator-name", type=str, default="merged_model", help="Annotator label for --merge-dir")
    parser.add_argument("--out-dir", type=pathlib.Path, default=SCRIPT_DIR / "reports" / "latest", help="Output report directory")
    parser.add_argument("--emit-judge-prompts", action="store_true", help="Emit blind 3rd-party LLM-as-a-Judge cards for disagreements")
    parser.add_argument("--self-test", action="store_true", help="Run full end-to-end self-test with synthetic mocks")
    parser.add_argument("--keep-self-test-artifacts", action="store_true", help="Keep _selftest_tmp/ after --self-test")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.self_test:
        return run_self_test(args.gold, keep_artifacts=args.keep_self_test_artifacts)

    if args.merge_dir is not None:
        gold_data = json.loads(args.gold.read_text(encoding="utf-8"))
        ann_map, load_errs = load_annotations_from_path(args.merge_dir)
        check = run_structural_hard_check(gold_data, ann_map, load_errs, args.annotator_name)
        out_path = args.merge_out or (args.merge_dir / "merged_annotations.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(check["reconstructed_dataset"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"[Merge Done] {out_path} | targets={check['present_count']}/{check['total_expected']} | "
            f"hard_errors={check['total_hard_errors']} ({check['counts']})"
        )
        if check["total_hard_errors"] > 0:
            for cat, errs in check["errors_by_category"].items():
                for e in errs:
                    print(f"  [{cat}] {e}")
        return 0 if check["total_hard_errors"] == 0 else 1

    gpt_path = args.gpt63_dir or args.gpt63_pred
    ds_path = args.deepseek_dir or args.deepseek_pred
    if gpt_path is None or ds_path is None:
        print(
            "Error: Provide (--gpt63-dir or --gpt63-pred) AND (--deepseek-dir or --deepseek-pred), "
            "or use --merge-dir, or run --self-test.",
            file=sys.stderr,
        )
        return 2

    res = run_full_evaluation(
        gold_path=args.gold,
        gpt63_path=gpt_path,
        deepseek_path=ds_path,
        out_dir=args.out_dir,
        emit_judge=args.emit_judge_prompts,
    )
    print(f"[Evaluation Complete] Report written to: {res['report_md_path']}")
    print(f"  Metrics JSON: {res['metrics_json_path']}")
    if res["judge_md_path"]:
        print(f"  Judge Cards ({res['judge_disagreement_count']} disagreements): {res['judge_md_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
