#!/usr/bin/env python3
"""
Build the 15-target zero-leakage Skill Calibration Suite for MemoryFlow Module A
(GPT 6.3 Astra vs. DeepSeek + ANNOTATION_SKILL.md closed-loop optimization).

Strictly excludes all 3 trajectories used in `few_shot_examples.json`:
  - genmem::musique_6422_run_1
  - genmem::musique_1252_run_2
  - genmem::2wiki_1024_run_4

Stratified sampling (seed=20261213, preferring distinct trajectories & all 5
sub-datasets musique/2wiki/hotpotqa/nq/healthbench):
  - 1_source:     4 targets
  - 2_source:     5 targets (preferring multi-hop cross-call)
  - 3plus_source: 4 targets (preferring equivalent groups / multi-hop)
  - unsupported:  2 targets (natural unsupported targets)

Outputs (in this directory by default):
  1. calib_15_blind_input.json       (zero-leakage blind input; compatible with annotate_with_deepseek.py --mode full)
  2. calib_15_human_final_gold.json  (hidden human-verified final gold; passes score_module_a.py --validate-only)
  3. calib_15_manifest.md            (15-target summary table & leakage verification)
  4. batches/batch_1.json .. batch_3.json (3 compact batches x 5 targets for GPT 6.3 Astra chat UI)
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import random
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PIPELINE_DIR = SCRIPT_DIR.parent
DEFAULT_INPUT = PIPELINE_DIR / "genmem100" / "genmem_100_targets.json"
DEFAULT_FEW_SHOT = PIPELINE_DIR / "few_shot_examples.json"

if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from score_module_a import validate_gold_dataset  # noqa: E402

HARDCODED_EXCLUDED_TRAJECTORIES = {
    "genmem::musique_6422_run_1",
    "genmem::musique_1252_run_2",
    "genmem::2wiki_1024_run_4",
}

TARGET_QUOTAS = {
    "unsupported": 2,
    "3plus_source": 4,
    "2_source": 5,
    "1_source": 4,
}

TARGET_SUB_DATASETS = ("musique", "2wiki", "hotpotqa", "nq", "healthbench")

FORBIDDEN_BLIND_KEYS = {
    "final_labels",
    "intermediate_labels",
    "strata",
    "is_supported",
    "unsupported_reason",
    "gold_source_sets",
    "direct_source_sets",
    "source_bucket",
    "required_source_count",
    "provenance_summary",
    "annotation_meta",
    "legacy_id",
    "visibility_verified",
}


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_chars = len(text) - non_ascii
    return int(round(ascii_chars / 3.7 + non_ascii * 1.5))


def load_excluded_trajectories(few_shot_path: pathlib.Path) -> Set[str]:
    excl = set(HARDCODED_EXCLUDED_TRAJECTORIES)
    if few_shot_path.exists():
        fs_data = json.loads(few_shot_path.read_text(encoding="utf-8"))
        for traj in fs_data.get("trajectories", []):
            tid = traj.get("trajectory_id")
            if tid:
                excl.add(str(tid))
    return excl


def truncate_calls(calls: List[Dict[str, Any]], max_step_index: int) -> List[Dict[str, Any]]:
    return [copy.deepcopy(c) for c in calls if int(c["step_index"]) <= max_step_index]


def compact_calls_for_chat(calls: List[Dict[str, Any]], max_step_index: int) -> List[Dict[str, Any]]:
    """Strip redundant visible_unit_ids arrays & raw offsets for clean chat UI consumption."""
    out = []
    for c in calls:
        if int(c["step_index"]) > max_step_index:
            break
        out.append(
            {
                "call_id": c["call_id"],
                "step_index": c["step_index"],
                "new_context_units": [
                    {
                        "unit_id": u["unit_id"],
                        "source_type": u["source_type"],
                        "text": u["text"],
                    }
                    for u in c.get("new_context_units", [])
                ],
                "output_units": [
                    {
                        "unit_id": u["unit_id"],
                        "source_type": u["source_type"],
                        "text": u["text"],
                    }
                    for u in c.get("output_units", [])
                ],
            }
        )
    return out


def compute_candidate_features(traj: Dict[str, Any], target: Dict[str, Any]) -> Dict[str, Any]:
    calls = traj.get("calls", [])
    step_map = {c["call_id"]: int(c["step_index"]) for c in calls}
    max_step = step_map[target["call_id"]]
    fl = target.get("final_labels", {})
    gsets = fl.get("gold_source_sets", [])
    strata = target.get("strata") or fl.get("source_bucket", "unknown")

    compact_c = compact_calls_for_chat(calls, max_step)
    compact_tok = estimate_tokens(json.dumps(compact_c, ensure_ascii=False))

    src_calls: Set[str] = set()
    has_prior_call_src = False
    if gsets:
        for uid in gsets[0]:
            if uid.startswith("c"):
                cid_num = int(uid.split(".")[0][1:])
                src_calls.add(uid.split(".")[0])
                if cid_num < max_step:
                    has_prior_call_src = True

    # Count how many prior calls had assistant outputs (richer intermediate reasoning chains)
    prior_asst_calls = sum(
        1 for c in calls if int(c["step_index"]) < max_step and c.get("output_units")
    )

    return {
        "target_id": target["target_id"],
        "trajectory_id": traj["trajectory_id"],
        "sub_dataset": traj.get("sub_dataset", "unknown"),
        "strata": strata,
        "is_supported": bool(target.get("is_supported", False)),
        "target_role": target.get("target_role", "final_response"),
        "call_id": target["call_id"],
        "unit_id": target["unit_id"],
        "text": target["text"],
        "max_step": max_step,
        "total_calls_orig": len(calls),
        "num_units_truncated": sum(
            len(c.get("new_context_units", [])) + len(c.get("output_units", []))
            for c in compact_c
        ),
        "compact_tokens": compact_tok,
        "num_equiv_sets": len(gsets),
        "required_source_count": int(fl.get("required_source_count", 0)),
        "num_src_calls": len(src_calls),
        "has_prior_call_src": has_prior_call_src,
        "prior_asst_calls": prior_asst_calls,
        "traj": traj,
        "target": target,
    }


def select_15_targets(
    candidates: List[Dict[str, Any]],
    seed: int = 20261213,
) -> List[Dict[str, Any]]:
    """
    Deterministic stratified sampling with seed=20261213:
      - Enforces exact strata quotas: 1_source=4, 2_source=5, 3plus_source=4, unsupported=2
      - Guarantees 15 distinct trajectories (1 target per trajectory)
      - Covers all 5 target sub-datasets (musique, 2wiki, hotpotqa, nq, healthbench)
      - Prioritizes multi-hop cross-call targets (2_source), equivalent-set / multi-call
        targets (3plus_source), and manageable token budgets for chat UI batching.
    """
    rng = random.Random(seed)
    # Assign deterministic random tie-breaker per candidate
    cand_sorted = sorted(candidates, key=lambda x: x["target_id"])
    tie_scores = {c["target_id"]: rng.random() for c in cand_sorted}

    selected: List[Dict[str, Any]] = []
    used_trajs: Set[str] = set()
    sub_counts: Counter[str] = Counter()

    def score_candidate(c: Dict[str, Any], strata: str) -> Tuple[float, ...]:
        sub = c["sub_dataset"]
        is_target_sub = 1.0 if sub in TARGET_SUB_DATASETS else 0.0
        unseen_sub_bonus = 1.0 if (sub in TARGET_SUB_DATASETS and sub_counts[sub] == 0) else 0.0
        sub_balance = -float(sub_counts[sub])

        # Strongly prefer crisp trajectories (<= 9000 tokens) so 5-target chat batches stay compact
        tok = c["compact_tokens"]
        if tok <= 6500:
            tok_score = 3.0
        elif tok <= 9500:
            tok_score = 2.0
        elif tok <= 12500:
            tok_score = 0.5
        else:
            tok_score = -2.5

        if strata == "3plus_source":
            equiv_bonus = min(c["num_equiv_sets"] - 1, 3) * 2.5
            multicall_bonus = min(c["num_src_calls"], 4) * 1.5
            hop_depth_bonus = 1.0 if (c["max_step"] >= 4 and c["has_prior_call_src"]) else 0.0
            quality = equiv_bonus + multicall_bonus + hop_depth_bonus + tok_score
        elif strata == "2_source":
            multicall_bonus = 3.0 if c["num_src_calls"] >= 2 else 0.0
            prior_bonus = 2.0 if c["has_prior_call_src"] else 0.0
            equiv_bonus = 1.5 if c["num_equiv_sets"] > 1 else 0.0
            depth_bonus = 1.0 if c["max_step"] >= 3 else 0.0
            quality = multicall_bonus + prior_bonus + equiv_bonus + depth_bonus + tok_score
        elif strata == "1_source":
            depth_bonus = 1.5 if c["max_step"] >= 2 else 0.0
            equiv_bonus = 1.0 if c["num_equiv_sets"] > 1 else 0.0
            quality = depth_bonus + equiv_bonus + tok_score
        else:  # unsupported
            quality = tok_score + (1.0 if c["max_step"] >= 3 else 0.0)

        return (
            is_target_sub,
            unseen_sub_bonus,
            round(quality + sub_balance * 0.7, 3),
            tie_scores[c["target_id"]],
        )

    def pick_from_stratum(strata: str, quota: int) -> None:
        pool = [c for c in cand_sorted if c["strata"] == strata]
        for _ in range(quota):
            avail = [c for c in pool if c["trajectory_id"] not in used_trajs]
            if not avail:
                avail = [c for c in pool if c["target_id"] not in {s["target_id"] for s in selected}]
            if not avail:
                raise RuntimeError(f"Insufficient candidates in stratum {strata}")

            best = max(avail, key=lambda c: score_candidate(c, strata))
            selected.append(best)
            used_trajs.add(best["trajectory_id"])
            sub_counts[best["sub_dataset"]] += 1

    # Pick strata ordered by fewest distinct available trajectories first so all 15 come from distinct trajectories!
    stratum_order = sorted(
        TARGET_QUOTAS.keys(),
        key=lambda st: (len({c["trajectory_id"] for c in cand_sorted if c["strata"] == st}), st),
    )
    for st in stratum_order:
        pick_from_stratum(st, TARGET_QUOTAS[st])

    # Sort final 15 deterministically by (strata_order, sub_dataset, target_id) for clean manifest
    strata_rank = {"1_source": 0, "2_source": 1, "3plus_source": 2, "unsupported": 3}
    selected.sort(key=lambda c: (strata_rank[c["strata"]], c["sub_dataset"], c["target_id"]))
    return selected


def assign_balanced_batches(selected: List[Dict[str, Any]], num_batches: int = 3) -> List[List[Dict[str, Any]]]:
    """
    Partition 15 items into 3 balanced batches of 5 items each:
      - Spreads strata evenly across batches (each batch has mix of 1/2/3+/unsupported)
      - Balances total token count across batches so no single batch overflows chat context.
    """
    batches: List[List[Dict[str, Any]]] = [[] for _ in range(num_batches)]
    batch_tokens = [0] * num_batches
    batch_strata: List[Counter[str]] = [Counter() for _ in range(num_batches)]

    # Place heavier items first while keeping strata spread evenly
    ordered = sorted(selected, key=lambda c: (-c["compact_tokens"], c["strata"], c["target_id"]))
    cap = len(selected) // num_batches
    for item in ordered:
        st = item["strata"]
        eligible_idx = [i for i in range(num_batches) if len(batches[i]) < cap]
        best_i = min(
            eligible_idx,
            key=lambda i: (batch_strata[i][st], batch_tokens[i], len(batches[i]), i),
        )
        batches[best_i].append(item)
        batch_tokens[best_i] += item["compact_tokens"]
        batch_strata[best_i][st] += 1

    # Order items inside each batch by target_id for readability
    for b in batches:
        b.sort(key=lambda c: c["target_id"])
    return batches


def recursive_find_forbidden_keys(obj: Any, path: str = "$") -> List[str]:
    hits: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            cur = f"{path}.{k}"
            if k in FORBIDDEN_BLIND_KEYS:
                hits.append(cur)
            hits.extend(recursive_find_forbidden_keys(v, cur))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            hits.extend(recursive_find_forbidden_keys(v, f"{path}[{idx}]"))
    return hits


def build_outputs(
    input_path: pathlib.Path,
    few_shot_path: pathlib.Path,
    out_dir: pathlib.Path,
    seed: int = 20261213,
) -> Dict[str, Any]:
    raw_data = json.loads(input_path.read_text(encoding="utf-8"))
    excluded_trajs = load_excluded_trajectories(few_shot_path)

    candidates: List[Dict[str, Any]] = []
    for traj in raw_data.get("trajectories", []):
        if traj["trajectory_id"] in excluded_trajs:
            continue
        for target in traj.get("targets", []):
            candidates.append(compute_candidate_features(traj, target))

    selected = select_15_targets(candidates, seed=seed)
    assert len(selected) == 15, f"Expected 15 targets, got {len(selected)}"

    # Verify zero overlap with excluded trajectories
    selected_tids = {c["trajectory_id"] for c in selected}
    overlap = selected_tids & excluded_trajs
    assert not overlap, f"Leakage detected! Overlapping trajectories: {overlap}"

    # Verify exact strata quotas
    strata_counts = Counter(c["strata"] for c in selected)
    for st, q in TARGET_QUOTAS.items():
        assert strata_counts[st] == q, f"Stratum {st} mismatch: got {strata_counts[st]}, expected {q}"

    batches = assign_balanced_batches(selected, num_batches=3)
    target_to_batch: Dict[str, int] = {}
    for bi, b_items in enumerate(batches, start=1):
        for it in b_items:
            target_to_batch[it["target_id"]] = bi

    # 1. Build calib_15_human_final_gold.json & calib_15_blind_input.json
    # Group by trajectory_id so no trajectory_id is ever duplicated in trajectories[]
    gold_trajectories: List[Dict[str, Any]] = []
    blind_trajectories: List[Dict[str, Any]] = []
    blind_target_units: List[Dict[str, Any]] = []

    by_traj: Dict[str, List[Dict[str, Any]]] = {}
    traj_order: List[str] = []
    for c in selected:
        tid = c["trajectory_id"]
        if tid not in by_traj:
            by_traj[tid] = []
            traj_order.append(tid)
        by_traj[tid].append(c)

    for tid in traj_order:
        items = by_traj[tid]
        orig_traj = items[0]["traj"]
        max_step = max(it["max_step"] for it in items)
        trunc_calls = truncate_calls(orig_traj["calls"], max_step)

        gold_targets_for_traj = [copy.deepcopy(it["target"]) for it in items]
        gold_trajectories.append(
            {
                "trajectory_id": orig_traj["trajectory_id"],
                "source_domain": orig_traj.get("source_domain", "genmem"),
                "sub_dataset": orig_traj.get("sub_dataset", "unknown"),
                "query": orig_traj.get("query", ""),
                "execution_env": copy.deepcopy(orig_traj.get("execution_env", {})),
                "calls": trunc_calls,
                "targets": gold_targets_for_traj,
            }
        )

        blind_targets_for_traj = []
        for it in items:
            orig_target = it["target"]
            blind_target_obj = {
                "target_id": orig_target["target_id"],
                "call_id": orig_target["call_id"],
                "unit_id": orig_target["unit_id"],
                "text": orig_target["text"],
                "target_role": orig_target.get("target_role", "final_response"),
            }
            blind_targets_for_traj.append(blind_target_obj)
            blind_target_units.append(
                {
                    **blind_target_obj,
                    "trajectory_id": orig_traj["trajectory_id"],
                    "sub_dataset": orig_traj.get("sub_dataset", "unknown"),
                    "batch_id": f"batch_{target_to_batch[orig_target['target_id']]}",
                }
            )

        blind_trajectories.append(
            {
                "trajectory_id": orig_traj["trajectory_id"],
                "source_domain": orig_traj.get("source_domain", "genmem"),
                "sub_dataset": orig_traj.get("sub_dataset", "unknown"),
                "query": orig_traj.get("query", ""),
                "visibility_rule": "Prefix visibility: call_k can cite any unit in call_01..call_k new_context_units and call_01..call_{k-1} output_units.",
                "calls": copy.deepcopy(trunc_calls),
                "targets": blind_targets_for_traj,
            }
        )

    gold_dataset = {
        "schema_version": "memoryflow.module_a.v1",
        "dataset_split": "skill_calibration_15_human_final_gold",
        "description": (
            "Hidden human-verified final ground truth for the 15-target Skill Calibration Suite "
            f"(seed={seed}). Strictly excludes all 3 few_shot_examples.json trajectories. "
            "Calls are truncated strictly at each target's call step_index."
        ),
        "sampling_meta": {
            "seed": seed,
            "source_dataset": str(input_path.name),
            "excluded_trajectories": sorted(excluded_trajs),
            "strata_counts": dict(strata_counts),
            "sub_dataset_counts": dict(Counter(c["sub_dataset"] for c in selected)),
            "unique_trajectories": len(selected_tids),
        },
        "trajectories": gold_trajectories,
    }

    # Validate gold dataset with score_module_a.py!
    gold_errs = validate_gold_dataset(gold_dataset)
    if gold_errs:
        raise RuntimeError("calib_15_human_final_gold.json failed validation:\n" + "\n".join(gold_errs))

    blind_dataset = {
        "schema_version": "memoryflow.module_a.v1",
        "dataset_split": "skill_calibration_15_blind",
        "description": (
            f"Zero-leakage blind input package (15 unseen targets across {len(selected_tids)} distinct trajectories) "
            "for head-to-head GPT 6.3 Astra vs. DeepSeek + ANNOTATION_SKILL.md calibration. "
            "All gold labels, strata, and support flags have been stripped. "
            "Directly runnable via `annotate_with_deepseek.py --input calib_15_blind_input.json --mode full`."
        ),
        "seed": seed,
        "excluded_few_shot_trajectories": sorted(excluded_trajs),
        "target_units": blind_target_units,
        "trajectories": blind_trajectories,
    }

    # Verify zero leakage on blind_dataset
    leak_hits = recursive_find_forbidden_keys(blind_dataset)
    if leak_hits:
        raise RuntimeError(f"Leakage keys detected in blind_dataset: {leak_hits}")

    out_dir.mkdir(parents=True, exist_ok=True)
    batches_dir = out_dir / "batches"
    batches_dir.mkdir(parents=True, exist_ok=True)

    gold_path = out_dir / "calib_15_human_final_gold.json"
    blind_path = out_dir / "calib_15_blind_input.json"
    gold_path.write_text(json.dumps(gold_dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    blind_path.write_text(json.dumps(blind_dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 3. Build compact batches/batch_1..3.json for GPT 6.3 Astra chat UI
    batch_stats: List[Dict[str, Any]] = []
    for bi, b_items in enumerate(batches, start=1):
        b_trajs = []
        b_targets = []
        for c in b_items:
            orig_traj = c["traj"]
            orig_target = c["target"]
            compact_c = compact_calls_for_chat(orig_traj["calls"], c["max_step"])
            t_obj = {
                "target_id": orig_target["target_id"],
                "call_id": orig_target["call_id"],
                "unit_id": orig_target["unit_id"],
                "text": orig_target["text"],
                "target_role": orig_target.get("target_role", "final_response"),
            }
            b_trajs.append(
                {
                    "trajectory_id": orig_traj["trajectory_id"],
                    "source_domain": orig_traj.get("source_domain", "genmem"),
                    "sub_dataset": orig_traj.get("sub_dataset", "unknown"),
                    "query": orig_traj.get("query", ""),
                    "visibility_rule": "Prefix visibility: call_k can cite any unit in call_01..call_k new_context_units and call_01..call_{k-1} output_units.",
                    "calls": compact_c,
                    "target_units": [t_obj],
                }
            )
            b_targets.append({**t_obj, "trajectory_id": orig_traj["trajectory_id"]})

        batch_obj = {
            "schema_version": "memoryflow.module_a.v1",
            "batch_id": f"batch_{bi}",
            "target_count": len(b_targets),
            "note": (
                "Compact zero-leakage blind batch for GPT 6.3 Astra. "
                "Visible units follow strict prefix visibility: call_k may cite any unit in "
                "call_01..call_k new_context_units and call_01..call_{k-1} output_units."
            ),
            "target_units": b_targets,
            "trajectories": b_trajs,
        }
        b_leaks = recursive_find_forbidden_keys(batch_obj)
        if b_leaks:
            raise RuntimeError(f"Leakage keys detected in batch_{bi}: {b_leaks}")

        # Compact single-line-per-unit JSON saves ~30% whitespace tokens while remaining 100% valid JSON
        b_text = json.dumps(batch_obj, ensure_ascii=False, separators=(",", ":")) + "\n"
        b_path = batches_dir / f"batch_{bi}.json"
        b_path.write_text(b_text, encoding="utf-8")
        batch_stats.append(
            {
                "batch_id": f"batch_{bi}",
                "file": f"batches/batch_{bi}.json",
                "targets": len(b_targets),
                "tokens": estimate_tokens(b_text),
                "strata": dict(Counter(c["strata"] for c in b_items)),
                "target_ids": [c["target_id"] for c in b_items],
            }
        )

    # 4. Write calib_15_manifest.md
    manifest_lines: List[str] = [
        "# Module A Skill Calibration 15 — 黄金校验样本清单 (`calib_15_manifest.md`)",
        "",
        f"> **采样随机种子**：`seed = {seed}` ｜ **源数据**：`genmem_100_targets.json`  ",
        f"> **零泄漏隔离**：已严格排除 `few_shot_examples.json` 全部 3 条轨迹（`{'`, `'.join(sorted(excluded_trajs))}`）；`calib_15_blind_input.json` 与 `batches/batch_1..3.json` 经递归键扫描确认 **0 泄漏字段**。  ",
        "> **真值校验**：`calib_15_human_final_gold.json` 已通过 `score_module_a.py --validate-only` 校验（**0 报错**）。",
        "",
        "## 一、总体分布统计",
        "",
        "| 维度 | 分布明细 |",
        "|---|---|",
        f"| **样本规模** | **15 条目标**，覆盖 **{len(selected_tids)} 条互不重复的独立轨迹**（{'1 目标/轨迹，零轨迹内相关' if len(selected_tids) == 15 else '多目标轨迹已按 trajectory_id 合并'}） |",
        f"| **分层配比 (`strata`)** | `1_source`: **{strata_counts['1_source']}** ｜ `2_source`: **{strata_counts['2_source']}** ｜ `3plus_source`: **{strata_counts['3plus_source']}** ｜ `unsupported`: **{strata_counts['unsupported']}** |",
        "| **子数据集 (`sub_dataset`)** | "
        + " ｜ ".join(f"`{k}`: **{v}**" for k, v in sorted(Counter(c["sub_dataset"] for c in selected).items()))
        + " |",
        f"| **多跳/等价富集度** | 跨调用多来源目标（`num_src_calls >= 2`）: **{sum(1 for c in selected if c['num_src_calls'] >= 2)}** 条；含多等价来源组（`equiv > 1`）: **{sum(1 for c in selected if c['num_equiv_sets'] > 1)}** 条 |",
        f"| **Token 估算（精简批格式）** | 15 条合计约 **{sum(c['compact_tokens'] for c in selected):,}** tokens；拆分为 3 批后每批仅 **{min(b['tokens'] for b in batch_stats):,}–{max(b['tokens'] for b in batch_stats):,}** tokens |",
        "",
        "## 二、3 批拆分概览（专供 GPT 6.3 Astra 对话界面防截断）",
        "",
        "| 批次文件 | 目标数 | 估算输入 Token | 分层分布 | 包含目标 ID |",
        "|---|---:|---:|---|---|",
    ]
    for bs in batch_stats:
        st_str = ", ".join(f"{k}:{v}" for k, v in sorted(bs["strata"].items()))
        tids_str = "<br>".join(f"`{x}`" for x in bs["target_ids"])
        manifest_lines.append(
            f"| `{bs['file']}` | {bs['targets']} | ~{bs['tokens']:,} | {st_str} | {tids_str} |"
        )

    manifest_lines.extend(
        [
            "",
            "## 三、15 条黄金校验样本明细（*注：此清单仅供研究员查阅，切勿投喂给盲测模型*）",
            "",
            "| # | 批次 | 轨迹 ID | 子集 | 分层 | 叶子数(等价组) | 跨调用源数 | 截断调用数 | 估算 Token | 目标句（截断预览） |",
            "|---:|---|---|---|---|---:|---:|---:|---:|---|",
        ]
    )

    for idx, c in enumerate(selected, start=1):
        b_label = f"B{target_to_batch[c['target_id']]}"
        preview = c["text"].replace("|", "\\|").replace("\n", " ")
        if len(preview) > 76:
            preview = preview[:73] + "..."
        leaf_desc = (
            "0 (无依据)"
            if not c["is_supported"]
            else f"{c['required_source_count']} ({c['num_equiv_sets']}组)"
        )
        manifest_lines.append(
            f"| {idx} | {b_label} | `{c['trajectory_id']}` (`{c['call_id']}/{c['unit_id']}`) | "
            f"`{c['sub_dataset']}` | `{c['strata']}` | {leaf_desc} | {c['num_src_calls']} | "
            f"{c['max_step']}/{c['total_calls_orig']} | ~{c['compact_tokens']:,} | {preview} |"
        )

    manifest_lines.append("")
    manifest_path = out_dir / "calib_15_manifest.md"
    manifest_path.write_text("\n".join(manifest_lines), encoding="utf-8")

    return {
        "selected_count": len(selected),
        "unique_trajectories": len(selected_tids),
        "strata_counts": dict(strata_counts),
        "sub_dataset_counts": dict(Counter(c["sub_dataset"] for c in selected)),
        "batch_stats": batch_stats,
        "gold_validation_errors": len(gold_errs),
        "blind_leakage_hits": len(leak_hits),
        "outputs": {
            "blind": str(blind_path),
            "gold": str(gold_path),
            "manifest": str(manifest_path),
            "batches_dir": str(batches_dir),
        },
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build zero-leakage 15-target Skill Calibration dataset for Module A."
    )
    parser.add_argument("--input", type=pathlib.Path, default=DEFAULT_INPUT)
    parser.add_argument("--few-shot", type=pathlib.Path, default=DEFAULT_FEW_SHOT)
    parser.add_argument("--out-dir", type=pathlib.Path, default=SCRIPT_DIR)
    parser.add_argument("--seed", type=int, default=20261213)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    summary = build_outputs(
        input_path=args.input,
        few_shot_path=args.few_shot,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
