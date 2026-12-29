#!/usr/bin/env python3
r"""
Build, stage, and run all 4 mandatory validations for the Module C NBA
converter-artifact repair batch (10 trajectories, 12 targets).

Repairs ONLY Category A converter artifacts:
  1. Converter tool-output truncation (`max_tool_chars=9000` -> `None`):
     - modc::nba::codex::rulearena-nba-comp0-048        (2 targets: t01 + t02; restores 5.678% Room MLE & §6(n))
     - modc::nba::openhands::rulearena-nba-comp0-014    (1 target; restores §6(d)/(e)/(f) & Row B)
     - modc::nba::openhands::rulearena-nba-comp0-029    (1 target; restores §6(j)(1)/(3) TPE formulas)
     - modc::nba::openhands::rulearena-nba-comp1-018    (1 target; restores §6(j)(1)(i) & §6(j)(3))
     - modc::nba::openhands::rulearena-nba-comp1-046    (1 target; restores §6(e) 9.12% NTMLE)
     - modc::nba::openhands::rulearena-nba-comp2-027    (1 target; restores Article IX & §8(e)(1))
  2. SP2 subagent missing parent scenario (`u00.user` had 0 scenario facts):
     - modc::nba::sp2::rulearena-nba-comp1-040 (pass, 2t) -> modc::nba::sp2::rulearena-nba-comp0-004 (coder, pass, 2t)
     - modc::nba::sp2::rulearena-nba-comp1-080 (fail, 1t) -> modc::nba::sp2::rulearena-nba-comp1-023 (coder, fail, 1t)
     - modc::nba::sp2::rulearena-nba-comp1-088 (pass, 1t) -> modc::nba::sp2::rulearena-nba-comp1-088 (coder, pass, 1t)
     - modc::nba::sp2::rulearena-nba-comp2-003 (fail, 1t) -> modc::nba::sp2::rulearena-nba-comp0-064 (coder, fail, 1t)

Outputs:
  - f:\AntigravityProject\MemoryFlow\module_c_pipeline\module_c_nba_fix_targets.json
  - f:\AntigravityProject\MemoryFlow\module_c_pipeline\scoring_only\module_c_meta_nba_fix.json
  - F:\MemoryFlow_Harness_Annotate\module_c_nba_fix_run\  (self-contained single batch)
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import build_module_c as bmc  # noqa: E402
import stage_and_validate_module_c as sv  # noqa: E402

PIPELINE_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_c_pipeline")
RAW_DIR = PIPELINE_DIR / "raw_samples"
SCORING_DIR = PIPELINE_DIR / "scoring_only"
DL_V1_PATH = PIPELINE_DIR / "module_c_120_dual_layer_v1.json"
META_V1_PATH = SCORING_DIR / "module_c_meta.json"

FIX_MASTER_PATH = PIPELINE_DIR / "module_c_nba_fix_targets.json"
FIX_META_PATH = SCORING_DIR / "module_c_meta_nba_fix.json"

HARNESS_ROOT = Path(r"F:\MemoryFlow_Harness_Annotate")
FIX_RUN_DIR = HARNESS_ROOT / "module_c_nba_fix_run"
SCORE_MODULE_A = Path(r"f:\AntigravityProject\MemoryFlow\module_a_pipeline\score_module_a.py")
VALIDATE_OUTPUT = HARNESS_ROOT / "validate_output.py"

# 1. Truncated trajectories to rebuild IN-PLACE with max_tool_chars=None (ZERO converter truncation!)
REBUILD_NOTRUNC_SPECS: List[Tuple[str, str, str, int]] = [
    # (old_trajectory_id, framework, task_id, expected_target_count)
    ("modc::nba::codex::rulearena-nba-comp0-048", "codex", "rulearena-nba-comp0-048", 2),
    ("modc::nba::openhands::rulearena-nba-comp0-014", "openhands-sdk", "rulearena-nba-comp0-014", 1),
    ("modc::nba::openhands::rulearena-nba-comp0-029", "openhands-sdk", "rulearena-nba-comp0-029", 1),
    ("modc::nba::openhands::rulearena-nba-comp1-018", "openhands-sdk", "rulearena-nba-comp1-018", 1),
    ("modc::nba::openhands::rulearena-nba-comp1-046", "openhands-sdk", "rulearena-nba-comp1-046", 1),
    ("modc::nba::openhands::rulearena-nba-comp2-027", "openhands-sdk", "rulearena-nba-comp2-027", 1),
]

# 2. Broken SP2 missing-scenario trajectories -> self-contained SP2 coder replacements
SP2_REPLACEMENT_SPECS: List[Dict[str, Any]] = [
    {
        "old_trajectory_id": "modc::nba::sp2::rulearena-nba-comp1-040",
        "old_target_ids": [
            "modc::nba::sp2::rulearena-nba-comp1-040::t01",
            "modc::nba::sp2::rulearena-nba-comp1-040::t02",
        ],
        "new_task_id": "rulearena-nba-comp0-004",
        "new_subagent_task_id": "call_00_JtgqUuxyPupUq8nMRhEt1588",
        "new_subagent_type": "coder",
        "expected_targets": 2,
        "source": "244_scan",
        "reason": "Old SP2 coder prompt had only grep keywords ($=0, no scenario). Replaced with self-contained PASS SP2 coder comp0-004 (full verbatim scenario in u00.user, 2 targets).",
    },
    {
        "old_trajectory_id": "modc::nba::sp2::rulearena-nba-comp1-080",
        "old_target_ids": ["modc::nba::sp2::rulearena-nba-comp1-080::t01"],
        "new_task_id": "rulearena-nba-comp1-023",
        "new_subagent_task_id": "call_00_GYmcrFBpXbgjAyrbPC087193",
        "new_subagent_type": "coder",
        "expected_targets": 1,
        "source": "manifest",
        "reason": "Old SP2 researcher prompt omitted scenario ($=0). Replaced with self-contained FAIL SP2 coder comp1-023 (2,417-char full scenario in u00.user, 1 target).",
    },
    {
        "old_trajectory_id": "modc::nba::sp2::rulearena-nba-comp1-088",
        "old_target_ids": ["modc::nba::sp2::rulearena-nba-comp1-088::t01"],
        "new_task_id": "rulearena-nba-comp1-088",
        "new_subagent_task_id": "call_00_Y2A0kEkTvzcPPKJoY7UI4198",
        "new_subagent_type": "coder",
        "expected_targets": 1,
        "source": "manifest",
        "reason": "Old SP2 researcher prompt omitted scenario ($=0). Replaced with same task's self-contained PASS SP2 coder subagent (1,318-char full scenario in u00.user, 1 target).",
    },
    {
        "old_trajectory_id": "modc::nba::sp2::rulearena-nba-comp2-003",
        "old_target_ids": ["modc::nba::sp2::rulearena-nba-comp2-003::t01"],
        "new_task_id": "rulearena-nba-comp0-064",
        "new_subagent_task_id": "call_00_sPkPwJek7jo6yoWa43aS1792",
        "new_subagent_type": "coder",
        "expected_targets": 1,
        "source": "manifest",
        "reason": "Old SP2 researcher prompt omitted scenario ($=0). Replaced with self-contained FAIL SP2 coder comp0-064 (2,484-char full scenario in u00.user, 1 target).",
    },
]


def load_244_sp2_nba_index() -> Dict[str, Dict[str, Any]]:
    p = SCRIPTS_DIR / "scan_244_output.txt"
    b = p.read_bytes()
    raw = b.decode("utf-16") if b.startswith((b"\xff\xfe", b"\xfe\xff")) else b.decode("utf-8-sig")
    _, jpart = raw.split("___JSON_START___", 1)
    data = json.loads(jpart.strip())
    return {x["task_id"]: x for x in data["sp2"]["nba"]}


def convert_item_no_tool_trunc(
    item: Dict[str, Any],
    max_targets: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    bench = item["benchmark"]
    fw = item["framework"]
    task_id = item["task_id"]

    if fw == "SP2":
        messages, query, tools_used = bmc.load_sp2_messages(item)
    elif fw == "codex":
        messages, query, tools_used = bmc.load_codex_messages(item)
    else:
        messages, query, tools_used = bmc.load_chat_harness_messages(item)

    assert messages, f"Failed to load messages for {fw}/{task_id}"

    # CRITICAL FIX: max_tool_chars=None -> ZERO converter truncation of NBA CBA rulebook!
    calls, trunc_tools = bmc.build_calls_from_messages(
        messages, max_sys_chars=2400, max_tool_chars=None, chunk_chars=620
    )
    assert trunc_tools == 0, f"Expected 0 converter truncations for {task_id}, got {trunc_tools}"
    assert 4 <= len(calls) <= 65, f"Calls out of bounds ({len(calls)}) for {task_id}"

    slug = bmc.FW_SLUG[fw]
    traj_id = f"modc::{bench}::{slug}::{task_id}"
    targets = bmc.select_targets_for_trajectory(traj_id, calls, bench=bench, max_targets=max_targets)
    assert len(targets) == max_targets, f"Expected {max_targets} targets for {traj_id}, got {len(targets)}"

    traj_chars = sum(len(u["text"]) for c in calls for u in c["new_context_units"] + c["output_units"])

    traj_obj = {
        "trajectory_id": traj_id,
        "source_domain": bmc.DOMAIN_LABEL_MAP[bench],
        "sub_dataset": f"{bench}_{slug}",
        "query": query,
        "visibility_rule": "strict_prefix_tito",
        "execution_env": {
            "framework": bmc.FW_DISPLAY[fw],
            "agent_model": item.get("agent_model", "deepseek-flash"),
            "tools": tools_used[:12],
            "visibility_mode": (
                "native_subagent_tito_trace" if fw == "SP2"
                else "native_http_responses_prefix" if fw == "codex"
                else "native_http_chat_prefix"
            ),
        },
        "calls": calls,
        "targets": targets,
    }

    meta_obj = {
        "trajectory_id": traj_id,
        "benchmark": bench,
        "framework": fw,
        "framework_display": bmc.FW_DISPLAY[fw],
        "agent_model": item.get("agent_model", "deepseek-flash"),
        "run_tag": item.get("run_tag", "dcc-20261113-harness"),
        "original_task_id": task_id,
        "subcat": item.get("subcat", bench),
        "subagent_type": item.get("subagent_type"),
        "subagent_task_id": item.get("subagent_task_id"),
        "outcome": item.get("outcome", "unscored_harness"),
        "score_val": item.get("score_val"),
        "raw_metrics": item.get("raw_metrics"),
        "num_calls": len(calls),
        "num_units": sum(len(c["new_context_units"]) + len(c["output_units"]) for c in calls),
        "total_chars": traj_chars,
        "truncated_tool_returns": trunc_tools,
        "target_ids": [t["target_id"] for t in targets],
        "target_roles": [t["target_role"] for t in targets],
    }

    return traj_obj, meta_obj


def verify_structural_generic(doc: Dict[str, Any], expected_targets: int) -> List[str]:
    """Exact copy of Stage & Validate structural + strict TITO + verbatim checks, parameterized by target count."""
    errs: List[str] = []
    seen_trajs: Set[str] = set()
    seen_targets: Set[str] = set()
    valid_roles = {"user", "assistant", "tool"}
    valid_source_types = {"user_query", "tool_return", "intermediate_assistant", "final_assistant"}
    asst_uid_re = re.compile(r"^c\d{2,3}\.asst\.s\d{2,4}$")

    for tr in doc["trajectories"]:
        tid = tr["trajectory_id"]
        if tid in seen_trajs:
            errs.append(f"Duplicate trajectory_id: {tid}")
        seen_trajs.add(tid)

        calls = tr.get("calls", [])
        if not calls:
            errs.append(f"[{tid}] Empty calls[]")
            continue

        expected_visible: List[str] = []
        call_map: Dict[str, Dict[str, Any]] = {}
        call_idx_map: Dict[str, int] = {}
        unit_role_map: Dict[str, str] = {}

        for ci, c in enumerate(calls, 1):
            cid = c["call_id"]
            if c["step_index"] != ci:
                errs.append(f"[{tid}] Non-monotonic step_index at {cid}")
            if cid != f"call_{ci:02d}":
                errs.append(f"[{tid}] Unexpected call_id: {cid}")
            call_map[cid] = c
            call_idx_map[cid] = ci

            for u in c["new_context_units"]:
                if u["role"] not in valid_roles:
                    errs.append(f"[{tid}/{cid}] Invalid input role: {u['role']}")
                if u["source_type"] not in valid_source_types:
                    errs.append(f"[{tid}/{cid}] Invalid input source_type: {u['source_type']}")
                if u["unit_id"] in unit_role_map:
                    errs.append(f"[{tid}/{cid}] Duplicate unit_id: {u['unit_id']}")
                # Verify ZERO converter tool truncation marker ([... N chars omitted ...]) in fix trajectories!
                if u["role"] == "tool" and re.search(r"\[\.\.\.\s+\d+\s+chars omitted\s+\.\.\.\]", u["text"]):
                    errs.append(f"[{tid}/{cid}/{u['unit_id']}] Converter tool truncation marker still present!")
                unit_role_map[u["unit_id"]] = u["role"]
                expected_visible.append(u["unit_id"])

            if c["visible_unit_ids"] != expected_visible:
                errs.append(f"[{tid}/{cid}] Strict TITO prefix mismatch")

            for u in c["output_units"]:
                if u["role"] != "assistant":
                    errs.append(f"[{tid}/{cid}] Output unit non-assistant role")
                if u["source_type"] not in ("intermediate_assistant", "final_assistant"):
                    errs.append(f"[{tid}/{cid}] Invalid output source_type")
                if not asst_uid_re.match(u["unit_id"]):
                    errs.append(f"[{tid}/{cid}] Unexpected assistant unit_id format: {u['unit_id']}")
                if u["unit_id"] in unit_role_map:
                    errs.append(f"[{tid}/{cid}] Duplicate output unit_id: {u['unit_id']}")
                unit_role_map[u["unit_id"]] = u["role"]
                expected_visible.append(u["unit_id"])

        targets = tr.get("targets", [])
        if not targets:
            errs.append(f"[{tid}] Trajectory has 0 targets")
        if len(targets) >= 2:
            cidxs = sorted(call_idx_map.get(t["call_id"], -1) for t in targets)
            for a, b in zip(cidxs, cidxs[1:]):
                if b - a < 2:
                    errs.append(f"[{tid}] Multi-target spacing violation: {cidxs}")

        for t in targets:
            tgid = t["target_id"]
            if tgid in seen_targets:
                errs.append(f"Duplicate target_id: {tgid}")
            seen_targets.add(tgid)
            cid = t["call_id"]
            uid = t["unit_id"]
            txt = t["text"]
            if cid not in call_map:
                errs.append(f"[{tgid}] call_id {cid} not in calls[]")
                continue
            c = call_map[cid]
            matched = [u for u in c["output_units"] if u["unit_id"] == uid]
            if not matched:
                errs.append(f"[{tgid}] unit_id {uid} not found in {cid}.output_units")
            elif matched[0]["text"] != txt:
                errs.append(f"[{tgid}] Target text mismatch vs verbatim {uid}")
            leaves = [v for v in c["visible_unit_ids"] if unit_role_map.get(v) in ("tool", "user")]
            if len(leaves) < 2:
                errs.append(f"[{tgid}] Insufficient upstream leaves ({len(leaves)})")

    if len(seen_targets) != expected_targets:
        errs.append(f"Expected {expected_targets} unique targets, found {len(seen_targets)}")
    return errs


def make_synthetic_pred(blind_obj: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    annots = []
    gold_trajs = []
    t_counter = 0
    for tr in blind_obj["trajectories"]:
        tid = tr["trajectory_id"]
        calls = tr["calls"]
        unit_meta = {}
        for ci, c in enumerate(calls):
            for u in c["new_context_units"]:
                unit_meta[u["unit_id"]] = (ci, c["call_id"], u["role"], u["text"], "in")
            for u in c["output_units"]:
                unit_meta[u["unit_id"]] = (ci, c["call_id"], u["role"], u["text"], "out")

        g_targets = []
        for t in tr["targets"]:
            t_counter += 1
            cid = t["call_id"]
            uid = t["unit_id"]
            c_obj = next(c for c in calls if c["call_id"] == cid)
            c_idx = c_obj["step_index"] - 1

            vis_leaves = [v for v in c_obj["visible_unit_ids"] if unit_meta[v][2] in ("tool", "user")]
            vis_tools = [v for v in vis_leaves if unit_meta[v][2] == "tool"]
            vis_assts = [v for v in c_obj["visible_unit_ids"] if unit_meta[v][2] == "assistant" and unit_meta[v][0] < c_idx]

            if vis_assts and len(vis_leaves) >= 2 and t_counter % 3 == 0:
                prev_asst = vis_assts[-1]
                pa_idx, pa_cid, _, pa_txt, _ = unit_meta[prev_asst]
                pa_call = calls[pa_idx]
                pa_leaves = [v for v in pa_call["visible_unit_ids"] if unit_meta[v][2] in ("tool", "user")]
                leaf1 = pa_leaves[0]
                leaf2 = next((v for v in reversed(vis_tools or vis_leaves) if v != leaf1), None)
                gset = [leaf1, leaf2] if leaf2 else [leaf1]
                bkt = "2_source" if len(gset) == 2 else "1_source"
                h1_src = [prev_asst, leaf2] if leaf2 else [prev_asst]
                ann = {
                    "target_id": t["target_id"],
                    "trajectory_id": tid,
                    "call_id": cid,
                    "unit_id": uid,
                    "text": t["text"],
                    "target_role": t["target_role"],
                    "strata": bkt,
                    "is_supported": True,
                    "unsupported_reason": None,
                    "intermediate_labels": [
                        {
                            "hop_id": "h1",
                            "hop_depth": 1,
                            "dst_call_id": cid,
                            "dst_unit_id": uid,
                            "dst_text": t["text"],
                            "direct_source_sets": [h1_src],
                            "hop_type": "multi_source_synthesis" if len(h1_src) > 1 else "carry_forward",
                            "rationale": "Synthetic 2-hop dry-run.",
                        },
                        {
                            "hop_id": "h2",
                            "hop_depth": 2,
                            "dst_call_id": pa_cid,
                            "dst_unit_id": prev_asst,
                            "dst_text": pa_txt,
                            "direct_source_sets": [[leaf1]],
                            "hop_type": "direct_extract",
                            "rationale": "Synthetic leaf ground dry-run.",
                        },
                    ],
                    "final_labels": {
                        "is_supported": True,
                        "gold_source_sets": [gset],
                        "required_source_count": len(gset),
                        "source_bucket": bkt,
                        "provenance_summary": "Synthetic 2-hop dry-run.",
                    },
                    "annotation_meta": {"annotator": "dry_run_test", "review_status": "draft", "notes": ""},
                }
            else:
                leaf = vis_tools[-1] if vis_tools else vis_leaves[-1]
                ann = {
                    "target_id": t["target_id"],
                    "trajectory_id": tid,
                    "call_id": cid,
                    "unit_id": uid,
                    "text": t["text"],
                    "target_role": t["target_role"],
                    "strata": "1_source",
                    "is_supported": True,
                    "unsupported_reason": None,
                    "intermediate_labels": [
                        {
                            "hop_id": "h1",
                            "hop_depth": 1,
                            "dst_call_id": cid,
                            "dst_unit_id": uid,
                            "dst_text": t["text"],
                            "direct_source_sets": [[leaf]],
                            "hop_type": "direct_extract",
                            "rationale": "Synthetic 1-hop dry-run.",
                        }
                    ],
                    "final_labels": {
                        "is_supported": True,
                        "gold_source_sets": [[leaf]],
                        "required_source_count": 1,
                        "source_bucket": "1_source",
                        "provenance_summary": "Synthetic 1-hop dry-run.",
                    },
                    "annotation_meta": {"annotator": "dry_run_test", "review_status": "draft", "notes": ""},
                }
            annots.append(ann)
            g_targets.append(ann)

        gtr = dict(tr)
        gtr["targets"] = g_targets
        gold_trajs.append(gtr)

    return {"dataset_split": "module_c_nba_fix_dry_run", "annotations": annots}, {
        "schema_version": "memoryflow.module_a.v1",
        "dataset_split": "module_c_nba_fix_dry_run_gold",
        "trajectories": gold_trajs,
    }


def main() -> None:
    manifest = json.loads((RAW_DIR / "selected_manifest.json").read_text(encoding="utf-8"))
    manifest_by_fw_task = {(it["framework"], it["task_id"]): it for it in manifest if it["benchmark"] == "nba"}
    scan244_sp2 = load_244_sp2_nba_index()

    dl_v1 = json.loads(DL_V1_PATH.read_text(encoding="utf-8"))
    meta_v1 = json.loads(META_V1_PATH.read_text(encoding="utf-8"))
    v1_trajs_by_id = {t["trajectory_id"]: t for t in dl_v1["trajectories"]}
    v1_meta_by_id = {r["trajectory_id"]: r for r in meta_v1["records"]}

    fix_trajs: List[Dict[str, Any]] = []
    fix_metas: List[Dict[str, Any]] = []
    repair_mapping: List[Dict[str, Any]] = []
    dropped_old_tids: Set[str] = set()

    print("=== 1. REBUILDING 6 TRUNCATED NBA TRAJECTORIES (max_tool_chars=None) ===")
    for old_tid, fw, task_id, exp_n in REBUILD_NOTRUNC_SPECS:
        item = manifest_by_fw_task[(fw, task_id)]
        tr_obj, mt_obj = convert_item_no_tool_trunc(item, max_targets=exp_n)
        assert tr_obj["trajectory_id"] == old_tid
        # Verify exact same target texts as v1!
        old_texts = [t["text"] for t in v1_trajs_by_id[old_tid]["targets"]]
        new_texts = [t["text"] for t in tr_obj["targets"]]
        assert old_texts == new_texts, f"Target texts shifted for {old_tid}!"
        mt_obj["repair_type"] = "rebuild_untruncated_tool_outputs"
        mt_obj["replaces_trajectory_id"] = old_tid
        mt_obj["replaces_target_ids"] = [t["target_id"] for t in v1_trajs_by_id[old_tid]["targets"]]
        fix_trajs.append(tr_obj)
        fix_metas.append(mt_obj)
        dropped_old_tids.add(old_tid)
        repair_mapping.append({
            "old_trajectory_id": old_tid,
            "old_target_ids": mt_obj["replaces_target_ids"],
            "new_trajectory_id": tr_obj["trajectory_id"],
            "new_target_ids": mt_obj["target_ids"],
            "repair_type": "rebuild_untruncated_tool_outputs",
            "framework": fw,
            "old_total_chars": v1_meta_by_id[old_tid]["total_chars"],
            "new_total_chars": mt_obj["total_chars"],
            "old_truncated_tools": v1_meta_by_id[old_tid]["truncated_tool_returns"],
            "new_truncated_tools": mt_obj["truncated_tool_returns"],
        })
        print(
            f"  [UNTRUNC] {old_tid}: {v1_meta_by_id[old_tid]['total_chars']:,} -> {mt_obj['total_chars']:,} chars | "
            f"trunc {v1_meta_by_id[old_tid]['truncated_tool_returns']} -> 0 | targets={len(tr_obj['targets'])}"
        )

    print("\n=== 2. REPLACING 4 BROKEN SP2 MISSING-SCENARIO TRAJECTORIES (5 TARGETS) ===")
    for spec in SP2_REPLACEMENT_SPECS:
        old_tid = spec["old_trajectory_id"]
        if spec["source"] == "244_scan":
            base_item = dict(scan244_sp2[spec["new_task_id"]])
        else:
            base_item = dict(manifest_by_fw_task[("SP2", spec["new_task_id"])])
        base_item["subagent_task_id"] = spec["new_subagent_task_id"]
        base_item["subagent_type"] = spec["new_subagent_type"]

        tr_obj, mt_obj = convert_item_no_tool_trunc(base_item, max_targets=spec["expected_targets"])
        mt_obj["repair_type"] = "replace_sp2_missing_scenario"
        mt_obj["replaces_trajectory_id"] = old_tid
        mt_obj["replaces_target_ids"] = spec["old_target_ids"]
        mt_obj["repair_reason"] = spec["reason"]
        fix_trajs.append(tr_obj)
        fix_metas.append(mt_obj)
        dropped_old_tids.add(old_tid)
        repair_mapping.append({
            "old_trajectory_id": old_tid,
            "old_target_ids": spec["old_target_ids"],
            "new_trajectory_id": tr_obj["trajectory_id"],
            "new_target_ids": mt_obj["target_ids"],
            "repair_type": "replace_sp2_missing_scenario",
            "framework": "SP2",
            "old_outcome": v1_meta_by_id[old_tid]["outcome"],
            "new_outcome": mt_obj["outcome"],
            "new_subagent_type": mt_obj["subagent_type"],
            "new_total_chars": mt_obj["total_chars"],
            "reason": spec["reason"],
        })
        print(
            f"  [SP2-SWAP] {old_tid} ({len(spec['old_target_ids'])}t, {v1_meta_by_id[old_tid]['outcome']}) -> "
            f"{tr_obj['trajectory_id']} ({mt_obj['subagent_type']}, {len(tr_obj['targets'])}t, {mt_obj['outcome']}, {mt_obj['total_chars']:,} chars)"
        )

    # Sort deterministically by trajectory_id
    paired = sorted(zip(fix_trajs, fix_metas), key=lambda x: x[0]["trajectory_id"])
    fix_trajs = [p[0] for p in paired]
    fix_metas = [p[1] for p in paired]
    total_fix_targets = sum(len(t["targets"]) for t in fix_trajs)
    assert len(fix_trajs) == 10 and total_fix_targets == 12, f"Expected 10 trajs / 12 targets, got {len(fix_trajs)}/{total_fix_targets}"

    # 3. Write BLIND fix master & STRICTLY ISOLATED fix metadata
    fix_master_doc = {
        "schema_version": "memoryflow.module_a.v1",
        "dataset_split": "module_c_nba_fix_blind",
        "description": (
            "MemoryFlow Module C NBA converter-artifact repair batch (10 trajectories, 12 targets): "
            "6 rebuilt with zero tool-output truncation + 4 self-contained SP2 replacements."
        ),
        "num_trajectories": len(fix_trajs),
        "num_targets": total_fix_targets,
        "trajectories": fix_trajs,
    }
    FIX_MASTER_PATH.write_text(json.dumps(fix_master_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # Also build projected full 120-target metadata for reference inside scoring_only/module_c_meta_nba_fix.json
    untouched_metas = [r for r in meta_v1["records"] if r["trajectory_id"] not in dropped_old_tids]
    combined_metas = sorted(untouched_metas + fix_metas, key=lambda r: r["trajectory_id"])
    assert len(combined_metas) == 98
    assert sum(len(r["target_ids"]) for r in combined_metas) == 120

    fix_meta_doc = {
        "description": "STRICTLY ISOLATED Module C NBA repair metadata & old->new merge mapping. NEVER expose to annotators.",
        "num_fix_trajectories": len(fix_metas),
        "num_fix_targets": total_fix_targets,
        "dropped_old_trajectory_ids": sorted(dropped_old_tids),
        "repair_mapping": repair_mapping,
        "fix_records": fix_metas,
        "projected_full_120_summary": {
            "num_trajectories": len(combined_metas),
            "num_targets": sum(len(r["target_ids"]) for r in combined_metas),
            "by_benchmark_framework_targets": {
                f"{b}::{fw}": sum(len(r["target_ids"]) for r in combined_metas if r["benchmark"] == b and r["framework"] == fw)
                for b in ("nba", "clause", "finauditing")
                for fw in ("SP2", "codex", "openhands-sdk", "mini-swe-agent", "opencode")
            },
        },
    }
    FIX_META_PATH.write_text(json.dumps(fix_meta_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved blind fix master -> {FIX_MASTER_PATH}")
    print(f"Saved isolated fix meta -> {FIX_META_PATH}")

    # 4. Stage F:\MemoryFlow_Harness_Annotate\module_c_nba_fix_run\
    print(f"\n=== 3. STAGING SINGLE TINY BATCH UNDER {FIX_RUN_DIR} ===")
    if FIX_RUN_DIR.exists():
        shutil.rmtree(FIX_RUN_DIR)
    (FIX_RUN_DIR / "batches").mkdir(parents=True, exist_ok=True)
    (FIX_RUN_DIR / "output").mkdir(parents=True, exist_ok=True)
    (FIX_RUN_DIR / "tools").mkdir(parents=True, exist_ok=True)

    for fname in ("ANNOTATION_SKILL.md", "few_shot_examples.json", "validate_output.py"):
        src = HARNESS_ROOT / fname
        assert src.exists(), f"Missing shared harness file: {src}"
        shutil.copy2(src, FIX_RUN_DIR / fname)

    # Copy tools/inspect.py from module_c_batch_run/tools/inspect.py
    shutil.copy2(HARNESS_ROOT / "module_c_batch_run" / "tools" / "inspect.py", FIX_RUN_DIR / "tools" / "inspect.py")

    blind_input_path = FIX_RUN_DIR / "module_c_nba_fix_blind_input.json"
    blind_input_path.write_text(json.dumps(fix_master_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    batch_doc = {
        "schema_version": "memoryflow.module_a.v1",
        "batch_id": "batch_01",
        "dataset_split": "module_c_nba_fix_blind",
        "num_trajectories": len(fix_trajs),
        "num_targets": total_fix_targets,
        "trajectories": fix_trajs,
    }
    batch_path = FIX_RUN_DIR / "batches" / "batch_01.json"
    batch_path.write_text(json.dumps(batch_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    mb = batch_path.stat().st_size / (1024 * 1024)
    print(f"  Staged batches/batch_01.json: {len(fix_trajs)} trajs, {total_fix_targets} targets, {mb:.2f} MB")
    assert mb <= 3.5, f"batch_01.json exceeded 3.5 MB ({mb:.2f} MB)!"

    run_prompt = f"""# DeepSeek Harness Blind Annotation Run Prompt — MemoryFlow Module C NBA Repair Batch ({total_fix_targets} Targets)

> **Working Directory**: `F:\\MemoryFlow_Harness_Annotate\\module_c_nba_fix_run\\`
> **Strict Isolation Rule**: Read and write **ONLY** inside `F:\\MemoryFlow_Harness_Annotate\\module_c_nba_fix_run\\` (and read shared reference files already copied here). Do not search or access any directories outside `F:\\MemoryFlow_Harness_Annotate\\`.

---

## Copy-Pasteable Run Instruction for DeepSeek Harness

```text
You are annotating a single small NBA CBA compliance batch for MemoryFlow Module C ({len(fix_trajs)} multi-step agent trajectories, {total_fix_targets} targets total; 1 single batch: `batches/batch_01.json`) into dual-layer provenance labels (`intermediate_labels` + `final_labels`).

Before annotating, read:
1. `ANNOTATION_SKILL.md` (exact v1.1 schema, BFS `hop_depth` rules, intermediate summary tracing, and equivalent minimal leaf-set rules)
2. `few_shot_examples.json` (gold format reference)
3. `validate_output.py` (strict automated structural & visibility validator)

Domain-Specific Notes (NBA CBA Salary Cap Compliance — `dcc_nba_cba`):
- Valid leaf units (`gold_source_sets`) are ANY visible input unit with `role` in `{{tool, user}}`:
  - Tool returns (`cXX.tool.sYY`, `role="tool"`): full untruncated CBA rulebook excerpts (`dcc-rule-0.txt`), task scenario files (`/work/input/task.md`), and Python/bash verification outputs.
  - Task prompts & policies (`u00.user.sYY`, `u00.sys.sYY`, `role="user"`): complete inline NBA trade/signing scenarios and system instructions.
- Every trajectory in this batch has **zero converter tool-output truncation** and **complete visible scenario context**. Trace every claimed threshold, percentage (e.g., 9.12% NTMLE, 5.678% Room MLE, 3.32% BAE, 5%/8% raises, 25%/30%/35% max salary, $250,000 TPE allowance & §6(j)(3) First Apron elimination, Article IX & §8(e)(1) sign-and-trade rules), and team/player figure back to its original visible leaf unit(s) (NOT self-authored answer.txt echoes or hardcoded Python script constants!).
- Still enforce strict grounding (`is_supported: false` if a claim genuinely misreads a visible rule, contains an arithmetic contradiction, or relies on an ungrounded threshold absent from visible context).
- Never guess `unit_id`s from memory. Use `python tools/inspect.py batches/batch_01.json ...` (set `$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'`) to inspect exact `unit_id`s and verbatim `dst_text`.

Execution Plan (Single Batch with 0-Error Gate):
1. Annotate all {total_fix_targets} targets in `batches/batch_01.json`.
2. Write annotations to BOTH `output/batch_01_out.json` and `output/deepseek_module_c_nba_fix_{total_fix_targets}.json` with top-level structure:
   `{{"dataset_split": "module_c_nba_fix", "annotator": "deepseek-harness-v1.1", "annotations": [...]}}`
3. Validate with BOTH commands and fix any error until BOTH print `PASS: 0 errors across {total_fix_targets}/{total_fix_targets} targets!`:
   - `python validate_output.py --input batches/batch_01.json --pred output/batch_01_out.json`
   - `python validate_output.py --input module_c_nba_fix_blind_input.json --pred output/deepseek_module_c_nba_fix_{total_fix_targets}.json`
4. Report total annotated targets (`{total_fix_targets}/{total_fix_targets}`), strata breakdown (`1_source / 2_source / 3plus_source / unsupported`), total intermediate hops, and a one-line grounding summary for each of the {total_fix_targets} targets.
```
"""
    (FIX_RUN_DIR / "RUN_PROMPT.md").write_text(run_prompt, encoding="utf-8")

    # 5. RUN ALL 4 MANDATORY VALIDATIONS!
    print("\n=== 4. RUNNING ALL 4 MANDATORY VALIDATIONS ===")

    # Check 1: Structural, verbatim target text, 0 duplicates, strict-prefix TITO, 0 converter tool truncation
    s_errs_fix = verify_structural_generic(fix_master_doc, expected_targets=12)
    print(f"  [Check 1a] Fix set (10 trajs, 12 targets) structural/TITO/verbatim errors: {len(s_errs_fix)}")
    for e in s_errs_fix[:10]:
        print("    -", e)

    # Combined 120-target structural check
    untouched_trajs = [t for t in dl_v1["trajectories"] if t["trajectory_id"] not in dropped_old_tids]
    assert len(untouched_trajs) == 88
    assert sum(len(t["targets"]) for t in untouched_trajs) == 108
    combined_blind_trajs = sorted(untouched_trajs + fix_trajs, key=lambda t: t["trajectory_id"])
    # Check ID uniqueness across combined 120
    c_traj_ids = [t["trajectory_id"] for t in combined_blind_trajs]
    c_tgt_ids = [tg["target_id"] for t in combined_blind_trajs for tg in t["targets"]]
    assert len(c_traj_ids) == len(set(c_traj_ids)) == 98, "Combined trajectory_id uniqueness failed!"
    assert len(c_tgt_ids) == len(set(c_tgt_ids)) == 120, "Combined target_id uniqueness failed!"
    print(f"  [Check 1b] Combined 120-target uniqueness & partition: PASSED (98 unique trajs, 120 unique targets)")

    # Check 3: Zero-leakage audit
    l_errs = sv.verify_zero_leakage(FIX_RUN_DIR, FIX_META_PATH)
    print(f"  [Check 3] Zero-leakage audit errors: {len(l_errs)}")
    for e in l_errs[:10]:
        print("    -", e)

    # Check 2 & 4: validate_output.py dry-run AND score_module_a.py --validate-only (fix 12 + combined 120!)
    v_errs: List[str] = []
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        fix_pred, fix_gold = make_synthetic_pred(fix_master_doc)
        fp_pred = tmp / "fix_pred.json"
        fp_gold = tmp / "fix_gold.json"
        fp_pred.write_text(json.dumps(fix_pred, ensure_ascii=False), encoding="utf-8")
        fp_gold.write_text(json.dumps(fix_gold, ensure_ascii=False), encoding="utf-8")

        for label, inp_p in [("batches/batch_01.json", batch_path), ("module_c_nba_fix_blind_input.json", blind_input_path)]:
            proc = subprocess.run(
                [sys.executable, str(VALIDATE_OUTPUT), "--input", str(inp_p), "--pred", str(fp_pred)],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                v_errs.append(f"validate_output.py FAILED on {label}:\n{proc.stdout}\n{proc.stderr}")
            else:
                print(f"  [Check 2] validate_output.py ({label}): {proc.stdout.strip().splitlines()[-1]}")

        proc_fix_sc = subprocess.run(
            [sys.executable, str(SCORE_MODULE_A), "--gold", str(fp_gold), "--validate-only"],
            capture_output=True, text=True,
        )
        if proc_fix_sc.returncode != 0:
            v_errs.append(f"score_module_a.py FAILED on fix 12:\n{proc_fix_sc.stdout}\n{proc_fix_sc.stderr}")
        else:
            print(f"  [Check 4a] score_module_a.py --validate-only (fix 12 dry-run): {proc_fix_sc.stdout.strip().splitlines()[-1]}")

        # Combined 120-target dry-run: 88 real annotated untouched trajs (108t) + 10 synthetic dry-run fix trajs (12t)
        combined_gold_doc = {
            "schema_version": "memoryflow.module_a.v1",
            "dataset_split": "module_c_120_combined_dry_run",
            "trajectories": sorted(untouched_trajs + fix_gold["trajectories"], key=lambda t: t["trajectory_id"]),
        }
        fp_comb = tmp / "combined_120_gold.json"
        fp_comb.write_text(json.dumps(combined_gold_doc, ensure_ascii=False), encoding="utf-8")
        proc_comb_sc = subprocess.run(
            [sys.executable, str(SCORE_MODULE_A), "--gold", str(fp_comb), "--validate-only"],
            capture_output=True, text=True,
        )
        if proc_comb_sc.returncode != 0:
            v_errs.append(f"score_module_a.py FAILED on combined 120:\n{proc_comb_sc.stdout}\n{proc_comb_sc.stderr}")
        else:
            print(f"  [Check 4b] score_module_a.py --validate-only (combined 120 dry-run): {proc_comb_sc.stdout.strip().splitlines()[-1]}")

    # Print projected (Benchmark x Framework) table
    print("\n=== 5. PROJECTED (BENCHMARK x FRAMEWORK) MATRIX (EXACT 120 TARGETS) ===")
    fws = ["SP2", "codex", "openhands-sdk", "mini-swe-agent", "opencode"]
    by_bf_tg = Counter()
    by_bf_tr = Counter()
    for r in combined_metas:
        by_bf_tr[(r["benchmark"], r["framework"])] += 1
        by_bf_tg[(r["benchmark"], r["framework"])] += len(r["target_ids"])
    header = f"{'Benchmark':12s} | " + " | ".join(f"{fw:14s}" for fw in fws) + " | Total"
    print(header)
    print("-" * len(header))
    for b in ("nba", "clause", "finauditing"):
        cells = [f"{by_bf_tg[(b, fw)]:2d} ({by_bf_tr[(b, fw)]:2d} tr)   " for fw in fws]
        btg = sum(by_bf_tg[(b, fw)] for fw in fws)
        btr = sum(by_bf_tr[(b, fw)] for fw in fws)
        print(f"{b:12s} | " + " | ".join(cells) + f" | {btg:3d} ({btr:2d} tr)")
    print("-" * len(header))
    tot_cells = [
        f"{sum(by_bf_tg[(b, fw)] for b in ('nba', 'clause', 'finauditing')):2d} ({sum(by_bf_tr[(b, fw)] for b in ('nba', 'clause', 'finauditing')):2d} tr)   "
        for fw in fws
    ]
    print(f"{'TOTAL':12s} | " + " | ".join(tot_cells) + " | 120 (98 tr)")

    # Print SP2 NBA outcome mix
    sp2_nba_out = Counter()
    for r in combined_metas:
        if r["benchmark"] == "nba" and r["framework"] == "SP2":
            sp2_nba_out[r["outcome"]] += len(r["target_ids"])
    print(f"SP2 NBA target outcome mix: {dict(sp2_nba_out)}")

    if s_errs_fix or l_errs or v_errs:
        print("\nOVERALL VALIDATION: FAILED")
        for e in v_errs:
            print("  ERROR:", e)
        sys.exit(1)

    print("\nOVERALL VALIDATION: ALL 4 MANDATORY CHECKS PASSED WITH 0 ERRORS!")


if __name__ == "__main__":
    main()
