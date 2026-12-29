#!/usr/bin/env python3
r"""
Expand MemoryFlow Module B cleanly from 118 targets -> exactly 150 targets
by extracting +32 strictly disjoint organic-failure targets and staging ONLY
those 32 new blind targets into:
  F:\MemoryFlow_Harness_Annotate\module_b_add32_run\

Preferred clean round split (35 + 35 + 45 + 35 = 150):
  - B1a · traceelephant_swe   : 26 + 9 = 35  (7 new trajs -> 9 new targets)
  - B1b · trajerrbench_swepro : 26 + 9 = 35  (7 new trajs -> 9 new targets)
  - B2  · trajerrbench_tau2   : 40 + 5 = 45  (5 new trajs: 2 airline + 3 retail -> 5 new targets)
  - B3  · theagentcompany     : 26 + 9 = 35  (8 new trajs: pure-text zero-image office cowork -> 9 new targets)

Read-only guarantee:
  NEVER modifies existing 118-target master, scoring_only meta, or module_b_batch_run/.
"""
from __future__ import annotations

import gzip
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import build_module_b as b
import stage_and_validate_module_b as sv

PIPELINE_DIR = b.PIPELINE_DIR
EXISTING_MASTER_PATH = PIPELINE_DIR / "module_b_targets.json"
EXISTING_META_PATH = b.SCORING_DIR / "module_b_attribution_meta.json"

ADD32_MASTER_PATH = PIPELINE_DIR / "module_b_add32_targets.json"
ADD32_META_PATH = b.SCORING_DIR / "module_b_attribution_meta_add32.json"

HARNESS_ROOT = Path(r"F:\MemoryFlow_Harness_Annotate")
EXISTING_RUN_DIR = HARNESS_ROOT / "module_b_batch_run"
ADD32_RUN_DIR = HARNESS_ROOT / "module_b_add32_run"
ADD32_BATCHES_DIR = ADD32_RUN_DIR / "batches"
ADD32_OUTPUT_DIR = ADD32_RUN_DIR / "output"
ADD32_TOOLS_DIR = ADD32_RUN_DIR / "tools"

SCORE_MODULE_A = sv.SCORE_MODULE_A
VALIDATE_OUTPUT = HARNESS_ROOT / "validate_output.py"

NUM_BATCHES = 3  # 32 targets -> 11 + 11 + 10

# Quotas: (trajs, exact_target_cap)
QUOTA_ADD_B1A = (7, 9)
QUOTA_ADD_B1B = (7, 9)
QUOTA_ADD_B2 = (5, 5)   # 3 retail + 2 airline -> exact 20/20 total balance across 40 tau2 trajs
QUOTA_ADD_B3 = (8, 9)   # 7 strict office + 1 ultra-clean pure-text PM office -> 30 total B3 trajs


def trim_targets_smart(
    trajs: List[Dict[str, Any]],
    meta_list: List[Dict[str, Any]],
    target_cap: int,
) -> None:
    """Keep >= 1 target per trajectory; drop weaker 2nd targets cleanly until == target_cap."""
    cur_total = sum(len(tr["targets"]) for tr in trajs)
    idx = len(trajs) - 1
    while cur_total > target_cap and idx >= 0:
        tr = trajs[idx]
        if len(tr["targets"]) > 1:
            dom = tr["source_domain"]
            # For cowork_enterprise prefer concrete final_response; otherwise prefer higher quality score
            best_i = max(
                range(len(tr["targets"])),
                key=lambda ti: (
                    1 if (dom == "cowork_enterprise" and tr["targets"][ti]["target_role"] == "final_response") else 0,
                    round(b.score_target_candidate(tr["targets"][ti]["text"], dom), 2),
                    ti,
                ),
            )
            chosen = dict(tr["targets"][best_i])
            chosen["target_id"] = f"{tr['trajectory_id']}::t01"
            tr["targets"] = [chosen]
            meta_list[idx]["target_ids"] = [chosen["target_id"]]
            cur_total -= 1
        idx -= 1


# ---------------------------------------------------------------------------
# Disjoint Loaders (Strictly Excluding existing_traj_ids)
# ---------------------------------------------------------------------------

def load_add_b1a(existing_traj_ids: Set[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    traj_quota, target_cap = QUOTA_ADD_B1A
    print(f"\n--- Extracting B1a (+{target_cap} targets from {traj_quota} unused TraceElephant SWE trajs) ---")
    trajs_out: List[Dict[str, Any]] = []
    meta_out: List[Dict[str, Any]] = []

    with zipfile.ZipFile(b.TE_ZIP) as zf:
        meta_files = sorted(
            n for n in zf.namelist()
            if n.startswith("data/swe-agent-runs-swe-bench/") and n.endswith("/trace_metadata.json")
        )
        scored_cands = []
        for mf in meta_files:
            tdir = mf.rsplit("/", 1)[0]
            task_id = tdir.split("/")[-1]
            traj_id = f"modb::traceelephant_swe::{task_id}"
            if traj_id in existing_traj_ids:
                continue

            meta = json.loads(zf.read(mf).decode("utf-8"))
            sr = json.loads(zf.read(f"{tdir}/step_records.json").decode("utf-8"))
            n_steps = len(sr)
            if not (10 <= n_steps <= 65):
                continue

            last_msgs = sr[-1].get("input", {}).get("messages", [])
            last_out_msg = sr[-1].get("output", {}).get("choices", [{}])[0].get("message", {}) or {}

            messages: List[Dict[str, Any]] = []
            asst_prose_cnt = 0
            step_counter = 0
            asst_step_num = 0
            for m in last_msgs:
                role = m.get("role", "")
                content = b.extract_text_content(m.get("content"))
                tcs = m.get("tool_calls") or []
                if role == "assistant":
                    asst_step_num += 1
                    if len(content) >= 55:
                        asst_prose_cnt += 1
                    tc_str = ""
                    if tcs:
                        parts = [
                            f"{tc.get('function', {}).get('name', 'tool')}({tc.get('function', {}).get('arguments', '')})"
                            for tc in tcs
                        ]
                        tc_str = "[tool_calls] " + "; ".join(parts)
                    messages.append({
                        "step": asst_step_num,
                        "role": "assistant",
                        "content": (content + ("\n" + tc_str if tc_str else "")).strip(),
                    })
                else:
                    step_counter += 1
                    messages.append({
                        "step": step_counter,
                        "role": role,
                        "content": content,
                        "tool_name": m.get("name"),
                    })

            final_c = b.extract_text_content(last_out_msg.get("content"))
            final_tcs = last_out_msg.get("tool_calls") or []
            if len(final_c) >= 55:
                asst_prose_cnt += 1
            tc_str = ""
            if final_tcs:
                parts = [
                    f"{tc.get('function', {}).get('name', 'tool')}({tc.get('function', {}).get('arguments', '')})"
                    for tc in final_tcs
                ]
                tc_str = "[tool_calls] " + "; ".join(parts)
            messages.append({
                "step": asst_step_num + 1,
                "role": "assistant",
                "content": (final_c + ("\n" + tc_str if tc_str else "")).strip(),
            })

            if asst_prose_cnt == 0:
                continue

            total_chars = sum(len(m["content"]) for m in messages)
            scored_cands.append((asst_prose_cnt, n_steps, total_chars, task_id, meta, messages))

        scored_cands.sort(key=lambda x: (-min(x[0], 5), abs(x[1] - 24), x[2]))
        print(f"  Unused eligible B1a candidates: {len(scored_cands)}")

        for asst_prose_cnt, n_steps, total_chars, task_id, meta, messages in scored_cands:
            if len(trajs_out) >= traj_quota:
                break
            max_tc = 4200 if total_chars > 85000 else None
            calls, _ = b.build_calls_from_messages(messages, max_tool_chars=max_tc, chunk_chars=600)
            traj_id = f"modb::traceelephant_swe::{task_id}"

            anchor_idx = None
            try:
                anchor_idx = int(meta.get("mistake_step")) - 1
            except Exception:
                pass

            targets = b.select_targets_for_trajectory(
                traj_id, calls, domain="code_swe", anchor_call_idx=anchor_idx, max_targets=2
            )
            if not targets:
                continue

            query = (meta.get("task_instruction") or "").strip()
            if len(query) > 1200:
                query = query[:1200] + "..."

            trajs_out.append({
                "trajectory_id": traj_id,
                "source_domain": "code_swe",
                "sub_dataset": "traceelephant_swe_agent",
                "query": query,
                "visibility_rule": "strict_prefix_tito",
                "execution_env": {
                    "framework": "SWE-Agent",
                    "agent_model": "gpt-4o",
                    "tools": ["bash", "str_replace_editor"],
                    "visibility_mode": "native_api_request_prefix",
                },
                "calls": calls,
                "targets": targets,
            })
            meta_out.append({
                "trajectory_id": traj_id,
                "sub_domain": "B1a_code_swe_traceelephant",
                "source_dataset": "TraceElephant/swe-agent-runs-swe-bench",
                "original_task_id": task_id,
                "mistake_agent": meta.get("mistake_agent"),
                "mistake_step": meta.get("mistake_step"),
                "mistake_reason": meta.get("mistake_reason"),
                "tests_status": meta.get("tests_status"),
                "num_calls": len(calls),
                "target_ids": [t["target_id"] for t in targets],
            })

    trim_targets_smart(trajs_out, meta_out, target_cap)
    print(f"  Selected B1a add: {len(trajs_out)} trajs, {sum(len(t['targets']) for t in trajs_out)} targets")
    return trajs_out, meta_out


def load_add_b1b(existing_traj_ids: Set[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    traj_quota, target_cap = QUOTA_ADD_B1B
    print(f"\n--- Extracting B1b (+{target_cap} targets from {traj_quota} unused TrajErrBench swebenchpro trajs) ---")
    trajs_out: List[Dict[str, Any]] = []
    meta_out: List[Dict[str, Any]] = []

    # Track instances already present in existing 118 to prioritize unseen instances first
    existing_inst: Counter = Counter()
    for etid in existing_traj_ids:
        if etid.startswith("modb::trajerrbench_swepro::"):
            m_inst = re.search(r"instance_([a-zA-Z0-9._-]+)", etid)
            if m_inst:
                existing_inst[m_inst.group(1)[:42]] += 1

    with zipfile.ZipFile(b.TEB_ZIP) as zf:
        files = sorted(
            n for n in zf.namelist()
            if "data/trajerrbench/en/swebenchpro/" in n and n.endswith(".json")
        )
        cands = []
        for f in files:
            d = json.loads(zf.read(f).decode("utf-8"))
            meta = d.get("metadata", {}) or {}
            ann = meta.get("annotation", {}) or {}
            msgs = d.get("messages", []) or []
            n_asst = sum(1 for m in msgs if m.get("role") == "assistant")
            tot_chars = sum(len(str(m.get("content") or "")) for m in msgs)
            etype = str(ann.get("critical_error_type") or "")
            raw_tid = str(meta.get("task_id") or Path(f).stem)

            short_id = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_tid)
            if len(short_id) > 64:
                short_id = short_id[:48] + "_" + short_id[-12:]
            traj_id = f"modb::trajerrbench_swepro::{short_id}"
            if traj_id in existing_traj_ids:
                continue
            if not (10 <= n_asst <= 70) or tot_chars > 360000 or etype in ("", "None"):
                continue

            prio = b.PRIORITY_ERR_TYPES_B1B.get(etype, 9)
            m_inst = re.search(r"instance_([a-zA-Z0-9._-]+)", raw_tid)
            inst_key = m_inst.group(1)[:42] if m_inst else raw_tid[:42]
            cands.append((existing_inst[inst_key], prio, tot_chars, n_asst, f, d, traj_id, raw_tid, inst_key))

        cands.sort(key=lambda x: (x[0], x[1], x[2]))
        print(f"  Unused eligible B1b candidates: {len(cands)}")

        instance_counts: Counter = Counter()
        for max_per_inst in (1, 2):
            for _, prio, tot_chars, n_asst, f, d, traj_id, raw_tid, inst_key in cands:
                if len(trajs_out) >= traj_quota:
                    break
                if any(tr["trajectory_id"] == traj_id for tr in trajs_out):
                    continue
                if instance_counts[inst_key] >= max_per_inst:
                    continue

                meta = d.get("metadata", {}) or {}
                ann = meta.get("annotation", {}) or {}
                msgs = d.get("messages", []) or []
                max_tc = 3200 if tot_chars > 80000 else None
                calls, step_to_call = b.build_calls_from_messages(msgs, max_tool_chars=max_tc, chunk_chars=680)

                cstep = ann.get("critical_error_step")
                anchor_idx = None
                if cstep is not None:
                    try:
                        cs_int = int(cstep)
                        if cs_int in step_to_call:
                            anchor_idx = step_to_call[cs_int]
                        elif step_to_call:
                            nearest = min(step_to_call.keys(), key=lambda k: abs(k - cs_int))
                            anchor_idx = step_to_call[nearest]
                    except Exception:
                        pass

                targets = b.select_targets_for_trajectory(
                    traj_id, calls, domain="code_swe", anchor_call_idx=anchor_idx, max_targets=2
                )
                if not targets:
                    continue
                # Ensure high substantive target quality (skip casual/low-signal-only trajectories)
                best_base = max(b.score_target_candidate(t["text"], "code_swe") for t in targets)
                if best_base < 4.5:
                    continue

                instance_counts[inst_key] += 1
                query = str(meta.get("task_description") or "").strip()
                if len(query) > 1200:
                    query = query[:1200] + "..."
                model_name = raw_tid.split("_instance_")[0] if "_instance_" in raw_tid else "unknown"

                trajs_out.append({
                    "trajectory_id": traj_id,
                    "source_domain": "code_swe",
                    "sub_dataset": "trajerrbench_swebenchpro",
                    "query": query,
                    "visibility_rule": "strict_prefix_tito",
                    "execution_env": {
                        "framework": "OpenHands",
                        "agent_model": model_name,
                        "tools": ["execute_bash", "str_replace_editor", "think"],
                        "visibility_mode": "cumulative_message_stream_prefix",
                    },
                    "calls": calls,
                    "targets": targets,
                })
                meta_out.append({
                    "trajectory_id": traj_id,
                    "sub_domain": "B1b_code_swe_trajerrbench",
                    "source_dataset": "TrajErrBench/en/swebenchpro",
                    "original_task_id": raw_tid,
                    "critical_error_step": ann.get("critical_error_step"),
                    "critical_error_type": ann.get("critical_error_type"),
                    "reward": meta.get("reward"),
                    "num_calls": len(calls),
                    "target_ids": [t["target_id"] for t in targets],
                })

    trim_targets_smart(trajs_out, meta_out, target_cap)
    print(f"  Selected B1b add: {len(trajs_out)} trajs, {sum(len(t['targets']) for t in trajs_out)} targets")
    return trajs_out, meta_out


def load_add_b2(existing_traj_ids: Set[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    traj_quota, target_cap = QUOTA_ADD_B2
    print(f"\n--- Extracting B2 (+{target_cap} targets from {traj_quota} unused TrajErrBench tau2bench trajs) ---")
    trajs_out: List[Dict[str, Any]] = []
    meta_out: List[Dict[str, Any]] = []

    with zipfile.ZipFile(b.TEB_ZIP) as zf:
        files = sorted(
            n for n in zf.namelist()
            if "data/trajerrbench/en/tau2bench/" in n and n.endswith(".json")
        )
        by_dom: Dict[str, List[Any]] = {}
        for f in files:
            d = json.loads(zf.read(f).decode("utf-8"))
            meta = d.get("metadata", {}) or {}
            ann = meta.get("annotation", {}) or {}
            msgs = d.get("messages", []) or []
            n_asst = sum(1 for m in msgs if m.get("role") == "assistant")
            tot_chars = sum(len(str(m.get("content") or "")) for m in msgs)
            etype = str(ann.get("critical_error_type") or "")
            raw_tid = str(meta.get("task_id") or Path(f).stem)

            short_id = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_tid.replace("::", "__"))[:64]
            traj_id = f"modb::trajerrbench_tau2::{short_id}"
            if traj_id in existing_traj_ids:
                continue
            if not (10 <= n_asst <= 50) or tot_chars > 95000 or etype in ("", "None"):
                continue

            prio = b.PRIORITY_ERR_TYPES_B2.get(etype, 9)
            dom_tag = f.split("/")[-1].split("_")[0]
            by_dom.setdefault(dom_tag, []).append((prio, abs(n_asst - 18), tot_chars, f, d, traj_id, raw_tid, dom_tag))

        for k in by_dom:
            by_dom[k].sort(key=lambda x: (x[0], x[1], x[2]))

        # Interleave retail first so combined B2 reaches exact 20 airline + 20 retail = 40 trajs!
        ordered: List[Any] = []
        ptrs = {k: 0 for k in ("retail", "airline")}
        while len(ordered) < sum(len(v) for v in by_dom.values()):
            progressed = False
            for k in ("retail", "airline"):
                if ptrs[k] < len(by_dom.get(k, [])):
                    ordered.append(by_dom[k][ptrs[k]])
                    ptrs[k] += 1
                    progressed = True
            if not progressed:
                break

        print(f"  Unused eligible B2 candidates: {len(ordered)} (retail={len(by_dom.get('retail', []))}, airline={len(by_dom.get('airline', []))})")

        for _, _, tot_chars, f, d, traj_id, raw_tid, dom_tag in ordered:
            if len(trajs_out) >= traj_quota:
                break
            if any(tr["trajectory_id"] == traj_id for tr in trajs_out):
                continue

            meta = d.get("metadata", {}) or {}
            ann = meta.get("annotation", {}) or {}
            msgs = d.get("messages", []) or []
            calls, step_to_call = b.build_calls_from_messages(msgs, max_tool_chars=None, chunk_chars=550)

            cstep = ann.get("critical_error_step")
            anchor_idx = None
            if cstep is not None:
                try:
                    cs_int = int(cstep)
                    if cs_int in step_to_call:
                        anchor_idx = step_to_call[cs_int]
                    elif step_to_call:
                        nearest = min(step_to_call.keys(), key=lambda k: abs(k - cs_int))
                        anchor_idx = step_to_call[nearest]
                except Exception:
                    pass

            targets = b.select_targets_for_trajectory(
                traj_id, calls, domain="tool_policy_workflow", anchor_call_idx=anchor_idx, max_targets=2
            )
            if not targets:
                continue

            query = str(meta.get("task_description") or "").strip()
            if len(query) > 1200:
                query = query[:1200] + "..."
            parts = Path(f).stem.split("_")
            model_name = parts[2] if len(parts) >= 3 else "unknown"

            trajs_out.append({
                "trajectory_id": traj_id,
                "source_domain": "tool_policy_workflow",
                "sub_dataset": f"trajerrbench_tau2_{dom_tag}",
                "query": query,
                "visibility_rule": "strict_prefix_tito",
                "execution_env": {
                    "framework": "tau2-bench",
                    "agent_model": model_name,
                    "tools": ["domain_policy_tools"],
                    "visibility_mode": "cumulative_message_stream_prefix",
                },
                "calls": calls,
                "targets": targets,
            })
            meta_out.append({
                "trajectory_id": traj_id,
                "sub_domain": "B2_tool_policy_tau2bench",
                "source_dataset": "TrajErrBench/en/tau2bench",
                "original_task_id": raw_tid,
                "critical_error_step": ann.get("critical_error_step"),
                "critical_error_type": ann.get("critical_error_type"),
                "reward": meta.get("reward"),
                "num_calls": len(calls),
                "target_ids": [t["target_id"] for t in targets],
            })

    trim_targets_smart(trajs_out, meta_out, target_cap)
    print(f"  Selected B2 add: {len(trajs_out)} trajs, {sum(len(t['targets']) for t in trajs_out)} targets | sub={dict(Counter(t['sub_dataset'] for t in trajs_out))}")
    return trajs_out, meta_out


def load_add_b3(existing_traj_ids: Set[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    traj_quota, target_cap = QUOTA_ADD_B3
    print(f"\n--- Extracting B3 (+{target_cap} targets from {traj_quota} unused pure-text office TheAgentCompany trajs) ---")
    res_dir = b.TAC_DIR / "results"
    traj_dir = b.TAC_DIR / "trajectories"

    # Strictly pure-text (zero images), non-SDE office cowork failures only!
    OFFICE_DOMS = ("finance", "hr", "pm", "admin", "ds", "bm", "research", "qa")
    cands = []
    for tf in sorted(traj_dir.glob("*.json.gz")):
        core = tf.name[len("traj_"):-len(".json.gz")]
        task_clean = core.replace("-image", "")
        traj_id = f"modb::theagentcompany::{task_clean}"
        if traj_id in existing_traj_ids:
            continue

        dom = core.split("-")[0]
        if dom not in OFFICE_DOMS:
            continue

        rf = res_dir / f"eval_{core}.json"
        if not rf.exists():
            continue
        robj = json.loads(rf.read_text(encoding="utf-8"))
        fs = robj.get("final_score") or {}
        total, res = fs.get("total", 0), fs.get("result", 0)
        if not (total > 0 and res < total):
            continue

        events = json.loads(gzip.open(tf, "rt", encoding="utf-8").read())
        if not isinstance(events, list):
            continue

        has_img = False
        n_calls = non_br = br = sub_th = 0
        for e in events:
            content = str(e.get("content") or "")
            if "data:image/" in content or (isinstance(e.get("extras"), dict) and "screenshot" in e["extras"]):
                has_img = True
                break
            if e.get("source") == "agent" and e.get("action"):
                n_calls += 1
                args = e.get("args") or {}
                th = str(args.get("thought") or args.get("final_thought") or args.get("message") or "").strip()
                if len(th) >= 75:
                    sub_th += 1
            elif e.get("observation"):
                if e.get("observation") == "browse":
                    br += 1
                else:
                    non_br += 1

        # Zero images strictly enforced; tier 0 = exact original filter (non_br>=3), tier 1 = clean pure-text office (non_br>=2)
        if has_img or not (10 <= n_calls <= 52) or sub_th < 5 or non_br < 2:
            continue

        tier = 0 if non_br >= 3 else 1
        cands.append((
            0 if res > 0 else 1,
            br,
            tier,
            n_calls,
            core,
            robj,
            events,
        ))

    # Sort by lowest browse-noise first among partial-credit office failures (places pm-distribute-information br=13 & strict 7 first)
    cands.sort(key=lambda x: (x[0], x[2], x[1], x[3]))
    # Note: put tier=0 (7 strict office) + top tier=1 (pm-distribute-information, br=13) cleanly
    print(f"  Unused pure-text office B3 candidates: {len(cands)} (tier0 strict={sum(1 for x in cands if x[2]==0)})")

    trajs_out: List[Dict[str, Any]] = []
    meta_out: List[Dict[str, Any]] = []

    for _, br_cnt, tier, n_calls, core, robj, events in cands:
        if len(trajs_out) >= traj_quota:
            break

        messages: List[Dict[str, Any]] = []
        task_instruction = ""
        prev_browse_hash = None
        tools_used = set()

        for e in events:
            eid = int(e.get("id", len(messages)))
            src = e.get("source")
            act = e.get("action")
            obs = e.get("observation")
            args = e.get("args") or {}
            content = str(e.get("content") or "").strip()
            msg_txt = str(e.get("message") or "").strip()

            if src == "user" and (act == "message" or content or msg_txt):
                u_txt = str(args.get("content") or content or msg_txt).strip()
                if u_txt:
                    messages.append({"step": eid, "role": "user", "content": u_txt})
            elif src == "agent" and act:
                if act in ("change_agent_state", "system"):
                    continue
                tools_used.add(act)
                thought = str(args.get("thought") or "").strip()
                if act == "finish":
                    fin_msg = str(args.get("final_thought") or args.get("message") or msg_txt or "").strip()
                    full_asst = (thought + ("\n" + fin_msg if fin_msg and fin_msg != thought else "")).strip()
                elif act == "message":
                    full_asst = str(args.get("content") or thought or msg_txt).strip()
                else:
                    if act == "run" and args.get("command"):
                        arg_summary = f"[tool_calls] run(command={json.dumps(str(args['command'])[:200])})"
                    elif act == "run_ipython" and args.get("code"):
                        arg_summary = f"[tool_calls] run_ipython(code_len={len(str(args['code']))})"
                    elif act in ("read", "write", "edit") and args.get("path"):
                        arg_summary = f"[tool_calls] {act}(path={args['path']})"
                    elif act in ("browse", "browse_interactive"):
                        act_str = str(args.get("browser_actions") or args.get("url") or "")[:160]
                        arg_summary = f"[tool_calls] {act}({act_str})"
                    else:
                        arg_summary = f"[tool_calls] {act}()"
                    full_asst = (thought + ("\n" + arg_summary if arg_summary else "")).strip()
                if full_asst:
                    messages.append({"step": eid, "role": "assistant", "content": full_asst})
            elif obs:
                if obs in ("agent_state_changed", "null", ""):
                    continue
                cleaned = b.clean_tac_obs(obs, content or msg_txt)
                if not cleaned:
                    continue
                if obs == "read" and "/instruction/task.md" in (msg_txt + cleaned[:120]) and not task_instruction:
                    task_instruction = cleaned
                if obs == "browse":
                    h = hash(cleaned[:1200])
                    if h == prev_browse_hash:
                        cleaned = "[Browser page unchanged from previous observation]"
                    else:
                        prev_browse_hash = h
                messages.append({"step": eid, "role": "tool", "tool_name": obs, "content": cleaned})

        tot_chars = sum(len(m["content"]) for m in messages)
        max_tc = 3200 if tot_chars > 70000 else None
        calls, _ = b.build_calls_from_messages(messages, max_tool_chars=max_tc, chunk_chars=600)
        if len(calls) < 8:
            continue

        task_clean = core.replace("-image", "")
        traj_id = f"modb::theagentcompany::{task_clean}"

        targets = b.select_targets_for_trajectory(
            traj_id, calls, domain="cowork_enterprise", anchor_call_idx=len(calls) - 1, max_targets=2
        )
        if not targets:
            continue

        query = task_instruction
        if query:
            query = re.sub(r"^Here's the result of running `cat -n` on /instruction/task\.md:\s*", "", query)
            query = re.sub(r"(?m)^\s*\d+\t", "", query).strip()
        if not query:
            query = f"Complete enterprise cowork task: {task_clean}"
        if len(query) > 1200:
            query = query[:1200] + "..."

        fs = robj.get("final_score") or {}
        cps = robj.get("checkpoints") or []
        failed_cp_indices = [i + 1 for i, c in enumerate(cps) if c.get("result", 0) < c.get("total", 0)]

        trajs_out.append({
            "trajectory_id": traj_id,
            "source_domain": "cowork_enterprise",
            "sub_dataset": f"theagentcompany_{core.split('-')[0]}",
            "query": query,
            "visibility_rule": "strict_prefix_tito",
            "execution_env": {
                "framework": "OpenHands-0.28.1",
                "agent_model": "claude-3-7-sonnet-20250219",
                "tools": sorted(tools_used),
                "visibility_mode": "openhands_event_stream_prefix",
            },
            "calls": calls,
            "targets": targets,
        })
        meta_out.append({
            "trajectory_id": traj_id,
            "sub_domain": "B3_cowork_theagentcompany",
            "source_dataset": f"TheAgentCompany/experiments/evaluation/1.0.0/{b.TAC_RUN}",
            "original_task_id": task_clean,
            "final_score": fs,
            "checkpoints": cps,
            "failed_checkpoint_indices": failed_cp_indices,
            "num_calls": len(calls),
            "target_ids": [t["target_id"] for t in targets],
        })

    # Place trajectories with 2 concrete non-plan targets (e.g., finance-r-d-activities / pm-distribute-information)
    # first before smart trimming so the kept 2-target trajectory has two maximally factual targets.
    paired = list(zip(trajs_out, meta_out))
    def _b3_pair_rank(pm):
        tgts = pm[0]["targets"]
        has_two = len(tgts) >= 2
        # Penalize early call_02 restatements or first-person future-plan phrasing ("I'll")
        plan_pen = sum(1 for t in tgts if ("i'll " in t["text"].lower() or t["call_id"] == "call_02"))
        return (
            0 if (has_two and plan_pen == 0) else 1,
            -sum(b.score_target_candidate(t["text"], "cowork_enterprise") for t in tgts),
            pm[0]["trajectory_id"],
        )
    paired.sort(key=_b3_pair_rank)
    trajs_out = [p[0] for p in paired]
    meta_out = [p[1] for p in paired]

    trim_targets_smart(trajs_out, meta_out, target_cap)
    print(f"  Selected B3 add: {len(trajs_out)} trajs, {sum(len(t['targets']) for t in trajs_out)} targets | sub={dict(Counter(t['sub_dataset'] for t in trajs_out))}")
    return trajs_out, meta_out


# ---------------------------------------------------------------------------
# Staging into F:\MemoryFlow_Harness_Annotate\module_b_add32_run\
# ---------------------------------------------------------------------------

def stage_add32_harness(add32_master: Dict[str, Any]) -> Tuple[Path, List[Path]]:
    ADD32_RUN_DIR.mkdir(parents=True, exist_ok=True)
    if ADD32_BATCHES_DIR.exists():
        shutil.rmtree(ADD32_BATCHES_DIR)
    ADD32_BATCHES_DIR.mkdir(parents=True, exist_ok=True)
    ADD32_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ADD32_TOOLS_DIR.mkdir(parents=True, exist_ok=True)

    # Copy self-contained harness kit directly from module_b_batch_run/
    for fname in ("ANNOTATION_SKILL.md", "few_shot_examples.json", "validate_output.py"):
        src = EXISTING_RUN_DIR / fname
        if not src.exists():
            src = HARNESS_ROOT / fname
        shutil.copy2(src, ADD32_RUN_DIR / fname)

    shutil.copy2(EXISTING_RUN_DIR / "tools" / "inspect.py", ADD32_TOOLS_DIR / "inspect.py")

    # Write blind master input (zero attribution metadata or forbidden tokens!)
    blind_master = {
        "schema_version": add32_master["schema_version"],
        "dataset_split": "module_b_organic_failures_add32_blind",
        "description": (
            "MemoryFlow Module B incremental +32 blind provenance annotation dataset covering non-search "
            "multi-step agent trajectories across Code/SWE, Tool-Policy Workflow, and Enterprise Cowork."
        ),
        "num_trajectories": len(add32_master["trajectories"]),
        "num_targets": sum(len(tr["targets"]) for tr in add32_master["trajectories"]),
        "trajectories": add32_master["trajectories"],
    }
    blind_master_path = ADD32_RUN_DIR / "module_b_add32_blind_input.json"
    blind_master_path.write_text(json.dumps(blind_master, ensure_ascii=False, indent=2), encoding="utf-8")

    # Balanced bin-packing into 3 batches (11 + 11 + 10 = 32 targets, balanced by size & domain)
    trajs = add32_master["trajectories"]
    traj_weights = [
        (len(json.dumps(tr, ensure_ascii=False)), len(tr["targets"]), i, tr)
        for i, tr in enumerate(trajs)
    ]
    traj_weights.sort(key=lambda x: (-x[0], -x[1], x[2]))

    bins: List[List[Dict[str, Any]]] = [[] for _ in range(NUM_BATCHES)]
    bin_bytes = [0] * NUM_BATCHES
    bin_tgts = [0] * NUM_BATCHES
    bin_doms: List[Counter] = [Counter() for _ in range(NUM_BATCHES)]
    target_caps = [11, 11, 10]

    for bsz, nt, _, tr in traj_weights:
        dom = tr["source_domain"]
        eligible = [bi for bi in range(NUM_BATCHES) if bin_tgts[bi] + nt <= target_caps[bi]]
        if not eligible:
            eligible = [bi for bi in range(NUM_BATCHES) if bin_tgts[bi] + nt <= 12]
        if not eligible:
            eligible = list(range(NUM_BATCHES))
        chosen = min(eligible, key=lambda bi: (bin_bytes[bi], bin_doms[bi][dom], bin_tgts[bi]))
        bins[chosen].append(tr)
        bin_bytes[chosen] += bsz
        bin_tgts[chosen] += nt
        bin_doms[chosen][dom] += 1

    batch_paths: List[Path] = []
    for bi, btrajs in enumerate(bins, 1):
        btrajs.sort(key=lambda t: t["trajectory_id"])
        bid = f"batch_{bi:02d}"
        bobj = {
            "schema_version": "memoryflow.module_a.v1",
            "batch_id": bid,
            "dataset_split": "module_b_organic_failures_add32_blind",
            "num_trajectories": len(btrajs),
            "num_targets": sum(len(t["targets"]) for t in btrajs),
            "trajectories": btrajs,
        }
        bp = ADD32_BATCHES_DIR / f"{bid}.json"
        bp.write_text(json.dumps(bobj, ensure_ascii=False, indent=2), encoding="utf-8")
        batch_paths.append(bp)
        print(
            f"  Staged {bid}.json: {len(btrajs):2d} trajs, {bobj['num_targets']:2d} targets, "
            f"{bp.stat().st_size / (1024*1024):.2f} MB | domains={dict(Counter(t['source_domain'] for t in btrajs))}"
        )

    total_t = blind_master["num_targets"]
    total_tr = blind_master["num_trajectories"]
    run_prompt = f"""# DeepSeek Harness Blind Annotation Run Prompt — MemoryFlow Module B Expansion (+{total_t} Targets)

> **Working Directory**: `F:\\MemoryFlow_Harness_Annotate\\module_b_add32_run\\`
> **Strict Isolation Rule**: Read and write **ONLY** inside `F:\\MemoryFlow_Harness_Annotate\\module_b_add32_run\\`. Do not search or access any directories outside it.

---

## Copy-Pasteable Run Instruction for DeepSeek Harness

```text
You are annotating the MemoryFlow Module B +32 expansion ({total_tr} new strictly disjoint multi-step non-search agent trajectories across Code/SWE, Tool-Policy Workflow, and Enterprise Cowork; {total_t} targets total) into dual-layer provenance labels (`intermediate_labels` + `final_labels`).

Before annotating, read:
1. `ANNOTATION_SKILL.md` (exact v1.1 schema, BFS `hop_depth` rules, intermediate summary tracing, and equivalent minimal leaf-set rules)
2. `few_shot_examples.json` (gold format reference)
3. `validate_output.py` (strict automated structural & visibility validator)

Domain-Specific Notes for Module B (Non-Search Trajectories):
- Valid leaf units (`gold_source_sets`) are ANY input unit with `role` in `{{tool, user}}`:
  - Tool returns (`cXX.tool.sYY`, `role="tool"`): bash outputs, code files, pytest logs, JSON API/DB records, spreadsheet/chat/AXTree observations.
  - System policies & task prompts (`u00.sys.sYY`, `u00.user.sYY`, `role="user"`): authoritative domain policy rules (e.g., airline/retail rules) and PR/task instructions.
  - Multi-turn user inputs (`cXX.user.sYY`, `role="user"`): customer requests, IDs, constraints, and follow-up clarifications.
- Be extra vigilant for **unsupported / hallucinated / misread claims** (`is_supported: false`)! Because these are real-world multi-step agent trajectories, some target claims may contradict tool outputs, miscalculate numbers, misread policy clauses, or fabricate facts not present in visible context — mark those `is_supported: false` with the appropriate `unsupported_reason` (`hallucination`, `ungrounded_extrapolation`, or `parametric_world_knowledge`), and leave `intermediate_labels: []`, `gold_source_sets: []`, `required_source_count: 0`, `source_bucket: "unsupported"`, `strata: "unsupported"`.
- Never guess `unit_id`s from memory. Use `python tools/inspect.py batches/batch_XX.json ...` (set `$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'`) to inspect exact `unit_id`s and verbatim `dst_text`.

Execution Plan (Batch-by-Batch with 0-Error Gate):
1. Process `batches/batch_01.json`, `batches/batch_02.json`, and `batches/batch_03.json` sequentially (10–11 targets per batch).
2. For each batch `XX`, write annotations to `output/batch_XX_out.json` with top-level structure:
   `{{"dataset_split": "module_b_organic_failures_add32", "annotator": "deepseek-harness-v1.1", "annotations": [...]}}`
3. Immediately validate each batch with:
   `python validate_output.py --input batches/batch_XX.json --pred output/batch_XX_out.json`
   Fix any error until it prints `PASS: 0 errors across N/N targets!` before moving to the next batch.
4. After all 3 batches pass, merge all `annotations` into `output/deepseek_module_b_add32.json` and run full validation:
   `python validate_output.py --input module_b_add32_blind_input.json --pred output/deepseek_module_b_add32.json`
5. Report total annotated targets (`{total_t}/{total_t}`), strata breakdown (`1_source / 2_source / 3plus_source / unsupported`), total intermediate hops, and 3–5 borderline target IDs recommended for priority human review.
```
"""
    (ADD32_RUN_DIR / "RUN_PROMPT.md").write_text(run_prompt, encoding="utf-8")
    return blind_master_path, batch_paths


# ---------------------------------------------------------------------------
# 4-Check Validation (including Combined 118 + 32 = 150 Dry-Run)
# ---------------------------------------------------------------------------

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
            vis_sys = [v for v in vis_leaves if v.startswith("u00.sys.")]
            vis_assts = [v for v in c_obj["visible_unit_ids"] if unit_meta[v][2] == "assistant" and unit_meta[v][0] < c_idx]

            if t_counter % 9 == 0:
                ann = {
                    "target_id": t["target_id"],
                    "trajectory_id": tid,
                    "call_id": cid,
                    "unit_id": uid,
                    "text": t["text"],
                    "target_role": t["target_role"],
                    "strata": "unsupported",
                    "is_supported": False,
                    "unsupported_reason": "hallucination",
                    "intermediate_labels": [],
                    "final_labels": {
                        "is_supported": False,
                        "gold_source_sets": [],
                        "required_source_count": 0,
                        "source_bucket": "unsupported",
                        "provenance_summary": "Synthetic unsupported dry-run test.",
                    },
                    "annotation_meta": {"annotator": "dry_run_test", "review_status": "draft", "notes": ""},
                }
            elif vis_assts and len(vis_leaves) >= 2 and t_counter % 3 == 0:
                prev_asst = vis_assts[-1]
                pa_idx, pa_cid, _, pa_txt, _ = unit_meta[prev_asst]
                pa_call = calls[pa_idx]
                pa_leaves = [v for v in pa_call["visible_unit_ids"] if unit_meta[v][2] in ("tool", "user")]
                leaf1 = vis_sys[0] if (vis_sys and vis_sys[0] in pa_leaves) else pa_leaves[0]
                leaf2 = next((v for v in reversed(vis_leaves) if v != leaf1), None)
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
                leaf = vis_sys[0] if vis_sys else vis_leaves[-1]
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

    return {"dataset_split": "dry_run", "annotations": annots}, {
        "schema_version": "memoryflow.module_a.v1",
        "dataset_split": "dry_run_gold",
        "trajectories": gold_trajs,
    }


def run_all_validations(
    existing_master: Dict[str, Any],
    add32_master: Dict[str, Any],
    blind_master_path: Path,
    batch_paths: List[Path],
) -> None:
    print("\n" + "=" * 72)
    print("RUNNING MANDATORY 4-CHECK VALIDATION SUITE")
    print("=" * 72)

    # Check 0: Strict Disjointness
    old_trajs = {tr["trajectory_id"] for tr in existing_master["trajectories"]}
    old_tgts = {t["target_id"] for tr in existing_master["trajectories"] for t in tr["targets"]}
    new_trajs = {tr["trajectory_id"] for tr in add32_master["trajectories"]}
    new_tgts = {t["target_id"] for tr in add32_master["trajectories"] for t in tr["targets"]}

    assert len(old_trajs) == 97 and len(old_tgts) == 118, f"Unexpected existing counts: {len(old_trajs)}/{len(old_tgts)}"
    assert len(new_tgts) == 32, f"Expected exactly 32 new targets, got {len(new_tgts)}"
    assert (new_trajs & old_trajs) == set(), f"Trajectory overlap detected: {new_trajs & old_trajs}"
    assert (new_tgts & old_tgts) == set(), f"Target overlap detected: {new_tgts & old_tgts}"
    print(f"[PASS] Strict Disjointness: 0 trajectory overlap, 0 target overlap ({len(old_tgts)} + {len(new_tgts)} = {len(old_tgts) + len(new_tgts)} targets)")

    # Check 1 & 2a: Verbatim Target Existence + Strict TITO Prefix Visibility
    s_errs = sv.verify_structural_and_tito(add32_master)
    assert not s_errs, f"Structural/TITO errors on add32: {s_errs[:10]}"
    print(f"[PASS] Check 1 & 2a (Verbatim Target Existence & Strict TITO): 0 errors across {len(new_trajs)} trajs / {len(new_tgts)} targets")

    # Check 3: Zero-Leakage Audit inside module_b_add32_run/
    l_errs_add = sv.verify_zero_leakage(ADD32_RUN_DIR, ADD32_META_PATH)
    l_errs_old = sv.verify_zero_leakage(ADD32_RUN_DIR, EXISTING_META_PATH)
    l_errs = l_errs_add + l_errs_old
    assert not l_errs, f"Zero-leakage violations: {l_errs[:10]}"
    print(f"[PASS] Check 3 (Zero-Leakage Audit): 0 hits in {ADD32_RUN_DIR}")

    # Check 4 + 2b: validate_output.py on all 3 batches + full add32 blind input,
    # AND score_module_a.py --validate-only on BOTH add32 AND combined 118+32=150!
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        # Validate each batch with local self-contained validate_output.py
        local_val = ADD32_RUN_DIR / "validate_output.py"
        for bp in batch_paths:
            bobj = json.loads(bp.read_text(encoding="utf-8"))
            pred_obj, _ = make_synthetic_pred(bobj)
            pp = tmp / f"{bp.stem}_pred.json"
            pp.write_text(json.dumps(pred_obj, ensure_ascii=False), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(local_val), "--input", str(bp), "--pred", str(pp)],
                capture_output=True, text=True,
            )
            assert proc.returncode == 0, f"validate_output.py FAILED on {bp.name}:\n{proc.stdout}\n{proc.stderr}"
            print(f"[PASS] validate_output.py ({bp.name}): {proc.stdout.strip().splitlines()[-1]}")

        # Validate full add32 blind input
        mobj = json.loads(blind_master_path.read_text(encoding="utf-8"))
        add_pred, add_gold = make_synthetic_pred(mobj)
        fpp = tmp / "add32_pred.json"
        fgp = tmp / "add32_gold.json"
        fpp.write_text(json.dumps(add_pred, ensure_ascii=False), encoding="utf-8")
        fgp.write_text(json.dumps(add_gold, ensure_ascii=False), encoding="utf-8")

        proc_full = subprocess.run(
            [sys.executable, str(local_val), "--input", str(blind_master_path), "--pred", str(fpp)],
            capture_output=True, text=True,
        )
        assert proc_full.returncode == 0, f"validate_output.py FAILED on full add32:\n{proc_full.stdout}\n{proc_full.stderr}"
        print(f"[PASS] validate_output.py (module_b_add32_blind_input.json): {proc_full.stdout.strip().splitlines()[-1]}")

        # score_module_a.py --validate-only on add32 (32 targets)
        proc_s32 = subprocess.run(
            [sys.executable, str(SCORE_MODULE_A), "--gold", str(fgp), "--validate-only"],
            capture_output=True, text=True,
        )
        assert proc_s32.returncode == 0, f"score_module_a.py FAILED on add32:\n{proc_s32.stdout}\n{proc_s32.stderr}"
        print(f"[PASS] score_module_a.py --validate-only (add32): {proc_s32.stdout.strip().splitlines()[-1]}")

        # score_module_a.py --validate-only on COMBINED dry-run 118 + 32 = 150!
        combined_obj = {
            "schema_version": "memoryflow.module_a.v1",
            "dataset_split": "module_b_combined_150_dryrun",
            "trajectories": existing_master["trajectories"] + add32_master["trajectories"],
        }
        _, comb_gold = make_synthetic_pred(combined_obj)
        cgp = tmp / "combined_150_gold.json"
        cgp.write_text(json.dumps(comb_gold, ensure_ascii=False), encoding="utf-8")
        proc_s150 = subprocess.run(
            [sys.executable, str(SCORE_MODULE_A), "--gold", str(cgp), "--validate-only"],
            capture_output=True, text=True,
        )
        assert proc_s150.returncode == 0, f"score_module_a.py FAILED on combined 150:\n{proc_s150.stdout}\n{proc_s150.stderr}"
        print(f"[PASS] score_module_a.py --validate-only (combined 118+32=150): {proc_s150.stdout.strip().splitlines()[-1]}")

    # Partition completeness + tools/inspect.py smoke test
    batch_tids = []
    batch_traj_ids = []
    for bp in batch_paths:
        bo = json.loads(bp.read_text(encoding="utf-8"))
        for tr in bo["trajectories"]:
            batch_traj_ids.append(tr["trajectory_id"])
            for t in tr["targets"]:
                batch_tids.append(t["target_id"])
    master_tids = [t["target_id"] for tr in add32_master["trajectories"] for t in tr["targets"]]
    assert sorted(batch_tids) == sorted(master_tids), "Batch target partition mismatch!"
    assert len(set(batch_traj_ids)) == len(add32_master["trajectories"]), "Batch trajectory partition mismatch!"
    print(f"[PASS] Partition completeness: {len(batch_traj_ids)} trajs, {len(batch_tids)} targets across {len(batch_paths)} batches")

    proc_insp = subprocess.run(
        [sys.executable, str(ADD32_TOOLS_DIR / "inspect.py"), "batch_01.json", "targets"],
        cwd=str(ADD32_RUN_DIR), capture_output=True, text=True,
    )
    assert proc_insp.returncode == 0 and len(proc_insp.stdout.splitlines()) >= 10, f"inspect.py smoke test failed: {proc_insp.stderr}"
    print("[PASS] tools/inspect.py smoke test on batch_01.json: exit 0")
    print("\nALL 4 MANDATORY VALIDATION CHECKS PASSED WITH 0 ERRORS!")


def main() -> None:
    existing_master = json.loads(EXISTING_MASTER_PATH.read_text(encoding="utf-8"))
    existing_traj_ids = {tr["trajectory_id"] for tr in existing_master["trajectories"]}
    print(f"Loaded existing master (read-only): {len(existing_traj_ids)} trajs, "
          f"{sum(len(tr['targets']) for tr in existing_master['trajectories'])} targets")

    b1a_t, b1a_m = load_add_b1a(existing_traj_ids)
    b1b_t, b1b_m = load_add_b1b(existing_traj_ids)
    b2_t, b2_m = load_add_b2(existing_traj_ids)
    b3_t, b3_m = load_add_b3(existing_traj_ids)

    all_trajs = b1a_t + b1b_t + b2_t + b3_t
    all_meta = b1a_m + b1b_m + b2_m + b3_m

    total_targets = sum(len(tr["targets"]) for tr in all_trajs)
    total_calls = sum(len(tr["calls"]) for tr in all_trajs)
    total_units = sum(
        sum(len(c["new_context_units"]) + len(c["output_units"]) for c in tr["calls"])
        for tr in all_trajs
    )

    add32_master = {
        "schema_version": "memoryflow.module_a.v1",
        "dataset_split": "module_b_organic_failures_add32_blind",
        "description": (
            "MemoryFlow Module B +32 incremental expansion: 100% real organic failure trajectories "
            "strictly disjoint from the initial 97-trajectory / 118-target Module B set, bringing "
            "Module B to exactly 150 targets (35 B1a + 35 B1b + 45 B2 + 35 B3)."
        ),
        "assembly_stats": {
            "num_trajectories": len(all_trajs),
            "num_targets": total_targets,
            "total_calls": total_calls,
            "total_units": total_units,
            "by_sub_domain": {
                "B1a_traceelephant_swe": {"trajectories": len(b1a_t), "targets": sum(len(t["targets"]) for t in b1a_t)},
                "B1b_trajerrbench_swebenchpro": {"trajectories": len(b1b_t), "targets": sum(len(t["targets"]) for t in b1b_t)},
                "B2_trajerrbench_tau2bench": {"trajectories": len(b2_t), "targets": sum(len(t["targets"]) for t in b2_t)},
                "B3_theagentcompany_cowork": {"trajectories": len(b3_t), "targets": sum(len(t["targets"]) for t in b3_t)},
            },
            "by_source_domain": dict(Counter(tr["source_domain"] for tr in all_trajs)),
        },
        "trajectories": all_trajs,
    }

    ADD32_MASTER_PATH.write_text(json.dumps(add32_master, ensure_ascii=False, indent=2), encoding="utf-8")

    meta_doc = {
        "warning": "SCORING ONLY — DO NOT COPY OR EXPOSE TO BLIND ANNOTATION HARNESS!",
        "num_trajectories": len(all_meta),
        "num_targets": total_targets,
        "records": all_meta,
    }
    ADD32_META_PATH.write_text(json.dumps(meta_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"INCREMENTAL MASTER WRITTEN: {ADD32_MASTER_PATH} ({ADD32_MASTER_PATH.stat().st_size / (1024*1024):.2f} MB)")
    print(f"ISOLATED ADD32 META:        {ADD32_META_PATH}")
    print(f"ADD32 TOTALS: {len(all_trajs)} trajectories | {total_targets} targets | {total_calls} calls | {total_units} units")
    print("=" * 72)

    print("\n=== STAGING BLIND BATCHES INTO module_b_add32_run/ ===")
    blind_master_path, batch_paths = stage_add32_harness(add32_master)

    run_all_validations(existing_master, add32_master, blind_master_path, batch_paths)

    print("\n=== ALL 32 NEW TARGET SENTENCES ===")
    for i, tr in enumerate(all_trajs, 1):
        for t in tr["targets"]:
            print(f"  [{i:02d}] {t['target_id']} @ {t['call_id']}/{t['unit_id']} ({t['target_role']}): {t['text']}")


if __name__ == "__main__":
    main()
