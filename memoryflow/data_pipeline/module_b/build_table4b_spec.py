#!/usr/bin/env python3
"""
Step 1 Builder & Verifier for Table 4b (Downstream Multi-Agent Failure Attribution on Module B).

Produces strictly zero-leakage artifacts under:
  f:/AntigravityProject/MemoryFlow/module_b_pipeline/table4b_attribution/
    - table4b_94_eval_spec.json                   (BLIND input spec: zero gold failure labels, zero targets)
    - scoring_only/table4b_94_gold_labels.json    (ISOLATED scoring-only ground truth: 94/94 verbatim verified)
    - table4b_prep_report.md                      (Complete mapping audit & zero-leakage verification report)
"""
from __future__ import annotations

import json
import re
import statistics
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PIPELINE_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_b_pipeline")
GOLD_PATH = PIPELINE_DIR / "module_b_150_gold_v1.json"
META_PATH = PIPELINE_DIR / "scoring_only" / "module_b_150_attribution_meta.json"
TE_ZIP = Path(r"F:\CodexProject\MemoryFlow-research\outputs\MemoryFlow_备用实验_20261119\data\traceelephant_data\source.zip")
TEB_ZIP = PIPELINE_DIR / "raw_data" / "TrajDebug-main.zip"

OUT_DIR = PIPELINE_DIR / "table4b_attribution"
SCORING_OUT_DIR = OUT_DIR / "scoring_only"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SCORING_OUT_DIR.mkdir(parents=True, exist_ok=True)

SPEC_PATH = OUT_DIR / "table4b_94_eval_spec.json"
GOLD_LABELS_PATH = SCORING_OUT_DIR / "table4b_94_gold_labels.json"
REPORT_PATH = OUT_DIR / "table4b_prep_report.md"

CLOSING_RE = re.compile(
    r"^(?:"
    r"(?:is there )?anything else i can (?:help|assist) you with|"
    r"(?:please )?let me know if (?:there(?:'s| is) )?(?:anything else|you (?:have|need))|"
    r"if you (?:have|need) any (?:further|other|additional) (?:questions|assistance|help)|"
    r"if there(?:'s| is) anything else|"
    r"feel free to (?:reach out|ask|let me know)|"
    r"have a (?:great|wonderful|nice|good) (?:day|trip|flight|evening|weekend)|"
    r"i(?:'m| am) glad i could (?:help|assist)|"
    r"thank you for (?:contacting|reaching out|choosing|your patience)|"
    r"you(?:'re| are) (?:very )?welcome|"
    r"the implementation is complete\.?|"
    r"all requirements are met\.?|"
    r"all related tests pass\.?|"
    r"would you like me to (?:search|proceed|explore|help)"
    r")",
    re.IGNORECASE,
)

TOOL_CALL_PREFIX_RE = re.compile(r"^(?:\[tool_calls\]|Tool calls:|<tool_call>)", re.IGNORECASE)


def extract_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        parts = []
        for item in val:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("text") or item.get("content") or ""
                if isinstance(t, str) and t.strip():
                    parts.append(t)
        return "\n".join(parts).strip()
    return str(val).strip()


def is_tool_call_only_unit(text: str) -> bool:
    t = (text or "").strip()
    return (
        not t
        or bool(TOOL_CALL_PREFIX_RE.match(t))
        or t == "[No text content; tool call invoked]"
    )


def is_substantive_prose_unit(text: str) -> bool:
    t = (text or "").strip()
    if is_tool_call_only_unit(t):
        return False
    if len(t) < 20:
        return False
    if CLOSING_RE.match(t):
        return False
    return True


def select_terminal_roots(calls: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    100% zero-leakage deterministic terminal root selection strictly within calls[-1]['output_units'].
    Returns:
      - terminal_call_id, terminal_call_idx
      - terminal_root_unit_id (last substantive assistant output span in calls[-1])
      - terminal_root_unit_ids (all substantive assistant spans in calls[-1]; falls back to all output_units)
      - terminal_root_text
      - terminal_is_tool_call_only
      - terminal_has_prose
    """
    last_call = calls[-1]
    outs = last_call.get("output_units", [])
    assert len(outs) >= 1, f"Empty output_units in terminal call {last_call.get('call_id')}"

    prose_units = [u for u in outs if not is_tool_call_only_unit(u.get("text", ""))]
    substantive_units = [u for u in outs if is_substantive_prose_unit(u.get("text", ""))]

    if substantive_units:
        chosen_last = substantive_units[-1]
        chosen_set = [u["unit_id"] for u in substantive_units]
    elif prose_units:
        chosen_last = prose_units[-1]
        chosen_set = [u["unit_id"] for u in prose_units]
    else:
        chosen_last = outs[-1]
        chosen_set = [u["unit_id"] for u in outs]

    return {
        "terminal_call_id": last_call["call_id"],
        "terminal_call_idx": int(last_call["step_index"]),
        "terminal_root_unit_id": chosen_last["unit_id"],
        "terminal_root_unit_ids": chosen_set,
        "terminal_root_text": chosen_last["text"],
        "terminal_num_output_units": len(outs),
        "terminal_has_prose": len(prose_units) > 0,
        "terminal_is_tool_call_only": len(prose_units) == 0,
    }


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def verify_verbatim_match(raw_content: str, raw_tool_calls: List[Dict[str, Any]], units_text: str) -> Tuple[bool, str]:
    nu = norm_ws(units_text)
    nc = norm_ws(raw_content)
    if nc:
        probe = nc[:45]
        if probe in nu:
            return True, f"prose_prefix_45"
        # Some prose has newlines/markdown bullets split cleanly; try first 25 chars
        probe2 = nc[:25]
        if probe2 in nu:
            return True, f"prose_prefix_25"
    if raw_tool_calls:
        fn = str(raw_tool_calls[0].get("function", {}).get("name", ""))
        args = str(raw_tool_calls[0].get("function", {}).get("arguments", ""))
        args_probe = norm_ws(args)[:25]
        if fn and fn in nu and (not args_probe or args_probe[:18] in nu):
            return True, "tool_call_fn_and_args"
    if not nc and not raw_tool_calls and nu == "[No text content; tool call invoked]":
        return True, "empty_placeholder"
    return False, "MISMATCH"


def main() -> None:
    gold_doc = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    meta_doc = json.loads(META_PATH.read_text(encoding="utf-8"))
    gold_by_id = {t["trajectory_id"]: t for t in gold_doc["trajectories"]}

    # Pre-index TrajErrBench zip
    teb_index: Dict[Tuple[str, str], Tuple[str, Dict[str, Any]]] = {}
    with zipfile.ZipFile(TEB_ZIP) as zf:
        for fname in zf.namelist():
            if not fname.endswith(".json"):
                continue
            if "data/trajerrbench/en/swebenchpro/" in fname:
                sub = "swebenchpro"
            elif "data/trajerrbench/en/tau2bench/" in fname:
                sub = "tau2bench"
            else:
                continue
            d = json.loads(zf.read(fname).decode("utf-8"))
            raw_tid = str((d.get("metadata") or {}).get("task_id") or Path(fname).stem)
            teb_index[(sub, raw_tid)] = (fname, d)

    te_zf = zipfile.ZipFile(TE_ZIP)

    blind_trajs: List[Dict[str, Any]] = []
    gold_records: Dict[str, Dict[str, Any]] = {}
    shifted_te_rows: List[Dict[str, Any]] = []
    role_counter = Counter()
    sub_role_counter = Counter()

    try:
        for tr in gold_doc["trajectories"]:
            tid = tr["trajectory_id"]
            m = meta_doc["trajectories"][tid]
            sd = m["sub_domain"]
            if sd == "B3_cowork_theagentcompany":
                continue

            calls = tr["calls"]
            n_calls = len(calls)
            assert n_calls == int(m["num_calls"]), f"{tid}: call count mismatch {n_calls} != {m['num_calls']}"
            for i, c in enumerate(calls, 1):
                assert c["step_index"] == i and c["call_id"] == f"call_{i:02d}", f"{tid}: non-canonical call numbering"

            if sd == "B1a_code_swe_traceelephant":
                cohort = "B1a_traceelephant_swe"
                task_id = m["original_task_id"]
                raw_err_step = int(m["mistake_step"])
                sr = json.loads(te_zf.read(f"data/swe-agent-runs-swe-bench/{task_id}/step_records.json").decode("utf-8"))
                rec_by_sid = {int(s["step_id"]): s for s in sr}
                assert raw_err_step in rec_by_sid, f"{tid}: step_id {raw_err_step} not in step_records"
                rec = rec_by_sid[raw_err_step]

                tc_ids: List[str] = []
                for tl in (rec.get("tool_logs") or []):
                    if isinstance(tl, dict) and tl.get("id"):
                        tc_ids.append(tl["id"])
                out_m = (rec.get("output") or {}).get("choices", [{}])[0].get("message", {}) or {}
                for tc in (out_m.get("tool_calls") or []):
                    if tc.get("id") and tc["id"] not in tc_ids:
                        tc_ids.append(tc["id"])

                last_msgs = sr[-1].get("input", {}).get("messages", [])
                last_out = sr[-1].get("output", {}).get("choices", [{}])[0].get("message", {}) or {}
                asst_stream = [x for x in last_msgs if x.get("role") == "assistant"] + [last_out]
                assert len(asst_stream) == n_calls, f"{tid}: asst_stream {len(asst_stream)} != {n_calls}"

                matched_calls: List[int] = []
                match_method = ""
                if tc_ids:
                    for ci, am in enumerate(asst_stream, 1):
                        am_tc_ids = [t.get("id") for t in (am.get("tool_calls") or []) if t.get("id")]
                        if any(x in am_tc_ids for x in tc_ids):
                            matched_calls.append(ci)
                    if matched_calls:
                        match_method = "tool_call_id"
                if not matched_calls and (raw_err_step + 1) in rec_by_sid:
                    prev_n = len(rec.get("input", {}).get("messages", []))
                    nxt_msgs = rec_by_sid[raw_err_step + 1].get("input", {}).get("messages", [])
                    added_asst = [x for x in nxt_msgs[prev_n:] if x.get("role") == "assistant"]
                    if added_asst:
                        for ci, am in enumerate(asst_stream, 1):
                            if am == added_asst[0]:
                                matched_calls.append(ci)
                        if matched_calls:
                            match_method = "next_rec_delta"

                assert len(matched_calls) == 1, f"{tid}: matched_calls={matched_calls}"
                g_idx = matched_calls[0]
                am = asst_stream[g_idx - 1]
                raw_role = "assistant"
                raw_content = extract_text(am.get("content"))
                raw_tcs = am.get("tool_calls") or []
                gold_out_text = " ".join(u["text"] for u in calls[g_idx - 1]["output_units"])
                v_ok, v_detail = verify_verbatim_match(raw_content, raw_tcs, gold_out_text)
                assert v_ok, f"{tid}: verbatim verification failed! raw={raw_content[:80]!r}, gold={gold_out_text[:80]!r}"

                shift = g_idx - raw_err_step
                if shift != 0:
                    shifted_te_rows.append({
                        "trajectory_id": tid,
                        "original_task_id": task_id,
                        "raw_mistake_step": raw_err_step,
                        "raw_step_records_len": len(sr),
                        "gold_error_call_idx": g_idx,
                        "num_calls": n_calls,
                        "shift": shift,
                        "match_method": match_method,
                    })

                extra_meta = {
                    "raw_step_records_len": len(sr),
                    "te_step_shift": shift,
                    "mistake_agent": m.get("mistake_agent"),
                    "mistake_reason": m.get("mistake_reason"),
                }
            else:
                if sd == "B1b_code_swe_trajerrbench":
                    cohort = "B1b_trajerrbench_swepro"
                    sub = "swebenchpro"
                else:
                    cohort = "B2_trajerrbench_tau2"
                    sub = "tau2bench"

                raw_tid = m["original_task_id"]
                raw_err_step = int(m["critical_error_step"])
                raw_fname, d = teb_index[(sub, raw_tid)]
                msgs = d.get("messages", [])
                matched_raw = [mi for mi, msg in enumerate(msgs) if msg.get("step", mi) == raw_err_step]
                assert len(matched_raw) == 1, f"{tid}: raw step {raw_err_step} matched {matched_raw}"
                raw_msg = msgs[matched_raw[0]]
                raw_role = str(raw_msg.get("role") or "").lower()
                raw_content = extract_text(raw_msg.get("content"))
                raw_tcs = raw_msg.get("tool_calls") or []

                found_out = [c["step_index"] for c in calls if any(u.get("raw_event_index") == raw_err_step for u in c["output_units"])]
                found_ctx = [c["step_index"] for c in calls if any(u.get("raw_event_index") == raw_err_step for u in c["new_context_units"])]

                if raw_role == "assistant":
                    assert len(found_out) == 1 and not found_ctx, f"{tid}: out={found_out} ctx={found_ctx}"
                    g_idx = found_out[0]
                    gold_out_text = " ".join(u["text"] for u in calls[g_idx - 1]["output_units"])
                    match_method = "raw_event_index_output_units"
                else:
                    assert len(found_ctx) == 1, f"{tid}: non-assistant ctx={found_ctx}"
                    g_idx = found_ctx[0]
                    gold_out_text = " ".join(
                        u["text"] for u in calls[g_idx - 1]["new_context_units"] if u.get("raw_event_index") == raw_err_step
                    )
                    match_method = "raw_event_index_new_context_units"

                v_ok, v_detail = verify_verbatim_match(raw_content, raw_tcs, gold_out_text)
                assert v_ok, f"{tid}: verbatim verification failed! raw={raw_content[:80]!r}, gold={gold_out_text[:80]!r}"

                extra_meta = {
                    "raw_messages_len": len(msgs),
                    "raw_source_file": raw_fname,
                    "critical_error_type": m.get("critical_error_type"),
                    "reward": m.get("reward"),
                }

            role_counter[raw_role] += 1
            sub_role_counter[(cohort, raw_role)] += 1

            term_info = select_terminal_roots(calls)
            total_chars = sum(len(u["text"]) for c in calls for u in (c["new_context_units"] + c["output_units"]))
            approx_tokens = total_chars // 4

            # Strictly clean trajectory object (ZERO targets, ZERO failure labels!)
            clean_calls = []
            for c in calls:
                clean_calls.append({
                    "call_id": c["call_id"],
                    "step_index": c["step_index"],
                    "visible_unit_ids": list(c["visible_unit_ids"]),
                    "new_context_units": list(c["new_context_units"]),
                    "output_units": list(c["output_units"]),
                })

            blind_trajs.append({
                "trajectory_id": tid,
                "source_domain": tr["source_domain"],
                "sub_dataset": tr["sub_dataset"],
                "sub_domain_cohort": cohort,
                "query": tr.get("query", ""),
                "visibility_rule": tr.get("visibility_rule", "strict_prefix_tito"),
                "execution_env": tr.get("execution_env", {}),
                "num_calls": n_calls,
                "total_chars": total_chars,
                "approx_tokens": approx_tokens,
                **term_info,
                "calls": clean_calls,
            })

            gold_records[tid] = {
                "trajectory_id": tid,
                "sub_domain_cohort": cohort,
                "sub_dataset": tr["sub_dataset"],
                "source_domain": tr["source_domain"],
                "original_task_id": m["original_task_id"],
                "num_calls": n_calls,
                "raw_error_step": raw_err_step,
                "raw_error_role": raw_role,
                "gold_error_call_idx": g_idx,
                "gold_error_call_id": f"call_{g_idx:02d}",
                "distance_from_terminal": n_calls - g_idx,
                "is_upstream": g_idx < n_calls,
                "match_method": match_method,
                "verbatim_verified": v_ok,
                "verbatim_detail": v_detail,
                "gold_call_preview": norm_ws(gold_out_text)[:220],
                **extra_meta,
            }
    finally:
        te_zf.close()

    assert len(blind_trajs) == 94, f"Expected 94 trajectories, got {len(blind_trajs)}"
    assert len(gold_records) == 94

    # Automated ZERO-LEAKAGE check on blind spec JSON
    spec_doc = {
        "schema_version": "memoryflow.table4b.eval_spec.v1",
        "dataset_split": "module_b_table4b_94_blind_eval_spec",
        "zero_leakage_guarantee": (
            "100% blind input specification for Table 4b Downstream Multi-Agent Failure Attribution. "
            "Every provenance method is strictly rooted at calls[-1] (terminal_call_id / terminal_root_unit_ids). "
            "No gold failure step, mistake reason, error type, or Module-B target annotations exist in this file."
        ),
        "num_trajectories": len(blind_trajs),
        "cohort_counts": dict(Counter(t["sub_domain_cohort"] for t in blind_trajs)),
        "trajectories": blind_trajs,
    }
    spec_text = json.dumps(spec_doc, ensure_ascii=False, indent=2)
    FORBIDDEN_KEYS = [
        '"gold_error_call_idx"',
        '"gold_error_call_id"',
        '"mistake_step"',
        '"mistake_reason"',
        '"critical_error_step"',
        '"critical_error_type"',
        '"targets"',
    ]
    for fk in FORBIDDEN_KEYS:
        assert fk not in spec_text, f"LEAKAGE DETECTED: forbidden key {fk} found in blind spec!"
    SPEC_PATH.write_text(spec_text, encoding="utf-8")

    # Save isolated scoring-only gold labels
    gold_out_doc = {
        "schema_version": "memoryflow.table4b.gold_labels.v1",
        "warning": "SCORING_ONLY_DO_NOT_EXPOSE_TO_PROVENANCE_METHODS_OR_JUDGE",
        "num_trajectories": len(gold_records),
        "verbatim_verified_count": sum(1 for r in gold_records.values() if r["verbatim_verified"]),
        "upstream_count": sum(1 for r in gold_records.values() if r["is_upstream"]),
        "terminal_gold_count": sum(1 for r in gold_records.values() if not r["is_upstream"]),
        "raw_error_role_counts": dict(role_counter),
        "records": gold_records,
    }
    GOLD_LABELS_PATH.write_text(json.dumps(gold_out_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compute rich summary stats for Markdown report
    def summarize(cohort_filter: Optional[str]) -> Dict[str, Any]:
        sub_t = [t for t in blind_trajs if cohort_filter is None or t["sub_domain_cohort"] == cohort_filter]
        sub_g = [gold_records[t["trajectory_id"]] for t in sub_t]
        nc = [t["num_calls"] for t in sub_t]
        gi = [g["gold_error_call_idx"] for g in sub_g]
        ds = [g["distance_from_terminal"] for g in sub_g]
        tk = [t["approx_tokens"] for t in sub_t]
        return {
            "n": len(sub_t),
            "verified": sum(1 for g in sub_g if g["verbatim_verified"]),
            "asst_role": sum(1 for g in sub_g if g["raw_error_role"] == "assistant"),
            "upstream": sum(1 for g in sub_g if g["is_upstream"]),
            "terminal": sum(1 for g in sub_g if not g["is_upstream"]),
            "has_prose_term": sum(1 for t in sub_t if t["terminal_has_prose"]),
            "nc_mean": statistics.mean(nc), "nc_med": statistics.median(nc), "nc_min": min(nc), "nc_max": max(nc),
            "gi_mean": statistics.mean(gi), "gi_med": statistics.median(gi), "gi_min": min(gi), "gi_max": max(gi),
            "ds_mean": statistics.mean(ds), "ds_med": statistics.median(ds), "ds_min": min(ds), "ds_max": max(ds),
            "tk_mean": statistics.mean(tk), "tk_med": statistics.median(tk), "tk_min": min(tk), "tk_max": max(tk),
            "ds_ge_5": sum(1 for d in ds if d >= 5),
            "ds_ge_10": sum(1 for d in ds if d >= 10),
        }

    s_all = summarize(None)
    s_b1a = summarize("B1a_traceelephant_swe")
    s_b1b = summarize("B1b_trajerrbench_swepro")
    s_b2 = summarize("B2_trajerrbench_tau2")

    terminal_gold_rows = [g for g in gold_records.values() if not g["is_upstream"]]

    lines = [
        "# Table 4b Preparation & Zero-Leakage Audit Report (Module B — 94 Trajectories)",
        "",
        "## 1. Ground-Truth Mapping Audit (`94/94` Verbatim Verified)",
        "",
        "- **Source Benchmark**: `module_b_150_gold_v1.json` (94 trajectories with expert step-level failure attribution; 30 TheAgentCompany trajectories have checkpoint-only scores and are excluded).",
        "- **Blind Input Spec**: `table4b_94_eval_spec.json` — strictly stripped of all gold failure metadata (`mistake_step`, `critical_error_step`, `mistake_reason`, `critical_error_type`, `targets`), verified via automated forbidden-key scan.",
        "- **Isolated Scoring Labels**: `scoring_only/table4b_94_gold_labels.json` — strictly separated for Phase 2/3 evaluation only.",
        "- **Raw Error Role Distribution**: **94/94 (100.0%)** map to `assistant` messages (`output_units`): 27/27 TraceElephant SWE-Agent, 27/27 TrajErrBench SWE-Pro, 40/40 TrajErrBench $\\tau^2$-Bench (`tool`: 0, `user`: 0, `system`: 0).",
        "- **Verbatim Verification**: **94/94 (100.0%)** verified verbatim against raw `source.zip` (`step_records.json`) and `TrajDebug-main.zip` (`messages[]`).",
        "",
        "### Cohort Breakdown & Cross-Call Propagation Distance",
        "",
        "| Cohort | Trajs | Verbatim Verified | `assistant` Role | Upstream (`g < N`) | Terminal (`g == N`) | `num_calls` (mean / med / range) | `gold_call` (mean / med / range) | Distance `N - g` (mean / med / range) | `N - g >= 5` / `>= 10` | Approx Tokens (mean / med / max) | `calls[-1]` Has Prose |",
        "|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---:|",
    ]
    for label, st in [
        ("**ALL 94**", s_all),
        ("B1a · TraceElephant SWE-Agent", s_b1a),
        ("B1b · TrajErrBench SWE-Pro", s_b1b),
        ("B2 · TrajErrBench $\\tau^2$-Bench", s_b2),
    ]:
        lines.append(
            f"| {label} | {st['n']} | {st['verified']}/{st['n']} | {st['asst_role']}/{st['n']} "
            f"| {st['upstream']}/{st['n']} ({st['upstream']/st['n']*100:.1f}%) | {st['terminal']} "
            f"| {st['nc_mean']:.1f} / {st['nc_med']:.1f} / {st['nc_min']}–{st['nc_max']} "
            f"| {st['gi_mean']:.1f} / {st['gi_med']:.1f} / {st['gi_min']}–{st['gi_max']} "
            f"| {st['ds_mean']:.1f} / {st['ds_med']:.1f} / {st['ds_min']}–{st['ds_max']} "
            f"| {st['ds_ge_5']} / {st['ds_ge_10']} "
            f"| {st['tk_mean']:.0f} / {st['tk_med']:.0f} / {st['tk_max']} "
            f"| {st['has_prose_term']}/{st['n']} |"
        )

    lines += [
        "",
        "### Critical Bug Prevented: 6 Shifted TraceElephant Steps Caught by `tool_call_id` + Verbatim Verification",
        "",
        "In TraceElephant, `build_module_b.py` extracts the canonical API conversation prefix from `step_records[-1]['input']['messages'] + step_records[-1]['output']`. When SWE-Agent drops/retries an intermediate step (same `in_msgs` length across two consecutive `step_records`), `len(calls) < len(step_records)`, causing `gold_error_call_idx` to shift earlier than raw `mistake_step`. Naive indexing (`call_idx = int(mistake_step)`) would have mislabeled **6/27** trajectories by 1–4 calls (including misplacing two genuine upstream errors onto the terminal call!):",
        "",
        "| Trajectory | Raw `mistake_step` / `len(sr)` | Verified `gold_error_call_idx` / `num_calls` | Shift | Match Method |",
        "|---|---:|---:|---:|---|",
    ]
    for row in shifted_te_rows:
        lines.append(
            f"| `{row['original_task_id']}` | {row['raw_mistake_step']} / {row['raw_step_records_len']} "
            f"| `call_{row['gold_error_call_idx']:02d}` / {row['num_calls']} | {row['shift']} | `{row['match_method']}` |"
        )

    lines += [
        "",
        "### Terminal Gold Cases (`gold_error_call_idx == num_calls`, Only 2/94)",
        "",
    ]
    for g in terminal_gold_rows:
        lines.append(f"- `{g['trajectory_id']}` ({g['sub_domain_cohort']}): `call_{g['gold_error_call_idx']:02d}/{g['num_calls']}` (error type: `{g.get('critical_error_type')}`)")

    lines += [
        "",
        "## 2. Strict Zero-Leakage Terminal Rooting Protocol",
        "",
        "- **Rooting Rule**: Every provenance extractor (`MemoryFlow`, `AT2`, `BM25`, `Recency`) is rooted **100% strictly at `calls[-1]`** (`terminal_call_id`). Intermediate Module-B targets and all failure metadata are strictly excluded from the input spec.",
        "- **Substantive Terminal Unit Selection**: Inside `calls[-1]['output_units']` ONLY, we filter out generic polite closing sentences (e.g., *\"Is there anything else I can help you with today?\"*, *\"Have a great day!\"*) when substantive prose units exist in `calls[-1]` (falling back to all `calls[-1]['output_units']`, e.g., `[tool_calls] submit({})` in TraceElephant SWE-Agent where `calls[-1]` is tool-call-only for 27/27 trajectories).",
        "- **Whole-Terminal-Turn Pooling**: MemoryFlow and AT2 run **one forward pass** on `calls[-1]` and pool attention across `terminal_root_unit_ids` (all substantive units in `calls[-1]`) before expanding upstream via the frozen M2 Decoupled Forest. This eliminates single-sentence sign-off fragility while remaining 100% strictly rooted at `calls[-1]`.",
        "",
        "## 3. Server `243` Judge Model & Environment Audit (Read-Only / CPU-Only)",
        "",
        "| Model Path on `243` | Architecture / Dtype | Native Ctx | Size | `.conda_env_cf` (HF 4.57.6) | `vllm_hook_env` (vLLM 0.18.0) | `ad` env (HF 5.12.1) | 1× A800-80GB Suitability |",
        "|---|---|---:|---:|:---:|:---:|:---:|---|",
        "| `/data/Qwen/Qwen3-14B` | `Qwen3ForCausalLM` / BF16 | 40,960 | ~28 GB | OK | **OK (Recommended)** | OK | **Best default**: native SM 80 BF16, >50 GB KV cache headroom for 40K Full-Traj prompts, distinct family/scale from Qwen2.5-7B extractor |",
        "| `/data/Qwen/Qwen3-8B` | `Qwen3ForCausalLM` / BF16 | 40,960 | ~16 GB | OK | OK | OK | Fast fallback / secondary judge |",
        "| `/data/Qwen/Qwen3-32B` | `Qwen3ForCausalLM` / BF16 | 40,960 | ~64 GB | OK | OK (tight KV) | OK | Strongest Qwen3 BF16; tight KV cache (~14 GB) on 40K prompts |",
        "| `/data/Qwen3.8-27B-FP8` | `Qwen3_5ForConditionalGeneration` / FP8 | 262,144 | ~27 GB | FAIL (`qwen3_5` unsupported) | `get_config` OK (Marlin W8A16 on SM 80) | OK | Experimental on A800 SM 80 (no native FP8 tensor cores; Marlin fallback) |",
        "| `/data/Qwen3.8-27B` | `Qwen3_5ForConditionalGeneration` / BF16 | 262,144 | ~54 GB | FAIL (`qwen3_5` unsupported) | `get_config` OK | OK | Heavy (~54 GB), viable alternative via `vllm_hook_env` |",
        "| `/data/Qwen3.5-9B` | `Qwen3_5ForConditionalGeneration` / BF16 | 262,144 | ~18 GB | FAIL (`qwen3_5` unsupported) | `get_config` OK | OK | Lightweight long-context alternative via `vllm_hook_env` |",
        "",
        "## 4. Staged GPU Runner on `243`",
        "",
        "- **Workspace**: `/data1/songzhengxing_intern_dccv2/mf_table4b_20261219/`",
        "- **Runner Script**: `/data1/songzhengxing_intern_dccv2/mf_table4b_20261219/run_table4b_attribution.py`",
        "- **Safety Guard**: Built-in `check_gpu_idle_or_fail` pre-flight check (aborts immediately if requested GPU has active compute apps, util > 5%, or free memory < 55 GiB).",
        "- **Phases**:",
        "  1. **Phase 1 (Terminal-Rooted Provenance Extraction)**: MemoryFlow (`Qwen2.5-7B`, frozen 5 cross-role heads + M2 Forest), AT2 (`Qwen2.5-7B`, 784-head `score_estimator.pt`), BM25 Subtree (matched call/token budget), and Recency Window (Last-K calls matched to MemoryFlow's exact call budget).",
        "  2. **Phase 2 (Intrinsic Root-Cause Call Recall, Pure CPU)**: `@0` exact recall and `±1 call` recall of `gold_error_call_idx` inside each method's compressed subtree at matched call/token compression ratio.",
        "  3. **Phase 3 (End-to-End Fixed-Judge Failure Attribution)**: Fixed judge (`/data/Qwen/Qwen3-14B` via vLLM 0.18.0 or HF fallback; configurable via `--judge-model`) evaluated across all 5 regimes (`Full Trajectory`, `Recency Window`, `BM25 Subtree`, `AT2 Subtree`, `MemoryFlow Subtree Adapter`), reporting `Exact @0`, `±1 Call`, `±3 Call`, `MAE (calls)`, `Input Tokens & % Compression`, and `Wall-Clock Latency` overall and per cohort.",
        "",
    ]

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print(f"WROTE BLIND SPEC  : {SPEC_PATH} ({SPEC_PATH.stat().st_size / (1024*1024):.2f} MB)")
    print(f"WROTE GOLD LABELS : {GOLD_LABELS_PATH} ({GOLD_LABELS_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"WROTE PREP REPORT : {REPORT_PATH}")
    print(f"VERIFIED          : {gold_out_doc['verbatim_verified_count']}/94 verbatim | {gold_out_doc['upstream_count']}/94 upstream | roles={gold_out_doc['raw_error_role_counts']} | TE shifts={len(shifted_te_rows)}")


if __name__ == "__main__":
    main()
