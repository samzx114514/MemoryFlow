#!/usr/bin/env python3
"""Deep DR2-grade forensic audit of Yuxuan's Module D raw_yx_v2 archive."""
from __future__ import annotations

import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

RAW_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_d_pipeline\raw_yx_v2")
INP_PATH = RAW_DIR / "input.json"
ANN_PATH = RAW_DIR / "annotations.json"

ZH_RE = re.compile(r"[\u4e00-\u9fff]")
EN_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
PUNCT_RE = re.compile(r"[^\sA-Za-z0-9_\u4e00-\u9fff]")

LEAF_TYPES = {"tool_return", "user_query"}
ASST_TYPES = {"intermediate_assistant", "final_assistant"}


def est_tokens(text: str) -> Tuple[float, float]:
    """Exact DR2-100 dual estimator: base and +punct upper bound."""
    zh = len(ZH_RE.findall(text))
    en = len(EN_WORD_RE.findall(text))
    punct = len(PUNCT_RE.findall(text))
    base = zh * 1.5 + en * 1.3
    upper = base + punct * 0.5
    return base, upper


def tok_bucket(val: float) -> str:
    if val <= 16000:
        return "<=16K"
    if val <= 32000:
        return "16K-32K"
    if val <= 48000:
        return "32K-48K"
    return ">48K"


def percentiles(vals: List[float]) -> Dict[str, Any]:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return {}
    return {
        "min": round(s[0], 1),
        "p50": round(s[n // 2], 1),
        "p90": round(s[int(n * 0.9)], 1),
        "max": round(s[-1], 1),
    }


def expand_intermediate_leaves(
    root_uid: str,
    hops: List[Dict[str, Any]],
    unit_type_map: Dict[str, str],
    cap: int = 2000,
) -> Tuple[Set[frozenset], bool]:
    """Recursively expand intermediate_labels from root_uid to leaf sets."""
    hop_by_dst = {h["dst_unit_id"]: h for h in hops}
    truncated = False

    def rec(uid: str, visiting: Set[str]) -> List[Set[str]]:
        nonlocal truncated
        utype = unit_type_map.get(uid, "")
        if utype in LEAF_TYPES:
            return [{uid}]
        if uid in visiting or uid not in hop_by_dst:
            return []
        visiting2 = visiting | {uid}
        out: List[Set[str]] = []
        for ds in hop_by_dst[uid].get("direct_source_sets", []):
            branch_lists = [rec(su, visiting2) for su in ds]
            if any(not bl for bl in branch_lists):
                continue
            for combo in itertools.product(*branch_lists):
                merged: Set[str] = set()
                for part in combo:
                    merged |= part
                out.append(merged)
                if len(out) >= cap:
                    truncated = True
                    return out
        return out

    raw_sets = rec(root_uid, set())
    return {frozenset(s) for s in raw_sets}, truncated


def main() -> None:
    inp = json.loads(INP_PATH.read_text(encoding="utf-8"))
    ann = json.loads(ANN_PATH.read_text(encoding="utf-8"))

    trajs = inp["trajectories"]
    traj_map = {t["trajectory_id"]: t for t in trajs}
    ann_list = ann["annotations"]
    ann_map = {a["target_id"]: a for a in ann_list}

    print("=" * 80)
    print("A. BASIC COUNTS, SCHEMA HETEROGENEITY & SUB-SOURCES")
    print("=" * 80)
    print(f"Trajectories: {len(trajs)} | Annotations: {len(ann_list)}")
    print(f"input.json bytes: {INP_PATH.stat().st_size:,} ({INP_PATH.stat().st_size/1024/1024:.2f} MB)")
    print(f"annotations.json bytes: {ANN_PATH.stat().st_size:,} ({ANN_PATH.stat().st_size/1024/1024:.2f} MB)")

    # Check if input.json targets match annotations.json 1-to-1
    inp_tids = {t["target_id"] for tr in trajs for t in tr.get("targets", [])}
    ann_tids = set(ann_map.keys())
    print(f"Target ID 1-to-1 match: {inp_tids == ann_tids} (inp={len(inp_tids)}, ann={len(ann_tids)})")

    # Check query vs task_prompt, step_index vs call_index, source_dataset
    has_query = sum(1 for tr in trajs if "query" in tr)
    has_task_prompt = sum(1 for tr in trajs if "task_prompt" in tr)
    has_both_q = sum(1 for tr in trajs if "query" in tr and "task_prompt" in tr)
    has_raw_path = sum(1 for tr in trajs if "raw_result_path" in tr)
    print(f"Trajectory fields: query={has_query}, task_prompt={has_task_prompt}, both={has_both_q}, raw_result_path={has_raw_path}")

    # Check call_index vs step_index & numbering
    c_call_idx = sum(1 for tr in trajs for c in tr["calls"] if "call_index" in c)
    c_step_idx = sum(1 for tr in trajs for c in tr["calls"] if "step_index" in c)
    c_total = sum(len(tr["calls"]) for tr in trajs)
    print(f"Call fields (total={c_total}): call_index={c_call_idx}, step_index={c_step_idx}")

    # Check target_id prefixes & selection_tier & annotator & review_status
    annotators = Counter(a.get("annotation_meta", {}).get("annotator") for a in ann_list)
    rev_status = Counter(a.get("annotation_meta", {}).get("review_status") for a in ann_list)
    sel_tiers = Counter(a.get("annotation_meta", {}).get("selection_tier") for a in ann_list)
    print("annotators:", dict(annotators))
    print("review_status:", dict(rev_status))
    print("selection_tier:", dict(sel_tiers))

    # Framework family & dataset breakdown
    fam_traj = Counter()
    fam_tgt = Counter()
    fam_strata = defaultdict(Counter)
    ds_real = Counter()
    for tr in trajs:
        tid = tr["trajectory_id"]
        fw = tr.get("execution_env", {}).get("framework", "unknown")
        if fw.startswith("openhands"):
            fam = "openhands*"
        elif fw.startswith("tcrag"):
            fam = "tcrag*"
        elif fw.startswith("stackplanner"):
            fam = "stackplanner"
        else:
            fam = fw
        # infer true benchmark dataset
        if "deep-research-bench" in tid:
            real_ds = "DeepResearchBench"
        elif "browsecomp_plus" in tid:
            real_ds = "BrowseComp-Plus"
        else:
            real_ds = tr.get("source_dataset") or "unknown"
        ds_real[(tr.get("source_domain"), real_ds)] += 1
        key = (tr.get("source_domain"), real_ds, fam)
        fam_traj[key] += 1
        for t in tr["targets"]:
            fam_tgt[key] += 1
            fam_strata[key][ann_map[t["target_id"]]["strata"]] += 1

    print("\nSub-source breakdown (domain, inferred_dataset, framework_family):")
    for k in sorted(fam_traj):
        print(f"  {k}: {fam_traj[k]} trajs, {fam_tgt[k]} targets, strata={dict(fam_strata[k])}")

    # Check unique benchmark tasks (e.g. deep-research-bench-1 reused across frameworks!)
    task_ids = Counter(tr["trajectory_id"].split("::")[-1] for tr in trajs)
    print(f"\nUnique underlying benchmark tasks: {len(task_ids)} across {len(trajs)} trajectories")
    print("Most repeated benchmark tasks:", task_ids.most_common(12))

    # =========================================================================
    print("\n" + "=" * 80)
    print("B. CONTEXT TOKEN LENGTHS (EXACT DR2 FORMULA) & VISIBILITY MONOTONICITY")
    print("=" * 80)
    tgt_base_vals, tgt_punct_vals = [], []
    tgt_base_b, tgt_punct_b = Counter(), Counter()
    hop_base_vals, hop_punct_vals = [], []
    hop_base_b, hop_punct_b = Counter(), Counter()
    tgt_len_rows = []

    non_monotonic_calls = 0
    hidden_prior_units_trajs = 0
    trailing_calls_total = 0
    trailing_trajs = 0
    empty_units = 0
    gt5k_units = 0
    max_unit_len = 0
    max_unit_info = None
    base64_units = 0
    dup_tok_shares = []

    for tr in trajs:
        tid = tr["trajectory_id"]
        calls = tr["calls"]
        call_map = {c["call_id"]: c for c in calls}
        call_idx_map = {c["call_id"]: i for i, c in enumerate(calls)}
        u_text = {}
        u_type = {}
        u_tokens = {}
        prev_vis: Set[str] = set()
        traj_non_mono = False

        for c in calls:
            vis = set(c.get("visible_unit_ids", []))
            if prev_vis and not prev_vis.issubset(vis):
                non_monotonic_calls += 1
                traj_non_mono = True
            prev_vis = vis
            for u in c.get("new_context_units", []) + c.get("output_units", []):
                txt = u.get("text", "")
                u_text[u["unit_id"]] = txt
                u_type[u["unit_id"]] = u.get("source_type", "")
                u_tokens[u["unit_id"]] = est_tokens(txt)
                if not txt.strip():
                    empty_units += 1
                if len(txt) > 5000:
                    gt5k_units += 1
                if len(txt) > max_unit_len:
                    max_unit_len = len(txt)
                    max_unit_info = (tid, c["call_id"], u["unit_id"], u.get("source_type"), len(txt))
                if "data:image/" in txt or ";base64," in txt:
                    base64_units += 1
        if traj_non_mono:
            hidden_prior_units_trajs += 1

        # trailing calls after last target
        if tr.get("targets"):
            last_tgt_idx = max(call_idx_map[t["call_id"]] for t in tr["targets"])
            tr_trail = len(calls) - 1 - last_tgt_idx
            if tr_trail > 0:
                trailing_trajs += 1
                trailing_calls_total += tr_trail

        for t in tr.get("targets", []):
            cid = t["call_id"]
            vis_ids = call_map[cid].get("visible_unit_ids", [])
            b_sum = sum(u_tokens[uid][0] for uid in vis_ids if uid in u_tokens)
            p_sum = sum(u_tokens[uid][1] for uid in vis_ids if uid in u_tokens)
            ch_sum = sum(len(u_text[uid]) for uid in vis_ids if uid in u_text)
            tool_b = sum(u_tokens[uid][0] for uid in vis_ids if u_type.get(uid) == "tool_return")
            asst_b = sum(u_tokens[uid][0] for uid in vis_ids if u_type.get(uid) in ASST_TYPES)
            # exact duplicate text share (>30 chars)
            seen_txt = set()
            dup_b = 0.0
            for uid in vis_ids:
                tx = u_text.get(uid, "")
                if len(tx) > 30:
                    if tx in seen_txt:
                        dup_b += u_tokens[uid][0]
                    else:
                        seen_txt.add(tx)
            dup_tok_shares.append(dup_b / b_sum if b_sum > 0 else 0.0)

            tgt_base_vals.append(b_sum)
            tgt_punct_vals.append(p_sum)
            tgt_base_b[tok_bucket(b_sum)] += 1
            tgt_punct_b[tok_bucket(p_sum)] += 1
            tgt_len_rows.append((t["target_id"], cid, len(vis_ids), round(b_sum), round(p_sum), ch_sum, round(tool_b), round(asst_b)))

            a = ann_map[t["target_id"]]
            for h in a.get("intermediate_labels", []):
                dcid = h["dst_call_id"]
                dvis = call_map[dcid].get("visible_unit_ids", [])
                hb = sum(u_tokens[uid][0] for uid in dvis if uid in u_tokens)
                hp = sum(u_tokens[uid][1] for uid in dvis if uid in u_tokens)
                hop_base_vals.append(hb)
                hop_punct_vals.append(hp)
                hop_base_b[tok_bucket(hb)] += 1
                hop_punct_b[tok_bucket(hp)] += 1

    print(f"Non-monotonic visible_unit_ids (context pruning/compression!): {non_monotonic_calls} calls across {hidden_prior_units_trajs}/{len(trajs)} trajectories")
    print(f"Trailing calls strictly after last target: {trailing_calls_total}/{c_total} calls across {trailing_trajs}/{len(trajs)} trajectories")
    print(f"Empty units: {empty_units} | Units >5,000 chars: {gt5k_units} | base64 units: {base64_units} | max unit: {max_unit_info}")
    print(f"Avg exact-duplicate (>30c) token share in target visible_unit_ids: {sum(dup_tok_shares)/len(dup_tok_shares)*100:.1f}% (max {max(dup_tok_shares)*100:.1f}%)")
    print("\nTarget call_id visible_unit_ids tokens (N=186):")
    print("  Base  :", dict(tgt_base_b), percentiles(tgt_base_vals))
    print("  +punct:", dict(tgt_punct_b), percentiles(tgt_punct_vals))
    print("  Extra thresholds (Base): >64K:", sum(1 for v in tgt_base_vals if v > 64000), "| >128K:", sum(1 for v in tgt_base_vals if v > 128000), "| >200K:", sum(1 for v in tgt_base_vals if v > 200000))
    print("  Extra thresholds (+punct): >64K:", sum(1 for v in tgt_punct_vals if v > 64000), "| >128K:", sum(1 for v in tgt_punct_vals if v > 128000), "| >200K:", sum(1 for v in tgt_punct_vals if v > 200000))
    print("\nHop dst_call_id visible_unit_ids tokens (N=190):")
    print("  Base  :", dict(hop_base_b), percentiles(hop_base_vals))
    print("  +punct:", dict(hop_punct_b), percentiles(hop_punct_vals))
    tgt_len_rows.sort(key=lambda x: x[4], reverse=True)
    print("\nTop 10 longest target contexts (tid, cid, n_vis, base, +punct, chars, tool_b, asst_b):")
    for r in tgt_len_rows[:10]:
        print(" ", r)
    print("Bottom 5 shortest target contexts:")
    for r in tgt_len_rows[-5:]:
        print(" ", r)

    # =========================================================================
    print("\n" + "=" * 80)
    print("C. LEAF-CLOSURE, FINAL-VISIBILITY, REDUNDANCY, >12 EQUIV SETS, HOP ANOMALIES")
    print("=" * 80)
    closure_exact = 0
    closure_mismatch = []
    final_not_visible_in_target_call = []
    final_has_dup_sets = []
    final_has_nonminimal_superset = []
    gt12_final = []
    gt12_hop = []
    hop_type_anomalies = []
    prov_vs_inter_contradictions = []
    span_check = Counter()

    for a in ann_list:
        tid = a["target_id"]
        tr = traj_map[a["trajectory_id"]]
        call_map = {c["call_id"]: c for c in tr["calls"]}
        u_type = {}
        u_text = {}
        for c in tr["calls"]:
            for u in c.get("new_context_units", []) + c.get("output_units", []):
                u_type[u["unit_id"]] = u.get("source_type", "")
                u_text[u["unit_id"]] = u.get("text", "")

        # check original_span_start/end in input target
        inp_t = next(t for t in tr["targets"] if t["target_id"] == tid)
        ol = inp_t.get("original_line", "")
        s0, s1 = inp_t.get("original_span_start"), inp_t.get("original_span_end")
        if isinstance(s0, int) and isinstance(s1, int) and 0 <= s0 < s1 <= len(ol):
            sliced = ol[s0:s1]
            if sliced == inp_t["text"]:
                span_check["span_equals_target_text"] += 1
            else:
                span_check["span_differs_from_target_text"] += 1
        else:
            span_check["span_null_or_invalid"] += 1

        if not a["is_supported"]:
            continue

        fl = a["final_labels"]
        gsets = fl["gold_source_sets"]
        hops = a["intermediate_labels"]

        # >12 check
        if len(gsets) > 12:
            gt12_final.append((tid, a["strata"], len(gsets), fl["required_source_count"]))
        for h in hops:
            if len(h["direct_source_sets"]) > 12:
                gt12_hop.append((tid, h["hop_id"], len(h["direct_source_sets"])))

        # dup sets or superset in gold_source_sets
        fsets = [frozenset(s) for s in gsets]
        if len(set(fsets)) != len(fsets):
            final_has_dup_sets.append((tid, len(fsets), len(set(fsets))))
        # check if any set is strict subset of another
        nonmin = False
        ufsets = list(set(fsets))
        for i in range(len(ufsets)):
            for j in range(len(ufsets)):
                if i != j and ufsets[i] < ufsets[j]:
                    nonmin = True
                    break
            if nonmin:
                break
        if nonmin:
            final_has_nonminimal_superset.append(tid)

        # check whether final gold leaves are visible in target call's visible_unit_ids
        t_vis = set(call_map[a["call_id"]].get("visible_unit_ids", []))
        invisible_leaves = sorted({uid for gs in gsets for uid in gs if uid not in t_vis})
        if invisible_leaves:
            final_not_visible_in_target_call.append((tid, a["call_id"], len(hops), invisible_leaves[:5]))

        # leaf-closure expansion
        expanded, trunc = expand_intermediate_leaves(a["unit_id"], hops, u_type)
        gold_fset = set(fsets)
        if expanded == gold_fset and not trunc:
            closure_exact += 1
        else:
            closure_mismatch.append((
                tid,
                a["strata"],
                len(hops),
                len(expanded),
                len(gold_fset),
                len(expanded - gold_fset),
                len(gold_fset - expanded),
                trunc,
            ))

        # hop_type anomalies
        for h in hops:
            ht = h["hop_type"]
            dsets = h["direct_source_sets"]
            min_d = min(len(ds) for ds in dsets)
            max_d = max(len(ds) for ds in dsets)
            has_asst = any(u_type.get(u) in ASST_TYPES for ds in dsets for u in ds)
            has_leaf = any(u_type.get(u) in LEAF_TYPES for ds in dsets for u in ds)
            if ht == "direct_extract" and min_d > 1:
                hop_type_anomalies.append((tid, h["hop_id"], ht, f"min_d={min_d}"))
            if ht == "multi_source_synthesis" and max_d == 1:
                hop_type_anomalies.append((tid, h["hop_id"], ht, f"max_d=1"))
            if ht == "carry_forward" and not has_asst:
                hop_type_anomalies.append((tid, h["hop_id"], ht, "no_asst_parent"))

        # check provenance_summary contradicting intermediate_labels
        ps = fl.get("provenance_summary", "")
        has_asst_in_h1 = any(u_type.get(u) in ASST_TYPES for ds in hops[0]["direct_source_sets"] for u in ds) if hops else False
        if ("无需" in ps and "前轮助手" in ps) and has_asst_in_h1:
            prov_vs_inter_contradictions.append((tid, "summary says no prior asst, h1 cites prior asst"))
        elif ("经由前轮助手" in ps or "跨轮" in ps) and not has_asst_in_h1 and len(hops) == 1:
            prov_vs_inter_contradictions.append((tid, "summary mentions prior asst/cross-round, h1 has no asst"))

    print("original_span check:", dict(span_check))
    print(f"Leaf-closure exact match: {closure_exact}/175 | mismatches: {len(closure_mismatch)}")
    for row in closure_mismatch[:20]:
        print("  closure_mismatch:", row)
    if len(closure_mismatch) > 20:
        print(f"  ... ({len(closure_mismatch)-20} more)")
    print(f"Final gold leaves NOT in target call visible_unit_ids: {len(final_not_visible_in_target_call)}")
    for row in final_not_visible_in_target_call[:10]:
        print("  invisible_final_leaf:", row)
    print(f"Duplicate sets inside gold_source_sets: {len(final_has_dup_sets)} | Non-minimal supersets: {len(final_has_nonminimal_superset)}")
    print(f"Targets with >12 gold_source_sets: {len(gt12_final)}")
    for row in sorted(gt12_final, key=lambda x: x[2], reverse=True):
        print("  >12 final:", row)
    print(f"Hops with >12 direct_source_sets: {len(gt12_hop)}")
    print(f"hop_type anomalies: {len(hop_type_anomalies)}")
    for row in hop_type_anomalies[:15]:
        print("  hop_type_anom:", row)
    print(f"provenance_summary vs intermediate_labels contradictions: {len(prov_vs_inter_contradictions)}")
    for row in prov_vs_inter_contradictions[:15]:
        print("  contradiction:", row)

    # =========================================================================
    print("\n" + "=" * 80)
    print("D. INLINE CITATION MARKER SHORTCUT ANALYSIS (【####】 / [S#] / [N])")
    print("=" * 80)
    CITE_CJK = re.compile(r"【(\d+)】")
    CITE_SN = re.compile(r"\[S(\d+)\]")
    CITE_BRK = re.compile(r"\[(\d+)\]")

    tgt_has_cjk = 0
    orig_has_cjk = 0
    tgt_has_sn = 0
    tgt_has_brk = 0
    orig_has_brk = 0

    # Check if tool units carry the citation ID (e.g. 【2011】 or [2011] or id=2011)
    cjk_in_gold_leaf = 0
    cjk_in_same_call_tool = 0
    cjk_in_any_vis_tool = 0
    cjk_in_vis_asst = 0
    cjk_orig_total_supported = 0

    for a in ann_list:
        tid = a["target_id"]
        tr = traj_map[a["trajectory_id"]]
        inp_t = next(t for t in tr["targets"] if t["target_id"] == tid)
        ttext = inp_t["text"]
        oline = inp_t.get("original_line", "")

        m_t_cjk = CITE_CJK.findall(ttext)
        m_o_cjk = CITE_CJK.findall(oline)
        if m_t_cjk: tgt_has_cjk += 1
        if m_o_cjk: orig_has_cjk += 1
        if CITE_SN.search(ttext): tgt_has_sn += 1
        if CITE_BRK.search(ttext): tgt_has_brk += 1
        if CITE_BRK.search(oline): orig_has_brk += 1

        if a["is_supported"] and m_o_cjk:
            cjk_orig_total_supported += 1
            call_map = {c["call_id"]: c for c in tr["calls"]}
            u_text = {}
            u_type = {}
            for c in tr["calls"]:
                for u in c.get("new_context_units", []) + c.get("output_units", []):
                    u_text[u["unit_id"]] = u.get("text", "")
                    u_type[u["unit_id"]] = u.get("source_type", "")
            gold_uids = {u for gs in a["final_labels"]["gold_source_sets"] for u in gs}
            vis_ids = call_map[a["call_id"]].get("visible_unit_ids", [])

            nums = set(m_o_cjk)
            # Check exact 【num】 or [num] or `num:` in gold leaves / visible tools / visible asst
            def has_marker(txt: str) -> bool:
                for n in nums:
                    if f"【{n}】" in txt or f"[{n}]" in txt or f"({n})" in txt or f"id={n}" in txt or f"#{n}" in txt:
                        return True
                return False

            if any(has_marker(u_text.get(u, "")) for u in gold_uids):
                cjk_in_gold_leaf += 1
            if any(has_marker(u_text.get(u, "")) for u in vis_ids if u_type.get(u) == "tool_return"):
                cjk_in_any_vis_tool += 1
            if any(has_marker(u_text.get(u, "")) for u in vis_ids if u_type.get(u) in ASST_TYPES):
                cjk_in_vis_asst += 1

    print(f"Target text markers (N=186): 【####】={tgt_has_cjk}, [S#]={tgt_has_sn}, [N]={tgt_has_brk}")
    print(f"Original line (output_units) markers (N=186): 【####】={orig_has_cjk}, [N]={orig_has_brk}")
    print(f"For supported targets whose original_line has 【####】 (N={cjk_orig_total_supported}):")
    print(f"  Marker in gold leaf text       : {cjk_in_gold_leaf}/{cjk_orig_total_supported}")
    print(f"  Marker in any visible tool text: {cjk_in_any_vis_tool}/{cjk_orig_total_supported}")
    print(f"  Marker in visible asst notes   : {cjk_in_vis_asst}/{cjk_orig_total_supported}")

    # Sample 3 tool units to see their exact format!
    print("\nSample tool units from 3 different trajectories (DRB openhands, DRB stackplanner, Search tcrag):")
    shown = set()
    for tr in trajs:
        dom = tr["source_domain"]
        fw = tr["execution_env"]["framework"]
        key = (dom, fw.split("_")[0])
        if key in shown:
            continue
        shown.add(key)
        for c in tr["calls"]:
            tools = [u for u in c["new_context_units"] if u["source_type"] == "tool_return"]
            if tools:
                print(f"  [{tr['trajectory_id']} | {c['call_id']} | {tools[0]['unit_id']}]: {repr(tools[0]['text'][:300])}")
                break


if __name__ == "__main__":
    main()
