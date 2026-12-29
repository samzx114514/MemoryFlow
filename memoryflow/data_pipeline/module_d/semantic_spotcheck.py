#!/usr/bin/env python3
"""Deep semantic spot-check & closure-mismatch diagnosis for Module D raw_yx_v2."""
from __future__ import annotations

import itertools
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Set

RAW_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_d_pipeline\raw_yx_v2")
inp = json.loads((RAW_DIR / "input.json").read_text(encoding="utf-8"))
ann = json.loads((RAW_DIR / "annotations.json").read_text(encoding="utf-8"))

traj_map = {t["trajectory_id"]: t for t in inp["trajectories"]}
ann_map = {a["target_id"]: a for a in ann["annotations"]}


def build_unit_maps(tr: Dict[str, Any]):
    u_text, u_type, u_call = {}, {}, {}
    for c in tr["calls"]:
        for u in c.get("new_context_units", []) + c.get("output_units", []):
            u_text[u["unit_id"]] = u["text"]
            u_type[u["unit_id"]] = u["source_type"]
            u_call[u["unit_id"]] = c["call_id"]
    call_map = {c["call_id"]: c for c in tr["calls"]}
    return u_text, u_type, u_call, call_map


def inspect_target(tid: str, max_leaf_chars: int = 500) -> None:
    a = ann_map[tid]
    tr = traj_map[a["trajectory_id"]]
    u_text, u_type, u_call, call_map = build_unit_maps(tr)
    inp_t = next(t for t in tr["targets"] if t["target_id"] == tid)

    print("=" * 80)
    print(f"TARGET: {tid} | strata={a['strata']} | is_sup={a['is_supported']} | call={a['call_id']} | unit={a['unit_id']}")
    print(f"  model={tr['execution_env'].get('agent_model')} | fw={tr['execution_env'].get('framework')} | domain={tr['source_domain']}")
    print(f"  review_status={a['annotation_meta'].get('review_status')} | tier={a['annotation_meta'].get('selection_tier')}")
    print(f"  target.text  : {a['text']}")
    print(f"  original_line: {inp_t.get('original_line', '')[:350]}")
    if not a["is_supported"]:
        print(f"  unsupported_reason: {a['unsupported_reason']}")
        print(f"  provenance_summary: {a['final_labels'].get('provenance_summary')}")
        print(f"  notes             : {a['annotation_meta'].get('notes')}")
        # Search visible tool/user units for numbers/key terms from target.text
        vis = call_map[a["call_id"]]["visible_unit_ids"]
        nums = re.findall(r"\d+(?:\.\d+)?%?", a["text"])
        print(f"  visible units count: {len(vis)} | numbers in target: {nums}")
        for num in nums[:5]:
            hits = [u for u in vis if u_type.get(u) in ("tool_return", "user_query") and num in u_text.get(u, "")]
            print(f"    num '{num}' in visible leaves: {len(hits)} hits -> {hits[:3]}")
            for h in hits[:2]:
                idx = u_text[h].find(num)
                snip = u_text[h][max(0, idx - 80): idx + 120].replace("\n", " ")
                print(f"      [{h}]: ...{snip}...")
        return

    fl = a["final_labels"]
    print(f"  provenance_summary: {fl.get('provenance_summary')}")
    print(f"  gold_source_sets ({len(fl['gold_source_sets'])} sets, req={fl['required_source_count']}): {fl['gold_source_sets'][:4]}")
    print(f"  intermediate_labels ({len(a['intermediate_labels'])} hops):")
    for h in a["intermediate_labels"]:
        print(f"    {h['hop_id']} (d={h['hop_depth']}, {h['hop_type']}) {h['dst_call_id']}:{h['dst_unit_id']} <- {h['direct_source_sets'][:4]} (total={len(h['direct_source_sets'])})")
        if h["dst_unit_id"] != a["unit_id"]:
            print(f"      inter dst_text: {u_text.get(h['dst_unit_id'], '')[:300]}")
    # Print full text of primary gold_source_set leaves
    primary = fl["gold_source_sets"][0]
    print(f"  Primary leaf texts ({primary}):")
    for uid in primary:
        txt = u_text.get(uid, "").replace("\n", " ")
        print(f"    [{uid}] (len={len(txt)}): {txt[:max_leaf_chars]}")
        if len(txt) > max_leaf_chars:
            print(f"       ...TAIL: {txt[-250:]}")


print("### PART 1: INSPECTING ALL 11 UNSUPPORTED TARGETS ###")
unsup_tids = [a["target_id"] for a in ann["annotations"] if not a["is_supported"]]
for tid in unsup_tids:
    inspect_target(tid)

print("\n### PART 2: KEY SEMANTIC SPOT-CHECKS (T01, T02, T03, T04, T151, T152, T154, curated_066, curated_064, three_source_163, curated_027, stackplanner) ###")
spot_ids = [
    "openhands_gcc::deep-research-bench-16::curated_001",        # T01 (2_source, multi-hop)
    "openhands_gcc_v2::deep-research-bench-4::curated_002",      # T02 (2_source, multi-hop - check date!)
    "tcrag_gcc::deep-research-bench-7::curated_003",             # T03 (2_source, closure mismatch + contradiction)
    "openhands_gcc::deep-research-bench-1::three_source_151",    # T151 (3plus_source, check c02.tool.s014 "超4亿"!)
    "openhands_gcc::deep-research-bench-16::three_source_154",   # T154 (3plus_source, shares unit_id with T01!)
    "search_openhands_3e4cdbe8::extracted-browsecomp_plus-test-843::curated_066",  # ZERO leaf-closure overlap!
    "search_openhands_50bc8036::extracted-browsecomp_plus-test-802::curated_064",  # 338 sets, 3 hops!
    "openhands_gcc::deep-research-bench-14::three_source_163",   # 210 sets!
    "tcrag_e93ec1d8::deep-research-bench-1::curated_027",        # 3 hops (depth 3?)
    "stackplanner_7ae8c59d::deep-research-bench-7::curated_030", # stackplanner 3plus_source, 24 sets
    "search_tcrag_98dfd876::extracted-browsecomp_plus-test-769::curated_049", # search 2_source
]
for tid in spot_ids:
    inspect_target(tid, max_leaf_chars=700)

# Also check the 1 target whose target.text still has 【####】
print("\n### PART 3: TARGET WITH 【####】 IN target.text & ALL 21 CLOSURE MISMATCH DETAILS ###")
for a in ann["annotations"]:
    if re.search(r"【\d+】", a["text"]):
        print("Target with 【####】 in text:", a["target_id"], "->", a["text"])

# Detailed breakdown of all 21 closure mismatches
for a in ann["annotations"]:
    if not a["is_supported"]:
        continue
    tr = traj_map[a["trajectory_id"]]
    u_text, u_type, u_call, call_map = build_unit_maps(tr)
    hop_by_dst = {h["dst_unit_id"]: h for h in a["intermediate_labels"]}
    def rec(uid, visiting):
        if u_type.get(uid) in ("tool_return", "user_query"):
            return [{uid}]
        if uid in visiting or uid not in hop_by_dst:
            return []
        out = []
        for ds in hop_by_dst[uid]["direct_source_sets"]:
            bl = [rec(su, visiting | {uid}) for su in ds]
            if any(not b for b in bl): continue
            for combo in itertools.product(*bl):
                m = set()
                for p in combo: m |= p
                out.append(m)
                if len(out) >= 2000: return out
        return out
    exp = {frozenset(s) for s in rec(a["unit_id"], set())}
    gld = {frozenset(s) for s in a["final_labels"]["gold_source_sets"]}
    if exp != gld:
        print(f"CLOSURE_DIFF {a['target_id']}: hops={len(a['intermediate_labels'])}, h1_dsets={len(a['intermediate_labels'][0]['direct_source_sets'])}, exp={len(exp)}, gold={len(gld)}, exp-gold={len(exp-gld)}, gold-exp={len(gld-exp)}, exp_subset_gold={exp.issubset(gld)}")
