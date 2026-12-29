#!/usr/bin/env python3
"""Deep verification of all 11 unsupported targets, three_source_163, curated_064, 1_source sample, and three_source hop depths."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

RAW_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_d_pipeline\raw_yx_v2")
inp = json.loads((RAW_DIR / "input.json").read_text(encoding="utf-8"))
ann = json.loads((RAW_DIR / "annotations.json").read_text(encoding="utf-8"))
tmap = {t["trajectory_id"]: t for t in inp["trajectories"]}
amap = {a["target_id"]: a for a in ann["annotations"]}

print("=== 1. BROAD SEMANTIC RE-CHECK OF ALL 11 UNSUPPORTED TARGETS ===")
checks = {
    "openhands_qwen::deep-research-bench-19::curated_011": ["5-8", "5 to 8", "five", "eight", "times", "倍", "cardinality"],
    "openhands_qwen::deep-research-bench-14::curated_022": ["4.8", "Microsoft", "Caltech", "Majorana", "马约拉纳", "score"],
    "openhands_qwen::deep-research-bench-16::curated_037": ["98.2", "denois", "降噪", "±2"],
    "openhands_qwen::deep-research-bench-16::curated_038": ["37%", "0.37", "62%", "multimodal", "多模态"],
    "openhands_qwen::deep-research-bench-12::curated_039": ["67%", "digital twin", "数字孪生", "20-30"],
    "openhands_qwen::deep-research-bench-15::curated_040": ["45%", "35%", "20%", "North America", "Europe", "Asia"],
    "openhands_qwen::deep-research-bench-15::curated_041": ["38%", "mobility", "流动", "15%"],
    "openhands_qwen::deep-research-bench-13::curated_042": ["1150", "1,150", "MWh", "GPT-4", "GPT"],
    "tcrag_qwen::deep-research-bench-11::curated_043": ["chromate", "铬酸", "400", "500", "nm", "UV", "molybdate"],
    "tcrag_qwen::deep-research-bench-11::curated_044": ["zinc", "锌", "1000", "1200", "cm", "infrared", "FTIR"],
    "tcrag_gcc::deep-research-bench-8::curated_045": ["2.77", "27.7", "30.0%", "CAGR", "2030"],
}
for tid, kws in checks.items():
    a = amap[tid]
    tr = tmap[a["trajectory_id"]]
    cmap = {c["call_id"]: c for c in tr["calls"]}
    utext = {u["unit_id"]: u["text"] for c in tr["calls"] for u in c["new_context_units"] + c["output_units"]}
    utype = {u["unit_id"]: u["source_type"] for c in tr["calls"] for u in c["new_context_units"] + c["output_units"]}
    vis_leaves = [u for u in cmap[a["call_id"]]["visible_unit_ids"] if utype.get(u) in ("tool_return", "user_query")]
    t_txt = a["text"]
    print(f"\n[{tid}] ({len(vis_leaves)} visible leaves) target={t_txt}")
    for kw in kws:
        hits = [u for u in vis_leaves if kw.lower() in utext[u].lower()]
        if hits:
            u0 = hits[0]
            idx = utext[u0].lower().find(kw.lower())
            snip = utext[u0][max(0, idx - 60): idx + 100].replace("\n", " ")
            print(f"  kw={kw!r}: {len(hits)} hits (e.g. {u0}: ...{snip}...)")
        else:
            print(f"  kw={kw!r}: 0 hits")

print("\n=== 2. FULL TEXT CHECK: three_source_163 (c02.tool.s003, c02.tool.s016) & curated_064 (c01.tool.s056) ===")
for tid, uids in [
    ("openhands_gcc::deep-research-bench-14::three_source_163", ["c02.tool.s002", "c02.tool.s003", "c02.tool.s016"]),
    ("search_openhands_50bc8036::extracted-browsecomp_plus-test-802::curated_064", ["c01.tool.s056"]),
]:
    a = amap[tid]
    tr = tmap[a["trajectory_id"]]
    utext = {u["unit_id"]: u["text"] for c in tr["calls"] for u in c["new_context_units"] + c["output_units"]}
    print(f"\n--- {tid} --- target: {a['text']}")
    for u in uids:
        print(f"  FULL [{u}]:\n{utext[u]}\n")

print("\n=== 3. HOP DEPTHS BY SELECTION TIER ===")
tier_hops = Counter()
tier_cross_round = Counter()
for a in ann["annotations"]:
    if not a["is_supported"]:
        continue
    tier = a["annotation_meta"].get("selection_tier") or "strict_71"
    hops = a["intermediate_labels"]
    max_d = max(h["hop_depth"] for h in hops)
    tier_hops[(tier, max_d)] += 1
    # Check if primary gold leaves come from earlier calls than target.call_id
    t_c = a["call_id"]
    tr = tmap[a["trajectory_id"]]
    u_call = {u["unit_id"]: c["call_id"] for c in tr["calls"] for u in c["new_context_units"] + c["output_units"]}
    g0 = a["final_labels"]["gold_source_sets"][0]
    earlier = any(u_call[u] != t_c for u in g0)
    if earlier:
        tier_cross_round[(tier, max_d)] += 1
print("tier x max_hop_depth:", dict(sorted(tier_hops.items())))
print("cross-round targets (gold_set[0] has leaf from earlier call) by tier x max_hop_depth:", dict(sorted(tier_cross_round.items())))

print("\n=== 4. SAMPLE 1_source & expanded TARGETS (5 samples) ===")
samples_extra = [
    "openhands_gcc::deep-research-bench-1::curated_072",          # shares unit_id with three_source_151
    "stackplanner_7ae8c59d::deep-research-bench-1::curated_116",  # stackplanner 1_source?
    "tcrag_gcc::deep-research-bench-2::curated_032",              # closure mismatch
    "openhands_gcc::deep-research-bench-16::curated_082",         # shares unit_id with curated_141
    "openhands_gcc::deep-research-bench-16::curated_141",         # shares unit_id with curated_082
]
for tid in samples_extra:
    if tid not in amap:
        # fallback: pick first stackplanner 1_source
        tid = next(a["target_id"] for a in ann["annotations"] if "stackplanner" in a["trajectory_id"] and a["strata"] == "1_source")
    a = amap[tid]
    tr = tmap[a["trajectory_id"]]
    utext = {u["unit_id"]: u["text"] for c in tr["calls"] for u in c["new_context_units"] + c["output_units"]}
    inp_t = next(t for t in tr["targets"] if t["target_id"] == tid)
    print(f"\n[{tid}] strata={a['strata']} tier={a['annotation_meta'].get('selection_tier')} unit={a['unit_id']}")
    print(f"  target.text  : {a['text']}")
    print(f"  original_line: {inp_t.get('original_line', '')[:250]}")
    print(f"  gsets ({len(a['final_labels']['gold_source_sets'])}): {a['final_labels']['gold_source_sets'][:3]}")
    print(f"  hops  ({len(a['intermediate_labels'])}): {[(h['hop_id'], h['hop_depth'], h['hop_type'], h['dst_unit_id'], h['direct_source_sets'][:2]) for h in a['intermediate_labels']]}")
    for u in a["final_labels"]["gold_source_sets"][0]:
        print(f"  leaf [{u}]: {utext[u][:350].replace(chr(10), ' ')}")
