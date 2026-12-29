#!/usr/bin/env python3
"""CPU pre-check: dataset schemas, split_manifest alignment, and exact token lengths for Qwen2.5-7B & Qwen3-8B."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

BASE = Path("/data1/songzhengxing_intern_dccv2/mf_main_350_20261219")
DATA = BASE / "data"
SPLIT = json.loads(Path("/data1/songzhengxing_intern_dccv2/mf_probing_pilot_20261211/split_manifest.json").read_text())
probe_sids = set(SPLIT["probe_sample_ids"])
eval_sids = set(SPLIT["eval_sample_ids"])

# Also print exact Qwen3-8B 5-head prov_sum_phi scores from scores_36x32.npz
npz = np.load("/data1/songzhengxing_intern_dccv2/mf_probing_pilot_20261211/opt_v2/outputs/qwen3_probe/scores_36x32.npz")
print("qwen3 npz keys:", list(npz.keys()))
if "prov_sum_phi" in npz:
    arr = npz["prov_sum_phi"]
    for l, h in [(15, 9), (21, 11), (29, 11), (28, 3), (12, 24)]:
        print(f"  Qwen3 ({l},{h}) prov_sum_phi = {float(arr[l, h]):.12f}")

tok25 = AutoTokenizer.from_pretrained("/data2/pkuiti/songzhengxing_intern/model/Qwen2.5-7B-Instruct", local_files_only=True, use_fast=True)
tok3 = AutoTokenizer.from_pretrained("/data1/models/Qwen/Qwen3-8B", local_files_only=True, use_fast=True)

sys.path.insert(0, "/data1/songzhengxing_intern_dccv2/mf_baselines_20261212/adapters")
from common_v1 import index_trajectory

report = {}
for fname in ["genmem_100_gold_v1.json", "dr2_100_gold_v1.json", "module_b_150_gold_v1.json"]:
    d = json.loads((DATA / fname).read_text(encoding="utf-8"))
    trajs = d.get("trajectories", [])
    n_targets = sum(len(t.get("targets", [])) for t in trajs)
    n_sup = sum(1 for t in trajs for x in t.get("targets", []) if x.get("is_supported", True))
    n_unsup = n_targets - n_sup
    print(f"\n=== {fname}: trajs={len(trajs)}, targets={n_targets} (sup={n_sup}, unsup={n_unsup}) ===")

    if fname == "genmem_100_gold_v1.json":
        tids = [t["trajectory_id"] for t in trajs]
        probe_matched = [t["trajectory_id"] for t in trajs if any(p == t["trajectory_id"] or t["trajectory_id"].endswith("::" + p) or p in t["trajectory_id"] for p in probe_sids)]
        eval_matched = [t["trajectory_id"] for t in trajs if any(e == t["trajectory_id"] or t["trajectory_id"].endswith("::" + e) or e in t["trajectory_id"] for e in eval_sids)]
        print(f"  sample tids[:5]={tids[:5]}")
        print(f"  probe_matched={len(probe_matched)}, eval_matched={len(eval_matched)}")
        blind_trajs = [t for t in trajs if t["trajectory_id"] not in set(probe_matched)]
        blind_t = sum(len(t["targets"]) for t in blind_trajs)
        blind_sup = sum(1 for t in blind_trajs for x in t["targets"] if x.get("is_supported", True))
        print(f"  GenMem-Blind: trajs={len(blind_trajs)}, targets={blind_t} (sup={blind_sup}, unsup={blind_t - blind_sup})")
        # Write genmem_blind_gold_v1.json for direct scoring!
        blind_obj = dict(d)
        blind_obj["trajectories"] = blind_trajs
        (DATA / "genmem_blind_gold_v1.json").write_text(json.dumps(blind_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  Saved {DATA / 'genmem_blind_gold_v1.json'}")

    if fname == "module_b_150_gold_v1.json":
        print(f"  sample traj keys={list(trajs[0].keys())}")
        print(f"  sample target keys={list(trajs[0]['targets'][0].keys())}")
        doms = Counter()
        for t in trajs:
            dom = t.get("domain") or t.get("sub_domain") or t.get("source_dataset") or t.get("dataset") or t.get("benchmark")
            for x in t.get("targets", []):
                xdom = x.get("domain") or x.get("sub_domain") or x.get("source_dataset") or dom or "unknown"
                doms[xdom] += 1
        print(f"  ModuleB domain counts: {dict(doms)}")

    # Check DR2 citation tag prevalence
    if fname == "dr2_100_gold_v1.json":
        import re
        pat = re.compile(r"\[S\d+(?:,\s*S\d+)*\]|[(（]m\d+[^)）]*[)）]")
        n_tagged = sum(1 for t in trajs for x in t.get("targets", []) if pat.search(x.get("text", "")))
        print(f"  DR2 targets with [S#]/(m#) tags: {n_tagged}/{n_targets}")

    lens25_all, lens25_tgt, lens3_all, lens3_tgt = [], [], [], []
    over32k_25, over32k_3, over40k_3 = [], [], []
    for traj in trajs:
        umap, cmap, _ = index_trajectory(traj)
        tgt_cids = {t["call_id"] for t in traj.get("targets", [])}
        for call in traj.get("calls", []):
            cid = call["call_id"]
            vis_ids = call.get("visible_unit_ids", [])
            out_units = call.get("output_units", [])
            if not out_units:
                continue
            prefix_header = "You are a helpful research assistant. Answer based on the conversation and tool outputs below.\n\n"
            ctx = "\n".join(f"[{umap[uid].get('role', 'tool')}] {umap[uid].get('text', '')}" for uid in vis_ids if uid in umap)
            asst = " ".join(u.get("text", "") for u in out_units)
            full_s = prefix_header + ctx + "\n" + asst
            l25 = len(tok25.encode(full_s, add_special_tokens=False)) + 30
            l3 = len(tok3.encode(full_s, add_special_tokens=False)) + 30
            lens25_all.append(l25)
            lens3_all.append(l3)
            if cid in tgt_cids:
                lens25_tgt.append(l25)
                lens3_tgt.append(l3)
            if l25 > 32768:
                over32k_25.append((traj["trajectory_id"], cid, l25, cid in tgt_cids))
            if l3 > 32768:
                over32k_3.append((traj["trajectory_id"], cid, l3, cid in tgt_cids))
            if l3 > 40960:
                over40k_3.append((traj["trajectory_id"], cid, l3, cid in tgt_cids))
    lens25_all.sort()
    lens25_tgt.sort()
    lens3_all.sort()
    print(f"  Calls={len(lens25_all)} (tgt_calls={len(lens25_tgt)})")
    print(f"  Q2.5 all: p50={lens25_all[len(lens25_all)//2]}, p95={lens25_all[int(len(lens25_all)*0.95)]}, max={lens25_all[-1]} | >32K={len(over32k_25)} (tgt={sum(1 for x in over32k_25 if x[3])})")
    print(f"  Q3   all: p50={lens3_all[len(lens3_all)//2]}, p95={lens3_all[int(len(lens3_all)*0.95)]}, max={lens3_all[-1]} | >32K={len(over32k_3)} | >40K={len(over40k_3)} (tgt={sum(1 for x in over40k_3 if x[3])})")
    if over32k_25:
        for row in sorted(over32k_25, key=lambda x: -x[2])[:15]:
            print(f"    >32K Q2.5: traj={row[0]} call={row[1]} tok={row[2]} is_tgt={row[3]}")
    report[fname] = {
        "trajs": len(trajs),
        "targets": n_targets,
        "supported": n_sup,
        "unsupported": n_unsup,
        "calls": len(lens25_all),
        "q25_max": lens25_all[-1],
        "q25_over32k_calls": len(over32k_25),
        "q25_over32k_tgt_calls": sum(1 for x in over32k_25 if x[3]),
        "q3_max": lens3_all[-1],
        "q3_over40k_calls": len(over40k_3),
        "q3_over40k_tgt_calls": sum(1 for x in over40k_3 if x[3]),
    }

(BASE / "logs" / "precheck_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("\nSaved precheck_summary.json")
