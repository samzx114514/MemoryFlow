#!/usr/bin/env python3
"""
Read-only builder for GenMem 100-Trajectory Manifest on Server 243.
Reads strictly read-only from:
  - /data1/songzhengxing_intern_dccv2/mf_complete_20261111/genmem_merged96_20261112_v1/
  - /data1/lyx/genmem_flow_probe/build_informative30/screened_pool.json
  - /data2/pkuiti/songzhengxing_intern/memoryflow/artifacts/raw/genmem_batch10_v3/genmem_batch10_selection_v1.zip
  - /mnt/nas/A800-244/data/sp/jxk/xwx/rqk/distilled_data/rich_two_stage_deerflow/raw_rollouts/per_run_experiences.jsonl

Writes ONLY to:
  - /data1/songzhengxing_intern_dccv2/mf_module_a_genmem100_20261212/
"""

import hashlib
import json
import os
import zipfile
from collections import Counter, defaultdict

OUT_DIR = "/data1/songzhengxing_intern_dccv2/mf_module_a_genmem100_20261212"
RAW_OUT = os.path.join(OUT_DIR, "raw_trajectories_100")
NAS_PATH = "/mnt/nas/A800-244/data/sp/jxk/xwx/rqk/distilled_data/rich_two_stage_deerflow/raw_rollouts/per_run_experiences.jsonl"
M96_TRACES = "/data1/songzhengxing_intern_dccv2/mf_complete_20261111/genmem_merged96_20261112_v1/traces"
M96_TARGETS = "/data1/songzhengxing_intern_dccv2/mf_complete_20261111/genmem_merged96_20261112_v1/targets.json"
M96_INTAKE = "/data1/songzhengxing_intern_dccv2/mf_complete_20261111/genmem_merged96_20261112_v1/intake.json"
SP_PATH = "/data1/lyx/genmem_flow_probe/build_informative30/screened_pool.json"
B10_ZIP = "/data2/pkuiti/songzhengxing_intern/memoryflow/artifacts/raw/genmem_batch10_v3/genmem_batch10_selection_v1.zip"


def analyze_trace(tr):
    log = tr.get("memory_stack_log", [])
    agent_evs = [e for e in log if e.get("action") == "agent"]
    nonempty_agent = [e for e in agent_evs if (e.get("content") or "").strip()]
    tool_evs = [e for e in log if e.get("action") == "tool"]
    valid_tool = [
        e
        for e in tool_evs
        if (e.get("content") or "").strip()
        and not str(e.get("content", "")).startswith("Error:")
    ]
    total_agent_chars = sum(len((e.get("content") or "").strip()) for e in nonempty_agent)
    total_tool_chars = sum(len(str(e.get("content") or "")) for e in valid_tool)
    last_agent = (nonempty_agent[-1].get("content") or "").strip() if nonempty_agent else ""
    has_final = ("final answer:" in last_agent.lower()) or (len(last_agent) >= 40)
    tools_used = sorted({e.get("name") for e in tool_evs if e.get("name")})
    q = (tr.get("question") or "").strip()
    passed = (
        len(agent_evs) >= 3
        and len(nonempty_agent) >= 2
        and len(valid_tool) >= 2
        and has_final
        and len(q) >= 10
    )
    score = (
        min(len(nonempty_agent), 15) * 4.0
        + min(len(valid_tool), 20) * 2.0
        + min(total_agent_chars, 8000) / 500.0
    )
    return {
        "num_events": len(log),
        "num_agent_calls": len(agent_evs),
        "num_nonempty_agent_outputs": len(nonempty_agent),
        "num_tool_events": len(tool_evs),
        "num_valid_tool_returns": len(valid_tool),
        "total_agent_chars": total_agent_chars,
        "total_tool_chars": total_tool_chars,
        "has_final_answer": has_final,
        "tools_used": tools_used,
        "quality_pass": passed,
        "quality_score": round(score, 2),
    }


def main():
    os.makedirs(RAW_OUT, exist_ok=True)

    with open(M96_TARGETS, "r", encoding="utf-8") as f:
        m96_t = json.load(f)
    t_counts = Counter(t["sample_id"] for t in m96_t)

    offset_idx = {}
    with open(M96_INTAKE, "r", encoding="utf-8") as f:
        intake = json.load(f)
    for row in intake.get("old_nas_checks", []):
        offset_idx[row["sample_id"]] = {
            "byte_offset": row["byte_offset"],
            "byte_length": row["byte_length"],
            "source_pool": "merged96_old47",
        }

    with open(SP_PATH, "r", encoding="utf-8") as f:
        sp = json.load(f)
    for c in sp["candidates"]:
        sid = c["sample_id"]
        offset_idx.setdefault(sid, {})
        offset_idx[sid].update(
            {
                "byte_offset": c["byte_offset"],
                "byte_length": c["byte_length"],
                "line": c.get("line"),
                "original_sample_id": c.get("original_sample_id"),
                "dataset": c.get("dataset"),
                "screened_claims": len(c.get("claims", []))
                if isinstance(c.get("claims"), list)
                else 0,
                "source_pool": offset_idx[sid].get("source_pool", "screened_pool_279"),
            }
        )

    with zipfile.ZipFile(B10_ZIP) as z:
        sc = json.loads(z.read("genmem_batch10_selection_v1/screening.json"))
        for c in sc["candidates"]:
            sid = c["sample_id"]
            if sid not in offset_idx:
                offset_idx[sid] = {
                    "byte_offset": c["byte_offset"],
                    "byte_length": c["byte_length"],
                    "line": c.get("line"),
                    "original_sample_id": c.get("original_sample_id"),
                    "dataset": c.get("dataset"),
                    "screened_claims": 0,
                    "source_pool": "batch10_screening_80",
                }

    selected = []
    used_sids = set()
    used_orig_ids = set()

    # Tier 1: all 37 verified merged96 trajectories
    for fname in sorted(os.listdir(M96_TRACES)):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(M96_TRACES, fname)
        with open(fpath, "rb") as f:
            raw_bytes = f.read()
        tr = json.loads(raw_bytes.decode("utf-8"))
        sid = tr["sample_id"]
        orig_id = tr.get("original_sample_id") or sid.rsplit("_run_", 1)[0]
        stats = analyze_trace(tr)
        meta = offset_idx.get(sid, {})
        out_fp = os.path.join(RAW_OUT, f"{sid}.json")
        with open(out_fp, "wb") as f:
            f.write(raw_bytes)
        selected.append(
            {
                "rank": len(selected) + 1,
                "tier": "tier1_verified_merged96",
                "sample_id": sid,
                "original_sample_id": orig_id,
                "dataset": tr.get("dataset", "unknown"),
                "question": tr.get("question", ""),
                "existing_verified_targets": t_counts.get(sid, 0),
                "source_ref": fpath,
                "materialized_path": out_fp,
                "nas_byte_offset": meta.get("byte_offset"),
                "nas_byte_length": meta.get("byte_length"),
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                **stats,
            }
        )
        used_sids.add(sid)
        used_orig_ids.add(orig_id)

    # Tier 2: evaluate remaining pre-screened candidates directly from NAS by byte_offset
    pool_evaluated = []
    with open(NAS_PATH, "rb") as nas_f:
        for sid, meta in sorted(offset_idx.items()):
            if sid in used_sids:
                continue
            bo = meta.get("byte_offset")
            bl = meta.get("byte_length")
            if bo is None or bl is None:
                continue
            nas_f.seek(bo)
            chunk = nas_f.read(bl)
            try:
                tr = json.loads(chunk.decode("utf-8"))
            except Exception:
                continue
            if tr.get("sample_id") != sid:
                continue
            orig_id = tr.get("original_sample_id") or sid.rsplit("_run_", 1)[0]
            if orig_id in used_orig_ids:
                continue
            stats = analyze_trace(tr)
            if not stats["quality_pass"]:
                continue
            ds = tr.get("dataset", "unknown")
            if ds in {"math", "gsm8k", "gpqa"}:
                continue
            bonus = min(meta.get("screened_claims", 0), 10) * 1.5
            pool_evaluated.append(
                {
                    "sid": sid,
                    "orig_id": orig_id,
                    "dataset": ds,
                    "question": tr.get("question", ""),
                    "meta": meta,
                    "stats": stats,
                    "rank_score": round(stats["quality_score"] + bonus, 2),
                    "raw_bytes": chunk,
                }
            )

    by_ds = defaultdict(list)
    for item in pool_evaluated:
        by_ds[item["dataset"]].append(item)
    for ds in by_ds:
        by_ds[ds].sort(key=lambda x: (-x["rank_score"], x["sid"]))

    quotas = {
        "musique": 20,
        "2wiki": 14,
        "nq": 11,
        "healthbench": 8,
        "hotpotqa": 5,
        "popqa": 3,
        "triviaqa": 1,
        "bamboogle": 1,
    }
    picked = []
    picked_orig = set(used_orig_ids)
    for ds, q in quotas.items():
        ds_cnt = 0
        for item in by_ds.get(ds, []):
            if ds_cnt >= q:
                break
            if item["orig_id"] in picked_orig:
                continue
            picked.append(item)
            picked_orig.add(item["orig_id"])
            ds_cnt += 1

    if len(picked) < 63:
        picked_sids = {x["sid"] for x in picked}
        rem = [
            x
            for x in pool_evaluated
            if x["sid"] not in picked_sids and x["orig_id"] not in picked_orig
        ]
        rem.sort(key=lambda x: (-x["rank_score"], x["sid"]))
        for item in rem:
            if len(picked) >= 63:
                break
            if item["orig_id"] in picked_orig:
                continue
            picked.append(item)
            picked_orig.add(item["orig_id"])

    for item in picked:
        sid = item["sid"]
        out_fp = os.path.join(RAW_OUT, f"{sid}.json")
        tr_obj = json.loads(item["raw_bytes"].decode("utf-8"))
        serialized = json.dumps(tr_obj, ensure_ascii=False, indent=2).encode("utf-8")
        with open(out_fp, "wb") as f:
            f.write(serialized)
        meta = item["meta"]
        bo = meta["byte_offset"]
        bl = meta["byte_length"]
        selected.append(
            {
                "rank": len(selected) + 1,
                "tier": "tier2_nas_screened_expansion",
                "sample_id": sid,
                "original_sample_id": item["orig_id"],
                "dataset": item["dataset"],
                "question": item["question"],
                "existing_verified_targets": 0,
                "source_ref": f"{NAS_PATH}@{bo}+{bl}",
                "materialized_path": out_fp,
                "nas_line": meta.get("line"),
                "nas_byte_offset": bo,
                "nas_byte_length": bl,
                "sha256": hashlib.sha256(item["raw_bytes"]).hexdigest(),
                **item["stats"],
            }
        )

    ds_dist = Counter(x["dataset"] for x in selected)
    tier_dist = Counter(x["tier"] for x in selected)
    call_counts = [x["num_agent_calls"] for x in selected]
    event_counts = [x["num_events"] for x in selected]

    manifest = {
        "schema_version": "memoryflow.module_a.genmem_trajectories_manifest.v1",
        "created_date": "2026-12-12",
        "master_corpus_inventory": {
            "nas_raw_rollouts_path": NAS_PATH,
            "nas_raw_rollouts_bytes": os.path.getsize(NAS_PATH),
            "nas_total_raw_trajectories": 149265,
            "nas_dataset_counts": {
                "2wiki": 17653,
                "musique": 14037,
                "hotpotqa": 14022,
                "nq": 14018,
                "popqa": 14019,
                "triviaqa": 14013,
                "healthbench": 14024,
                "deepresearch": 1272,
                "bamboogle": 500,
                "gpqa": 1792,
                "gsm8k": 29892,
                "math": 14023,
            },
            "structural_shortlist_runs": 685,
            "structural_shortlist_unique_tasks": 516,
            "screened_pool_candidates": len(sp["candidates"]),
            "existing_merged96_trajectories": 37,
            "existing_merged96_targets": 96,
            "evaluated_quality_passing_expansion_pool": len(pool_evaluated),
        },
        "selected_count": len(selected),
        "tier_distribution": dict(tier_dist),
        "dataset_distribution": dict(ds_dist),
        "call_length_summary": {
            "min_agent_calls": min(call_counts),
            "median_agent_calls": sorted(call_counts)[len(call_counts) // 2],
            "mean_agent_calls": round(sum(call_counts) / len(call_counts), 2),
            "max_agent_calls": max(call_counts),
            "min_events": min(event_counts),
            "mean_events": round(sum(event_counts) / len(event_counts), 2),
            "max_events": max(event_counts),
        },
        "materialized_dir_on_243": RAW_OUT,
        "trajectories": selected,
    }

    out_manifest = os.path.join(OUT_DIR, "genmem_100_trajectories_manifest.json")
    with open(out_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("MANIFEST WRITTEN:", out_manifest)
    print("selected_count:", len(selected))
    print("tier_distribution:", dict(tier_dist))
    print("dataset_distribution:", dict(ds_dist))
    print("call_length_summary:", manifest["call_length_summary"])


if __name__ == "__main__":
    main()
