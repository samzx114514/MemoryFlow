#!/usr/bin/env python3
"""Compute detailed stats for module_b_build_report.md and smoke-test tools/inspect.py."""
import json
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

MASTER = Path(r"f:\AntigravityProject\MemoryFlow\module_b_pipeline\module_b_targets.json")
META = Path(r"f:\AntigravityProject\MemoryFlow\module_b_pipeline\scoring_only\module_b_attribution_meta.json")
BATCH_DIR = Path(r"F:\MemoryFlow_Harness_Annotate\module_b_batch_run\batches")

m = json.loads(MASTER.read_text(encoding="utf-8"))
meta = json.loads(META.read_text(encoding="utf-8"))
meta_by_tid = {r["trajectory_id"]: r for r in meta["records"]}

groups = {}
for tr in m["trajectories"]:
    tid = tr["trajectory_id"]
    sd = meta_by_tid[tid]["sub_domain"]
    groups.setdefault(sd, []).append(tr)

print("=== SUB-DOMAIN STATS ===")
for sd in sorted(groups.keys()):
    trs = groups[sd]
    calls = [len(t["calls"]) for t in trs]
    units = [sum(len(c["new_context_units"]) + len(c["output_units"]) for c in t["calls"]) for t in trs]
    chars = [sum(len(u["text"]) for c in t["calls"] for u in c["new_context_units"] + c["output_units"]) for t in trs]
    tgts = [len(t["targets"]) for t in trs]
    roles = Counter(tgt["target_role"] for t in trs for tgt in t["targets"])
    sub_ds = Counter(t["sub_dataset"] for t in trs)
    err_types = Counter(
        str(meta_by_tid[t["trajectory_id"]].get("critical_error_type") or "expert_mistake_step_or_checkpoint")
        for t in trs
    )
    print(f"\n[{sd}] trajs={len(trs)}, targets={sum(tgts)} (roles={dict(roles)})")
    print(f"  calls: min={min(calls)}, med={statistics.median(calls):.1f}, mean={statistics.mean(calls):.1f}, max={max(calls)}, total={sum(calls)}")
    print(f"  units: min={min(units)}, med={statistics.median(units):.1f}, mean={statistics.mean(units):.1f}, max={max(units)}, total={sum(units)}")
    print(f"  chars: min={min(chars)}, med={statistics.median(chars):.0f}, mean={statistics.mean(chars):.0f}, max={max(chars)}")
    print(f"  sub_datasets: {dict(sub_ds)}")
    print(f"  error_types:  {err_types.most_common(10)}")

all_calls = [len(t["calls"]) for t in m["trajectories"]]
all_units = [sum(len(c["new_context_units"]) + len(c["output_units"]) for c in t["calls"]) for t in m["trajectories"]]
all_chars = [sum(len(u["text"]) for c in t["calls"] for u in c["new_context_units"] + c["output_units"]) for t in m["trajectories"]]
all_roles = Counter(tgt["target_role"] for t in m["trajectories"] for tgt in t["targets"])
print("\n=== OVERALL STATS ===")
print(f"trajs={len(m['trajectories'])}, targets={sum(len(t['targets']) for t in m['trajectories'])}, roles={dict(all_roles)}")
print(f"calls: min={min(all_calls)}, med={statistics.median(all_calls):.1f}, mean={statistics.mean(all_calls):.1f}, max={max(all_calls)}, total={sum(all_calls)}")
print(f"units: min={min(all_units)}, med={statistics.median(all_units):.1f}, mean={statistics.mean(all_units):.1f}, max={max(all_units)}, total={sum(all_units)}")
print(f"chars: min={min(all_chars)}, med={statistics.median(all_chars):.0f}, mean={statistics.mean(all_chars):.0f}, max={max(all_chars)}")

print("\n=== BATCH SIZES ===")
for bp in sorted(BATCH_DIR.glob("batch_*.json")):
    bo = json.loads(bp.read_text(encoding="utf-8"))
    print(f"  {bp.name}: trajs={bo['num_trajectories']:2d}, targets={bo['num_targets']:2d}, size={bp.stat().st_size/(1024*1024):.2f} MB")

# Smoke-test tools/inspect.py
p = subprocess.run(
    [sys.executable, r"F:\MemoryFlow_Harness_Annotate\module_b_batch_run\tools\inspect.py", "batch_01.json", "targets"],
    capture_output=True, text=True, encoding="utf-8",
)
print(f"\ntools/inspect.py smoke test rc={p.returncode}, lines={len(p.stdout.splitlines())}")
for ln in p.stdout.splitlines()[:6]:
    print(" ", ln[:110])
