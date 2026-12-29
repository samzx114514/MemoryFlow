#!/usr/bin/env python3
"""Inspect exact event/message structures across TAC, TrajErrBench (swebenchpro + tau2bench), and TraceElephant."""
import gzip
import json
import zipfile
from pathlib import Path

RAW = Path(r"f:\AntigravityProject\MemoryFlow\module_b_pipeline\raw_data")


def inspect_tac():
    print("=== TAC SAMPLE EVENTS ===")
    p = RAW / "theagentcompany" / "trajectories" / "traj_finance-expense-validation-image.json.gz"
    evs = json.loads(gzip.open(p, "rt", encoding="utf-8").read())
    print(f"Total events: {len(evs)}")
    for e in evs:
        src = e.get("source")
        act = e.get("action")
        obs = e.get("observation")
        args = e.get("args") or {}
        thought = args.get("thought") or ""
        msg = e.get("message") or ""
        content = e.get("content") or ""
        tcm = e.get("tool_call_metadata")
        has_extras_ss = isinstance(e.get("extras"), dict) and ("screenshot" in e["extras"] or "dom_object" in e["extras"])
        print(
            f"  id={e.get('id'):2d} src={str(src):11s} act={str(act):18s} obs={str(obs):12s} "
            f"th={len(thought):4d} msg={len(msg):4d} cnt={len(content):5d} ss={has_extras_ss}"
        )
        if thought:
            print("     THOUGHT:", thought[:200].replace("\n", " "))
        if act == "finish":
            print("     FINISH ARGS:", str(args)[:300].replace("\n", " "))
        if obs in ("run", "run_ipython", "read", "browse") and content:
            print("     OBS:", content[:200].replace("\n", " "))


def inspect_teb_samples():
    print("\n=== TRAJERRBENCH SAMPLES ===")
    zpath = RAW / "TrajDebug-main.zip"
    with zipfile.ZipFile(zpath) as zf:
        for sub in ("tau2bench", "swebenchpro"):
            files = sorted(
                n for n in zf.namelist()
                if f"data/trajerrbench/en/{sub}/" in n and n.endswith(".json")
            )
            d = json.loads(zf.read(files[0]).decode("utf-8"))
            print(f"\n--- {sub}: {files[0].split('/')[-1]} ---")
            print("meta:", json.dumps(d["metadata"], ensure_ascii=False)[:500])
            for m in d["messages"][:10]:
                print(f"  step={m.get('step')} role={m.get('role')} name={m.get('name')} len={len(str(m.get('content') or ''))}: {str(m.get('content') or '')[:140].replace(chr(10), ' ')}")
            print("  ... last 3 messages:")
            for m in d["messages"][-3:]:
                print(f"  step={m.get('step')} role={m.get('role')} name={m.get('name')} len={len(str(m.get('content') or ''))}: {str(m.get('content') or '')[:180].replace(chr(10), ' ')}")


if __name__ == "__main__":
    inspect_tac()
    inspect_teb_samples()
