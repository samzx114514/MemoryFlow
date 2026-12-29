#!/usr/bin/env python3
"""Survey all 44 TraceElephant SWE-Agent trajectories inside local source.zip."""
import json
import zipfile
from pathlib import Path

ZPATH = Path(r"F:\CodexProject\MemoryFlow-research\outputs\MemoryFlow_备用实验_20261119\data\traceelephant_data\source.zip")


def main():
    with zipfile.ZipFile(ZPATH) as zf:
        meta_files = sorted(
            n for n in zf.namelist()
            if n.startswith("data/swe-agent-runs-swe-bench/") and n.endswith("/trace_metadata.json")
        )
        print(f"Found {len(meta_files)} SWE-Agent trajectories")
        rows = []
        for mf in meta_files:
            task_dir = mf.rsplit("/", 1)[0]
            task_id = task_dir.split("/")[-1]
            sr_file = f"{task_dir}/step_records.json"
            meta = json.loads(zf.read(mf).decode("utf-8"))
            sr = json.loads(zf.read(sr_file).decode("utf-8"))
            # inspect structure of first one
            if not rows:
                print("Sample meta keys:", list(meta.keys()))
                print("Sample meta:", json.dumps(meta, indent=2)[:800])
                print("Sample sr type:", type(sr), "len:", len(sr))
                if isinstance(sr, list) and sr:
                    print("Sample sr[0] keys:", list(sr[0].keys()))
                    if "input" in sr[0]:
                        print("Sample sr[0]['input'] keys:", list(sr[0]["input"].keys()) if isinstance(sr[0]["input"], dict) else type(sr[0]["input"]))
                    if "output" in sr[0]:
                        print("Sample sr[0]['output'] preview:", str(sr[0]["output"])[:300])
            n_steps = len(sr) if isinstance(sr, list) else 0
            # Count how many steps have non-empty assistant prose (not just tool_calls)
            asst_prose_steps = 0
            total_new_chars = 0
            for s in (sr if isinstance(sr, list) else []):
                out = s.get("output")
                txt = ""
                if isinstance(out, str):
                    txt = out
                elif isinstance(out, dict):
                    txt = out.get("content") or ""
                    if not txt and "choices" in out:
                        msg = out["choices"][0].get("message", {})
                        txt = msg.get("content") or ""
                if isinstance(txt, str) and len(txt.strip()) > 30:
                    asst_prose_steps += 1
                    total_new_chars += len(txt)
            # Estimate total unique message chars from last step's input.messages
            last_chars = 0
            if isinstance(sr, list) and sr:
                inp = sr[-1].get("input", {})
                msgs = inp.get("messages", []) if isinstance(inp, dict) else []
                for m in msgs:
                    c = m.get("content")
                    if isinstance(c, str):
                        last_chars += len(c)
            rows.append({
                "task_id": task_id,
                "n_steps": n_steps,
                "asst_prose_steps": asst_prose_steps,
                "last_chars": last_chars,
                "mistake_step": meta.get("mistake_step"),
                "mistake_agent": meta.get("mistake_agent"),
                "mistake_reason": (meta.get("mistake_reason") or "")[:90],
            })

        print("\nSummary table (sorted by n_steps):")
        for r in sorted(rows, key=lambda x: x["n_steps"]):
            print(
                f"  {r['task_id']:38s} steps={r['n_steps']:3d} prose={r['asst_prose_steps']:2d} "
                f"chars={r['last_chars']:7d} mstep={str(r['mistake_step']):4s} | {r['mistake_reason']}"
            )


if __name__ == "__main__":
    main()
