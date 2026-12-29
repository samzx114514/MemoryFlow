#!/usr/bin/env python3
"""Inspect TrajDebug-main.zip, TraceElephant SWE-Agent prose, and TheAgentCompany/experiments."""
import json
import re
import urllib.request
import zipfile
from pathlib import Path

RAW_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_b_pipeline\raw_data")
TE_ZIP = Path(r"F:\CodexProject\MemoryFlow-research\outputs\MemoryFlow_备用实验_20261119\data\traceelephant_data\source.zip")


def inspect_trajdebug():
    print("=== 1. TRAJERRBENCH (from TrajDebug-main.zip) ===")
    zpath = RAW_DIR / "TrajDebug-main.zip"
    with zipfile.ZipFile(zpath) as zf:
        en_jsons = sorted(
            n for n in zf.namelist()
            if "data/trajerrbench/en/" in n and n.endswith(".json")
        )
        by_sub = {}
        for n in en_jsons:
            parts = n.split("/")
            sub = parts[-2]
            by_sub.setdefault(sub, []).append(n)
        for sub, files in by_sub.items():
            print(f"  Subdir {sub}: {len(files)} json files")
            sample = json.loads(zf.read(files[0]).decode("utf-8"))
            print(f"    Sample file: {files[0].split('/')[-1]}")
            print(f"    Top keys: {list(sample.keys())}")
            for k, v in sample.items():
                if k in ("trajectory", "messages", "history", "steps", "conversation"):
                    print(f"    {k}: type={type(v).__name__}, len={len(v) if hasattr(v, '__len__') else 'n/a'}")
                    if isinstance(v, list) and v:
                        print(f"      item[0] keys: {list(v[0].keys()) if isinstance(v[0], dict) else type(v[0])}")
                        print(f"      item[0] preview: {str(v[0])[:220]}")
                        if len(v) > 2:
                            print(f"      item[2] preview: {str(v[2])[:220]}")
                else:
                    print(f"    {k}: {str(v)[:140]}")


def inspect_traceelephant_prose():
    print("\n=== 2. TRACEELEPHANT SWE-AGENT PROSE CHECK ===")
    with zipfile.ZipFile(TE_ZIP) as zf:
        meta_files = sorted(
            n for n in zf.namelist()
            if n.startswith("data/swe-agent-runs-swe-bench/") and n.endswith("/trace_metadata.json")
        )
        has_prose = []
        no_prose = []
        for mf in meta_files:
            tdir = mf.rsplit("/", 1)[0]
            tid = tdir.split("/")[-1]
            sr = json.loads(zf.read(f"{tdir}/step_records.json").decode("utf-8"))
            meta = json.loads(zf.read(mf).decode("utf-8"))
            prose_steps = []
            for idx, s in enumerate(sr, 1):
                out = s.get("output", {})
                msg = {}
                if isinstance(out, dict) and "choices" in out and out["choices"]:
                    msg = out["choices"][0].get("message", {}) or {}
                content = (msg.get("content") or "").strip()
                if len(content) >= 40:
                    prose_steps.append((idx, len(content), content[:100].replace("\n", " ")))
            if prose_steps:
                has_prose.append((tid, len(sr), meta.get("mistake_step"), len(prose_steps), prose_steps[-1]))
            else:
                # check last step output
                last_msg = sr[-1]["output"]["choices"][0]["message"] if sr else {}
                no_prose.append((tid, len(sr), meta.get("mistake_step"), str(last_msg)[:120]))
        print(f"  With prose >=40 chars: {len(has_prose)} / {len(meta_files)}")
        for r in has_prose:
            print(f"    {r[0]:36s} steps={r[1]:2d} mstep={str(r[2]):3s} p_cnt={r[3]:2d} last_p=step{r[4][0]}({r[4][1]}c): {r[4][2]}")
        print(f"  Without prose: {len(no_prose)} (first 3: {[x[0] for x in no_prose[:3]]})")


def probe_tac():
    print("\n=== 3. THEAGENTCOMPANY/EXPERIMENTS PROBE ===")
    urls = [
        "https://raw.githubusercontent.com/TheAgentCompany/experiments/main/README.md",
        "https://github.com/TheAgentCompany/experiments/tree/main/evaluation/1.0.0",
    ]
    for url in urls:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = resp.read().decode("utf-8", errors="ignore")
                print(f"  OK {url} -> len={len(body)}")
                if "README" in url:
                    print("  README snippet:\n" + body[:800])
                else:
                    # extract model run folder names from github HTML
                    matches = sorted(set(re.findall(r'evaluation/1\.0\.0/([A-Za-z0-9._-]+)', body)))
                    print(f"  Found {len(matches)} run dirs in HTML:", matches[:20])
        except Exception as e:
            print(f"  ERR {url} -> {e}")


if __name__ == "__main__":
    inspect_trajdebug()
    inspect_traceelephant_prose()
    probe_tac()
