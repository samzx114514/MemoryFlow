#!/usr/bin/env python3
"""
Pick a clean, balanced, padded selection (~110 trajectories) across all
(3 benchmarks x 5 frameworks) from our read-only 244 survey outputs,
and stream ONLY those selected raw files via a single read-only SSH tar pipe
into module_c_pipeline/raw_samples/.
"""
from __future__ import annotations

import json
import subprocess
import tarfile
from collections import Counter
from pathlib import Path

PIPELINE_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_c_pipeline")
SCRIPTS_DIR = PIPELINE_DIR / "scripts"
RAW_DIR = PIPELINE_DIR / "raw_samples"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def read_text_auto(p: Path) -> str:
    b = p.read_bytes()
    if b.startswith((b"\xff\xfe", b"\xfe\xff")):
        return b.decode("utf-16")
    return b.decode("utf-8-sig")


def parse_scan_outputs():
    raw = read_text_auto(SCRIPTS_DIR / "scan_244_output.txt")
    _, jpart = raw.split("___JSON_START___", 1)
    data = json.loads(jpart.strip())

    # Parse opencode output
    oc_lines = read_text_auto(SCRIPTS_DIR / "scan_opencode_output.txt").splitlines()
    suite_map = {"rulearena_nba": "nba", "clause": "clause", "finauditing": "finauditing"}
    cur_bench = None
    opencode_map = {"nba": [], "clause": [], "finauditing": []}
    for ln in oc_lines:
        if ln.startswith("opencode |"):
            suite = ln.split("|")[1].split(":")[0].strip()
            cur_bench = suite_map[suite]
        elif ln.strip().startswith("JSON:") and cur_bench:
            arr = json.loads(ln.strip()[5:].strip())
            for good_s, n_asst, n_calls, tot_chars, tid, ds, rel_arch, lresp in arr:
                opencode_map[cur_bench].append({
                    "benchmark": cur_bench,
                    "framework": "opencode",
                    "agent_model": "deepseek-flash",
                    "rel_archive": f"dcc-20261113-harness-trajectories/{rel_arch}",
                    "task_id": tid,
                    "dataset": ds,
                    "subcat": ds,
                    "calls": n_calls,
                    "chars": tot_chars,
                    "good_sents": good_s,
                    "good_turns": n_asst,
                    "prose_score": good_s * 3.0,
                    "has_final_prose": lresp >= 80,
                })
    for b, items in opencode_map.items():
        data["harnesses"][f"{b}__opencode"] = items
    return data


def pick_diverse(items, n_pick, balance_key=None, prefer_pass_fail=False, used_task_ids=None):
    """Pick up to n_pick diverse items, preferring distinct task_ids, subcats, and pass/fail mix."""
    used_task_ids = used_task_ids or set()
    picked = []
    picked_keys = set()

    # Helper to try adding from pool with round-robin over groups
    def add_round_robin(pool, key_fn, limit):
        groups = {}
        for it in pool:
            groups.setdefault(key_fn(it), []).append(it)
        keys = sorted(groups.keys())
        idx = 0
        while len(picked) < limit and any(groups.values()):
            k = keys[idx % len(keys)]
            idx += 1
            if not groups[k]:
                continue
            cand = groups[k].pop(0)
            uid = (cand["framework"], cand["task_id"])
            if uid in picked_keys:
                continue
            picked.append(cand)
            picked_keys.add(uid)

    # First pass: prefer tasks not already used by another framework
    fresh = [it for it in items if it["task_id"] not in used_task_ids]
    overlap = [it for it in items if it["task_id"] in used_task_ids]

    if prefer_pass_fail:
        # Interleave pass & fail (and unknown if needed)
        key_fn = lambda it: (it.get("outcome", "unknown"), it.get("subcat", ""))
    elif balance_key:
        key_fn = lambda it: it.get(balance_key, "")
    else:
        key_fn = lambda it: it.get("subcat", "")

    add_round_robin(fresh, key_fn, n_pick)
    if len(picked) < n_pick:
        add_round_robin(overlap, key_fn, n_pick)
    return picked


def main():
    data = parse_scan_outputs()

    # Padded trajectory counts (we target ~75-85 final trajs for 120 targets; download ~115 as clean buffer)
    sp2_pick_counts = {"nba": 18, "clause": 18, "finauditing": 18}
    harness_pick_counts = {
        ("nba", "codex"): 8,
        ("nba", "openhands-sdk"): 7,
        ("nba", "mini-swe-agent"): 6,
        ("nba", "opencode"): 6,
        ("clause", "codex"): 9,
        ("clause", "openhands-sdk"): 7,
        ("clause", "mini-swe-agent"): 6,
        ("clause", "opencode"): 2,  # all 2 ultra-rich clause opencode trajectories
        ("finauditing", "codex"): 8,
        ("finauditing", "openhands-sdk"): 7,
        ("finauditing", "mini-swe-agent"): 6,
        ("finauditing", "opencode"): 6,
    }

    selected = []
    used_tids = set()

    # 1. Pick SP2 first (balancing pass/fail & subcats & deepseek-flash + v4-pro on NBA)
    for bench, n_pick in sp2_pick_counts.items():
        pool = data["sp2"][bench]
        # On NBA, include both flash and v4-pro!
        picks = pick_diverse(pool, n_pick, prefer_pass_fail=True, used_task_ids=used_tids)
        for p in picks:
            used_tids.add(p["task_id"])
            selected.append(p)
        print(f"  Selected SP2 | {bench:11s}: {len(picks):2d} | outcomes={dict(Counter(x['outcome'] for x in picks))} | subcats={dict(Counter(x['subcat'] for x in picks))}")

    # 2. Pick 4 external harnesses
    for (bench, h), n_pick in sorted(harness_pick_counts.items()):
        pool = data["harnesses"].get(f"{bench}__{h}", [])
        picks = pick_diverse(pool, n_pick, balance_key="subcat", used_task_ids=used_tids)
        for p in picks:
            used_tids.add(p["task_id"])
            selected.append(p)
        print(f"  Selected {h:14s} | {bench:11s}: {len(picks):2d} | subcats={dict(Counter(x['subcat'] for x in picks))}")

    manifest_path = RAW_DIR / "selected_manifest.json"
    manifest_path.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTotal selected trajectories to download: {len(selected)} (saved to {manifest_path})")

    # Build relative file list under ~/shared/ for single tar stream
    rel_paths = []
    for item in selected:
        if item["framework"] == "SP2":
            rd = item["rel_dir"]
            rel_paths.append(f"{rd}/trace.jsonl")
            rel_paths.append(f"{rd}/result.json")
            rel_paths.append(f"{rd}/state.json")
        else:
            rel_paths.append(item["rel_archive"])

    rel_paths = sorted(set(rel_paths))
    print(f"Streaming {len(rel_paths)} files from 244:~/shared via single tar pipe...")

    # Pass file list on stdin to remote `tar -czf - -C ~/shared -T -`
    tar_bundle = RAW_DIR / "_bundle.tar.gz"
    proc = subprocess.Popen(
        ["ssh", "244", "tar -czf - -C ~/shared -T -"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    filelist_bytes = ("\n".join(rel_paths) + "\n").encode("utf-8")
    out_bytes, err_bytes = proc.communicate(input=filelist_bytes)
    if proc.returncode != 0:
        raise RuntimeError(f"SSH tar failed (rc={proc.returncode}): {err_bytes.decode('utf-8', errors='replace')}")
    tar_bundle.write_bytes(out_bytes)
    print(f"Downloaded bundle: {tar_bundle.stat().st_size / (1024*1024):.2f} MB")

    # Extract bundle into RAW_DIR
    with tarfile.open(tar_bundle, "r:gz") as tf:
        tf.extractall(path=RAW_DIR)
    tar_bundle.unlink()
    print(f"Extracted cleanly into {RAW_DIR}")


if __name__ == "__main__":
    main()
