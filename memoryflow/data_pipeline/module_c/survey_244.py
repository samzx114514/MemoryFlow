#!/usr/bin/env python3
"""Concise schema & TITO fidelity inspector for SP2 and all 4 harnesses on 244."""
import json
import os
import tarfile
from pathlib import Path

BASE = Path(os.path.expanduser("~/shared"))


def inspect_sp2_detail(run_dir: Path, label: str) -> None:
    print(f"\n================ {label} ================")
    att0 = run_dir / "inference/attempts/0000"
    res = json.loads((att0 / "result.json").read_text())
    print("  result.json:", {k: res.get(k) for k in ("task_id", "status", "native_iterations", "delivery_source")})
    st = json.loads((att0 / "state.json").read_text())
    msgs = st.get("messages", [])
    print(f"  state.json messages len={len(msgs)}")
    for i, m in enumerate(msgs):
        role = m.get("type") or m.get("role")
        c = m.get("content")
        cs = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
        tcs = m.get("tool_calls") or []
        print(f"    msg[{i}] role={role} len={len(cs)} tool_calls={len(tcs)} name={m.get('name')} head={cs[:90]!r}")

    # Also check trace.jsonl structure
    tlines = [json.loads(ln) for ln in (att0 / "trace.jsonl").read_text().splitlines() if ln.strip()]
    kinds = {}
    max_msgs = 0
    for tl in tlines:
        k = tl.get("kind")
        kinds[k] = kinds.get(k, 0) + 1
        d = tl.get("data", {})
        if isinstance(d, dict) and isinstance(d.get("messages"), list):
            max_msgs = max(max_msgs, len(d["messages"]))
    print(f"  trace.jsonl lines={len(tlines)}, kinds={kinds}, max_messages_in_values={max_msgs}")
    # Print message sequence of the longest values snapshot in trace.jsonl
    best_msgs = []
    for tl in tlines:
        d = tl.get("data", {})
        if isinstance(d, dict) and isinstance(d.get("messages"), list) and len(d["messages"]) > len(best_msgs):
            best_msgs = d["messages"]
    print(f"  longest trace snapshot messages ({len(best_msgs)}):")
    for i, m in enumerate(best_msgs[:15]):
        role = m.get("type") or m.get("role")
        c = m.get("content")
        cs = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
        tcs = m.get("tool_calls") or []
        print(f"    [{i:2d}] role={role:8s} len={len(cs):6d} tcs={len(tcs)} name={str(m.get('name')):20s} head={cs[:70]!r}")
    if len(best_msgs) > 15:
        print(f"    ... ({len(best_msgs)-15} more messages)")
        for i in range(max(15, len(best_msgs)-4), len(best_msgs)):
            m = best_msgs[i]
            role = m.get("type") or m.get("role")
            c = m.get("content")
            cs = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
            tcs = m.get("tool_calls") or []
            print(f"    [{i:2d}] role={role:8s} len={len(cs):6d} tcs={len(tcs)} name={str(m.get('name')):20s} head={cs[:70]!r}")

    scores = run_dir / "evaluation/scores.jsonl"
    if scores.exists():
        s0 = json.loads(scores.read_text().splitlines()[0])
        print("  scores[0] keys:", list(s0.keys()))
        print("  scores[0] score/correct fields:", {k: v for k, v in s0.items() if k != "answer" and len(str(v)) < 150})


def inspect_harness(h: str, bench: str = "rulearena_nba") -> None:
    p = BASE / f"dcc-20261113-harness-trajectories/{bench}/{h}"
    sample_dir = sorted(p.iterdir())[0]
    tar_path = sample_dir / "trajectory.tar.gz"
    print(f"\n================ HARNESS: {h} ({bench}/{sample_dir.name}) ================")
    with tarfile.open(tar_path, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile()]
        print(f"  total files in tar: {len(members)}")
        for m in members:
            if "events/event-" in m.name:
                continue
            print(f"    {m.name} ({m.size} B)")
        ev_files = [m for m in members if "events/event-" in m.name]
        if ev_files:
            print(f"    ... plus {len(ev_files)} events/event-*.json files")

        # Check key files
        for m in members:
            if "events/event-" in m.name:
                continue
            nl = m.name.lower()
            if nl.endswith((".json", ".jsonl")) and m.size < 5_000_000:
                raw = tf.extractfile(m).read().decode("utf-8", errors="replace")
                print(f"  >> {m.name} ({m.size} B):")
                if nl.endswith(".jsonl"):
                    lines = [ln for ln in raw.splitlines() if ln.strip()]
                    print(f"     jsonl lines={len(lines)}")
                    types = {}
                    for ln in lines:
                        try:
                            o = json.loads(ln)
                            t = o.get("type") or o.get("kind") or o.get("role") or list(o.keys())[0]
                            types[t] = types.get(t, 0) + 1
                        except Exception:
                            pass
                    print(f"     line types: {types}")
                    for idx in [0, 1, 2, -1]:
                        if -len(lines) <= idx < len(lines):
                            print(f"     line[{idx}]: {lines[idx][:200]}")
                else:
                    try:
                        obj = json.loads(raw)
                        if isinstance(obj, dict):
                            print(f"     keys={list(obj.keys())[:20]}")
                            for k in ("schema_version", "agent", "final_metrics", "steps", "messages", "score", "reward", "passed", "correct", "status", "eval", "evaluation", "result"):
                                if k in obj:
                                    v = obj[k]
                                    if isinstance(v, list):
                                        print(f"     {k}: list(len={len(v)}), item0_keys={list(v[0].keys()) if v and isinstance(v[0], dict) else type(v[0]).__name__ if v else None}")
                                        if v and isinstance(v[0], dict):
                                            print(f"       item0={repr(v[0])[:180]}")
                                        if len(v) > 2 and isinstance(v[2], dict):
                                            print(f"       item2={repr(v[2])[:180]}")
                                    else:
                                        print(f"     {k}: {repr(v)[:180]}")
                        elif isinstance(obj, list):
                            print(f"     list(len={len(obj)}), item0={repr(obj[0])[:180] if obj else None}")
                    except Exception as ex:
                        print(f"     json err: {ex}")


def main():
    inspect_sp2_detail(
        BASE / "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/nba_train137__deepseek-flash__sp2_closed_mono",
        "SP2-DS-NBA",
    )
    for h in ["codex", "mini-swe-agent", "opencode", "openhands-sdk"]:
        inspect_harness(h, "rulearena_nba")


if __name__ == "__main__":
    main()
