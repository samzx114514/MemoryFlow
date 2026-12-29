#!/usr/bin/env python3
"""Check harness index.jsonl fields/stats + SP2 central vs subagent full message visibility."""
import json
import os
from collections import Counter
from pathlib import Path

BASE = Path(os.path.expanduser("~/shared"))


def check_index_stats():
    idx_path = BASE / "dcc-20261113-harness-trajectories/index.jsonl"
    rows = [json.loads(ln) for ln in idx_path.read_text().splitlines() if ln.strip()]
    print(f"=== HARNESS index.jsonl ({len(rows)} rows) ===")
    print("Row[0] full:", json.dumps(rows[0], indent=2))
    by_dh = Counter((r["dataset"], r["harness"], r["status"]) for r in rows)
    for k in sorted(by_dh):
        print(f"  {k}: {by_dh[k]}")


def check_sp2_full():
    runs = [
        ("SP2-P1-NBA", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/nba_train137__deepseek-flash__sp2_closed_mono"),
        ("SP2-P1-CLAUSE", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/clause_train180__deepseek-flash__sp2_closed_mono"),
        ("SP2-P1-FIN", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/fin_train240__deepseek-flash__sp2_closed_mono"),
        ("SP2-P2-NBA", "sp2-deepseek-phase1-phase2-20261126-28/phase2_deepseek-flash_20261128/nba_train137__deepseek-flash__sp2_closed_mono"),
        ("SP2-P2-FIN", "sp2-deepseek-phase1-phase2-20261126-28/phase2_deepseek-flash_20261128/fin_train240__deepseek-flash__sp2_closed_mono"),
        ("SP2-P1-NBA-v4pro", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-v4-pro_20261126/nba_train137__deepseek-v4-pro__sp2_closed_mono"),
        ("SP2-Qwen3-NBA-test43", "sp2-qwen3-32b-nba-216-20261207/nba_test43__Qwen3-32B__M00_Base"),
    ]
    for label, rel in runs:
        p = BASE / rel
        scores_p = p / "evaluation/scores.jsonl"
        scores = [json.loads(ln) for ln in scores_p.read_text().splitlines() if ln.strip()] if scores_p.exists() else []
        acc_vals = []
        for s in scores:
            m = s.get("metrics") or {}
            for k in ("accuracy", "exact_match", "f1", "score", "passed"):
                if k in m:
                    acc_vals.append((k, m[k]))
                    break
        print(f"\n=== {label}: scores={len(scores)} ===")
        if scores:
            print("  sample metrics:", scores[0].get("metrics"))
            if acc_vals:
                kname = acc_vals[0][0]
                vals = [v for _, v in acc_vals if isinstance(v, (int, float, bool))]
                n_pass = sum(1 for v in vals if v >= 0.99)
                n_fail = sum(1 for v in vals if v < 0.99)
                print(f"  metric={kname}: high(>=0.99)={n_pass}, lower={n_fail}, mean={sum(vals)/max(len(vals),1):.3f}")

        # Inspect attempts/0000 state.json + trace.jsonl in detail
        att = p / "inference/attempts/0000"
        st = json.loads((att / "state.json").read_text())
        msgs = st.get("messages", [])
        tool_names = Counter(m.get("name") for m in msgs if (m.get("type") or m.get("role")) == "tool")
        ai_lens = [len(str(m.get("content") or "")) for m in msgs if (m.get("type") or m.get("role")) == "ai"]
        print(f"  0000 state.json: msgs={len(msgs)}, tool_names={dict(tool_names)}, ai_content_lens={ai_lens}")
        # Check if any attempt has direct read_file/bash in central state.json
        direct_tool_atts = 0
        subagent_runs_rich = 0
        for a in sorted((p / "inference/attempts").iterdir())[:30]:
            sf = a / "state.json"
            if not sf.exists():
                continue
            s = json.loads(sf.read_text())
            tnames = {m.get("name") for m in s.get("messages", []) if (m.get("type") or m.get("role")) == "tool"}
            if tnames - {"sp_delegate", None}:
                direct_tool_atts += 1
        print(f"  first 30 attempts with non-delegate tools in central state.json: {direct_tool_atts}/30")

        # For attempts/0000, inspect ALL subagent task_running messages
        tlines = [json.loads(ln) for ln in (att / "trace.jsonl").read_text().splitlines() if ln.strip()]
        by_tid = {}
        for tl in tlines:
            if tl.get("kind") == "custom":
                d = tl["data"]
                by_tid.setdefault(d.get("task_id"), []).append(d)
        for tid, evs in by_tid.items():
            running = [e for e in evs if e.get("type") == "task_running"]
            roles = Counter((e.get("message", {}).get("type") or e.get("message", {}).get("role")) for e in running)
            ai_prose = [len(str(e.get("message", {}).get("content") or "")) for e in running if (e.get("message", {}).get("type") or e.get("message", {}).get("role")) == "ai" and len(str(e.get("message", {}).get("content") or "").strip()) >= 50]
            comp = [e for e in evs if e.get("type") == "task_completed"]
            comp_len = len(str(comp[0].get("result", ""))) if comp else 0
            print(f"    subagent {evs[0].get('subagent_type')}/{evs[0].get('a2a_stage')}: running={len(running)}, roles={dict(roles)}, ai_prose_lens={ai_prose}, comp_len={comp_len}")


if __name__ == "__main__":
    check_index_stats()
    check_sp2_full()
