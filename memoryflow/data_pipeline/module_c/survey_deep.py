#!/usr/bin/env python3
"""Deep check of harness index.jsonl, assistant prose quality across all 4 harnesses, and SP2 subagent messages."""
import json
import os
import tarfile
from pathlib import Path

BASE = Path(os.path.expanduser("~/shared"))


def check_harness_index():
    hroot = BASE / "dcc-20261113-harness-trajectories"
    print("=== HARNESS manifest.json ===")
    print((hroot / "manifest.json").read_text()[:1500])
    print("\n=== HARNESS index.jsonl (first 5 lines) ===")
    lines = (hroot / "index.jsonl").read_text().splitlines()
    print(f"Total index lines: {len(lines)}")
    for ln in lines[:5]:
        print(" ", ln[:300])


def inspect_sp2_subagent():
    for label, rel in [
        ("SP2-P1-NBA", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/nba_train137__deepseek-flash__sp2_closed_mono"),
        ("SP2-P1-CLAUSE", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/clause_train180__deepseek-flash__sp2_closed_mono"),
        ("SP2-P1-FIN", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/fin_train240__deepseek-flash__sp2_closed_mono"),
    ]:
        p = BASE / rel
        att = p / "inference/attempts/0000"
        print(f"\n=== {label} attempts/0000 trace.jsonl subagent breakdown ===")
        tlines = [json.loads(ln) for ln in (att / "trace.jsonl").read_text().splitlines() if ln.strip()]
        by_task = {}
        for tl in tlines:
            if tl.get("kind") != "custom":
                continue
            d = tl["data"]
            tid = d.get("task_id")
            by_task.setdefault(tid, []).append(d)
        print(f"  delegated tasks: {len(by_task)}")
        for tid, evs in list(by_task.items())[:2]:
            st = evs[0]
            print(f"  task {tid}: subagent={st.get('subagent_type')}, stage={st.get('a2a_stage')}, events={len(evs)}")
            print(f"    prompt head: {str(st.get('prompt', ''))[:150]!r}")
            running = [e for e in evs if e.get("type") == "task_running"]
            print(f"    task_running count={len(running)}")
            for re_ev in running[:8]:
                msg = re_ev.get("message", {})
                if isinstance(msg, dict):
                    role = msg.get("type") or msg.get("role")
                    content = msg.get("content")
                    cs = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                    tcs = msg.get("tool_calls") or []
                    print(f"      idx={re_ev.get('message_index')} role={role} len={len(cs)} tcs={len(tcs)} name={msg.get('name')} head={cs[:90]!r}")
            comp = [e for e in evs if e.get("type") == "task_completed"]
            if comp:
                print(f"    completed result len={len(str(comp[0].get('result', '')))} head={str(comp[0].get('result', ''))[:150]!r}")


def inspect_harness_prose():
    hroot = BASE / "dcc-20261113-harness-trajectories"
    for bench in ["rulearena_nba", "clause", "finauditing"]:
        for h in ["codex", "opencode", "openhands-sdk", "mini-swe-agent"]:
            d = hroot / bench / h
            samples = sorted([x for x in d.iterdir() if x.is_dir()])[:3]
            stats = []
            for s in samples:
                tp = s / "trajectory.tar.gz"
                if not tp.exists():
                    continue
                with tarfile.open(tp, "r:gz") as tf:
                    names = sorted(m.name for m in tf.getmembers() if m.isfile())
                    reqs = [n for n in names if n.startswith("provider/") and n.endswith(".request.json")]
                    resps = [n for n in names if n.startswith("provider/") and n.endswith(".response")]
                    if not reqs:
                        stats.append((s.name, 0, 0, 0, 0, ""))
                        continue
                    last_req = json.loads(tf.extractfile(reqs[-1]).read().decode("utf-8", errors="replace"))
                    n_calls = len(reqs)
                    asst_texts = []
                    tool_cnt = 0
                    total_chars = 0
                    if "messages" in last_req:
                        for m in last_req["messages"]:
                            r = m.get("role")
                            c = m.get("content")
                            if isinstance(c, list):
                                c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
                            c = str(c or "")
                            total_chars += len(c)
                            if r == "assistant" and len(c.strip()) >= 40:
                                asst_texts.append(c.strip())
                            elif r == "tool":
                                tool_cnt += 1
                    elif "input" in last_req:
                        for item in last_req["input"]:
                            if not isinstance(item, dict):
                                continue
                            it = item.get("type")
                            if it == "message":
                                r = item.get("role")
                                c = item.get("content")
                                if isinstance(c, list):
                                    c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
                                c = str(c or "")
                                total_chars += len(c)
                                if r == "assistant" and len(c.strip()) >= 40:
                                    asst_texts.append(c.strip())
                            elif it == "function_call_output":
                                out = str(item.get("output") or "")
                                total_chars += len(out)
                                tool_cnt += 1
                    # Also parse final response text
                    last_resp_txt = ""
                    if resps:
                        raw = tf.extractfile(resps[-1]).read().decode("utf-8", errors="replace")
                        if raw.lstrip().startswith("{"):
                            try:
                                ro = json.loads(raw)
                                msg = ro.get("choices", [{}])[0].get("message", {})
                                last_resp_txt = str(msg.get("content") or "")
                            except Exception:
                                pass
                        elif "data:" in raw[:400]:
                            # SSE
                            deltas = []
                            completed_out = None
                            for ln in raw.splitlines():
                                if ln.startswith("data:"):
                                    dl = ln[5:].strip()
                                    if dl == "[DONE]":
                                        continue
                                    try:
                                        o = json.loads(dl)
                                        if o.get("type") == "response.completed":
                                            completed_out = o.get("response", {}).get("output", [])
                                        elif "choices" in o:
                                            d_c = o["choices"][0].get("delta", {}).get("content")
                                            if d_c:
                                                deltas.append(d_c)
                                    except Exception:
                                        pass
                            if completed_out is not None:
                                parts = []
                                for oi in completed_out:
                                    if oi.get("type") == "message":
                                        for ci in oi.get("content", []):
                                            if isinstance(ci, dict) and ci.get("text"):
                                                parts.append(ci["text"])
                                last_resp_txt = "\n".join(parts)
                            else:
                                last_resp_txt = "".join(deltas)
                    if len(last_resp_txt.strip()) >= 40:
                        asst_texts.append(last_resp_txt.strip())
                    stats.append((s.name, n_calls, tool_cnt, len(asst_texts), total_chars, last_resp_txt.strip()[:90]))
            print(f"[{bench:13s} | {h:14s}] samples={stats}")


def main():
    check_harness_index()
    inspect_sp2_subagent()
    print("\n=== HARNESS PROSE & CALL STATS (3 samples each) ===")
    inspect_harness_prose()


if __name__ == "__main__":
    main()
