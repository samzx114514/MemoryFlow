#!/usr/bin/env python3
"""Print actual assistant prose sentences from 1-2 representative samples of each framework."""
import json
import os
import tarfile
from pathlib import Path

BASE = Path(os.path.expanduser("~/shared"))


def extract_text(val):
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        return "\n".join(
            (x if isinstance(x, str) else (x.get("text") or x.get("content") or ""))
            for x in val
        )
    return str(val)


def parse_resp(raw: str) -> str:
    s = raw.strip()
    if not s:
        return ""
    if s.startswith("{"):
        o = json.loads(s)
        if "choices" in o and o["choices"]:
            return extract_text(o["choices"][0].get("message", {}).get("content"))
    if "data:" in s[:500]:
        deltas = []
        comp = None
        for ln in s.splitlines():
            if ln.startswith("data:"):
                dl = ln[5:].strip()
                if dl and dl != "[DONE]":
                    try:
                        o = json.loads(dl)
                        if o.get("type") == "response.completed":
                            comp = o.get("response", {}).get("output", [])
                        elif "choices" in o and o["choices"]:
                            dc = o["choices"][0].get("delta", {}).get("content")
                            if dc:
                                deltas.append(dc)
                    except Exception:
                        pass
        if comp is not None:
            return "\n".join(extract_text(oi.get("content")) for oi in comp if isinstance(oi, dict) and oi.get("type") == "message")
        return "".join(deltas)
    return ""


def show_harness_sample(suite, harness, task_id):
    tp = BASE / f"dcc-20261113-harness-trajectories/{suite}/{harness}/{task_id}/trajectory.tar.gz"
    print(f"\n================ {suite} | {harness} | {task_id} ================")
    with tarfile.open(tp, "r:gz") as tf:
        names = sorted(m.name for m in tf.getmembers() if m.isfile())
        reqs = [n for n in names if n.startswith("provider/") and n.endswith(".request.json")]
        resps = [n for n in names if n.startswith("provider/") and n.endswith(".response")]
        last_req = json.loads(tf.extractfile(reqs[-1]).read().decode("utf-8", errors="replace"))
        last_resp = parse_resp(tf.extractfile(resps[-1]).read().decode("utf-8", errors="replace"))
        assts = []
        if "messages" in last_req:
            for i, m in enumerate(last_req["messages"]):
                if m.get("role") == "assistant":
                    c = extract_text(m.get("content")).strip()
                    if c:
                        assts.append((f"msg[{i}]", c))
        elif "input" in last_req:
            for i, item in enumerate(last_req["input"]):
                if isinstance(item, dict) and item.get("type") == "message" and item.get("role") == "assistant":
                    c = extract_text(item.get("content")).strip()
                    if c:
                        assts.append((f"inp[{i}]", c))
        if last_resp.strip():
            assts.append(("FINAL_RESP", last_resp.strip()))
        print(f"  total calls={len(reqs)}, non-empty asst turns={len(assts)}")
        for tag, txt in assts[:6]:
            print(f"  [{tag}] ({len(txt)} chars): {txt[:320]!r}")
        if len(assts) > 6:
            tag, txt = assts[-1]
            print(f"  ... [{tag}] ({len(txt)} chars): {txt[:360]!r}")


def show_sp2_sample(label, rel, att_id):
    att = BASE / rel / "inference/attempts" / att_id
    print(f"\n================ {label} | {att_id} ================")
    tlines = [json.loads(ln) for ln in (att / "trace.jsonl").read_text().splitlines() if ln.strip()]
    by_tid = {}
    for tl in tlines:
        if tl.get("kind") == "custom":
            d = tl["data"]
            by_tid.setdefault(d.get("task_id"), []).append(d)
    for tid, evs in by_tid.items():
        running = [e for e in evs if e.get("type") == "task_running"]
        ai_msgs = [(e.get("message_index"), extract_text((e.get("message") or {}).get("content")).strip())
                   for e in running if ((e.get("message") or {}).get("type") or (e.get("message") or {}).get("role")) == "ai"]
        non_empty = [(idx, txt) for idx, txt in ai_msgs if len(txt) >= 50]
        if non_empty:
            print(f"  subagent {evs[0].get('subagent_type')} (calls={len(ai_msgs)}, prompt_len={len(str(evs[0].get('prompt') or ''))}):")
            print(f"    PROMPT: {str(evs[0].get('prompt') or '')[:260]!r}")
            for idx, txt in non_empty[:3]:
                print(f"    AI[{idx}] ({len(txt)} chars): {txt[:360]!r}")
            if len(non_empty) > 3:
                idx, txt = non_empty[-1]
                print(f"    AI[{idx}] ({len(txt)} chars): {txt[:360]!r}")


def main():
    show_sp2_sample("SP2-P1-NBA-flash", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/nba_train137__deepseek-flash__sp2_closed_mono", "0000")
    show_sp2_sample("SP2-P1-CLAUSE-flash", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/clause_train180__deepseek-flash__sp2_closed_mono", "0002")
    show_sp2_sample("SP2-P1-FIN-flash", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/fin_train240__deepseek-flash__sp2_closed_mono", "0021")

    show_harness_sample("rulearena_nba", "codex", "rulearena-nba-comp0-009")
    show_harness_sample("rulearena_nba", "opencode", "rulearena-nba-comp2-009")
    show_harness_sample("rulearena_nba", "openhands-sdk", "rulearena-nba-comp1-045")
    show_harness_sample("rulearena_nba", "mini-swe-agent", "rulearena-nba-comp1-058")
    show_harness_sample("clause", "codex", "nli_ambiguity_fbbc3b38273675e3")
    show_harness_sample("clause", "openhands-sdk", "nli_inconsistency_10ad34acf9358afa")
    show_harness_sample("clause", "mini-swe-agent", "nli_ambiguity_1c891ca70b365fd1")
    show_harness_sample("finauditing", "codex", "finauditing-finmr-201")
    show_harness_sample("finauditing", "openhands-sdk", "finauditing-finmr-283")


if __name__ == "__main__":
    main()
