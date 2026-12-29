#!/usr/bin/env python3
"""Scan candidate quality, call counts, char lengths, and assistant prose across SP2 and all 4 harnesses."""
import json
import os
import re
import tarfile
from collections import Counter
from pathlib import Path

BASE = Path(os.path.expanduser("~/shared"))


def extract_text(val):
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts = []
        for x in val:
            if isinstance(x, str):
                parts.append(x)
            elif isinstance(x, dict):
                t = x.get("text") or x.get("content") or ""
                if isinstance(t, str):
                    parts.append(t)
        return "\n".join(parts)
    return str(val)


def parse_sse_or_json_resp(raw: str) -> str:
    s = raw.strip()
    if not s:
        return ""
    if s.startswith("{"):
        try:
            o = json.loads(s)
            if "choices" in o and o["choices"]:
                return extract_text(o["choices"][0].get("message", {}).get("content"))
            if "output" in o and isinstance(o["output"], list):
                parts = []
                for oi in o["output"]:
                    if isinstance(oi, dict) and oi.get("type") == "message":
                        parts.append(extract_text(oi.get("content")))
                return "\n".join(p for p in parts if p)
        except Exception:
            return ""
    if "data:" in s[:500]:
        deltas = []
        completed_out = None
        for ln in s.splitlines():
            if ln.startswith("data:"):
                dl = ln[5:].strip()
                if dl == "[DONE]" or not dl:
                    continue
                try:
                    o = json.loads(dl)
                    if o.get("type") == "response.completed":
                        completed_out = o.get("response", {}).get("output", [])
                    elif "choices" in o and o["choices"]:
                        d_c = o["choices"][0].get("delta", {}).get("content")
                        if d_c:
                            deltas.append(d_c)
                except Exception:
                    pass
        if completed_out is not None:
            parts = []
            for oi in completed_out:
                if isinstance(oi, dict) and oi.get("type") == "message":
                    parts.append(extract_text(oi.get("content")))
            return "\n".join(p for p in parts if p)
        return "".join(deltas)
    return ""


def count_good_prose_sents(texts):
    good = 0
    for txt in texts:
        for seg in re.split(r"(?<=[.!?])\s+|\n+", txt):
            seg = seg.strip()
            if 65 <= len(seg) <= 360 and sum(c.isalpha() for c in seg) / max(len(seg), 1) >= 0.52:
                if not re.match(r"^(?:let me|let's|i'll|i will|now i|next i|```|\{|\[tool)", seg, re.I):
                    good += 1
    return good


def survey_sp2():
    print("================ SP2 SUBAGENT SURVEY ================")
    runs = [
        ("SP2-P1-NBA-flash", "nba", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/nba_train137__deepseek-flash__sp2_closed_mono"),
        ("SP2-P1-NBA-v4pro", "nba", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-v4-pro_20261126/nba_train137__deepseek-v4-pro__sp2_closed_mono"),
        ("SP2-Qwen3-NBA-test43", "nba", "sp2-qwen3-32b-nba-216-20261207/nba_test43__Qwen3-32B__M00_Base"),
        ("SP2-Qwen3-NBA-train173", "nba", "sp2-qwen3-32b-nba-216-20261207/nba_train173__Qwen3-32B__M00_Base"),
        ("SP2-P1-CLAUSE-flash", "clause", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/clause_train180__deepseek-flash__sp2_closed_mono"),
        ("SP2-P1-FIN-flash", "fin", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/fin_train240__deepseek-flash__sp2_closed_mono"),
        ("SP2-P2-FIN-flash", "fin", "sp2-deepseek-phase1-phase2-20261126-28/phase2_deepseek-flash_20261128/fin_train240__deepseek-flash__sp2_closed_mono"),
    ]
    for label, bench, rel in runs:
        p = BASE / rel
        scores = {}
        sp = p / "evaluation/scores.jsonl"
        if sp.exists():
            for ln in sp.read_text().splitlines():
                if ln.strip():
                    o = json.loads(ln)
                    scores[o["task_id"]] = o.get("metrics")

        elig_strict = 0  # 6-60 calls, 8K-130K chars, >=3 good prose sents
        elig_relaxed = 0  # 5-60 calls, 5K-200K chars, >=2 good prose sents
        pass_elig = 0
        fail_elig = 0
        sample_info = []
        atts = sorted((p / "inference/attempts").iterdir())
        for att in atts[:80]:
            tf = att / "trace.jsonl"
            rf = att / "result.json"
            if not tf.exists() or not rf.exists():
                continue
            res = json.loads(rf.read_text())
            task_id = res.get("task_id", att.name)
            tlines = [json.loads(ln) for ln in tf.read_text().splitlines() if ln.strip()]
            by_tid = {}
            for tl in tlines:
                if tl.get("kind") == "custom":
                    d = tl["data"]
                    by_tid.setdefault(d.get("task_id"), []).append(d)
            # Pick best subagent in this attempt
            best = None
            for tid, evs in by_tid.items():
                prompt = str(evs[0].get("prompt") or "")
                running = [e for e in evs if e.get("type") == "task_running"]
                ai_cnt = 0
                tool_cnt = 0
                tot_chars = len(prompt)
                asst_texts = []
                for e in running:
                    msg = e.get("message") or {}
                    role = msg.get("type") or msg.get("role")
                    c = extract_text(msg.get("content"))
                    tot_chars += len(c)
                    if role == "ai":
                        ai_cnt += 1
                        if len(c.strip()) >= 50:
                            asst_texts.append(c.strip())
                    elif role == "tool":
                        tool_cnt += 1
                good_s = count_good_prose_sents(asst_texts)
                if ai_cnt >= 5 and tool_cnt >= 3 and good_s >= 2:
                    cand = (good_s, ai_cnt, tool_cnt, tot_chars, evs[0].get("subagent_type"), len(prompt))
                    if best is None or (cand[0], -abs(cand[1] - 15)) > (best[0], -abs(best[1] - 15)):
                        best = cand
            if best:
                good_s, ai_cnt, tool_cnt, tot_chars, stype, plen = best
                if 5 <= ai_cnt <= 60 and 5000 <= tot_chars <= 220000 and good_s >= 2:
                    elig_relaxed += 1
                if 6 <= ai_cnt <= 60 and 8000 <= tot_chars <= 130000 and good_s >= 3:
                    elig_strict += 1
                    m = scores.get(task_id) or {}
                    acc = m.get("accuracy")
                    if acc is not None:
                        if acc >= 0.99:
                            pass_elig += 1
                        else:
                            fail_elig += 1
                    if len(sample_info) < 3:
                        sample_info.append((att.name, task_id, stype, ai_cnt, tool_cnt, tot_chars, good_s, acc))
        print(f"  {label:24s} (scanned {min(len(atts),80):2d}/{len(atts):3d}): strict={elig_strict:2d} (pass={pass_elig}, fail={fail_elig}), relaxed={elig_relaxed:2d}")
        for si in sample_info:
            print(f"    sample: {si}")


def survey_harnesses():
    print("\n================ 4 HARNESSES SURVEY ================")
    hroot = BASE / "dcc-20261113-harness-trajectories"
    rows = [json.loads(ln) for ln in (hroot / "index.jsonl").read_text().splitlines() if ln.strip()]
    by_bh = {}
    for r in rows:
        if r.get("status") != "completed":
            continue
        suite = r["suite"]
        h = r["harness"]
        by_bh.setdefault((suite, h), []).append(r)

    for suite in ["rulearena_nba", "clause", "finauditing"]:
        for h in ["codex", "opencode", "openhands-sdk", "mini-swe-agent"]:
            cands = by_bh.get((suite, h), [])
            # Filter by reasonable calls (6-55) and archive size (< 5MB) first
            pre = [r for r in cands if 6 <= r.get("usage", {}).get("calls", 0) <= 55 and r.get("archive_bytes", 0) <= 6_000_000]
            # Sort to sample diverse datasets (e.g. finmr/finre/finsm) and moderate size
            pre.sort(key=lambda r: (r["dataset"], abs(r["usage"]["calls"] - 14), r["archive_bytes"]))
            # Take evenly spaced up to 40
            step = max(1, len(pre) // 40)
            sample = pre[::step][:40]

            strict_ok = 0
            tito_ok = 0
            empty_last = 0
            good_samples = []
            for r in sample:
                tp = hroot / r["trajectory_archive"]
                if not tp.exists():
                    continue
                try:
                    with tarfile.open(tp, "r:gz") as tf:
                        names = sorted(m.name for m in tf.getmembers() if m.isfile())
                        reqs = [n for n in names if n.startswith("provider/") and n.endswith(".request.json")]
                        resps = [n for n in names if n.startswith("provider/") and n.endswith(".response")]
                        if len(reqs) < 6 or len(reqs) != len(resps):
                            continue
                        first_req = json.loads(tf.extractfile(reqs[0]).read().decode("utf-8", errors="replace"))
                        last_req = json.loads(tf.extractfile(reqs[-1]).read().decode("utf-8", errors="replace"))
                        last_resp = parse_sse_or_json_resp(tf.extractfile(resps[-1]).read().decode("utf-8", errors="replace"))
                        if not last_resp.strip():
                            empty_last += 1

                        # Check prefix growth (first vs last)
                        asst_texts = []
                        tot_chars = 0
                        prefix_ok = False
                        if "messages" in last_req and "messages" in first_req:
                            m0, mN = first_req["messages"], last_req["messages"]
                            prefix_ok = len(mN) >= len(m0) and len(mN) >= 10
                            for m in mN:
                                c = extract_text(m.get("content"))
                                tot_chars += len(c)
                                if m.get("role") == "assistant" and len(c.strip()) >= 50:
                                    asst_texts.append(c.strip())
                        elif "input" in last_req and "input" in first_req:
                            i0, iN = first_req["input"], last_req["input"]
                            prefix_ok = len(iN) >= len(i0) and len(iN) >= 10
                            for item in iN:
                                if not isinstance(item, dict):
                                    continue
                                if item.get("type") == "message":
                                    c = extract_text(item.get("content"))
                                    tot_chars += len(c)
                                    if item.get("role") == "assistant" and len(c.strip()) >= 50:
                                        asst_texts.append(c.strip())
                                elif item.get("type") == "function_call_output":
                                    tot_chars += len(str(item.get("output") or ""))

                        if len(last_resp.strip()) >= 50:
                            asst_texts.append(last_resp.strip())
                            tot_chars += len(last_resp)

                        if prefix_ok:
                            tito_ok += 1
                        good_s = count_good_prose_sents(asst_texts)
                        if prefix_ok and 8000 <= tot_chars <= 150000 and good_s >= 3:
                            strict_ok += 1
                            if len(good_samples) < 3:
                                good_samples.append((r["id"], r["dataset"], len(reqs), tot_chars, len(asst_texts), good_s, len(last_resp)))
                except Exception:
                    continue
            print(f"  [{suite:13s} | {h:14s}] completed={len(cands):3d}, pre={len(pre):3d}, scanned={len(sample):2d} -> tito_ok={tito_ok:2d}, strict_ok={strict_ok:2d}, empty_last={empty_last:2d}")
            for gs in good_samples[:2]:
                print(f"    sample: {gs}")


if __name__ == "__main__":
    survey_sp2()
    survey_harnesses()
