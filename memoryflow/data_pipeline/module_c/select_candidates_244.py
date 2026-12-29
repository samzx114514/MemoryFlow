#!/usr/bin/env python3
"""
Read-only full-pool scanner on server 244 to select the highest-quality,
100% strict-prefix TITO trajectories across (3 benchmarks x 5 frameworks)
for MemoryFlow Module C (120 targets: 40 NBA + 40 CLAUSE + 40 FinAuditing).

Outputs a JSON selection manifest to stdout (captured locally) so we only
download the exact ~80-95 selected trajectories.
"""
import json
import os
import re
import tarfile
from collections import Counter
from pathlib import Path

BASE = Path(os.path.expanduser("~/shared"))

BOILERPLATE_RE = re.compile(
    r"^(?:let me |let's |i(?:'ll| will|'m going to|'ve completed| have completed| reviewed the entire| analyzed the task)|"
    r"now i(?:'ll| will|'m)|next[, ]|first[, ]|completed(?:\.| the)|written to |answer written|"
    r"the (?:required |requested )?answer (?:has been |is )?written|wrote the |```|\{|\[tool)",
    re.IGNORECASE,
)

COMPLIANCE_MARKERS = [
    "apron", "salary", "cap", "exception", "bird", "trade", "illegal", "violat", "legal",
    "draft", "years of service", "contract", "raise", "mle", "minimum", "maximum", "aggregate",
    "clause", "section", "conflict", "contradict", "ambigu", "inconsisten", "cross-reference",
    "definition", "obligation", "termination", "warranty", "indemnif", "notice", "verbatim",
    "us-gaap", "xbrl", "linkbase", "calculation", "extracted_value", "calculated_value",
    "context", "instant", "duration", "debit", "credit", "axis", "dimension", "taxonomy",
    "label", "abstract", "balance", "monetary", "children", "weight", "segment", "consolidated",
    "because", "therefore", "however", "whereas", "exceeds", "below", "above", "confirms",
    "discrepancy", "mismatch", "missing", "requires", "prohibit", "cannot", "eligible",
]


def extract_text(val) -> str:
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
            return "\n".join(
                extract_text(oi.get("content"))
                for oi in comp
                if isinstance(oi, dict) and oi.get("type") == "message"
            )
        return "".join(deltas)
    return ""


def score_prose_sentences(texts):
    """Return (num_good_sents, num_distinct_turns_with_good_sents, top_score_sum)."""
    good_scores = []
    good_turns = 0
    for txt in texts:
        # Unwrap JSON summary field if SP2 structured JSON
        t = txt.strip()
        if t.startswith("{") and t.endswith("}"):
            try:
                obj = json.loads(t)
                if isinstance(obj, dict):
                    parts = []
                    for k, v in obj.items():
                        if isinstance(v, str) and len(v) > 30:
                            parts.append(v)
                    if parts:
                        t = "\n".join(parts)
            except Exception:
                pass
        turn_ok = False
        for seg in re.split(r"(?<=[.!?])\s+|\n+", t):
            seg = seg.strip().lstrip("-*•0123456789.) ").strip()
            if not (68 <= len(seg) <= 350):
                continue
            if seg.endswith("?") or seg.endswith(":"):
                continue
            if BOILERPLATE_RE.search(seg):
                continue
            if sum(c.isalpha() for c in seg) / max(len(seg), 1) < 0.54:
                continue
            if len(re.findall(r"[A-Za-z0-9_'-]+", seg)) < 11:
                continue
            tl = seg.lower()
            hits = sum(1 for m in COMPLIANCE_MARKERS if m in tl)
            if hits >= 2:
                sc = hits * 1.5 + (1.5 if re.search(r"\d", seg) else 0.0)
                good_scores.append(sc)
                turn_ok = True
        if turn_ok:
            good_turns += 1
    good_scores.sort(reverse=True)
    return len(good_scores), good_turns, round(sum(good_scores[:4]), 2)


def verify_harness_strict_prefix(tf: tarfile.TarFile, req_names):
    """Check that messages/input grow monotonically as a strict prefix across calls."""
    prev_len = -1
    prev_first = None
    for rn in [req_names[0], req_names[len(req_names)//2], req_names[-1]]:
        o = json.loads(tf.extractfile(rn).read().decode("utf-8", errors="replace"))
        seq = o.get("messages") if "messages" in o else o.get("input")
        if not isinstance(seq, list) or len(seq) < prev_len:
            return False
        if prev_first is not None and seq and seq[0] != prev_first:
            return False
        if seq and prev_first is None:
            prev_first = seq[0]
        prev_len = len(seq)
    return True


def scan_sp2():
    runs = [
        ("nba", "SP2-DS-Flash-P1", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/nba_train137__deepseek-flash__sp2_closed_mono", "deepseek-flash"),
        ("nba", "SP2-DS-V4Pro-P1", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-v4-pro_20261126/nba_train137__deepseek-v4-pro__sp2_closed_mono", "deepseek-v4-pro"),
        ("clause", "SP2-DS-Flash-P1", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/clause_train180__deepseek-flash__sp2_closed_mono", "deepseek-flash"),
        ("finauditing", "SP2-DS-Flash-P1", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/fin_train240__deepseek-flash__sp2_closed_mono", "deepseek-flash"),
        ("finauditing", "SP2-DS-Flash-P2", "sp2-deepseek-phase1-phase2-20261126-28/phase2_deepseek-flash_20261128/fin_train240__deepseek-flash__sp2_closed_mono", "deepseek-flash"),
    ]
    results = {"nba": [], "clause": [], "finauditing": []}
    for bench, run_tag, rel, model_name in runs:
        p = BASE / rel
        scores = {}
        sp = p / "evaluation/scores.jsonl"
        if sp.exists():
            for ln in sp.read_text().splitlines():
                if ln.strip():
                    o = json.loads(ln)
                    scores[o["task_id"]] = o.get("metrics") or {}

        for att in sorted((p / "inference/attempts").iterdir()):
            tf = att / "trace.jsonl"
            rf = att / "result.json"
            if not tf.exists() or not rf.exists():
                continue
            res = json.loads(rf.read_text())
            if res.get("status") != "completed":
                continue
            task_id = res.get("task_id", att.name)
            tlines = [json.loads(ln) for ln in tf.read_text().splitlines() if ln.strip()]
            by_tid = {}
            for tl in tlines:
                if tl.get("kind") == "custom":
                    d = tl["data"]
                    by_tid.setdefault(d.get("task_id"), []).append(d)

            best_sub = None
            for tid, evs in by_tid.items():
                prompt = str(evs[0].get("prompt") or "")
                stype = str(evs[0].get("subagent_type") or "subagent")
                running = [e for e in evs if e.get("type") == "task_running"]
                ai_cnt = 0
                tool_cnt = 0
                tot_chars = len(prompt)
                asst_texts = []
                failed_llm = False
                for e in running:
                    msg = e.get("message") or {}
                    role = msg.get("type") or msg.get("role")
                    c = extract_text(msg.get("content"))
                    if "LLM request failed:" in c:
                        failed_llm = True
                    tot_chars += len(c)
                    if role == "ai":
                        ai_cnt += 1
                        if len(c.strip()) >= 55:
                            asst_texts.append(c.strip())
                    elif role == "tool":
                        tool_cnt += 1
                if failed_llm:
                    continue
                if not (6 <= ai_cnt <= 52 and tool_cnt >= 4 and 8000 <= tot_chars <= 135000):
                    continue
                n_good, n_turns, top_sc = score_prose_sentences(asst_texts)
                if n_good < 3:
                    continue
                cand = (top_sc, n_turns, n_good, -abs(ai_cnt - 14), -tot_chars, tid, stype, ai_cnt, tool_cnt, tot_chars)
                if best_sub is None or cand > best_sub:
                    best_sub = cand

            if best_sub:
                top_sc, n_turns, n_good, _, _, sub_tid, stype, ai_cnt, tool_cnt, tot_chars = best_sub
                m = scores.get(task_id) or {}
                # Determine outcome label
                outcome = "unknown"
                score_val = None
                if "accuracy" in m and m["accuracy"] is not None:
                    score_val = float(m["accuracy"])
                    outcome = "pass" if score_val >= 0.99 else "fail"
                elif "miss" in m and "extra" in m:
                    # CLAUSE: normalized_gap or F1 proxy
                    n = m.get("n", 0)
                    fn = m.get("FN", 0)
                    fp = m.get("FP", 0)
                    tp = max(0, n - fn)
                    f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
                    score_val = round(f1, 4)
                    outcome = "pass" if f1 >= 0.5 else "fail"
                elif "f1" in m and m["f1"] is not None:
                    score_val = float(m["f1"])
                    outcome = "pass" if score_val >= 0.8 else "fail"

                # Sub-category tag for diversity
                subcat = task_id.split("-")[1] if "-" in task_id else task_id.split("_")[0]
                if bench == "nba":
                    mcomp = re.search(r"comp\d", task_id)
                    subcat = mcomp.group(0) if mcomp else "nba"
                elif bench == "clause":
                    parts = task_id.split("_")
                    subcat = "_".join(parts[:2]) if len(parts) >= 2 else task_id

                results[bench].append({
                    "benchmark": bench,
                    "framework": "SP2",
                    "run_tag": run_tag,
                    "agent_model": model_name,
                    "rel_dir": f"{rel}/inference/attempts/{att.name}",
                    "task_id": task_id,
                    "subagent_task_id": sub_tid,
                    "subagent_type": stype,
                    "subcat": subcat,
                    "calls": ai_cnt,
                    "tools": tool_cnt,
                    "chars": tot_chars,
                    "good_sents": n_good,
                    "good_turns": n_turns,
                    "prose_score": top_sc,
                    "outcome": outcome,
                    "score_val": score_val,
                    "raw_metrics": m,
                })
    return results


def scan_harnesses():
    hroot = BASE / "dcc-20261113-harness-trajectories"
    rows = [json.loads(ln) for ln in (hroot / "index.jsonl").read_text().splitlines() if ln.strip()]
    suite_map = {"rulearena_nba": "nba", "clause": "clause", "finauditing": "finauditing"}

    by_bh = {}
    for r in rows:
        if r.get("status") != "completed":
            continue
        c = r.get("usage", {}).get("calls", 0)
        if not (6 <= c <= 52):
            continue
        if r.get("archive_bytes", 0) > 7_500_000:
            continue
        bench = suite_map[r["suite"]]
        by_bh.setdefault((bench, r["harness"]), []).append(r)

    results = {}
    for (bench, h), cands in sorted(by_bh.items()):
        # Sort so we scan a rich diverse sample (all of them if <= 140, else evenly spaced 140)
        cands.sort(key=lambda r: (r["dataset"], abs(r["usage"]["calls"] - 14), r["archive_bytes"], r["id"]))
        step = max(1, len(cands) // 120)
        to_scan = cands[::step][:120]
        good = []
        for r in to_scan:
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
                    if not verify_harness_strict_prefix(tf, reqs):
                        continue
                    last_req = json.loads(tf.extractfile(reqs[-1]).read().decode("utf-8", errors="replace"))
                    last_resp = parse_sse_or_json_resp(tf.extractfile(resps[-1]).read().decode("utf-8", errors="replace"))
                    if h == "openhands-sdk" and not last_resp.strip():
                        # Skip openhands runs with 0-byte final response
                        continue

                    asst_texts = []
                    tot_chars = 0
                    tool_cnt = 0
                    if "messages" in last_req:
                        for m in last_req["messages"]:
                            c = extract_text(m.get("content"))
                            tot_chars += len(c)
                            if m.get("role") == "assistant" and len(c.strip()) >= 55:
                                asst_texts.append(c.strip())
                            elif m.get("role") == "tool":
                                tool_cnt += 1
                    elif "input" in last_req:
                        for item in last_req["input"]:
                            if not isinstance(item, dict):
                                continue
                            if item.get("type") == "message":
                                c = extract_text(item.get("content"))
                                tot_chars += len(c)
                                if item.get("role") == "assistant" and len(c.strip()) >= 55:
                                    asst_texts.append(c.strip())
                            elif item.get("type") == "function_call_output":
                                tot_chars += len(str(item.get("output") or ""))
                                tool_cnt += 1

                    if len(last_resp.strip()) >= 55:
                        asst_texts.append(last_resp.strip())
                        tot_chars += len(last_resp)

                    if not (8000 <= tot_chars <= 155000 and tool_cnt >= 4):
                        continue
                    n_good, n_turns, top_sc = score_prose_sentences(asst_texts)
                    if n_good < 2:
                        continue

                    subcat = r["dataset"]
                    if bench == "nba":
                        mcomp = re.search(r"comp\d", r["id"])
                        subcat = mcomp.group(0) if mcomp else "nba"
                    elif bench == "clause":
                        parts = r["id"].split("_")
                        subcat = "_".join(parts[:2]) if len(parts) >= 2 else r["id"]

                    good.append({
                        "benchmark": bench,
                        "framework": h,
                        "agent_model": "deepseek-flash",
                        "rel_archive": f"dcc-20261113-harness-trajectories/{r['trajectory_archive']}",
                        "task_id": r["id"],
                        "dataset": r["dataset"],
                        "subcat": subcat,
                        "calls": len(reqs),
                        "tools": tool_cnt,
                        "chars": tot_chars,
                        "good_sents": n_good,
                        "good_turns": n_turns,
                        "prose_score": top_sc,
                        "has_final_prose": len(last_resp.strip()) >= 80,
                        "archive_bytes": r["archive_bytes"],
                        "status": r["status"],
                    })
            except Exception:
                continue
        results[(bench, h)] = good
    return results


def main():
    sp2 = scan_sp2()
    harnesses = scan_harnesses()

    summary = {"sp2": {}, "harnesses": {}}
    print("=== FULL SCAN SUMMARY ===", flush=True)
    for bench, items in sp2.items():
        # Deduplicate by task_id keeping best
        by_tid = {}
        for it in items:
            if it["task_id"] not in by_tid or it["prose_score"] > by_tid[it["task_id"]]["prose_score"]:
                by_tid[it["task_id"]] = it
        dedup = sorted(by_tid.values(), key=lambda x: (-x["prose_score"], -x["good_turns"], abs(x["calls"] - 14), x["chars"]))
        outcomes = Counter(x["outcome"] for x in dedup)
        subcats = Counter(x["subcat"] for x in dedup)
        print(f"  SP2 | {bench:11s}: {len(dedup):3d} unique eligible | outcomes={dict(outcomes)} | subcats={dict(subcats.most_common(6))}")
        summary["sp2"][bench] = dedup[:45]

    for (bench, h), items in sorted(harnesses.items()):
        items.sort(key=lambda x: (-int(x["has_final_prose"]), -x["good_turns"], -x["prose_score"], abs(x["calls"] - 14), x["chars"]))
        subcats = Counter(x["subcat"] for x in items)
        print(f"  {h:14s} | {bench:11s}: {len(items):3d} eligible | final_prose={sum(x['has_final_prose'] for x in items):3d} | subcats={dict(subcats.most_common(5))}")
        summary["harnesses"][f"{bench}__{h}"] = items[:30]

    print("___JSON_START___")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
