#!/usr/bin/env python3
"""
Build MemoryFlow Module B (100% Real Organic Failure Trajectories, 100% Non-Search)
into the exact `memoryflow.module_a.v1` schema.

Plan A Composition (~97 trajectories, ~116-118 targets):
  - B1a: TraceElephant SWE-Agent   (20 trajs -> ~25-26 targets)
  - B1b: TrajErrBench swebenchpro  (20 trajs -> ~25-26 targets)
  - B2:  TrajErrBench tau2bench    (35 trajs -> ~40 targets)
  - B3:  TheAgentCompany Cowork    (22 trajs -> ~26 targets)

Outputs:
  - module_b_pipeline/module_b_targets.json                        (BLIND master input)
  - module_b_pipeline/scoring_only/module_b_attribution_meta.json  (STRICTLY ISOLATED)
"""
from __future__ import annotations

import gzip
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PIPELINE_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_b_pipeline")
RAW_DIR = PIPELINE_DIR / "raw_data"
SCORING_DIR = PIPELINE_DIR / "scoring_only"
SCORING_DIR.mkdir(parents=True, exist_ok=True)

TE_ZIP = Path(r"F:\CodexProject\MemoryFlow-research\outputs\MemoryFlow_备用实验_20261119\data\traceelephant_data\source.zip")
TEB_ZIP = RAW_DIR / "TrajDebug-main.zip"
TAC_DIR = RAW_DIR / "theagentcompany"
TAC_RUN = "20250510_OpenHands-0.28.1-sonnet-20250219"

# Target trajectory & target quotas (Plan A)
QUOTA_B1A = (20, 26)  # (trajs, target_cap)
QUOTA_B1B = (20, 26)
QUOTA_B2 = (35, 40)
QUOTA_B3 = (22, 26)


# ---------------------------------------------------------------------------
# Text Extraction & Sentence/Unit Segmentation
# ---------------------------------------------------------------------------

ABBREV_RE = re.compile(
    r"(?<!\w)(?:e\.g|i\.e|vs|etc|Dr|Mr|Mrs|Ms|Prof|Inc|Ltd|Co|Jr|Sr|St|No|Fig|Eq|Ref|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.$",
    re.IGNORECASE,
)


def extract_text_content(val: Any) -> str:
    """Safely extract string content from OpenAI/Anthropic str or list-of-blocks message content."""
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        parts = []
        for item in val:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("text") or item.get("content") or ""
                if isinstance(t, str) and t.strip():
                    parts.append(t)
        return "\n".join(parts).strip()
    return str(val).strip()


def split_prose_sentences(text: str, max_unit_chars: int = 550) -> List[str]:
    """Split natural language prose into clean atomic sentences without breaking code/decimals/abbrevs."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    units: List[str] = []
    in_code = False
    code_buf: List[str] = []
    para_lines: List[str] = []

    def flush_para():
        nonlocal para_lines
        if not para_lines:
            return
        para = " ".join(x.strip() for x in para_lines if x.strip())
        para_lines = []
        if not para:
            return
        raw_sents: List[str] = []
        buf = []
        i = 0
        n = len(para)
        in_bt = False
        while i < n:
            ch = para[i]
            if ch == "`":
                in_bt = not in_bt
            buf.append(ch)
            if (not in_bt) and ch in ".!?" and i + 1 < n and para[i + 1] == " ":
                cand = "".join(buf).strip()
                nxt = para[i + 2] if i + 2 < n else ""
                is_list_num = bool(re.match(r"^\d+\.$", cand))
                is_abbrev = bool(ABBREV_RE.search(cand))
                is_file_ext = bool(re.search(r"[A-Za-z0-9_/\\]\.[A-Za-z0-9_]+$", cand))
                if (not is_list_num) and (not is_abbrev) and (not is_file_ext) and (nxt.isupper() or nxt in '"`\'([-'):
                    raw_sents.append(cand)
                    buf = []
                    i += 2
                    continue
            i += 1
        rem = "".join(buf).strip()
        if rem:
            raw_sents.append(rem)

        for s in raw_sents:
            s = s.strip()
            if not s:
                continue
            if len(s) <= max_unit_chars:
                units.append(s)
            else:
                start = 0
                while start < len(s):
                    end = min(len(s), start + max_unit_chars)
                    if end < len(s):
                        cut = s.rfind(" ", start + 200, end)
                        if cut > start:
                            end = cut
                    part = s[start:end].strip()
                    if part:
                        units.append(part)
                    start = end

    def flush_code():
        nonlocal code_buf
        if not code_buf:
            return
        block = "\n".join(code_buf).strip()
        code_buf = []
        if not block:
            return
        cur: List[str] = []
        cur_len = 0
        for ln in block.splitlines():
            if cur and cur_len + len(ln) + 1 > max_unit_chars:
                units.append("\n".join(cur))
                cur = []
                cur_len = 0
            cur.append(ln)
            cur_len += len(ln) + 1
        if cur:
            units.append("\n".join(cur))

    for ln in text.splitlines():
        st = ln.strip()
        if st.startswith("```"):
            if in_code:
                code_buf.append(ln)
                flush_code()
                in_code = False
            else:
                flush_para()
                in_code = True
                code_buf.append(ln)
            continue
        if in_code:
            code_buf.append(ln)
            continue
        if not st:
            flush_para()
            continue
        if re.match(r"^(?:#{1,6}\s+|[-*•]\s+|\d+[\.)]\s+)", st):
            flush_para()
            para_lines.append(st)
            flush_para()
        else:
            para_lines.append(st)

    flush_para()
    flush_code()
    return [u for u in units if u.strip()]


def split_tool_output(
    text: str,
    prefix: str = "",
    max_total_chars: Optional[int] = None,
    chunk_chars: int = 580,
) -> List[str]:
    """Split tool return text into compact leaf units while preserving exact values."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    if max_total_chars and len(text) > max_total_chars:
        head_n = int(max_total_chars * 0.58)
        tail_n = int(max_total_chars * 0.38)
        omitted = len(text) - head_n - tail_n
        text = text[:head_n].rstrip() + f"\n[... {omitted} chars omitted ...]\n" + text[-tail_n:].lstrip()

    if (text.startswith("{") and text.endswith("}")) or (text.startswith("[") and text.endswith("]")):
        if len(text) <= 680:
            return [f"{prefix}{text}" if prefix else text]
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                units = []
                cur, cur_len = [], 0
                for k, v in obj.items():
                    seg = f"{k}: {json.dumps(v, ensure_ascii=False)}"
                    if len(seg) > chunk_chars:
                        if cur:
                            units.append("; ".join(cur))
                            cur, cur_len = [], 0
                        for off in range(0, len(seg), chunk_chars):
                            units.append(seg[off:off + chunk_chars])
                    else:
                        if cur and cur_len + len(seg) + 2 > chunk_chars:
                            units.append("; ".join(cur))
                            cur, cur_len = [], 0
                        cur.append(seg)
                        cur_len += len(seg) + 2
                if cur:
                    units.append("; ".join(cur))
                if prefix and units:
                    units[0] = f"{prefix}{units[0]}"
                return units
            elif isinstance(obj, list):
                units = []
                cur, cur_len = [], 0
                for item in obj:
                    seg = json.dumps(item, ensure_ascii=False)
                    if len(seg) > chunk_chars:
                        if cur:
                            units.append(" | ".join(cur))
                            cur, cur_len = [], 0
                        for off in range(0, len(seg), chunk_chars):
                            units.append(seg[off:off + chunk_chars])
                    else:
                        if cur and cur_len + len(seg) + 3 > chunk_chars:
                            units.append(" | ".join(cur))
                            cur, cur_len = [], 0
                        cur.append(seg)
                        cur_len += len(seg) + 3
                if cur:
                    units.append(" | ".join(cur))
                if prefix and units:
                    units[0] = f"{prefix}{units[0]}"
                return units
        except Exception:
            pass

    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []

    if len(lines) <= 4 and max(len(l) for l in lines) > 220 and "\t" not in text:
        units = split_prose_sentences(text, max_unit_chars=chunk_chars)
        if prefix and units:
            units[0] = f"{prefix}{units[0]}"
        return units

    units = []
    cur, cur_len = [], 0
    for ln in lines:
        if len(ln) > chunk_chars:
            if cur:
                units.append("\n".join(cur))
                cur, cur_len = [], 0
            for off in range(0, len(ln), chunk_chars):
                units.append(ln[off:off + chunk_chars])
            continue
        if cur and cur_len + len(ln) + 1 > chunk_chars:
            units.append("\n".join(cur))
            cur, cur_len = [], 0
        cur.append(ln)
        cur_len += len(ln) + 1
    if cur:
        units.append("\n".join(cur))
    if prefix and units:
        units[0] = f"{prefix}{units[0]}"
    return units


def split_assistant_text(raw_text: str) -> List[str]:
    text = (raw_text or "").replace("\r\n", "\n").strip()
    if not text:
        return []
    m = re.search(r"(?:\n|^)\s*(?:Tool calls:|\[tool_calls\]|<tool_call>)", text)
    if m:
        prose_part = text[:m.start()].strip()
        tool_part = text[m.start():].strip()
        units = split_prose_sentences(prose_part) if prose_part else []
        if tool_part:
            tc = re.sub(r"\s+", " ", tool_part)
            if len(tc) > 380:
                tc = tc[:377] + "..."
            units.append(tc)
        return units
    return split_prose_sentences(text)


# ---------------------------------------------------------------------------
# High-Precision Target Sentence Quality Scoring
# ---------------------------------------------------------------------------

BOILERPLATE_START_RE = re.compile(
    r"^(?:let me |let's |(?:(?:now|next|then|first|second|third|finally),?\s*)?(?:i|we)(?:'ll| will|'m going to| are going to| should| need to)\b|"
    r"sure[,! ]|of course|certainly|i understand|thank you|thanks|please |could you |can you |"
    r"would you |hi[!,. ]|hello[!,. ]|great[!,. ]|good[!,. ]|perfect[!,. ]|awesome[!,. ]|"
    r"sorry|i apologize|i'm sorry|my apologies|okay[,! ]|ok[,! ]|alright|"
    r"##\s*phase|tool calls:|\[tool_calls\]|<tool_call>|```|"
    r"[-*•]\s*\*\*[^*]+\*\*:\s*(?:check|verify|ensure|make sure|test|try|run|confirm)\b|"
    r"(?:check if|verify that|ensure that|make sure|try to|test if)\b)",
    re.IGNORECASE,
)

META_PHRASE_RE = re.compile(
    r"(?:\blet's (?:try|check|see|run|create|test|look|verify|make|write|inspect|examine|proceed)\b|"
    r"\blet me (?:try|check|see|run|create|test|look|verify|write|inspect|examine|proceed)\b|"
    r"\bplease confirm\b|\bwould you like me to\b|\bcan you please\b|\bcould you confirm\b|"
    r"\bi will now\b|\bi'll now\b|\bnext, i will\b|\bi need to check\b|\bwe should check\b)",
    re.IGNORECASE,
)

CODE_NOISE_RE = re.compile(
    r"(?:```|diff --git|@@ -\d+|def [a-zA-Z0-9_]+\(|class [a-zA-Z0-9_]+\(|"
    r"^\s*import |^\s*from [a-zA-Z0-9_.]+ import|\{\"command\"|execute_bash\(|"
    r"str_replace_editor\(|\[tool_calls\]|Tool calls:|<tool_call>|"
    r"^\s*\d+\s*[\t|])",
    re.IGNORECASE,
)

GENERIC_FILLER_RE = re.compile(
    r"^(?:i(?:'ve| have) (?:successfully )?completed (?:the|all the required) tasks?\.?|"
    r"the script (?:ran|executed) successfully(?: without any errors)?\.?|"
    r"the changes have been submitted(?: successfully)?\.?|"
    r"the repository is now ready for submission\.?|"
    r"is there anything else i can help you with\??)$",
    re.IGNORECASE,
)

REASONING_MARKERS = [
    "because", "since", "therefore", "thus", "hence", "consequently",
    "confirms", "confirming", "confirm", "indicates", "indicating", "shows", "showing",
    "means", "according to", "based on", "per the", "under the", "policy",
    "eligible", "ineligible", "qualify", "qualifies", "requires", "required",
    "cannot", "can't", "unable to", "not allowed", "only", "maximum", "minimum",
    "refund", "compensation", "certificate", "voucher", "cancel", "modify", "exchange",
    "return", "total", "variance", "discrepancy", "mismatch", "missing", "error",
    "bug", "issue", "cause", "caused", "root cause", "fails", "failed", "failing",
    "returns", "returned", "expected", "instead of", "however", "although", "whereas",
    "handled", "properly", "correctly", "incorrectly", "without", "override", "overwritten",
    "calculated", "found that", "identified", "determined",
]


def score_target_candidate(text: str, domain: str) -> float:
    t = text.strip()
    if len(t) < 60 or len(t) > 380:
        return -10.0
    if "\n" in t:
        return -10.0
    if t.endswith("?") or t.endswith(":"):
        return -10.0
    if BOILERPLATE_START_RE.search(t):
        return -10.0
    if META_PHRASE_RE.search(t):
        return -10.0
    if CODE_NOISE_RE.search(t):
        return -10.0
    if GENERIC_FILLER_RE.match(t):
        return -10.0

    alpha_cnt = sum(c.isalpha() for c in t)
    if alpha_cnt / max(len(t), 1) < 0.54:
        return -10.0

    words = re.findall(r"[A-Za-z0-9_'-]+", t)
    if len(words) < 11:
        return -10.0

    # Reject bare imperative bullets ("- Check ...", "1. Check ...", "2. Verify ...")
    if re.match(r"^(?:[-*•]|\d+[\.)])\s*(?:\*\*[^*]+\*\*:\s*)?(?:check|verify|ensure|confirm|test|try|run|open|click|navigate|download|upload|create|delete|remove|edit|modify)\b", t, re.IGNORECASE):
        return -10.0

    # Reject pure command narration without factual finding
    if re.match(r"^(?:\d+\.\s*)?(?:i |we )?(?:navigated|clicked|opened|ran|executed|cloned|checked|viewed|read|created a script|removed the reproduction)", t, re.IGNORECASE):
        if not any(m in t.lower() for m in ("because", "found", "confirm", "indicat", "shows", "which", "resulting", "error", "failed", "discrepancy", "total", "variance", "calculated")):
            return -6.0

    score = 1.0
    tl = t.lower()
    marker_hits = sum(1 for m in REASONING_MARKERS if m in tl)
    score += min(marker_hits, 4) * 1.7

    if re.search(r"`[^`]{2,40}`", t):
        score += 2.2
    if re.search(r"(?:\$\d+|\d+%|\b\d{4}-\d{2}-\d{2}\b|\b\d+(?:\.\d+)?\s*(?:days|hours|dollars|items|files|employees|flights|bags|points|tests|rows|records|candidates))", t, re.IGNORECASE):
        score += 2.5
    if re.search(r"\b[A-Z]{2,}[0-9]{2,}\b|\b#[A-Z0-9]{5,}\b|\b[A-Z0-9]{6}\b", t):
        score += 2.0
    if re.search(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b", t):
        score += 1.0
    if re.search(r"\d", t):
        score += 0.8

    if 85 <= len(t) <= 250:
        score += 1.4
    elif len(t) > 310:
        score -= 0.8

    return score


def select_targets_for_trajectory(
    traj_id: str,
    calls: List[Dict[str, Any]],
    domain: str,
    anchor_call_idx: Optional[int] = None,
    max_targets: int = 2,
) -> List[Dict[str, Any]]:
    n_calls = len(calls)
    if n_calls < 2:
        return []

    unit_role_map: Dict[str, str] = {}
    for c in calls:
        for u in c["new_context_units"]:
            unit_role_map[u["unit_id"]] = u["role"]
        for u in c["output_units"]:
            unit_role_map[u["unit_id"]] = u["role"]

    candidates: List[Tuple[float, int, str, str, str]] = []
    for idx, c in enumerate(calls):
        if idx < 1:
            continue
        vis_leaves = sum(1 for uid in c["visible_unit_ids"] if unit_role_map.get(uid) in ("tool", "user"))
        if vis_leaves < 2:
            continue
        cid = c["call_id"]
        is_last = (idx == n_calls - 1)
        for u in c["output_units"]:
            if u["role"] != "assistant":
                continue
            base_sc = score_target_candidate(u["text"], domain)
            if base_sc <= 2.0:
                continue
            sc = base_sc
            if anchor_call_idx is not None:
                dist = abs(idx - anchor_call_idx)
                if dist == 0:
                    sc += 3.5
                elif dist <= 2:
                    sc += 2.0
                elif dist <= 4:
                    sc += 0.8
            if is_last or idx >= n_calls - 2:
                sc += 1.6
            elif idx >= int(n_calls * 0.45):
                sc += 0.7
            if vis_leaves >= 8:
                sc += 0.5
            candidates.append((sc, idx, cid, u["unit_id"], u["text"]))

    if not candidates:
        return []

    candidates.sort(key=lambda x: (-x[0], -x[1], x[3]))
    picked: List[Tuple[float, int, str, str, str]] = [candidates[0]]

    if max_targets >= 2:
        c0_idx = picked[0][1]
        c0_words = set(re.findall(r"[a-z0-9_]{4,}", picked[0][4].lower()))
        # Strictly require a DIFFERENT call (>= 2 calls apart) for target #2 to avoid duplicate claims!
        for cand in candidates[1:]:
            if cand[0] < 4.0:
                continue
            if abs(cand[1] - c0_idx) >= 2:
                w = set(re.findall(r"[a-z0-9_]{4,}", cand[4].lower()))
                overlap = len(c0_words & w) / max(len(c0_words | w), 1)
                if overlap < 0.40:
                    picked.append(cand)
                    break

    picked.sort(key=lambda x: (x[1], x[3]))

    targets: List[Dict[str, Any]] = []
    for ti, (_, idx, cid, uid, txt) in enumerate(picked, 1):
        is_final = (idx == n_calls - 1) or (
            idx >= n_calls - 2 and calls[idx]["output_units"][0]["source_type"] == "final_assistant"
        )
        targets.append({
            "target_id": f"{traj_id}::t{ti:02d}",
            "call_id": cid,
            "unit_id": uid,
            "text": txt,
            "target_role": "final_response" if is_final else "intermediate_summary",
        })
    return targets


# ---------------------------------------------------------------------------
# Unified Call Builder from Message Stream
# ---------------------------------------------------------------------------

def build_calls_from_messages(
    messages: List[Dict[str, Any]],
    max_tool_chars: Optional[int] = None,
    chunk_chars: int = 580,
) -> Tuple[List[Dict[str, Any]], Dict[int, int]]:
    calls: List[Dict[str, Any]] = []
    step_to_call: Dict[int, int] = {}

    pending_inputs: List[Dict[str, Any]] = []
    visible_so_far: List[str] = []
    call_num = 0

    for mi, m in enumerate(messages):
        role = str(m.get("role") or "").lower()
        content = extract_text_content(m.get("content"))
        raw_step = m.get("step", mi)
        tool_name = m.get("tool_name") or m.get("name")

        if role in ("system", "user", "tool"):
            pending_inputs.append({
                "role": role,
                "content": content,
                "raw_step": raw_step,
                "tool_name": tool_name,
            })
        elif role == "assistant":
            call_num += 1
            cid = f"call_{call_num:02d}"
            ck = f"c{call_num:02d}"

            new_ctx: List[Dict[str, Any]] = []
            sys_idx = 0
            user_idx = 0
            tool_idx = 0

            for inp in pending_inputs:
                ir = inp["role"]
                ic = inp["content"]
                if not ic:
                    continue
                if ir == "system":
                    segs = split_prose_sentences(ic, max_unit_chars=chunk_chars)
                    for seg in segs:
                        sys_idx += 1
                        uid = f"u00.sys.s{sys_idx:02d}" if call_num == 1 else f"{ck}.sys.s{sys_idx:02d}"
                        new_ctx.append({
                            "unit_id": uid,
                            "source_type": "user_query",
                            "role": "user",
                            "origin_role": "system",
                            "raw_event_index": inp["raw_step"],
                            "text": f"[System Policy] {seg}" if not seg.startswith("[System") else seg,
                        })
                elif ir == "user":
                    segs = split_prose_sentences(ic, max_unit_chars=chunk_chars)
                    for seg in segs:
                        user_idx += 1
                        uid = f"u00.user.s{user_idx:02d}" if call_num == 1 else f"{ck}.user.s{user_idx:02d}"
                        new_ctx.append({
                            "unit_id": uid,
                            "source_type": "user_query",
                            "role": "user",
                            "raw_event_index": inp["raw_step"],
                            "text": seg,
                        })
                elif ir == "tool":
                    tname = inp["tool_name"]
                    tprefix = f"[{tname}] " if (tname and tname not in ("tool", "unknown")) else ""
                    segs = split_tool_output(ic, prefix=tprefix, max_total_chars=max_tool_chars, chunk_chars=chunk_chars)
                    for seg in segs:
                        tool_idx += 1
                        uid = f"{ck}.tool.s{tool_idx:02d}"
                        new_ctx.append({
                            "unit_id": uid,
                            "source_type": "tool_return",
                            "role": "tool",
                            "tool_name": tname if tname != "tool" else None,
                            "raw_event_index": inp["raw_step"],
                            "text": seg,
                        })

            pending_inputs = []
            for u in new_ctx:
                visible_so_far.append(u["unit_id"])

            out_segs = split_assistant_text(content)
            if not out_segs:
                out_segs = ["[No text content; tool call invoked]"]
            out_units: List[Dict[str, Any]] = []
            for oi, seg in enumerate(out_segs, 1):
                out_units.append({
                    "unit_id": f"{ck}.asst.s{oi:02d}",
                    "source_type": "intermediate_assistant",
                    "role": "assistant",
                    "raw_event_index": raw_step,
                    "text": seg,
                })

            calls.append({
                "call_id": cid,
                "step_index": call_num,
                "visible_unit_ids": list(visible_so_far),
                "new_context_units": new_ctx,
                "output_units": out_units,
            })
            step_to_call[int(raw_step)] = call_num - 1

            for u in out_units:
                visible_so_far.append(u["unit_id"])

    if calls:
        for u in calls[-1]["output_units"]:
            u["source_type"] = "final_assistant"

    return calls, step_to_call


def trim_targets_to_cap(trajs: List[Dict[str, Any]], meta_list: List[Dict[str, Any]], target_cap: int) -> None:
    """Keep at least 1 target per trajectory; drop lower-priority 2nd targets cleanly until <= target_cap."""
    cur_total = sum(len(tr["targets"]) for tr in trajs)
    # Trim from the back (or alternating) for trajs with 2 targets
    idx = len(trajs) - 1
    while cur_total > target_cap and idx >= 0:
        if len(trajs[idx]["targets"]) > 1:
            # Keep the higher-index (later/final) target if both good, or t01
            trajs[idx]["targets"] = [trajs[idx]["targets"][-1]]
            trajs[idx]["targets"][0]["target_id"] = f"{trajs[idx]['trajectory_id']}::t01"
            meta_list[idx]["target_ids"] = [trajs[idx]["targets"][0]["target_id"]]
            cur_total -= 1
        idx -= 1


# ---------------------------------------------------------------------------
# Source 1: B1a · TraceElephant SWE-Agent
# ---------------------------------------------------------------------------

def load_b1a_traceelephant() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    traj_quota, target_cap = QUOTA_B1A
    print(f"\n--- Building B1a: TraceElephant SWE-Agent (quota={traj_quota} trajs, cap={target_cap} targets) ---")
    trajs_out: List[Dict[str, Any]] = []
    meta_out: List[Dict[str, Any]] = []

    with zipfile.ZipFile(TE_ZIP) as zf:
        meta_files = sorted(
            n for n in zf.namelist()
            if n.startswith("data/swe-agent-runs-swe-bench/") and n.endswith("/trace_metadata.json")
        )
        scored_cands = []
        for mf in meta_files:
            tdir = mf.rsplit("/", 1)[0]
            task_id = tdir.split("/")[-1]
            meta = json.loads(zf.read(mf).decode("utf-8"))
            sr = json.loads(zf.read(f"{tdir}/step_records.json").decode("utf-8"))
            n_steps = len(sr)
            if not (10 <= n_steps <= 65):
                continue

            last_msgs = sr[-1].get("input", {}).get("messages", [])
            last_out_msg = sr[-1].get("output", {}).get("choices", [{}])[0].get("message", {}) or {}

            messages: List[Dict[str, Any]] = []
            asst_prose_cnt = 0
            step_counter = 0
            asst_step_num = 0
            for m in last_msgs:
                role = m.get("role", "")
                content = extract_text_content(m.get("content"))
                tcs = m.get("tool_calls") or []
                if role == "assistant":
                    asst_step_num += 1
                    if len(content) >= 55:
                        asst_prose_cnt += 1
                    tc_str = ""
                    if tcs:
                        parts = [
                            f"{tc.get('function', {}).get('name', 'tool')}({tc.get('function', {}).get('arguments', '')})"
                            for tc in tcs
                        ]
                        tc_str = "[tool_calls] " + "; ".join(parts)
                    messages.append({"step": asst_step_num, "role": "assistant", "content": (content + ("\n" + tc_str if tc_str else "")).strip()})
                else:
                    step_counter += 1
                    messages.append({"step": step_counter, "role": role, "content": content, "tool_name": m.get("name")})

            final_c = extract_text_content(last_out_msg.get("content"))
            final_tcs = last_out_msg.get("tool_calls") or []
            if len(final_c) >= 55:
                asst_prose_cnt += 1
            tc_str = ""
            if final_tcs:
                parts = [f"{tc.get('function', {}).get('name', 'tool')}({tc.get('function', {}).get('arguments', '')})" for tc in final_tcs]
                tc_str = "[tool_calls] " + "; ".join(parts)
            messages.append({"step": asst_step_num + 1, "role": "assistant", "content": (final_c + ("\n" + tc_str if tc_str else "")).strip()})

            if asst_prose_cnt == 0:
                continue

            total_chars = sum(len(m["content"]) for m in messages)
            scored_cands.append((asst_prose_cnt, n_steps, total_chars, task_id, meta, messages))

        scored_cands.sort(key=lambda x: (-min(x[0], 5), abs(x[1] - 24), x[2]))
        print(f"  Eligible prose-bearing TraceElephant SWE-Agent trajectories: {len(scored_cands)}")

        for asst_prose_cnt, n_steps, total_chars, task_id, meta, messages in scored_cands:
            if len(trajs_out) >= traj_quota:
                break
            max_tc = 4200 if total_chars > 85000 else None
            calls, _ = build_calls_from_messages(messages, max_tool_chars=max_tc, chunk_chars=600)
            traj_id = f"modb::traceelephant_swe::{task_id}"

            anchor_idx = None
            try:
                anchor_idx = int(meta.get("mistake_step")) - 1
            except Exception:
                pass

            targets = select_targets_for_trajectory(
                traj_id, calls, domain="code_swe", anchor_call_idx=anchor_idx, max_targets=2
            )
            if not targets:
                continue

            query = (meta.get("task_instruction") or "").strip()
            if len(query) > 1200:
                query = query[:1200] + "..."

            trajs_out.append({
                "trajectory_id": traj_id,
                "source_domain": "code_swe",
                "sub_dataset": "traceelephant_swe_agent",
                "query": query,
                "visibility_rule": "strict_prefix_tito",
                "execution_env": {
                    "framework": "SWE-Agent",
                    "agent_model": "gpt-4o",
                    "tools": ["bash", "str_replace_editor"],
                    "visibility_mode": "native_api_request_prefix",
                },
                "calls": calls,
                "targets": targets,
            })
            meta_out.append({
                "trajectory_id": traj_id,
                "sub_domain": "B1a_code_swe_traceelephant",
                "source_dataset": "TraceElephant/swe-agent-runs-swe-bench",
                "original_task_id": task_id,
                "mistake_agent": meta.get("mistake_agent"),
                "mistake_step": meta.get("mistake_step"),
                "mistake_reason": meta.get("mistake_reason"),
                "tests_status": meta.get("tests_status"),
                "num_calls": len(calls),
                "target_ids": [t["target_id"] for t in targets],
            })

    trim_targets_to_cap(trajs_out, meta_out, target_cap)
    print(f"  Selected B1a: {len(trajs_out)} trajectories, {sum(len(t['targets']) for t in trajs_out)} targets")
    return trajs_out, meta_out


# ---------------------------------------------------------------------------
# Source 2: B1b · TrajErrBench swebenchpro & B2 · TrajErrBench tau2bench
# ---------------------------------------------------------------------------

PRIORITY_ERR_TYPES_B1B = {
    "reason.WrongChoice": 0,
    "reason.MissingAssumptionCheck": 1,
    "reason.InvalidInference": 1,
    "plan.BadDecomposition": 2,
    "verify.WrongVerification": 3,
    "verify.NoVerification": 4,
    "act.WrongActionSequence": 5,
}

PRIORITY_ERR_TYPES_B2 = {
    "reason.InvalidInference": 0,
    "reason.WrongChoice": 0,
    "reason.MissingAssumptionCheck": 1,
    "obs.MisreadOutput": 1,
    "obs.IgnoreOutput": 1,
    "plan.WrongOrder": 2,
    "plan.BadDecomposition": 2,
    "obs.GroundingFail": 3,
    "act.WrongActionSequence": 4,
}


def load_trajerrbench_subset(sub: str, traj_quota: int, target_cap: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    print(f"\n--- Building TrajErrBench/{sub} (quota={traj_quota} trajs, cap={target_cap} targets) ---")
    trajs_out: List[Dict[str, Any]] = []
    meta_out: List[Dict[str, Any]] = []

    with zipfile.ZipFile(TEB_ZIP) as zf:
        files = sorted(
            n for n in zf.namelist()
            if f"data/trajerrbench/en/{sub}/" in n and n.endswith(".json")
        )
        cands = []
        for f in files:
            d = json.loads(zf.read(f).decode("utf-8"))
            meta = d.get("metadata", {}) or {}
            ann = meta.get("annotation", {}) or {}
            msgs = d.get("messages", []) or []
            n_asst = sum(1 for m in msgs if m.get("role") == "assistant")
            tot_chars = sum(len(str(m.get("content") or "")) for m in msgs)
            etype = str(ann.get("critical_error_type") or "")

            if sub == "swebenchpro":
                if not (10 <= n_asst <= 70):
                    continue
                if tot_chars > 360000:
                    continue
                if etype in ("", "None"):
                    continue
                prio = PRIORITY_ERR_TYPES_B1B.get(etype, 9)
                cands.append((prio, tot_chars, n_asst, f, d))
            else:
                if not (10 <= n_asst <= 50):
                    continue
                if tot_chars > 95000:
                    continue
                if etype in ("", "None"):
                    continue
                prio = PRIORITY_ERR_TYPES_B2.get(etype, 9)
                domain_tag = f.split("/")[-1].split("_")[0]
                cands.append((prio, domain_tag, abs(n_asst - 18), tot_chars, f, d))

        if sub == "swebenchpro":
            cands.sort(key=lambda x: (x[0], x[1]))
            ordered = [(x[3], x[4]) for x in cands]
        else:
            by_dom: Dict[str, List[Any]] = {}
            for x in cands:
                by_dom.setdefault(x[1], []).append(x)
            for k in by_dom:
                by_dom[k].sort(key=lambda x: (x[0], x[2], x[3]))
            ordered = []
            dom_keys = sorted(by_dom.keys())
            ptrs = {k: 0 for k in dom_keys}
            while len(ordered) < len(cands):
                progressed = False
                for k in dom_keys:
                    if ptrs[k] < len(by_dom[k]):
                        item = by_dom[k][ptrs[k]]
                        ordered.append((item[4], item[5]))
                        ptrs[k] += 1
                        progressed = True
                if not progressed:
                    break

        print(f"  Eligible {sub} candidates: {len(ordered)}")
        instance_counts: Counter = Counter()

        # Pass 1: unique instances first; Pass 2: allow up to 2 models on same instance if needed to hit quota
        for max_per_inst in (1, 2):
            for f, d in ordered:
                if len(trajs_out) >= traj_quota:
                    break
                meta = d.get("metadata", {}) or {}
                ann = meta.get("annotation", {}) or {}
                msgs = d.get("messages", []) or []
                tot_chars = sum(len(str(m.get("content") or "")) for m in msgs)
                raw_tid = str(meta.get("task_id") or Path(f).stem)

                if sub == "swebenchpro":
                    m_inst = re.search(r"instance_([a-zA-Z0-9._-]+)", raw_tid)
                    inst_key = m_inst.group(1)[:42] if m_inst else raw_tid[:42]
                    if instance_counts[inst_key] >= max_per_inst:
                        continue
                    short_id = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_tid)
                    if len(short_id) > 64:
                        short_id = short_id[:48] + "_" + short_id[-12:]
                    traj_id = f"modb::trajerrbench_swepro::{short_id}"
                    if any(tr["trajectory_id"] == traj_id for tr in trajs_out):
                        continue
                    max_tc = 3200 if tot_chars > 80000 else None
                    chunk_sz = 680
                    dom_label = "code_swe"
                    sub_label = "trajerrbench_swebenchpro"
                    fw = "OpenHands"
                    model_name = raw_tid.split("_instance_")[0] if "_instance_" in raw_tid else "unknown"
                    tools = ["execute_bash", "str_replace_editor", "think"]
                else:
                    if max_per_inst > 1:
                        break
                    short_id = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_tid.replace("::", "__"))[:64]
                    traj_id = f"modb::trajerrbench_tau2::{short_id}"
                    if any(tr["trajectory_id"] == traj_id for tr in trajs_out):
                        continue
                    max_tc = None
                    chunk_sz = 550
                    dom_label = "tool_policy_workflow"
                    sub_label = f"trajerrbench_tau2_{Path(f).name.split('_')[0]}"
                    fw = "tau2-bench"
                    parts = Path(f).stem.split("_")
                    model_name = parts[2] if len(parts) >= 3 else "unknown"
                    tools = ["domain_policy_tools"]

                calls, step_to_call = build_calls_from_messages(msgs, max_tool_chars=max_tc, chunk_chars=chunk_sz)

                cstep = ann.get("critical_error_step")
                anchor_idx = None
                if cstep is not None:
                    try:
                        cs_int = int(cstep)
                        if cs_int in step_to_call:
                            anchor_idx = step_to_call[cs_int]
                        elif step_to_call:
                            nearest = min(step_to_call.keys(), key=lambda k: abs(k - cs_int))
                            anchor_idx = step_to_call[nearest]
                    except Exception:
                        pass

                targets = select_targets_for_trajectory(
                    traj_id, calls, domain=dom_label, anchor_call_idx=anchor_idx, max_targets=2
                )
                if not targets:
                    continue

                if sub == "swebenchpro":
                    instance_counts[inst_key] += 1

                query = str(meta.get("task_description") or "").strip()
                if len(query) > 1200:
                    query = query[:1200] + "..."

                trajs_out.append({
                    "trajectory_id": traj_id,
                    "source_domain": dom_label,
                    "sub_dataset": sub_label,
                    "query": query,
                    "visibility_rule": "strict_prefix_tito",
                    "execution_env": {
                        "framework": fw,
                        "agent_model": model_name,
                        "tools": tools,
                        "visibility_mode": "cumulative_message_stream_prefix",
                    },
                    "calls": calls,
                    "targets": targets,
                })
                meta_out.append({
                    "trajectory_id": traj_id,
                    "sub_domain": "B1b_code_swe_trajerrbench" if sub == "swebenchpro" else "B2_tool_policy_tau2bench",
                    "source_dataset": f"TrajErrBench/en/{sub}",
                    "original_task_id": raw_tid,
                    "critical_error_step": ann.get("critical_error_step"),
                    "critical_error_type": ann.get("critical_error_type"),
                    "reward": meta.get("reward"),
                    "num_calls": len(calls),
                    "target_ids": [t["target_id"] for t in targets],
                })

    trim_targets_to_cap(trajs_out, meta_out, target_cap)
    print(f"  Selected {sub}: {len(trajs_out)} trajectories, {sum(len(t['targets']) for t in trajs_out)} targets")
    return trajs_out, meta_out


# ---------------------------------------------------------------------------
# Source 3: B3 · TheAgentCompany Cowork
# ---------------------------------------------------------------------------

def clean_tac_obs(obs_type: str, content: str) -> str:
    c = (content or "").replace("\r\n", "\n").strip()
    if obs_type == "browse":
        c = re.sub(
            r"This application requires JavaScript for correct operation\. Please \[ enable JavaScript \]\(http://enable-javascript\.com/\) and reload the page\.\s*",
            "",
            c,
        )
        c = re.sub(r"\n{3,}", "\n\n", c).strip()
    return c


def load_b3_theagentcompany() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    traj_quota, target_cap = QUOTA_B3
    print(f"\n--- Building B3: TheAgentCompany Cowork (quota={traj_quota} trajs, cap={target_cap} targets) ---")
    res_dir = TAC_DIR / "results"
    traj_dir = TAC_DIR / "trajectories"

    cands = []
    for tf in sorted(traj_dir.glob("*.json.gz")):
        core = tf.name[len("traj_"):-len(".json.gz")]
        rf = res_dir / f"eval_{core}.json"
        if not rf.exists():
            continue
        robj = json.loads(rf.read_text(encoding="utf-8"))
        fs = robj.get("final_score") or {}
        total, res = fs.get("total", 0), fs.get("result", 0)
        if not (total > 0 and res < total):
            continue

        dom = core.split("-")[0]
        if dom == "example":
            continue

        events = json.loads(gzip.open(tf, "rt", encoding="utf-8").read())
        if not isinstance(events, list):
            continue

        has_img = False
        n_calls = 0
        non_br = 0
        br = 0
        sub_th = 0
        for e in events:
            content = str(e.get("content") or "")
            if "data:image/" in content or (isinstance(e.get("extras"), dict) and "screenshot" in e["extras"]):
                has_img = True
                break
            if e.get("source") == "agent" and e.get("action"):
                n_calls += 1
                args = e.get("args") or {}
                th = str(args.get("thought") or args.get("final_thought") or args.get("message") or "").strip()
                if len(th) >= 75:
                    sub_th += 1
            elif e.get("observation"):
                if e.get("observation") == "browse":
                    br += 1
                else:
                    non_br += 1

        if has_img or not (10 <= n_calls <= 52) or sub_th < 5 or non_br < 3:
            continue

        is_office = dom in ("finance", "hr", "pm", "admin", "ds", "bm", "research", "qa")
        cands.append((
            0 if is_office else 1,
            0 if res > 0 else 1,
            br,
            n_calls,
            core,
            robj,
            events,
        ))

    cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    print(f"  Eligible clean-text TAC cowork candidates: {len(cands)} (office={sum(1 for x in cands if x[0]==0)})")

    trajs_out: List[Dict[str, Any]] = []
    meta_out: List[Dict[str, Any]] = []

    for is_off, _, br_cnt, n_calls, core, robj, events in cands:
        if len(trajs_out) >= traj_quota:
            break

        messages: List[Dict[str, Any]] = []
        task_instruction = ""
        prev_browse_hash = None
        tools_used = set()

        for e in events:
            eid = int(e.get("id", len(messages)))
            src = e.get("source")
            act = e.get("action")
            obs = e.get("observation")
            args = e.get("args") or {}
            content = str(e.get("content") or "").strip()
            msg_txt = str(e.get("message") or "").strip()

            if src == "user" and (act == "message" or content or msg_txt):
                u_txt = str(args.get("content") or content or msg_txt).strip()
                if u_txt:
                    messages.append({"step": eid, "role": "user", "content": u_txt})
            elif src == "agent" and act:
                if act in ("change_agent_state", "system"):
                    continue
                tools_used.add(act)
                thought = str(args.get("thought") or "").strip()
                if act == "finish":
                    fin_msg = str(args.get("final_thought") or args.get("message") or msg_txt or "").strip()
                    full_asst = (thought + ("\n" + fin_msg if fin_msg and fin_msg != thought else "")).strip()
                elif act == "message":
                    full_asst = str(args.get("content") or thought or msg_txt).strip()
                else:
                    if act == "run" and args.get("command"):
                        arg_summary = f"[tool_calls] run(command={json.dumps(str(args['command'])[:200])})"
                    elif act == "run_ipython" and args.get("code"):
                        arg_summary = f"[tool_calls] run_ipython(code_len={len(str(args['code']))})"
                    elif act in ("read", "write", "edit") and args.get("path"):
                        arg_summary = f"[tool_calls] {act}(path={args['path']})"
                    elif act in ("browse", "browse_interactive"):
                        act_str = str(args.get("browser_actions") or args.get("url") or "")[:160]
                        arg_summary = f"[tool_calls] {act}({act_str})"
                    else:
                        arg_summary = f"[tool_calls] {act}()"
                    full_asst = (thought + ("\n" + arg_summary if arg_summary else "")).strip()
                if full_asst:
                    messages.append({"step": eid, "role": "assistant", "content": full_asst})
            elif obs:
                if obs in ("agent_state_changed", "null", ""):
                    continue
                cleaned = clean_tac_obs(obs, content or msg_txt)
                if not cleaned:
                    continue
                if obs == "read" and "/instruction/task.md" in (msg_txt + cleaned[:120]) and not task_instruction:
                    task_instruction = cleaned
                if obs == "browse":
                    h = hash(cleaned[:1200])
                    if h == prev_browse_hash:
                        cleaned = "[Browser page unchanged from previous observation]"
                    else:
                        prev_browse_hash = h
                messages.append({"step": eid, "role": "tool", "tool_name": obs, "content": cleaned})

        tot_chars = sum(len(m["content"]) for m in messages)
        max_tc = 3200 if tot_chars > 70000 else None
        calls, _ = build_calls_from_messages(messages, max_tool_chars=max_tc, chunk_chars=600)
        if len(calls) < 8:
            continue

        task_clean = core.replace("-image", "")
        traj_id = f"modb::theagentcompany::{task_clean}"

        targets = select_targets_for_trajectory(
            traj_id, calls, domain="cowork_enterprise", anchor_call_idx=len(calls) - 1, max_targets=2
        )
        if not targets:
            continue

        query = task_instruction
        if query:
            query = re.sub(r"^Here's the result of running `cat -n` on /instruction/task\.md:\s*", "", query)
            query = re.sub(r"(?m)^\s*\d+\t", "", query).strip()
        if not query:
            query = f"Complete enterprise cowork task: {task_clean}"
        if len(query) > 1200:
            query = query[:1200] + "..."

        fs = robj.get("final_score") or {}
        cps = robj.get("checkpoints") or []
        failed_cp_indices = [i + 1 for i, c in enumerate(cps) if c.get("result", 0) < c.get("total", 0)]

        trajs_out.append({
            "trajectory_id": traj_id,
            "source_domain": "cowork_enterprise",
            "sub_dataset": f"theagentcompany_{core.split('-')[0]}",
            "query": query,
            "visibility_rule": "strict_prefix_tito",
            "execution_env": {
                "framework": "OpenHands-0.28.1",
                "agent_model": "claude-3-7-sonnet-20250219",
                "tools": sorted(tools_used),
                "visibility_mode": "openhands_event_stream_prefix",
            },
            "calls": calls,
            "targets": targets,
        })
        meta_out.append({
            "trajectory_id": traj_id,
            "sub_domain": "B3_cowork_theagentcompany",
            "source_dataset": f"TheAgentCompany/experiments/evaluation/1.0.0/{TAC_RUN}",
            "original_task_id": task_clean,
            "final_score": fs,
            "checkpoints": cps,
            "failed_checkpoint_indices": failed_cp_indices,
            "num_calls": len(calls),
            "target_ids": [t["target_id"] for t in targets],
        })

    trim_targets_to_cap(trajs_out, meta_out, target_cap)
    print(f"  Selected B3: {len(trajs_out)} trajectories, {sum(len(t['targets']) for t in trajs_out)} targets")
    return trajs_out, meta_out


# ---------------------------------------------------------------------------
# Main Assembly
# ---------------------------------------------------------------------------

def main() -> None:
    b1a_t, b1a_m = load_b1a_traceelephant()
    b1b_t, b1b_m = load_trajerrbench_subset("swebenchpro", *QUOTA_B1B)
    b2_t, b2_m = load_trajerrbench_subset("tau2bench", *QUOTA_B2)
    b3_t, b3_m = load_b3_theagentcompany()

    all_trajs = b1a_t + b1b_t + b2_t + b3_t
    all_meta = b1a_m + b1b_m + b2_m + b3_m

    total_targets = sum(len(tr["targets"]) for tr in all_trajs)
    total_calls = sum(len(tr["calls"]) for tr in all_trajs)
    total_units = sum(
        sum(len(c["new_context_units"]) + len(c["output_units"]) for c in tr["calls"])
        for tr in all_trajs
    )

    master = {
        "schema_version": "memoryflow.module_a.v1",
        "dataset_split": "module_b_organic_failures_blind",
        "description": (
            "MemoryFlow Module B: 100% real organic failure trajectories across non-search domains "
            "(Code/SWE via TraceElephant SWE-Agent & TrajErrBench SWE-Bench Pro, Tool-Policy Workflow "
            "via TrajErrBench tau2-bench, Enterprise Cowork via TheAgentCompany). Strictly blind: "
            "all failure/attribution labels are isolated under scoring_only/."
        ),
        "assembly_stats": {
            "num_trajectories": len(all_trajs),
            "num_targets": total_targets,
            "total_calls": total_calls,
            "total_units": total_units,
            "by_sub_domain": {
                "B1a_traceelephant_swe": {"trajectories": len(b1a_t), "targets": sum(len(t["targets"]) for t in b1a_t)},
                "B1b_trajerrbench_swebenchpro": {"trajectories": len(b1b_t), "targets": sum(len(t["targets"]) for t in b1b_t)},
                "B2_trajerrbench_tau2bench": {"trajectories": len(b2_t), "targets": sum(len(t["targets"]) for t in b2_t)},
                "B3_theagentcompany_cowork": {"trajectories": len(b3_t), "targets": sum(len(t["targets"]) for t in b3_t)},
            },
            "by_source_domain": dict(Counter(tr["source_domain"] for tr in all_trajs)),
        },
        "trajectories": all_trajs,
    }

    master_path = PIPELINE_DIR / "module_b_targets.json"
    master_path.write_text(json.dumps(master, ensure_ascii=False, indent=2), encoding="utf-8")

    meta_path = SCORING_DIR / "module_b_attribution_meta.json"
    meta_doc = {
        "warning": "SCORING ONLY — DO NOT COPY OR EXPOSE TO BLIND ANNOTATION HARNESS!",
        "num_trajectories": len(all_meta),
        "num_targets": total_targets,
        "records": all_meta,
    }
    meta_path.write_text(json.dumps(meta_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"MASTER WRITTEN: {master_path} ({master_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"ISOLATED META:  {meta_path}")
    print(f"TOTALS: {len(all_trajs)} trajectories | {total_targets} targets | {total_calls} calls | {total_units} units")
    print("=" * 72)

    print("\n=== SAMPLE TARGET SENTENCES PER SUB-DOMAIN ===")
    groups = [
        ("B1a TraceElephant SWE", b1a_t),
        ("B1b TrajErrBench SWE-Pro", b1b_t),
        ("B2 TrajErrBench tau2bench", b2_t),
        ("B3 TheAgentCompany Cowork", b3_t),
    ]
    for gname, gtrajs in groups:
        print(f"\n[{gname}] ({len(gtrajs)} trajs, {sum(len(t['targets']) for t in gtrajs)} targets):")
        shown = 0
        for tr in gtrajs:
            for tgt in tr["targets"]:
                print(f"  - {tgt['target_id']} ({tgt['call_id']}/{tgt['unit_id']}, {tgt['target_role']}): {tgt['text']}")
                shown += 1
                if shown >= 6:
                    break
            if shown >= 6:
                break


if __name__ == "__main__":
    main()
