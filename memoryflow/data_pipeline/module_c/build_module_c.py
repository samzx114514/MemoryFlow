#!/usr/bin/env python3
"""
Build MemoryFlow Module C (DCC: Complex Rule Compliance Long-Horizon Workflows —
NBA, CLAUSE, FinAuditing) into the exact `memoryflow.module_a.v1` schema.

EXACTLY 120 high-quality targets: 40 NBA + 40 CLAUSE + 40 FinAuditing,
spanning 5 distinct agent frameworks with 100% strict-prefix TITO fidelity:
  - SP2 (`sp2_closed_mono`)
  - Codex CLI (`codex`)
  - OpenHands SDK (`openhands-sdk`)
  - mini-SWE-agent (`mini-swe-agent`)
  - OpenCode (`opencode`)

Outputs:
  - module_c_pipeline/module_c_targets.json             (BLIND master input, 120 targets)
  - module_c_pipeline/scoring_only/module_c_meta.json   (STRICTLY ISOLATED outcome/score/framework metadata)
"""
from __future__ import annotations

import json
import re
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PIPELINE_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_c_pipeline")
RAW_DIR = PIPELINE_DIR / "raw_samples"
SCORING_DIR = PIPELINE_DIR / "scoring_only"
SCORING_DIR.mkdir(parents=True, exist_ok=True)

# Exact per-benchmark target quotas (40 + 40 + 40 = 120)
BENCH_TARGET_QUOTA = {"nba": 40, "clause": 40, "finauditing": 40}

# Desired target allocation per (benchmark, framework) cell (sum = 40 per benchmark, 120 total)
# SP2 = 54 (45.0%), External Harnesses = 66 (55.0%)
CELL_TARGET_GOALS: Dict[Tuple[str, str], int] = {
    ("nba", "SP2"): 18,
    ("nba", "codex"): 7,
    ("nba", "openhands-sdk"): 6,
    ("nba", "mini-swe-agent"): 5,
    ("nba", "opencode"): 4,
    ("clause", "SP2"): 18,
    ("clause", "codex"): 8,
    ("clause", "openhands-sdk"): 6,
    ("clause", "mini-swe-agent"): 5,
    ("clause", "opencode"): 3,
    ("finauditing", "SP2"): 18,
    ("finauditing", "codex"): 7,
    ("finauditing", "openhands-sdk"): 6,
    ("finauditing", "mini-swe-agent"): 5,
    ("finauditing", "opencode"): 4,
}

DOMAIN_LABEL_MAP = {
    "nba": "dcc_nba_cba",
    "clause": "dcc_clause_legal",
    "finauditing": "dcc_finauditing_xbrl",
}

FW_DISPLAY = {
    "SP2": "SP2 (sp2_closed_mono)",
    "codex": "Codex CLI",
    "openhands-sdk": "OpenHands SDK",
    "mini-swe-agent": "mini-SWE-agent",
    "opencode": "OpenCode",
}

FW_SLUG = {
    "SP2": "sp2",
    "codex": "codex",
    "openhands-sdk": "openhands",
    "mini-swe-agent": "miniswe",
    "opencode": "opencode",
}


# ---------------------------------------------------------------------------
# Text Normalization & Sentence / Unit Segmentation (Matching Module B 100%)
# ---------------------------------------------------------------------------

ABBREV_RE = re.compile(
    r"(?<!\w)(?:e\.g|i\.e|vs|etc|Dr|Mr|Mrs|Ms|Prof|Inc|Ltd|Co|Jr|Sr|St|No|Art|Sec|Fig|Eq|Ref|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.$",
    re.IGNORECASE,
)


def extract_text_content(val: Any) -> str:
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


def split_prose_sentences(text: str, max_unit_chars: int = 560) -> List[str]:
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
                is_list_num = bool(re.match(r"^(?:\d+\.|[A-Z]\.)$", cand))
                is_abbrev = bool(ABBREV_RE.search(cand))
                is_file_ext = bool(re.search(r"[A-Za-z0-9_/\\]\.[A-Za-z0-9_]+$", cand))
                is_sec_num = bool(re.search(r"(?:Section|Clause|Article)\s+\d+(?:\.\d+)*\.$", cand, re.I))
                if (not is_list_num) and (not is_abbrev) and (not is_file_ext) and (not is_sec_num) and (nxt.isupper() or nxt in '"`\'([*-'):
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
                        cut = s.rfind(" ", start + 220, end)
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
    chunk_chars: int = 620,
) -> Tuple[List[str], bool]:
    """Split tool return text into compact leaf units while preserving exact rule/document text."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return [], False

    truncated = False
    if max_total_chars and len(text) > max_total_chars:
        head_n = int(max_total_chars * 0.58)
        tail_n = int(max_total_chars * 0.38)
        omitted = len(text) - head_n - tail_n
        text = text[:head_n].rstrip() + f"\n[... {omitted} chars omitted ...]\n" + text[-tail_n:].lstrip()
        truncated = True

    if (text.startswith("{") and text.endswith("}")) or (text.startswith("[") and text.endswith("]")):
        if len(text) <= 720:
            return [f"{prefix}{text}" if prefix else text], truncated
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
                return units, truncated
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
                return units, truncated
        except Exception:
            pass

    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return [], truncated

    if len(lines) <= 4 and max(len(l) for l in lines) > 220 and "\t" not in text:
        units = split_prose_sentences(text, max_unit_chars=chunk_chars)
        if prefix and units:
            units[0] = f"{prefix}{units[0]}"
        return units, truncated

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
    return units, truncated


def format_structured_assistant_text(raw_text: str) -> str:
    """
    If an assistant output is a structured JSON payload (common in SP2 coder/perception
    subagents, e.g. `{"summary": "...", "evidence": [...]}` or CLAUSE `[{"text":..., "explanation":...}]`,
    including fenced ```json blocks), decode the prose fields cleanly into readable sentences
    while keeping exact factual content.
    """
    t = (raw_text or "").strip()
    if not t:
        return ""
    if t.startswith("```"):
        lines = t.splitlines()
        if len(lines) >= 3 and lines[0].strip().lower() in ("```json", "```") and lines[-1].strip() == "```":
            t = "\n".join(lines[1:-1]).strip()
    if (t.startswith("{") and t.endswith("}")) or (t.startswith("[") and t.endswith("]")):
        try:
            obj = json.loads(t)
            if isinstance(obj, dict):
                lines = []
                for k, v in obj.items():
                    if isinstance(v, str) and v.strip():
                        lines.append(v.strip())
                    elif isinstance(v, list):
                        for item in v:
                            if isinstance(item, str) and item.strip():
                                lines.append(f"- {item.strip()}")
                            elif isinstance(item, dict):
                                if "explanation" in item and isinstance(item["explanation"], str):
                                    exp = item["explanation"].strip()
                                    if exp:
                                        lines.append(f"- {exp}")
                                else:
                                    seg = "; ".join(
                                        f"{ik}: {iv}"
                                        for ik, iv in item.items()
                                        if isinstance(iv, (str, int, float, bool)) and str(iv).strip()
                                    )
                                    if seg:
                                        lines.append(f"- {seg}")
                if lines:
                    return "\n".join(lines)
            elif isinstance(obj, list) and obj and isinstance(obj[0], dict):
                lines = []
                for idx, item in enumerate(obj, 1):
                    if isinstance(item.get("explanation"), str) and item["explanation"].strip():
                        lines.append(f"{idx}. {item['explanation'].strip()}")
                if lines:
                    return "\n".join(lines)
        except Exception:
            pass
    return t


def split_assistant_text(raw_text: str) -> List[str]:
    text = (raw_text or "").replace("\r\n", "\n").strip()
    if not text:
        return []
    m = re.search(r"(?:\n|^)\s*(?:Tool calls:|\[tool_calls\]|<tool_call>)", text)
    if m:
        prose_part = format_structured_assistant_text(text[:m.start()].strip())
        tool_part = text[m.start():].strip()
        units = split_prose_sentences(prose_part) if prose_part else []
        if tool_part:
            tc = re.sub(r"\s+", " ", tool_part)
            if len(tc) > 420:
                tc = tc[:417] + "..."
            units.append(tc)
        return units
    formatted = format_structured_assistant_text(text)
    return split_prose_sentences(formatted)


# ---------------------------------------------------------------------------
# High-Precision DCC Target Sentence Scoring (Zero Boilerplate!)
# ---------------------------------------------------------------------------

BOILERPLATE_START_RE = re.compile(
    r"^(?:let me |let's |(?:(?:now|next|then|first|second|third|finally),?\s*)?(?:i|we)(?:'ll| will|'m| am| are|'ve| have| should| need to)\b|"
    r"sure[,! ]|of course|certainly|i understand|thank you|thanks|please |could you |can you |"
    r"okay[,! ]|ok[,! ]|alright|great[!,. ]|good[!,. ]|perfect[!,. ]|"
    r"completed(?:\.| the| and)|written to |answer written|wrote the |the (?:required |requested )?answer (?:has been |is )?written|"
    r"the task (?:asks|is a|requires)|the first read was truncated|the answer file is complete|"
    r"all the rules are read|i reviewed the entire|i analyzed the task|audit complete\.?|"
    r"##\s*phase|tool calls:|\[tool_calls\]|<tool_call>|```|\*\*working notes|\*\*reasoning summary|\*\*issues reported|\*\*analysis)",
    re.IGNORECASE,
)

META_PHRASE_RE = re.compile(
    r"(?:\blet's (?:try|check|see|run|create|test|look|verify|make|write|inspect|examine|proceed|read|add)\b|"
    r"\blet me (?:try|check|see|run|create|test|look|verify|make|write|inspect|examine|proceed|read|add|now)\b|"
    r"\bi(?:'ll| will| am going to|'m going to) (?:now |first |also |next )?(?:inspect|read|check|verify|extract|write|load|map|search|run|compute|submit|do|start|build|validate|compare|review|confirm|add|re-read|finalize)\b|"
    r"\bi(?:'m| am) (?:now |currently |also |systematically )?(?:reading|re-reading|inspecting|checking|mapping|extracting|loading|isolating|writing|validating|doing|verifying|comparing|reviewing|confirming|scanning|searching)\b|"
    r"\bwrite the (?:concise |requested |required )?answer\b|\bwriting the (?:answer|json)\b|"
    r"\boverwriting the answer\b|\battempted rewrite\b|\btruncated in the middle\b|\banswer file\b|"
    r"\bbefore (?:composing|writing|concluding|finalizing|submitting)\b|"
    r"\b/work/answer\.txt\b|\b/mnt/user-data/\b|\bperception_observation\b|\breview\.json\b|\bspart_[a-f0-9]+\b|"
    r"\bsubmit and finish\b|\bnow submit the run\b|\bnext, i will\b|\bi need to (?:check|pin down|read|verify|inspect|confirm)\b)",
    re.IGNORECASE,
)

CODE_NOISE_RE = re.compile(
    r"(?:```|diff --git|@@ -\d+|def [a-zA-Z0-9_]+\(|class [a-zA-Z0-9_]+\(|"
    r"^\s*import |^\s*from [a-zA-Z0-9_.]+ import|\{\"command\"|execute_bash\(|"
    r"\[tool_calls\]|Tool calls:|<tool_call>|^\s*\{|\}\s*$|\"extracted_value\":|"
    r"\"\}\s*,\s*\{\s*\"|\"text\"\s*:|\"explanation\"\s*:)",
    re.IGNORECASE,
)

DCC_MARKERS_COMMON = [
    "because", "since", "therefore", "thus", "hence", "however", "whereas", "although",
    "confirms", "confirming", "indicates", "shows", "means", "according to", "under",
    "violates", "violation", "illegal", "legal", "prohibit", "cannot", "not allowed",
    "eligible", "ineligible", "requires", "required", "exceeds", "exceeding", "below",
    "above", "maximum", "minimum", "discrepancy", "mismatch", "missing", "conflict",
    "contradicts", "contradiction", "inconsistent", "ambigu", "truncated", "omits",
    "omitted", "calculated", "verified", "equals", "total", "sum",
]

DCC_MARKERS_DOMAIN = {
    "nba": [
        "apron", "salary", "cap", "exception", "bird", "mle", "trade", "operation",
        "team", "player", "draft", "years of service", "contract", "raise", "tpe",
        "aggregate", "stepien", "pick", "veteran", "free agent", "restricted", "option",
        "first apron", "second apron", "taxpayer", "non-taxpayer", "room", "rookie",
    ],
    "clause": [
        "section", "clause", "article", "definition", "defined", "cross-reference",
        "obligation", "termination", "warranty", "indemnif", "notice", "confidential",
        "agreement", "party", "parties", "days", "exhibit", "schedule", "fob",
        "liability", "governing", "jurisdiction", "payment", "license", "ownership",
        "polarity", "undefined", "non-existent", "duplicate", "inconsistency",
    ],
    "finauditing": [
        "us-gaap", "xbrl", "linkbase", "calculation", "context", "instant", "duration",
        "debit", "credit", "axis", "dimension", "taxonomy", "label", "abstract",
        "balance", "monetary", "children", "weight", "segment", "consolidated",
        "fact", "facts", "reported", "filing", "concept", "element", "member",
        "hierarchy", "parent", "child", "sign", "negative", "positive", "period",
    ],
}


def score_target_candidate(text: str, bench: str) -> float:
    t = text.strip()
    if len(t) < 68 or len(t) > 360:
        return -10.0
    if "\n" in t:
        return -10.0
    if t.endswith("?") or t.endswith(":"):
        return -10.0
    # Reject mid-sentence continuation fragments from long-unit chunking (lowercase raw start)
    if t[0].islower() and not t.startswith(("us-gaap:", "ix:", "xbrli:", "dei:", "dcc-")):
        return -10.0
    # Normalize curly quotes for boilerplate/meta detection ONLY (verbatim text untouched)
    t_norm = t.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    if BOILERPLATE_START_RE.search(t_norm):
        return -10.0
    if META_PHRASE_RE.search(t_norm):
        return -10.0
    if CODE_NOISE_RE.search(t_norm):
        return -10.0

    # Reject pure "Verdict CONFIRMED: Answer: True..." wrapper lines with no substance
    if re.match(r"^(?:verdict|answer)\s*:\s*(?:true|false)\.?\s*$", t, re.I):
        return -10.0

    alpha_cnt = sum(c.isalpha() for c in t)
    if alpha_cnt / max(len(t), 1) < 0.52:
        return -10.0

    words = re.findall(r"[A-Za-z0-9_'-]+", t)
    if len(words) < 11:
        return -10.0

    # Reject bare imperative bullets ("- Check ...", "1. Verify ...")
    if re.match(r"^(?:[-*•]|\d+[\.)])\s*(?:\*\*[^*]+\*\*:\s*)?(?:check|verify|ensure|confirm|test|try|run|read|inspect|open|write)\b", t, re.I):
        return -10.0

    score = 0.5
    tl = t.lower()
    common_hits = sum(1 for m in DCC_MARKERS_COMMON if m in tl)
    dom_hits = sum(1 for m in DCC_MARKERS_DOMAIN.get(bench, []) if m in tl)
    if dom_hits == 0 and common_hits < 2:
        return -5.0

    score += min(common_hits, 4) * 1.4
    score += min(dom_hits, 5) * 1.8

    # Reward concrete domain evidence: numbers, currency, percentages, sections, us-gaap tags, dates
    if re.search(r"(?:\$[\d,.]+[MBK]?|\d+(?:\.\d+)?%|\b\d{4}-\d{2}-\d{2}\b|\bSection\s+\d|\bClause\s+\d|\bArticle\s+[IVX0-9]+|\bus-gaap:[A-Za-z0-9_]+)", t, re.I):
        score += 3.0
    if re.search(r"`[^`]{3,60}`", t):
        score += 1.6
    if re.search(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b", t):
        score += 1.0
    if 90 <= len(t) <= 270:
        score += 1.4
    elif len(t) > 320:
        score -= 0.7

    return score


def select_targets_for_trajectory(
    traj_id: str,
    calls: List[Dict[str, Any]],
    bench: str,
    max_targets: int = 2,
) -> List[Dict[str, Any]]:
    n_calls = len(calls)
    if n_calls < 3:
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
        vis_tools = sum(1 for uid in c["visible_unit_ids"] if unit_role_map.get(uid) == "tool")
        if vis_leaves < 3 or vis_tools < 1:
            continue
        cid = c["call_id"]
        is_last = (idx == n_calls - 1)
        for u in c["output_units"]:
            if u["role"] != "assistant":
                continue
            base_sc = score_target_candidate(u["text"], bench)
            if base_sc <= 3.5:
                continue
            sc = base_sc
            if is_last:
                sc += 1.8
            elif idx >= int(n_calls * 0.45):
                sc += 0.9
            if vis_tools >= 4:
                sc += 0.6
            candidates.append((sc, idx, cid, u["unit_id"], u["text"]))

    if not candidates:
        return []

    candidates.sort(key=lambda x: (-x[0], -x[1], x[3]))
    picked: List[Tuple[float, int, str, str, str]] = [candidates[0]]

    if max_targets >= 2:
        c0_idx = picked[0][1]
        c0_words = set(re.findall(r"[a-z0-9_]{4,}", picked[0][4].lower()))
        # STRICTLY enforce >= 2 calls apart when picking 2 targets from the same trajectory!
        for cand in candidates[1:]:
            if cand[0] < 5.0:
                continue
            if abs(cand[1] - c0_idx) >= 2:
                w = set(re.findall(r"[a-z0-9_]{4,}", cand[4].lower()))
                overlap = len(c0_words & w) / max(len(c0_words | w), 1)
                if overlap < 0.38:
                    picked.append(cand)
                    break

    picked.sort(key=lambda x: (x[1], x[3]))

    targets: List[Dict[str, Any]] = []
    for ti, (_, idx, cid, uid, txt) in enumerate(picked, 1):
        is_final = (idx == n_calls - 1)
        targets.append({
            "target_id": f"{traj_id}::t{ti:02d}",
            "call_id": cid,
            "unit_id": uid,
            "text": txt,
            "target_role": "final_response" if is_final else "intermediate_summary",
        })
    return targets


# ---------------------------------------------------------------------------
# Unified Call Builder (Exact Module B TITO Schema Compatibility)
# ---------------------------------------------------------------------------

def build_calls_from_messages(
    messages: List[Dict[str, Any]],
    max_sys_chars: Optional[int] = 2400,
    max_tool_chars: Optional[int] = None,
    chunk_chars: int = 620,
) -> Tuple[List[Dict[str, Any]], int]:
    """Build strict-prefix TITO calls[] from canonical message stream. Returns (calls, truncated_tool_count)."""
    calls: List[Dict[str, Any]] = []
    pending_inputs: List[Dict[str, Any]] = []
    visible_so_far: List[str] = []
    call_num = 0
    trunc_tools = 0

    for mi, m in enumerate(messages):
        role = str(m.get("role") or "").lower()
        content = extract_text_content(m.get("content"))
        raw_step = m.get("step", mi)
        tool_name = m.get("tool_name") or m.get("name")

        if role in ("system", "developer", "user", "tool"):
            pending_inputs.append({
                "role": "system" if role in ("system", "developer") else role,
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
                    if max_sys_chars and len(ic) > max_sys_chars:
                        head_n = int(max_sys_chars * 0.65)
                        tail_n = int(max_sys_chars * 0.30)
                        ic = ic[:head_n].rstrip() + f"\n[... {len(ic) - head_n - tail_n} generic harness prompt chars omitted ...]\n" + ic[-tail_n:].lstrip()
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
                    segs, was_trunc = split_tool_output(
                        ic, prefix=tprefix, max_total_chars=max_tool_chars, chunk_chars=chunk_chars
                    )
                    if was_trunc:
                        trunc_tools += 1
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

            for u in out_units:
                visible_so_far.append(u["unit_id"])

    if calls:
        for u in calls[-1]["output_units"]:
            u["source_type"] = "final_assistant"

    return calls, trunc_tools


# ---------------------------------------------------------------------------
# Framework-Specific Raw Readers (100% Native TITO Extraction)
# ---------------------------------------------------------------------------

def parse_sse_or_json_chat_resp(raw: str) -> Tuple[str, List[str]]:
    """Return (content_text, tool_call_strs) from a /chat/completions JSON or SSE response."""
    s = raw.strip()
    if not s:
        return "", []
    if s.startswith("{"):
        try:
            o = json.loads(s)
            msg = (o.get("choices") or [{}])[0].get("message") or {}
            txt = extract_text_content(msg.get("content"))
            tcs = []
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                tcs.append(f"{fn.get('name', 'tool')}({str(fn.get('arguments', ''))[:160]})")
            return txt, tcs
        except Exception:
            return "", []
    if "data:" in s[:500]:
        deltas = []
        tc_names: Dict[int, str] = {}
        tc_args: Dict[int, List[str]] = {}
        for ln in s.splitlines():
            if ln.startswith("data:"):
                dl = ln[5:].strip()
                if dl and dl != "[DONE]":
                    try:
                        o = json.loads(dl)
                        delta = (o.get("choices") or [{}])[0].get("delta") or {}
                        if delta.get("content"):
                            deltas.append(delta["content"])
                        for tc in delta.get("tool_calls") or []:
                            idx = tc.get("index", 0)
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                tc_names[idx] = fn["name"]
                            if fn.get("arguments"):
                                tc_args.setdefault(idx, []).append(fn["arguments"])
                    except Exception:
                        pass
        tcs = [f"{tc_names.get(i, 'tool')}({''.join(tc_args.get(i, []))[:160]})" for i in sorted(set(tc_names) | set(tc_args))]
        return "".join(deltas).strip(), tcs
    return "", []


def parse_codex_resp_output(raw: str) -> List[Dict[str, Any]]:
    """Extract final response.completed output items from Codex CLI /responses SSE stream."""
    s = raw.strip()
    if not s:
        return []
    if s.startswith("{"):
        try:
            o = json.loads(s)
            return o.get("output") or []
        except Exception:
            return []
    for ln in reversed(s.splitlines()):
        if ln.startswith("data:"):
            dl = ln[5:].strip()
            if not dl or dl == "[DONE]":
                continue
            try:
                o = json.loads(dl)
                if o.get("type") == "response.completed":
                    return (o.get("response") or {}).get("output") or []
            except Exception:
                pass
    return []


def load_sp2_messages(item: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str, List[str]]:
    """Extract self-contained single-subagent strict-prefix TITO messages from SP2 trace.jsonl."""
    att_dir = RAW_DIR / item["rel_dir"]
    tlines = [json.loads(ln) for ln in (att_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    sub_tid = item["subagent_task_id"]

    evs = [tl["data"] for tl in tlines if tl.get("kind") == "custom" and tl.get("data", {}).get("task_id") == sub_tid]
    if not evs:
        return [], "", []

    prompt = str(evs[0].get("prompt") or "").strip()
    messages: List[Dict[str, Any]] = []
    if prompt:
        messages.append({"step": 0, "role": "user", "content": prompt})

    tools_used = set()
    running = [e for e in evs if e.get("type") == "task_running"]
    for idx, e in enumerate(running, 1):
        msg = e.get("message") or {}
        raw_role = str(msg.get("type") or msg.get("role") or "").lower()
        content = extract_text_content(msg.get("content"))
        if raw_role in ("ai", "assistant"):
            tcs = msg.get("tool_calls") or []
            tc_str = ""
            if tcs:
                parts = []
                for tc in tcs:
                    tname = tc.get("name") or (tc.get("function") or {}).get("name") or "tool"
                    tools_used.add(tname)
                    targs = tc.get("args") or (tc.get("function") or {}).get("arguments") or ""
                    if isinstance(targs, dict):
                        targs = json.dumps(targs, ensure_ascii=False)
                    parts.append(f"{tname}({str(targs)[:180]})")
                tc_str = "[tool_calls] " + "; ".join(parts)
            combined = (content + ("\n" + tc_str if tc_str else "")).strip()
            messages.append({"step": idx, "role": "assistant", "content": combined})
        elif raw_role == "tool":
            tname = msg.get("name") or "tool"
            tools_used.add(tname)
            messages.append({"step": idx, "role": "tool", "tool_name": tname, "content": content})
        elif raw_role in ("human", "user"):
            messages.append({"step": idx, "role": "user", "content": content})

    # Clean query summary from prompt (without leaking any scoring/outcome)
    query = prompt[:1100] + ("..." if len(prompt) > 1100 else "")
    return messages, query, sorted(tools_used)


def load_codex_messages(item: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str, List[str]]:
    """Reconstruct exact per-call TITO messages from Codex CLI /responses provider captures."""
    tp = RAW_DIR / item["rel_archive"]
    with tarfile.open(tp, "r:gz") as tf:
        names = sorted(m.name for m in tf.getmembers() if m.isfile())
        reqs = [n for n in names if n.startswith("provider/") and n.endswith(".request.json")]
        resps = [n for n in names if n.startswith("provider/") and n.endswith(".response")]
        if not reqs or len(reqs) != len(resps):
            return [], "", []

        # Verify strict prefix monotonicity across ALL calls
        req_objs = [json.loads(tf.extractfile(rn).read().decode("utf-8", errors="replace")) for rn in reqs]
        for k in range(1, len(req_objs)):
            if len(req_objs[k].get("input", [])) < len(req_objs[k - 1].get("input", [])):
                return [], "", []

        last_input = list(req_objs[-1].get("input") or [])
        final_output = parse_codex_resp_output(tf.extractfile(resps[-1]).read().decode("utf-8", errors="replace"))

        # Combine into chronological item stream
        all_items = last_input + final_output

        # Build call_id -> tool_name lookup from function_call items
        cid_to_name: Dict[str, str] = {}
        tools_used = set()
        for it in all_items:
            if isinstance(it, dict) and it.get("type") == "function_call":
                cname = it.get("name") or "exec_command"
                tools_used.add(cname)
                if it.get("call_id"):
                    cid_to_name[it["call_id"]] = cname

        # Group consecutive assistant items (message + function_call) into single assistant turns
        messages: List[Dict[str, Any]] = []
        asst_text_buf: List[str] = []
        asst_tc_buf: List[str] = []
        step = 0

        def flush_asst():
            nonlocal asst_text_buf, asst_tc_buf, step
            if not asst_text_buf and not asst_tc_buf:
                return
            step += 1
            parts = []
            if asst_text_buf:
                parts.append("\n".join(asst_text_buf))
            if asst_tc_buf:
                parts.append("[tool_calls] " + "; ".join(asst_tc_buf))
            messages.append({"step": step, "role": "assistant", "content": "\n".join(parts).strip()})
            asst_text_buf = []
            asst_tc_buf = []

        query = ""
        for it in all_items:
            if not isinstance(it, dict):
                continue
            itype = it.get("type")
            if itype == "reasoning":
                continue  # Encrypted/internal CoT, not visible assistant text
            elif itype == "message":
                role = str(it.get("role") or "").lower()
                txt = extract_text_content(it.get("content"))
                if role in ("developer", "system", "user"):
                    flush_asst()
                    step += 1
                    messages.append({"step": step, "role": role, "content": txt})
                    if role == "user" and not query and "<environment_context>" not in txt[:60]:
                        query = txt[:1100] + ("..." if len(txt) > 1100 else "")
                elif role == "assistant":
                    if txt:
                        asst_text_buf.append(txt)
            elif itype == "function_call":
                cname = it.get("name") or "exec_command"
                args = str(it.get("arguments") or "")[:180]
                asst_tc_buf.append(f"{cname}({args})")
            elif itype == "function_call_output":
                flush_asst()
                step += 1
                cname = cid_to_name.get(it.get("call_id", ""), "exec_command")
                out = extract_text_content(it.get("output"))
                messages.append({"step": step, "role": "tool", "tool_name": cname, "content": out})

        flush_asst()
        if not query:
            for m in messages:
                if m["role"] == "user" and len(m["content"]) > 40:
                    query = m["content"][:1100]
                    break
        return messages, query, sorted(tools_used)


def load_chat_harness_messages(item: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str, List[str]]:
    """Reconstruct exact strict-prefix TITO messages from OpenHands SDK / mini-SWE-agent / OpenCode."""
    tp = RAW_DIR / item["rel_archive"]
    fw = item["framework"]
    with tarfile.open(tp, "r:gz") as tf:
        names = sorted(m.name for m in tf.getmembers() if m.isfile())
        reqs = [n for n in names if n.startswith("provider/") and n.endswith(".request.json")]
        resps = [n for n in names if n.startswith("provider/") and n.endswith(".response")]
        if not reqs or len(reqs) != len(resps):
            return [], "", []

        main_pairs = []
        for rn, rpn in zip(reqs, resps):
            o = json.loads(tf.extractfile(rn).read().decode("utf-8", errors="replace"))
            msgs = o.get("messages") or []
            # Filter out OpenCode's auxiliary title-generator HTTP call (tools=0)
            if fw == "opencode" and msgs and "title generator" in str(msgs[0].get("content", "")).lower():
                continue
            main_pairs.append((o, rpn))

        if len(main_pairs) < 4:
            return [], "", []

        # Verify strict prefix across ALL main-loop calls
        for k in range(1, len(main_pairs)):
            m_prev = main_pairs[k - 1][0].get("messages") or []
            m_cur = main_pairs[k][0].get("messages") or []
            if len(m_cur) < len(m_prev) or m_cur[0] != m_prev[0]:
                return [], "", []

        last_msgs = main_pairs[-1][0].get("messages") or []
        last_resp_raw = tf.extractfile(main_pairs[-1][1]).read().decode("utf-8", errors="replace")
        final_txt, final_tcs = parse_sse_or_json_chat_resp(last_resp_raw)

        # Build tool_call_id -> tool_name lookup
        tcid_to_name: Dict[str, str] = {}
        tools_used = set()
        messages: List[Dict[str, Any]] = []
        query = ""

        for idx, m in enumerate(last_msgs, 1):
            role = str(m.get("role") or "").lower()
            content = extract_text_content(m.get("content"))
            if role == "assistant":
                tcs = m.get("tool_calls") or []
                tc_parts = []
                for tc in tcs:
                    fn = tc.get("function") or {}
                    tname = fn.get("name") or "tool"
                    tools_used.add(tname)
                    if tc.get("id"):
                        tcid_to_name[tc["id"]] = tname
                    tc_parts.append(f"{tname}({str(fn.get('arguments', ''))[:180]})")
                tc_str = ("[tool_calls] " + "; ".join(tc_parts)) if tc_parts else ""
                combined = (content + ("\n" + tc_str if tc_str else "")).strip()
                messages.append({"step": idx, "role": "assistant", "content": combined})
            elif role == "tool":
                tname = m.get("name") or tcid_to_name.get(m.get("tool_call_id", ""), "tool")
                tools_used.add(tname)
                messages.append({"step": idx, "role": "tool", "tool_name": tname, "content": content})
            else:
                messages.append({"step": idx, "role": role, "content": content})
                if role == "user" and not query and len(content) > 40:
                    query = content[:1100] + ("..." if len(content) > 1100 else "")

        if final_txt or final_tcs:
            tc_str = ("[tool_calls] " + "; ".join(final_tcs)) if final_tcs else ""
            combined = (final_txt + ("\n" + tc_str if tc_str else "")).strip()
            messages.append({"step": len(last_msgs) + 1, "role": "assistant", "content": combined})

        return messages, query, sorted(tools_used)


# ---------------------------------------------------------------------------
# Candidate Conversion & Exact Quota Assembly (40 + 40 + 40 = 120)
# ---------------------------------------------------------------------------

def convert_one(item: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], Dict[str, Any], float]]:
    bench = item["benchmark"]
    fw = item["framework"]
    task_id = item["task_id"]

    if fw == "SP2":
        messages, query, tools_used = load_sp2_messages(item)
    elif fw == "codex":
        messages, query, tools_used = load_codex_messages(item)
    else:
        messages, query, tools_used = load_chat_harness_messages(item)

    if not messages:
        return None

    raw_chars = sum(len(m.get("content", "")) for m in messages)
    # Keep 0 tool truncation for <= 125K chars; gentle 9K head+tail only for oversized tool dumps inside huge runs
    max_tc = 9000 if raw_chars > 125000 else None
    calls, trunc_tools = build_calls_from_messages(messages, max_sys_chars=2400, max_tool_chars=max_tc, chunk_chars=620)
    if len(calls) < 4 or len(calls) > 65:
        return None

    slug = FW_SLUG[fw]
    traj_id = f"modc::{bench}::{slug}::{task_id}"

    targets = select_targets_for_trajectory(traj_id, calls, bench=bench, max_targets=2)
    if not targets:
        return None

    # Compute quality priority score for trajectory ranking
    t_scores = [score_target_candidate(t["text"], bench) for t in targets]
    has_final = any(t["target_role"] == "final_response" for t in targets)
    has_inter = any(t["target_role"] == "intermediate_summary" for t in targets)
    traj_chars = sum(len(u["text"]) for c in calls for u in c["new_context_units"] + c["output_units"])
    # Strongly prefer zero-truncation, practical length (12K-115K chars), rich targets, and final+inter mix
    quality = (
        sum(t_scores) / len(t_scores)
        + (2.5 if len(targets) == 2 else 0.0)
        + (1.8 if has_final else 0.0)
        + (1.2 if has_inter else 0.0)
        + (1.5 if trunc_tools == 0 else -1.5)
        + (1.2 if 12000 <= traj_chars <= 115000 else -1.0)
    )

    traj_obj = {
        "trajectory_id": traj_id,
        "source_domain": DOMAIN_LABEL_MAP[bench],
        "sub_dataset": f"{bench}_{slug}",
        "query": query,
        "visibility_rule": "strict_prefix_tito",
        "execution_env": {
            "framework": FW_DISPLAY[fw],
            "agent_model": item.get("agent_model", "deepseek-flash"),
            "tools": tools_used[:12],
            "visibility_mode": (
                "native_subagent_tito_trace" if fw == "SP2"
                else "native_http_responses_prefix" if fw == "codex"
                else "native_http_chat_prefix"
            ),
        },
        "calls": calls,
        "targets": targets,
    }

    meta_obj = {
        "trajectory_id": traj_id,
        "benchmark": bench,
        "framework": fw,
        "framework_display": FW_DISPLAY[fw],
        "agent_model": item.get("agent_model", "deepseek-flash"),
        "run_tag": item.get("run_tag", "dcc-20261113-harness"),
        "original_task_id": task_id,
        "subcat": item.get("subcat", bench),
        "subagent_type": item.get("subagent_type"),
        "outcome": item.get("outcome", "unscored_harness"),
        "score_val": item.get("score_val"),
        "raw_metrics": item.get("raw_metrics"),
        "num_calls": len(calls),
        "num_units": sum(len(c["new_context_units"]) + len(c["output_units"]) for c in calls),
        "total_chars": traj_chars,
        "truncated_tool_returns": trunc_tools,
        "target_ids": [t["target_id"] for t in targets],
        "target_roles": [t["target_role"] for t in targets],
    }

    return traj_obj, meta_obj, quality


def fill_cell(
    pool: List[Tuple[Dict[str, Any], Dict[str, Any], float]],
    target_goal: int,
    prefer_pass_fail: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Select trajectories from a cell pool to hit EXACTLY target_goal targets (1-2 targets/traj)."""
    # Sort pool by quality descending, interleaving pass/fail for SP2
    pool_sorted = sorted(pool, key=lambda x: (-x[2], abs(x[1]["num_calls"] - 14), x[1]["total_chars"]))
    if prefer_pass_fail:
        passes = [x for x in pool_sorted if x[1]["outcome"] == "pass"]
        fails = [x for x in pool_sorted if x[1]["outcome"] == "fail"]
        unk = [x for x in pool_sorted if x[1]["outcome"] not in ("pass", "fail")]
        interleaved = []
        while passes or fails or unk:
            if passes:
                interleaved.append(passes.pop(0))
            if fails:
                interleaved.append(fails.pop(0))
            if unk:
                interleaved.append(unk.pop(0))
        pool_sorted = interleaved

    chosen_trajs: List[Dict[str, Any]] = []
    chosen_metas: List[Dict[str, Any]] = []
    tot = 0

    for tr, mt, _ in pool_sorted:
        if tot >= target_goal:
            break
        rem = target_goal - tot
        tr_copy = dict(tr)
        mt_copy = dict(mt)
        tgts = list(tr["targets"])
        if len(tgts) > rem:
            # Prefer final_response if keeping 1 target
            tgts = [tgts[-1]]
            tgts[0] = dict(tgts[0])
            tgts[0]["target_id"] = f"{tr['trajectory_id']}::t01"
        tr_copy["targets"] = tgts
        mt_copy["target_ids"] = [t["target_id"] for t in tgts]
        mt_copy["target_roles"] = [t["target_role"] for t in tgts]
        chosen_trajs.append(tr_copy)
        chosen_metas.append(mt_copy)
        tot += len(tgts)

    return chosen_trajs, chosen_metas


def main() -> None:
    manifest = json.loads((RAW_DIR / "selected_manifest.json").read_text(encoding="utf-8"))
    print(f"Loaded manifest with {len(manifest)} downloaded candidate trajectories.")

    pools: Dict[Tuple[str, str], List[Tuple[Dict[str, Any], Dict[str, Any], float]]] = {}
    failed_conv = Counter()
    for item in manifest:
        res = convert_one(item)
        key = (item["benchmark"], item["framework"])
        if res is None:
            failed_conv[key] += 1
        else:
            pools.setdefault(key, []).append(res)

    print("\n=== CONVERTED CANDIDATE POOLS ===")
    for (b, fw) in sorted(CELL_TARGET_GOALS.keys()):
        p = pools.get((b, fw), [])
        max_t = sum(len(x[0]["targets"]) for x in p)
        print(f"  {b:11s} | {fw:14s}: {len(p):2d} trajs (max {max_t:2d} targets, goal={CELL_TARGET_GOALS[(b, fw)]:2d}, skipped={failed_conv[(b, fw)]})")

    all_trajs: List[Dict[str, Any]] = []
    all_metas: List[Dict[str, Any]] = []

    for bench in ("nba", "clause", "finauditing"):
        bench_trajs: List[Dict[str, Any]] = []
        bench_metas: List[Dict[str, Any]] = []
        used_tids = set()

        # First pass: fill each framework up to its goal
        fws = ["SP2", "codex", "openhands-sdk", "mini-swe-agent", "opencode"]
        for fw in fws:
            goal = CELL_TARGET_GOALS[(bench, fw)]
            tr_list, mt_list = fill_cell(pools.get((bench, fw), []), goal, prefer_pass_fail=(fw == "SP2"))
            bench_trajs.extend(tr_list)
            bench_metas.extend(mt_list)
            for tr in tr_list:
                used_tids.add(tr["trajectory_id"])

        # If any small cell (e.g. clause/opencode) fell 1-2 short, top up cleanly from codex/openhands/SP2 in same benchmark
        cur_t = sum(len(t["targets"]) for t in bench_trajs)
        need = BENCH_TARGET_QUOTA[bench] - cur_t
        if need > 0:
            print(f"  [Top-up] {bench} needs +{need} targets to hit exact {BENCH_TARGET_QUOTA[bench]}")
            for fw in ("codex", "openhands-sdk", "mini-swe-agent", "SP2"):
                if need <= 0:
                    break
                extras = [x for x in pools.get((bench, fw), []) if x[0]["trajectory_id"] not in used_tids]
                extras.sort(key=lambda x: -x[2])
                for tr, mt, _ in extras:
                    if need <= 0:
                        break
                    tgts = list(tr["targets"])
                    if len(tgts) > need:
                        tgts = [dict(tgts[-1])]
                        tgts[0]["target_id"] = f"{tr['trajectory_id']}::t01"
                    tr_c = dict(tr, targets=tgts)
                    mt_c = dict(mt, target_ids=[t["target_id"] for t in tgts], target_roles=[t["target_role"] for t in tgts])
                    bench_trajs.append(tr_c)
                    bench_metas.append(mt_c)
                    used_tids.add(tr["trajectory_id"])
                    need -= len(tgts)

        got = sum(len(t["targets"]) for t in bench_trajs)
        assert got == BENCH_TARGET_QUOTA[bench], f"Expected {BENCH_TARGET_QUOTA[bench]} targets for {bench}, got {got}"
        all_trajs.extend(bench_trajs)
        all_metas.extend(bench_metas)

    # Sort deterministically by trajectory_id
    paired = sorted(zip(all_trajs, all_metas), key=lambda x: x[0]["trajectory_id"])
    all_trajs = [p[0] for p in paired]
    all_metas = [p[1] for p in paired]

    total_targets = sum(len(t["targets"]) for t in all_trajs)
    assert total_targets == 120, f"Expected EXACTLY 120 targets, got {total_targets}"

    # Write BLIND master dataset (ZERO outcome/score metadata!)
    master_doc = {
        "schema_version": "memoryflow.module_a.v1",
        "dataset_split": "module_c_dcc_compliance_blind",
        "description": (
            "MemoryFlow Module C (DCC: Complex Rule Compliance Long-Horizon Workflows) "
            "covering NBA CBA Salary Cap, CLAUSE Legal Contract Auditing, and FinAuditing XBRL "
            "trajectories across 5 agent frameworks with strict-prefix TITO visibility."
        ),
        "num_trajectories": len(all_trajs),
        "num_targets": total_targets,
        "trajectories": all_trajs,
    }
    master_path = PIPELINE_DIR / "module_c_targets.json"
    master_path.write_text(json.dumps(master_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write STRICTLY ISOLATED scoring_only metadata
    meta_doc = {
        "description": "STRICTLY ISOLATED Module C outcome/score/framework metadata for downstream analysis ONLY. NEVER expose to annotators.",
        "num_trajectories": len(all_metas),
        "num_targets": total_targets,
        "records": all_metas,
    }
    meta_path = SCORING_DIR / "module_c_meta.json"
    meta_path.write_text(json.dumps(meta_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print comprehensive breakdown summary
    print(f"\n================ MODULE C BUILT SUCCESSFULLY ================")
    print(f"Total trajectories: {len(all_trajs)} | Total targets: {total_targets}")
    by_bf_tr = Counter((m["benchmark"], m["framework"]) for m in all_metas)
    by_bf_tg = Counter()
    for m in all_metas:
        by_bf_tg[(m["benchmark"], m["framework"])] += len(m["target_ids"])

    fws = ["SP2", "codex", "openhands-sdk", "mini-swe-agent", "opencode"]
    print("\n(Benchmark x Framework) Target [Traj] Matrix:")
    header = f"{'Benchmark':12s} | " + " | ".join(f"{fw:14s}" for fw in fws) + " | Total"
    print(header)
    print("-" * len(header))
    for b in ("nba", "clause", "finauditing"):
        row = f"{b:12s} | "
        cells = []
        btot_tg = 0
        btot_tr = 0
        for fw in fws:
            tg = by_bf_tg[(b, fw)]
            tr = by_bf_tr[(b, fw)]
            btot_tg += tg
            btot_tr += tr
            cells.append(f"{tg:2d} ({tr:2d} tr)   ")
        print(row + " | ".join(cells) + f" | {btot_tg:3d} ({btot_tr:2d} tr)")
    print("-" * len(header))
    tot_cells = [f"{sum(by_bf_tg[(b, fw)] for b in ('nba','clause','finauditing')):2d} ({sum(by_bf_tr[(b, fw)] for b in ('nba','clause','finauditing')):2d} tr)   " for fw in fws]
    print(f"{'TOTAL':12s} | " + " | ".join(tot_cells) + f" | {total_targets:3d} ({len(all_trajs):2d} tr)")

    roles = Counter(r for m in all_metas for r in m["target_roles"])
    outcomes = Counter((m["benchmark"], m["framework"], m["outcome"]) for m in all_metas)
    calls_list = [m["num_calls"] for m in all_metas]
    chars_list = [m["total_chars"] for m in all_metas]
    units_list = [m["num_units"] for m in all_metas]
    trunc_trajs = sum(1 for m in all_metas if m["truncated_tool_returns"] > 0)
    print(f"\nTarget roles: {dict(roles)}")
    print(f"Calls: min={min(calls_list)}, median={sorted(calls_list)[len(calls_list)//2]}, max={max(calls_list)}")
    print(f"Units: min={min(units_list)}, median={sorted(units_list)[len(units_list)//2]}, max={max(units_list)}")
    print(f"Chars: min={min(chars_list)}, median={sorted(chars_list)[len(chars_list)//2]}, max={max(chars_list)}")
    print(f"Trajectories with 0 tool truncation: {len(all_metas) - trunc_trajs}/{len(all_metas)}")
    print(f"SP2 outcome mix: { {k: v for k, v in sorted(outcomes.items()) if k[1] == 'SP2'} }")

    # Spot-check 1 sample target from each (benchmark, framework)
    print("\n=== SPOT-CHECK SAMPLE TARGETS ===")
    seen_bf = set()
    for tr, mt in zip(all_trajs, all_metas):
        k = (mt["benchmark"], mt["framework"])
        if k not in seen_bf:
            seen_bf.add(k)
            t0 = tr["targets"][0]
            print(f"  [{k[0]:11s} | {k[1]:14s}] {t0['target_id']} ({t0['target_role']}): {t0['text']}")


if __name__ == "__main__":
    main()
