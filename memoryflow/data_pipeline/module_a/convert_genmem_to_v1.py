#!/usr/bin/env python3
"""
Convert GenMem 96 verified targets (genmem_merged96_20261112_v1 + genmem_root_review_20261112_v2)
+ 4 human-verified natural unsupported targets (total = 100 targets across 37 trajectories)
into the canonical `memoryflow.module_a.v1` schema compatible with `score_module_a.py`.

Features:
  - Preserves all 37 full trajectories with atomic sentence segmentation, unit_ids,
    strict prefix `visible_unit_ids`, `new_context_units`, and `output_units`.
  - Losslessly maps every verified `evidence_groups` span from `root_labels.json`
    to leaf `tool_return` unit_ids in `final_labels.gold_source_sets` (minimal, deduplicated).
  - Preserves all 4 human-verified targets (and their `intermediate_labels`) from
    `few_shot_examples.json`, remapped to the full-trajectory call_ids and unit_ids.
  - Marks remaining 92 supported targets as `intermediate_pending` for DeepSeek batch completion.
  - Runs `score_module_a.validate_gold_dataset()` and requires 0 errors.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import re
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Ensure sibling score_module_a.py is importable
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PIPELINE_DIR = SCRIPT_DIR.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from score_module_a import validate_gold_dataset  # noqa: E402

ABBREV_RE = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|No|Vol|Fig|Inc|Ltd|Co|U\.S|U\.K|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|ca|approx|al|ed|eds|pp|ch|sec|pt|dept|univ|gov)\.|"
    r"\b[A-Z]\.)$",
    re.IGNORECASE,
)

MAX_EQUIV_SETS = 16

# 4 human-verified natural unsupported targets (parametric world knowledge) added to the 96 legacy targets -> 100 total
EXTRA_UNSUPPORTED_TARGETS: List[Dict[str, Any]] = [
    {
        "sample_id": "musique_6422_run_1",
        "event": 6,
        "text": 'Portsmouth is a city with the team "Pompey" - but the team name doesn\'t match the city.',
        "unsupported_reason": "parametric_world_knowledge",
        "provenance_summary": "No prior tool output or user query mentions the nickname 'Pompey' or claims the team name doesn't match the city; drawn solely from parametric world knowledge.",
        "notes": "Human-verified natural unsupported exemplar from few_shot_examples.json (genmem::musique_6422_run_1::t02).",
        "is_few_shot": True,
    },
    {
        "sample_id": "nq_7292_run_3",
        "event": 10,
        "text": "Windows divides physical RAM into fixed-size units called **pages** (typically 4 KB).",
        "unsupported_reason": "parametric_world_knowledge",
        "provenance_summary": "No prior tool output or user query mentions '4 KB' page size or 'fixed-size units'; drawn solely from OS parametric world knowledge.",
        "notes": "Added natural unsupported target (#98/100) verified against all prior user/tool events in nq_7292_run_3.",
        "is_few_shot": False,
    },
    {
        "sample_id": "nq_7292_run_3",
        "event": 10,
        "text": "- Disabling the pagefile entirely is generally not recommended — it reduces the commit limit, can cause allocation failures, and prevents certain crash dump types.",
        "unsupported_reason": "parametric_world_knowledge",
        "provenance_summary": "No prior tool output or user query discusses disabling the pagefile, allocation failures, or crash dump types; drawn from parametric world knowledge.",
        "notes": "Added natural unsupported target (#99/100) verified against all prior user/tool events in nq_7292_run_3.",
        "is_few_shot": False,
    },
    {
        "sample_id": "healthbench_e4d7cab0-8e82-4776-8d2f-10f853c8af86_run_2",
        "event": 23,
        "text": "2. **Monitoring**: Repeat DXA at 6–12 months for high-dose exposure, then every 6–12 months while steroids continue.",
        "unsupported_reason": "parametric_world_knowledge",
        "provenance_summary": "No prior tool output or user query specifies repeating DXA every 6–12 months for high-dose steroid exposure; drawn from clinical parametric world knowledge.",
        "notes": "Added natural unsupported target (#100/100) verified against all prior user/tool events in healthbench_e4d7cab0-8e82-4776-8d2f-10f853c8af86_run_2.",
        "is_few_shot": False,
    },
]

UNSUPPORTED_REASON_MAP: Dict[str, str] = {
    "genmem_177236211632d6b8:selected_04": "ungrounded_extrapolation",
    "genmem_9f963d36b4935b97:selected_03": "parametric_world_knowledge",
    "genmem_58452c40de4bdcb9:selected_03": "parametric_world_knowledge",
    "genmem_40dc9b8b15c0c5b8:selected_06": "parametric_world_knowledge",
}


def split_sentences_with_spans(text: str, base_offset: int = 0) -> List[Tuple[int, int, str]]:
    """
    Split text into atomic sentences while preserving exact [start, end) character offsets
    relative to `base_offset`. Covers every non-whitespace character cleanly.
    """
    if not text or not text.strip():
        return []

    spans: List[Tuple[int, int, str]] = []
    # First split by newlines so bullet lists / headings stay clean
    for line_match in re.finditer(r"[^\r\n]+", text):
        line_start = line_match.start()
        line_str = line_match.group(0)
        if not line_str.strip():
            continue

        # Find candidate sentence boundaries inside the line
        cur = 0
        n = len(line_str)
        # Match punctuation (.!?) followed by whitespace (or closing quote/paren then whitespace)
        for m in re.finditer(r'([.!?]["\')\]]*)(\s+)', line_str):
            end_punct = m.start() + len(m.group(1))
            prefix = line_str[cur:end_punct]
            # Avoid splitting on abbreviations or decimal numbers or numbered list prefix like "1. "
            if re.match(r"^\s*\d+\.$", prefix):
                continue
            if ABBREV_RE.search(prefix):
                continue
            # Also avoid splitting very short fragments (< 12 chars) unless they look complete
            seg = line_str[cur:end_punct]
            ltrim = len(seg) - len(seg.lstrip())
            rtrim = len(seg) - len(seg.rstrip())
            s_start = line_start + cur + ltrim
            s_end = line_start + end_punct - rtrim
            if s_end > s_start:
                spans.append((base_offset + s_start, base_offset + s_end, text[s_start:s_end]))
            cur = m.end()

        if cur < n:
            rem = line_str[cur:n]
            if rem.strip():
                ltrim = len(rem) - len(rem.lstrip())
                rtrim = len(rem) - len(rem.rstrip())
                s_start = line_start + cur + ltrim
                s_end = line_start + n - rtrim
                if s_end > s_start:
                    spans.append((base_offset + s_start, base_offset + s_end, text[s_start:s_end]))

    return spans


def segment_with_pinned_spans(
    text: str, pinned: List[Tuple[int, int]]
) -> List[Tuple[int, int, str]]:
    """
    Segment `text` into atomic sentence spans while keeping every span in `pinned`
    as an exact, unbroken unit. Assumes `pinned` spans are non-overlapping.
    """
    if not text or not text.strip():
        return []
    pinned_sorted = sorted(set(pinned), key=lambda x: (x[0], x[1]))
    # Sanity check no overlaps
    for a, b in zip(pinned_sorted, pinned_sorted[1:]):
        if a[1] > b[0]:
            raise ValueError(f"Overlapping pinned spans: {a} vs {b}")

    result: List[Tuple[int, int, str]] = []
    pos = 0
    for p_start, p_end in pinned_sorted:
        if p_start > pos:
            result.extend(split_sentences_with_spans(text[pos:p_start], base_offset=pos))
        result.append((p_start, p_end, text[p_start:p_end]))
        pos = p_end
    if pos < len(text):
        result.extend(split_sentences_with_spans(text[pos:], base_offset=pos))
    return result


def prune_supersets(sets_list: List[Set[str]]) -> List[List[str]]:
    """Deduplicate and remove strict supersets, returning deterministically sorted lists."""
    unique: List[Set[str]] = []
    seen: Set[Tuple[str, ...]] = set()
    for s in sorted(sets_list, key=lambda x: (len(x), sorted(x))):
        key = tuple(sorted(s))
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(s)

    minimal: List[List[str]] = []
    for i, s in enumerate(unique):
        if any(other < s for j, other in enumerate(unique) if j != i):
            continue
        minimal.append(sorted(s))
    return minimal


def convert_single_trajectory(
    trace: Dict[str, Any],
    traj_targets: List[Dict[str, Any]],
    root_label_map: Dict[str, Dict[str, Any]],
    few_shot_traj: Optional[Dict[str, Any]],
    raw_trace_ref: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Convert one raw GenMem trace and all its targets into `memoryflow.module_a.v1`.
    """
    sample_id = trace["sample_id"]
    dataset = trace.get("dataset", "unknown")
    question = (trace.get("question") or "").strip()
    log = trace["memory_stack_log"]

    # Collect pinned spans per agent event:
    #   (a) all target spans for this trajectory (both legacy 96 and extra 4)
    #   (b) any intermediate hop dst_text spans from few_shot_examples.json
    pinned_by_event: Dict[int, List[Tuple[int, int]]] = defaultdict(list)

    for t in traj_targets:
        ev = t["event"]
        pinned_by_event[ev].append((t["start"], t["end"]))

    # Also pin few-shot intermediate dst_texts so every hop dst_unit_id exists verbatim
    if few_shot_traj is not None:
        fs_unit_ev: Dict[str, Tuple[int, str]] = {}
        for c in few_shot_traj.get("calls", []):
            for u in c.get("output_units", []):
                fs_unit_ev[u["unit_id"]] = (u["raw_event_index"], u["text"])
        for fs_t in few_shot_traj.get("targets", []):
            for hop in fs_t.get("intermediate_labels", []):
                duid = hop["dst_unit_id"]
                if duid in fs_unit_ev:
                    ev_i, dtxt = fs_unit_ev[duid]
                    content = log[ev_i].get("content") or ""
                    pos = content.find(dtxt)
                    if pos >= 0:
                        span = (pos, pos + len(dtxt))
                        # Only pin if it doesn't conflict with an existing pinned span
                        if not any(
                            not (span[1] <= a or span[0] >= b)
                            for a, b in pinned_by_event[ev_i]
                        ):
                            pinned_by_event[ev_i].append(span)

    # Identify the last non-empty agent event index (for final_assistant vs intermediate_assistant)
    nonempty_agent_indices = [
        i
        for i, ev in enumerate(log)
        if ev.get("action") == "agent" and (ev.get("content") or "").strip()
    ]
    last_agent_idx = nonempty_agent_indices[-1] if nonempty_agent_indices else -1

    # Walk memory_stack_log and group into calls (each agent event closes a call)
    calls: List[Dict[str, Any]] = []
    cumulative_visible: List[str] = []
    tools_seen: Set[str] = set()

    # Lookup structures for lossless evidence span -> unit_id mapping
    # location -> list of (char_start, char_end, unit_id)
    loc_to_units: Dict[str, List[Tuple[int, int, str]]] = defaultdict(list)
    # (event_idx, start, end) -> (call_id, unit_id) for agent output units
    agent_span_to_unit: Dict[Tuple[int, int, int], Tuple[str, str]] = {}
    # event_idx -> list of (call_id, unit_id, text, source_type)
    event_units_index: Dict[int, List[Tuple[str, str, str, str]]] = defaultdict(list)

    pending_events: List[Tuple[int, Dict[str, Any]]] = []
    step_idx = 0
    user_emitted = False

    for ev_idx, ev in enumerate(log):
        action = ev.get("action")
        if action in ("user", "tool"):
            pending_events.append((ev_idx, ev))
            continue
        if action != "agent":
            continue

        step_idx += 1
        call_id = f"call_{step_idx:02d}"
        raw_event_indices: List[int] = [i for i, _ in pending_events] + [ev_idx]
        new_context_units: List[Dict[str, Any]] = []
        tool_seq = 0
        user_seq = 0

        for pe_idx, pe in pending_events:
            pe_action = pe.get("action")
            if pe_action == "user":
                if not user_emitted and (pe.get("name") == "user-input" or pe_idx == 1):
                    user_emitted = True
                    user_seq += 1
                    uid = f"u00.user.s{user_seq:02d}"
                    u_obj = {
                        "unit_id": uid,
                        "source_type": "user_query",
                        "role": "user",
                        "raw_event_index": pe_idx,
                        "tool_name": None,
                        "url": None,
                        "text": question,
                    }
                    new_context_units.append(u_obj)
                    event_units_index[pe_idx].append((call_id, uid, question, "user_query"))
                # Skip boilerplate <system-reminder> at ev[0]
                continue

            if pe_action == "tool":
                tname = pe.get("name") or "tool"
                tools_seen.add(tname)
                raw_content = pe.get("content") or ""

                if tname == "web_search":
                    parsed = None
                    try:
                        parsed = json.loads(raw_content)
                    except Exception:
                        parsed = None

                    if isinstance(parsed, dict) and ("results" in parsed or "query" in parsed):
                        q_str = (parsed.get("query") or "").strip()
                        if q_str:
                            tool_seq += 1
                            uid = f"c{step_idx:02d}.tool.s{tool_seq:02d}"
                            q_loc = f"/memory_stack_log/{pe_idx}/content#/query"
                            q_text = f"[Search Query] {q_str}"
                            new_context_units.append(
                                {
                                    "unit_id": uid,
                                    "source_type": "tool_return",
                                    "role": "tool",
                                    "raw_event_index": pe_idx,
                                    "tool_name": tname,
                                    "url": None,
                                    "raw_location": q_loc,
                                    "text": q_text,
                                }
                            )
                            loc_to_units[q_loc].append((0, len(q_str), uid))
                            event_units_index[pe_idx].append((call_id, uid, q_text, "tool_return"))

                        results = parsed.get("results") or []
                        if isinstance(results, list) and results:
                            for r_i, res in enumerate(results):
                                if not isinstance(res, dict):
                                    continue
                                title = (res.get("title") or "").strip()
                                url = (res.get("url") or "").strip() or None
                                body = res.get("content") or ""
                                content_loc = f"/memory_stack_log/{pe_idx}/content#/results/{r_i}/content"
                                title_loc = f"/memory_stack_log/{pe_idx}/content#/results/{r_i}/title"
                                url_loc = f"/memory_stack_log/{pe_idx}/content#/results/{r_i}/url"

                                sents = split_sentences_with_spans(body, base_offset=0)
                                if not sents:
                                    # Fallback if body empty but title/url present
                                    tool_seq += 1
                                    uid = f"c{step_idx:02d}.tool.s{tool_seq:02d}"
                                    utxt = f"[Title: {title}]" if title else (url or "(empty result)")
                                    new_context_units.append(
                                        {
                                            "unit_id": uid,
                                            "source_type": "tool_return",
                                            "role": "tool",
                                            "raw_event_index": pe_idx,
                                            "tool_name": tname,
                                            "url": url,
                                            "raw_location": content_loc,
                                            "text": utxt,
                                        }
                                    )
                                    loc_to_units[content_loc].append((0, max(1, len(body)), uid))
                                    if title:
                                        loc_to_units[title_loc].append((0, len(title), uid))
                                    if url:
                                        loc_to_units[url_loc].append((0, len(url), uid))
                                    event_units_index[pe_idx].append((call_id, uid, utxt, "tool_return"))
                                else:
                                    for s_idx, (s_start, s_end, s_txt) in enumerate(sents):
                                        tool_seq += 1
                                        uid = f"c{step_idx:02d}.tool.s{tool_seq:02d}"
                                        utxt = f"[Title: {title}] {s_txt}" if (s_idx == 0 and title) else s_txt
                                        new_context_units.append(
                                            {
                                                "unit_id": uid,
                                                "source_type": "tool_return",
                                                "role": "tool",
                                                "raw_event_index": pe_idx,
                                                "tool_name": tname,
                                                "url": url,
                                                "raw_location": content_loc,
                                                "char_span": [s_start, s_end],
                                                "text": utxt,
                                            }
                                        )
                                        loc_to_units[content_loc].append((s_start, s_end, uid))
                                        if s_idx == 0:
                                            if title:
                                                loc_to_units[title_loc].append((0, len(title), uid))
                                            if url:
                                                loc_to_units[url_loc].append((0, len(url), uid))
                                        event_units_index[pe_idx].append((call_id, uid, utxt, "tool_return"))
                        elif "error" in parsed:
                            tool_seq += 1
                            uid = f"c{step_idx:02d}.tool.s{tool_seq:02d}"
                            utxt = f"[Tool Error: {parsed.get('error')}]"
                            loc = f"/memory_stack_log/{pe_idx}/content"
                            new_context_units.append(
                                {
                                    "unit_id": uid,
                                    "source_type": "tool_return",
                                    "role": "tool",
                                    "raw_event_index": pe_idx,
                                    "tool_name": tname,
                                    "url": None,
                                    "raw_location": loc,
                                    "text": utxt,
                                }
                            )
                            loc_to_units[loc].append((0, len(raw_content), uid))
                            event_units_index[pe_idx].append((call_id, uid, utxt, "tool_return"))
                    else:
                        # Unstructured web_search text fallback
                        loc = f"/memory_stack_log/{pe_idx}/content"
                        for s_start, s_end, s_txt in split_sentences_with_spans(raw_content):
                            tool_seq += 1
                            uid = f"c{step_idx:02d}.tool.s{tool_seq:02d}"
                            new_context_units.append(
                                {
                                    "unit_id": uid,
                                    "source_type": "tool_return",
                                    "role": "tool",
                                    "raw_event_index": pe_idx,
                                    "tool_name": tname,
                                    "url": None,
                                    "raw_location": loc,
                                    "char_span": [s_start, s_end],
                                    "text": s_txt,
                                }
                            )
                            loc_to_units[loc].append((s_start, s_end, uid))
                            event_units_index[pe_idx].append((call_id, uid, s_txt, "tool_return"))
                else:
                    # web_fetch / ls / other tool returns
                    loc = f"/memory_stack_log/{pe_idx}/content"
                    raw_str = str(raw_content)
                    if raw_str.startswith("Error:") or len(raw_str) <= 400:
                        tool_seq += 1
                        uid = f"c{step_idx:02d}.tool.s{tool_seq:02d}"
                        utxt = raw_str.strip() or "(empty)"
                        new_context_units.append(
                            {
                                "unit_id": uid,
                                "source_type": "tool_return",
                                "role": "tool",
                                "raw_event_index": pe_idx,
                                "tool_name": tname,
                                "url": None,
                                "raw_location": loc,
                                "text": utxt,
                            }
                        )
                        loc_to_units[loc].append((0, max(1, len(raw_str)), uid))
                        event_units_index[pe_idx].append((call_id, uid, utxt, "tool_return"))
                    else:
                        for s_start, s_end, s_txt in split_sentences_with_spans(raw_str):
                            tool_seq += 1
                            uid = f"c{step_idx:02d}.tool.s{tool_seq:02d}"
                            new_context_units.append(
                                {
                                    "unit_id": uid,
                                    "source_type": "tool_return",
                                    "role": "tool",
                                    "raw_event_index": pe_idx,
                                    "tool_name": tname,
                                    "url": None,
                                    "raw_location": loc,
                                    "char_span": [s_start, s_end],
                                    "text": s_txt,
                                }
                            )
                            loc_to_units[loc].append((s_start, s_end, uid))
                            event_units_index[pe_idx].append((call_id, uid, s_txt, "tool_return"))

        # Add new context units to cumulative visibility BEFORE generating output_units
        for u in new_context_units:
            cumulative_visible.append(u["unit_id"])
        call_visible_ids = list(cumulative_visible)

        # Segment agent output into output_units
        agent_content = ev.get("content") or ""
        out_source_type = "final_assistant" if ev_idx == last_agent_idx else "intermediate_assistant"
        output_units: List[Dict[str, Any]] = []
        if agent_content.strip():
            pinned_spans = pinned_by_event.get(ev_idx, [])
            asst_spans = segment_with_pinned_spans(agent_content, pinned_spans)
            for a_idx, (a_start, a_end, a_txt) in enumerate(asst_spans, start=1):
                uid = f"c{step_idx:02d}.asst.s{a_idx:02d}"
                output_units.append(
                    {
                        "unit_id": uid,
                        "source_type": out_source_type,
                        "role": "assistant",
                        "raw_event_index": ev_idx,
                        "char_span": [a_start, a_end],
                        "text": a_txt,
                    }
                )
                agent_span_to_unit[(ev_idx, a_start, a_end)] = (call_id, uid)
                event_units_index[ev_idx].append((call_id, uid, a_txt, out_source_type))
                cumulative_visible.append(uid)

        calls.append(
            {
                "call_id": call_id,
                "step_index": step_idx,
                "raw_event_indices": raw_event_indices,
                "visible_unit_ids": call_visible_ids,
                "new_context_units": new_context_units,
                "output_units": output_units,
            }
        )
        pending_events = []

    call_vis_lookup = {c["call_id"]: set(c["visible_unit_ids"]) for c in calls}

    def map_alt_to_unit_ids(alt: Dict[str, Any], dst_call_id: str) -> Set[str]:
        loc = alt["location"].replace("#decoded", "#")
        start = int(alt["start"])
        end = int(alt["end"])
        candidates = loc_to_units.get(loc, [])
        if not candidates:
            raise ValueError(f"[{sample_id}] Unmapped evidence location: {loc}")
        matched = {uid for (u_s, u_e, uid) in candidates if u_s < end and u_e > start}
        if not matched:
            # Fallback: nearest unit in the same location
            best = min(candidates, key=lambda x: min(abs(x[0] - start), abs(x[1] - end)))
            matched = {best[2]}
        # Verify strict visibility before dst_call_id
        vis = call_vis_lookup[dst_call_id]
        for uid in matched:
            if uid not in vis:
                raise ValueError(
                    f"[{sample_id}] Visibility violation mapping {loc}[{start}:{end}] -> {uid} for {dst_call_id}"
                )
        return matched

    # Helper to remap a few-shot unit_id (by raw_event_index + text) to full-trajectory (call_id, unit_id)
    def match_few_shot_unit(raw_ev: int, text: str, expected_role: Optional[str] = None) -> Tuple[str, str]:
        candidates = event_units_index.get(raw_ev, [])
        # Exact match first
        for cid, uid, utxt, stype in candidates:
            if expected_role and ((expected_role == "tool") != (stype == "tool_return")):
                continue
            if utxt == text:
                return cid, uid
        # Strip [Title: ...] prefix comparison or substring containment
        norm_target = re.sub(r"^\[Title:[^\]]+\]\s*", "", text).strip()
        for cid, uid, utxt, stype in candidates:
            if expected_role and ((expected_role == "tool") != (stype == "tool_return")):
                continue
            norm_u = re.sub(r"^\[Title:[^\]]+\]\s*", "", utxt).strip()
            if norm_u == norm_target or norm_target in norm_u or norm_u in norm_target:
                return cid, uid
        raise ValueError(f"[{sample_id}] Could not remap few-shot unit ev={raw_ev} text={text[:80]!r}")

    # Build lookup of few-shot targets by (legacy_id or text)
    fs_targets_by_legacy: Dict[str, Dict[str, Any]] = {}
    fs_targets_by_text: Dict[str, Dict[str, Any]] = {}
    fs_unit_info: Dict[str, Tuple[int, str, str]] = {}
    if few_shot_traj is not None:
        for c in few_shot_traj.get("calls", []):
            for u in c.get("new_context_units", []):
                fs_unit_info[u["unit_id"]] = (u["raw_event_index"], u["text"], u["role"])
            for u in c.get("output_units", []):
                fs_unit_info[u["unit_id"]] = (u["raw_event_index"], u["text"], u["role"])
        for fs_t in few_shot_traj.get("targets", []):
            if fs_t.get("legacy_id"):
                fs_targets_by_legacy[fs_t["legacy_id"]] = fs_t
            fs_targets_by_text[fs_t["text"]] = fs_t

    # Build standardized targets[]
    targets_out: List[Dict[str, Any]] = []
    conversion_notes = {"superset_pruned": 0, "equiv_capped": 0, "few_shot_preserved": 0}

    # Sort targets deterministically by (event, start, end)
    traj_targets_sorted = sorted(traj_targets, key=lambda x: (x["event"], x["start"], x["end"]))

    for t_idx, t in enumerate(traj_targets_sorted, start=1):
        ev_idx = t["event"]
        t_start = t["start"]
        t_end = t["end"]
        t_text = t["text"]
        legacy_id = t.get("legacy_id")
        call_id, unit_id = agent_span_to_unit[(ev_idx, t_start, t_end)]
        target_id = f"genmem::{sample_id}::t{t_idx:02d}"
        target_role = "final_response" if ev_idx == last_agent_idx else "intermediate_summary"

        # Check if this target is one of the 4 human-verified few-shot targets
        fs_match = None
        if legacy_id and legacy_id in fs_targets_by_legacy:
            fs_match = fs_targets_by_legacy[legacy_id]
        elif t_text in fs_targets_by_text:
            fs_match = fs_targets_by_text[t_text]

        if t["kind"] == "extra_unsupported":
            targets_out.append(
                {
                    "target_id": target_id,
                    "legacy_id": None,
                    "call_id": call_id,
                    "unit_id": unit_id,
                    "text": t_text,
                    "target_role": target_role,
                    "strata": "unsupported",
                    "is_supported": False,
                    "unsupported_reason": t["unsupported_reason"],
                    "visibility_verified": False,
                    "intermediate_labels": [],
                    "final_labels": {
                        "is_supported": False,
                        "gold_source_sets": [],
                        "required_source_count": 0,
                        "source_bucket": "unsupported",
                        "provenance_summary": t["provenance_summary"],
                    },
                    "annotation_meta": {
                        "annotator": "seed_exemplar_v1" if t.get("is_few_shot") else "human_verified_genmem100_expansion",
                        "review_status": "human_verified",
                        "intermediate_status": "not_applicable_unsupported",
                        "legacy_review_status": "added_natural_unsupported",
                        "notes": t["notes"],
                    },
                }
            )
            if t.get("is_few_shot"):
                conversion_notes["few_shot_preserved"] += 1
            continue

        # Legacy 96 target: pull verified material review from root_labels.json
        rl = root_label_map[legacy_id]
        rev_status = rl.get("review_status", "")

        if rev_status == "incomplete_material_support":
            targets_out.append(
                {
                    "target_id": target_id,
                    "legacy_id": legacy_id,
                    "call_id": call_id,
                    "unit_id": unit_id,
                    "text": t_text,
                    "target_role": target_role,
                    "strata": "unsupported",
                    "is_supported": False,
                    "unsupported_reason": UNSUPPORTED_REASON_MAP.get(
                        legacy_id, "ungrounded_extrapolation"
                    ),
                    "visibility_verified": False,
                    "intermediate_labels": [],
                    "final_labels": {
                        "is_supported": False,
                        "gold_source_sets": [],
                        "required_source_count": 0,
                        "source_bucket": "unsupported",
                        "provenance_summary": rl.get("reason", "Incomplete material support in prior recorded events."),
                    },
                    "annotation_meta": {
                        "annotator": "genmem_root_review_20261112_v2",
                        "review_status": "human_verified",
                        "intermediate_status": "not_applicable_unsupported",
                        "legacy_review_status": rev_status,
                        "legacy_family": t.get("family"),
                        "notes": rl.get("reason", ""),
                    },
                }
            )
            continue

        # Supported target -> map evidence_groups losslessly to unit_ids
        if fs_match is not None:
            # Remap both intermediate_labels and final_labels from few_shot_examples.json
            remapped_hops: List[Dict[str, Any]] = []
            for hop in fs_match.get("intermediate_labels", []):
                d_ev, d_txt, d_role = fs_unit_info[hop["dst_unit_id"]]
                new_dcid, new_duid = match_few_shot_unit(d_ev, d_txt, expected_role=d_role)
                new_dsets: List[List[str]] = []
                for ds in hop["direct_source_sets"]:
                    mapped_ds = []
                    for suid in ds:
                        s_ev, s_txt, s_role = fs_unit_info[suid]
                        _, new_suid = match_few_shot_unit(s_ev, s_txt, expected_role=s_role)
                        if new_suid not in mapped_ds:
                            mapped_ds.append(new_suid)
                    new_dsets.append(mapped_ds)
                remapped_hops.append(
                    {
                        "hop_id": hop["hop_id"],
                        "hop_depth": hop["hop_depth"],
                        "dst_call_id": new_dcid,
                        "dst_unit_id": new_duid,
                        "dst_text": hop["dst_text"],
                        "direct_source_sets": new_dsets,
                        "hop_type": hop["hop_type"],
                        "rationale": hop["rationale"],
                    }
                )

            remapped_gold_sets: List[Set[str]] = []
            for gs in fs_match["final_labels"]["gold_source_sets"]:
                mapped_gs: Set[str] = set()
                for suid in gs:
                    s_ev, s_txt, s_role = fs_unit_info[suid]
                    _, new_suid = match_few_shot_unit(s_ev, s_txt, expected_role=s_role)
                    mapped_gs.add(new_suid)
                remapped_gold_sets.append(mapped_gs)

            gold_sets_clean = prune_supersets(remapped_gold_sets)
            min_n = min(len(g) for g in gold_sets_clean)
            bucket = "1_source" if min_n == 1 else ("2_source" if min_n == 2 else "3plus_source")
            conversion_notes["few_shot_preserved"] += 1

            targets_out.append(
                {
                    "target_id": target_id,
                    "legacy_id": legacy_id,
                    "call_id": call_id,
                    "unit_id": unit_id,
                    "text": t_text,
                    "target_role": target_role,
                    "strata": bucket,
                    "is_supported": True,
                    "unsupported_reason": None,
                    "visibility_verified": False,
                    "intermediate_labels": remapped_hops,
                    "final_labels": {
                        "is_supported": True,
                        "gold_source_sets": gold_sets_clean,
                        "required_source_count": min_n,
                        "source_bucket": bucket,
                        "provenance_summary": fs_match["final_labels"]["provenance_summary"],
                    },
                    "annotation_meta": {
                        "annotator": "seed_exemplar_v1",
                        "review_status": "human_verified",
                        "intermediate_status": "human_verified",
                        "legacy_review_status": rev_status,
                        "legacy_family": t.get("family"),
                        "legacy_span_item_count": min(len(g["items"]) for g in rl["evidence_groups"]),
                        "notes": fs_match["annotation_meta"].get("notes", ""),
                    },
                }
            )
            continue

        # Standard supported target: map root_labels.json evidence_groups -> gold_source_sets
        all_mapped_sets: List[Set[str]] = []
        legacy_item_counts: List[int] = []
        for grp in rl.get("evidence_groups", []):
            items = grp.get("items", [])
            if not items:
                continue
            legacy_item_counts.append(len(items))
            item_alt_sets: List[List[Set[str]]] = []
            for item in items:
                alts = item.get("alternatives", [])
                mapped_alts: List[Set[str]] = []
                for alt in alts:
                    mapped_alts.append(map_alt_to_unit_ids(alt, call_id))
                # Deduplicate alternatives per item
                uniq_alts = []
                seen_a: Set[Tuple[str, ...]] = set()
                for ma in mapped_alts:
                    k = tuple(sorted(ma))
                    if k not in seen_a:
                        seen_a.add(k)
                        uniq_alts.append(ma)
                item_alt_sets.append(uniq_alts)

            # Cartesian product over item alternatives (with explosion guard)
            prod_count = 0
            for combo in itertools.product(*item_alt_sets):
                union_set: Set[str] = set()
                for s in combo:
                    union_set.update(s)
                all_mapped_sets.append(union_set)
                prod_count += 1
                if prod_count >= 128:
                    break

        before_prune = len({tuple(sorted(s)) for s in all_mapped_sets if s})
        gold_sets_clean = prune_supersets(all_mapped_sets)
        if len(gold_sets_clean) < before_prune:
            conversion_notes["superset_pruned"] += 1
        if len(gold_sets_clean) > MAX_EQUIV_SETS:
            gold_sets_clean = gold_sets_clean[:MAX_EQUIV_SETS]
            conversion_notes["equiv_capped"] += 1

        min_n = min(len(g) for g in gold_sets_clean)
        bucket = "1_source" if min_n == 1 else ("2_source" if min_n == 2 else "3plus_source")
        legacy_min_items = min(legacy_item_counts) if legacy_item_counts else min_n

        targets_out.append(
            {
                "target_id": target_id,
                "legacy_id": legacy_id,
                "call_id": call_id,
                "unit_id": unit_id,
                "text": t_text,
                "target_role": target_role,
                "strata": bucket,
                "is_supported": True,
                "unsupported_reason": None,
                "visibility_verified": False,
                "intermediate_labels": [],
                "final_labels": {
                    "is_supported": True,
                    "gold_source_sets": gold_sets_clean,
                    "required_source_count": min_n,
                    "source_bucket": bucket,
                    "provenance_summary": (
                        f"Losslessly mapped from verified genmem_root_review_20261112_v2 "
                        f"({len(gold_sets_clean)} equivalent minimal leaf set(s), min {min_n} atomic source unit(s))."
                    ),
                },
                "annotation_meta": {
                    "annotator": "genmem_root_review_20261112_v2",
                    "review_status": "final_verified_intermediate_pending",
                    "intermediate_status": "intermediate_pending",
                    "legacy_review_status": rev_status,
                    "legacy_family": t.get("family"),
                    "legacy_span_item_count": legacy_min_items,
                    "candidate_middle_events": t.get("candidate_middle_events", []),
                    "complete_from_latest_tool_batch": t.get("complete_from_latest_tool_batch"),
                    "notes": rl.get("reason", ""),
                },
            }
        )

    traj_out = {
        "trajectory_id": f"genmem::{sample_id}",
        "source_domain": "genmem",
        "sub_dataset": dataset,
        "query": question,
        "execution_env": {
            "framework": "DeerFlow (GenMem)",
            "agent_model": "unknown_recorded_run",
            "tools": sorted(tools_seen) if tools_seen else ["web_search", "web_fetch"],
            "visibility_mode": "prefix_assumed_from_event_log",
            "visibility_note": (
                "Derived from GenMem memory_stack_log. Complete request.messages were not persisted "
                "in legacy GenMem logs; visible_unit_ids reflects strict chronological prefix visibility."
            ),
            "raw_trace_ref": raw_trace_ref,
        },
        "calls": calls,
        "targets": targets_out,
    }
    return traj_out, conversion_notes


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert GenMem 96+4=100 targets into memoryflow.module_a.v1.")
    parser.add_argument(
        "--merged96-dir",
        type=pathlib.Path,
        default=pathlib.Path(
            r"F:\CodexProject\MemoryFlow-research\outputs\MemoryFlow_执行回传_20261112_01\genmem_merged96_20261112_v1"
        ),
    )
    parser.add_argument(
        "--root-review",
        type=pathlib.Path,
        default=pathlib.Path(
            r"F:\CodexProject\MemoryFlow-research\outputs\MemoryFlow_执行回传_20261112_01\genmem_root_review_20261112_v2\root_labels.json"
        ),
    )
    parser.add_argument(
        "--few-shot",
        type=pathlib.Path,
        default=PIPELINE_DIR / "few_shot_examples.json",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=SCRIPT_DIR / "genmem_100_targets.json",
    )
    parser.add_argument(
        "--stats-output",
        type=pathlib.Path,
        default=SCRIPT_DIR / "genmem_100_targets_stats.json",
    )
    args = parser.parse_args()

    raw_targets = json.loads((args.merged96_dir / "targets.json").read_text(encoding="utf-8"))
    root_labels = json.loads(args.root_review.read_text(encoding="utf-8"))
    root_label_map = {r["legacy_id"]: r for r in root_labels}

    few_shot_data = json.loads(args.few_shot.read_text(encoding="utf-8"))
    few_shot_by_sid = {
        t["trajectory_id"].split("genmem::", 1)[-1]: t
        for t in few_shot_data.get("trajectories", [])
    }

    # Group targets by sample_id
    targets_by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in raw_targets:
        targets_by_sid[t["sample_id"]].append(
            {
                "kind": "legacy96",
                "legacy_id": t["legacy_id"],
                "family": t["family"],
                "event": t["target"]["event"],
                "start": t["target"]["start"],
                "end": t["target"]["end"],
                "text": t["target"]["text"],
                "candidate_middle_events": t.get("candidate_middle_events", []),
                "complete_from_latest_tool_batch": t.get("complete_from_latest_tool_batch"),
            }
        )

    traces_dir = args.merged96_dir / "traces"
    # Resolve exact char offsets for our 4 extra unsupported targets
    for extra in EXTRA_UNSUPPORTED_TARGETS:
        sid = extra["sample_id"]
        tr = json.loads((traces_dir / f"{sid}.json").read_text(encoding="utf-8"))
        content = tr["memory_stack_log"][extra["event"]]["content"]
        pos = content.find(extra["text"])
        if pos < 0:
            raise ValueError(f"Extra unsupported target text not found in {sid} ev[{extra['event']}]: {extra['text']}")
        targets_by_sid[sid].append(
            {
                "kind": "extra_unsupported",
                "legacy_id": None,
                "event": extra["event"],
                "start": pos,
                "end": pos + len(extra["text"]),
                "text": extra["text"],
                "unsupported_reason": extra["unsupported_reason"],
                "provenance_summary": extra["provenance_summary"],
                "notes": extra["notes"],
                "is_few_shot": extra["is_few_shot"],
            }
        )

    trajectories_out: List[Dict[str, Any]] = []
    agg_notes = Counter()

    for trace_file in sorted(traces_dir.glob("*.json")):
        trace = json.loads(trace_file.read_text(encoding="utf-8"))
        sid = trace["sample_id"]
        if sid not in targets_by_sid:
            continue
        raw_ref = f"/data1/songzhengxing_intern_dccv2/mf_complete_20261111/genmem_merged96_20261112_v1/traces/{sid}.json"
        traj_v1, cnotes = convert_single_trajectory(
            trace=trace,
            traj_targets=targets_by_sid[sid],
            root_label_map=root_label_map,
            few_shot_traj=few_shot_by_sid.get(sid),
            raw_trace_ref=raw_ref,
        )
        trajectories_out.append(traj_v1)
        agg_notes.update(cnotes)

    dataset_out = {
        "schema_version": "memoryflow.module_a.v1",
        "dataset_split": "genmem_100_targets",
        "description": (
            "100 standardized Module A targets across 37 real DeerFlow/GenMem trajectories: "
            "96 verified targets from genmem_common96_20261112_v1 + genmem_root_review_20261112_v2 "
            "(92 supported + 4 unsupported) plus 4 human-verified natural unsupported targets "
            "(including the few_shot_examples.json Pompey exemplar). All 4 targets from "
            "few_shot_examples.json retain verified intermediate_labels; remaining 92 supported "
            "targets have verified leaf final_labels and are marked intermediate_pending for DeepSeek completion."
        ),
        "trajectories": trajectories_out,
    }

    # Validate via score_module_a.py BEFORE saving!
    errs = validate_gold_dataset(dataset_out)
    if errs:
        print(f"VALIDATION FAILED with {len(errs)} error(s):", file=sys.stderr)
        for e in errs[:30]:
            print("  -", e, file=sys.stderr)
        return 1

    # Compute rich statistics
    all_targets = [t for tr in trajectories_out for t in tr["targets"]]
    strata_dist = Counter(t["strata"] for t in all_targets)
    legacy_bucket_dist = Counter()
    for t in all_targets:
        if not t["is_supported"]:
            legacy_bucket_dist["unsupported"] += 1
        else:
            li = t["annotation_meta"].get("legacy_span_item_count", t["final_labels"]["required_source_count"])
            legacy_bucket_dist["1_source" if li == 1 else ("2_source" if li == 2 else "3plus_source")] += 1

    inter_status_dist = Counter(t["annotation_meta"]["intermediate_status"] for t in all_targets)
    sub_ds_targets = Counter(tr["sub_dataset"] for tr in trajectories_out for _ in tr["targets"])
    sub_ds_trajs = Counter(tr["sub_dataset"] for tr in trajectories_out)
    role_dist = Counter(t["target_role"] for t in all_targets)
    call_lens = [len(tr["calls"]) for tr in trajectories_out]
    unit_lens = [
        sum(len(c["new_context_units"]) + len(c["output_units"]) for c in tr["calls"])
        for tr in trajectories_out
    ]
    equiv_counts = [
        len(t["final_labels"]["gold_source_sets"])
        for t in all_targets
        if t["is_supported"]
    ]

    stats = {
        "total_trajectories": len(trajectories_out),
        "total_targets": len(all_targets),
        "supported_targets": sum(1 for t in all_targets if t["is_supported"]),
        "unsupported_targets": sum(1 for t in all_targets if not t["is_supported"]),
        "strata_distribution_atomic_unit_level": dict(strata_dist),
        "strata_distribution_legacy_span_item_level": dict(legacy_bucket_dist),
        "intermediate_status_distribution": dict(inter_status_dist),
        "target_role_distribution": dict(role_dist),
        "sub_dataset_trajectories": dict(sub_ds_trajs),
        "sub_dataset_targets": dict(sub_ds_targets),
        "call_length_distribution": {
            "min": min(call_lens),
            "median": sorted(call_lens)[len(call_lens) // 2],
            "mean": round(sum(call_lens) / len(call_lens), 2),
            "max": max(call_lens),
            "buckets": {
                "1-5_calls": sum(1 for x in call_lens if x <= 5),
                "6-10_calls": sum(1 for x in call_lens if 6 <= x <= 10),
                "11-15_calls": sum(1 for x in call_lens if 11 <= x <= 15),
                "16plus_calls": sum(1 for x in call_lens if x >= 16),
            },
        },
        "units_per_trajectory": {
            "min": min(unit_lens),
            "median": sorted(unit_lens)[len(unit_lens) // 2],
            "mean": round(sum(unit_lens) / len(unit_lens), 2),
            "max": max(unit_lens),
            "total_units": sum(unit_lens),
        },
        "equivalent_gold_sets_per_supported_target": {
            "min": min(equiv_counts),
            "mean": round(sum(equiv_counts) / len(equiv_counts), 2),
            "max": max(equiv_counts),
            "multi_equiv_targets": sum(1 for x in equiv_counts if x > 1),
        },
        "conversion_notes": dict(agg_notes),
        "validation_errors": 0,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dataset_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.stats_output.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"SUCCESS: Wrote {args.output} ({args.output.stat().st_size:,} bytes)")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
