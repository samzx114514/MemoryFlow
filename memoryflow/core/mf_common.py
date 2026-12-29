#!/usr/bin/env python3
"""Shared utilities for Wave 1 Main 350-Target Benchmark (strictly isolated under mf_main_350_20261219)."""
from __future__ import annotations

import bisect
import copy
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

LEAF_SOURCE_TYPES = {"tool_return", "user_query"}
BASE_DIR = Path("/data1/songzhengxing_intern_dccv2/mf_main_350_20261219")
DATA_DIR = BASE_DIR / "data"
SCRIPTS_DIR = BASE_DIR / "scripts"
PRED_DIR = BASE_DIR / "predictions"
SCORES_DIR = BASE_DIR / "scores"
LOGS_DIR = BASE_DIR / "logs"
SCORER_PATH = SCRIPTS_DIR / "score_module_a.py"

DR2_TAG_RE = re.compile(r"\[S\d+(?:,\s*S\d+)*\]|[(（]m\d+[^)）]*[)）]")


def strip_dr2_citation_tags(text: str) -> str:
    """Regex-strip [S#] and (m#...) citation tags at inference time only."""
    cleaned = DR2_TAG_RE.sub("", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([,.;:!?，。；：！？])", r"\1", cleaned)
    return cleaned.strip() or text


def load_dataset(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def index_trajectory(traj: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, str]]:
    unit_map: Dict[str, Dict[str, Any]] = {}
    call_map: Dict[str, Dict[str, Any]] = {}
    unit_to_call: Dict[str, str] = {}
    for call in traj.get("calls", []):
        cid = call["call_id"]
        call_map[cid] = call
        for u in call.get("new_context_units", []):
            unit_map[u["unit_id"]] = u
            unit_to_call[u["unit_id"]] = cid
        for u in call.get("output_units", []):
            unit_map[u["unit_id"]] = u
            unit_to_call[u["unit_id"]] = cid
    return unit_map, call_map, unit_to_call


def get_visible_candidates(
    traj: Dict[str, Any],
    call_id: str,
    unit_map: Dict[str, Dict[str, Any]],
    call_map: Dict[str, Dict[str, Any]],
    *,
    leaves_only: bool = True,
) -> List[Dict[str, Any]]:
    call = call_map[call_id]
    out: List[Dict[str, Any]] = []
    for uid in call.get("visible_unit_ids", []):
        u = unit_map.get(uid)
        if u is None:
            continue
        if leaves_only and u.get("source_type") not in LEAF_SOURCE_TYPES:
            continue
        out.append(u)
    return out


def rank_score_dict(scores: Mapping[str, float]) -> List[Tuple[str, float]]:
    items = [(uid, float(sc)) for uid, sc in scores.items() if math.isfinite(float(sc))]
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    return items


def build_call_prompt_and_spans(
    traj: Dict[str, Any],
    call_id: str,
    unit_map: Dict[str, Dict[str, Any]],
    call_map: Dict[str, Dict[str, Any]],
    tokenizer: Any,
    strip_target_unit_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """
    Bit-exact faithful TITO chat-template replay matching common_v1.py,
    with O(N log L) bisect offset mapping for fast 75K-token calls.
    """
    call = call_map[call_id]
    vis_ids: List[str] = list(call.get("visible_unit_ids", []))
    out_units: List[Dict[str, Any]] = list(call.get("output_units", []))

    prefix_header = "You are a helpful research assistant. Answer based on the conversation and tool outputs below.\n\n"
    context_parts: List[str] = []
    unit_char_spans: Dict[str, Tuple[int, int]] = {}
    cursor = len(prefix_header)
    for uid in vis_ids:
        u = unit_map.get(uid)
        if u is None:
            continue
        role_tag = f"[{u.get('role', 'tool')}] "
        text = u.get("text", "")
        if context_parts:
            sep = "\n"
            context_parts.append(sep)
            cursor += len(sep)
        context_parts.append(role_tag)
        cursor += len(role_tag)
        start = cursor
        context_parts.append(text)
        cursor += len(text)
        unit_char_spans[uid] = (start, cursor)
    user_content = prefix_header + "".join(context_parts)

    asst_parts: List[str] = []
    out_char_spans: Dict[str, Tuple[int, int]] = {}
    acursor = 0
    for u in out_units:
        text = u.get("text", "")
        if strip_target_unit_ids and u["unit_id"] in strip_target_unit_ids:
            text = strip_dr2_citation_tags(text)
        if asst_parts:
            sep = " "
            asst_parts.append(sep)
            acursor += len(sep)
        start = acursor
        asst_parts.append(text)
        acursor += len(text)
        out_char_spans[u["unit_id"]] = (start, acursor)
    asst_content = "".join(asst_parts)

    messages_prompt = [{"role": "user", "content": user_content}]
    # Note: for Qwen3, enable_thinking=False avoids injecting empty <think>\n\n</think> if unsupported,
    # Wait: check if apply_chat_template without extra kwargs works consistently; Qwen3 default adds <think>\n?
    # Let's check: in common_v1.py, apply_chat_template(messages_prompt, tokenize=False, add_generation_prompt=True) is used.
    # For Qwen3-8B, disable thinking tag ONLY if kwarg supported? Actually let's check both!
    # Wait: in opt_v2, Qwen3 used standard chat template (assistant turn begins right after <|im_start|>assistant\n).
    # Using enable_thinking=False on Qwen3 puts empty <think></think> whereas default puts nothing until generation!
    # Wait: we will verify Qwen3 apply_chat_template output; default add_generation_prompt=True ends with "<|im_start|>assistant\n".
    prompt_str = tokenizer.apply_chat_template(
        messages_prompt, tokenize=False, add_generation_prompt=True
    )
    user_offset = prompt_str.find(user_content)
    if user_offset < 0:
        raise RuntimeError("Failed to locate user_content inside chat template.")

    full_str = prompt_str + asst_content
    asst_offset = len(prompt_str)

    enc = tokenizer(full_str, add_special_tokens=False, return_offsets_mapping=True)
    input_ids: List[int] = enc["input_ids"]
    offsets: List[Tuple[int, int]] = enc["offset_mapping"]

    starts = [o[0] for o in offsets]
    ends = [o[1] for o in offsets]
    is_mono = all(starts[i] <= starts[i + 1] and ends[i] <= ends[i + 1] for i in range(len(offsets) - 1))

    def char_to_tok_range(c_start: int, c_end: int) -> Tuple[int, int]:
        if c_end <= c_start:
            return (0, 0)
        if is_mono:
            t_start = bisect.bisect_right(ends, c_start)
            t_end = bisect.bisect_left(starts, c_end)
            if t_start >= t_end:
                return (0, 0)
            return (t_start, t_end)
        t_start = None
        t_end = None
        for idx, (a, b) in enumerate(offsets):
            if b <= c_start:
                continue
            if a >= c_end:
                break
            if t_start is None:
                t_start = idx
            t_end = idx + 1
        if t_start is None or t_end is None:
            return (0, 0)
        return (t_start, t_end)

    source_token_ranges: Dict[str, Tuple[int, int]] = {}
    for uid, (cs, ce) in unit_char_spans.items():
        source_token_ranges[uid] = char_to_tok_range(user_offset + cs, user_offset + ce)

    output_token_ranges: Dict[str, Tuple[int, int]] = {}
    for uid, (cs, ce) in out_char_spans.items():
        output_token_ranges[uid] = char_to_tok_range(asst_offset + cs, asst_offset + ce)

    prompt_tok_len = bisect.bisect_left(starts, asst_offset) if is_mono else len(tokenizer(prompt_str, add_special_tokens=False)["input_ids"])
    return {
        "input_ids": input_ids,
        "prompt_tok_len": prompt_tok_len,
        "visible_unit_ids": [uid for uid in vis_ids if uid in unit_char_spans],
        "source_token_ranges": source_token_ranges,
        "output_token_ranges": output_token_ranges,
    }


def trace_forest(
    root_unit_id: str,
    root_call_id: str,
    unit_map: Dict[str, Dict[str, Any]],
    unit_to_call: Dict[str, str],
    local_scorer: Callable[[str, str], Dict[str, float]],
    *,
    hop_top_k: int = 8,
    hop_rel_floor: float = 0.25,
    max_depth: int = 12,
    leaf_top_k: int = 10,
    leaf_cum_mass: Optional[float] = 0.90,
    leaf_rel_max: Optional[float] = 0.10,
    min_branch_mass: float = 0.0,
) -> Dict[str, Any]:
    """Unified MemoryFlow M2 Decoupled Forest Tracker (Wide DAG Exploration + Leaf Refinement)."""
    leaf_scores: Dict[str, float] = {}
    intermediate_hops: List[Dict[str, Any]] = []
    queue: deque[Tuple[str, str, float, int]] = deque([(root_unit_id, root_call_id, 1.0, 0)])
    expanded: Set[str] = set()

    while queue:
        dst_uid, dst_cid, mass, depth = queue.popleft()
        if dst_uid in expanded or depth >= max_depth or (depth > 0 and mass < min_branch_mass):
            continue
        expanded.add(dst_uid)

        raw_scores = local_scorer(dst_uid, dst_cid)
        pos_items = [(u, max(0.0, float(s))) for u, s in raw_scores.items() if u != dst_uid and math.isfinite(float(s))]
        pos_items = [(u, s) for u, s in pos_items if s > 0.0]
        if not pos_items:
            finite = [(u, float(s)) for u, s in raw_scores.items() if u != dst_uid and math.isfinite(float(s))]
            if not finite:
                continue
            finite.sort(key=lambda kv: (-kv[1], kv[0]))
            top_f = finite[:hop_top_k]
            mn = min(s for _, s in top_f)
            pos_items = [(u, s - mn + 1e-6) for u, s in top_f]

        pos_items.sort(key=lambda kv: (-kv[1], kv[0]))
        top_score = pos_items[0][1]
        selected = [
            (u, s) for u, s in pos_items[:hop_top_k]
            if s >= hop_rel_floor * top_score
        ]
        if not selected:
            selected = pos_items[:1]

        denom = sum(s for _, s in selected)
        norm_edges = [(u, s / denom) for u, s in selected]

        intermediate_hops.append({
            "dst_unit_id": dst_uid,
            "dst_call_id": dst_cid,
            "predicted_sources": [{"unit_id": u, "score": round(w, 6)} for u, w in norm_edges],
        })

        for src_uid, w in norm_edges:
            u_obj = unit_map.get(src_uid)
            if u_obj is None:
                continue
            contrib = mass * w
            if u_obj.get("source_type") in LEAF_SOURCE_TYPES:
                leaf_scores[src_uid] = leaf_scores.get(src_uid, 0.0) + contrib
            else:
                src_cid = unit_to_call.get(src_uid)
                if src_cid is not None and src_uid not in expanded:
                    queue.append((src_uid, src_cid, contrib, depth + 1))

    ranked_leaves = rank_score_dict(leaf_scores)
    if ranked_leaves and (leaf_cum_mass is not None or leaf_rel_max is not None):
        total = sum(s for _, s in ranked_leaves)
        top_s = ranked_leaves[0][1]
        kept: List[Tuple[str, float]] = []
        cum = 0.0
        for u, s in ranked_leaves[:leaf_top_k]:
            if leaf_rel_max is not None and kept and s < leaf_rel_max * top_s:
                continue
            kept.append((u, s))
            cum += s / max(total, 1e-12)
            if leaf_cum_mass is not None and cum >= leaf_cum_mass:
                break
        final_ranked = kept
    else:
        final_ranked = ranked_leaves[:leaf_top_k]

    return {
        "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in final_ranked],
        "all_leaf_scores": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked_leaves],
        "intermediate_predicted_hops": intermediate_hops,
    }


def make_yarn_rotary_emb(model, factor: float = 4.0, max_pos: int = 131072, orig_max_pos: int = 32768):
    """Build a YaRN rotary embedding module for safe >32K/40K inference without mutating native weights."""
    cfg_y = copy.deepcopy(model.config)
    cfg_y.max_position_embeddings = max_pos
    cfg_y.rope_scaling = {
        "rope_type": "yarn",
        "factor": factor,
        "original_max_position_embeddings": orig_max_pos,
    }
    if cfg_y.model_type == "qwen2":
        from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
        rot = Qwen2RotaryEmbedding(config=cfg_y)
    elif cfg_y.model_type == "qwen3":
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
        rot = Qwen3RotaryEmbedding(config=cfg_y)
    else:
        raise ValueError(f"Unsupported model_type for YaRN: {cfg_y.model_type}")
    return rot.to(next(model.parameters()).device)


def compute_oproj_sha256(model) -> str:
    h = hashlib.sha256()
    for layer in model.model.layers:
        w = layer.self_attn.o_proj.weight.detach().float().cpu().numpy().tobytes()
        h.update(w)
    return h.hexdigest()


def run_scorer(gold_path: str | Path, pred_path: str | Path, out_json: Optional[str | Path] = None) -> Dict[str, Any]:
    if str(SCORER_PATH.parent) not in sys.path:
        sys.path.insert(0, str(SCORER_PATH.parent))
    import score_module_a  # type: ignore

    gold = score_module_a.load_json(Path(gold_path))
    pred = score_module_a.load_json(Path(pred_path))
    report = score_module_a.evaluate(gold, pred)
    if out_json is not None:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def score_module_b_subdomains(gold_path: str | Path, pred_path: str | Path) -> Dict[str, Any]:
    """Score Module B predictions broken down by 3 source_domains and 4 sub-benchmark cohorts."""
    if str(SCORER_PATH.parent) not in sys.path:
        sys.path.insert(0, str(SCORER_PATH.parent))
    import score_module_a  # type: ignore

    gold = score_module_a.load_json(Path(gold_path))
    pred = score_module_a.load_json(Path(pred_path))

    def cohort_of(traj: Dict[str, Any]) -> str:
        sub = traj.get("sub_dataset", "")
        if "swe_agent" in sub:
            return "SWE-agent (TraceElephant)"
        if "swebenchpro" in sub:
            return "SWE-bench Pro"
        if "tau2" in sub:
            return "Tau2 (Airline+Retail)"
        if "theagentcompany" in sub:
            return "TheAgentCompany (Enterprise)"
        return traj.get("source_domain", "unknown")

    by_cohort: Dict[str, List[Dict[str, Any]]] = {}
    for traj in gold.get("trajectories", []):
        by_cohort.setdefault(cohort_of(traj), []).append(traj)

    out = {}
    for cname, trajs in sorted(by_cohort.items()):
        sub_gold = {"trajectories": trajs}
        rep = score_module_a.evaluate(sub_gold, pred)
        out[cname] = {
            "counts": rep["counts"],
            "final_metrics": rep["final_metrics"],
            "intermediate_metrics": rep["intermediate_metrics"],
            "unsupported_metrics": rep["unsupported_metrics"],
        }
    return out


def format_brief_line(label: str, rep: Dict[str, Any]) -> str:
    fm = rep["final_metrics"]["overall_supported"]
    fb = rep["final_metrics"]["by_source_bucket"]
    im = rep["intermediate_metrics"]["overall"]
    um = rep["unsupported_metrics"]
    inter_s = ""
    if im.get("target_count", 0) > 0:
        inter_s = f" | HopF1={im['micro_edge_f1']*100:.2f}% PathC={im['path_completeness']*100:.2f}%"
    ur = um.get("unsupported_rejection_rate")
    fa = um.get("false_abstention_rate_on_supported")
    ur_s = f"{ur*100:.1f}%" if ur is not None else "N/A"
    fa_s = f"{fa*100:.1f}%" if fa is not None else "N/A"
    return (
        f"[{label}] P={fm['macro_precision']*100:.2f}% R={fm['macro_recall']*100:.2f}% "
        f"F1={fm['macro_f1']*100:.2f}% Avg#={fm['avg_pred_sources']:.2f} | "
        f"C@5={fm['complete_at_k']['@5']*100:.2f}% C@10={fm['complete_at_k']['@10']*100:.2f}% "
        f"(1s={fb['1_source'].get('complete_at_k',{}).get('@10',0)*100:.1f}%/"
        f"2s={fb['2_source'].get('complete_at_k',{}).get('@10',0)*100:.1f}%/"
        f"3+s={fb['3plus_source'].get('complete_at_k',{}).get('@10',0)*100:.1f}%)"
        f"{inter_s} | UR={ur_s} FA={fa_s}"
    )


def check_gpu_idle_or_fail(gpu_index: Optional[int] = None, min_free_gib: float = 40.0, max_util: int = 5) -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        text=True,
    ).strip()
    uuids = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        text=True,
    )
    idx_to_uuid = {}
    for line in uuids.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2:
            idx_to_uuid[int(parts[0])] = parts[1]
    busy_uuids = set()
    if apps:
        for line in apps.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if parts and parts[0]:
                busy_uuids.add(parts[0])
    candidates = []
    for line in out.strip().splitlines():
        idx_s, free_s, util_s = [p.strip() for p in line.split(",")]
        idx = int(idx_s)
        free_gib = float(free_s) / 1024.0
        util = int(util_s)
        has_app = idx_to_uuid.get(idx) in busy_uuids
        if free_gib >= min_free_gib and util <= max_util and not has_app:
            candidates.append((free_gib, idx))
    if gpu_index is not None:
        for _, idx in candidates:
            if idx == gpu_index:
                return idx
        raise RuntimeError(f"Requested GPU {gpu_index} is NOT strictly idle.")
    if not candidates:
        raise RuntimeError("No strictly idle GPU available.")
    candidates.sort(reverse=True)
    return candidates[0][1]
