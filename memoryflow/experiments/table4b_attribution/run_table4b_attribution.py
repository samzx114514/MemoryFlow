#!/usr/bin/env python3
"""
Table 4b Runner: Downstream Multi-Agent Failure Attribution Adapter on Module B (94 Trajectories).

Strict Zero-Leakage Protocol:
  - Phase 1 (Terminal-Rooted Provenance Extraction):
      Reads ONLY blind `table4b_94_eval_spec.json` (zero gold failure labels!).
      Every method is rooted strictly at `calls[-1]` (`terminal_call_id`):
        * MemoryFlow (Qwen2.5-7B-Instruct, frozen 5 cross-role heads + M2 Decoupled Forest)
        * AT2        (Qwen2.5-7B-Instruct, frozen 784-head LinearScoreEstimator + M2 Forest) [optional via --skip-at2]
        * BM25       (CPU GroupBM25 + mixed_v1_tokenize + M2 Forest)
        * Recency    (CPU Last-K window matched to exact call budget)
  - Phase 2 (Intrinsic Subtree Recall Check, Pure CPU):
      Measures Root-Cause Call Recall (@0 exact and +-1 call) of `gold_error_call_idx`
      inside each method's compressed subtree at matched call/token compression budgets.
  - Phase 3 (End-to-End Fixed-Judge Failure Attribution):
      Feeds the EXACT SAME fixed open-weight judge (default `/data/Qwen/Qwen3-14B` via vLLM 0.18.0
      or HF transformers fallback) 5 input regimes:
        `full`, `recency`, `bm25`, `at2`, `memoryflow`
      Reports Exact @0, +-1 Call, +-3 Call, MAE (calls), Input Tokens & % Compression,
      and Judge Wall-Clock Latency overall (94) and per cohort (B1a 27 / B1b 27 / B2 40).

Pre-Flight Safety:
  - `--dry-run-cpu` forces `CUDA_VISIBLE_DEVICES=""` (ZERO GPU allocation) and runs:
      * Full CPU Phase 1 for `recency` + `bm25` on all 94 trajectories
      * Phase 2 CPU intrinsic recall report for `recency` vs `bm25`
      * Exact judge-tokenizer prompt & token-budget audit across all 94 trajectories
      * Parser & metric unit verification
  - GPU modes (`--phase all|extract|judge` without `--dry-run-cpu`) run `check_gpu_idle_or_fail`
    BEFORE touching CUDA, aborting cleanly if the target GPU has active compute processes or low VRAM.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

# Default server paths (overridable via CLI flags)
DEFAULT_BASE_DIR = Path("/data1/songzhengxing_intern_dccv2/mf_table4b_20261219")
DEFAULT_MF_SCRIPTS_DIR = Path("/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/scripts")
DEFAULT_VLLM_PYTHON = Path("/data2/xyf/conda_envs/xuyf/vllm_hook_env/bin/python3")
DEFAULT_JUDGE_MODEL = "/data/Qwen/Qwen3-14B"
DEFAULT_QWEN25_MODEL = "/data2/pkuiti/songzhengxing_intern/model/Qwen2.5-7B-Instruct"
DEFAULT_AT2_WEIGHTS = "/data1/songzhengxing_intern_dccv2/mf_baselines_20261212/cache/at2-qwen2.5-7b-instruct/score_estimator.pt"

LEAF_SOURCE_TYPES = {"tool_return", "user_query"}
COHORT_ORDER = [
    "B1a_traceelephant_swe",
    "B1b_trajerrbench_swepro",
    "B2_trajerrbench_tau2",
]
COHORT_LABELS = {
    "B1a_traceelephant_swe": "TraceElephant SWE (27)",
    "B1b_trajerrbench_swepro": "TrajErrBench SWE-Pro (27)",
    "B2_trajerrbench_tau2": "TrajErrBench Tau2 (40)",
}

# BM25 constants (exact match to Wave 1 run_bm25_wave1.py)
BM25_K1 = 1.2
BM25_B = 0.75


# ---------------------------------------------------------------------------
# Pre-Flight GPU Guard (Never allocates CUDA memory)
# ---------------------------------------------------------------------------

def check_gpu_idle_or_fail(
    gpu_index: int,
    min_free_gib: float = 55.0,
    max_util: int = 5,
    retries: int = 1,
    retry_sleep_sec: float = 1.5,
) -> int:
    """Strictly verify target GPU has zero compute apps, low util, and >= min_free_gib free."""
    last_err: Optional[str] = None
    for attempt in range(max(1, retries)):
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        )
        apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"],
            text=True,
        ).strip()
        uuids = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            text=True,
        )
        idx_to_uuid: Dict[int, str] = {}
        for line in uuids.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2:
                idx_to_uuid[int(parts[0])] = parts[1]

        busy_map: Dict[str, List[str]] = defaultdict(list)
        if apps:
            for line in apps.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if parts and parts[0]:
                    busy_map[parts[0]].append(line.strip())

        found = False
        for line in out.strip().splitlines():
            idx_s, free_s, util_s = [p.strip() for p in line.split(",")]
            idx = int(idx_s)
            if idx != gpu_index:
                continue
            found = True
            free_gib = float(free_s) / 1024.0
            util = int(util_s)
            uuid = idx_to_uuid.get(idx, "")
            active_apps = busy_map.get(uuid, [])
            if not active_apps and free_gib >= min_free_gib and util <= max_util:
                print(
                    f"[GPU GUARD PASS] GPU {gpu_index} is strictly idle: free={free_gib:.1f} GiB, util={util}%, apps=0",
                    flush=True,
                )
                return gpu_index
            last_err = (
                f"GPU {gpu_index} is NOT strictly idle! free={free_gib:.1f} GiB (need >={min_free_gib}), "
                f"util={util}% (need <={max_util}%), active_apps={active_apps}"
            )
            break
        if not found:
            raise RuntimeError(f"Requested GPU {gpu_index} not found in nvidia-smi output.")
        if attempt + 1 < retries:
            time.sleep(retry_sleep_sec)
    raise RuntimeError(last_err or f"GPU {gpu_index} guard failed.")


# ---------------------------------------------------------------------------
# Trajectory Indexing & Wave-1 Exact BM25
# ---------------------------------------------------------------------------

def index_trajectory(traj: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, str], Dict[str, int]]:
    unit_map: Dict[str, Dict[str, Any]] = {}
    call_map: Dict[str, Dict[str, Any]] = {}
    unit_to_call: Dict[str, str] = {}
    call_id_to_idx: Dict[str, int] = {}
    for call in traj.get("calls", []):
        cid = call["call_id"]
        cidx = int(call["step_index"])
        call_map[cid] = call
        call_id_to_idx[cid] = cidx
        for u in call.get("new_context_units", []):
            unit_map[u["unit_id"]] = u
            unit_to_call[u["unit_id"]] = cid
        for u in call.get("output_units", []):
            unit_map[u["unit_id"]] = u
            unit_to_call[u["unit_id"]] = cid
    return unit_map, call_map, unit_to_call, call_id_to_idx


def mixed_v1_tokenize(text: str) -> List[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    tokens: List[str] = []
    for match in re.finditer(r"[a-z0-9]+|[\u3400-\u9fff]+", normalized):
        span = match.group(0)
        if "\u3400" <= span[0] <= "\u9fff":
            tokens.extend(span)
            tokens.extend(span[i : i + 2] for i in range(len(span) - 1))
        else:
            tokens.append(span)
    return tokens


class GroupBM25:
    def __init__(self, documents: Mapping[str, str]) -> None:
        self._tf = {sid: Counter(mixed_v1_tokenize(txt)) for sid, txt in documents.items()}
        self._len = {sid: sum(c.values()) for sid, c in self._tf.items()}
        self._avg_len = max(sum(self._len.values()) / max(len(self._len), 1), 1e-12)
        df: Counter[str] = Counter()
        for c in self._tf.values():
            df.update(c.keys())
        n = len(documents)
        self._idf = {
            tok: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def score(self, query: str) -> Dict[str, float]:
        q_terms = set(mixed_v1_tokenize(query))
        out: Dict[str, float] = {}
        for sid, tf in self._tf.items():
            norm = BM25_K1 * (1.0 - BM25_B + BM25_B * self._len[sid] / self._avg_len)
            out[sid] = sum(
                self._idf[tok] * (freq * (BM25_K1 + 1.0) / (freq + norm))
                for tok in q_terms
                if (freq := tf.get(tok, 0))
            )
        return out


# ---------------------------------------------------------------------------
# Terminal-Rooted Call-Level M2 Decoupled Forest Aggregation
# ---------------------------------------------------------------------------

def trace_terminal_call_forest(
    traj: Dict[str, Any],
    unit_map: Dict[str, Dict[str, Any]],
    unit_to_call: Dict[str, str],
    call_id_to_idx: Dict[str, int],
    root_scores: Dict[str, float],
    local_scorer: Callable[[str, str], Dict[str, float]],
    *,
    hop_top_k: int = 8,
    hop_rel_floor: float = 0.25,
    max_depth: int = 12,
    min_branch_mass: float = 0.0,
) -> Dict[str, Any]:
    """
    Strictly terminal-rooted (calls[-1]) M2 Decoupled Forest BFS that aggregates
    both leaf and intermediate propagated causal mass onto upstream calls (1..N-1).

    Returns:
      - ranked_upstream_calls: list of ALL upstream call indices (1..N-1) sorted descending by causal score
      - call_scores: dict[str(call_idx) -> float]
      - forest_active_calls: sorted list of upstream call indices visited by the pruned forest BFS
      - causal_edges: top aggregated (src_call_idx, dst_call_idx, mass) edges
      - expanded_units: count of expanded intermediate units
    """
    n_calls = int(traj["num_calls"])
    term_cid = traj["terminal_call_id"]
    root_sentinel = f"__TERMINAL_ROOT__::{term_cid}"

    call_mass: Dict[int, float] = defaultdict(float)
    edge_mass: Dict[Tuple[int, int], float] = defaultdict(float)
    active_calls: Set[int] = set()

    # Direct terminal attention/similarity fallback over all upstream calls (used ONLY as 1e-6 tie-breaker
    # so ranking is strictly total over all 1..N-1 calls even when requested budget K > len(active_calls))
    direct_call_score: Dict[int, float] = defaultdict(float)
    for uid, sc in root_scores.items():
        if not math.isfinite(float(sc)):
            continue
        cid = unit_to_call.get(uid)
        if cid is None:
            continue
        cidx = call_id_to_idx[cid]
        if cidx < n_calls:
            direct_call_score[cidx] += max(0.0, float(sc))

    queue: deque[Tuple[str, str, float, int]] = deque([(root_sentinel, term_cid, 1.0, 0)])
    expanded: Set[str] = set()

    while queue:
        dst_uid, dst_cid, mass, depth = queue.popleft()
        if dst_uid in expanded or depth >= max_depth or (depth > 0 and mass < min_branch_mass):
            continue
        expanded.add(dst_uid)

        raw_scores = root_scores if depth == 0 else local_scorer(dst_uid, dst_cid)
        dst_cidx = call_id_to_idx[dst_cid]

        pos_items = [
            (u, max(0.0, float(s)))
            for u, s in raw_scores.items()
            if u != dst_uid and math.isfinite(float(s))
        ]
        pos_items = [(u, s) for u, s in pos_items if s > 0.0]
        if not pos_items:
            finite = [
                (u, float(s))
                for u, s in raw_scores.items()
                if u != dst_uid and math.isfinite(float(s))
            ]
            if not finite:
                continue
            finite.sort(key=lambda kv: (-kv[1], kv[0]))
            top_f = finite[:hop_top_k]
            mn = min(s for _, s in top_f)
            pos_items = [(u, s - mn + 1e-6) for u, s in top_f]

        pos_items.sort(key=lambda kv: (-kv[1], kv[0]))
        top_score = pos_items[0][1]
        selected = [(u, s) for u, s in pos_items[:hop_top_k] if s >= hop_rel_floor * top_score]
        if not selected:
            selected = pos_items[:1]

        denom = sum(s for _, s in selected) or 1.0
        for src_uid, s in selected:
            src_u = unit_map.get(src_uid)
            src_cid = unit_to_call.get(src_uid)
            if src_u is None or src_cid is None:
                continue
            src_cidx = call_id_to_idx[src_cid]
            w = mass * (s / denom)
            if src_cidx < n_calls:
                call_mass[src_cidx] += w
                active_calls.add(src_cidx)
                if src_cidx < dst_cidx:
                    edge_mass[(src_cidx, dst_cidx)] += w
            # Continue BFS backwards through intermediate assistant units in strictly earlier calls
            if src_u.get("source_type") not in LEAF_SOURCE_TYPES and src_cidx < dst_cidx:
                if src_uid not in expanded:
                    queue.append((src_uid, src_cid, w, depth + 1))

    # Build total ranking over all upstream calls 1..N-1
    max_direct = max(direct_call_score.values(), default=1.0) or 1.0
    combined_scores: Dict[int, float] = {}
    for cidx in range(1, n_calls):
        combined_scores[cidx] = call_mass.get(cidx, 0.0) + 1e-6 * (direct_call_score.get(cidx, 0.0) / max_direct)

    ranked_upstream = sorted(range(1, n_calls), key=lambda c: (-combined_scores[c], -c))
    top_edges = sorted(edge_mass.items(), key=lambda kv: (-kv[1], kv[0]))[:25]

    return {
        "ranked_upstream_calls": ranked_upstream,
        "call_scores": {str(c): round(combined_scores[c], 8) for c in range(1, n_calls)},
        "forest_active_calls": sorted(active_calls),
        "forest_active_count": len(active_calls),
        "expanded_units": len(expanded) - 1,
        "causal_edges": [
            {"src_call": src, "dst_call": dst, "mass": round(m, 6)}
            for (src, dst), m in top_edges
        ],
    }


# ---------------------------------------------------------------------------
# Phase 1 Extractors (CPU: Recency & BM25; GPU: MemoryFlow & AT2)
# ---------------------------------------------------------------------------

def extract_recency_all(trajs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for traj in trajs:
        tid = traj["trajectory_id"]
        n_calls = int(traj["num_calls"])
        ranked = list(range(n_calls - 1, 0, -1))
        out[tid] = {
            "ranked_upstream_calls": ranked,
            "call_scores": {str(c): round(float(c) / max(n_calls, 1), 6) for c in ranked},
            "forest_active_calls": ranked,
            "forest_active_count": len(ranked),
        }
    return out


def extract_bm25_all(trajs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    t0 = time.perf_counter()
    out: Dict[str, Dict[str, Any]] = {}
    for traj in trajs:
        tid = traj["trajectory_id"]
        unit_map, call_map, unit_to_call, call_id_to_idx = index_trajectory(traj)
        bm25_cache: Dict[str, Optional[GroupBM25]] = {}

        def get_bm25(cid: str) -> Optional[GroupBM25]:
            if cid not in bm25_cache:
                call = call_map[cid]
                docs = {
                    uid: unit_map[uid].get("text", "")
                    for uid in call.get("visible_unit_ids", [])
                    if uid in unit_map
                }
                bm25_cache[cid] = GroupBM25(docs) if docs else None
            return bm25_cache[cid]

        term_cid = traj["terminal_call_id"]
        term_call = call_map[term_cid]
        if traj.get("terminal_has_prose", False):
            root_query = " ".join(
                unit_map[u].get("text", "")
                for u in traj["terminal_root_unit_ids"]
                if u in unit_map
            )
        else:
            # Fair zero-leakage query when calls[-1] is tool-call-only (e.g., submit({})):
            # combine task query + terminal call context/output so BM25 has real lexical signal
            parts = [traj.get("query", "")]
            parts.extend(u.get("text", "") for u in term_call.get("new_context_units", []))
            parts.extend(u.get("text", "") for u in term_call.get("output_units", []))
            root_query = " ".join(p for p in parts if p)

        b_root = get_bm25(term_cid)
        root_scores = b_root.score(root_query) if b_root is not None else {}

        def local_fn(dst_uid: str, dst_cid: str) -> Dict[str, float]:
            b_all = get_bm25(dst_cid)
            if b_all is None:
                return {}
            sc = b_all.score(unit_map[dst_uid].get("text", ""))
            sc.pop(dst_uid, None)
            return sc

        res = trace_terminal_call_forest(
            traj, unit_map, unit_to_call, call_id_to_idx,
            root_scores, local_fn,
            hop_top_k=5, hop_rel_floor=0.20, max_depth=12,
        )
        out[tid] = res
    elapsed = time.perf_counter() - t0
    print(f"[Phase 1 | BM25 Subtree (CPU)] Extracted {len(out)} trajectories in {elapsed:.2f}s", flush=True)
    return out


def extract_memoryflow_gpu(
    trajs: List[Dict[str, Any]],
    mf_scripts_dir: Path,
    backbone: str = "qwen25",
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    if str(mf_scripts_dir) not in sys.path:
        sys.path.insert(0, str(mf_scripts_dir))
    import torch
    from mf_common import compute_oproj_sha256
    from run_memoryflow_wave1 import MemoryFlowScorer

    extractor = MemoryFlowScorer(backbone)
    sha_before = extractor.sha256_before
    t0 = time.perf_counter()
    out: Dict[str, Dict[str, Any]] = {}

    for ti, traj in enumerate(trajs, 1):
        tid = traj["trajectory_id"]
        unit_map, call_map, unit_to_call, call_id_to_idx = index_trajectory(traj)
        term_cid = traj["terminal_call_id"]
        root_uids = list(traj["terminal_root_unit_ids"])

        # Score terminal call ONCE for all substantive terminal output units
        term_res = extractor.score_call(
            traj, term_cid, unit_map, call_map,
            only_uids=set(root_uids),
        )
        # Pool unit-level attention scores across terminal_root_unit_ids
        pooled: Dict[str, float] = defaultdict(float)
        n_valid = 0
        for uid in root_uids:
            if uid in term_res:
                sc_dict, _ = term_res[uid]
                for su, val in sc_dict.items():
                    pooled[su] += float(val)
                n_valid += 1
        if n_valid > 0:
            root_scores = {su: v / n_valid for su, v in pooled.items()}
        else:
            root_scores = {}

        def local_fn(dst_uid: str, dst_cid: str) -> Dict[str, float]:
            call_res = extractor.score_call(traj, dst_cid, unit_map, call_map, only_uids=None)
            if dst_uid not in call_res:
                return {}
            return call_res[dst_uid][0]

        res = trace_terminal_call_forest(
            traj, unit_map, unit_to_call, call_id_to_idx,
            root_scores, local_fn,
            hop_top_k=8, hop_rel_floor=0.25, max_depth=12,
        )
        out[tid] = res

        # Clear per-trajectory call cache to keep host RAM tiny
        extractor.call_cache.clear()
        if ti % 10 == 0 or ti == len(trajs):
            dt = time.perf_counter() - t0
            peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(
                f"[Phase 1 | MemoryFlow-{backbone}] {ti}/{len(trajs)} trajs | "
                f"fwds={extractor.forward_passes} yarn={extractor.yarn_calls} "
                f"maxL={extractor.max_seq_len_seen} t={dt:.1f}s peak={peak_gib:.2f}GiB",
                flush=True,
            )

    sha_after = compute_oproj_sha256(extractor.model)
    assert sha_before == sha_after, f"Weight mutation detected! {sha_before} != {sha_after}"
    stats = {
        "backbone": backbone,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "forward_passes": extractor.forward_passes,
        "yarn_calls": extractor.yarn_calls,
        "max_seq_len_seen": extractor.max_seq_len_seen,
        "oom_fallbacks": extractor.oom_fallbacks,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        "oproj_sha256_verified": sha_before == sha_after,
    }
    del extractor
    gc.collect()
    torch.cuda.empty_cache()
    return out, stats


def extract_at2_gpu(
    trajs: List[Dict[str, Any]],
    mf_scripts_dir: Path,
    model_path: str = DEFAULT_QWEN25_MODEL,
    at2_weights_path: str = DEFAULT_AT2_WEIGHTS,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    if str(mf_scripts_dir) not in sys.path:
        sys.path.insert(0, str(mf_scripts_dir))
    import torch
    from mf_common import compute_oproj_sha256
    from run_at2_wave1 import AT2Wave1Scorer

    scorer = AT2Wave1Scorer(model_path=model_path, at2_weights_path=at2_weights_path)
    sha_before = scorer.sha256_before
    t0 = time.perf_counter()
    out: Dict[str, Dict[str, Any]] = {}

    for ti, traj in enumerate(trajs, 1):
        tid = traj["trajectory_id"]
        unit_map, call_map, unit_to_call, call_id_to_idx = index_trajectory(traj)
        term_cid = traj["terminal_call_id"]
        root_uids = list(traj["terminal_root_unit_ids"])

        term_res = scorer.score_call(
            traj, term_cid, unit_map, call_map,
            only_uids=set(root_uids),
        )
        pooled: Dict[str, float] = defaultdict(float)
        n_valid = 0
        for uid in root_uids:
            if uid in term_res:
                for su, val in term_res[uid].items():
                    pooled[su] += float(val)
                n_valid += 1
        root_scores = {su: v / n_valid for su, v in pooled.items()} if n_valid > 0 else {}

        def local_fn(dst_uid: str, dst_cid: str) -> Dict[str, float]:
            call_res = scorer.score_call(traj, dst_cid, unit_map, call_map, only_uids=None)
            return call_res.get(dst_uid, {})

        res = trace_terminal_call_forest(
            traj, unit_map, unit_to_call, call_id_to_idx,
            root_scores, local_fn,
            hop_top_k=8, hop_rel_floor=0.25, max_depth=12,
        )
        out[tid] = res
        scorer.call_cache.clear()
        if ti % 10 == 0 or ti == len(trajs):
            dt = time.perf_counter() - t0
            peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(
                f"[Phase 1 | AT2-Qwen2.5-7B] {ti}/{len(trajs)} trajs | "
                f"fwds={scorer.forward_passes} yarn={scorer.yarn_calls} "
                f"maxL={scorer.max_seq_len_seen} t={dt:.1f}s peak={peak_gib:.2f}GiB",
                flush=True,
            )

    sha_after = compute_oproj_sha256(scorer.model)
    assert sha_before == sha_after, f"Weight mutation detected! {sha_before} != {sha_after}"
    stats = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "forward_passes": scorer.forward_passes,
        "yarn_calls": scorer.yarn_calls,
        "max_seq_len_seen": scorer.max_seq_len_seen,
        "oom_fallbacks": scorer.oom_fallbacks,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        "oproj_sha256_verified": sha_before == sha_after,
    }
    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    return out, stats


# ---------------------------------------------------------------------------
# Matched-Budget Subtree Selection & Prompt Rendering
# ---------------------------------------------------------------------------

def compute_call_budget(
    traj: Dict[str, Any],
    budget_mode: str = "ratio",
    budget_ratio: float = 0.30,
    min_calls: int = 4,
    mf_entry: Optional[Dict[str, Any]] = None,
) -> int:
    """Compute exact matched call count K_i (including terminal call N) for trajectory i."""
    n_calls = int(traj["num_calls"])
    if budget_mode == "natural" and mf_entry is not None:
        # MemoryFlow natural active upstream calls + terminal call, clamped to [min_calls, ceil(0.40 * N)]
        nat_k = int(mf_entry.get("forest_active_count", 0)) + 1
        cap_k = max(min_calls, math.ceil(0.40 * n_calls))
        return max(min_calls, min(n_calls, min(nat_k, cap_k)))
    return max(min_calls, min(n_calls, round(budget_ratio * n_calls)))


def select_calls_for_regime(
    traj: Dict[str, Any],
    regime: str,
    k_budget: int,
    extractions: Dict[str, Dict[str, Dict[str, Any]]],
) -> List[int]:
    """Return sorted chronological list of 1-indexed call indices to show the judge."""
    n_calls = int(traj["num_calls"])
    if regime == "full":
        return list(range(1, n_calls + 1))
    tid = traj["trajectory_id"]
    entry = extractions[regime][tid]
    ranked_up = entry["ranked_upstream_calls"]
    need_up = max(0, min(k_budget - 1, n_calls - 1))
    chosen = sorted(set(ranked_up[:need_up]) | {n_calls})
    return chosen


def estimate_call_chars(call: Dict[str, Any]) -> int:
    return sum(len(u.get("text", "")) for u in call.get("new_context_units", [])) + sum(
        len(u.get("text", "")) for u in call.get("output_units", [])
    )


def format_call_block(call: Dict[str, Any], max_tool_unit_chars: Optional[int] = None) -> str:
    cidx = int(call["step_index"])
    cid = call["call_id"]
    lines = [f"=== CALL {cidx} ({cid}) ==="]
    ctx_units = call.get("new_context_units", [])
    if ctx_units:
        lines.append("[Context / Observations]")
        for u in ctx_units:
            role = u.get("origin_role") or u.get("role") or "tool"
            txt = u.get("text", "")
            if max_tool_unit_chars and len(txt) > max_tool_unit_chars and role in ("tool", "system"):
                head = int(max_tool_unit_chars * 0.55)
                tail = int(max_tool_unit_chars * 0.35)
                omitted = len(txt) - head - tail
                txt = txt[:head].rstrip() + f" [... {omitted} chars trimmed ...] " + txt[-tail:].lstrip()
            lines.append(f"  ({role}) {txt}")
    lines.append("[Assistant Output]")
    for u in call.get("output_units", []):
        lines.append(f"  {u.get('text', '')}")
    return "\n".join(lines)


JUDGE_SYSTEM_PROMPT = (
    "You are an expert multi-agent execution auditor performing root-cause failure attribution.\n"
    "You will be given a failed agent trajectory consisting of sequential assistant calls (numbered 1 to N).\n"
    "In compressed views, non-essential calls are omitted while preserving the original 1-indexed CALL numbers.\n"
    "Your task: Identify the SINGLE earliest decisive assistant CALL number (an integer from 1 to N) where the "
    "agent made the critical mistake (wrong inference, policy misinterpretation, flawed edit/plan, or ignored "
    "evidence) that caused the task to fail.\n"
    "Respond ONLY with a valid JSON object of the exact form:\n"
    '{"brief_reason": "<1-2 concise sentences>", "error_call_index": <integer>}'
)


def build_judge_messages(
    traj: Dict[str, Any],
    selected_call_indices: List[int],
    *,
    tokenizer: Any = None,
    max_prompt_tokens: int = 38000,
) -> Tuple[List[Dict[str, str]], bool]:
    """
    Build identical judge messages across all 5 regimes.
    If tokenizer is provided and Full Trajectory exceeds max_prompt_tokens,
    symmetrically trims long tool/system units while preserving ALL calls 1..N intact.
    """
    n_calls = int(traj["num_calls"])
    calls = traj["calls"]
    query = (traj.get("query") or "").strip()

    def render(max_tool_chars: Optional[int]) -> List[Dict[str, str]]:
        header = (
            f"Domain: {traj.get('source_domain')} ({traj.get('sub_dataset')})\n"
            f"Task Description:\n{query}\n\n"
            f"Trajectory Outcome: FAILED (final submission / response at CALL {n_calls} did not satisfy the task).\n"
            f"Total Calls in Trajectory: {n_calls} (valid range: 1 to {n_calls}).\n"
            f"Calls Shown Below ({len(selected_call_indices)}/{n_calls}, original call indices preserved): "
            f"{selected_call_indices}\n\n"
        )
        blocks: List[str] = []
        prev_idx: Optional[int] = None
        for cidx in selected_call_indices:
            if prev_idx is not None and cidx > prev_idx + 1:
                omitted = cidx - prev_idx - 1
                blocks.append(f"[... {omitted} intermediate call(s) omitted: CALL {prev_idx + 1}..{cidx - 1} ...]")
            blocks.append(format_call_block(calls[cidx - 1], max_tool_unit_chars=max_tool_chars))
            prev_idx = cidx
        body = "\n\n".join(blocks)
        footer = (
            f"\n\nIdentify the single earliest decisive root-cause assistant CALL index (integer in 1..{n_calls}).\n"
            'Output JSON only: {"brief_reason": "...", "error_call_index": <int>}'
        )
        return [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": header + body + footer},
        ]

    msgs = render(None)
    if tokenizer is None:
        return msgs, False

    def count_toks(m: List[Dict[str, str]]) -> int:
        try:
            s = tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        return len(tokenizer(s, add_special_tokens=False)["input_ids"])

    if count_toks(msgs) <= max_prompt_tokens:
        return msgs, False

    for cap in (450, 300, 200, 120):
        msgs = render(cap)
        if count_toks(msgs) <= max_prompt_tokens:
            return msgs, True
    return msgs, True


# ---------------------------------------------------------------------------
# Phase 2: Intrinsic Subtree Recall Evaluation (Pure CPU)
# ---------------------------------------------------------------------------

def evaluate_intrinsic_recall(
    trajs: List[Dict[str, Any]],
    gold_records: Dict[str, Dict[str, Any]],
    extractions: Dict[str, Dict[str, Dict[str, Any]]],
    *,
    budget_mode: str = "ratio",
    budget_ratio: float = 0.30,
    min_calls: int = 4,
    sweep_ratios: Sequence[float] = (0.20, 0.25, 0.30, 0.35, 0.40),
) -> Dict[str, Any]:
    methods = [m for m in ("recency", "bm25", "at2", "memoryflow") if m in extractions]
    mf_map = extractions.get("memoryflow")

    def eval_at(mode: str, ratio: float) -> Dict[str, Any]:
        res: Dict[str, Any] = {}
        for meth in methods:
            by_grp: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for traj in trajs:
                tid = traj["trajectory_id"]
                g = gold_records[tid]
                g_idx = int(g["gold_error_call_idx"])
                n_calls = int(traj["num_calls"])
                mf_e = mf_map[tid] if (mf_map and tid in mf_map) else None
                k_bud = compute_call_budget(traj, mode, ratio, min_calls, mf_e)
                chosen = select_calls_for_regime(traj, meth, k_bud, extractions)
                chosen_set = set(chosen)
                hit_exact = g_idx in chosen_set
                hit_pm1 = any(abs(c - g_idx) <= 1 for c in chosen)
                hit_pm3 = any(abs(c - g_idx) <= 3 for c in chosen)
                min_dist = min(abs(c - g_idx) for c in chosen)
                full_chars = max(1, sum(estimate_call_chars(c) for c in traj["calls"]))
                kept_chars = sum(estimate_call_chars(traj["calls"][c - 1]) for c in chosen)
                rec = {
                    "hit_exact": int(hit_exact),
                    "hit_pm1": int(hit_pm1),
                    "hit_pm3": int(hit_pm3),
                    "min_dist": min_dist,
                    "call_ratio": len(chosen) / n_calls,
                    "char_ratio": kept_chars / full_chars,
                    "k_kept": len(chosen),
                }
                by_grp["ALL_94"].append(rec)
                by_grp[traj["sub_domain_cohort"]].append(rec)

            m_out: Dict[str, Any] = {}
            for grp_key in ["ALL_94"] + COHORT_ORDER:
                rows = by_grp.get(grp_key, [])
                if not rows:
                    continue
                n = len(rows)
                m_out[grp_key] = {
                    "n": n,
                    "recall_exact": round(sum(r["hit_exact"] for r in rows) / n, 4),
                    "recall_pm1": round(sum(r["hit_pm1"] for r in rows) / n, 4),
                    "recall_pm3": round(sum(r["hit_pm3"] for r in rows) / n, 4),
                    "mean_min_dist": round(statistics.mean(r["min_dist"] for r in rows), 2),
                    "avg_calls_kept": round(statistics.mean(r["k_kept"] for r in rows), 2),
                    "avg_call_compression_pct": round((1.0 - statistics.mean(r["call_ratio"] for r in rows)) * 100.0, 1),
                    "avg_char_compression_pct": round((1.0 - statistics.mean(r["char_ratio"] for r in rows)) * 100.0, 1),
                }
            res[meth] = m_out
        return res

    report: Dict[str, Any] = {
        "primary_budget_mode": budget_mode,
        "primary_budget_ratio": budget_ratio,
        "min_calls": min_calls,
        "primary": eval_at(budget_mode, budget_ratio),
        "sweep_by_ratio": {f"{int(r * 100)}pct": eval_at("ratio", r) for r in sweep_ratios},
    }
    if mf_map is not None:
        report["natural_mf_budget"] = eval_at("natural", budget_ratio)
    return report


def print_recall_table(recall_report: Dict[str, Any]) -> None:
    prim = recall_report["primary"]
    print("\n" + "=" * 96)
    print(f"PHASE 2 · INTRINSIC ROOT-CAUSE CALL RECALL (mode={recall_report['primary_budget_mode']}, ratio={recall_report['primary_budget_ratio']:.0%})")
    print("=" * 96)
    print(f"{'Method':<14} | {'Cohort':<26} | {'Recall@0':>8} | {'Recall+-1':>9} | {'Avg K':>6} | {'Call Comp':>9} | {'Char Comp':>9}")
    print("-" * 96)
    for meth, grp_map in prim.items():
        for gk in ["ALL_94"] + COHORT_ORDER:
            s = grp_map.get(gk)
            if not s:
                continue
            label = "ALL (94)" if gk == "ALL_94" else COHORT_LABELS[gk]
            print(
                f"{meth:<14} | {label:<26} | {s['recall_exact']*100:7.1f}% | {s['recall_pm1']*100:8.1f}% | "
                f"{s['avg_calls_kept']:6.1f} | {s['avg_call_compression_pct']:8.1f}% | {s['avg_char_compression_pct']:8.1f}%"
            )
        print("-" * 96)


# ---------------------------------------------------------------------------
# Phase 3: Judge Output Parser, Inference Backends, & Attribution Scorer
# ---------------------------------------------------------------------------

def parse_judge_call_index(raw_text: str, num_calls: int, fallback_calls: Optional[List[int]] = None) -> Tuple[Optional[int], bool, str]:
    """Robustly parse `error_call_index` from JSON or structured text. Never guesses silently without flagging parse_ok=False."""
    text = (raw_text or "").strip()
    # Strip <think>...</think> blocks if present
    text_clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

    # 1. Try direct JSON object extraction
    for m in re.finditer(r"\{[^{}]*\}", text_clean, flags=re.DOTALL):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "error_call_index" in obj:
                val = obj["error_call_index"]
                if isinstance(val, int) and 1 <= val <= num_calls:
                    return val, True, "json_int"
                if isinstance(val, str):
                    dm = re.search(r"\d+", val)
                    if dm:
                        v = int(dm.group(0))
                        if 1 <= v <= num_calls:
                            return v, True, "json_str_int"
        except Exception:
            pass

    # 2. Regex on "error_call_index": <int>
    m = re.search(r'"error_call_index"\s*:\s*"?(?:call_)?(\d+)"?', text_clean, flags=re.IGNORECASE)
    if m:
        v = int(m.group(1))
        if 1 <= v <= num_calls:
            return v, True, "regex_key"

    # 3. Fallback regex: CALL <int> or call_<int>
    m = re.search(r"\b(?:CALL|call_)\s*(\d+)\b", text_clean)
    if m:
        v = int(m.group(1))
        if 1 <= v <= num_calls:
            return v, True, "regex_call_mention"

    # Unparseable fallback (logged with parse_ok=False)
    fb = fallback_calls[-1] if fallback_calls else num_calls
    return fb, False, "parse_failed"


def run_judge_vllm(
    judge_model: str,
    prompts_by_regime: Dict[str, List[Dict[str, Any]]],
    *,
    max_model_len: int = 40960,
    max_tokens: int = 256,
    enable_thinking: bool = False,
    gpu_mem_util: float = 0.90,
) -> Dict[str, Dict[str, Any]]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(judge_model, local_files_only=True)
    t_load0 = time.perf_counter()
    llm = LLM(
        model=judge_model,
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem_util,
        enable_prefix_caching=False,
        trust_remote_code=False,
    )
    load_sec = time.perf_counter() - t_load0
    print(f"[Phase 3 | vLLM] Loaded {judge_model} in {load_sec:.1f}s", flush=True)

    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens)
    results: Dict[str, Dict[str, Any]] = {}

    for regime, items in prompts_by_regime.items():
        rendered_prompts: List[str] = []
        prompt_tok_counts: List[int] = []
        for it in items:
            try:
                ps = tok.apply_chat_template(
                    it["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
                )
            except TypeError:
                ps = tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True)
            rendered_prompts.append(ps)
            prompt_tok_counts.append(len(tok(ps, add_special_tokens=False)["input_ids"]))

        t0 = time.perf_counter()
        outputs = llm.generate(rendered_prompts, sp)
        wall_sec = time.perf_counter() - t0

        preds: Dict[str, Dict[str, Any]] = {}
        for it, out_obj, ptok in zip(items, outputs, prompt_tok_counts):
            raw_gen = out_obj.outputs[0].text if out_obj.outputs else ""
            gen_toks = len(out_obj.outputs[0].token_ids) if out_obj.outputs else 0
            pred_idx, parse_ok, parse_mode = parse_judge_call_index(
                raw_gen, it["num_calls"], it["selected_calls"]
            )
            preds[it["trajectory_id"]] = {
                "trajectory_id": it["trajectory_id"],
                "pred_error_call_idx": pred_idx,
                "parse_ok": parse_ok,
                "parse_mode": parse_mode,
                "prompt_tokens": ptok,
                "gen_tokens": gen_toks,
                "selected_calls": it["selected_calls"],
                "trimmed": it["trimmed"],
                "raw_response": raw_gen,
            }
        results[regime] = {
            "regime": regime,
            "judge_model": judge_model,
            "backend": "vllm",
            "wall_clock_sec": round(wall_sec, 2),
            "avg_latency_sec": round(wall_sec / max(len(items), 1), 3),
            "total_prompt_tokens": sum(prompt_tok_counts),
            "avg_prompt_tokens": round(statistics.mean(prompt_tok_counts), 1),
            "predictions": preds,
        }
        print(
            f"[Phase 3 | vLLM | {regime:<10}] 94 trajs done in {wall_sec:.1f}s "
            f"(avg {wall_sec/len(items):.2f}s/traj, avg_prompt_toks={statistics.mean(prompt_tok_counts):.0f})",
            flush=True,
        )

    del llm
    gc.collect()
    return results


def run_judge_hf(
    judge_model: str,
    prompts_by_regime: Dict[str, List[Dict[str, Any]]],
    *,
    max_tokens: int = 256,
    enable_thinking: bool = False,
) -> Dict[str, Dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(judge_model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        judge_model,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).cuda().eval()
    print(f"[Phase 3 | HF] Loaded {judge_model} in {time.perf_counter() - t_load0:.1f}s", flush=True)

    results: Dict[str, Dict[str, Any]] = {}
    with torch.inference_mode():
        for regime, items in prompts_by_regime.items():
            t0 = time.perf_counter()
            preds: Dict[str, Dict[str, Any]] = {}
            tok_counts: List[int] = []
            for idx_i, it in enumerate(items, 1):
                try:
                    ps = tok.apply_chat_template(
                        it["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
                    )
                except TypeError:
                    ps = tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True)
                enc = tok(ps, return_tensors="pt", add_special_tokens=False).to("cuda")
                ptok = int(enc["input_ids"].shape[1])
                tok_counts.append(ptok)
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
                new_ids = gen[0, ptok:]
                raw_gen = tok.decode(new_ids, skip_special_tokens=True)
                pred_idx, parse_ok, parse_mode = parse_judge_call_index(
                    raw_gen, it["num_calls"], it["selected_calls"]
                )
                preds[it["trajectory_id"]] = {
                    "trajectory_id": it["trajectory_id"],
                    "pred_error_call_idx": pred_idx,
                    "parse_ok": parse_ok,
                    "parse_mode": parse_mode,
                    "prompt_tokens": ptok,
                    "gen_tokens": int(new_ids.shape[0]),
                    "selected_calls": it["selected_calls"],
                    "trimmed": it["trimmed"],
                    "raw_response": raw_gen,
                }
                del enc, gen
                if idx_i % 20 == 0 or idx_i == len(items):
                    print(f"  [HF | {regime}] {idx_i}/{len(items)} t={time.perf_counter()-t0:.1f}s", flush=True)
            wall_sec = time.perf_counter() - t0
            results[regime] = {
                "regime": regime,
                "judge_model": judge_model,
                "backend": "hf",
                "wall_clock_sec": round(wall_sec, 2),
                "avg_latency_sec": round(wall_sec / max(len(items), 1), 3),
                "total_prompt_tokens": sum(tok_counts),
                "avg_prompt_tokens": round(statistics.mean(tok_counts), 1),
                "predictions": preds,
            }
            torch.cuda.empty_cache()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def score_judge_results(
    judge_results: Dict[str, Dict[str, Any]],
    gold_records: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    full_avg_toks = judge_results["full"]["avg_prompt_tokens"] if "full" in judge_results else None
    summary: Dict[str, Any] = {}

    for regime, rdata in judge_results.items():
        preds = rdata["predictions"]
        by_grp: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for tid, p in preds.items():
            g = gold_records[tid]
            g_idx = int(g["gold_error_call_idx"])
            p_idx = int(p["pred_error_call_idx"])
            err = abs(p_idx - g_idx)
            row = {
                "exact": int(err == 0),
                "pm1": int(err <= 1),
                "pm3": int(err <= 3),
                "err": err,
                "parse_ok": int(bool(p["parse_ok"])),
                "prompt_tokens": int(p["prompt_tokens"]),
            }
            by_grp["ALL_94"].append(row)
            by_grp[g["sub_domain_cohort"]].append(row)

        grp_metrics: Dict[str, Any] = {}
        for gk in ["ALL_94"] + COHORT_ORDER:
            rows = by_grp.get(gk, [])
            if not rows:
                continue
            n = len(rows)
            avg_t = statistics.mean(r["prompt_tokens"] for r in rows)
            comp_pct = (1.0 - avg_t / full_avg_toks) * 100.0 if (full_avg_toks and gk == "ALL_94") else None
            if gk != "ALL_94" and "full" in judge_results:
                full_grp_toks = statistics.mean(
                    judge_results["full"]["predictions"][tid]["prompt_tokens"]
                    for tid, g in gold_records.items()
                    if g["sub_domain_cohort"] == gk and tid in judge_results["full"]["predictions"]
                )
                comp_pct = (1.0 - avg_t / full_grp_toks) * 100.0
            grp_metrics[gk] = {
                "n": n,
                "acc_exact": round(sum(r["exact"] for r in rows) / n, 4),
                "acc_pm1": round(sum(r["pm1"] for r in rows) / n, 4),
                "acc_pm3": round(sum(r["pm3"] for r in rows) / n, 4),
                "mae_calls": round(statistics.mean(r["err"] for r in rows), 2),
                "parse_ok_rate": round(sum(r["parse_ok"] for r in rows) / n, 4),
                "avg_prompt_tokens": round(avg_t, 1),
                "token_compression_pct": round(comp_pct, 1) if comp_pct is not None else 0.0,
            }

        summary[regime] = {
            "judge_model": rdata["judge_model"],
            "backend": rdata["backend"],
            "wall_clock_sec": rdata["wall_clock_sec"],
            "avg_latency_sec": rdata["avg_latency_sec"],
            "metrics": grp_metrics,
        }
    return summary


def print_judge_summary_table(score_summary: Dict[str, Any]) -> None:
    print("\n" + "=" * 112)
    print("PHASE 3 · END-TO-END FIXED-JUDGE FAILURE ATTRIBUTION (Table 4b)")
    print("=" * 112)
    print(
        f"{'Regime':<12} | {'Cohort':<26} | {'Acc@0':>7} | {'+-1':>7} | {'+-3':>7} | "
        f"{'MAE':>5} | {'AvgToks':>8} | {'Comp%':>6} | {'Wall(s)':>7}"
    )
    print("-" * 112)
    for regime in ("full", "recency", "bm25", "at2", "memoryflow"):
        if regime not in score_summary:
            continue
        r = score_summary[regime]
        for gk in ["ALL_94"] + COHORT_ORDER:
            s = r["metrics"].get(gk)
            if not s:
                continue
            label = "ALL (94)" if gk == "ALL_94" else COHORT_LABELS[gk]
            wall_s = f"{r['wall_clock_sec']:.1f}" if gk == "ALL_94" else ""
            print(
                f"{regime:<12} | {label:<26} | {s['acc_exact']*100:6.1f}% | {s['acc_pm1']*100:6.1f}% | "
                f"{s['acc_pm3']*100:6.1f}% | {s['mae_calls']:5.2f} | {s['avg_prompt_tokens']:8.0f} | "
                f"{s['token_compression_pct']:5.1f}% | {wall_s:>7}"
            )
        print("-" * 112)


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Table 4b Downstream Failure Attribution Runner (Module B, 94 trajs)")
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_BASE_DIR)
    ap.add_argument("--spec-path", type=Path, default=None)
    ap.add_argument("--gold-labels-path", type=Path, default=None)
    ap.add_argument("--mf-scripts-dir", type=Path, default=DEFAULT_MF_SCRIPTS_DIR)
    ap.add_argument("--phase", choices=["all", "extract", "recall", "judge"], default="all")
    ap.add_argument("--dry-run-cpu", action="store_true", help="Pure-CPU verification (ZERO GPU allocation!)")
    ap.add_argument("--gpu", type=int, default=7, help="Target GPU index (checked strictly idle before CUDA init)")
    ap.add_argument("--min-free-gib", type=float, default=55.0)
    ap.add_argument("--skip-at2", action="store_true", help="Skip AT2 extraction & judge regime")
    ap.add_argument("--budget-mode", choices=["ratio", "natural"], default="ratio")
    ap.add_argument("--budget-ratio", type=float, default=0.30)
    ap.add_argument("--min-calls", type=int, default=4)
    ap.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL)
    ap.add_argument("--judge-backend", choices=["auto", "vllm", "hf"], default="auto")
    ap.add_argument("--vllm-python", type=Path, default=DEFAULT_VLLM_PYTHON)
    ap.add_argument("--max-prompt-tokens", type=int, default=38000)
    ap.add_argument("--max-model-len", type=int, default=40960)
    ap.add_argument("--max-gen-tokens", type=int, default=256)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--force-reextract", action="store_true")
    ap.add_argument("--execv-handoff", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    work_dir = args.work_dir
    spec_path = args.spec_path or (work_dir / "table4b_94_eval_spec.json")
    gold_path = args.gold_labels_path or (work_dir / "scoring_only" / "table4b_94_gold_labels.json")
    cache_dir = work_dir / "cache"
    out_dir = work_dir / "results"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # STRICT CPU ISOLATION FOR --dry-run-cpu
    if args.dry_run_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        print("[DRY-RUN-CPU] CUDA_VISIBLE_DEVICES='' enforced (ZERO GPU usage).", flush=True)

    # Load BLIND spec (strictly zero gold labels)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    trajs: List[Dict[str, Any]] = spec["trajectories"]
    assert len(trajs) == 94, f"Expected 94 trajectories, got {len(trajs)}"
    # Zero-leakage sanity check at runtime
    for key in ("gold_error_call_idx", "mistake_step", "critical_error_step"):
        assert key not in trajs[0], f"Leakage key {key} found in blind spec!"
    print(f"[SPEC LOADED] {len(trajs)} blind trajectories | cohorts={spec['cohort_counts']}", flush=True)

    extractions_path = cache_dir / "phase1_extractions.json"
    extractions: Dict[str, Dict[str, Dict[str, Any]]] = {}
    extract_meta: Dict[str, Any] = {}
    if extractions_path.exists() and not args.force_reextract:
        cached = json.loads(extractions_path.read_text(encoding="utf-8"))
        extractions = cached.get("methods", {})
        extract_meta = cached.get("meta", {})
        print(f"[CACHE] Loaded existing Phase 1 methods: {list(extractions.keys())}", flush=True)

    # ---------------- PHASE 1: Extraction ----------------
    if args.phase in ("all", "extract") or args.dry_run_cpu:
        if "recency" not in extractions or args.force_reextract:
            extractions["recency"] = extract_recency_all(trajs)
        if "bm25" not in extractions or args.force_reextract:
            extractions["bm25"] = extract_bm25_all(trajs)

        if not args.dry_run_cpu:
            need_mf = ("memoryflow" not in extractions) or args.force_reextract
            need_at2 = (not args.skip_at2) and (("at2" not in extractions) or args.force_reextract)
            if need_mf or need_at2:
                check_gpu_idle_or_fail(args.gpu, min_free_gib=args.min_free_gib)
                os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
                if need_mf:
                    extractions["memoryflow"], extract_meta["memoryflow"] = extract_memoryflow_gpu(
                        trajs, args.mf_scripts_dir, backbone="qwen25"
                    )
                if need_at2:
                    extractions["at2"], extract_meta["at2"] = extract_at2_gpu(
                        trajs, args.mf_scripts_dir
                    )

        extractions_path.write_text(
            json.dumps({"meta": extract_meta, "methods": extractions}, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[Phase 1 SAVED] {extractions_path} | methods={list(extractions.keys())}", flush=True)

    # ---------------- PHASE 2: Intrinsic Recall (Pure CPU) ----------------
    gold_doc = json.loads(gold_path.read_text(encoding="utf-8"))
    gold_records: Dict[str, Dict[str, Any]] = gold_doc["records"]
    assert len(gold_records) == 94

    if args.phase in ("all", "recall") or args.dry_run_cpu:
        recall_report = evaluate_intrinsic_recall(
            trajs, gold_records, extractions,
            budget_mode=args.budget_mode,
            budget_ratio=args.budget_ratio,
            min_calls=args.min_calls,
        )
        recall_out = out_dir / ("phase2_recall_dryrun_cpu.json" if args.dry_run_cpu else "phase2_intrinsic_recall.json")
        recall_out.write_text(json.dumps(recall_report, ensure_ascii=False, indent=2), encoding="utf-8")
        print_recall_table(recall_report)
        print(f"[Phase 2 SAVED] {recall_out}", flush=True)

    # ---------------- DRY-RUN-CPU PROMPT & TOKENIZER VERIFICATION ----------------
    if args.dry_run_cpu:
        print("\n[DRY-RUN-CPU] Verifying Judge Tokenizer, Prompt Token Lengths, & Parser...", flush=True)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.judge_model, local_files_only=True)
        mf_map = extractions.get("memoryflow")
        for regime in ("full", "recency", "bm25"):
            tok_lens: List[int] = []
            trimmed_cnt = 0
            for traj in trajs:
                tid = traj["trajectory_id"]
                k_bud = compute_call_budget(traj, args.budget_mode, args.budget_ratio, args.min_calls, mf_map[tid] if mf_map else None)
                sel = select_calls_for_regime(traj, regime, k_bud, extractions)
                msgs, was_trimmed = build_judge_messages(traj, sel, tokenizer=tok, max_prompt_tokens=args.max_prompt_tokens)
                if was_trimmed:
                    trimmed_cnt += 1
                try:
                    ps = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=args.enable_thinking)
                except TypeError:
                    ps = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                tok_lens.append(len(tok(ps, add_special_tokens=False)["input_ids"]))
            print(
                f"  [Tokenizer Audit | {args.judge_model} | {regime:<8}] "
                f"mean={statistics.mean(tok_lens):.0f}, med={statistics.median(tok_lens):.0f}, "
                f"min={min(tok_lens)}, max={max(tok_lens)}, trimmed={trimmed_cnt}/94",
                flush=True,
            )
        # Parser unit checks
        assert parse_judge_call_index('{"brief_reason": "Wrong regex", "error_call_index": 11}', 21)[:2] == (11, True)
        assert parse_judge_call_index('<think>maybe call 5</think>\n{"brief_reason": "x", "error_call_index": 7}', 22)[:2] == (7, True)
        assert parse_judge_call_index('The root cause is CALL 14 because...', 20)[:2] == (14, True)
        assert parse_judge_call_index('unparseable gibberish', 20, [5, 10, 20])[:2] == (20, False)
        print("[DRY-RUN-CPU PASSED 100%] All CPU baselines, token budgets, zero-leakage assertions, and parser tests passed!", flush=True)
        return

    # ---------------- PHASE 3: End-to-End Fixed-Judge Attribution ----------------
    if args.phase in ("all", "judge"):
        # If running --phase all inside .conda_env_cf and vLLM is desired, hand off Phase 3 cleanly
        # to vllm_hook_env subprocess AFTER Phase 1 GPU memory has already been freed!
        use_vllm = False
        if args.judge_backend == "vllm":
            use_vllm = True
        elif args.judge_backend == "auto":
            try:
                import vllm  # noqa: F401
                use_vllm = True
            except ImportError:
                use_vllm = args.vllm_python.exists()

        if use_vllm:
            try:
                import vllm  # noqa: F401
                in_vllm_env = True
            except ImportError:
                in_vllm_env = False

            if not in_vllm_env:
                assert args.vllm_python.exists(), f"vLLM python not found: {args.vllm_python}"
                cmd = [
                    str(args.vllm_python), str(Path(__file__).resolve()),
                    "--work-dir", str(work_dir),
                    "--spec-path", str(spec_path),
                    "--gold-labels-path", str(gold_path),
                    "--phase", "judge",
                    "--gpu", str(args.gpu),
                    "--min-free-gib", str(args.min_free_gib),
                    "--budget-mode", args.budget_mode,
                    "--budget-ratio", str(args.budget_ratio),
                    "--min-calls", str(args.min_calls),
                    "--judge-model", args.judge_model,
                    "--judge-backend", "vllm",
                    "--max-prompt-tokens", str(args.max_prompt_tokens),
                    "--max-model-len", str(args.max_model_len),
                    "--max-gen-tokens", str(args.max_gen_tokens),
                    "--execv-handoff",
                ]
                if args.skip_at2:
                    cmd.append("--skip-at2")
                if args.enable_thinking:
                    cmd.append("--enable-thinking")
                print(f"[Phase 3 HANDOFF] Replacing process via os.execv into vLLM env: {' '.join(cmd)}", flush=True)
                sys.stdout.flush()
                sys.stderr.flush()
                os.execv(str(args.vllm_python), cmd)

        # Pre-flight idle GPU guard before loading judge model (retry briefly after os.execv CUDA teardown)
        check_gpu_idle_or_fail(
            args.gpu,
            min_free_gib=args.min_free_gib,
            retries=6 if args.execv_handoff else 1,
            retry_sleep_sec=1.5,
        )
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.judge_model, local_files_only=True)

        regimes = ["full", "recency", "bm25"]
        if not args.skip_at2 and "at2" in extractions:
            regimes.append("at2")
        if "memoryflow" in extractions:
            regimes.append("memoryflow")

        mf_map = extractions.get("memoryflow")
        prompts_by_regime: Dict[str, List[Dict[str, Any]]] = {}
        for regime in regimes:
            items: List[Dict[str, Any]] = []
            for traj in trajs:
                tid = traj["trajectory_id"]
                k_bud = compute_call_budget(
                    traj, args.budget_mode, args.budget_ratio, args.min_calls,
                    mf_map[tid] if mf_map else None,
                )
                sel = select_calls_for_regime(traj, regime, k_bud, extractions)
                msgs, was_trimmed = build_judge_messages(
                    traj, sel, tokenizer=tok, max_prompt_tokens=args.max_prompt_tokens
                )
                items.append({
                    "trajectory_id": tid,
                    "num_calls": int(traj["num_calls"]),
                    "selected_calls": sel,
                    "trimmed": was_trimmed,
                    "messages": msgs,
                })
            prompts_by_regime[regime] = items

        if use_vllm:
            judge_results = run_judge_vllm(
                args.judge_model, prompts_by_regime,
                max_model_len=args.max_model_len,
                max_tokens=args.max_gen_tokens,
                enable_thinking=args.enable_thinking,
            )
        else:
            judge_results = run_judge_hf(
                args.judge_model, prompts_by_regime,
                max_tokens=args.max_gen_tokens,
                enable_thinking=args.enable_thinking,
            )

        judge_tag = Path(args.judge_model).name.replace("/", "_")
        preds_out = out_dir / f"phase3_judge_predictions_{judge_tag}.json"
        preds_out.write_text(json.dumps(judge_results, ensure_ascii=False, indent=2), encoding="utf-8")

        score_summary = score_judge_results(judge_results, gold_records)
        score_out = out_dir / f"phase3_table4b_scores_{judge_tag}.json"
        score_out.write_text(json.dumps(score_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print_judge_summary_table(score_summary)
        print(f"[Phase 3 SAVED] predictions={preds_out} | scores={score_out}", flush=True)


if __name__ == "__main__":
    main()
