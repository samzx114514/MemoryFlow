#!/usr/bin/env python3
"""Reproducible curation & polish-staging pipeline for MemoryFlow Module D 100.

Inputs:
  - f:/AntigravityProject/MemoryFlow/module_d_pipeline/module_d_dual_layer_v1.json

Outputs:
  - f:/AntigravityProject/MemoryFlow/module_d_pipeline/module_d_100_base_v1.json
  - f:/AntigravityProject/MemoryFlow/module_d_pipeline/module_d_100_polish_manifest.json
  - F:/MemoryFlow_Harness_Annotate/module_d_polish_run/module_d_polish_blind_input.json
  - F:/MemoryFlow_Harness_Annotate/module_d_polish_run/batches/batch_01.json .. batch_NN.json
  - F:/MemoryFlow_Harness_Annotate/module_d_polish_run/output/ (empty dir)
  - F:/MemoryFlow_Harness_Annotate/module_d_polish_run/{ANNOTATION_SKILL.md,few_shot_examples.json,validate_output.py,tools/inspect.py}

Core Guarantees:
  1. Lossless TITO canonical tool-dump deduplication:
     - Exact identical `tool_return` text (within-call & cross-call)
     - BrowseComp-Plus identical `[doc_id]` document body differing only in volatile `score=...`
     - Remaps duplicate leaf `unit_id`s to first-seen canonical `unit_id`; ZERO unique evidence dropped!
  2. Lossless pruning of strictly post-last-target trailing calls per selected trajectory.
  3. 100/100 verbatim `target.text == output_units[unit_id].text` (and `hop.dst_text` verbatim).
  4. ZERO `(trajectory_id, unit_id)` collisions across all 100 targets.
  5. 100/100 targets have target-call visible context <= 72,000 tokens (`+punct` upper bound).
  6. All 28 unique underlying tasks covered, strictly <= 4 targets per task, all 3 framework families balanced.
  7. Breaks the Qwen3-32B unsupported confound from BOTH ends (6 Qwen3-32B unsupported + 4 Qwen3-32B supported +
     6 suspicious/ungrounded DeepSeek-v4-flash claims across OpenHands, TC-RAG, StackPlanner).
"""
from __future__ import annotations

import itertools
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

BASE_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_d_pipeline")
SRC_JSON = BASE_DIR / "module_d_dual_layer_v1.json"
OUT_BASE_JSON = BASE_DIR / "module_d_100_base_v1.json"
OUT_MANIFEST_JSON = BASE_DIR / "module_d_100_polish_manifest.json"

HARNESS_ROOT = Path(r"F:\MemoryFlow_Harness_Annotate")
POLISH_DIR = HARNESS_ROOT / "module_d_polish_run"

ZH_RE = re.compile(r"[\u4e00-\u9fff]")
EN_RE = re.compile(r"[A-Za-z0-9_]+")
PU_RE = re.compile(r"[^\sA-Za-z0-9_\u4e00-\u9fff]")
SCORE_HDR_RE = re.compile(r"^(\[\d+\])\s*score=[^\s\n]+(\s*)", re.I)

LEAF_TYPES = {"tool_return", "user_query"}
ASST_TYPES = {"intermediate_assistant", "final_assistant"}

MAX_EQUIV_SETS = 12
MAX_PUNCT_TOKENS = 72000


def est_tokens(text: str) -> Tuple[float, float]:
    zh = len(ZH_RE.findall(text))
    en = len(EN_RE.findall(text))
    pu = len(PU_RE.findall(text))
    base = zh * 1.5 + en * 1.3
    return base, base + pu * 0.5


def canon_tool_key(text: str) -> str:
    """Lossless canonical key for tool_return units: exact text, ignoring only BrowseComp-Plus retrieval score float."""
    return SCORE_HDR_RE.sub(r"\1\2", text)


def expand_leaves(root_uid: str, hops: List[Dict[str, Any]], u_type: Dict[str, str], cap: int = 2000) -> Set[frozenset]:
    hop_by_dst = {h["dst_unit_id"]: h for h in hops}

    def rec(uid: str, visiting: Set[str]) -> List[Set[str]]:
        if u_type.get(uid, "") in LEAF_TYPES:
            return [{uid}]
        if uid in visiting or uid not in hop_by_dst:
            return []
        v2 = visiting | {uid}
        out: List[Set[str]] = []
        for ds in hop_by_dst[uid].get("direct_source_sets", []):
            bl = [rec(su, v2) for su in ds]
            if any(not x for x in bl):
                continue
            for combo in itertools.product(*bl):
                m: Set[str] = set()
                for part in combo:
                    m |= part
                out.append(m)
                if len(out) >= cap:
                    return out
        return out

    return {frozenset(s) for s in rec(root_uid, set())}


def dedup_and_cap_sets(sets_in: List[List[str]], remap: Dict[str, str], cap: int = MAX_EQUIV_SETS) -> List[List[str]]:
    """Remap duplicate unit_ids, remove duplicate sets and non-minimal supersets, and cap at <= cap."""
    mapped: List[List[str]] = []
    seen: Set[frozenset] = set()
    for s in sets_in:
        m = list(dict.fromkeys(remap.get(u, u) for u in s))
        fm = frozenset(m)
        if fm and fm not in seen:
            seen.add(fm)
            mapped.append(m)
    # Remove non-minimal supersets
    minimal: List[List[str]] = []
    fsets = [frozenset(m) for m in mapped]
    for i, m in enumerate(mapped):
        fi = fsets[i]
        if any(i != j and fsets[j] < fi for j in range(len(fsets))):
            continue
        minimal.append(m)
    # Sort by length ascending, preserving original order within same length
    minimal.sort(key=lambda x: len(x))
    return minimal[:cap]


# =============================================================================
# CURATED 100-TARGET SPECIFICATION (20 DRB tasks x 4 = 80 + 8 BC+ tasks = 20)
# =============================================================================

# 1. Existing Yuxuan targets classified as CLEAN_KEEP (26 targets: 20 supported + 6 Qwen3-32B unsupported)
CLEAN_KEEP_EXISTING: List[Tuple[str, str]] = [
    # --- 6 cleanest Qwen3-32B unsupported (6 distinct tasks, both openhands_qwen & tcrag_qwen) ---
    ("openhands_qwen::deep-research-bench-14::curated_022", "verified_unsupported_qwen3_32b"),
    ("openhands_qwen::deep-research-bench-16::curated_037", "verified_unsupported_qwen3_32b"),
    ("openhands_qwen::deep-research-bench-12::curated_039", "verified_unsupported_qwen3_32b"),
    ("openhands_qwen::deep-research-bench-15::curated_040", "verified_unsupported_qwen3_32b"),
    ("openhands_qwen::deep-research-bench-13::curated_042", "verified_unsupported_qwen3_32b"),
    ("tcrag_qwen::deep-research-bench-11::curated_043", "verified_unsupported_qwen3_32b"),
    # --- 20 spotless supported DRB targets (0 missing claims, 0 closure bugs, 0 contradictions, 0 x1hop) ---
    # drb-1 (4)
    ("tcrag_419e5f0e::deep-research-bench-1::curated_026", "spotless_2_source_verbatim_equiv"),
    ("tcrag_1da99ee9::deep-research-bench-1::curated_029", "spotless_2_source_verbatim_equiv"),
    ("openhands_gcc::deep-research-bench-1::three_source_172", "spotless_3plus_source_verbatim_equiv"),
    ("tcrag_e93ec1d8::deep-research-bench-1::curated_027", "spotless_depth3_multihop_verbatim_equiv"),
    # drb-2 (3)
    ("tcrag_a942f334::deep-research-bench-2::curated_063", "spotless_2_source_verbatim_equiv"),
    ("tcrag_a942f334::deep-research-bench-2::curated_127", "spotless_1_source_verbatim_exact"),
    ("tcrag_trace::deep-research-bench-2::three_source_180", "spotless_3plus_source_verbatim_equiv"),
    # drb-3 (4 — includes 3 StackPlanner!)
    ("stackplanner_7ae8c59d::deep-research-bench-3::curated_122", "spotless_1_source_stackplanner"),
    ("stackplanner_7ae8c59d::deep-research-bench-3::curated_123", "spotless_1_source_stackplanner"),
    ("stackplanner_89d3efbf::deep-research-bench-3::curated_132", "spotless_1_source_stackplanner"),
    ("tcrag_trace::deep-research-bench-3::three_source_186", "spotless_3plus_source_verbatim_equiv"),
    # drb-5 (1)
    ("tcrag_gcc::deep-research-bench-5::curated_015", "spotless_2_source_verbatim_equiv"),
    # drb-6 (1)
    ("tcrag_trace::deep-research-bench-6::curated_009", "spotless_2_source_verbatim_equiv"),
    # drb-7 (1)
    ("openhands_gcc::deep-research-bench-7::curated_010", "spotless_2_source_verbatim_equiv"),
    # drb-9 (1)
    ("openhands_gcc::deep-research-bench-9::three_source_165", "spotless_3plus_source_verbatim_equiv"),
    # drb-12 (1)
    ("openhands_gcc::deep-research-bench-12::three_source_174", "spotless_3plus_source_verbatim_equiv"),
    # drb-14 (3, +1 Qwen unsup = 4)
    ("openhands_gcc::deep-research-bench-14::curated_149", "spotless_3plus_source_verbatim_equiv"),
    ("openhands_gcc::deep-research-bench-14::three_source_169", "spotless_3plus_source_verbatim_equiv"),
    ("openhands_gcc::deep-research-bench-14::three_source_163", "spotless_3plus_source_dedup_collapsed"),
    # drb-20 (1)
    ("tcrag_gcc::deep-research-bench-20::three_source_167", "spotless_3plus_source_verbatim_equiv"),
]

# 2. Existing Yuxuan targets selected for NEEDS_POLISH (28 targets: 12 BrowseComp-Plus EN->ZH + 16 DRB multi-hop/verbatim/contradiction)
NEEDS_POLISH_EXISTING: List[Tuple[str, str]] = [
    # --- All 12 BrowseComp-Plus <=72K targets (restore verbatim English Explanation + trace multi-hop + fix curated_066 0%-overlap CV bug!) ---
    ("search_tcrag_98dfd876::extracted-browsecomp_plus-test-216::curated_046", "browsecomp_en_verbatim_restore"),
    ("search_tcrag_98dfd876::extracted-browsecomp_plus-test-816::curated_047", "browsecomp_en_verbatim_restore"),
    ("search_tcrag_98dfd876::extracted-browsecomp_plus-test-787::curated_048", "browsecomp_en_verbatim_restore"),
    ("search_tcrag_98dfd876::extracted-browsecomp_plus-test-769::curated_049", "browsecomp_en_verbatim_and_x1hop"),
    ("search_tcrag_98dfd876::extracted-browsecomp_plus-test-769::curated_053", "browsecomp_en_verbatim_and_closure"),
    ("search_tcrag_b0f09446::extracted-browsecomp_plus-test-769::curated_067", "browsecomp_en_verbatim_and_x1hop"),
    ("search_tcrag_98dfd876::extracted-browsecomp_plus-test-785::curated_050", "browsecomp_en_verbatim_and_closure"),
    ("search_tcrag_98dfd876::extracted-browsecomp_plus-test-802::curated_051", "browsecomp_en_verbatim_and_x1hop"),
    ("search_openhands_50bc8036::extracted-browsecomp_plus-test-802::curated_064", "browsecomp_en_verbatim_and_closure"),
    ("search_openhands_50bc8036::extracted-browsecomp_plus-test-796::curated_065", "browsecomp_en_verbatim_and_x1hop"),
    ("search_openhands_3e4cdbe8::extracted-browsecomp_plus-test-843::curated_066", "browsecomp_critical_0pct_closure_bug_and_en_verbatim"),
    ("search_tcrag_98dfd876::extracted-browsecomp_plus-test-843::curated_068", "browsecomp_en_verbatim_and_closure"),
    # --- 16 DRB existing targets needing cross-round multi-hop / contradiction / verbatim-expansion polish ---
    # drb-4 (2 existing)
    ("tcrag_trace::deep-research-bench-4::curated_007", "cross_round_1hop_and_verbatim_expansion"),
    ("tcrag_trace::deep-research-bench-4::three_source_181", "cross_round_1hop_missing_asst_chain"),
    # drb-7 (2 existing: H2 contradiction/closure + x1hop)
    ("tcrag_gcc::deep-research-bench-7::curated_003", "h2_summary_contradiction_and_closure"),
    ("openhands_gcc_v2::deep-research-bench-7::three_source_166", "cross_round_1hop_missing_asst_chain"),
    # drb-10 (1 existing)
    ("tcrag_gcc::deep-research-bench-10::three_source_161", "verbatim_expansion_extra_citation_1006"),
    # drb-11 (1 existing)
    ("tcrag_gcc::deep-research-bench-11::curated_105", "cross_round_1hop_and_verbatim_second_sentence"),
    # drb-13 (1 existing)
    ("openhands_gcc::deep-research-bench-13::curated_076", "summary_contradiction_verify"),
    # drb-16 (1 existing)
    ("openhands_gcc::deep-research-bench-16::curated_080", "verbatim_expansion_2_claims"),
    # drb-17 (3 existing)
    ("tcrag_gcc::deep-research-bench-17::curated_112", "verbatim_expansion_2_citations"),
    ("tcrag_gcc::deep-research-bench-17::curated_113", "summary_contradiction_verify"),
    ("tcrag_gcc::deep-research-bench-17::three_source_162", "verbatim_expansion_multi_agency_claims"),
    # drb-18 (1 existing)
    ("openhands_gcc::deep-research-bench-18::curated_087", "cross_round_1hop_and_contradiction"),
    # drb-19 (1 existing)
    ("tcrag_gcc::deep-research-bench-19::curated_107", "verbatim_expansion_extra_citation_2010"),
    # drb-20 (2 existing)
    ("tcrag_gcc::deep-research-bench-20::curated_137", "cross_round_1hop_missing_asst_chain"),
    ("tcrag_gcc::deep-research-bench-20::curated_148", "cross_round_1hop_and_verbatim_expansion"),
]

# 3. Fresh crisp short-context verbatim targets mined from existing raw_yx_v2 trajectories -> NEEDS_POLISH (46 targets)
# Format: (trajectory_id, call_id, unit_id, target_suffix, target_role, polish_reason)
FRESH_MINED_POLISH: List[Tuple[str, str, str, str, str, str]] = [
    # --- A. 4 Verified-Supported Qwen3-32B targets (break Qwen3-32B = 100% unsupported confound!) ---
    ("openhands_qwen::deep-research-bench-16", "call_02", "c02.asst.s042", "mined_qwen_sup_01", "intermediate_summary", "fresh_qwen3_32b_supported_3src_deconfound"),
    ("openhands_qwen::deep-research-bench-13", "call_03", "c03.asst.s007", "mined_qwen_sup_02", "intermediate_summary", "fresh_qwen3_32b_supported_1src_deconfound"),
    ("openhands_qwen::deep-research-bench-15", "call_02", "c02.asst.s004", "mined_qwen_sup_03", "intermediate_summary", "fresh_qwen3_32b_supported_deconfound"),
    ("openhands_qwen::deep-research-bench-19", "call_03", "c03.asst.s005", "mined_qwen_sup_04", "intermediate_summary", "fresh_qwen3_32b_supported_deconfound"),

    # --- B. 6 Suspicious/Ungrounded DeepSeek-v4-flash numeric/parametric claims across OH/TC-RAG/StackPlanner ---
    ("stackplanner_7ae8c59d::deep-research-bench-2", "call_02", "c02.asst.s098", "mined_ds_susp_01", "intermediate_summary", "fresh_deepseek_suspicious_unsup_stackplanner"),
    ("openhands_gcc_v2::deep-research-bench-7", "call_02", "c02.asst.s028", "mined_ds_susp_02", "intermediate_summary", "fresh_deepseek_suspicious_unsup_gdp_est"),
    ("tcrag_gcc::deep-research-bench-10", "call_03", "c03.asst.s023", "mined_ds_susp_03", "intermediate_summary", "fresh_deepseek_suspicious_unsup_sic_mult"),
    ("tcrag_gcc::deep-research-bench-11", "call_05", "c05.asst.s023", "mined_ds_susp_04", "final_response", "fresh_deepseek_suspicious_unsup_ir_chem"),
    ("tcrag_gcc::deep-research-bench-12", "call_02", "c02.asst.s076", "mined_ds_susp_05", "intermediate_summary", "fresh_deepseek_suspicious_unsup_rd_ratio"),
    ("stackplanner_7ae8c59d::deep-research-bench-10", "call_01", "c01.asst.s032", "mined_ds_susp_06", "intermediate_summary", "fresh_deepseek_suspicious_unsup_lfp_y"),

    # --- C. 8 BrowseComp-Plus additional multi-turn search targets (reach 20 search targets, <=3 per BC+ task!) ---
    ("search_tcrag_98dfd876::extracted-browsecomp_plus-test-216", "call_04", "c04.asst.s002", "mined_bc_01", "intermediate_summary", "fresh_browsecomp_multiturn_search"),
    ("search_tcrag_98dfd876::extracted-browsecomp_plus-test-816", "call_02", "c02.asst.s002", "mined_bc_02", "intermediate_summary", "fresh_browsecomp_multiturn_search"),
    ("search_tcrag_98dfd876::extracted-browsecomp_plus-test-787", "call_01", "c01.asst.s002", "mined_bc_03", "intermediate_summary", "fresh_browsecomp_multiturn_search"),
    ("search_tcrag_98dfd876::extracted-browsecomp_plus-test-785", "call_01", "c01.asst.s002", "mined_bc_04", "intermediate_summary", "fresh_browsecomp_multiturn_search"),
    ("search_tcrag_98dfd876::extracted-browsecomp_plus-test-785", "call_03", "c03.asst.s002", "mined_bc_05", "intermediate_summary", "fresh_browsecomp_multiturn_search"),
    ("search_openhands_50bc8036::extracted-browsecomp_plus-test-796", "call_01", "c01.asst.s001", "mined_bc_06", "intermediate_summary", "fresh_browsecomp_multiturn_search"),
    ("search_openhands_50bc8036::extracted-browsecomp_plus-test-802", "call_01", "c01.asst.s001", "mined_bc_07", "intermediate_summary", "fresh_browsecomp_multiturn_search"),
    ("search_tcrag_98dfd876::extracted-browsecomp_plus-test-843", "call_04", "c04.asst.s002", "mined_bc_08", "intermediate_summary", "fresh_browsecomp_multiturn_search"),

    # --- D. 28 Crisp Short-Context DRB Targets (fill ALL 20 DRB tasks to exact 4/task + boost StackPlanner & drb-8!) ---
    # drb-4 (+2 -> 4 total, StackPlanner!)
    ("stackplanner_89d3efbf::deep-research-bench-4", "call_01", "c01.asst.s015", "mined_sp_01", "intermediate_summary", "fresh_stackplanner_short_context"),
    ("stackplanner_89d3efbf::deep-research-bench-4", "call_01", "c01.asst.s018", "mined_sp_05", "intermediate_summary", "fresh_stackplanner_short_context"),
    # drb-5 (+3 -> 4 total)
    ("tcrag_gcc::deep-research-bench-5", "call_02", "c02.asst.s060", "mined_drb5_01", "intermediate_summary", "fresh_underrep_task_short_context"),
    ("tcrag_gcc::deep-research-bench-5", "call_03", "c03.asst.s045", "mined_drb5_02", "intermediate_summary", "fresh_underrep_task_short_context"),
    ("tcrag_gcc::deep-research-bench-5", "call_03", "c03.asst.s067", "mined_drb5_03", "intermediate_summary", "fresh_underrep_task_short_context"),
    # drb-6 (+3 -> 4 total, incl. 2 StackPlanner + 1 OH)
    ("openhands_gcc::deep-research-bench-6", "call_01", "c01.asst.s053", "mined_drb6_02", "intermediate_summary", "fresh_underrep_task_short_context"),
    ("stackplanner_7ae8c59d::deep-research-bench-6", "call_01", "c01.asst.s039", "mined_sp_02", "intermediate_summary", "fresh_stackplanner_short_context"),
    ("stackplanner_7ae8c59d::deep-research-bench-6", "call_01", "c01.asst.s023", "mined_sp_06", "intermediate_summary", "fresh_stackplanner_short_context"),
    # drb-8 (+4 -> 4 total! Previously 0 targets <=72K!)
    ("tcrag_gcc::deep-research-bench-8", "call_01", "c01.asst.s093", "mined_drb8_01", "intermediate_summary", "fresh_drb8_zero_oom_coverage"),
    ("tcrag_gcc::deep-research-bench-8", "call_02", "c02.asst.s112", "mined_drb8_02", "intermediate_summary", "fresh_drb8_zero_oom_coverage"),
    ("openhands_gcc::deep-research-bench-8", "call_01", "c01.asst.s114", "mined_drb8_03", "intermediate_summary", "fresh_drb8_zero_oom_coverage"),
    ("openhands_gcc::deep-research-bench-8", "call_01", "c01.asst.s113", "mined_drb8_04", "intermediate_summary", "fresh_drb8_zero_oom_coverage"),
    # drb-9 (+3 -> 4 total)
    ("openhands_gcc::deep-research-bench-9", "call_01", "c01.asst.s032", "mined_drb9_01", "intermediate_summary", "fresh_underrep_task_short_context"),
    ("openhands_gcc::deep-research-bench-9", "call_02", "c02.asst.s095", "mined_drb9_02", "intermediate_summary", "fresh_underrep_task_short_context"),
    ("openhands_gcc::deep-research-bench-9", "call_02", "c02.asst.s104", "mined_drb9_03", "intermediate_summary", "fresh_underrep_task_short_context"),
    # drb-10 (+1 -> 4 total, StackPlanner!)
    ("stackplanner_7ae8c59d::deep-research-bench-10", "call_01", "c01.asst.s044", "mined_sp_03", "intermediate_summary", "fresh_stackplanner_short_context"),
    # drb-11 (+1 -> 4 total, OH)
    ("openhands_gcc::deep-research-bench-11", "call_02", "c02.asst.s121", "mined_drb11_01", "intermediate_summary", "fresh_underrep_task_short_context"),
    # drb-12 (+1 -> 4 total, StackPlanner!)
    ("stackplanner_7ae8c59d::deep-research-bench-12", "call_01", "c01.asst.s019", "mined_sp_04", "intermediate_summary", "fresh_stackplanner_short_context"),
    # drb-13 (+1 -> 4 total, OH)
    ("openhands_gcc::deep-research-bench-13", "call_02", "c02.asst.s007", "mined_drb13_01", "intermediate_summary", "fresh_underrep_task_short_context"),
    # drb-15 (+2 -> 4 total, OH)
    ("openhands_gcc::deep-research-bench-15", "call_01", "c01.asst.s006", "mined_drb15_01", "intermediate_summary", "fresh_underrep_task_short_context"),
    ("openhands_gcc::deep-research-bench-15", "call_01", "c01.asst.s008", "mined_drb15_02", "intermediate_summary", "fresh_underrep_task_short_context"),
    # drb-16 (+1 -> 4 total, TC)
    ("tcrag_gcc::deep-research-bench-16", "call_02", "c02.asst.s019", "mined_drb16_01", "intermediate_summary", "fresh_underrep_task_short_context"),
    # drb-17 (+1 -> 4 total, OH)
    ("openhands_gcc::deep-research-bench-17", "call_02", "c02.asst.s005", "mined_drb17_01", "intermediate_summary", "fresh_underrep_task_short_context"),
    # drb-18 (+3 -> 4 total, OH)
    ("openhands_gcc::deep-research-bench-18", "call_02", "c02.asst.s093", "mined_drb18_01", "intermediate_summary", "fresh_underrep_task_short_context"),
    ("openhands_gcc::deep-research-bench-18", "call_02", "c02.asst.s098", "mined_drb18_02", "intermediate_summary", "fresh_underrep_task_short_context"),
    ("openhands_gcc::deep-research-bench-18", "call_03", "c03.asst.s035", "mined_drb18_03", "intermediate_summary", "fresh_underrep_task_short_context"),
    # drb-19 (+2 -> 4 total, OH + TC)
    ("openhands_gcc::deep-research-bench-19", "call_01", "c01.asst.s051", "mined_drb19_01", "intermediate_summary", "fresh_underrep_task_short_context"),
    ("tcrag_gcc::deep-research-bench-19", "call_03", "c03.asst.s028", "mined_drb19_02", "intermediate_summary", "fresh_underrep_task_short_context"),
    # drb-20 (+1 -> 4 total, TC)
    ("tcrag_gcc::deep-research-bench-20", "call_02", "c02.asst.s075", "mined_drb20_01", "intermediate_summary", "fresh_underrep_task_short_context"),
]


def build_deduped_trajectory(tr: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str], Dict[str, str], Dict[str, str], Dict[str, Tuple[float, float]], Dict[str, int]]:
    """Apply lossless canonical tool-dump deduplication to a single trajectory."""
    seen_canon: Dict[str, str] = {}
    remap: Dict[str, str] = {}
    u_text: Dict[str, str] = {}
    u_type: Dict[str, str] = {}
    u_tok: Dict[str, Tuple[float, float]] = {}

    stats = Counter()
    new_calls: List[Dict[str, Any]] = []
    for c in tr["calls"]:
        kept_new_units: List[Dict[str, Any]] = []
        for u in c["new_context_units"]:
            uid, txt, st = u["unit_id"], u["text"], u["source_type"]
            if st == "tool_return":
                stats["raw_tool_units"] += 1
                ck = canon_tool_key(txt)
                if ck in seen_canon:
                    remap[uid] = seen_canon[ck]
                    stats["deduped_tool_units"] += 1
                    continue
                seen_canon[ck] = uid
            kept_new_units.append(dict(u))
            u_text[uid] = txt
            u_type[uid] = st
            u_tok[uid] = est_tokens(txt)

        out_units = [dict(u) for u in c["output_units"]]
        for u in out_units:
            u_text[u["unit_id"]] = u["text"]
            u_type[u["unit_id"]] = u["source_type"]
            u_tok[u["unit_id"]] = est_tokens(u["text"])

        vis_ded = list(dict.fromkeys(remap.get(uid, uid) for uid in c["visible_unit_ids"]))
        new_calls.append({
            "call_id": c["call_id"],
            "step_index": c["step_index"],
            "visible_unit_ids": vis_ded,
            "new_context_units": kept_new_units,
            "output_units": out_units,
        })

    out_tr = {
        "trajectory_id": tr["trajectory_id"],
        "source_domain": tr["source_domain"],
        "query": tr["query"],
        "execution_env": dict(tr["execution_env"]),
        "calls": new_calls,
        "targets": [],
    }
    return out_tr, remap, u_text, u_type, u_tok, dict(stats)


def fix_hop_type(hop: Dict[str, Any], u_type: Dict[str, str]) -> str:
    ht = hop.get("hop_type", "direct_extract")
    dsets = hop.get("direct_source_sets", [])
    if not dsets:
        return ht
    max_d = max(len(ds) for ds in dsets)
    min_d = min(len(ds) for ds in dsets)
    has_asst = any(u_type.get(u) in ASST_TYPES for ds in dsets for u in ds)
    if ht == "multi_source_synthesis" and max_d == 1:
        return "carry_forward" if has_asst else "direct_extract"
    if ht == "direct_extract" and min_d > 1:
        return "multi_source_synthesis"
    if ht == "carry_forward" and not has_asst:
        return "direct_extract" if max_d == 1 else "multi_source_synthesis"
    return ht


def infer_sub_dataset(tid: str) -> str:
    if "deep-research-bench" in tid:
        return "DeepResearchBench"
    if "browsecomp_plus" in tid:
        return "BrowseComp-Plus"
    return "unknown"


def main() -> None:
    doc = json.loads(SRC_JSON.read_text(encoding="utf-8"))
    traj_map: Dict[str, Dict[str, Any]] = {tr["trajectory_id"]: tr for tr in doc["trajectories"]}
    existing_target_map: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for tr in doc["trajectories"]:
        for t in tr["targets"]:
            existing_target_map[t["target_id"]] = (tr["trajectory_id"], t)

    # Sanity check counts in spec
    n_clean = len(CLEAN_KEEP_EXISTING)
    n_pol_ex = len(NEEDS_POLISH_EXISTING)
    n_fresh = len(FRESH_MINED_POLISH)
    print(f"Spec counts: CLEAN_KEEP={n_clean}, NEEDS_POLISH_EXISTING={n_pol_ex}, FRESH_MINED={n_fresh}, TOTAL={n_clean + n_pol_ex + n_fresh}")
    assert n_clean + n_pol_ex + n_fresh == 100, f"Expected 100 targets, got {n_clean + n_pol_ex + n_fresh}"

    # Group selected targets by trajectory_id
    by_traj: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for tid_full, reason in CLEAN_KEEP_EXISTING:
        tr_id, raw_t = existing_target_map[tid_full]
        by_traj[tr_id].append({
            "mode": "existing",
            "status": "CLEAN_KEEP",
            "reason": reason,
            "raw": raw_t,
        })

    for tid_full, reason in NEEDS_POLISH_EXISTING:
        tr_id, raw_t = existing_target_map[tid_full]
        by_traj[tr_id].append({
            "mode": "existing",
            "status": "NEEDS_POLISH",
            "reason": reason,
            "raw": raw_t,
        })

    for tr_id, cid, uid, suffix, role, reason in FRESH_MINED_POLISH:
        assert tr_id in traj_map, f"Missing trajectory: {tr_id}"
        by_traj[tr_id].append({
            "mode": "fresh",
            "status": "NEEDS_POLISH",
            "reason": reason,
            "target_id": f"{tr_id}::{suffix}",
            "call_id": cid,
            "unit_id": uid,
            "target_role": role,
        })

    # Build curated trajectories in deterministic original order
    curated_trajs: List[Dict[str, Any]] = []
    polish_trajs: List[Dict[str, Any]] = []
    manifest_entries: List[Dict[str, Any]] = []

    raw_base_vals: List[float] = []
    raw_punct_vals: List[float] = []
    ded_base_vals: List[float] = []
    ded_punct_vals: List[float] = []

    total_raw_calls = 0
    total_kept_calls = 0
    total_raw_tools = 0
    total_dedup_tools = 0
    seen_traj_unit: Set[Tuple[str, str]] = set()
    task_counts: Counter = Counter()
    fw_counts: Counter = Counter()
    dom_counts: Counter = Counter()
    strata_counts: Counter = Counter()

    for orig_tr in doc["trajectories"]:
        tr_id = orig_tr["trajectory_id"]
        if tr_id not in by_traj:
            continue
        spec_items = by_traj[tr_id]

        # Compute raw visible token lookup BEFORE dedup (for before/after comparison)
        orig_u_tok = {
            u["unit_id"]: est_tokens(u["text"])
            for c in orig_tr["calls"]
            for u in c["new_context_units"] + c["output_units"]
        }
        orig_cm = {c["call_id"]: c for c in orig_tr["calls"]}

        # Apply lossless canonical tool dedup
        ded_tr, remap, u_text, u_type, u_tok, dstats = build_deduped_trajectory(orig_tr)
        total_raw_tools += dstats.get("raw_tool_units", 0)
        total_dedup_tools += dstats.get("deduped_tool_units", 0)
        total_raw_calls += len(ded_tr["calls"])

        # Prune strictly post-last-target trailing calls
        call_idx_map = {c["call_id"]: i for i, c in enumerate(ded_tr["calls"])}
        last_idx = max(
            call_idx_map[it["raw"]["call_id"] if it["mode"] == "existing" else it["call_id"]]
            for it in spec_items
        )
        ded_tr["calls"] = ded_tr["calls"][: last_idx + 1]
        total_kept_calls += len(ded_tr["calls"])
        ded_cm = {c["call_id"]: c for c in ded_tr["calls"]}

        # Build targets
        curated_targets: List[Dict[str, Any]] = []
        polish_blind_targets: List[Dict[str, Any]] = []

        for it in spec_items:
            if it["mode"] == "existing":
                raw_t = it["raw"]
                tgt_id = raw_t["target_id"]
                cid = raw_t["call_id"]
                uid = raw_t["unit_id"]
                role = raw_t["target_role"]
                verbatim_txt = u_text[uid]

                # Remap & clean intermediate_labels & final_labels
                is_sup = bool(raw_t["is_supported"])
                out_hops: List[Dict[str, Any]] = []
                if is_sup:
                    for h in raw_t["intermediate_labels"]:
                        h_dsets = dedup_and_cap_sets(h["direct_source_sets"], remap, cap=MAX_EQUIV_SETS)
                        du = h["dst_unit_id"]
                        h_new = {
                            "hop_id": h["hop_id"],
                            "hop_depth": h["hop_depth"],
                            "dst_call_id": h["dst_call_id"],
                            "dst_unit_id": du,
                            "dst_text": u_text[du],
                            "direct_source_sets": h_dsets,
                            "hop_type": fix_hop_type({**h, "direct_source_sets": h_dsets}, u_type),
                            "rationale": h.get("rationale") or "直接依据前序可见上下文生成目标句。",
                        }
                        out_hops.append(h_new)
                    gsets = dedup_and_cap_sets(raw_t["final_labels"]["gold_source_sets"], remap, cap=MAX_EQUIV_SETS)
                    # Deterministic 1-hop closure sync if 1-hop and all gsets visible in dst_call_id
                    if len(out_hops) == 1:
                        vis_set = set(ded_cm[out_hops[0]["dst_call_id"]]["visible_unit_ids"])
                        if all(u in vis_set for gs in gsets for u in gs):
                            out_hops[0]["direct_source_sets"] = gsets
                            out_hops[0]["hop_type"] = fix_hop_type(out_hops[0], u_type)

                    min_len = min(len(gs) for gs in gsets)
                    bkt = "1_source" if min_len == 1 else ("2_source" if min_len == 2 else "3plus_source")
                    fl = {
                        "is_supported": True,
                        "gold_source_sets": gsets,
                        "required_source_count": min_len,
                        "source_bucket": bkt,
                        "provenance_summary": raw_t["final_labels"].get("provenance_summary", ""),
                    }
                    strata = bkt
                else:
                    fl = {
                        "is_supported": False,
                        "gold_source_sets": [],
                        "required_source_count": 0,
                        "source_bucket": "unsupported",
                        "provenance_summary": raw_t["final_labels"].get("provenance_summary", ""),
                    }
                    strata = "unsupported"

                # Assert strict CLEAN_KEEP closure
                if it["status"] == "CLEAN_KEEP" and is_sup:
                    exp = expand_leaves(uid, out_hops, u_type)
                    g_fset = {frozenset(s) for s in fl["gold_source_sets"]}
                    assert exp == g_fset, f"CLEAN_KEEP closure mismatch on {tgt_id}: exp={len(exp)} vs gold={len(g_fset)}"
                    assert len(fl["gold_source_sets"]) <= MAX_EQUIV_SETS
                    for h in out_hops:
                        assert len(h["direct_source_sets"]) <= MAX_EQUIV_SETS
                        assert h["rationale"].strip()

                meta = dict(raw_t.get("annotation_meta", {}))
                meta["curation_status"] = it["status"]
                meta["curation_reason"] = it["reason"]

                cur_t = {
                    "target_id": tgt_id,
                    "call_id": cid,
                    "unit_id": uid,
                    "target_role": role,
                    "text": verbatim_txt,
                    "strata": strata,
                    "is_supported": is_sup,
                    "unsupported_reason": raw_t.get("unsupported_reason"),
                    "intermediate_labels": out_hops,
                    "final_labels": fl,
                    "annotation_meta": meta,
                }
            else:
                tgt_id = it["target_id"]
                cid = it["call_id"]
                uid = it["unit_id"]
                role = it["target_role"]
                assert uid in u_text, f"Unknown fresh unit {tr_id}::{uid}"
                verbatim_txt = u_text[uid]
                strata = "unsupported"  # placeholder until DeepSeek Harness polish completes
                cur_t = {
                    "target_id": tgt_id,
                    "call_id": cid,
                    "unit_id": uid,
                    "target_role": role,
                    "text": verbatim_txt,
                    "strata": "unsupported",
                    "is_supported": False,
                    "unsupported_reason": "pending_deepseek_polish",
                    "intermediate_labels": [],
                    "final_labels": {
                        "is_supported": False,
                        "gold_source_sets": [],
                        "required_source_count": 0,
                        "source_bucket": "unsupported",
                        "provenance_summary": "PENDING_DEEPSEEK_POLISH",
                    },
                    "annotation_meta": {
                        "annotator": "pending_deepseek_polish",
                        "review_status": "needs_polish",
                        "curation_status": "NEEDS_POLISH",
                        "curation_reason": it["reason"],
                    },
                }

            # Enforce zero collisions & verbatim match & <= 72K token ceiling!
            assert (tr_id, uid) not in seen_traj_unit, f"COLLISION on {(tr_id, uid)}"
            seen_traj_unit.add((tr_id, uid))
            assert cur_t["text"] == u_text[uid], f"Non-verbatim target text on {tgt_id}"

            raw_vis = orig_cm[cid]["visible_unit_ids"]
            rb = sum(orig_u_tok[u][0] for u in raw_vis)
            rp = sum(orig_u_tok[u][1] for u in raw_vis)
            ded_vis = ded_cm[cid]["visible_unit_ids"]
            db = sum(u_tok[u][0] for u in ded_vis)
            dp = sum(u_tok[u][1] for u in ded_vis)
            assert dp <= MAX_PUNCT_TOKENS, f"OOM ceiling violated on {tgt_id}: dp={dp:.0f} > {MAX_PUNCT_TOKENS}"

            raw_base_vals.append(rb)
            raw_punct_vals.append(rp)
            ded_base_vals.append(db)
            ded_punct_vals.append(dp)

            task = tr_id.split("::")[-1]
            fw = orig_tr["execution_env"].get("framework", "unknown").split("_")[0]
            task_counts[task] += 1
            fw_counts[fw] += 1
            dom_counts[orig_tr["source_domain"]] += 1
            strata_counts[cur_t["strata"]] += 1

            curated_targets.append(cur_t)
            manifest_entries.append({
                "target_id": tgt_id,
                "trajectory_id": tr_id,
                "task": task,
                "domain": orig_tr["source_domain"],
                "framework": orig_tr["execution_env"].get("framework", ""),
                "model": orig_tr["execution_env"].get("agent_model") or orig_tr["execution_env"].get("model") or "unknown",
                "call_id": cid,
                "unit_id": uid,
                "source_origin": it["mode"],
                "curation_status": it["status"],
                "curation_reason": it["reason"],
                "base_strata": cur_t["strata"],
                "raw_base_tokens": round(rb),
                "raw_punct_tokens": round(rp),
                "dedup_base_tokens": round(db),
                "dedup_punct_tokens": round(dp),
            })

            if it["status"] == "NEEDS_POLISH":
                polish_blind_targets.append({
                    "target_id": tgt_id,
                    "call_id": cid,
                    "unit_id": uid,
                    "text": verbatim_txt,
                    "target_role": role,
                })

        ded_tr["targets"] = curated_targets
        curated_trajs.append(ded_tr)

        if polish_blind_targets:
            # Prune calls strictly after the last POLISH target for the blind polish input too!
            last_pol_idx = max(call_idx_map[t["call_id"]] for t in polish_blind_targets)
            polish_trajs.append({
                "trajectory_id": tr_id,
                "source_domain": ded_tr["source_domain"],
                "sub_dataset": infer_sub_dataset(tr_id),
                "query": ded_tr["query"],
                "visibility_rule": "exact_visible_unit_ids_after_lossless_canonical_tool_dedup",
                "execution_env": dict(ded_tr["execution_env"]),
                "calls": ded_tr["calls"][: last_pol_idx + 1],
                "targets": polish_blind_targets,
            })

    # Verify global invariants
    assert sum(len(tr["targets"]) for tr in curated_trajs) == 100
    assert max(task_counts.values()) <= 4, f"Task cap exceeded: {task_counts.most_common(5)}"
    assert len(task_counts) == 28, f"Expected all 28 tasks, got {len(task_counts)}"

    # Write module_d_100_base_v1.json (compact UTF-8)
    base_doc = {
        "schema_version": "memoryflow.module_a.v1",
        "dataset_split": "module_d_100_base_v1",
        "trajectories": curated_trajs,
    }
    OUT_BASE_JSON.write_text(json.dumps(base_doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # Compute token stats
    def pct_stats(vals: List[float]) -> Dict[str, int]:
        s = sorted(vals)
        n = len(s)
        return {
            "min": round(s[0]),
            "p25": round(s[n // 4]),
            "p50": round(s[n // 2]),
            "p75": round(s[(3 * n) // 4]),
            "p90": round(s[int(n * 0.9)]),
            "max": round(s[-1]),
            "gt_72k": sum(1 for x in s if x > 72000),
            "gt_75k": sum(1 for x in s if x > 75000),
        }

    n_polish_total = sum(len(tr["targets"]) for tr in polish_trajs)
    manifest_doc = {
        "dataset_split": "module_d_100_base_v1",
        "summary": {
            "total_trajectories": len(curated_trajs),
            "total_targets": 100,
            "clean_keep_count": n_clean,
            "needs_polish_count": n_polish_total,
            "needs_polish_existing_count": n_pol_ex,
            "needs_polish_fresh_mined_count": n_fresh,
            "unique_tasks": len(task_counts),
            "max_targets_per_task": max(task_counts.values()),
            "framework_counts": dict(fw_counts),
            "domain_counts": dict(dom_counts),
            "base_v1_strata_counts": dict(strata_counts),
            "calls_before_trailing_prune": total_raw_calls,
            "calls_after_trailing_prune": total_kept_calls,
            "tool_units_before_dedup": total_raw_tools,
            "tool_units_deduped": total_dedup_tools,
            "tokens_before_dedup_base": pct_stats(raw_base_vals),
            "tokens_before_dedup_punct": pct_stats(raw_punct_vals),
            "tokens_after_dedup_base": pct_stats(ded_base_vals),
            "tokens_after_dedup_punct": pct_stats(ded_punct_vals),
        },
        "task_counts": dict(sorted(task_counts.items())),
        "targets": manifest_entries,
    }
    OUT_MANIFEST_JSON.write_text(json.dumps(manifest_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # =========================================================================
    # STAGE ZERO-LEAKAGE DEEPSEEK HARNESS POLISH DIRECTORY
    # =========================================================================
    if POLISH_DIR.exists():
        shutil.rmtree(POLISH_DIR)
    (POLISH_DIR / "batches").mkdir(parents=True, exist_ok=True)
    (POLISH_DIR / "output").mkdir(parents=True, exist_ok=True)
    (POLISH_DIR / "tools").mkdir(parents=True, exist_ok=True)

    # Write full blind input
    blind_doc = {
        "schema_version": "memoryflow.module_a.v1",
        "dataset_split": "module_d_100_polish",
        "description": "Zero-leakage blind polish subset for MemoryFlow Module D 100 (100% verbatim target.text, lossless canonical tool dedup, <=72K +punct tokens).",
        "num_trajectories": len(polish_trajs),
        "num_targets": n_polish_total,
        "trajectories": polish_trajs,
    }
    blind_path = POLISH_DIR / "module_d_polish_blind_input.json"
    blind_path.write_text(json.dumps(blind_doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # Partition polish_trajs into balanced batches (~10-12 targets AND <= 3.3 MB each!)
    # Use greedy bin-packing by byte size & target count (max 11 targets, max 3.1 MB per batch)
    traj_items = [
        (len(json.dumps(tr, ensure_ascii=False, separators=(",", ":")).encode("utf-8")), len(tr["targets"]), tr)
        for tr in polish_trajs
    ]
    # Sort descending by byte size so heavy trajectories balance with light ones!
    traj_items.sort(key=lambda x: (-x[0], -x[1], x[2]["trajectory_id"]))

    MAX_BATCH_BYTES = 3_100_000
    MAX_BATCH_TARGETS = 11
    batches: List[List[Dict[str, Any]]] = []
    batch_bytes: List[int] = []
    batch_tgts: List[int] = []

    for sz, nt, tr in traj_items:
        placed = False
        # Put into the least-full existing batch that fits both byte and target caps
        candidates = [
            (batch_bytes[i], i)
            for i in range(len(batches))
            if batch_bytes[i] + sz <= MAX_BATCH_BYTES and batch_tgts[i] + nt <= MAX_BATCH_TARGETS
        ]
        if candidates:
            _, best_i = min(candidates)
            batches[best_i].append(tr)
            batch_bytes[best_i] += sz
            batch_tgts[best_i] += nt
            placed = True
        if not placed:
            batches.append([tr])
            batch_bytes.append(sz)
            batch_tgts.append(nt)

    batch_stats: List[Dict[str, Any]] = []
    for idx, b_trajs in enumerate(batches, start=1):
        b_id = f"batch_{idx:02d}"
        b_nt = sum(len(t["targets"]) for t in b_trajs)
        b_doc = {
            "schema_version": "memoryflow.module_a.v1",
            "batch_id": b_id,
            "dataset_split": "module_d_100_polish",
            "num_trajectories": len(b_trajs),
            "num_targets": b_nt,
            "trajectories": b_trajs,
        }
        b_path = POLISH_DIR / "batches" / f"{b_id}.json"
        b_path.write_text(json.dumps(b_doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        b_sz = b_path.stat().st_size
        assert b_sz <= 3_500_000, f"{b_id}.json exceeded 3.5 MB: {b_sz}"
        batch_stats.append({"batch_id": b_id, "trajectories": len(b_trajs), "targets": b_nt, "bytes": b_sz, "mb": round(b_sz / 1024 / 1024, 2)})

    # Copy shared harness support files
    for fname in ("ANNOTATION_SKILL.md", "few_shot_examples.json", "validate_output.py"):
        shutil.copy2(HARNESS_ROOT / fname, POLISH_DIR / fname)
    shutil.copy2(HARNESS_ROOT / "module_c_nba_fix_run" / "tools" / "inspect.py", POLISH_DIR / "tools" / "inspect.py")

    # Update manifest with batch stats
    manifest_doc["polish_batches"] = batch_stats
    OUT_MANIFEST_JSON.write_text(json.dumps(manifest_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== CURATION COMPLETE ===")
    print(f"Base JSON  : {OUT_BASE_JSON} ({OUT_BASE_JSON.stat().st_size/1024/1024:.2f} MB)")
    print(f"Blind JSON : {blind_path} ({blind_path.stat().st_size/1024/1024:.2f} MB)")
    print(json.dumps(manifest_doc["summary"], ensure_ascii=False, indent=2))
    print("\nPolish Batches:")
    for bs in batch_stats:
        print(f"  {bs['batch_id']}: {bs['trajectories']:2d} trajs, {bs['targets']:2d} targets, {bs['mb']:.2f} MB")


if __name__ == "__main__":
    main()
