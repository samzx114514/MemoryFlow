#!/usr/bin/env python3
"""Wave 2A Runner 3: Bespoke-MiniCheck-7B (EMNLP 2024, InternLM2-7B Fact-Checking NLI).

Faithfully reproduces `Liyan06/MiniCheck` (`LLMCheck`) prompt template and calibrated support
probability P(supported | document, claim), accelerated via vLLM continuous batching + prefix caching
(with automatic HF Transformers SDPA fallback if needed), plus level-synchronized BFS batching for
exact Wave 1 M2 Decoupled Forest traversal.

Long-document handling:
  - Concatenated visible leaves exceeding `max_chunk_tokens=24000` (inside MiniCheck-7B's 32,768
    context window) are split into contiguous non-overlapping chunks and aggregated with `max(P)`
    matching official `MiniCheck` chunking (0 truncation loss on 75K-token DR2 trajectories!).

Produces & immediately scores ALL variants via `score_module_a.py`:
  - `flat_top5`, `flat_top10` (no abstention)
  - `flat_thresh05` (per-unit P >= 0.5)
  - `flat_fulldoc_thresh05`, `flat_fulldoc_top5` (FullDoc Gate P_fulldoc >= 0.5)
  - `forest_nat`, `forest_nat_gated`, `forest_top5`, `forest_top10` (exact Wave 1 M2 Forest)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

from mf_common import (
    BASE_DIR,
    DATA_DIR,
    LEAF_SOURCE_TYPES,
    PRED_DIR,
    SCORES_DIR,
    check_gpu_idle_or_fail,
    format_brief_line,
    index_trajectory,
    load_dataset,
    rank_score_dict,
    run_scorer,
    score_module_b_subdomains,
    trace_forest,
)

DEFAULT_MODEL_PATH = str(BASE_DIR / "cache" / "Bespoke-MiniCheck-7B")

# Exact official constants from Liyan06/MiniCheck/minicheck/utils.py
SYSTEM_PROMPT = (
    "Determine whether the provided claim is consistent with the corresponding document. "
    "Consistency in this context implies that all information presented in the claim is "
    "substantiated by the document. If not, it should be considered inconsistent. "
    'Please assess the claim\'s consistency with the document by responding with either "Yes" or "No".'
)
USER_PROMPT = "Document: [DOCUMENT]\nClaim: [CLAIM]"


class MiniCheckWave2AScorer:
    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        *,
        backend: str = "auto",
        max_length: int = 32768,
        max_chunk_tokens: int = 24000,
        hf_batch_size: int = 48,
        vllm_gpu_mem: float = 0.85,
    ) -> None:
        from transformers import AutoTokenizer

        self.model_path = model_path
        self.max_length = max_length
        self.max_chunk_tokens = max_chunk_tokens
        self.hf_batch_size = hf_batch_size
        self.backend_used = ""
        self.llm = None
        self.model = None

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=True
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Precompute exact token IDs whose stripped lowercase text is "yes"
        self.yes_ids: Set[int] = set()
        for tok_str in ["Yes", "yes", "YES", " Yes", " yes"]:
            ids = self.tokenizer.encode(tok_str, add_special_tokens=False)
            if len(ids) == 1:
                dec = self.tokenizer.decode([ids[0]]).strip().lower()
                if dec == "yes":
                    self.yes_ids.add(ids[0])

        use_vllm = backend in ("auto", "vllm")
        if use_vllm:
            try:
                from vllm import LLM, SamplingParams

                self.vllm_sampling_params = SamplingParams(
                    max_tokens=1,
                    temperature=0.0,
                    logprobs=5,
                )
                self.llm = LLM(
                    model=model_path,
                    dtype="bfloat16",
                    trust_remote_code=True,
                    max_model_len=max_length,
                    gpu_memory_utilization=vllm_gpu_mem,
                    enable_prefix_caching=True,
                    disable_log_stats=True,
                )
                self.backend_used = "vllm"
            except Exception as e:
                if backend == "vllm":
                    raise
                print(f"[MiniCheck WARN] vLLM init failed ({e}); falling back to HF Transformers!", flush=True)
                self.llm = None
                gc.collect()
                torch.cuda.empty_cache()

        if self.llm is None:
            from transformers import AutoModelForCausalLM

            self.model = (
                AutoModelForCausalLM.from_pretrained(
                    model_path,
                    local_files_only=True,
                    trust_remote_code=True,
                    dtype=torch.bfloat16,
                )
                .to("cuda")
                .eval()
            )
            self.model.requires_grad_(False)
            self.backend_used = "hf_transformers"

        self.load_seconds = time.perf_counter() - t0
        self.reset_stats()

    def reset_stats(self) -> None:
        self.pair_cache: Dict[Tuple[str, str], float] = {}
        self.total_pairs_scored = 0
        self.total_batches = 0
        self.chunked_fulldoc_targets = 0
        self.max_prompt_tokens = 0
        if self.backend_used != "vllm":
            torch.cuda.reset_peak_memory_stats()

    def _format_prompt(self, doc: str, claim: str) -> str:
        user_prompt = USER_PROMPT.replace("[DOCUMENT]", doc).replace("[CLAIM]", claim)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    def _truncate_prompt_ids(self, prompt_ids: List[int]) -> List[int]:
        limit = self.max_length - 4
        if len(prompt_ids) <= limit:
            return prompt_ids
        return prompt_ids[:limit]

    def _score_uncached_vllm(self, pairs: List[Tuple[str, str]]) -> List[float]:
        # Tokenize and cap at max_length - 4 so vLLM never raises prompt-too-long
        prompts_tok = []
        for d, c in pairs:
            p = self._format_prompt(d, c)
            ids = self._truncate_prompt_ids(self.tokenizer.encode(p, add_special_tokens=False))
            self.max_prompt_tokens = max(self.max_prompt_tokens, len(ids))
            prompts_tok.append({"prompt_token_ids": ids})

        out_probs: List[float] = []
        # Process in chunks of 4096 prompts to report steady progress and keep host RAM tidy
        chunk_sz = 4096
        for start in range(0, len(prompts_tok), chunk_sz):
            sub = prompts_tok[start : start + chunk_sz]
            outputs = self.llm.generate(sub, self.vllm_sampling_params, use_tqdm=False)
            self.total_batches += 1
            for req_out in outputs:
                p_yes = 0.0
                if req_out.outputs and req_out.outputs[0].logprobs:
                    lp_dict = req_out.outputs[0].logprobs[0]
                    for tok_id, lp_obj in lp_dict.items():
                        lp_val = lp_obj.logprob if hasattr(lp_obj, "logprob") else float(lp_obj)
                        if tok_id in self.yes_ids:
                            p_yes += math.exp(lp_val)
                        else:
                            dec = (lp_obj.decoded_token if hasattr(lp_obj, "decoded_token") and lp_obj.decoded_token is not None else self.tokenizer.decode([tok_id])).strip().lower()
                            if dec == "yes":
                                p_yes += math.exp(lp_val)
                out_probs.append(min(1.0, max(0.0, float(p_yes))))
        return out_probs

    def _score_uncached_hf(self, pairs: List[Tuple[str, str]]) -> List[float]:
        prompts = [self._format_prompt(d, c) for d, c in pairs]
        enc_list = [
            self._truncate_prompt_ids(self.tokenizer.encode(p, add_special_tokens=False))
            for p in prompts
        ]
        for ids in enc_list:
            self.max_prompt_tokens = max(self.max_prompt_tokens, len(ids))

        order = sorted(range(len(pairs)), key=lambda i: len(enc_list[i]))
        out_probs = [0.0] * len(pairs)
        pos = 0
        pad_id = int(self.tokenizer.pad_token_id)

        with torch.inference_mode():
            while pos < len(order):
                cur_max_len = len(enc_list[order[pos]])
                if cur_max_len > 4096:
                    bs = 1
                elif cur_max_len > 1536:
                    bs = 4
                elif cur_max_len > 512:
                    bs = 16
                else:
                    bs = self.hf_batch_size

                batch_idxs = order[pos : pos + bs]
                while len(batch_idxs) > 1 and len(enc_list[batch_idxs[-1]]) > max(512, 2 * cur_max_len):
                    batch_idxs = batch_idxs[:-1]
                pos += len(batch_idxs)

                max_l = max(len(enc_list[i]) for i in batch_idxs)
                input_ids = torch.full((len(batch_idxs), max_l), pad_id, dtype=torch.long, device="cuda")
                attn_mask = torch.zeros((len(batch_idxs), max_l), dtype=torch.long, device="cuda")
                for bi, idx in enumerate(batch_idxs):
                    seq = enc_list[idx]
                    sl = len(seq)
                    input_ids[bi, max_l - sl :] = torch.tensor(seq, dtype=torch.long, device="cuda")
                    attn_mask[bi, max_l - sl :] = 1

                outputs = self.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                last_logits = outputs.logits[:, -1, :].float()
                probs = torch.softmax(last_logits, dim=-1)
                top5_vals, top5_ids = torch.topk(probs, k=5, dim=-1)
                for bi, idx in enumerate(batch_idxs):
                    p_yes = 0.0
                    for v, tid in zip(top5_vals[bi].tolist(), top5_ids[bi].tolist()):
                        if tid in self.yes_ids or self.tokenizer.decode([tid]).strip().lower() == "yes":
                            p_yes += float(v)
                    out_probs[idx] = p_yes
                del outputs, last_logits, probs, input_ids, attn_mask
                self.total_batches += 1

        return out_probs

    def score_pairs(self, pairs: Sequence[Tuple[str, str]]) -> List[float]:
        uncached: List[Tuple[str, str]] = []
        seen_new: Set[Tuple[str, str]] = set()
        for d, c in pairs:
            key = (d, c)
            if key not in self.pair_cache and key not in seen_new:
                seen_new.add(key)
                uncached.append(key)

        if uncached:
            if self.backend_used == "vllm":
                vals = self._score_uncached_vllm(uncached)
            else:
                vals = self._score_uncached_hf(uncached)
            for k, v in zip(uncached, vals):
                self.pair_cache[k] = float(v)
            self.total_pairs_scored += len(uncached)

        return [self.pair_cache[(d, c)] for d, c in pairs]

    def build_fulldoc_chunks(self, doc_units: Sequence[str], claim: str) -> List[str]:
        """Split concatenated document into <= max_chunk_tokens chunks (1 chunk if <= 24K tokens)."""
        full_doc = "\n".join(doc_units)
        # Fast char heuristic first (~3 chars/tok conservative bound): if < 45K chars, definitely < 24K tokens
        if len(full_doc) < 45000:
            return [full_doc]
        claim_toks = len(self.tokenizer.encode(claim, add_special_tokens=False))
        budget = max(4096, self.max_chunk_tokens - claim_toks - 512)
        if len(self.tokenizer.encode(full_doc, add_special_tokens=False)) <= budget:
            return [full_doc]

        self.chunked_fulldoc_targets += 1
        chunks: List[str] = []
        cur_units: List[str] = []
        cur_toks = 0
        for u in doc_units:
            ut = len(self.tokenizer.encode(u, add_special_tokens=False)) + 1
            if cur_units and cur_toks + ut > budget:
                chunks.append("\n".join(cur_units))
                cur_units = [u]
                cur_toks = ut
            else:
                cur_units.append(u)
                cur_toks += ut
        if cur_units:
            chunks.append("\n".join(cur_units))
        return chunks if chunks else [full_doc]

    def shutdown(self) -> None:
        if self.llm is not None:
            del self.llm
            self.llm = None
        if self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        torch.cuda.empty_cache()


def run_one_dataset(
    scorer: MiniCheckWave2AScorer,
    ds_tag: str,
    gold_path: Path,
    *,
    threshold: float = 0.5,
    run_forest: bool = True,
) -> Dict[str, Any]:
    data = load_dataset(gold_path)
    scorer.reset_stats()
    t0 = time.perf_counter()

    trajs = data.get("trajectories", [])
    traj_indices = []
    for traj in trajs:
        traj_indices.append(index_trajectory(traj))

    # ---- Phase 1: Batch-score ALL FullDoc chunks + ALL Target-Call visible pairs in ONE pass ----
    target_records = []
    phase1_pairs: List[Tuple[str, str]] = []
    for ti, traj in enumerate(trajs):
        unit_map, call_map, unit_to_call = traj_indices[ti]
        for target in traj.get("targets", []):
            tid = target["target_id"]
            cid = target["call_id"]
            uid = target["unit_id"]
            claim_text = target.get("text") or unit_map.get(uid, {}).get("text", "")
            vis_ids = list(call_map[cid].get("visible_unit_ids", []))
            leaf_ids = [u for u in vis_ids if unit_map.get(u, {}).get("source_type") in LEAF_SOURCE_TYPES]
            leaf_texts = [unit_map[u].get("text", "") for u in leaf_ids]
            fd_chunks = scorer.build_fulldoc_chunks(leaf_texts, claim_text)

            for ch in fd_chunks:
                phase1_pairs.append((ch, claim_text))
            for u in vis_ids:
                phase1_pairs.append((unit_map[u].get("text", ""), claim_text))

            target_records.append({
                "ti": ti,
                "target": target,
                "tid": tid,
                "cid": cid,
                "uid": uid,
                "claim_text": claim_text,
                "vis_ids": vis_ids,
                "leaf_ids": leaf_ids,
                "fd_chunks": fd_chunks,
            })

    print(
        f"[MiniCheck {ds_tag}] Phase 1 (Flat + FullDoc): {len(target_records)} targets, "
        f"{len(phase1_pairs)} raw pairs (chunked_fulldoc={scorer.chunked_fulldoc_targets})...",
        flush=True,
    )
    scorer.score_pairs(phase1_pairs)
    t_phase1 = time.perf_counter() - t0
    print(
        f"[MiniCheck {ds_tag}] Phase 1 done in {t_phase1:.1f}s | unique_pairs={scorer.total_pairs_scored} "
        f"max_tok={scorer.max_prompt_tokens}",
        flush=True,
    )

    # ---- Phase 2: Level-Synchronized BFS pre-scoring for exact Wave 1 M2 Forest ----
    # Guarantees 100% cache hit when calling mf_common.trace_forest while maximizing batching!
    if run_forest:
        hop_top_k = 8
        hop_rel_floor = 0.05
        max_depth = 12
        min_branch_mass = 0.01

        # Track per-target BFS frontier: list of (dst_uid, dst_cid, mass)
        frontiers: List[List[Tuple[str, str, float]]] = [
            [(rec["uid"], rec["cid"], 1.0)] for rec in target_records
        ]
        expanded_sets: List[Set[str]] = [set() for _ in target_records]

        for depth in range(max_depth):
            # Gather all uncached pairs for current depth's frontier nodes
            depth_pairs: List[Tuple[str, str]] = []
            for ri, rec in enumerate(target_records):
                unit_map, call_map, _ = traj_indices[rec["ti"]]
                for dst_uid, dst_cid, _mass in frontiers[ri]:
                    if dst_uid in expanded_sets[ri]:
                        continue
                    d_text = rec["claim_text"] if (dst_uid == rec["uid"] and dst_cid == rec["cid"]) else unit_map.get(dst_uid, {}).get("text", "")
                    for su in call_map[dst_cid].get("visible_unit_ids", []):
                        key = (unit_map[su].get("text", ""), d_text)
                        if key not in scorer.pair_cache:
                            depth_pairs.append(key)

            if depth_pairs:
                t_d0 = time.perf_counter()
                scorer.score_pairs(depth_pairs)
                print(
                    f"[MiniCheck {ds_tag}] Forest depth={depth}: scored {len(depth_pairs)} raw pairs "
                    f"(total_unique={scorer.total_pairs_scored}) in {time.perf_counter()-t_d0:.1f}s",
                    flush=True,
                )

            # Advance frontier to depth + 1 mirroring exact mf_common.trace_forest rules
            next_frontiers: List[List[Tuple[str, str, float]]] = [[] for _ in target_records]
            any_next = False
            for ri, rec in enumerate(target_records):
                unit_map, call_map, unit_to_call = traj_indices[rec["ti"]]
                for dst_uid, dst_cid, mass in frontiers[ri]:
                    if dst_uid in expanded_sets[ri] or (depth > 0 and mass < min_branch_mass):
                        continue
                    expanded_sets[ri].add(dst_uid)
                    d_text = rec["claim_text"] if (dst_uid == rec["uid"] and dst_cid == rec["cid"]) else unit_map.get(dst_uid, {}).get("text", "")
                    d_vis = list(call_map[dst_cid].get("visible_unit_ids", []))
                    raw_scores = {u: scorer.pair_cache[(unit_map[u].get("text", ""), d_text)] for u in d_vis}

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
                    top_s = pos_items[0][1]
                    sel = [(u, s) for u, s in pos_items[:hop_top_k] if s >= hop_rel_floor * top_s]
                    if not sel:
                        sel = pos_items[:1]
                    denom = sum(s for _, s in sel)
                    for src_uid, s in sel:
                        u_obj = unit_map.get(src_uid)
                        if u_obj is None:
                            continue
                        contrib = mass * (s / denom)
                        if u_obj.get("source_type") not in LEAF_SOURCE_TYPES:
                            src_cid = unit_to_call.get(src_uid)
                            if src_cid is not None and src_uid not in expanded_sets[ri] and contrib >= min_branch_mass:
                                next_frontiers[ri].append((src_uid, src_cid, contrib))
                                any_next = True
            frontiers = next_frontiers
            if not any_next:
                break

    # ---- Phase 3: Assemble ALL predictions (exact mf_common.trace_forest, 100% cache hit) ----
    flat_top5, flat_top10, flat_thresh05 = [], [], []
    flat_fulldoc_thresh05, flat_fulldoc_top5 = [], []
    forest_nat, forest_nat_gated, forest_top5, forest_top10 = [], [], [], []
    fulldoc_diagnostics = []

    for rec in target_records:
        unit_map, call_map, unit_to_call = traj_indices[rec["ti"]]
        tid = rec["tid"]
        cid = rec["cid"]
        uid = rec["uid"]
        claim_text = rec["claim_text"]
        vis_ids = rec["vis_ids"]
        leaf_ids = rec["leaf_ids"]

        fd_probs = [scorer.pair_cache[(ch, claim_text)] for ch in rec["fd_chunks"]]
        p_fulldoc = max(fd_probs) if fd_probs else 0.0

        all_vis_scores = {u: scorer.pair_cache[(unit_map[u].get("text", ""), claim_text)] for u in vis_ids}
        leaf_scores = {u: all_vis_scores[u] for u in leaf_ids}
        ranked = rank_score_dict(leaf_scores)
        max_leaf_p = ranked[0][1] if ranked else 0.0

        fulldoc_diagnostics.append({
            "target_id": tid,
            "gold_is_supported": rec["target"].get("is_supported"),
            "source_bucket": rec["target"].get("final_labels", {}).get("source_bucket"),
            "p_fulldoc": round(p_fulldoc, 6),
            "n_fulldoc_chunks": len(rec["fd_chunks"]),
            "max_leaf_p": round(max_leaf_p, 6),
            "num_leaves_ge_thresh": sum(1 for _, s in ranked if s >= threshold),
        })

        flat_top5.append({
            "target_id": tid,
            "is_supported": True,
            "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked[:5]],
            "intermediate_predicted_hops": None,
        })
        flat_top10.append({
            "target_id": tid,
            "is_supported": True,
            "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked[:10]],
            "intermediate_predicted_hops": None,
        })

        above_th = [(u, s) for u, s in ranked if s >= threshold]
        flat_thresh05.append({
            "target_id": tid,
            "is_supported": len(above_th) > 0,
            "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in above_th],
            "intermediate_predicted_hops": None,
        })

        fd_sup = p_fulldoc >= threshold
        fd_sel = above_th if above_th else (ranked[:1] if (fd_sup and ranked) else [])
        flat_fulldoc_thresh05.append({
            "target_id": tid,
            "is_supported": fd_sup,
            "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in fd_sel] if fd_sup else [],
            "intermediate_predicted_hops": None,
        })
        flat_fulldoc_top5.append({
            "target_id": tid,
            "is_supported": fd_sup,
            "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked[:5]] if fd_sup else [],
            "intermediate_predicted_hops": None,
        })

        if run_forest:
            def local_fn(dst_uid: str, dst_cid: str) -> Dict[str, float]:
                if dst_uid == uid and dst_cid == cid:
                    return all_vis_scores
                d_text = unit_map.get(dst_uid, {}).get("text", "")
                d_vis = list(call_map[dst_cid].get("visible_unit_ids", []))
                d_pairs = [(unit_map[u].get("text", ""), d_text) for u in d_vis]
                d_probs = scorer.score_pairs(d_pairs)
                return {u: p for u, p in zip(d_vis, d_probs)}

            tr = trace_forest(
                uid, cid, unit_map, unit_to_call, local_fn,
                hop_top_k=8, hop_rel_floor=0.05, max_depth=12,
                leaf_top_k=10, leaf_cum_mass=0.80, leaf_rel_max=0.15,
                min_branch_mass=0.01,
            )
            all_leaves = tr["all_leaf_scores"]
            forest_nat.append({
                "target_id": tid,
                "is_supported": True,
                "final_predicted_sources": tr["final_predicted_sources"],
                "intermediate_predicted_hops": tr["intermediate_predicted_hops"],
            })
            forest_nat_gated.append({
                "target_id": tid,
                "is_supported": fd_sup,
                "final_predicted_sources": tr["final_predicted_sources"] if fd_sup else [],
                "intermediate_predicted_hops": tr["intermediate_predicted_hops"] if fd_sup else [],
            })
            forest_top5.append({
                "target_id": tid,
                "is_supported": True,
                "final_predicted_sources": all_leaves[:5],
                "intermediate_predicted_hops": tr["intermediate_predicted_hops"],
            })
            forest_top10.append({
                "target_id": tid,
                "is_supported": True,
                "final_predicted_sources": all_leaves[:10],
                "intermediate_predicted_hops": tr["intermediate_predicted_hops"],
            })

    elapsed = time.perf_counter() - t0
    if scorer.backend_used == "vllm":
        # Report actual GPU memory used via nvidia-smi / torch mem_get_info
        free_b, total_b = torch.cuda.mem_get_info()
        peak_vram = (total_b - free_b) / (1024 ** 3)
    else:
        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

    n_targets = len(target_records)
    base_meta = {
        "method_family": "minicheck7b",
        "version": f"Liyan06/MiniCheck Bespoke-MiniCheck-7B (EMNLP 2024, backend={scorer.backend_used})",
        "model_path": scorer.model_path,
        "backend": scorer.backend_used,
        "threshold": threshold,
        "dataset": ds_tag,
        "n_targets": n_targets,
        "total_unique_pairs_scored": scorer.total_pairs_scored,
        "total_batches": scorer.total_batches,
        "chunked_fulldoc_targets": scorer.chunked_fulldoc_targets,
        "max_prompt_tokens": scorer.max_prompt_tokens,
        "runtime_seconds": round(elapsed, 3),
        "per_target_seconds": round(elapsed / max(n_targets, 1), 4),
        "peak_vram_gib": round(peak_vram, 3),
    }

    (SCORES_DIR / f"minicheck7b_{ds_tag}_diagnostics.json").write_text(
        json.dumps({"meta": base_meta, "diagnostics": fulldoc_diagnostics}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    outputs = [
        ("flat_top5", flat_top5),
        ("flat_top10", flat_top10),
        ("flat_thresh05", flat_thresh05),
        ("flat_fulldoc_thresh05", flat_fulldoc_thresh05),
        ("flat_fulldoc_top5", flat_fulldoc_top5),
    ]
    if run_forest:
        outputs.extend([
            ("forest_nat", forest_nat),
            ("forest_nat_gated", forest_nat_gated),
            ("forest_top5", forest_top5),
            ("forest_top10", forest_top10),
        ])

    summary = {"meta": base_meta, "reports": {}}
    for tag, preds in outputs:
        p_out = PRED_DIR / f"minicheck7b_{ds_tag}_{tag}.json"
        e_out = SCORES_DIR / f"minicheck7b_{ds_tag}_{tag}_eval.json"
        p_out.write_text(
            json.dumps({"meta": dict(base_meta, variant=tag), "predictions": preds}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        rep = run_scorer(gold_path, p_out, e_out)
        print(format_brief_line(f"MiniCheck {ds_tag} {tag}", rep), flush=True)
        summary["reports"][tag] = {
            "final": rep["final_metrics"]["overall_supported"],
            "buckets": rep["final_metrics"]["by_source_bucket"],
            "intermediate": rep["intermediate_metrics"]["overall"],
            "unsupported": rep["unsupported_metrics"],
        }
        if ds_tag == "genmem100":
            blind_gold = DATA_DIR / "genmem_blind_gold_v1.json"
            e_blind = SCORES_DIR / f"minicheck7b_genmem_blind_{tag}_eval.json"
            rep_b = run_scorer(blind_gold, p_out, e_blind)
            print(format_brief_line(f"MiniCheck genmem_blind {tag}", rep_b), flush=True)
            summary["reports"][f"blind_{tag}"] = {
                "final": rep_b["final_metrics"]["overall_supported"],
                "buckets": rep_b["final_metrics"]["by_source_bucket"],
                "intermediate": rep_b["intermediate_metrics"]["overall"],
                "unsupported": rep_b["unsupported_metrics"],
            }
        if ds_tag == "moduleb150":
            sub_rep = score_module_b_subdomains(gold_path, p_out)
            (SCORES_DIR / f"minicheck7b_moduleb150_{tag}_subdomains.json").write_text(
                json.dumps(sub_rep, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            summary["reports"][f"subdomains_{tag}"] = sub_rep

    scorer.pair_cache.clear()
    gc.collect()
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=7)
    p.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    p.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    p.add_argument("--datasets", nargs="+", default=["genmem100", "moduleb150", "dr2_100"])
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        gpu_idx = check_gpu_idle_or_fail(args.gpu)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        print(f"[MiniCheck] Locked strictly idle GPU {gpu_idx}", flush=True)
    else:
        gpu_idx = int(os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0])
        check_gpu_idle_or_fail(gpu_idx)
        print(f"[MiniCheck] Verified pre-locked GPU {gpu_idx} is strictly idle", flush=True)

    scorer = MiniCheckWave2AScorer(args.model_path, backend=args.backend)
    print(
        f"[MiniCheck] Loaded Bespoke-MiniCheck-7B (backend={scorer.backend_used}) in {scorer.load_seconds:.2f}s | "
        f"yes_ids={sorted(scorer.yes_ids)}",
        flush=True,
    )

    ds_map = {
        "genmem100": DATA_DIR / "genmem_100_gold_v1.json",
        "dr2_100": DATA_DIR / "dr2_100_gold_v1.json",
        "moduleb150": DATA_DIR / "module_b_150_gold_v1.json",
    }

    all_res = {}
    for ds_tag in args.datasets:
        print(f"\n=== Running Bespoke-MiniCheck-7B on {ds_tag} ===", flush=True)
        all_res[ds_tag] = run_one_dataset(scorer, ds_tag, ds_map[ds_tag], threshold=0.5, run_forest=True)

    out_sum = SCORES_DIR / "minicheck7b_wave2a_summary.json"
    out_sum.write_text(
        json.dumps({"backend": scorer.backend_used, "datasets": all_res}, indent=2),
        encoding="utf-8",
    )

    scorer.shutdown()
    print("[MiniCheck Wave 2A DONE]", flush=True)


if __name__ == "__main__":
    main()
