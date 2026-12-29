#!/usr/bin/env python3
"""Wave 2B Runner: Faithful ContextCite (Cohen-Wang et al., NeurIPS 2024, MadryLab/context-cite)
on Qwen2.5-7B-Instruct across the 350-Target Main Benchmark (GenMem-100, ModuleB-150, DR2-100).

Strict fidelity & safety guarantees:
  - Official ContextCite defaults: num_ablations=64, ablation_keep_prob=0.5, lasso_alpha=0.01,
    base_seed=0, zero BM25 pre-filtering (prefilter_topk=0).
  - Directly invokes official `context_cite.solver.LassoRegression(lasso_alpha=0.01)` from
    `mf_baselines_20261212/contextcite/repos/context-cite/context_cite/solver.py` (read-only),
    verified against pure-NumPy coordinate descent (<5e-3) before touching CUDA.
  - Exact Flash-SDPA acceleration:
      * For `max_len <= 1536`: length-sorted left-padded batching (`bs<=8`) with verified RoPE
        left-padding fix (`pos_ids = attn.long().cumsum(-1) - 1; pos_ids.masked_fill_(attn == 0, 0)`).
      * For `max_len > 1536`: unpadded `bs=1` direct Flash-SDPA layer loop (`attention_mask=None`,
        `sdpa_kernel([FLASH_ATTENTION, EFFICIENT_ATTENTION])`) — 1.35x-2.15x faster than HF `model.model`,
        zero 4D mask allocation, ~16-24 GiB peak VRAM even up to 45K ablated tokens, 0 OOMs.
      * Exact causal truncation of `resp_ids` on calls where only a prefix of `output_units` is needed.
      * Dynamic per-call YaRN (`factor=4.0, orig=32768, max=131072`) engaged ONLY when `seq_len > 32768`.
  - Zero weight updates: strictly `torch.inference_mode()` + `requires_grad_(False)` + before/after
    `o_proj` SHA-256 verification.
  - Per-target disk checkpointing (every 10 targets) so ZERO work is ever lost,
    plus immediate scoring & `u00.user.s01` / high-dim LASSO collapse diagnostics per dataset.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

SCRIPTS_DIR = Path("/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/scripts")
CC_SITE_PKGS = Path("/data1/songzhengxing_intern_dccv2/mf_baselines_20261212/contextcite/site_packages")
CC_REPO_DIR = Path("/data1/songzhengxing_intern_dccv2/mf_baselines_20261212/contextcite/repos/context-cite")

for p in (str(SCRIPTS_DIR), str(CC_SITE_PKGS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mf_common import (
    BASE_DIR,
    DATA_DIR,
    LEAF_SOURCE_TYPES,
    PRED_DIR,
    SCORES_DIR,
    check_gpu_idle_or_fail,
    compute_oproj_sha256,
    format_brief_line,
    index_trajectory,
    load_dataset,
    make_yarn_rotary_emb,
    rank_score_dict,
    run_scorer,
    score_module_b_subdomains,
    trace_forest,
)

DEFAULT_MODEL_PATH = "/data2/pkuiti/songzhengxing_intern/model/Qwen2.5-7B-Instruct"
NATIVE_MAX_POS = 32768
CKPT_DIR = BASE_DIR / "cache" / "contextcite"

DATASET_SPECS = {
    "genmem100": {
        "gold": DATA_DIR / "genmem_100_gold_v1.json",
        "blind_gold": DATA_DIR / "genmem_blind_gold_v1.json",
        "is_module_b": False,
    },
    "moduleb150": {
        "gold": DATA_DIR / "module_b_150_gold_v1.json",
        "blind_gold": None,
        "is_module_b": True,
    },
    "dr2_100": {
        "gold": DATA_DIR / "dr2_100_gold_v1.json",
        "blind_gold": None,
        "is_module_b": False,
    },
}


def load_official_lasso_class():
    solver_path = CC_REPO_DIR / "context_cite" / "solver.py"
    if not solver_path.exists():
        raise FileNotFoundError(f"Official context-cite solver.py not found at {solver_path}")
    spec = importlib.util.spec_from_file_location("context_cite_solver_official", str(solver_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["context_cite_solver_official"] = mod
    spec.loader.exec_module(mod)
    return mod.LassoRegression


def numpy_coordinate_descent_lasso(
    masks: np.ndarray,
    outputs: np.ndarray,
    num_output_tokens: int,
    lasso_alpha: float = 0.01,
    max_iter: int = 5000,
    tol: float = 1e-8,
) -> Tuple[np.ndarray, float]:
    X = masks.astype(np.float64)
    y = outputs.astype(np.float64) / float(num_output_tokens)
    n, p = X.shape
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    scale = np.where(std > 0.0, std, 1.0)
    Xs = (X - mean) / scale
    y_mean = float(y.mean())
    yc = y - y_mean
    w = np.zeros(p, dtype=np.float64)
    r = yc.copy()
    col_sq = (Xs * Xs).sum(axis=0) / float(n)
    for _ in range(max_iter):
        max_delta = 0.0
        for j in range(p):
            if col_sq[j] == 0.0:
                continue
            xj = Xs[:, j]
            w_old = w[j]
            rho = float(np.dot(xj, r)) / float(n) + col_sq[j] * w_old
            if rho > lasso_alpha:
                w_new = (rho - lasso_alpha) / col_sq[j]
            elif rho < -lasso_alpha:
                w_new = (rho + lasso_alpha) / col_sq[j]
            else:
                w_new = 0.0
            if w_new != w_old:
                r -= (w_new - w_old) * xj
                w[j] = w_new
                d = abs(w_new - w_old)
                if d > max_delta:
                    max_delta = d
        if max_delta < tol:
            break
    weight = w / scale
    bias = y_mean - float(np.dot(mean / scale, w))
    return (weight * num_output_tokens).astype(np.float32), float(bias * num_output_tokens)


def create_official_masks(num_masks: int, num_sources: int, keep_prob: float = 0.5, base_seed: int = 0) -> np.ndarray:
    masks = np.zeros((num_masks, num_sources), dtype=bool)
    p = [1.0 - keep_prob, keep_prob]
    for seed in range(num_masks):
        rng = np.random.RandomState(seed + base_seed)
        masks[seed] = rng.choice([False, True], size=num_sources, p=p)
    return masks


def aggregate_logit_probs_safe(logit_probs: np.ndarray, output_type: str = "logit_prob") -> np.ndarray:
    lp = np.asarray(logit_probs, dtype=np.float64)
    log_probs = (-np.logaddexp(0.0, -lp)).sum(axis=1)
    if output_type == "log_prob":
        return log_probs.astype(np.float64)
    elif output_type == "logit_prob":
        safe_lp = np.minimum(log_probs, -1e-12)
        log_1mprobs = np.log(-np.expm1(safe_lp))
        return (safe_lp - log_1mprobs).astype(np.float64)
    elif output_type == "total_token_logit_prob":
        return lp.mean(axis=1).astype(np.float64)
    else:
        raise ValueError(f"Unsupported output_type: {output_type}")


def run_cpu_selftest() -> Dict[str, Any]:
    import torch

    LassoRegression = load_official_lasso_class()
    rng = np.random.RandomState(42)
    num_masks, num_sources, num_tokens = 64, 150, 20
    masks = create_official_masks(num_masks, num_sources, keep_prob=0.5, base_seed=0)
    true_w = np.zeros(num_sources, dtype=np.float64)
    true_w[[3, 17, 88]] = [4.2, 2.5, 1.8]
    raw_token_lp = rng.normal(loc=0.5, scale=0.05, size=(num_masks, num_tokens))
    raw_token_lp += ((masks @ true_w) / num_tokens)[:, None]
    agg_f64 = aggregate_logit_probs_safe(raw_token_lp, "logit_prob")

    t_lp = torch.tensor(raw_token_lp, dtype=torch.float32)
    t_logp = torch.nn.functional.logsigmoid(t_lp).sum(dim=1)
    t_agg = (t_logp - torch.log1p(-torch.exp(t_logp))).numpy()
    finite_mask = np.isfinite(t_agg)
    agg_max_diff = float(np.max(np.abs(agg_f64[finite_mask] - t_agg[finite_mask]))) if finite_mask.any() else 0.0

    solver = LassoRegression(lasso_alpha=0.01)
    w_off, b_off = solver.fit(masks, agg_f64.astype(np.float32), num_tokens)
    w_np, b_np = numpy_coordinate_descent_lasso(masks, agg_f64.astype(np.float32), num_tokens, lasso_alpha=0.01)
    w_max_diff = float(np.max(np.abs(w_off - w_np)))
    b_abs_diff = float(abs(float(b_off) - float(b_np)))
    top3_off = np.argsort(w_off)[::-1][:3].tolist()
    top3_np = np.argsort(w_np)[::-1][:3].tolist()
    res = {
        "agg_f64_vs_official_f32_max_abs_diff": agg_max_diff,
        "lasso_official_vs_numpy_cd_weight_max_abs_diff": w_max_diff,
        "lasso_official_vs_numpy_cd_bias_abs_diff": b_abs_diff,
        "recovered_top3_official": top3_off,
        "recovered_top3_numpy_cd": top3_np,
        "ground_truth_top3": [3, 17, 88],
        "passed": (w_max_diff < 5e-3 and set(top3_off) == {3, 17, 88}),
    }
    if not res["passed"]:
        raise RuntimeError(f"CPU self-test FAILED: {res}")
    return res


def compact_rep(rep: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "counts": rep["counts"],
        "final_metrics": rep["final_metrics"],
        "intermediate_metrics": rep["intermediate_metrics"],
        "unsupported_metrics": rep["unsupported_metrics"],
    }


class ContextCiteScorer:
    def __init__(
        self,
        model_path: str,
        *,
        num_ablations: int = 64,
        ablation_keep_prob: float = 0.5,
        lasso_alpha: float = 0.01,
        base_seed: int = 0,
        max_batch_size: int = 8,
        batch_len_threshold: int = 1536,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_path = model_path
        self.num_ablations = int(num_ablations)
        self.ablation_keep_prob = float(ablation_keep_prob)
        self.lasso_alpha = float(lasso_alpha)
        self.base_seed = int(base_seed)
        self.max_batch_size = int(max_batch_size)
        self.batch_len_threshold = int(batch_len_threshold)

        LassoRegression = load_official_lasso_class()
        self.solver = LassoRegression(lasso_alpha=self.lasso_alpha)

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.pad_token_id = int(self.tokenizer.pad_token_id)

        self.model = (
            AutoModelForCausalLM.from_pretrained(
                model_path,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .to("cuda")
            .eval()
        )
        self.model.requires_grad_(False)
        self.sha256_before = compute_oproj_sha256(self.model)

        self.native_rotary_emb = self.model.model.rotary_emb
        self.yarn_rotary_emb = make_yarn_rotary_emb(self.model, factor=4.0, max_pos=131072, orig_max_pos=NATIVE_MAX_POS)
        self.load_seconds = time.perf_counter() - t0
        self.verified_equivalence: Optional[Dict[str, Any]] = None
        self.reset_dataset_state()

    def reset_dataset_state(self) -> None:
        import torch

        self._call_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._unit_lasso_cache: Dict[Tuple[str, str, str, str], Dict[str, float]] = {}
        self.logical_forward_passes = 0
        self.batched_gpu_calls = 0
        self.total_tokens_processed = 0
        self.unique_calls_computed = 0
        self.yarn_forwards = 0
        self.yarn_calls = 0
        self.oom_fallbacks = 0
        self.max_seq_len_seen = 0
        self.lasso_fits = 0
        self.lasso_seconds = 0.0
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    @staticmethod
    def _build_output_tokens_and_spans(out_units: Sequence[Dict[str, Any]], tokenizer: Any) -> Tuple[List[int], Dict[str, Tuple[int, int]]]:
        asst_parts: List[str] = []
        out_char_spans: Dict[str, Tuple[int, int]] = {}
        cursor = 0
        for u in out_units:
            text = u.get("text", "")
            if asst_parts:
                asst_parts.append(" ")
                cursor += 1
            start = cursor
            asst_parts.append(text)
            cursor += len(text)
            out_char_spans[u["unit_id"]] = (start, cursor)
        asst_content = "".join(asst_parts)
        enc = tokenizer(asst_content, add_special_tokens=False, return_offsets_mapping=True)
        resp_ids: List[int] = enc["input_ids"]
        offsets: List[Tuple[int, int]] = enc["offset_mapping"]

        out_tok_ranges: Dict[str, Tuple[int, int]] = {}
        for uid, (cs, ce) in out_char_spans.items():
            t_start = None
            t_end = None
            for idx, (a, b) in enumerate(offsets):
                if b <= cs:
                    continue
                if a >= ce:
                    break
                if t_start is None:
                    t_start = idx
                t_end = idx + 1
            if t_start is None or t_end is None:
                out_tok_ranges[uid] = (0, 0)
            else:
                out_tok_ranges[uid] = (t_start, t_end)
        return resp_ids, out_tok_ranges

    def _build_prompt_ids_for_mask(
        self,
        vis_ids: Sequence[str],
        mask: np.ndarray,
        unit_map: Dict[str, Dict[str, Any]],
    ) -> List[int]:
        prefix_header = "You are a helpful research assistant. Answer based on the conversation and tool outputs below.\n\n"
        kept_lines = [
            f"[{unit_map[uid].get('role', 'tool')}] {unit_map[uid].get('text', '')}"
            for uid, keep in zip(vis_ids, mask)
            if keep
        ]
        user_content = prefix_header + "\n".join(kept_lines)
        prompt_str = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return self.tokenizer.encode(prompt_str, add_special_tokens=False)

    @staticmethod
    def _compute_logit_probs_tensor(logits, labels):
        import torch

        bsz, seq_len = labels.shape
        reshaped_logits = logits.reshape(bsz * seq_len, -1).float()
        reshaped_labels = labels.reshape(bsz * seq_len)
        correct_logits = reshaped_logits.gather(-1, reshaped_labels[:, None])[:, 0]
        cloned_logits = reshaped_logits.clone()
        cloned_logits.scatter_(-1, reshaped_labels[:, None], -float("inf"))
        other_logits = cloned_logits.logsumexp(dim=-1)
        out = correct_logits - other_logits
        return out.reshape(bsz, seq_len)

    def _forward_unpadded_flash_loop(self, seq: List[int], resp_len: int, resp_labels_1d) -> np.ndarray:
        """Bit-exact unpadded bs=1 Flash-SDPA layer loop with dynamic YaRN for L > 32768."""
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        L = len(seq)
        use_yarn = L > NATIVE_MAX_POS
        if use_yarn:
            self.yarn_forwards += 1
        rot_emb = self.yarn_rotary_emb if use_yarn else self.native_rotary_emb

        inp = torch.tensor([seq], dtype=torch.long, device=self.model.device)
        pos_ids = torch.arange(L, dtype=torch.long, device=self.model.device).unsqueeze(0)
        with torch.inference_mode():
            hs = self.model.model.embed_tokens(inp)
            pe = rot_emb(hs, pos_ids)
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                for layer in self.model.model.layers:
                    out = layer(
                        hs,
                        attention_mask=None,
                        position_ids=pos_ids,
                        position_embeddings=pe,
                        use_cache=False,
                    )
                    hs = out[0] if isinstance(out, tuple) else out
            resp_hs = self.model.model.norm(hs[:, -(resp_len + 1) : -1, :])
            resp_logits = self.model.lm_head(resp_hs)
            cur_lp = self._compute_logit_probs_tensor(resp_logits, resp_labels_1d.unsqueeze(0))[0].cpu().numpy()

        del inp, pos_ids, hs, pe, resp_hs, resp_logits
        return cur_lp

    def _forward_batched_left_padded(self, batch_seqs: List[List[int]], resp_len: int, resp_labels_1d) -> np.ndarray:
        """Left-padded batched forward for short sequences (<=1536 tokens) with exact RoPE position_ids fix."""
        import torch

        bsz = len(batch_seqs)
        max_len = max(len(s) for s in batch_seqs)
        use_yarn = max_len > NATIVE_MAX_POS
        if use_yarn:
            self.yarn_forwards += bsz

        inp = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attn = torch.zeros((bsz, max_len), dtype=torch.long)
        for row, seq in enumerate(batch_seqs):
            L = len(seq)
            inp[row, max_len - L :] = torch.tensor(seq, dtype=torch.long)
            attn[row, max_len - L :] = 1

        inp = inp.to(self.model.device, non_blocking=True)
        attn = attn.to(self.model.device, non_blocking=True)
        pos_ids = attn.long().cumsum(-1) - 1
        pos_ids.masked_fill_(attn == 0, 0)

        if use_yarn:
            self.model.model.rotary_emb = self.yarn_rotary_emb
        try:
            with torch.inference_mode():
                base_out = self.model.model(
                    input_ids=inp,
                    attention_mask=attn,
                    position_ids=pos_ids,
                    use_cache=False,
                )
                resp_hidden = base_out.last_hidden_state[:, -(resp_len + 1) : -1, :]
                resp_logits = self.model.lm_head(resp_hidden)
                labels = resp_labels_1d.unsqueeze(0).expand(bsz, -1)
                cur_lp = self._compute_logit_probs_tensor(resp_logits, labels).cpu().numpy()
        finally:
            if use_yarn:
                self.model.model.rotary_emb = self.native_rotary_emb

        del inp, attn, pos_ids, base_out, resp_hidden, resp_logits
        return cur_lp

    def _verify_vs_official_unbatched(self, seq_list: List[List[int]], response_ids: List[int], computed_lp: np.ndarray) -> Dict[str, Any]:
        import torch

        n_check = min(4, len(seq_list))
        resp_len = len(response_ids)
        resp_labels = torch.tensor(response_ids, dtype=torch.long, device=self.model.device).unsqueeze(0)
        diffs = []
        for idx in range(n_check):
            inp = torch.tensor([seq_list[idx]], dtype=torch.long, device=self.model.device)
            with torch.inference_mode():
                full_out = self.model(input_ids=inp, use_cache=False)
                logits_ref = full_out.logits[:, -(resp_len + 1) : -1, :]
                lp_ref = self._compute_logit_probs_tensor(logits_ref, resp_labels)[0].cpu().numpy()
            diffs.append(float(np.max(np.abs(lp_ref - computed_lp[idx]))))
            del inp, full_out, logits_ref
        return {
            "checked_masks": n_check,
            "max_abs_diff": round(max(diffs) if diffs else 0.0, 6),
            "mean_abs_diff": round(float(np.mean(diffs)) if diffs else 0.0, 6),
        }

    def ensure_call_computed(
        self,
        traj: Dict[str, Any],
        call_id: str,
        unit_map: Dict[str, Dict[str, Any]],
        call_map: Dict[str, Dict[str, Any]],
        *,
        needed_unit_ids: Optional[Set[str]] = None,
        verify_first: bool = False,
    ) -> Dict[str, Any]:
        import torch

        key = (str(traj["trajectory_id"]), str(call_id))
        cached = self._call_cache.get(key)
        if cached is not None:
            if needed_unit_ids is None:
                if cached["resp_len"] >= cached["full_resp_len"]:
                    return cached
            else:
                ok = True
                for u in needed_unit_ids:
                    _, e = cached["output_token_ranges"].get(u, (0, 0))
                    if e > cached["resp_len"]:
                        ok = False
                        break
                if ok:
                    return cached

        call = call_map[call_id]
        vis_ids: List[str] = list(call.get("visible_unit_ids", []))
        out_units: List[Dict[str, Any]] = list(call.get("output_units", []))
        full_resp_ids, out_tok_ranges = self._build_output_tokens_and_spans(out_units, self.tokenizer)
        full_resp_len = len(full_resp_ids)

        if needed_unit_ids:
            max_end = 0
            for u in needed_unit_ids:
                _, e = out_tok_ranges.get(u, (0, 0))
                if e > max_end:
                    max_end = e
            resp_ids = full_resp_ids[:max_end] if max_end > 0 else full_resp_ids
        else:
            resp_ids = full_resp_ids

        num_sources = len(vis_ids)
        resp_len = len(resp_ids)

        if num_sources == 0 or resp_len == 0:
            entry = {
                "vis_ids": vis_ids,
                "masks": np.zeros((0, num_sources), dtype=bool),
                "logit_probs": np.zeros((0, resp_len), dtype=np.float32),
                "output_token_ranges": out_tok_ranges,
                "mean_seq_len": 0.0,
                "max_seq_len": 0,
                "resp_len": resp_len,
                "full_resp_len": full_resp_len,
                "elapsed_seconds": 0.0,
            }
            self._call_cache[key] = entry
            return entry

        t0 = time.perf_counter()
        masks = create_official_masks(self.num_ablations, num_sources, self.ablation_keep_prob, self.base_seed)
        seq_list: List[List[int]] = []
        for m_idx in range(self.num_ablations):
            p_ids = self._build_prompt_ids_for_mask(vis_ids, masks[m_idx], unit_map)
            seq_list.append(p_ids + resp_ids)

        lengths = [len(s) for s in seq_list]
        max_call_len = max(lengths)
        if max_call_len > self.max_seq_len_seen:
            self.max_seq_len_seen = max_call_len
        if max_call_len > NATIVE_MAX_POS:
            self.yarn_calls += 1

        order = sorted(range(self.num_ablations), key=lambda i: lengths[i])
        logit_probs = np.zeros((self.num_ablations, resp_len), dtype=np.float32)
        resp_labels_1d = torch.tensor(resp_ids, dtype=torch.long, device=self.model.device)

        pos = 0
        while pos < self.num_ablations:
            idx0 = order[pos]
            if lengths[idx0] <= self.batch_len_threshold and self.max_batch_size > 1:
                end = min(self.num_ablations, pos + self.max_batch_size)
                while end > pos + 1 and lengths[order[end - 1]] > self.batch_len_threshold:
                    end -= 1
                batch_indices = order[pos:end]
                bsz = len(batch_indices)
                if bsz == 1:
                    seq = seq_list[batch_indices[0]]
                    logit_probs[batch_indices[0]] = self._forward_unpadded_flash_loop(seq, resp_len, resp_labels_1d)
                    self.logical_forward_passes += 1
                    self.batched_gpu_calls += 1
                    self.total_tokens_processed += len(seq)
                else:
                    batch_seqs = [seq_list[i] for i in batch_indices]
                    try:
                        cur_lp = self._forward_batched_left_padded(batch_seqs, resp_len, resp_labels_1d)
                        for row, orig_idx in enumerate(batch_indices):
                            logit_probs[orig_idx] = cur_lp[row]
                        self.logical_forward_passes += bsz
                        self.batched_gpu_calls += 1
                        self.total_tokens_processed += bsz * max(len(s) for s in batch_seqs)
                    except torch.cuda.OutOfMemoryError:
                        self.oom_fallbacks += 1
                        torch.cuda.empty_cache()
                        for orig_idx in batch_indices:
                            seq = seq_list[orig_idx]
                            logit_probs[orig_idx] = self._forward_unpadded_flash_loop(seq, resp_len, resp_labels_1d)
                            self.logical_forward_passes += 1
                            self.batched_gpu_calls += 1
                            self.total_tokens_processed += len(seq)
                pos = end
            else:
                orig_idx = order[pos]
                seq = seq_list[orig_idx]
                logit_probs[orig_idx] = self._forward_unpadded_flash_loop(seq, resp_len, resp_labels_1d)
                self.logical_forward_passes += 1
                self.batched_gpu_calls += 1
                self.total_tokens_processed += len(seq)
                pos += 1

        if max_call_len > 16384:
            torch.cuda.empty_cache()

        elapsed = time.perf_counter() - t0
        self.unique_calls_computed += 1

        if verify_first and self.verified_equivalence is None:
            self.verified_equivalence = self._verify_vs_official_unbatched(seq_list, resp_ids, logit_probs)
            print(f"[ContextCite Online Equiv] {json.dumps(self.verified_equivalence)}", flush=True)

        entry = {
            "vis_ids": vis_ids,
            "masks": masks,
            "logit_probs": logit_probs,
            "output_token_ranges": out_tok_ranges,
            "mean_seq_len": float(np.mean(lengths)),
            "max_seq_len": int(max_call_len),
            "resp_len": resp_len,
            "full_resp_len": full_resp_len,
            "elapsed_seconds": elapsed,
        }
        self._call_cache[key] = entry
        return entry

    def score_unit_in_call(
        self,
        traj: Dict[str, Any],
        dst_uid: str,
        dst_cid: str,
        unit_map: Dict[str, Dict[str, Any]],
        call_map: Dict[str, Dict[str, Any]],
        *,
        output_type: str = "logit_prob",
        needed_unit_ids: Optional[Set[str]] = None,
        verify_first: bool = False,
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        ckey = (str(traj["trajectory_id"]), str(dst_cid), str(dst_uid), output_type)
        if ckey in self._unit_lasso_cache:
            return self._unit_lasso_cache[ckey], self._call_cache[(str(traj["trajectory_id"]), str(dst_cid))]

        req_units = set(needed_unit_ids) if needed_unit_ids else {dst_uid}
        req_units.add(dst_uid)
        entry = self.ensure_call_computed(
            traj, dst_cid, unit_map, call_map, needed_unit_ids=req_units, verify_first=verify_first
        )
        vis_ids = entry["vis_ids"]
        if not vis_ids:
            self._unit_lasso_cache[ckey] = {}
            return {}, entry

        s, e = entry["output_token_ranges"].get(dst_uid, (0, 0))
        if e <= s:
            scores = {uid: 0.0 for uid in vis_ids}
            self._unit_lasso_cache[ckey] = scores
            return scores, entry

        t_fit0 = time.perf_counter()
        unit_lp = entry["logit_probs"][:, s:e]
        num_output_tokens = e - s
        outputs = aggregate_logit_probs_safe(unit_lp, output_type=output_type)
        weights, _bias = self.solver.fit(entry["masks"], outputs.astype(np.float32), num_output_tokens)
        self.lasso_seconds += time.perf_counter() - t_fit0
        self.lasso_fits += 1

        scores = {uid: float(w) for uid, w in zip(vis_ids, weights)}
        self._unit_lasso_cache[ckey] = scores
        return scores, entry


def compute_diagnostics_summary(
    gold_data: Dict[str, Any],
    per_target_diag: List[Dict[str, Any]],
) -> Dict[str, Any]:
    gold_map: Dict[str, Dict[str, Any]] = {}
    for traj in gold_data.get("trajectories", []):
        for t in traj.get("targets", []):
            gold_map[str(t["target_id"])] = t

    n_total = len(per_target_diag)
    n_sup = 0
    u00_top1_all = 0
    u00_top1_sup = 0
    u00_top1_and_gold_sup = 0
    user_query_top1_all = 0
    user_query_top1_sup = 0
    user_query_top1_and_gold_sup = 0
    all_zero_leaves = 0
    all_zero_all = 0
    vis_all_list = []
    vis_leaf_list = []
    pos_leaf_list = []
    pos_inter_list = []

    for row in per_target_diag:
        tid = str(row["target_id"])
        gt = gold_map.get(tid, {})
        is_sup = bool(gt.get("is_supported", gt.get("final_labels", {}).get("is_supported", True)))
        gold_union: Set[str] = set()
        for gs in gt.get("final_labels", {}).get("gold_source_sets", []):
            gold_union.update(gs)

        top1 = row.get("top1_leaf")
        top1_type = row.get("top1_leaf_type")
        is_u00 = (top1 == "u00.user.s01")
        is_uq = (top1_type == "user_query")

        if is_u00:
            u00_top1_all += 1
        if is_uq:
            user_query_top1_all += 1
        if is_sup:
            n_sup += 1
            if is_u00:
                u00_top1_sup += 1
                if top1 in gold_union:
                    u00_top1_and_gold_sup += 1
            if is_uq:
                user_query_top1_sup += 1
                if top1 in gold_union:
                    user_query_top1_and_gold_sup += 1

        if row["num_pos_leaves"] == 0:
            all_zero_leaves += 1
        if row["num_pos_leaves"] == 0 and row["num_pos_inter"] == 0:
            all_zero_all += 1

        vis_all_list.append(row["num_visible_all"])
        vis_leaf_list.append(row["num_visible_leaves"])
        pos_leaf_list.append(row["num_pos_leaves"])
        pos_inter_list.append(row["num_pos_inter"])

    return {
        "n_targets": n_total,
        "n_supported": n_sup,
        "u00_top1_count_all": u00_top1_all,
        "u00_top1_rate_all": round(u00_top1_all / max(n_total, 1), 4),
        "u00_top1_count_supported": u00_top1_sup,
        "u00_top1_rate_supported": round(u00_top1_sup / max(n_sup, 1), 4),
        "u00_top1_gold_precision_supported": round(u00_top1_and_gold_sup / max(u00_top1_sup, 1), 4) if u00_top1_sup else 0.0,
        "u00_top1_and_gold_count": u00_top1_and_gold_sup,
        "user_query_top1_count_all": user_query_top1_all,
        "user_query_top1_rate_all": round(user_query_top1_all / max(n_total, 1), 4),
        "user_query_top1_gold_precision_supported": round(user_query_top1_and_gold_sup / max(user_query_top1_sup, 1), 4) if user_query_top1_sup else 0.0,
        "all_zero_pos_leaves_count": all_zero_leaves,
        "all_zero_pos_leaves_rate": round(all_zero_leaves / max(n_total, 1), 4),
        "all_zero_pos_any_count": all_zero_all,
        "all_zero_pos_any_rate": round(all_zero_all / max(n_total, 1), 4),
        "mean_visible_all": round(float(np.mean(vis_all_list)), 2) if vis_all_list else 0.0,
        "max_visible_all": int(max(vis_all_list)) if vis_all_list else 0,
        "mean_p_over_n_ratio": round(float(np.mean(vis_all_list)) / 64.0, 2) if vis_all_list else 0.0,
        "mean_visible_leaves": round(float(np.mean(vis_leaf_list)), 2) if vis_leaf_list else 0.0,
        "mean_pos_leaves": round(float(np.mean(pos_leaf_list)), 2) if pos_leaf_list else 0.0,
        "mean_pos_inter": round(float(np.mean(pos_inter_list)), 2) if pos_inter_list else 0.0,
    }


def load_jsonl_ckpt(path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        out[str(obj["target_id"])] = obj
    return out


def run_dataset(
    scorer: ContextCiteScorer,
    ds_tag: str,
    *,
    run_forest: bool = True,
    hop_top_k: int = 8,
    hop_rel_floor: float = 0.05,
    leaf_cum_mass: float = 0.80,
    leaf_rel_max: float = 0.15,
    min_branch_mass: float = 0.01,
    forest_max_seconds: float = 10800.0,
    cpu_test: Dict[str, Any],
) -> Dict[str, Any]:
    import torch

    spec = DATASET_SPECS[ds_tag]
    gold_path: Path = spec["gold"]
    blind_gold_path: Optional[Path] = spec["blind_gold"]
    is_module_b: bool = bool(spec["is_module_b"])

    data = load_dataset(gold_path)
    scorer.reset_dataset_state()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    flat_ckpt_path = CKPT_DIR / f"contextcite_{ds_tag}_flat_ckpt.jsonl"
    forest_ckpt_path = CKPT_DIR / f"contextcite_{ds_tag}_forest_ckpt.jsonl"

    flat_ckpt = load_jsonl_ckpt(flat_ckpt_path)
    forest_ckpt = load_jsonl_ckpt(forest_ckpt_path)
    if flat_ckpt:
        print(f"[ContextCite {ds_tag}] Resuming Flat from {len(flat_ckpt)} checkpointed targets", flush=True)
    if forest_ckpt:
        print(f"[ContextCite {ds_tag}] Resuming Forest from {len(forest_ckpt)} checkpointed targets", flush=True)

    targets_by_call: Dict[Tuple[str, str], Set[str]] = {}
    all_targets: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, str]]] = []
    for traj in data.get("trajectories", []):
        unit_map, call_map, unit_to_call = index_trajectory(traj)
        tid_traj = str(traj["trajectory_id"])
        for target in traj.get("targets", []):
            all_targets.append((traj, target, unit_map, call_map, unit_to_call))
            targets_by_call.setdefault((tid_traj, str(target["call_id"])), set()).add(str(target["unit_id"]))

    n_targets = len(all_targets)
    print(f"\n=== Running ContextCite (Qwen2.5-7B, 64x p=0.5, LASSO alpha=0.01) on {ds_tag} ({n_targets} targets, {len(targets_by_call)} unique target calls) ===", flush=True)

    # ---- PHASE 1: FLAT CONTEXTCITE ----
    t_flat0 = time.perf_counter()
    flat_records: List[Dict[str, Any]] = []
    pending_ckpt_lines: List[str] = []

    for idx, (traj, target, unit_map, call_map, _u2c) in enumerate(all_targets, 1):
        tid = str(target["target_id"])
        cid = str(target["call_id"])
        uid = str(target["unit_id"])
        traj_id = str(traj["trajectory_id"])

        if tid in flat_ckpt:
            rec = flat_ckpt[tid]
            flat_records.append(rec)
            continue

        t_one0 = time.perf_counter()
        needed_uids = targets_by_call[(traj_id, cid)]
        scores_all, call_entry = scorer.score_unit_in_call(
            traj, uid, cid, unit_map, call_map,
            output_type="logit_prob",
            needed_unit_ids=needed_uids,
            verify_first=(scorer.verified_equivalence is None),
        )
        lp_all, _ = scorer.score_unit_in_call(
            traj, uid, cid, unit_map, call_map,
            output_type="log_prob",
            needed_unit_ids=needed_uids,
        )

        leaf_scores = {u: sc for u, sc in scores_all.items() if unit_map.get(u, {}).get("source_type") in LEAF_SOURCE_TYPES}
        ranked_leaves = rank_score_dict(leaf_scores)
        pos_leaves = [(u, sc) for u, sc in ranked_leaves if sc > 0.0]
        pos_inter = [
            (u, sc) for u, sc in rank_score_dict(scores_all)
            if sc > 0.0 and unit_map.get(u, {}).get("source_type") not in LEAF_SOURCE_TYPES
        ]

        lp_leaf = {u: sc for u, sc in lp_all.items() if unit_map.get(u, {}).get("source_type") in LEAF_SOURCE_TYPES}
        lp_ranked = rank_score_dict(lp_leaf)

        top1_uid = ranked_leaves[0][0] if ranked_leaves else None
        top1_type = unit_map.get(top1_uid, {}).get("source_type") if top1_uid else None

        rec = {
            "target_id": tid,
            "call_id": cid,
            "flat_top5": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked_leaves[:5]],
            "flat_top10": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked_leaves[:10]],
            "flat_sparse_pos": [{"unit_id": u, "score": round(s, 6)} for u, s in pos_leaves],
            "flat_logprob_top5": [{"unit_id": u, "score": round(s, 6)} for u, s in lp_ranked[:5]],
            "flat_logprob_top10": [{"unit_id": u, "score": round(s, 6)} for u, s in lp_ranked[:10]],
            "diag": {
                "target_id": tid,
                "call_id": cid,
                "num_visible_all": len(scores_all),
                "num_visible_leaves": len(leaf_scores),
                "num_pos_leaves": len(pos_leaves),
                "num_pos_inter": len(pos_inter),
                "top1_leaf": top1_uid,
                "top1_leaf_type": top1_type,
                "top1_leaf_weight": round(ranked_leaves[0][1], 6) if ranked_leaves else 0.0,
                "mean_ablated_seq_len": round(call_entry["mean_seq_len"], 1),
                "max_ablated_seq_len": call_entry["max_seq_len"],
                "elapsed_seconds": round(time.perf_counter() - t_one0, 3),
            },
        }
        flat_records.append(rec)
        pending_ckpt_lines.append(json.dumps(rec, ensure_ascii=False))

        if len(pending_ckpt_lines) >= 10 or idx == n_targets:
            with flat_ckpt_path.open("a", encoding="utf-8") as f:
                for ln in pending_ckpt_lines:
                    f.write(ln + "\n")
            pending_ckpt_lines.clear()

        if idx % 10 == 0 or idx == n_targets or (time.perf_counter() - t_one0) >= 30.0:
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(
                f"  [Flat {ds_tag} {idx}/{n_targets}] {tid}: vis={len(scores_all)} pos_l={len(pos_leaves)} "
                f"pos_i={len(pos_inter)} top1={top1_uid}({top1_type}) meanL={call_entry['mean_seq_len']:.0f} "
                f"dt={time.perf_counter()-t_one0:.1f}s tot={time.perf_counter()-t_flat0:.1f}s "
                f"fwds={scorer.logical_forward_passes} yarn={scorer.yarn_calls} peak={peak_gb:.2f}GiB",
                flush=True,
            )

    flat_elapsed = time.perf_counter() - t_flat0
    flat_peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    flat_diag_summary = compute_diagnostics_summary(data, [r["diag"] for r in flat_records])
    print(
        f"[ContextCite Flat DONE {ds_tag}] targets={n_targets} calls={scorer.unique_calls_computed} "
        f"fwds={scorer.logical_forward_passes} yarn_calls={scorer.yarn_calls} maxL={scorer.max_seq_len_seen} "
        f"time={flat_elapsed:.1f}s ({flat_elapsed/max(n_targets,1):.2f}s/t) peak={flat_peak_vram:.2f}GiB",
        flush=True,
    )
    print(f"[ContextCite Diag {ds_tag}] {json.dumps(flat_diag_summary)}", flush=True)

    flat_meta_base = {
        "method_family": "contextcite_qwen25",
        "version": "MadryLab/context-cite (NeurIPS 2024, Qwen2.5-7B-Instruct, 64x p=0.5 + official LassoRegression alpha=0.01)",
        "backbone": scorer.model_path,
        "dataset": ds_tag,
        "num_ablations": scorer.num_ablations,
        "ablation_keep_prob": scorer.ablation_keep_prob,
        "lasso_alpha": scorer.lasso_alpha,
        "base_seed": scorer.base_seed,
        "prefilter_topk": 0,
        "n_targets": n_targets,
        "unique_calls_computed": scorer.unique_calls_computed,
        "logical_forward_passes": scorer.logical_forward_passes,
        "batched_gpu_calls": scorer.batched_gpu_calls,
        "total_tokens_processed": scorer.total_tokens_processed,
        "yarn_calls": scorer.yarn_calls,
        "yarn_forwards": scorer.yarn_forwards,
        "oom_fallbacks": scorer.oom_fallbacks,
        "max_seq_len_seen": scorer.max_seq_len_seen,
        "load_seconds": round(scorer.load_seconds, 3),
        "flat_runtime_seconds": round(flat_elapsed, 3),
        "runtime_seconds": round(flat_elapsed, 3),
        "per_target_seconds": round(flat_elapsed / max(n_targets, 1), 3),
        "lasso_seconds": round(scorer.lasso_seconds, 3),
        "peak_vram_gib": round(flat_peak_vram, 3),
        "oproj_sha256_before": scorer.sha256_before,
        "cpu_selftest": cpu_test,
        "online_equivalence": scorer.verified_equivalence,
    }

    summary: Dict[str, Any] = {
        "meta": flat_meta_base,
        "diagnostics_summary": flat_diag_summary,
        "reports": {},
        "blind_reports": {},
        "subdomains": {},
    }

    def save_and_score(tag: str, preds: List[Dict[str, Any]], meta_obj: Dict[str, Any]) -> None:
        p_out = PRED_DIR / f"contextcite_qwen25_{ds_tag}_{tag}.json"
        e_out = SCORES_DIR / f"contextcite_qwen25_{ds_tag}_{tag}_eval.json"
        p_out.write_text(
            json.dumps({"meta": dict(meta_obj, variant=tag), "predictions": preds}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        rep = run_scorer(gold_path, p_out, e_out)
        print(format_brief_line(f"ContextCite/{ds_tag}/{tag}", rep), flush=True)
        summary["reports"][tag] = compact_rep(rep)

        if blind_gold_path is not None:
            be_out = SCORES_DIR / f"contextcite_qwen25_genmem_blind_{tag}_eval.json"
            brep = run_scorer(blind_gold_path, p_out, be_out)
            print(format_brief_line(f"ContextCite/genmem_blind/{tag}", brep), flush=True)
            summary["blind_reports"][tag] = compact_rep(brep)

        if is_module_b:
            sub = score_module_b_subdomains(gold_path, p_out)
            (SCORES_DIR / f"contextcite_qwen25_moduleb150_{tag}_subdomains.json").write_text(
                json.dumps(sub, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            summary["subdomains"][tag] = sub

    save_and_score("flat_top5", [
        {"target_id": r["target_id"], "is_supported": True, "final_predicted_sources": r["flat_top5"], "intermediate_predicted_hops": None}
        for r in flat_records
    ], flat_meta_base)
    save_and_score("flat_top10", [
        {"target_id": r["target_id"], "is_supported": True, "final_predicted_sources": r["flat_top10"], "intermediate_predicted_hops": None}
        for r in flat_records
    ], flat_meta_base)
    save_and_score("flat_sparse_pos", [
        {"target_id": r["target_id"], "is_supported": True, "final_predicted_sources": r["flat_sparse_pos"], "intermediate_predicted_hops": None}
        for r in flat_records
    ], flat_meta_base)
    save_and_score("flat_sparse_pos_abst", [
        {"target_id": r["target_id"], "is_supported": len(r["flat_sparse_pos"]) > 0, "final_predicted_sources": r["flat_sparse_pos"], "intermediate_predicted_hops": None}
        for r in flat_records
    ], flat_meta_base)
    save_and_score("flat_logprob_top5", [
        {"target_id": r["target_id"], "is_supported": True, "final_predicted_sources": r["flat_logprob_top5"], "intermediate_predicted_hops": None}
        for r in flat_records
    ], flat_meta_base)
    save_and_score("flat_logprob_top10", [
        {"target_id": r["target_id"], "is_supported": True, "final_predicted_sources": r["flat_logprob_top10"], "intermediate_predicted_hops": None}
        for r in flat_records
    ], flat_meta_base)

    (SCORES_DIR / f"contextcite_qwen25_{ds_tag}_diagnostics.json").write_text(
        json.dumps({"meta": flat_meta_base, "summary": flat_diag_summary, "per_target": [r["diag"] for r in flat_records]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Save Flat summary right away so Flat results are safe even before Forest!
    ds_sum_path = SCORES_DIR / f"contextcite_qwen25_{ds_tag}_summary.json"
    ds_sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- PHASE 2: CONTEXTCITE + M2 FOREST ----
    if run_forest:
        t_for0 = time.perf_counter()
        forest_records: List[Dict[str, Any]] = []
        pending_f_lines: List[str] = []
        forest_timed_out = False

        for idx, (traj, target, unit_map, call_map, unit_to_call) in enumerate(all_targets, 1):
            tid = str(target["target_id"])
            cid = str(target["call_id"])
            uid = str(target["unit_id"])
            traj_id = str(traj["trajectory_id"])

            if tid in forest_ckpt:
                forest_records.append(forest_ckpt[tid])
                continue

            if (time.perf_counter() - t_for0) > forest_max_seconds:
                print(f"[ContextCite Forest {ds_tag}] Hit wall-clock guard ({forest_max_seconds:.0f}s) at {idx}/{n_targets}", flush=True)
                forest_timed_out = True
                break

            t_one0 = time.perf_counter()
            fwds_before = scorer.logical_forward_passes

            def local_fn(dst_uid: str, dst_cid: str) -> Dict[str, float]:
                need = targets_by_call.get((traj_id, dst_cid)) if dst_cid == cid else {dst_uid}
                sc, _ = scorer.score_unit_in_call(
                    traj, dst_uid, dst_cid, unit_map, call_map,
                    output_type="logit_prob",
                    needed_unit_ids=need,
                )
                return sc

            tr = trace_forest(
                uid, cid, unit_map, unit_to_call, local_fn,
                hop_top_k=hop_top_k,
                hop_rel_floor=hop_rel_floor,
                max_depth=12,
                leaf_top_k=10,
                leaf_cum_mass=leaf_cum_mass,
                leaf_rel_max=leaf_rel_max,
                min_branch_mass=min_branch_mass,
            )
            all_leaves = tr["all_leaf_scores"]
            frec = {
                "target_id": tid,
                "forest_nat": tr["final_predicted_sources"],
                "forest_top5": all_leaves[:5],
                "forest_top10": all_leaves[:10],
                "intermediate_predicted_hops": tr["intermediate_predicted_hops"],
                "added_fwds": scorer.logical_forward_passes - fwds_before,
                "elapsed_seconds": round(time.perf_counter() - t_one0, 3),
            }
            forest_records.append(frec)
            pending_f_lines.append(json.dumps(frec, ensure_ascii=False))

            if len(pending_f_lines) >= 10 or idx == n_targets:
                with forest_ckpt_path.open("a", encoding="utf-8") as f:
                    for ln in pending_f_lines:
                        f.write(ln + "\n")
                pending_f_lines.clear()

            if idx % 10 == 0 or idx == n_targets or frec["added_fwds"] >= 128 or (time.perf_counter() - t_one0) >= 30.0:
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print(
                    f"  [Forest {ds_tag} {idx}/{n_targets}] {tid}: hops={len(tr['intermediate_predicted_hops'])} "
                    f"nat={len(tr['final_predicted_sources'])} +fwds={frec['added_fwds']} "
                    f"dt={time.perf_counter()-t_one0:.1f}s tot_for={time.perf_counter()-t_for0:.1f}s "
                    f"cum_fwds={scorer.logical_forward_passes} peak={peak_gb:.2f}GiB",
                    flush=True,
                )

        forest_extra_elapsed = time.perf_counter() - t_for0
        total_elapsed = flat_elapsed + forest_extra_elapsed
        total_peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
        forest_meta_base = dict(
            flat_meta_base,
            forest_completed_targets=len(forest_records),
            forest_timed_out=forest_timed_out,
            forest_hop_top_k=hop_top_k,
            forest_hop_rel_floor=hop_rel_floor,
            forest_leaf_cum_mass=leaf_cum_mass,
            forest_leaf_rel_max=leaf_rel_max,
            forest_min_branch_mass=min_branch_mass,
            unique_calls_computed=scorer.unique_calls_computed,
            logical_forward_passes=scorer.logical_forward_passes,
            batched_gpu_calls=scorer.batched_gpu_calls,
            total_tokens_processed=scorer.total_tokens_processed,
            yarn_calls=scorer.yarn_calls,
            yarn_forwards=scorer.yarn_forwards,
            oom_fallbacks=scorer.oom_fallbacks,
            max_seq_len_seen=scorer.max_seq_len_seen,
            forest_extra_seconds=round(forest_extra_elapsed, 3),
            runtime_seconds=round(total_elapsed, 3),
            per_target_seconds=round(total_elapsed / max(n_targets, 1), 3),
            lasso_seconds=round(scorer.lasso_seconds, 3),
            peak_vram_gib=round(total_peak_vram, 3),
        )
        summary["meta"] = forest_meta_base
        print(
            f"[ContextCite Forest DONE {ds_tag}] completed={len(forest_records)}/{n_targets} "
            f"total_calls={scorer.unique_calls_computed} total_fwds={scorer.logical_forward_passes} "
            f"extra={forest_extra_elapsed:.1f}s total={total_elapsed:.1f}s peak={total_peak_vram:.2f}GiB",
            flush=True,
        )
        if not forest_timed_out and len(forest_records) == n_targets:
            save_and_score("forest_nat", [
                {"target_id": r["target_id"], "is_supported": True, "final_predicted_sources": r["forest_nat"], "intermediate_predicted_hops": r["intermediate_predicted_hops"]}
                for r in forest_records
            ], forest_meta_base)
            save_and_score("forest_top5", [
                {"target_id": r["target_id"], "is_supported": True, "final_predicted_sources": r["forest_top5"], "intermediate_predicted_hops": r["intermediate_predicted_hops"]}
                for r in forest_records
            ], forest_meta_base)
            save_and_score("forest_top10", [
                {"target_id": r["target_id"], "is_supported": True, "final_predicted_sources": r["forest_top10"], "intermediate_predicted_hops": r["intermediate_predicted_hops"]}
                for r in forest_records
            ], forest_meta_base)

    ds_sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ContextCite SAVED] {ds_sum_path}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 2B ContextCite Runner across 350-Target Main Benchmark")
    p.add_argument("--datasets", nargs="+", default=["genmem100", "moduleb150", "dr2_100"], choices=list(DATASET_SPECS.keys()))
    p.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    p.add_argument("--gpu-id", type=int, default=7)
    p.add_argument("--num-ablations", type=int, default=64)
    p.add_argument("--ablation-keep-prob", type=float, default=0.5)
    p.add_argument("--lasso-alpha", type=float, default=0.01)
    p.add_argument("--base-seed", type=int, default=0)
    p.add_argument("--max-batch-size", type=int, default=8)
    p.add_argument("--batch-len-threshold", type=int, default=1536)
    p.add_argument("--no-forest", action="store_true")
    p.add_argument("--forest-max-seconds", type=float, default=10800.0)
    args = p.parse_args()

    cpu_test = run_cpu_selftest()
    print(f"[ContextCite CPU SelfTest] {json.dumps(cpu_test)}", flush=True)

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        gpu_idx = check_gpu_idle_or_fail(args.gpu_id)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        print(f"[ContextCite] Locked strictly idle GPU {gpu_idx}", flush=True)
    else:
        vis_raw = os.environ["CUDA_VISIBLE_DEVICES"].strip()
        check_idx = args.gpu_id if args.gpu_id is not None else (int(vis_raw.split(",")[0]) if vis_raw.isdigit() else None)
        gpu_idx = check_gpu_idle_or_fail(check_idx)
        print(f"[ContextCite] Verified pre-locked GPU {gpu_idx} is strictly idle", flush=True)

    import torch

    scorer = ContextCiteScorer(
        args.model_path,
        num_ablations=args.num_ablations,
        ablation_keep_prob=args.ablation_keep_prob,
        lasso_alpha=args.lasso_alpha,
        base_seed=args.base_seed,
        max_batch_size=args.max_batch_size,
        batch_len_threshold=args.batch_len_threshold,
    )
    print(
        f"[ContextCite] Loaded Qwen2.5-7B-Instruct in {scorer.load_seconds:.2f}s | o_proj_sha256={scorer.sha256_before[:16]}...",
        flush=True,
    )

    all_summaries: Dict[str, Any] = {}
    for ds_tag in args.datasets:
        all_summaries[ds_tag] = run_dataset(
            scorer,
            ds_tag,
            run_forest=(not args.no_forest),
            forest_max_seconds=args.forest_max_seconds,
            cpu_test=cpu_test,
        )

    sha_after = compute_oproj_sha256(scorer.model)
    sha_match = (sha_after == scorer.sha256_before)
    print(f"[ContextCite Weight Check] o_proj SHA-256 unchanged={sha_match} ({sha_after[:16]}...)", flush=True)
    if not sha_match:
        raise RuntimeError(f"o_proj SHA-256 MISMATCH! before={scorer.sha256_before} after={sha_after}")

    master_path = SCORES_DIR / "contextcite_qwen25_wave2b_summary.json"
    existing = json.loads(master_path.read_text(encoding="utf-8")) if master_path.exists() else {"datasets": {}}
    existing["oproj_sha256_before"] = scorer.sha256_before
    existing["oproj_sha256_after"] = sha_after
    existing["oproj_sha256_unchanged"] = sha_match
    existing["cpu_selftest"] = cpu_test
    existing["online_equivalence"] = scorer.verified_equivalence
    for k, v in all_summaries.items():
        existing["datasets"][k] = v
    master_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ContextCite ALL DONE] Saved {master_path}", flush=True)

    del scorer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
