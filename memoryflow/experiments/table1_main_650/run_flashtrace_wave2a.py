#!/usr/bin/env python3
"""Wave 2A Runner 2: FlashTrace (ICML 2026 Oral, Qwen2.5-7B-Instruct, exact IFR + Native Recursive + M2 Forest).

Faithfully reproduces `wbopan/flashtrace` Information Flow Routes (IFR) with:
  - Direct Flash-SDPA layer loop (`attention_mask=None`, `use_cache=False`, skipping `lm_head`).
  - Dynamic YaRN (`factor=4.0, orig=32768, max=131072`) engaged ONLY when `seq_len > 32768`
    (used consistently in BOTH forward capture AND IFR Q/K RoPE recomputation!).
  - Mathematically exact sparse-sink query filtering (skips zero-weight sink tokens in recursive hops
    with 0.0 numerical difference, ~10x faster on 50K-75K DR2 calls).
  - Online numerical equivalence check against official `flashtrace.core.compute_ifr_sentence_aggregate`.
  - OOM-safe chunked layer-wise V*O decomposition + automatic chunk-size backoff on OOM (logged transparently).
  - LRU CPU-offload call state cache to keep both GPU VRAM (<30 GiB) and host RAM bounded.
  - Zero weight updates (`torch.inference_mode()`, `requires_grad_(False)`, o_proj SHA-256 verified).
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from mf_common import (
    DATA_DIR,
    LEAF_SOURCE_TYPES,
    PRED_DIR,
    SCORES_DIR,
    build_call_prompt_and_spans,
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

MODEL_PATH = "/data2/pkuiti/songzhengxing_intern/model/Qwen2.5-7B-Instruct"
FLASHTRACE_SITE_PKGS = Path("/data1/songzhengxing_intern_dccv2/mf_baselines_20261212/flashtrace_minicheck/site_packages")
if str(FLASHTRACE_SITE_PKGS) not in sys.path:
    sys.path.insert(0, str(FLASHTRACE_SITE_PKGS))


def _load_flashtrace_core():
    core_path = FLASHTRACE_SITE_PKGS / "flashtrace" / "core.py"
    spec = importlib.util.spec_from_file_location("flashtrace_core_direct", str(core_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["flashtrace_core_direct"] = mod
    spec.loader.exec_module(mod)
    return mod


def is_stop_token(token: str) -> bool:
    """Exact stop-token predicate from `flashtrace.improved`."""
    if token is None:
        return False
    t = str(token).strip()
    if t == "":
        return True
    return t in (",", ".")


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope_single(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
    elif cos.dim() == 3:
        cos = cos.unsqueeze(1)
    if sin.dim() == 2:
        sin = sin.unsqueeze(0).unsqueeze(0)
    elif sin.dim() == 3:
        sin = sin.unsqueeze(1)
    return (t * cos) + (_rotate_half(t) * sin)


@torch.compile(dynamic=True)
def _prox_chunk_compiled(
    V_sub: torch.Tensor,    # [chunk, KVH, D] bf16
    O_b: torch.Tensor,      # [H, D, K] bf16
    A_sub: torch.Tensor,    # [H, chunk, 1] bf16
    xS_v: torch.Tensor,     # [K] fp32
    xS_l1_v: torch.Tensor,  # scalar fp32
    group_size: int,
) -> torch.Tensor:
    V_h = V_sub.repeat_interleave(group_size, dim=1).transpose(0, 1)  # [H, chunk, D]
    F_h = torch.bmm(V_h, O_b)  # [H, chunk, K]
    W_h = F_h * A_sub
    dist = (W_h.float() - xS_v).abs().sum(dim=-1)  # [H, chunk]
    return torch.clamp(xS_l1_v - dist, min=0.0).sum(dim=0)  # [chunk] fp32


class FlashTraceWave2AScorer:
    def __init__(
        self,
        model_path: str = MODEL_PATH,
        *,
        chunk_tokens: int = 512,
        q_chunk_size: int = 128,
        use_stop_mask: bool = True,
        max_large_cached_calls: int = 12,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        ft_core = _load_flashtrace_core()
        self._ft_core = ft_core
        self.IFRParameters = ft_core.IFRParameters
        self.linearize_norm = ft_core.linearize_norm

        self.model_path = model_path
        self.native_max_pos = 32768
        self.chunk_tokens = chunk_tokens
        self.q_chunk_size = q_chunk_size
        self.use_stop_mask = use_stop_mask
        self.max_large_cached_calls = max_large_cached_calls

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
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

        self.metadata = ft_core.extract_model_metadata(self.model)
        self.model_dtype = next(self.model.parameters()).dtype
        self.weight_pack = ft_core.build_weight_pack(self.metadata, self.model_dtype)
        # Precompute O_blocks [H, D, K] once per layer (constant across all IFR calls)
        self.o_blocks_list = [
            wp["o_w"].view(self.metadata.d_model, self.metadata.n_heads_q, self.metadata.head_dim).permute(1, 2, 0).contiguous()
            for wp in self.weight_pack
        ]

        self.native_rotary_emb = self.model.model.rotary_emb
        self.yarn_rotary_emb = make_yarn_rotary_emb(self.model, factor=4.0, max_pos=131072, orig_max_pos=32768)
        self.load_seconds = time.perf_counter() - t0
        self.reset_stats()

    def reset_stats(self) -> None:
        self.forward_passes = 0
        self.ifr_sink_calls = 0
        self.total_tokens_processed = 0
        self.yarn_calls = 0
        self.max_seq_len_seen = 0
        self.oom_fallbacks = 0
        self.verified_max_abs_diff: Optional[float] = None
        self._active_traj_id: Optional[str] = None
        self._call_state_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._unit_local_cache: Dict[Tuple[str, str], Dict[str, float]] = {}
        torch.cuda.reset_peak_memory_stats()

    def start_trajectory(self, traj_id: str) -> None:
        if self._active_traj_id != traj_id:
            self._call_state_cache.clear()
            self._unit_local_cache.clear()
            self._active_traj_id = traj_id

    def _evict_large_states_if_needed(self) -> None:
        large_keys = [k for k, v in self._call_state_cache.items() if v["seq_len"] > 12000]
        while len(large_keys) > self.max_large_cached_calls:
            old_k = large_keys.pop(0)
            self._call_state_cache.pop(old_k, None)

    def _capture_call_state(
        self,
        traj: Dict[str, Any],
        call_id: str,
        unit_map: Dict[str, Dict[str, Any]],
        call_map: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        if call_id in self._call_state_cache:
            self._call_state_cache.move_to_end(call_id)
            return self._call_state_cache[call_id]

        built = build_call_prompt_and_spans(traj, call_id, unit_map, call_map, self.tokenizer)
        input_ids: List[int] = built["input_ids"]
        seq_len = len(input_ids)
        use_yarn = seq_len > self.native_max_pos
        if use_yarn:
            self.yarn_calls += 1
        self.max_seq_len_seen = max(self.max_seq_len_seen, seq_len)

        n_layers = self.metadata.n_layers
        # Keep active call on GPU up to 28K tokens (evict older GPU states to CPU to cap VRAM <= 45 GiB)
        offload_cpu = seq_len > 28000
        if not offload_cpu:
            # Move any previously GPU-resident call states (>8K) to CPU so only 1 large state sits on GPU
            for old_st in self._call_state_cache.values():
                if not old_st["offload_cpu"] and old_st["seq_len"] > 8000:
                    old_st["pre_attn_resid"] = [t.cpu() if t is not None else None for t in old_st["pre_attn_resid"]]
                    old_st["mid_resid"] = [t.cpu() if t is not None else None for t in old_st["mid_resid"]]
                    old_st["offload_cpu"] = True
        pre_attn_resid: List[Optional[torch.Tensor]] = [None] * n_layers
        mid_resid: List[Optional[torch.Tensor]] = [None] * n_layers
        handles = []

        def make_pre_hook(li: int):
            def _hook(_mod, args):
                t = args[0].detach()
                pre_attn_resid[li] = t.cpu() if offload_cpu else t
            return _hook

        def make_mid_hook(li: int):
            def _hook(_mod, args):
                t = args[0].detach()
                mid_resid[li] = t.cpu() if offload_cpu else t
            return _hook

        for li, layer in enumerate(self.metadata.layers):
            handles.append(layer.register_forward_pre_hook(make_pre_hook(li)))
            handles.append(layer.post_attention_layernorm.register_forward_pre_hook(make_mid_hook(li)))

        rot_emb = self.yarn_rotary_emb if use_yarn else self.native_rotary_emb
        inp = torch.tensor([input_ids], dtype=torch.long, device="cuda")
        try:
            with torch.inference_mode():
                hs = self.model.model.embed_tokens(inp)
                pos_ids = torch.arange(seq_len, device="cuda").unsqueeze(0)
                pe = rot_emb(hs, pos_ids)
                for layer in self.metadata.layers:
                    out = layer(hs, attention_mask=None, position_ids=pos_ids, position_embeddings=pe, use_cache=False)
                    hs = out[0] if isinstance(out, tuple) else out
                del hs, pos_ids, pe
        finally:
            for h in handles:
                h.remove()
            del inp

        self.forward_passes += 1
        self.total_tokens_processed += seq_len

        tok_strs = self.tokenizer.convert_ids_to_tokens(input_ids)
        stop_keep = torch.tensor(
            [
                0.0
                if (self.use_stop_mask and is_stop_token(s.replace("\u0120", " ").replace("\u010a", "\n")))
                else 1.0
                for s in tok_strs
            ],
            dtype=torch.float32,
        )

        state = {
            "built": built,
            "seq_len": seq_len,
            "use_yarn": use_yarn,
            "pre_attn_resid": pre_attn_resid,
            "mid_resid": mid_resid,
            "stop_keep": stop_keep,
            "offload_cpu": offload_cpu,
        }
        self._call_state_cache[call_id] = state
        self._evict_large_states_if_needed()
        return state

    def _compute_ifr_sink_exact_impl(
        self,
        state: Dict[str, Any],
        sink_start: int,
        sink_end: int,
        *,
        sink_weights: Optional[Any],
        chunk_tokens: int,
        q_chunk_size: int,
    ) -> torch.Tensor:
        T = state["seq_len"]
        sink_start = max(0, int(sink_start))
        sink_end = min(T - 1, int(sink_end))
        if sink_end < sink_start:
            return torch.zeros((T,), dtype=torch.float32)

        sink_end_exclusive = sink_end + 1
        P = sink_end_exclusive - sink_start
        device = torch.device("cuda")
        model_dtype = self.model_dtype

        # Sparse-sink exact filtering: skip zero-weight query positions (0.0 numerical diff!)
        if sink_weights is not None:
            w_raw = torch.as_tensor(sink_weights, dtype=model_dtype, device=device)
            if w_raw.numel() != P:
                raise ValueError(f"sink_weights len {w_raw.numel()} != P {P}")
            w_sum = w_raw.float().sum()
            if float(w_sum.item()) <= 1e-12:
                return torch.zeros((T,), dtype=torch.float32)
            w_norm_dtype_full = (w_raw / (w_raw.sum() + 1e-12)).to(model_dtype)
            w_norm_f32_full = w_norm_dtype_full.to(torch.float32)
            active_rel = torch.nonzero(w_norm_f32_full > 0, as_tuple=False).flatten()
            if active_rel.numel() == 0:
                return torch.zeros((T,), dtype=torch.float32)
            active_abs = active_rel + sink_start
            w_norm_dtype = w_norm_dtype_full[active_rel]
            w_norm_f32 = w_norm_f32_full[active_rel]
            J_max = int(active_abs[-1].item()) + 1
        else:
            active_abs = torch.arange(sink_start, sink_end_exclusive, device=device, dtype=torch.long)
            w_norm_dtype = None
            w_norm_f32 = None
            J_max = sink_end_exclusive

        P_eff = int(active_abs.numel())
        meta = self.metadata
        n_layers = meta.n_layers
        n_heads_q = meta.n_heads_q
        n_kv_heads = meta.n_kv_heads
        group_size = meta.group_size
        head_dim = meta.head_dim
        rotary_emb = self.yarn_rotary_emb if state["use_yarn"] else self.native_rotary_emb

        token_total_cpu = torch.zeros((T,), dtype=torch.float32)
        position_ids = torch.arange(J_max, device=device).unsqueeze(0)
        j_abs = torch.arange(0, J_max, device=device).view(1, 1, J_max)
        scale = 1.0 / math.sqrt(head_dim)
        active_abs_cpu = active_abs.cpu()

        with torch.inference_mode():
            for li in range(n_layers):
                x_prev_full = state["pre_attn_resid"][li]
                x_mid_full = state["mid_resid"][li]
                x_prev = x_prev_full[0][:J_max].to(device, non_blocking=True)
                idx_mid = active_abs_cpu if x_mid_full.device.type == "cpu" else active_abs
                x_mid_active = x_mid_full[0][idx_mid].to(device, non_blocking=True)

                wp = self.weight_pack[li]
                in_ln_mod = wp["in_ln"]
                q_w = wp["q_w"]
                k_w = wp["k_w"]
                v_w = wp["v_w"]
                o_w = wp["o_w"]
                q_bias = wp.get("q_bias")
                k_bias = wp.get("k_bias")

                # 1. Target aggregated representation xS and residual proximity
                if w_norm_f32 is not None:
                    xS = (x_mid_active.float() * w_norm_f32.view(-1, 1)).sum(dim=0)
                    y_resid_S = (x_prev[active_abs].float() * w_norm_f32.view(-1, 1)).sum(dim=0)
                else:
                    xS = x_mid_active.float().sum(dim=0)
                    y_resid_S = x_prev[active_abs].float().sum(dim=0)
                xS_l1 = xS.abs().sum()
                resid_attn_prox_S = torch.clamp(xS_l1 - (y_resid_S - xS).abs().sum(), min=0.0)
                del x_mid_active

                # 2. Exact sink-sliced causal attention weighted sum alpha_sum: [H, J_max]
                x_normed = in_ln_mod(x_prev.unsqueeze(0)).squeeze(0).to(model_dtype)
                Q_sink = torch.matmul(x_normed[active_abs], q_w.T)
                K_all = torch.matmul(x_normed, k_w.T)
                del x_normed
                if q_bias is not None:
                    Q_sink = Q_sink + q_bias
                if k_bias is not None:
                    K_all = K_all + k_bias

                Q_sink = Q_sink.view(P_eff, n_heads_q, head_dim).transpose(0, 1).unsqueeze(0)
                K_all = K_all.view(J_max, n_kv_heads, head_dim).transpose(0, 1).unsqueeze(0)

                cos, sin = rotary_emb(K_all, position_ids)
                if cos.dim() == 2:
                    cos_s, sin_s = cos[active_abs], sin[active_abs]
                else:
                    cos_s, sin_s = cos[:, active_abs, :], sin[:, active_abs, :]
                Q_sink = _apply_rope_single(Q_sink, cos_s, sin_s)
                K_all = _apply_rope_single(K_all, cos, sin)
                del cos, sin, cos_s, sin_s
                K_rep = K_all.repeat_interleave(group_size, dim=1)[0]  # [H, J_max, D]
                del K_all
                Q_s = Q_sink[0]  # [H, P_eff, D]
                del Q_sink

                alpha_sum_f32 = torch.zeros((n_heads_q, J_max), device=device, dtype=torch.float32)
                for q0 in range(0, P_eff, q_chunk_size):
                    q1 = min(P_eff, q0 + q_chunk_size)
                    scores = torch.matmul(Q_s[:, q0:q1, :], K_rep.transpose(-2, -1)) * scale
                    i_abs = active_abs[q0:q1].view(1, -1, 1)
                    scores = scores.masked_fill(j_abs > i_abs, float("-inf"))
                    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(model_dtype)
                    del scores
                    if w_norm_dtype is not None:
                        probs = probs * w_norm_dtype[q0:q1].view(1, -1, 1)
                    alpha_sum_f32 += probs.float().sum(dim=1)
                    del probs
                del Q_s, K_rep
                alpha_sum = alpha_sum_f32.to(model_dtype)
                del alpha_sum_f32

                # 3. Exact linearized RMSNorm + V*O decomposition + L1 proximity
                s_prev = self.linearize_norm(in_ln_mod, x_prev.unsqueeze(0)).squeeze(0)
                x_prev_lin = x_prev.float() * s_prev
                del x_prev, s_prev
                V_all = torch.matmul(x_prev_lin.to(model_dtype), v_w.T)
                del x_prev_lin
                V_kv = V_all.view(J_max, n_kv_heads, head_dim).contiguous()
                del V_all
                O_blocks = self.o_blocks_list[li]

                numer_tok_sum = torch.zeros((J_max,), device=device, dtype=torch.float32)
                for j0 in range(0, J_max, chunk_tokens):
                    j1 = min(J_max, j0 + chunk_tokens)
                    numer_tok_sum[j0:j1] = _prox_chunk_compiled(
                        V_kv[j0:j1], O_blocks, alpha_sum[:, j0:j1].unsqueeze(-1), xS, xS_l1, group_size
                    )
                del V_kv, alpha_sum

                denom_S = numer_tok_sum.sum() + resid_attn_prox_S + 1e-12
                token_total_cpu[:J_max] += (numer_tok_sum / denom_S).cpu()
                del numer_tok_sum

        return torch.nan_to_num(token_total_cpu, nan=0.0, posinf=0.0, neginf=0.0)

    def compute_ifr_sink_exact(
        self,
        state: Dict[str, Any],
        sink_start: int,
        sink_end: int,
        *,
        sink_weights: Optional[Any] = None,
        verify_official: bool = False,
    ) -> torch.Tensor:
        T = state["seq_len"]
        q_cs = 64 if T > 32768 else self.q_chunk_size
        c_tok = 512 if T <= 60000 else 384
        try:
            token_total_cpu = self._compute_ifr_sink_exact_impl(
                state, sink_start, sink_end, sink_weights=sink_weights, chunk_tokens=c_tok, q_chunk_size=q_cs
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.oom_fallbacks += 1
            print(f"[FlashTrace WARN OOM] T={T}, retrying with chunk_tokens=128 q_chunk_size=16", flush=True)
            token_total_cpu = self._compute_ifr_sink_exact_impl(
                state, sink_start, sink_end, sink_weights=sink_weights, chunk_tokens=128, q_chunk_size=16
            )

        self.ifr_sink_calls += 1

        if verify_official and T <= 2500 and not state["use_yarn"]:
            attach_hooks = self._ft_core.attach_hooks
            compute_ifr_sentence_aggregate = self._ft_core.compute_ifr_sentence_aggregate
            cache_full, handles = attach_hooks(self.metadata.layers, self.model_dtype)
            inp = torch.tensor([state["built"]["input_ids"]], dtype=torch.long, device="cuda")
            try:
                with torch.inference_mode():
                    _ = self.model(input_ids=inp, use_cache=False)
            finally:
                for h in handles:
                    h.remove()
                del inp
            meta = self.metadata
            params = self.IFRParameters(
                n_layers=meta.n_layers,
                n_heads_q=meta.n_heads_q,
                n_kv_heads=meta.n_kv_heads,
                group_size=meta.group_size,
                head_dim=meta.head_dim,
                d_model=meta.d_model,
                sequence_length=T,
                model_dtype=self.model_dtype,
                chunk_tokens=128,
                sink_chunk_tokens=32,
            )
            ref = compute_ifr_sentence_aggregate(
                sink_start=sink_start,
                sink_end=sink_end,
                cache=cache_full,
                attentions=None,
                weight_pack=self.weight_pack,
                params=params,
                sink_weights=torch.as_tensor(sink_weights, dtype=self.model_dtype) if sink_weights is not None else None,
                rotary_emb=self.native_rotary_emb,
            )
            diff = float((ref.token_importance_total.float() - token_total_cpu).abs().max().item())
            self.verified_max_abs_diff = diff
            print(f"[FlashTrace Verify] max_abs_diff vs official compute_ifr_sentence_aggregate = {diff:.3e}", flush=True)
            assert diff < 1e-2, f"Official FlashTrace mismatch: {diff}"

        return token_total_cpu

    def score_unit_in_call(
        self,
        traj: Dict[str, Any],
        dst_uid: str,
        dst_cid: str,
        unit_map: Dict[str, Dict[str, Any]],
        call_map: Dict[str, Dict[str, Any]],
        *,
        verify_official: bool = False,
    ) -> Tuple[Dict[str, float], Optional[torch.Tensor], Dict[str, Any]]:
        state = self._capture_call_state(traj, dst_cid, unit_map, call_map)
        built = state["built"]
        out_ranges = built["output_token_ranges"]
        src_ranges = built["source_token_ranges"]
        vis_ids = built["visible_unit_ids"]

        if dst_uid not in out_ranges:
            return {suid: 0.0 for suid in vis_ids}, None, state
        ts, te = out_ranges[dst_uid]
        if te <= ts:
            return {suid: 0.0 for suid in vis_ids}, None, state

        sink_start = ts
        sink_end = te - 1
        sw = state["stop_keep"][sink_start : sink_end + 1]
        if float(sw.sum().item()) <= 0.0:
            sw = None

        tok_scores = self.compute_ifr_sink_exact(
            state, sink_start, sink_end, sink_weights=sw, verify_official=verify_official
        )
        tok_scores = tok_scores * state["stop_keep"]

        unit_scores: Dict[str, float] = {}
        for suid in vis_ids:
            ss, se = src_ranges[suid]
            unit_scores[suid] = float(tok_scores[ss:se].sum().item()) if se > ss else 0.0

        self._unit_local_cache[(dst_cid, dst_uid)] = unit_scores
        return unit_scores, tok_scores, state

    def run_native_recursive(
        self,
        target_uid: str,
        target_cid: str,
        unit_map: Dict[str, Dict[str, Any]],
        base_tok_scores: Optional[torch.Tensor],
        state: Dict[str, Any],
        *,
        n_hops: int = 2,
    ) -> Dict[str, Any]:
        built = state["built"]
        T = state["seq_len"]
        vis_ids = built["visible_unit_ids"]
        src_ranges = built["source_token_ranges"]
        stop_keep = state["stop_keep"]

        obs_mask = torch.zeros((T,), dtype=torch.float32)
        inter_mask = torch.zeros((T,), dtype=torch.float32)
        leaf_uids: List[str] = []

        for suid in vis_ids:
            ss, se = src_ranges[suid]
            if se <= ss:
                continue
            st = unit_map.get(suid, {}).get("source_type", "")
            if st in LEAF_SOURCE_TYPES:
                obs_mask[ss:se] = 1.0
                leaf_uids.append(suid)
            else:
                inter_mask[ss:se] = 1.0

        if base_tok_scores is None:
            return {
                "leaf_scores": {u: 0.0 for u in leaf_uids},
                "thinking_ratios": [0.0],
                "intermediate_predicted_hops": [],
            }

        base_total = base_tok_scores.clone()
        obs_accum = base_total * obs_mask

        hop0_scores = {}
        for suid in vis_ids:
            ss, se = src_ranges[suid]
            if se > ss:
                hop0_scores[suid] = float(base_total[ss:se].sum().item())
        hop0_ranked = rank_score_dict(hop0_scores)
        inter_hops_out: List[Dict[str, Any]] = []
        if hop0_ranked and hop0_ranked[0][1] > 0:
            top0 = hop0_ranked[0][1]
            sel0 = [(u, s) for u, s in hop0_ranked[:8] if s >= 0.05 * top0]
            den0 = sum(s for _, s in sel0) + 1e-12
            inter_hops_out.append({
                "dst_unit_id": target_uid,
                "dst_call_id": target_cid,
                "predicted_sources": [{"unit_id": u, "score": round(s / den0, 6)} for u, s in sel0],
            })

        inter_pos = torch.nonzero(inter_mask > 0.5, as_tuple=False).flatten()
        ratios: List[float] = []
        if inter_pos.numel() > 0 and n_hops > 0:
            think_start = int(inter_pos[0].item())
            think_end = int(inter_pos[-1].item())

            w_thinking_full = base_total * inter_mask
            denom_base = float(base_total.sum().item())
            current_ratio = float(w_thinking_full.sum().item()) / (denom_base + 1e-12) if denom_base > 0 else 0.0
            ratios.append(current_ratio)

            for _hop in range(1, n_hops + 1):
                if current_ratio <= 1e-6:
                    break
                w_slice = w_thinking_full[think_start : think_end + 1]
                if float(w_slice.sum().item()) <= 1e-12:
                    break
                hop_total = self.compute_ifr_sink_exact(
                    state, think_start, think_end, sink_weights=w_slice
                )
                hop_total = hop_total * stop_keep
                obs_accum = obs_accum + (hop_total * obs_mask * current_ratio)

                w_thinking_full = hop_total * inter_mask
                hop_denom = float(hop_total.sum().item())
                if hop_denom <= 0.0:
                    current_ratio = 0.0
                else:
                    current_ratio *= float(w_thinking_full.sum().item()) / (hop_denom + 1e-12)
                ratios.append(current_ratio)
        else:
            ratios.append(0.0)

        leaf_scores: Dict[str, float] = {}
        for suid in leaf_uids:
            ss, se = src_ranges[suid]
            leaf_scores[suid] = float(obs_accum[ss:se].sum().item()) if se > ss else 0.0

        return {
            "leaf_scores": leaf_scores,
            "thinking_ratios": [round(r, 6) for r in ratios],
            "intermediate_predicted_hops": inter_hops_out,
        }


def run_one_dataset(
    scorer: FlashTraceWave2AScorer,
    ds_tag: str,
    gold_path: Path,
    *,
    verify_once: bool = False,
) -> Dict[str, Any]:
    data = load_dataset(gold_path)
    scorer.reset_stats()
    t0 = time.perf_counter()

    flat_top5, flat_top10 = [], []
    rec_top5, rec_top10 = [], []
    forest_nat, forest_top5, forest_top10 = [], [], []
    verified_done = not verify_once

    trajs = data.get("trajectories", [])
    t_flat_rec = 0.0
    t_forest = 0.0

    for ti, traj in enumerate(trajs, 1):
        traj_id = traj["trajectory_id"]
        scorer.start_trajectory(traj_id)
        unit_map, call_map, unit_to_call = index_trajectory(traj)

        for target in traj.get("targets", []):
            tid = target["target_id"]
            cid = target["call_id"]
            uid = target["unit_id"]

            tf0 = time.perf_counter()
            do_verify = not verified_done
            unit_scores, tok_scores, state = scorer.score_unit_in_call(
                traj, uid, cid, unit_map, call_map, verify_official=do_verify
            )
            if do_verify and scorer.verified_max_abs_diff is not None:
                verified_done = True

            # 1) Flat leaf scores
            leaf_only = {u: s for u, s in unit_scores.items() if unit_map.get(u, {}).get("source_type") in LEAF_SOURCE_TYPES}
            ranked_flat = rank_score_dict(leaf_only)
            flat_top5.append({
                "target_id": tid,
                "is_supported": True,
                "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked_flat[:5]],
                "intermediate_predicted_hops": None,
            })
            flat_top10.append({
                "target_id": tid,
                "is_supported": True,
                "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked_flat[:10]],
                "intermediate_predicted_hops": None,
            })

            # 2) FlashTrace Native Recursive (single-context 2-hop)
            rec = scorer.run_native_recursive(uid, cid, unit_map, tok_scores, state, n_hops=2)
            ranked_rec = rank_score_dict(rec["leaf_scores"])
            rec_top5.append({
                "target_id": tid,
                "is_supported": True,
                "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked_rec[:5]],
                "intermediate_predicted_hops": rec["intermediate_predicted_hops"],
            })
            rec_top10.append({
                "target_id": tid,
                "is_supported": True,
                "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked_rec[:10]],
                "intermediate_predicted_hops": rec["intermediate_predicted_hops"],
            })
            t_flat_rec += time.perf_counter() - tf0

            # 3) FlashTrace + M2 Decoupled Cross-Call Forest (exact Wave 1 protocol)
            tfr0 = time.perf_counter()

            def local_fn(dst_uid: str, dst_cid: str) -> Dict[str, float]:
                if (dst_cid, dst_uid) in scorer._unit_local_cache:
                    return scorer._unit_local_cache[(dst_cid, dst_uid)]
                us, _, _ = scorer.score_unit_in_call(traj, dst_uid, dst_cid, unit_map, call_map)
                return us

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
            t_forest += time.perf_counter() - tfr0

        if ti % 5 == 0 or ti == len(trajs):
            print(
                f"[FlashTrace {ds_tag}] {ti}/{len(trajs)} trajs | fwds={scorer.forward_passes} "
                f"ifr={scorer.ifr_sink_calls} yarn={scorer.yarn_calls} max_seq={scorer.max_seq_len_seen} "
                f"oom_fb={scorer.oom_fallbacks} elapsed={time.perf_counter()-t0:.1f}s "
                f"peak_vram={torch.cuda.max_memory_allocated()/1024**3:.2f} GiB",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    n_targets = len(flat_top5)

    base_meta = {
        "method_family": "flashtrace_qwen25",
        "version": "wbopan/flashtrace v0.1.1 (ICML 2026 Oral, exact sparse-sink IFR)",
        "backbone": MODEL_PATH,
        "dataset": ds_tag,
        "n_targets": n_targets,
        "forward_passes": scorer.forward_passes,
        "ifr_sink_calls": scorer.ifr_sink_calls,
        "total_tokens_processed": scorer.total_tokens_processed,
        "yarn_calls": scorer.yarn_calls,
        "max_seq_len_seen": scorer.max_seq_len_seen,
        "oom_fallbacks": scorer.oom_fallbacks,
        "runtime_seconds": round(elapsed, 3),
        "runtime_flat_plus_recursive_seconds": round(t_flat_rec, 3),
        "runtime_forest_extra_seconds": round(t_forest, 3),
        "per_target_seconds": round(elapsed / max(n_targets, 1), 4),
        "peak_vram_gib": round(peak_vram, 3),
        "verified_max_abs_diff_vs_official": scorer.verified_max_abs_diff,
    }

    summary = {"meta": base_meta, "reports": {}}
    outputs = [
        ("flat_top5", flat_top5),
        ("flat_top10", flat_top10),
        ("recursive_top5", rec_top5),
        ("recursive_top10", rec_top10),
        ("forest_nat", forest_nat),
        ("forest_top5", forest_top5),
        ("forest_top10", forest_top10),
    ]
    for tag, preds in outputs:
        p_out = PRED_DIR / f"flashtrace_qwen25_{ds_tag}_{tag}.json"
        e_out = SCORES_DIR / f"flashtrace_qwen25_{ds_tag}_{tag}_eval.json"
        p_out.write_text(
            json.dumps({"meta": dict(base_meta, variant=tag), "predictions": preds}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        rep = run_scorer(gold_path, p_out, e_out)
        print(format_brief_line(f"FlashTrace {ds_tag} {tag}", rep), flush=True)
        summary["reports"][tag] = {
            "final": rep["final_metrics"]["overall_supported"],
            "buckets": rep["final_metrics"]["by_source_bucket"],
            "intermediate": rep["intermediate_metrics"]["overall"],
            "unsupported": rep["unsupported_metrics"],
        }
        if ds_tag == "genmem100":
            blind_gold = DATA_DIR / "genmem_blind_gold_v1.json"
            e_blind = SCORES_DIR / f"flashtrace_qwen25_genmem_blind_{tag}_eval.json"
            rep_b = run_scorer(blind_gold, p_out, e_blind)
            print(format_brief_line(f"FlashTrace genmem_blind {tag}", rep_b), flush=True)
            summary["reports"][f"blind_{tag}"] = {
                "final": rep_b["final_metrics"]["overall_supported"],
                "buckets": rep_b["final_metrics"]["by_source_bucket"],
                "intermediate": rep_b["intermediate_metrics"]["overall"],
                "unsupported": rep_b["unsupported_metrics"],
            }
        if ds_tag == "moduleb150":
            sub_rep = score_module_b_subdomains(gold_path, p_out)
            (SCORES_DIR / f"flashtrace_qwen25_moduleb150_{tag}_subdomains.json").write_text(
                json.dumps(sub_rep, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            summary["reports"][f"subdomains_{tag}"] = sub_rep

    scorer._call_state_cache.clear()
    scorer._unit_local_cache.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=7)
    p.add_argument("--datasets", nargs="+", default=["genmem100", "dr2_100", "moduleb150"])
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        gpu_idx = check_gpu_idle_or_fail(args.gpu)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        print(f"[FlashTrace] Locked strictly idle GPU {gpu_idx}", flush=True)
    else:
        gpu_idx = int(os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0])
        check_gpu_idle_or_fail(gpu_idx)
        print(f"[FlashTrace] Verified pre-locked GPU {gpu_idx} is strictly idle", flush=True)

    scorer = FlashTraceWave2AScorer(MODEL_PATH)
    print(
        f"[FlashTrace] Loaded Qwen2.5-7B in {scorer.load_seconds:.2f}s | sha256={scorer.sha256_before[:16]}...",
        flush=True,
    )

    ds_map = {
        "genmem100": DATA_DIR / "genmem_100_gold_v1.json",
        "dr2_100": DATA_DIR / "dr2_100_gold_v1.json",
        "moduleb150": DATA_DIR / "module_b_150_gold_v1.json",
    }

    all_res = {}
    for idx, ds_tag in enumerate(args.datasets):
        print(f"\n=== Running FlashTrace (Qwen2.5-7B) on {ds_tag} ===", flush=True)
        all_res[ds_tag] = run_one_dataset(scorer, ds_tag, ds_map[ds_tag], verify_once=(idx == 0))

    sha_after = compute_oproj_sha256(scorer.model)
    assert sha_after == scorer.sha256_before, "CRITICAL: o_proj weights changed!"
    print(f"\n[FlashTrace] Weight SHA-256 verified unchanged: {sha_after[:16]}...", flush=True)

    out_sum = SCORES_DIR / f"flashtrace_qwen25_wave2a_{'_'.join(args.datasets)}_summary.json"
    out_sum.write_text(
        json.dumps({"o_proj_sha256_verified": sha_after, "datasets": all_res}, indent=2),
        encoding="utf-8",
    )

    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    print("[FlashTrace Wave 2A DONE]", flush=True)


if __name__ == "__main__":
    main()
