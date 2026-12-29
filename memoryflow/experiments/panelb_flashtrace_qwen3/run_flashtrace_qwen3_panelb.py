#!/usr/bin/env python3
"""Panel B Runner: FlashTrace (ICML 2026 Oral) on Qwen3-8B across all 650 targets (6 datasets).

100% protocol parity with canonical `run_flashtrace_wave2a.py` (Qwen2.5-7B-Instruct), upgraded for
Qwen3-8B architectural exactness:
  - 36 layers, 32 Q heads, 8 KV heads (group_size=4), head_dim=128, d_model=4096.
  - Exact QK-Norm (`self_attn.q_norm` and `self_attn.k_norm`) applied BEFORE RoPE, matching
    `Qwen3Attention.forward` bit-for-bit.
  - Native RoPE up to `native_max_pos = 40960`, dynamic YaRN (`factor=4.0, orig=32768, max=131072`)
    engaged ONLY when `seq_len > 40960` (identical to MemoryFlow Qwen3-8B).
  - Exact `Qwen3RMSNorm.variance_epsilon` handling in `linearize_norm`.
  - Online mathematical equivalence check against official `flashtrace.core.compute_ifr_sentence_aggregate`
    fed with true HuggingFace eager `Qwen3ForCausalLM(..., output_attentions=True)` matrices.
  - Strictly `torch.inference_mode()` + `requires_grad_(False)` + `o_proj` SHA-256 verification
    (`d4ec1dc94061f33b...`) before & after every dataset.
  - Per-dataset checkpointing & automatic 650-target scoreboard aggregation.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

BASE_DIR = Path("/data/pkuiti/songzhengxing_intern/mf_panelb_flashtrace_q3_20261222")
SCRIPTS_DIR = BASE_DIR / "scripts"
DATA_DIR = BASE_DIR / "data"
PRED_DIR = BASE_DIR / "predictions"
SCORES_DIR = BASE_DIR / "scores"
LOGS_DIR = BASE_DIR / "logs"

FLASHTRACE_SITE_PKGS = Path("/data/pkuiti/songzhengxing_intern/mf_baselines_20261212/flashtrace_minicheck/site_packages")
for p in (str(SCRIPTS_DIR), str(FLASHTRACE_SITE_PKGS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mf_common import (  # type: ignore
    LEAF_SOURCE_TYPES,
    build_call_prompt_and_spans,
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

MODEL_PATH = "/data/models/qwen/Qwen3-8B"
EXPECTED_OPROJ_PREFIX = "d4ec1dc94061f33b"

DATASET_ORDER = [
    ("genmem100", DATA_DIR / "genmem_100_gold_v1.json"),
    ("widesearch80", DATA_DIR / "widesearch_80_gold_v1.json"),
    ("modulec120", DATA_DIR / "module_c_120_gold_v1.json"),
    ("moduled100", DATA_DIR / "module_d_100_gold_v1.json"),
    ("moduleb150", DATA_DIR / "module_b_150_gold_v1.json"),
    ("dr2_100", DATA_DIR / "dr2_100_gold_v1.json"),
]
DATASET_MAP = dict(DATASET_ORDER)


def check_gpu_safe_for_panelb(gpu_index: int, min_free_gib: float = 65.0, max_util: int = 5) -> None:
    """Verify target GPU has >= min_free_gib free, <= max_util%, and ZERO non-root compute processes."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu_index),
            "--query-gpu=memory.free,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    free_mib, used_mib, total_mib, util_s = [x.strip() for x in out.split(",")]
    free_gib = float(free_mib) / 1024.0
    used_gib = float(used_mib) / 1024.0
    util = int(util_s)

    apps = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu_index),
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()

    non_root_procs = []
    root_procs = []
    if apps:
        for line in apps.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if not parts or not parts[0]:
                continue
            pid = parts[0]
            try:
                user = subprocess.check_output(["ps", "-o", "user=", "-p", pid], text=True).strip()
            except subprocess.CalledProcessError:
                user = "unknown"
            if user == "root":
                root_procs.append((pid, user, parts[1] if len(parts) > 1 else "", parts[2] if len(parts) > 2 else ""))
            else:
                non_root_procs.append((pid, user, parts[1] if len(parts) > 1 else "", parts[2] if len(parts) > 2 else ""))

    print(
        f"[GPU Safety] GPU {gpu_index}: free={free_gib:.2f} GiB, used={used_gib:.2f} GiB, "
        f"util={util}%, root_procs={len(root_procs)}, non_root_procs={len(non_root_procs)}",
        flush=True,
    )
    if non_root_procs:
        raise RuntimeError(f"GPU {gpu_index} has active non-root compute jobs: {non_root_procs}")
    if free_gib < min_free_gib:
        raise RuntimeError(f"GPU {gpu_index} free memory {free_gib:.2f} GiB < {min_free_gib:.2f} GiB")
    if util > max_util:
        raise RuntimeError(f"GPU {gpu_index} utilization {util}% > {max_util}%")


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


def linearize_rmsnorm_exact(module: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Exact linearized RMSNorm/LayerNorm scaling matching Qwen3RMSNorm (variance_epsilon) & flashtrace.core."""
    if x.dtype != torch.float32:
        x = x.float()
    if hasattr(module, "weight") and module.weight is not None:
        w = module.weight.detach().to(device=x.device, dtype=torch.float32).view(1, 1, -1)
    else:
        w = torch.ones(1, 1, x.shape[-1], dtype=torch.float32, device=x.device)
    name = module.__class__.__name__.lower()
    if name.endswith("rmsnorm"):
        eps = getattr(module, "variance_epsilon", getattr(module, "eps", 1e-6))
        rms = (x.pow(2).mean(dim=-1, keepdim=True) + eps).sqrt()
        return w / rms
    eps = getattr(module, "eps", 1e-5)
    mu = x.mean(dim=-1, keepdim=True)
    sigma = ((x - mu).pow(2).mean(dim=-1, keepdim=True) + eps).sqrt()
    return w / sigma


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


class FlashTraceQwen3Scorer:
    def __init__(
        self,
        model_path: str = MODEL_PATH,
        *,
        chunk_tokens: int = 512,
        q_chunk_size: int = 128,
        use_stop_mask: bool = True,
        offload_cpu_threshold: int = 22000,
        evict_gpu_threshold: int = 6000,
        max_large_cached_calls: int = 4,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        ft_core = _load_flashtrace_core()
        self._ft_core = ft_core
        self.IFRParameters = ft_core.IFRParameters

        self.model_path = model_path
        self.chunk_tokens = chunk_tokens
        self.q_chunk_size = q_chunk_size
        self.use_stop_mask = use_stop_mask
        self.offload_cpu_threshold = offload_cpu_threshold
        self.evict_gpu_threshold = evict_gpu_threshold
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
        assert self.sha256_before.startswith(EXPECTED_OPROJ_PREFIX), (
            f"Unexpected Qwen3-8B o_proj SHA-256: {self.sha256_before} (expected prefix {EXPECTED_OPROJ_PREFIX})"
        )

        self.native_max_pos = int(getattr(self.model.config, "max_position_embeddings", 40960))
        self.metadata = ft_core.extract_model_metadata(self.model)
        self.model_dtype = next(self.model.parameters()).dtype
        self.weight_pack = ft_core.build_weight_pack(self.metadata, self.model_dtype)

        # CRITICAL Qwen3-8B QK-Norm attachment + scaling metadata
        n_qnorm = 0
        n_knorm = 0
        for li, layer in enumerate(self.metadata.layers):
            attn = layer.self_attn
            qn = getattr(attn, "q_norm", None)
            kn = getattr(attn, "k_norm", None)
            if qn is not None:
                self.weight_pack[li]["q_norm"] = qn
                n_qnorm += 1
            if kn is not None:
                self.weight_pack[li]["k_norm"] = kn
                n_knorm += 1
            self.weight_pack[li]["scaling"] = float(getattr(attn, "scaling", 1.0 / math.sqrt(self.metadata.head_dim)))

        self.has_qk_norm = (n_qnorm == self.metadata.n_layers and n_knorm == self.metadata.n_layers)
        assert self.has_qk_norm, (
            f"Expected Qwen3 QK-Norm on all {self.metadata.n_layers} layers, found q_norm={n_qnorm}, k_norm={n_knorm}"
        )

        # Precompute O_blocks [H, D, K] once per layer (constant across all IFR calls)
        self.o_blocks_list = [
            wp["o_w"].view(self.metadata.d_model, self.metadata.n_heads_q, self.metadata.head_dim).permute(1, 2, 0).contiguous()
            for wp in self.weight_pack
        ]

        self.native_rotary_emb = self.model.model.rotary_emb
        # Match MemoryFlow Qwen3-8B exact YaRN config: factor=4.0, max_pos=131072, orig_max_pos=32768
        self.yarn_rotary_emb = make_yarn_rotary_emb(self.model, factor=4.0, max_pos=131072, orig_max_pos=32768)
        self.load_seconds = time.perf_counter() - t0
        self.arch_summary = {
            "model_type": self.model.config.model_type,
            "n_layers": self.metadata.n_layers,
            "d_model": self.metadata.d_model,
            "n_heads_q": self.metadata.n_heads_q,
            "n_kv_heads": self.metadata.n_kv_heads,
            "group_size": self.metadata.group_size,
            "head_dim": self.metadata.head_dim,
            "native_max_pos": self.native_max_pos,
            "rope_theta": getattr(self.model.config, "rope_theta", None),
            "qk_norm_layers": n_qnorm,
            "q_bias": any("q_bias" in wp for wp in self.weight_pack),
            "k_bias": any("k_bias" in wp for wp in self.weight_pack),
        }
        self.reset_stats()

    def reset_stats(self) -> None:
        self.forward_passes = 0
        self.ifr_sink_calls = 0
        self.total_tokens_processed = 0
        self.yarn_calls = 0
        self.max_seq_len_seen = 0
        self.oom_fallbacks = 0
        self.nan_or_inf_detected = 0
        self.verified_max_abs_diff: Optional[float] = None
        self.verified_attn_max_abs_diff: Optional[float] = None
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
        offload_cpu = seq_len > self.offload_cpu_threshold
        if not offload_cpu:
            for old_st in self._call_state_cache.values():
                if not old_st["offload_cpu"] and old_st["seq_len"] > self.evict_gpu_threshold:
                    old_st["pre_attn_resid"] = [t.cpu() if t is not None else None for t in old_st["pre_attn_resid"]]
                    old_st["mid_resid"] = [t.cpu() if t is not None else None for t in old_st["mid_resid"]]
                    old_st["offload_cpu"] = True
        else:
            # Also offload any GPU-resident states before a huge >22K forward pass
            for old_st in self._call_state_cache.values():
                if not old_st["offload_cpu"]:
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
                q_bias = wp.get("q_bias")
                k_bias = wp.get("k_bias")
                q_norm = wp.get("q_norm")
                k_norm = wp.get("k_norm")
                scale = wp["scaling"]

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

                Q_sink = Q_sink.view(P_eff, n_heads_q, head_dim)
                K_all = K_all.view(J_max, n_kv_heads, head_dim)
                # CRITICAL Qwen3-8B: apply per-head QK-Norm BEFORE transpose & RoPE!
                if q_norm is not None:
                    Q_sink = q_norm(Q_sink)
                if k_norm is not None:
                    K_all = k_norm(K_all)
                Q_sink = Q_sink.transpose(0, 1).unsqueeze(0)  # [1, H, P_eff, D]
                K_all = K_all.transpose(0, 1).unsqueeze(0)    # [1, KVH, J_max, D]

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
                s_prev = linearize_rmsnorm_exact(in_ln_mod, x_prev.unsqueeze(0)).squeeze(0)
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

        if not torch.isfinite(token_total_cpu).all():
            self.nan_or_inf_detected += int((~torch.isfinite(token_total_cpu)).sum().item())
        return torch.nan_to_num(token_total_cpu, nan=0.0, posinf=0.0, neginf=0.0)

    def _verify_against_eager_qwen3(
        self,
        state: Dict[str, Any],
        sink_start: int,
        sink_end: int,
        sink_weights: Optional[Any],
        fast_token_total: torch.Tensor,
    ) -> None:
        """Verify QK-Norm attention & IFR exactness against HuggingFace eager Qwen3ForCausalLM + official IFR."""
        T = state["seq_len"]
        attach_hooks = self._ft_core.attach_hooks
        compute_ifr_sentence_aggregate = self._ft_core.compute_ifr_sentence_aggregate

        old_attn_impl = self.model.config._attn_implementation
        self.model.config._attn_implementation = "eager"
        cache_full, handles = attach_hooks(self.metadata.layers, self.model_dtype)
        inp = torch.tensor([state["built"]["input_ids"]], dtype=torch.long, device="cuda")
        try:
            with torch.inference_mode():
                out = self.model(input_ids=inp, use_cache=False, output_attentions=True)
                eager_attns = out.attentions
        finally:
            self.model.config._attn_implementation = old_attn_impl
            for h in handles:
                h.remove()
            del inp

        # Also directly compare layer-0 & layer-18 recomputed QK-norm attention vs eager_attns!
        max_attn_diff = 0.0
        with torch.inference_mode():
            pos_ids = torch.arange(T, device="cuda").unsqueeze(0)
            j_abs = torch.arange(0, T, device="cuda").view(1, 1, T)
            i_abs = torch.arange(0, T, device="cuda").view(1, T, 1)
            for li in (0, self.metadata.n_layers // 2, self.metadata.n_layers - 1):
                wp = self.weight_pack[li]
                x_prev = cache_full["pre_attn_resid"][li][0].to("cuda")
                x_norm = wp["in_ln"](x_prev.unsqueeze(0)).squeeze(0).to(self.model_dtype)
                q = torch.matmul(x_norm, wp["q_w"].T).view(T, self.metadata.n_heads_q, self.metadata.head_dim)
                k = torch.matmul(x_norm, wp["k_w"].T).view(T, self.metadata.n_kv_heads, self.metadata.head_dim)
                q = wp["q_norm"](q).transpose(0, 1).unsqueeze(0)
                k = wp["k_norm"](k).transpose(0, 1).unsqueeze(0)
                cos, sin = self.native_rotary_emb(k, pos_ids)
                q = _apply_rope_single(q, cos, sin)[0]
                k = _apply_rope_single(k, cos, sin).repeat_interleave(self.metadata.group_size, dim=1)[0]
                sc = torch.matmul(q, k.transpose(-2, -1)) * wp["scaling"]
                sc = sc.masked_fill(j_abs > i_abs, float("-inf"))
                pr = torch.softmax(sc, dim=-1, dtype=torch.float32)
                ea = eager_attns[li][0].float().to("cuda")
                d = float((pr - ea).abs().max().item())
                max_attn_diff = max(max_attn_diff, d)
                del x_prev, x_norm, q, k, sc, pr, ea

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
            attentions=eager_attns,
            weight_pack=self.weight_pack,
            params=params,
            sink_weights=torch.as_tensor(sink_weights, dtype=self.model_dtype) if sink_weights is not None else None,
            rotary_emb=self.native_rotary_emb,
        )
        ifr_diff = float((ref.token_importance_total.float() - fast_token_total).abs().max().item())
        self.verified_max_abs_diff = ifr_diff
        self.verified_attn_max_abs_diff = max_attn_diff
        print(
            f"[FlashTrace Qwen3 Verify] T={T} | attn_max_abs_diff_vs_HF_eager={max_attn_diff:.3e} | "
            f"ifr_max_abs_diff_vs_official={ifr_diff:.3e} | sum={float(fast_token_total.sum()):.4f}",
            flush=True,
        )
        del eager_attns, cache_full, ref
        torch.cuda.empty_cache()
        assert max_attn_diff < 2e-2, f"Qwen3 QK-Norm attention mismatch vs HF eager: {max_attn_diff}"
        assert ifr_diff < 1e-2, f"Official FlashTrace IFR mismatch on Qwen3: {ifr_diff}"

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
            print(f"[FlashTrace Qwen3 WARN OOM] T={T}, retrying with chunk_tokens=128 q_chunk_size=16", flush=True)
            token_total_cpu = self._compute_ifr_sink_exact_impl(
                state, sink_start, sink_end, sink_weights=sink_weights, chunk_tokens=128, q_chunk_size=16
            )

        self.ifr_sink_calls += 1

        if verify_official and T <= 2500 and not state["use_yarn"]:
            self._verify_against_eager_qwen3(state, sink_start, sink_end, sink_weights, token_total_cpu)

        return token_total_cpu

    def run_startup_qknorm_verification(self) -> Dict[str, float]:
        """Fast (<1s) exactness check of QK-Norm attention & IFR vs HF eager Qwen3ForCausalLM on a 128-tok sequence."""
        sample_text = (
            "You are a helpful research assistant.\n[tool] Revenue in FY2024 reached $42.7M with 18.5% margin. "
            "[tool] Headcount grew to 312 engineers across Zurich and Tokyo.\n"
            "Based on the reports, FY2024 revenue was $42.7M with 312 engineers."
        )
        ids = self.tokenizer(sample_text, add_special_tokens=False)["input_ids"]
        T = len(ids)
        sink_start = max(1, T - 14)
        sink_end = T - 1
        n_layers = self.metadata.n_layers
        pre_attn_resid: List[Optional[torch.Tensor]] = [None] * n_layers
        mid_resid: List[Optional[torch.Tensor]] = [None] * n_layers
        handles = []
        for li, layer in enumerate(self.metadata.layers):
            handles.append(layer.register_forward_pre_hook(lambda _m, a, idx=li: pre_attn_resid.__setitem__(idx, a[0].detach())))
            handles.append(layer.post_attention_layernorm.register_forward_pre_hook(lambda _m, a, idx=li: mid_resid.__setitem__(idx, a[0].detach())))
        inp = torch.tensor([ids], dtype=torch.long, device="cuda")
        try:
            with torch.inference_mode():
                hs = self.model.model.embed_tokens(inp)
                pos_ids = torch.arange(T, device="cuda").unsqueeze(0)
                pe = self.native_rotary_emb(hs, pos_ids)
                for layer in self.metadata.layers:
                    out = layer(hs, attention_mask=None, position_ids=pos_ids, position_embeddings=pe, use_cache=False)
                    hs = out[0] if isinstance(out, tuple) else out
                del hs, pos_ids, pe
        finally:
            for h in handles:
                h.remove()
            del inp
        state = {
            "built": {"input_ids": ids},
            "seq_len": T,
            "use_yarn": False,
            "pre_attn_resid": pre_attn_resid,
            "mid_resid": mid_resid,
            "offload_cpu": False,
        }
        sw = torch.ones((sink_end - sink_start + 1,), dtype=torch.float32)
        fast_tok = self._compute_ifr_sink_exact_impl(
            state, sink_start, sink_end, sink_weights=sw, chunk_tokens=128, q_chunk_size=32
        )
        self._verify_against_eager_qwen3(state, sink_start, sink_end, sw, fast_tok)
        res = {
            "T": T,
            "attn_max_abs_diff_vs_hf_eager": float(self.verified_attn_max_abs_diff or 0.0),
            "ifr_max_abs_diff_vs_official": float(self.verified_max_abs_diff or 0.0),
        }
        self.startup_verification = res
        torch.cuda.reset_peak_memory_stats()
        return res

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


def score_moduled_breakdowns(gold_path: Path, pred_path: Path) -> Dict[str, Any]:
    import score_module_a  # type: ignore

    gold = score_module_a.load_json(gold_path)
    pred = score_module_a.load_json(pred_path)
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for traj in gold.get("trajectories", []):
        key = traj.get("sub_dataset") or traj.get("source_domain") or "unknown"
        if "report" in key.lower():
            bucket = "ReportGen"
        elif "search" in key.lower():
            bucket = "Search"
        else:
            bucket = key
        by_task.setdefault(bucket, []).append(traj)
    out = {}
    for k, trajs in sorted(by_task.items()):
        rep = score_module_a.evaluate({"trajectories": trajs}, pred)
        out[k] = {
            "counts": rep["counts"],
            "final": rep["final_metrics"]["overall_supported"],
            "intermediate": rep["intermediate_metrics"]["overall"],
            "unsupported": rep["unsupported_metrics"],
        }
    return out


def score_modulec_breakdowns(gold_path: Path, pred_path: Path) -> Dict[str, Any]:
    import score_module_a  # type: ignore

    gold = score_module_a.load_json(gold_path)
    pred = score_module_a.load_json(pred_path)
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for traj in gold.get("trajectories", []):
        dom = traj.get("source_domain") or traj.get("sub_dataset") or "unknown"
        by_dom.setdefault(dom, []).append(traj)
    out = {}
    for k, trajs in sorted(by_dom.items()):
        rep = score_module_a.evaluate({"trajectories": trajs}, pred)
        out[k] = {
            "counts": rep["counts"],
            "final": rep["final_metrics"]["overall_supported"],
            "intermediate": rep["intermediate_metrics"]["overall"],
            "unsupported": rep["unsupported_metrics"],
        }
    return out


def run_one_dataset(
    scorer: FlashTraceQwen3Scorer,
    ds_tag: str,
    gold_path: Path,
    *,
    verify_once: bool = False,
    max_trajs: Optional[int] = None,
) -> Dict[str, Any]:
    data = load_dataset(gold_path)
    scorer.reset_stats()
    t0 = time.perf_counter()

    flat_top5, flat_top10 = [], []
    rec_top5, rec_top10 = [], []
    forest_nat, forest_top5, forest_top10 = [], [], []
    verified_done = not verify_once

    trajs = data.get("trajectories", [])
    if max_trajs is not None:
        trajs = trajs[:max_trajs]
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

            # 3) FlashTrace + M2 Decoupled Cross-Call Forest (exact canonical Wave 2A protocol)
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

        if ti % 5 == 0 or ti == len(trajs) or max_trajs is not None:
            print(
                f"[FlashTrace-Q3 {ds_tag}] {ti}/{len(trajs)} trajs | fwds={scorer.forward_passes} "
                f"ifr={scorer.ifr_sink_calls} yarn={scorer.yarn_calls} max_seq={scorer.max_seq_len_seen} "
                f"oom_fb={scorer.oom_fallbacks} nans={scorer.nan_or_inf_detected} "
                f"elapsed={time.perf_counter()-t0:.1f}s "
                f"peak_vram={torch.cuda.max_memory_allocated()/1024**3:.2f} GiB",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    n_targets = len(flat_top5)

    base_meta = {
        "method_family": "flashtrace_qwen3",
        "version": "wbopan/flashtrace v0.1.1 (ICML 2026 Oral, exact sparse-sink IFR + Qwen3 QK-Norm)",
        "backbone": MODEL_PATH,
        "arch": scorer.arch_summary,
        "dataset": ds_tag,
        "n_targets": n_targets,
        "forward_passes": scorer.forward_passes,
        "ifr_sink_calls": scorer.ifr_sink_calls,
        "total_tokens_processed": scorer.total_tokens_processed,
        "yarn_calls": scorer.yarn_calls,
        "max_seq_len_seen": scorer.max_seq_len_seen,
        "oom_fallbacks": scorer.oom_fallbacks,
        "nan_or_inf_detected": scorer.nan_or_inf_detected,
        "runtime_seconds": round(elapsed, 3),
        "runtime_flat_plus_recursive_seconds": round(t_flat_rec, 3),
        "runtime_forest_extra_seconds": round(t_forest, 3),
        "per_target_seconds": round(elapsed / max(n_targets, 1), 4),
        "peak_vram_gib": round(peak_vram, 3),
        "verified_max_abs_diff_vs_official": scorer.verified_max_abs_diff if scorer.verified_max_abs_diff is not None else getattr(scorer, "startup_verification", {}).get("ifr_max_abs_diff_vs_official"),
        "verified_attn_max_abs_diff_vs_hf_eager": scorer.verified_attn_max_abs_diff if scorer.verified_attn_max_abs_diff is not None else getattr(scorer, "startup_verification", {}).get("attn_max_abs_diff_vs_hf_eager"),
    }

    if max_trajs is not None:
        # Smoke test mode: report top-5 non-degeneracy and return without overwriting full files
        sample_scores = [x["score"] for x in flat_top5[0]["final_predicted_sources"]] if flat_top5 else []
        print(f"[SMOKE] target0 flat_top5={flat_top5[0]['final_predicted_sources'] if flat_top5 else []}", flush=True)
        print(f"[SMOKE] target0 forest_nat={forest_nat[0]['final_predicted_sources'] if forest_nat else []}", flush=True)
        assert scorer.nan_or_inf_detected == 0, f"Detected NaN/Inf: {scorer.nan_or_inf_detected}"
        assert len(sample_scores) > 0 and max(sample_scores) > 0.0, f"Degenerate scores: {sample_scores}"
        return {"meta": base_meta, "smoke_ok": True}

    summary: Dict[str, Any] = {"meta": base_meta, "reports": {}, "breakdowns": {}}
    outputs = [
        ("flat_top5", flat_top5),
        ("flat_top10", flat_top10),
        ("recursive_top5", rec_top5),
        ("recursive_top10", rec_top10),
        ("forest_nat", forest_nat),
        ("forest_top5", forest_top5),
        ("forest_top10", forest_top10),
    ]
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    SCORES_DIR.mkdir(parents=True, exist_ok=True)

    for tag, preds in outputs:
        p_out = PRED_DIR / f"flashtrace_qwen3_{ds_tag}_{tag}.json"
        e_out = SCORES_DIR / f"flashtrace_qwen3_{ds_tag}_{tag}_eval.json"
        p_out.write_text(
            json.dumps({"meta": dict(base_meta, variant=tag), "predictions": preds}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        rep = run_scorer(gold_path, p_out, e_out)
        print(format_brief_line(f"FlashTrace-Q3 {ds_tag} {tag}", rep), flush=True)
        summary["reports"][tag] = {
            "counts": rep["counts"],
            "final": rep["final_metrics"]["overall_supported"],
            "buckets": rep["final_metrics"]["by_source_bucket"],
            "intermediate": rep["intermediate_metrics"]["overall"],
            "unsupported": rep["unsupported_metrics"],
        }
        if ds_tag == "genmem100":
            blind_gold = DATA_DIR / "genmem_blind_gold_v1.json"
            e_blind = SCORES_DIR / f"flashtrace_qwen3_genmem_blind_{tag}_eval.json"
            rep_b = run_scorer(blind_gold, p_out, e_blind)
            print(format_brief_line(f"FlashTrace-Q3 genmem_blind {tag}", rep_b), flush=True)
            summary["reports"][f"blind_{tag}"] = {
                "counts": rep_b["counts"],
                "final": rep_b["final_metrics"]["overall_supported"],
                "buckets": rep_b["final_metrics"]["by_source_bucket"],
                "intermediate": rep_b["intermediate_metrics"]["overall"],
                "unsupported": rep_b["unsupported_metrics"],
            }
        if ds_tag == "moduleb150":
            sub_rep = score_module_b_subdomains(gold_path, p_out)
            (SCORES_DIR / f"flashtrace_qwen3_moduleb150_{tag}_subdomains.json").write_text(
                json.dumps(sub_rep, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            summary["breakdowns"][tag] = sub_rep
        if ds_tag == "modulec120":
            bd = score_modulec_breakdowns(gold_path, p_out)
            (SCORES_DIR / f"flashtrace_qwen3_modulec120_{tag}_breakdowns.json").write_text(
                json.dumps(bd, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            summary["breakdowns"][tag] = bd
        if ds_tag == "moduled100":
            bd = score_moduled_breakdowns(gold_path, p_out)
            (SCORES_DIR / f"flashtrace_qwen3_moduled100_{tag}_breakdowns.json").write_text(
                json.dumps(bd, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            summary["breakdowns"][tag] = bd

    scorer._call_state_cache.clear()
    scorer._unit_local_cache.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def aggregate_650_scoreboard(o_proj_sha: str, arch_summary: Dict[str, Any]) -> Dict[str, Any]:
    """Aggregate all 6 completed dataset summaries into panelb_flashtrace_q3_650_scoreboard.json."""
    per_ds: Dict[str, Any] = {}
    for ds_tag, _ in DATASET_ORDER:
        sp = SCORES_DIR / f"flashtrace_qwen3_{ds_tag}_summary.json"
        if not sp.exists():
            raise FileNotFoundError(f"Missing dataset summary: {sp}")
        per_ds[ds_tag] = json.loads(sp.read_text(encoding="utf-8"))

    variants = ["flat_top5", "flat_top10", "recursive_top5", "recursive_top10", "forest_nat", "forest_top5", "forest_top10"]
    total_runtime = sum(per_ds[d]["result"]["meta"]["runtime_seconds"] for d, _ in DATASET_ORDER)
    peak_vram = max(per_ds[d]["result"]["meta"]["peak_vram_gib"] for d, _ in DATASET_ORDER)
    total_oom = sum(per_ds[d]["result"]["meta"]["oom_fallbacks"] for d, _ in DATASET_ORDER)
    total_nans = sum(per_ds[d]["result"]["meta"].get("nan_or_inf_detected", 0) for d, _ in DATASET_ORDER)
    total_targets = sum(per_ds[d]["result"]["meta"]["n_targets"] for d, _ in DATASET_ORDER)
    total_yarn = sum(per_ds[d]["result"]["meta"]["yarn_calls"] for d, _ in DATASET_ORDER)
    max_seq = max(per_ds[d]["result"]["meta"]["max_seq_len_seen"] for d, _ in DATASET_ORDER)

    variant_rows: Dict[str, Any] = {}
    for var in variants:
        ds_metrics_blind = {
            "genmem_blind": per_ds["genmem100"]["result"]["reports"][f"blind_{var}"],
            "dr2_100": per_ds["dr2_100"]["result"]["reports"][var],
            "widesearch80": per_ds["widesearch80"]["result"]["reports"][var],
            "moduleb150": per_ds["moduleb150"]["result"]["reports"][var],
            "modulec120": per_ds["modulec120"]["result"]["reports"][var],
            "moduled100": per_ds["moduled100"]["result"]["reports"][var],
        }
        ds_metrics_full = dict(ds_metrics_blind)
        ds_metrics_full["genmem100"] = per_ds["genmem100"]["result"]["reports"][var]

        def _macro(subset_keys: List[str], src_map: Dict[str, Any]) -> Dict[str, Any]:
            ps = [src_map[k]["final"]["macro_precision"] for k in subset_keys]
            rs = [src_map[k]["final"]["macro_recall"] for k in subset_keys]
            f1s = [src_map[k]["final"]["macro_f1"] for k in subset_keys]
            c5s = [src_map[k]["final"]["complete_at_k"]["@5"] for k in subset_keys]
            c10s = [src_map[k]["final"]["complete_at_k"]["@10"] for k in subset_keys]
            avgs = [src_map[k]["final"]["avg_pred_sources"] for k in subset_keys]
            hop_f1s = [
                src_map[k]["intermediate"]["micro_edge_f1"]
                for k in subset_keys
                if src_map[k]["intermediate"].get("target_count", 0) > 0
            ]
            path_cs = [
                src_map[k]["intermediate"]["path_completeness"]
                for k in subset_keys
                if src_map[k]["intermediate"].get("target_count", 0) > 0
            ]
            return {
                "macro_precision": round(float(np.mean(ps)), 6),
                "macro_recall": round(float(np.mean(rs)), 6),
                "macro_f1": round(float(np.mean(f1s)), 6),
                "complete_at_5": round(float(np.mean(c5s)), 6),
                "complete_at_10": round(float(np.mean(c10s)), 6),
                "avg_pred_sources": round(float(np.mean(avgs)), 4),
                "hop_f1": round(float(np.mean(hop_f1s)), 6) if hop_f1s else None,
                "path_completeness": round(float(np.mean(path_cs)), 6) if path_cs else None,
            }

        blind_keys = ["genmem_blind", "dr2_100", "widesearch80", "moduleb150", "modulec120", "moduled100"]
        full_keys = ["genmem100", "dr2_100", "widesearch80", "moduleb150", "modulec120", "moduled100"]
        variant_rows[var] = {
            "per_subset": {
                k: {
                    "macro_precision": round(v["final"]["macro_precision"], 6),
                    "macro_recall": round(v["final"]["macro_recall"], 6),
                    "macro_f1": round(v["final"]["macro_f1"], 6),
                    "complete_at_5": round(v["final"]["complete_at_k"]["@5"], 6),
                    "complete_at_10": round(v["final"]["complete_at_k"]["@10"], 6),
                    "avg_pred_sources": round(v["final"]["avg_pred_sources"], 4),
                    "hop_f1": round(v["intermediate"]["micro_edge_f1"], 6) if v["intermediate"].get("target_count", 0) > 0 else None,
                    "path_completeness": round(v["intermediate"]["path_completeness"], 6) if v["intermediate"].get("target_count", 0) > 0 else None,
                    "buckets_c10": {
                        bk: round(v["buckets"][bk].get("complete_at_k", {}).get("@10", 0.0), 6)
                        for bk in ("1_source", "2_source", "3plus_source")
                        if bk in v["buckets"]
                    },
                }
                for k, v in ds_metrics_full.items()
            },
            "macro6_blind": _macro(blind_keys, ds_metrics_blind),
            "macro6_full": _macro(full_keys, ds_metrics_full),
        }

    scoreboard = {
        "panel": "Panel B — FlashTrace (ICML'26 Oral) on Qwen3-8B",
        "model_path": MODEL_PATH,
        "o_proj_sha256_verified": o_proj_sha,
        "arch": arch_summary,
        "benchmark_total_targets": total_targets,
        "runtime_650_s": round(total_runtime, 3),
        "peak_vram_650_gib": round(peak_vram, 3),
        "total_oom_fallbacks": total_oom,
        "total_nan_or_inf": total_nans,
        "total_yarn_calls": total_yarn,
        "max_seq_len_seen": max_seq,
        "per_dataset_runtime_and_vram": {
            d: {
                "n_targets": per_ds[d]["result"]["meta"]["n_targets"],
                "runtime_seconds": per_ds[d]["result"]["meta"]["runtime_seconds"],
                "peak_vram_gib": per_ds[d]["result"]["meta"]["peak_vram_gib"],
                "oom_fallbacks": per_ds[d]["result"]["meta"]["oom_fallbacks"],
                "yarn_calls": per_ds[d]["result"]["meta"]["yarn_calls"],
                "max_seq_len_seen": per_ds[d]["result"]["meta"]["max_seq_len_seen"],
                "verified_max_abs_diff_vs_official": per_ds[d]["result"]["meta"].get("verified_max_abs_diff_vs_official"),
                "verified_attn_max_abs_diff_vs_hf_eager": per_ds[d]["result"]["meta"].get("verified_attn_max_abs_diff_vs_hf_eager"),
            }
            for d, _ in DATASET_ORDER
        },
        "variants": variant_rows,
        "moduled_breakdowns": {
            var: per_ds["moduled100"]["result"]["breakdowns"].get(var, {})
            for var in ("flat_top5", "recursive_top5", "forest_nat")
        },
        "modulec_breakdowns": {
            var: per_ds["modulec120"]["result"]["breakdowns"].get(var, {})
            for var in ("flat_top5", "recursive_top5", "forest_nat")
        },
        "moduleb_subdomains": {
            var: per_ds["moduleb150"]["result"]["breakdowns"].get(var, {})
            for var in ("flat_top5", "recursive_top5", "forest_nat")
        },
    }
    out_path = SCORES_DIR / "panelb_flashtrace_q3_650_scoreboard.json"
    out_path.write_text(json.dumps(scoreboard, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[PANEL B SCOREBOARD SAVED] {out_path}", flush=True)
    for var in ("flat_top5", "flat_top10", "recursive_top5", "recursive_top10", "forest_nat"):
        m6 = variant_rows[var]["macro6_blind"]
        hop_s = f"{m6['hop_f1']*100:.2f}%" if m6["hop_f1"] is not None else "—"
        print(
            f"  FlashTrace-Q3 {var:15s} | 6-DS Blind F1={m6['macro_f1']*100:.2f}% | "
            f"C@10={m6['complete_at_10']*100:.2f}% | HopF1={hop_s}",
            flush=True,
        )
    return scoreboard


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=5)
    p.add_argument("--datasets", nargs="+", default=[d for d, _ in DATASET_ORDER])
    p.add_argument("--smoke", action="store_true", help="Run 1-trajectory smoke test + eager HF verification only")
    p.add_argument("--force", action="store_true", help="Re-run datasets even if checkpoint summary exists")
    p.add_argument("--aggregate-only", action="store_true", help="Only aggregate completed dataset summaries")
    args = p.parse_args()

    if args.aggregate_only:
        sample = json.loads((SCORES_DIR / "flashtrace_qwen3_genmem100_summary.json").read_text(encoding="utf-8"))
        aggregate_650_scoreboard(sample["o_proj_sha256_verified"], sample["result"]["meta"]["arch"])
        return

    # Strictly verify GPU safety BEFORE allocating anything on GPU
    check_gpu_safe_for_panelb(args.gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    scorer = FlashTraceQwen3Scorer(MODEL_PATH)
    print(
        f"[FlashTrace-Q3] Loaded Qwen3-8B in {scorer.load_seconds:.2f}s | "
        f"sha256={scorer.sha256_before[:16]}... | arch={json.dumps(scorer.arch_summary)}",
        flush=True,
    )
    sv = scorer.run_startup_qknorm_verification()
    print(f"[FlashTrace-Q3] Startup QK-Norm + Official IFR Verification PASSED: {json.dumps(sv)}", flush=True)

    if args.smoke:
        print("\n=== SMOKE TEST: 1 trajectory of genmem100 + HF Eager Qwen3 Verification ===", flush=True)
        res = run_one_dataset(scorer, "genmem100", DATASET_MAP["genmem100"], verify_once=True, max_trajs=1)
        sha_after = compute_oproj_sha256(scorer.model)
        assert sha_after == scorer.sha256_before, "CRITICAL: o_proj weights changed during smoke test!"
        print(f"[SMOKE PASSED] o_proj SHA-256 unchanged: {sha_after[:16]}... | meta={json.dumps(res['meta'])}", flush=True)
        del scorer
        gc.collect()
        torch.cuda.empty_cache()
        return

    verified_any = False
    for ds_tag in args.datasets:
        gold_path = DATASET_MAP[ds_tag]
        out_sum = SCORES_DIR / f"flashtrace_qwen3_{ds_tag}_summary.json"
        if out_sum.exists() and not args.force:
            print(f"[SKIP] {ds_tag} already completed: {out_sum}", flush=True)
            continue

        print(f"\n=== Running FlashTrace (Qwen3-8B) on {ds_tag} ({gold_path}) ===", flush=True)
        t_ds = time.perf_counter()
        res = run_one_dataset(scorer, ds_tag, gold_path, verify_once=(not verified_any))
        if res["meta"].get("verified_max_abs_diff_vs_official") is not None:
            verified_any = True

        sha_after = compute_oproj_sha256(scorer.model)
        assert sha_after == scorer.sha256_before, f"CRITICAL: o_proj weights changed on {ds_tag}!"
        print(f"[FlashTrace-Q3] {ds_tag} o_proj SHA-256 verified unchanged: {sha_after[:16]}...", flush=True)

        out_sum.write_text(
            json.dumps(
                {
                    "stage": "flashtrace_qwen3",
                    "dataset": ds_tag,
                    "o_proj_sha256_verified": sha_after,
                    "elapsed_seconds": round(time.perf_counter() - t_ds, 3),
                    "result": res,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[CHECKPOINT SAVED] {out_sum}", flush=True)

    # Aggregate full 650-target scoreboard if all 6 datasets exist
    if all((SCORES_DIR / f"flashtrace_qwen3_{d}_summary.json").exists() for d, _ in DATASET_ORDER):
        sha_final = compute_oproj_sha256(scorer.model)
        assert sha_final == scorer.sha256_before
        aggregate_650_scoreboard(sha_final, scorer.arch_summary)

    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    print("[FlashTrace Qwen3-8B Panel B DONE]", flush=True)


if __name__ == "__main__":
    main()
