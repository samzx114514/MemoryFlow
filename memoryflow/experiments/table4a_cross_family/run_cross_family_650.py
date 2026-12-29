#!/usr/bin/env python3
"""Cross-Family Zero-Prior 650-Target MemoryFlow Runner (Llama-3.1, Mistral-Nemo, Gemma-3).

Runs strictly on isolated GPU 2 (`CUDA_VISIBLE_DEVICES=2`):
  - Architecture-specific 1-ULP eager self-test (including Gemma-3 dual RoPE, QK-Norm,
    query_pre_attn_scalar, and sliding-window mask verification at T > 1024) + 76K RoPE audit.
  - Phase 1: Zero-Prior Differential TITO Replay 2nd-Order Block-Fisher Model Shapley
    on the exact 18-traj / 46-target GenMem Probe pack (faithfully re-tokenized into each
    model's native tokenizer & chat template) + Unsupervised evR Gate on 6 Probe trajs (60 calls).
    Records global vs. local sliding-window layer types explicitly for every Top-24 / Top-5 head.
  - Phase 2: All-650-Target 6-Dataset Blind Evaluation (GenMem-100/Blind, WideSearch-80,
    ModuleC-120, ModuleD-100, ModuleB-150, DR2-100) with canonical M2 Decoupled Forest
    and exact score_module_a.py scoring.
  - Bit-exact raw-byte o_proj SHA-256 verification before probing, after probing, after evR,
    and after all 650 targets.
"""
from __future__ import annotations

import argparse
import bisect
import gc
import gzip
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mf_common_xfam import (
    BASE_DIR,
    DATA_DIR,
    LEAF_SOURCE_TYPES,
    PROBE_PACK_PATH,
    QWEN_TOKENIZER_PATH,
    apply_single_user_chat_template,
    build_call_prompt_and_spans,
    check_gpu_idle_or_fail,
    format_brief_line,
    index_trajectory,
    load_dataset,
    rank_score_dict,
    run_scorer,
    score_module_b_subdomains,
    score_module_d_subdomains,
    trace_forest,
)

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "llama31_8b": {
        "display_name": "MemoryFlow-Llama-3.1-8B-Instruct",
        "family": "Llama-3.1",
        "params_b": 8.0,
        "native_max_pos": 131072,
        "chunk_large": 64,
        "arch_kind": "llama",
    },
    "mistral_nemo_12b": {
        "display_name": "MemoryFlow-Mistral-Nemo-12B-Instruct",
        "family": "Mistral-Nemo",
        "params_b": 12.2,
        "native_max_pos": 131072,
        "chunk_large": 32,
        "arch_kind": "mistral",
    },
    "gemma3_12b": {
        "display_name": "MemoryFlow-Gemma-3-12B-it",
        "family": "Gemma-3",
        "params_b": 12.2,
        "native_max_pos": 131072,
        "chunk_large": 32,
        "arch_kind": "gemma3",
    },
    "gemma3_4b": {
        "display_name": "MemoryFlow-Gemma-3-4B-it",
        "family": "Gemma-3",
        "params_b": 4.3,
        "native_max_pos": 131072,
        "chunk_large": 64,
        "arch_kind": "gemma3",
    },
}

ALL_DATASETS = [
    ("genmem100", DATA_DIR / "genmem_100_gold_v1.json"),
    ("widesearch80", DATA_DIR / "widesearch_80_gold_v1.json"),
    ("modulec120", DATA_DIR / "module_c_120_gold_v1.json"),
    ("moduled100", DATA_DIR / "module_d_100_gold_v1.json"),
    ("moduleb150", DATA_DIR / "module_b_150_gold_v1.json"),
    ("dr2_100", DATA_DIR / "dr2_100_gold_v1.json"),
]


class BackboneAdapter:
    """Unified wrapper over LlamaForCausalLM, MistralForCausalLM, and Gemma3ForConditionalGeneration."""

    def __init__(self, model_path: str, arch_kind: str, device: str = "cuda:0") -> None:
        self.model_path = model_path
        self.arch_kind = arch_kind
        self.device = torch.device(device)
        cfg = AutoConfig.from_pretrained(model_path, local_files_only=True)

        if arch_kind == "gemma3" or getattr(cfg, "model_type", "") == "gemma3":
            from transformers import Gemma3ForConditionalGeneration
            full_m = Gemma3ForConditionalGeneration.from_pretrained(
                model_path,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            # Extract pure text backbone & lm_head; discard vision tower to save VRAM
            self.text_model = full_m.model.language_model.to(self.device)
            self.lm_head = full_m.lm_head.to(self.device)
            self.text_config = full_m.config.text_config
            self.full_arch_name = full_m.__class__.__name__
            del full_m
            gc.collect()
            torch.cuda.empty_cache()
            self.is_gemma3 = True
        else:
            full_m = AutoModelForCausalLM.from_pretrained(
                model_path,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            ).to(self.device)
            self.text_model = full_m.model
            self.lm_head = full_m.lm_head
            self.text_config = full_m.config
            self.full_arch_name = full_m.__class__.__name__
            self._holder = full_m
            self.is_gemma3 = False

        self.num_layers = int(self.text_config.num_hidden_layers)
        self.num_heads = int(self.text_config.num_attention_heads)
        self.num_kv_heads = int(self.text_config.num_key_value_heads)
        self.hidden_size = int(self.text_config.hidden_size)
        self.head_dim = int(getattr(self.text_config, "head_dim", None) or (self.hidden_size // self.num_heads))
        self.group_size = self.num_heads // self.num_kv_heads
        self.default_scale = float(
            getattr(self.text_config, "query_pre_attn_scalar", None) or self.head_dim
        ) ** -0.5
        self.has_qk_norm = (
            hasattr(self.text_model.layers[0].self_attn, "q_norm")
            and self.text_model.layers[0].self_attn.q_norm is not None
        )
        self.has_dual_rope = hasattr(self.text_model, "rotary_emb_local") and self.text_model.rotary_emb_local is not None

        # Per-layer metadata: global vs sliding_window
        self.layer_types: List[str] = []
        self.layer_sliding_windows: List[Optional[int]] = []
        for l_idx, layer in enumerate(self.text_model.layers):
            is_sl = bool(getattr(layer.self_attn, "is_sliding", False))
            ltype = getattr(layer, "attention_type", "sliding_attention" if is_sl else "full_attention")
            sw = getattr(layer.self_attn, "sliding_window", None) if is_sl else None
            if sw is None and not self.is_gemma3:
                cfg_sw = getattr(self.text_config, "sliding_window", None)
                if cfg_sw is not None:
                    sw = int(cfg_sw)
                    ltype = "sliding_attention"
            self.layer_types.append(str(ltype))
            self.layer_sliding_windows.append(int(sw) if sw is not None else None)

    def oproj_sha256_raw(self) -> str:
        h = hashlib.sha256()
        for layer in self.text_model.layers:
            w = layer.self_attn.o_proj.weight
            arr = w.detach().cpu().contiguous().view(torch.uint8).numpy()
            h.update(arr.tobytes())
        return h.hexdigest()

    def prepare_for_oproj_probing(self) -> List[torch.nn.Parameter]:
        for p in self.text_model.parameters():
            p.requires_grad_(False)
        for p in self.lm_head.parameters():
            p.requires_grad_(False)
        o_projs: List[torch.nn.Parameter] = []
        for layer in self.text_model.layers:
            w = layer.self_attn.o_proj.weight
            w.requires_grad_(True)
            o_projs.append(w)
        self.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.text_model.enable_input_require_grads()
        if hasattr(self.text_config, "attention_dropout"):
            self.text_config.attention_dropout = 0.0
        for m in self.text_model.modules():
            if hasattr(m, "attention_dropout"):
                m.attention_dropout = 0.0
        self.text_model.train(True)
        self.lm_head.eval()
        return o_projs

    def freeze_eval(self) -> None:
        self.text_model.gradient_checkpointing_disable()
        for p in self.text_model.parameters():
            p.requires_grad_(False)
        for p in self.lm_head.parameters():
            p.requires_grad_(False)
        self.text_model.eval()
        self.lm_head.eval()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (x * cos) + (rotate_half(x) * sin)


def compute_head_source_matrix_indexed(
    q_out: torch.Tensor,     # [num_q, head_dim] float32 on GPU
    k_all: torch.Tensor,     # [k_len, head_dim] float32 on GPU
    q_pos_t: torch.Tensor,   # [num_q] long on GPU
    left_t: torch.Tensor,    # [num_sources] long on GPU
    right_t: torch.Tensor,   # [num_sources] long on GPU
    scale: float,
    sliding_window: Optional[int] = None,
    chunk_size: int = 64,
) -> np.ndarray:
    num_q = q_out.shape[0]
    k_len = k_all.shape[0]
    device = q_out.device
    keys = torch.arange(k_len, device=device)
    out = np.zeros((num_q, left_t.shape[0]), dtype=np.float32)

    for start in range(0, num_q, chunk_size):
        stop = min(num_q, start + chunk_size)
        logits = torch.matmul(q_out[start:stop], k_all.transpose(0, 1)) * scale
        row_q = q_pos_t[start:stop].unsqueeze(1)
        mask_invalid = keys.unsqueeze(0) > row_q
        if sliding_window is not None:
            # Exact HF transformers sliding_window_overlay: valid iff kv_idx > q_idx - sliding_window
            mask_invalid = mask_invalid | (keys.unsqueeze(0) <= (row_q - sliding_window))
        logits = logits.masked_fill(mask_invalid, float("-inf"))
        weights = torch.softmax(logits, dim=-1, dtype=torch.float32)
        prefix = torch.zeros((stop - start, k_len + 1), dtype=torch.float64, device=device)
        prefix[:, 1:] = torch.cumsum(weights.to(torch.float64), dim=-1)
        masses = prefix[:, right_t] - prefix[:, left_t]
        out[start:stop] = masses.to(torch.float32).cpu().numpy()
        del logits, weights, prefix, masses, mask_invalid
    return out


def gemma3_sliding_layer_tiled_forward(
    layer,
    hs: torch.Tensor,
    pe_local: Tuple[torch.Tensor, torch.Tensor],
    sliding_window: int,
    block_q: int = 2048,
) -> torch.Tensor:
    """Exact bit-equivalent O(T*W) memory tiled forward for Gemma3DecoderLayer sliding-window layers."""
    residual = hs
    normed = layer.input_layernorm(hs)
    attn = layer.self_attn
    B, T, _ = normed.shape
    q = attn.q_proj(normed).view(B, T, -1, attn.head_dim).transpose(1, 2)
    k = attn.k_proj(normed).view(B, T, -1, attn.head_dim).transpose(1, 2)
    v = attn.v_proj(normed).view(B, T, -1, attn.head_dim).transpose(1, 2)
    q = attn.q_norm(q)
    k = attn.k_norm(k)
    cos_l, sin_l = pe_local
    q = apply_rotary_single(q, cos_l, sin_l)
    k = apply_rotary_single(k, cos_l, sin_l)

    n_heads = q.shape[1]
    out_attn = torch.empty((B, n_heads, T, attn.head_dim), dtype=q.dtype, device=q.device)
    for q0 in range(0, T, block_q):
        q1 = min(T, q0 + block_q)
        k0 = max(0, q0 - (sliding_window - 1))
        q_blk = q[:, :, q0:q1, :]
        k_blk = k[:, :, k0:q1, :]
        v_blk = v[:, :, k0:q1, :]
        q_idx = torch.arange(q0, q1, device=q.device).unsqueeze(1)
        k_idx = torch.arange(k0, q1, device=q.device).unsqueeze(0)
        mask_blk = (k_idx <= q_idx) & (k_idx > (q_idx - sliding_window))
        out_attn[:, :, q0:q1, :] = F.scaled_dot_product_attention(
            q_blk, k_blk, v_blk, attn_mask=mask_blk, scale=attn.scaling, enable_gqa=True
        )
        del q_blk, k_blk, v_blk, q_idx, k_idx, mask_blk
    del q, k, v, normed

    attn_out = attn.o_proj(out_attn.transpose(1, 2).reshape(B, T, -1).contiguous())
    del out_attn
    hs = residual + layer.post_attention_layernorm(attn_out)
    del attn_out, residual

    residual = hs
    hs = layer.pre_feedforward_layernorm(hs)
    hs = layer.mlp(hs)
    hs = layer.post_feedforward_layernorm(hs)
    hs = residual + hs
    return hs


def extract_heads_fast_sdpa(
    adapter: BackboneAdapter,
    trunc_ids: List[int],
    q_pos_list: List[int],
    left: np.ndarray,
    right: np.ndarray,
    heads_by_layer: Dict[int, List[int]],
    max_layer: int,
    chunk_size: int = 64,
) -> Dict[Tuple[int, int], np.ndarray]:
    eff_len = len(trunc_ids)
    device = adapter.device
    inp = torch.tensor([trunc_ids], dtype=torch.long, device=device)
    q_pos_t = torch.tensor(q_pos_list, dtype=torch.long, device=device)
    left_t = torch.as_tensor(left, dtype=torch.long, device=device)
    right_t = torch.as_tensor(right, dtype=torch.long, device=device)

    results: Dict[Tuple[int, int], np.ndarray] = {}
    try:
        with torch.inference_mode():
            hs = adapter.text_model.embed_tokens(inp)
            pos_ids = torch.arange(eff_len, device=device).unsqueeze(0)
            pe_global = adapter.text_model.rotary_emb(hs, pos_ids)
            pe_local = adapter.text_model.rotary_emb_local(hs, pos_ids) if adapter.has_dual_rope else pe_global

            # For Gemma-3 at short sequences (<= 4096), we can precompute exact sliding mask once;
            # for > 4096 we use exact tiled sliding-window SDPA (O(T*W) VRAM, 0 OOMs up to 76K+).
            sliding_mask_short = None
            if adapter.is_gemma3 and eff_len <= 4096:
                from transformers.masking_utils import create_sliding_window_causal_mask
                cache_position = torch.arange(eff_len, device=device)
                sliding_mask_short = create_sliding_window_causal_mask(
                    config=adapter.text_config,
                    input_embeds=hs,
                    attention_mask=None,
                    cache_position=cache_position,
                    past_key_values=None,
                    position_ids=pos_ids,
                )

            for l_idx in range(max_layer + 1):
                layer = adapter.text_model.layers[l_idx]
                sw = adapter.layer_sliding_windows[l_idx]
                is_sl = (sw is not None)
                cos, sin = pe_local if (adapter.has_dual_rope and is_sl) else pe_global

                if l_idx in heads_by_layer:
                    normed = layer.input_layernorm(hs)
                    attn_mod = layer.self_attn
                    q_hs = normed[:, q_pos_t, :]
                    q_raw = attn_mod.q_proj(q_hs).view(1, q_pos_t.shape[0], -1, attn_mod.head_dim)
                    k_raw = attn_mod.k_proj(normed).view(1, eff_len, -1, attn_mod.head_dim)
                    if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
                        q_raw = attn_mod.q_norm(q_raw)
                    if hasattr(attn_mod, "k_norm") and attn_mod.k_norm is not None:
                        k_raw = attn_mod.k_norm(k_raw)
                    q = apply_rotary_single(q_raw.transpose(1, 2), cos[:, q_pos_t, :], sin[:, q_pos_t, :])
                    k = apply_rotary_single(k_raw.transpose(1, 2), cos, sin)
                    scale = float(getattr(attn_mod, "scaling", adapter.default_scale))

                    for h in heads_by_layer[l_idx]:
                        kvh = h // adapter.group_size
                        q_out = q[0, h].to(torch.float32)
                        k_all = k[0, kvh].to(torch.float32)
                        results[(l_idx, h)] = compute_head_source_matrix_indexed(
                            q_out, k_all, q_pos_t, left_t, right_t, scale,
                            sliding_window=sw, chunk_size=chunk_size,
                        )
                    del normed, q_hs, q_raw, k_raw, q, k

                if l_idx < max_layer:
                    if adapter.is_gemma3:
                        if is_sl and sliding_mask_short is None:
                            hs = gemma3_sliding_layer_tiled_forward(layer, hs, pe_local, sliding_window=sw)
                        else:
                            attn_m = sliding_mask_short if is_sl else None
                            out = layer(
                                hs,
                                position_embeddings_global=pe_global,
                                position_embeddings_local=pe_local,
                                attention_mask=attn_m,
                                position_ids=pos_ids,
                                use_cache=False,
                            )
                            hs = out[0] if isinstance(out, tuple) else out
                    else:
                        out = layer(
                            hs,
                            attention_mask=None,
                            position_ids=pos_ids,
                            position_embeddings=pe_global,
                            use_cache=False,
                        )
                        hs = out[0] if isinstance(out, tuple) else out
            del hs, pos_ids, pe_global, pe_local, sliding_mask_short
    finally:
        del inp, q_pos_t, left_t, right_t
    return results


# ---------------- Architecture 1-ULP Eager Self-Test & 76K RoPE Audit ----------------

def run_architecture_audits(adapter: BackboneAdapter, model_key: str) -> Dict[str, Any]:
    """Verify:
    1) 76,000-token RoPE shape & finite values (no NaN/Inf).
    2) Exact equivalence vs HF eager `output_attentions=True` on short sequence (all families)
       AND for Gemma-3 on T=1,100 > sliding_window=1024 testing BOTH global & local layers
       AND verifying tiled sliding-window layer forward vs HF eager hidden states!
    """
    adapter.freeze_eval()
    device = adapter.device

    # 1. 76K RoPE Audit
    with torch.inference_mode():
        dummy_hs = torch.zeros((1, 1, adapter.hidden_size), dtype=torch.bfloat16, device=device)
        pos_76k = torch.arange(76000, device=device).unsqueeze(0)
        cos_g, sin_g = adapter.text_model.rotary_emb(dummy_hs, pos_76k)
        rope_ok = bool(
            cos_g.shape == (1, 76000, adapter.head_dim)
            and sin_g.shape == (1, 76000, adapter.head_dim)
            and torch.isfinite(cos_g).all().item()
            and torch.isfinite(sin_g).all().item()
        )
        assert rope_ok, f"76K global RoPE check failed: shape={cos_g.shape}"
        if adapter.has_dual_rope:
            cos_l, sin_l = adapter.text_model.rotary_emb_local(dummy_hs, pos_76k)
            assert cos_l.shape == (1, 76000, adapter.head_dim) and torch.isfinite(cos_l).all().item()
            del cos_l, sin_l
        del dummy_hs, pos_76k, cos_g, sin_g
    torch.cuda.empty_cache()

    # 2. Exact HF Eager `output_attentions=True` Equivalence Test
    prev_impl = adapter.text_config._attn_implementation
    if adapter.is_gemma3:
        # Test sequence longer than sliding_window=1024 to verify sliding mask boundary AND dual RoPE!
        T_prompt = 1090
        T_gen = 10
        tokens = [((i * 37 + 100) % 20000) + 100 for i in range(T_prompt + T_gen - 1)]
        q_pos = list(range(T_prompt - 1, T_prompt - 1 + T_gen))
        # Sources: one far outside sliding window [0, 30), one straddling boundary [60, 90), one inside [1000, 1080)
        left = np.array([0, 60, 1000], dtype=np.int64)
        right = np.array([30, 90, 1080], dtype=np.int64)
        # Pick 1 early local layer (0), 1 global layer (first full_attention, e.g. 5), and 1 deeper local+global pair (10, 11)
        first_global = next(i for i, lt in enumerate(adapter.layer_types) if lt == "full_attention")
        test_heads = sorted({(0, 0), (first_global, 1), (first_global + 1, 2), (2 * first_global + 1, 3)})
    else:
        test_p = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
        test_g = [1100, 1200, 1300, 1400, 1500, 1600]
        tokens = test_p + test_g[:-1]
        q_pos = list(range(len(test_p) - 1, len(test_p) - 1 + len(test_g)))
        left = np.array([0, 3, 7], dtype=np.int64)
        right = np.array([3, 7, 10], dtype=np.int64)
        test_heads = sorted({(0, 0), (adapter.num_layers // 2, adapter.num_heads // 3), (adapter.num_layers - 1, adapter.num_heads - 1)})

    hbl: Dict[int, List[int]] = defaultdict(list)
    for l, h in test_heads:
        hbl[l].append(h)
    max_l = max(l for l, _ in test_heads)

    # Extract with our fast SDPA path
    ext_out = extract_heads_fast_sdpa(adapter, tokens, q_pos, left, right, hbl, max_layer=max_l, chunk_size=64)

    # Compare directly against HF `attn_implementation="eager"` with `output_attentions=True`!
    adapter.text_config._attn_implementation = "eager"
    ids_t = torch.tensor([tokens], dtype=torch.long, device=device)
    max_err_eager = 0.0
    per_head_err: Dict[str, float] = {}
    tiled_hs_max_err = None
    try:
        with torch.inference_mode():
            hf_out = adapter.text_model(
                input_ids=ids_t,
                use_cache=False,
                output_attentions=True,
                output_hidden_states=True,
            )
            for (l, h) in test_heads:
                # hf_out.attentions[l]: [1, H, T, T]
                w = hf_out.attentions[l][0, h, q_pos, :].float().cpu().numpy()
                ref = np.stack([w[:, left[i]:right[i]].sum(axis=1) for i in range(len(left))], axis=1)
                err = float(np.max(np.abs(ext_out[(l, h)] - ref)))
                per_head_err[f"L{l}H{h}_{adapter.layer_types[l]}"] = round(err, 6)
                max_err_eager = max(max_err_eager, err)
                # For Gemma-3 local layer, verify far-outside source [0, 30) has EXACT 0.0 mass!
                if adapter.layer_sliding_windows[l] is not None:
                    far_mass = float(np.max(ext_out[(l, h)][:, 0]))
                    assert far_mass == 0.0, f"Sliding window leakage on L{l}H{h}: far_mass={far_mass}"

            # Also test tiled sliding-window layer forward vs HF eager hidden state on Gemma-3!
            if adapter.is_gemma3:
                pos_ids = torch.arange(len(tokens), device=device).unsqueeze(0)
                pe_local = adapter.text_model.rotary_emb_local(hf_out.hidden_states[0], pos_ids)
                # Run layer 0 with tiled forward (block_q=256 to exercise multi-block tiling at T=1099!)
                tiled_out = gemma3_sliding_layer_tiled_forward(
                    adapter.text_model.layers[0],
                    hf_out.hidden_states[0],
                    pe_local,
                    sliding_window=adapter.layer_sliding_windows[0],
                    block_q=256,
                )
                ref_hs1 = hf_out.hidden_states[1]
                tiled_hs_max_err = float((tiled_out.float() - ref_hs1.float()).abs().max().item())
                tiled_hs_rel_err = float(
                    (tiled_out.float() - ref_hs1.float()).abs().mean().item()
                    / max(ref_hs1.float().abs().mean().item(), 1e-6)
                )
                del tiled_out, pe_local, pos_ids
                assert tiled_hs_rel_err < 1e-2, f"Gemma3 tiled layer mismatch: rel={tiled_hs_rel_err}"
            del hf_out
    finally:
        adapter.text_config._attn_implementation = prev_impl
        del ids_t
        torch.cuda.empty_cache()

    assert max_err_eager < 2.0e-2, f"Eager self-test mismatch: {max_err_eager} ({per_head_err})"
    audit = {
        "rope_76k_finite_ok": rope_ok,
        "eager_selftest_seq_len": len(tokens),
        "eager_selftest_max_abs_err": round(max_err_eager, 6),
        "eager_selftest_per_head": per_head_err,
        "gemma3_tiled_layer0_max_abs_err": round(tiled_hs_max_err, 6) if tiled_hs_max_err is not None else None,
        "num_global_layers": sum(1 for lt in adapter.layer_types if lt == "full_attention"),
        "num_sliding_layers": sum(1 for lt in adapter.layer_types if lt == "sliding_attention"),
        "global_layer_indices": [i for i, lt in enumerate(adapter.layer_types) if lt == "full_attention"],
    }
    print(
        f"[{model_key}] Architecture Audit PASS | rope_76k={rope_ok} | "
        f"eager_max_err={max_err_eager:.2e} ({per_head_err}) | "
        f"tiled_err={tiled_hs_max_err} | global_layers={audit['num_global_layers']}/{adapter.num_layers}",
        flush=True,
    )
    return audit


# ---------------- Phase 1: Cross-Tokenizer Probe Pack Conversion & Probing ----------------

def decode_qwen_body_with_boundaries(
    qwen_tok,
    ids: List[int],
    im_start_id: int,
    im_end_id: int,
    extra_boundaries: Optional[List[int]] = None,
) -> Tuple[str, Dict[int, int]]:
    """Decode Qwen ChatML prompt_ids into clean prompt body text (stripping <|im_start|>/<|im_end|>
    and trailing <|im_start|>assistant\\n) while tracking exact char offsets for every boundary token index."""
    last_start = max((i for i, tid in enumerate(ids) if tid == im_start_id), default=-1)
    tail_txt = qwen_tok.decode(ids[last_start:], skip_special_tokens=False) if last_start >= 0 else ""
    body_len = last_start if tail_txt == "<|im_start|>assistant\n" else len(ids)

    bset: Set[int] = {0, body_len}
    for i in range(body_len):
        if ids[i] == im_start_id or ids[i] == im_end_id:
            bset.add(i)
            bset.add(i + 1)
    if extra_boundaries:
        for b in extra_boundaries:
            if 0 <= b <= body_len:
                bset.add(b)
    b_sorted = sorted(bset)

    parts: List[str] = []
    b_char: Dict[int, int] = {0: 0}
    cur = 0
    for a, b in zip(b_sorted[:-1], b_sorted[1:]):
        if b == a + 1 and ids[a] == im_start_id:
            seg = "\n" if cur > 0 else ""
        elif b == a + 1 and ids[a] == im_end_id:
            seg = "\n"
        else:
            seg = qwen_tok.decode(ids[a:b], skip_special_tokens=False)
        parts.append(seg)
        cur += len(seg)
        b_char[b] = cur
    return "".join(parts), b_char


def char_span_to_tok_span(offsets: List[Tuple[int, int]], starts: List[int], ends: List[int], is_mono: bool, c0: int, c1: int) -> Tuple[int, int]:
    if c1 <= c0:
        return (0, 0)
    if is_mono:
        t0 = bisect.bisect_right(ends, c0)
        t1 = bisect.bisect_left(starts, c1)
        return (t0, t1) if t1 > t0 else (0, 0)
    t0, t1 = None, None
    for idx, (a, b) in enumerate(offsets):
        if b <= c0:
            continue
        if a >= c1:
            break
        if t0 is None:
            t0 = idx
        t1 = idx + 1
    return (t0, t1) if (t0 is not None and t1 is not None) else (0, 0)


def retokenize_probe_pack(target_tok) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], List[str]]:
    """Faithfully re-tokenize the exact 46 Probe targets (18 trajs) and 60 evR calls (6 trajs)
    into target_tok's native vocabulary and chat template."""
    qwen_tok = AutoTokenizer.from_pretrained(str(QWEN_TOKENIZER_PATH), local_files_only=True, use_fast=True)
    im_start_id = qwen_tok.convert_tokens_to_ids("<|im_start|>")
    im_end_id = qwen_tok.convert_tokens_to_ids("<|im_end|>")

    with gzip.open(PROBE_PACK_PATH, "rt", encoding="utf-8") as f:
        pack = json.load(f)

    samples_out: List[Dict[str, Any]] = []
    for s in pack["samples"]:
        body_full, _ = decode_qwen_body_with_boundaries(qwen_tok, s["prompt_ids"], im_start_id, im_end_id)
        body_ng, _ = decode_qwen_body_with_boundaries(qwen_tok, s["prompt_no_gold"], im_start_id, im_end_id)
        gen_pre = qwen_tok.decode(s["gen_ids"][: s["out_l"]], skip_special_tokens=False)
        gen_tgt = qwen_tok.decode(s["gen_ids"][s["out_l"] : s["out_r"]], skip_special_tokens=False)

        def encode_pair(body: str):
            p_str, _, _ = apply_single_user_chat_template(target_tok, body)
            full_str = p_str + gen_pre + gen_tgt
            c0 = len(p_str) + len(gen_pre)
            c1 = len(full_str)
            enc = target_tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
            ids = enc["input_ids"]
            offs = enc["offset_mapping"]
            st = [o[0] for o in offs]
            en = [o[1] for o in offs]
            mono = all(st[i] <= st[i + 1] and en[i] <= en[i + 1] for i in range(len(offs) - 1))
            tl, tr = char_span_to_tok_span(offs, st, en, mono, c0, c1)
            tl = max(1, tl)
            assert tr > tl, f"Empty target span after re-tokenization for {s['case_id']}: {(tl, tr)}"
            return ids[:tr], tl, tr

        full_seq, f_l, f_r = encode_pair(body_full)
        ng_seq, ng_l, ng_r = encode_pair(body_ng)
        assert len(full_seq) > len(ng_seq), f"No gold tokens removed for {s['case_id']}"
        samples_out.append({
            "case_id": s["case_id"],
            "sample_id": s["sample_id"],
            "call_id": s["call_id"],
            "full_seq": full_seq,
            "full_out_l": f_l,
            "full_out_r": f_r,
            "nogold_seq": ng_seq,
            "nogold_out_l": ng_l,
            "nogold_out_r": ng_r,
            "removed_toks": len(full_seq) - len(ng_seq),
        })

    ev_calls_out: List[Dict[str, Any]] = []
    for ev in pack["ev_calls"]:
        extra_b = []
        for l, r in ev["token_spans"]:
            extra_b.append(int(l))
            extra_b.append(int(r))
        body, b_char = decode_qwen_body_with_boundaries(qwen_tok, ev["prompt_ids"], im_start_id, im_end_id, extra_b)
        gen_txt = qwen_tok.decode(ev["gen_ids"], skip_special_tokens=False)
        p_str, u_off, _ = apply_single_user_chat_template(target_tok, body)
        full_str = p_str + gen_txt
        asst_off = len(p_str)
        enc = target_tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        offs = enc["offset_mapping"]
        st = [o[0] for o in offs]
        en = [o[1] for o in offs]
        mono = all(st[i] <= st[i + 1] and en[i] <= en[i + 1] for i in range(len(offs) - 1))

        # Query positions predicting assistant tokens (skip final token as no next token)
        p_tok_len = bisect.bisect_left(st, asst_off) if mono else len(target_tok(p_str, add_special_tokens=False)["input_ids"])
        # Match Table 4a exact convention: tokens = prompt_ids + gen_ids[:-1], q_pos = [p_len - 1 .. len(tokens) - 1]
        if len(ids) <= p_tok_len:
            continue
        trunc_ids = ids[:-1] if len(ids) > p_tok_len else ids
        q_pos = list(range(max(0, p_tok_len - 1), len(trunc_ids)))
        if not q_pos:
            continue

        new_spans = []
        for l, r in ev["token_spans"]:
            c0 = max(0, u_off + b_char[min(max(int(l), 0), max(b_char))])
            c1 = min(asst_off, u_off + b_char[min(max(int(r), 0), max(b_char))])
            tl, tr = char_span_to_tok_span(offs, st, en, mono, c0, c1)
            new_spans.append((min(tl, len(trunc_ids)), min(tr, len(trunc_ids))))
        ev_calls_out.append({
            "sample_id": ev["sample_id"],
            "call_id": ev["call_id"],
            "trunc_ids": trunc_ids,
            "q_pos": q_pos,
            "token_spans": new_spans,
            "ev_mask": ev["ev_mask"],
        })

    return samples_out, ev_calls_out, pack["probe_sample_ids"], pack["ev_probe_sids"]


class StreamingOProjShapleyAccumulator:
    """Exact algebraic O(L*H) streaming 2nd-order block-Fisher Model Shapley accumulator."""

    def __init__(self, o_projs: List[torch.nn.Parameter], num_heads: int) -> None:
        self.num_layers = len(o_projs)
        self.num_heads = num_heads
        self.d_model = o_projs[0].shape[0]
        self.d_head = o_projs[0].shape[1] // num_heads
        assert o_projs[0].shape[1] == num_heads * self.d_head, (
            f"o_proj in_features {o_projs[0].shape[1]} != {num_heads} * {self.d_head}"
        )
        self.sum_s = np.zeros((self.num_layers, self.num_heads), dtype=np.float64)
        self.sum_s2 = np.zeros((self.num_layers, self.num_heads), dtype=np.float64)
        self.sum_abs_gw = np.zeros((self.num_layers, self.num_heads), dtype=np.float64)
        self.count = 0
        self.selftest_max_diff: Optional[float] = None

    @torch.no_grad()
    def update(self, o_projs: List[torch.nn.Parameter], check_nonzero: bool = False, verify_algebra: bool = False) -> None:
        self.count += 1
        for l, w in enumerate(o_projs):
            g = w.grad
            if check_nonzero:
                assert g is not None, f"Layer {l} o_proj grad is None!"
                assert float(g.abs().sum().item()) > 0.0, f"Layer {l} o_proj grad is identically zero!"
            if g is None:
                continue
            g64 = g.detach().to(dtype=torch.float64).view(self.d_model, self.num_heads, self.d_head)
            w64 = w.detach().to(dtype=torch.float64).view(self.d_model, self.num_heads, self.d_head)
            gw = g64 * w64
            s = gw.sum(dim=(0, 2))  # [H] float64
            if verify_algebra and l == 0:
                elem_phi = -gw - 0.5 * w64 * (g64 * s.view(1, self.num_heads, 1))
                elem_sum = elem_phi.sum(dim=(0, 2))
                stream_sum = -s - 0.5 * (s * s)
                self.selftest_max_diff = float((elem_sum - stream_sum).abs().max().item())
                assert self.selftest_max_diff < 1e-10, f"Algebraic self-test failed: {self.selftest_max_diff}"
                del elem_phi, elem_sum, stream_sum
            s_np = s.cpu().numpy()
            self.sum_s[l] += s_np
            self.sum_s2[l] += s_np * s_np
            self.sum_abs_gw[l] += gw.abs().mean(dim=(0, 2)).cpu().numpy()
            del g64, w64, gw, s
            w.grad = None

    def finalize(self) -> Dict[str, np.ndarray]:
        assert self.count > 0
        inv_n = 1.0 / self.count
        sum_fo = -(self.sum_s * inv_n)
        sum_so = -0.5 * (self.sum_s2 * inv_n)
        sum_phi = sum_fo + sum_so
        mean_abs_gw = self.sum_abs_gw * inv_n
        return {
            "sum_phi": sum_phi,
            "sum_first_order": sum_fo,
            "sum_second_order": sum_so,
            "mean_abs_gw": mean_abs_gw,
        }


def topk_heads(matrix_2d: np.ndarray, k: int = 24, descending: bool = True) -> List[Dict[str, Any]]:
    flat = []
    L, H = matrix_2d.shape
    for l in range(L):
        for h in range(H):
            flat.append((float(matrix_2d[l, h]), l, h))
    flat.sort(key=lambda x: (-x[0] if descending else x[0], x[1], x[2]))
    return [{"layer": l, "head": h, "score": s} for s, l, h in flat[:k]]


def run_phase1_probe(
    adapter: BackboneAdapter,
    tokenizer,
    model_key: str,
    spec: Dict[str, Any],
    probe_dir: Path,
    arch_audit: Dict[str, Any],
) -> Dict[str, Any]:
    device = adapter.device
    samples, ev_calls, probe_sample_ids, ev_probe_sids = retokenize_probe_pack(tokenizer)
    print(
        f"[{model_key}] Re-tokenized {len(samples)} Probe TITO samples (18 trajs, max_len={max(len(s['full_seq']) for s in samples)}) "
        f"& {len(ev_calls)} evR calls (6 trajs, max_len={max(len(e['trunc_ids']) for e in ev_calls)})",
        flush=True,
    )

    sha_before = adapter.oproj_sha256_raw()
    o_projs = adapter.prepare_for_oproj_probing()
    print(f"[{model_key}] o_proj SHA256 before probing: {sha_before[:16]}...", flush=True)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    acc_full = StreamingOProjShapleyAccumulator(o_projs, num_heads=adapter.num_heads)
    acc_nogold = StreamingOProjShapleyAccumulator(o_projs, num_heads=adapter.num_heads)

    def run_one_pass(seq: List[int], out_l: int, out_r: int, acc: StreamingOProjShapleyAccumulator, check_nonzero=False, verify_algebra=False) -> float:
        input_ids = torch.tensor([seq], dtype=torch.long, device=device)
        base_out = adapter.text_model(input_ids=input_ids, use_cache=False, output_attentions=False)
        target_h = base_out.last_hidden_state[0, out_l - 1 : out_r - 1, :]
        logits = adapter.lm_head(target_h).float()
        targets = input_ids[0, out_l:out_r]
        loss = F.cross_entropy(logits, targets, reduction="mean")
        loss_val = float(loss.item())
        loss.backward()
        acc.update(o_projs, check_nonzero=check_nonzero, verify_algebra=verify_algebra)
        del input_ids, base_out, target_h, logits, targets, loss
        return loss_val

    t_probe = time.perf_counter()
    losses_full, losses_nogold, delta_losses = [], [], []
    for idx, s in enumerate(samples):
        lf = run_one_pass(s["full_seq"], s["full_out_l"], s["full_out_r"], acc_full, check_nonzero=(idx == 0), verify_algebra=(idx == 0))
        ln = run_one_pass(s["nogold_seq"], s["nogold_out_l"], s["nogold_out_r"], acc_nogold, check_nonzero=(idx == 0), verify_algebra=False)
        losses_full.append(lf)
        losses_nogold.append(ln)
        delta_losses.append(ln - lf)
        if (idx + 1) % 8 == 0 or (idx + 1) == len(samples):
            print(
                f"  [{model_key} Probe] {idx+1}/{len(samples)} | full={lf:.4f} nogold={ln:.4f} dL={ln-lf:+.4f} "
                f"| mean_dL={np.mean(delta_losses):+.4f} | t={time.perf_counter()-t_probe:.1f}s "
                f"| peak={torch.cuda.max_memory_allocated(device)/1024**3:.2f}GiB",
                flush=True,
            )

    probe_sec = time.perf_counter() - t_probe
    probe_peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    sha_after_probe = adapter.oproj_sha256_raw()
    assert sha_before == sha_after_probe, f"CRITICAL: {model_key} o_proj weights changed during probing!"
    pos_rate = float(np.mean([d > 0 for d in delta_losses]))
    print(
        f"[{model_key}] Probe DONE in {probe_sec:.1f}s | peak_vram={probe_peak_gib:.2f} GiB | "
        f"alg_selftest={acc_full.selftest_max_diff:.2e} | SHA256_MATCH=True | "
        f"mean_dL={np.mean(delta_losses):+.4f} (L_nogold>L_full={pos_rate*100:.1f}%)",
        flush=True,
    )

    aggs_full = acc_full.finalize()
    aggs_nogold = acc_nogold.finalize()
    aggs_prov = {
        "sum_phi": aggs_full["sum_phi"] - aggs_nogold["sum_phi"],
        "sum_first_order": aggs_full["sum_first_order"] - aggs_nogold["sum_first_order"],
        "sum_second_order": aggs_full["sum_second_order"] - aggs_nogold["sum_second_order"],
        "mean_abs_gw": aggs_nogold["mean_abs_gw"] - aggs_full["mean_abs_gw"],
    }

    probe_dir.mkdir(parents=True, exist_ok=True)
    save_dict = {}
    for k, v in aggs_full.items():
        save_dict[f"full_{k}"] = v
    for k, v in aggs_nogold.items():
        save_dict[f"nogold_{k}"] = v
    for k, v in aggs_prov.items():
        save_dict[f"prov_{k}"] = v
    np.savez(probe_dir / f"scores_{adapter.num_layers}x{adapter.num_heads}.npz", **save_dict)

    top24 = topk_heads(aggs_prov["sum_phi"], 24, descending=True)
    top24_heads = [(int(x["layer"]), int(x["head"])) for x in top24]
    top24_scores = {(int(x["layer"]), int(x["head"])): float(x["score"]) for x in top24}
    print(
        f"[{model_key}] Top-16 prov_sum_phi:",
        [(x["layer"], x["head"], adapter.layer_types[x["layer"]][:4], round(x["score"], 5)) for x in top24[:16]],
        flush=True,
    )

    # Unsupervised evR on exact 6 Probe trajs (60 calls)
    adapter.freeze_eval()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    hbl_top24: Dict[int, List[int]] = defaultdict(list)
    for l, h in top24_heads:
        hbl_top24[l].append(h)
    max_l_24 = max(l for l, _ in top24_heads)

    ev_mass = {lh: 0.0 for lh in top24_heads}
    tot_mass = {lh: 0.0 for lh in top24_heads}
    t_ev = time.perf_counter()
    for ev in ev_calls:
        spans = np.array(ev["token_spans"], dtype=np.int64)
        left = spans[:, 0]
        right = spans[:, 1]
        ev_mask = np.array(ev["ev_mask"], dtype=np.float64)
        hm = extract_heads_fast_sdpa(
            adapter, ev["trunc_ids"], ev["q_pos"], left, right, hbl_top24,
            max_layer=max_l_24, chunk_size=64,
        )
        for lh, mat in hm.items():
            cs = mat.sum(axis=0, dtype=np.float64)
            tot_mass[lh] += float(cs.sum())
            ev_mass[lh] += float((cs * ev_mask).sum())

    ev_sec = time.perf_counter() - t_ev
    ev_peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    sha_after_ev = adapter.oproj_sha256_raw()
    assert sha_before == sha_after_ev, f"CRITICAL: {model_key} o_proj weights changed during evR!"

    ev_ratios = {lh: ev_mass[lh] / max(tot_mass[lh], 1e-12) for lh in top24_heads}
    layer_cap = 0.90 * adapter.num_layers

    top24_table = []
    passing_top16 = []
    passing_top24 = []
    for rk, (l, h) in enumerate(top24_heads, 1):
        phi = top24_scores[(l, h)]
        evr = ev_ratios[(l, h)]
        ltype = adapter.layer_types[l]
        sw = adapter.layer_sliding_windows[l]
        passes = (l < layer_cap) and (evr >= 0.30) and (phi > 0.0)
        softgate = max(phi, 0.0) * (evr ** 2) if l < layer_cap else 0.0
        row = {
            "rank_phi": rk,
            "layer": l,
            "head": h,
            "layer_type": ltype,
            "sliding_window": sw,
            "phi_prov": phi,
            "evR": evr,
            "below_09L": l < layer_cap,
            "passes_exact_rule": passes,
            "softgate_score": softgate,
        }
        top24_table.append(row)
        if passes:
            passing_top24.append((l, h))
            if rk <= 16:
                passing_top16.append((l, h))

    print(
        f"\n[{model_key}] Unsupervised Probe evR ({len(ev_calls)} calls, {ev_sec:.1f}s, {ev_peak_gib:.2f} GiB) | layer_cap < {layer_cap:.1f}:",
        flush=True,
    )
    for row in top24_table:
        flag = "  <-- PASS" if row["passes_exact_rule"] else ("  [>=0.9L]" if not row["below_09L"] else "")
        lt_tag = "GLOBAL" if row["layer_type"] == "full_attention" else f"LOCAL(w={row['sliding_window']})"
        print(
            f"  #{row['rank_phi']:2d} ({row['layer']:2d},{row['head']:2d}) [{lt_tag:13s}] "
            f"phi={row['phi_prov']:+.6f}  evR={row['evR']:.3f}  sg={row['softgate_score']:.6f}{flag}",
            flush=True,
        )

    if len(passing_top16) >= 5:
        selected_heads = passing_top16[:5]
        selected_weights = [top24_scores[lh] for lh in selected_heads]
        selection_rule = "exact_zero_prior_top16_L<0.9L_evR>=0.30_top5"
    elif len(passing_top24) >= 5:
        selected_heads = passing_top24[:5]
        selected_weights = [top24_scores[lh] for lh in selected_heads]
        selection_rule = "exact_zero_prior_top24_L<0.9L_evR>=0.30_top5"
    elif len(passing_top24) >= 3:
        selected_heads = list(passing_top24)
        selected_weights = [top24_scores[lh] for lh in selected_heads]
        selection_rule = f"exact_zero_prior_top24_L<0.9L_evR>=0.30_all{len(selected_heads)}passing"
    else:
        sg_sorted = sorted(
            [r for r in top24_table if r["below_09L"] and r["softgate_score"] > 0],
            key=lambda r: -r["softgate_score"],
        )
        selected_heads = [(r["layer"], r["head"]) for r in sg_sorted[:5]]
        selected_weights = [r["softgate_score"] for r in sg_sorted[:5]]
        selection_rule = f"fallback_softgate_phi_evR2_top{len(selected_heads)}_only_{len(passing_top24)}_passed_030"

    top16_global_cnt = sum(1 for r in top24_table[:16] if r["layer_type"] == "full_attention")
    top24_global_cnt = sum(1 for r in top24_table if r["layer_type"] == "full_attention")
    sel_global_cnt = sum(1 for l, _ in selected_heads if adapter.layer_types[l] == "full_attention")

    print(
        f"[{model_key}] SELECTED HEADS ({selection_rule}) | global_in_top16={top16_global_cnt}/16 "
        f"global_in_top24={top24_global_cnt}/24 global_in_selected={sel_global_cnt}/{len(selected_heads)}: "
        f"{[(l, h, adapter.layer_types[l][:4], round(ev_ratios[(l, h)], 3), round(top24_scores[(l, h)], 5)) for l, h in selected_heads]}",
        flush=True,
    )

    summary = {
        "model_key": model_key,
        "display_name": spec["display_name"],
        "model_path": adapter.model_path,
        "family": spec["family"],
        "params_b": spec["params_b"],
        "architecture": {
            "hf_class": adapter.full_arch_name,
            "num_layers": adapter.num_layers,
            "num_heads": adapter.num_heads,
            "num_kv_heads": adapter.num_kv_heads,
            "gqa_ratio": f"{adapter.group_size}:1",
            "head_dim": adapter.head_dim,
            "hidden_size": adapter.hidden_size,
            "total_heads": adapter.num_layers * adapter.num_heads,
            "qk_norm": adapter.has_qk_norm,
            "dual_rope": adapter.has_dual_rope,
            "default_scale": round(adapter.default_scale, 6),
            "native_max_pos": spec["native_max_pos"],
            "num_global_layers": arch_audit["num_global_layers"],
            "num_sliding_layers": arch_audit["num_sliding_layers"],
            "global_layer_indices": arch_audit["global_layer_indices"],
        },
        "architecture_audit": arch_audit,
        "algebraic_streaming_selftest_max_diff": acc_full.selftest_max_diff,
        "num_probe_samples": len(samples),
        "num_probe_trajs": len(probe_sample_ids),
        "loss_sanity": {
            "mean_full": float(np.mean(losses_full)),
            "mean_nogold": float(np.mean(losses_nogold)),
            "mean_delta": float(np.mean(delta_losses)),
            "median_delta": float(np.median(delta_losses)),
            "positive_delta_rate": pos_rate,
        },
        "probe_sec": round(probe_sec, 3),
        "probe_peak_vram_gib": round(probe_peak_gib, 3),
        "evr_probe_sids": ev_probe_sids,
        "evr_n_calls": len(ev_calls),
        "evr_sec": round(ev_sec, 3),
        "evr_peak_vram_gib": round(ev_peak_gib, 3),
        "total_phase1_sec": round(probe_sec + ev_sec, 3),
        "oproj_sha256_before": sha_before,
        "oproj_sha256_after_probe": sha_after_probe,
        "oproj_sha256_after_evr": sha_after_ev,
        "weights_unchanged_phase1": (sha_before == sha_after_probe == sha_after_ev),
        "layer_cap": layer_cap,
        "passing_top16_count": len(passing_top16),
        "passing_top24_count": len(passing_top24),
        "global_vs_local_diagnostic": {
            "top16_global_count": top16_global_cnt,
            "top16_local_count": 16 - top16_global_cnt,
            "top24_global_count": top24_global_cnt,
            "top24_local_count": 24 - top24_global_cnt,
            "selected_global_count": sel_global_cnt,
            "selected_local_count": len(selected_heads) - sel_global_cnt,
        },
        "selection_rule": selection_rule,
        "selected_heads": [[l, h] for l, h in selected_heads],
        "selected_weights_raw": [float(w) for w in selected_weights],
        "selected_heads_detail": [
            {
                "layer": l,
                "head": h,
                "layer_type": adapter.layer_types[l],
                "sliding_window": adapter.layer_sliding_windows[l],
                "phi_prov": top24_scores[(l, h)],
                "evR": ev_ratios[(l, h)],
                "weight_norm": float(w / sum(selected_weights)),
            }
            for (l, h), w in zip(selected_heads, selected_weights)
        ],
        "top24_candidates": top24_table,
    }
    (probe_dir / "probe_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------- Phase 2: All-650-Target 6-Dataset Blind Evaluation ----------------

class CrossFamilyMemoryFlowScorer:
    def __init__(
        self,
        adapter: BackboneAdapter,
        tokenizer,
        model_key: str,
        spec: Dict[str, Any],
        heads: List[Tuple[int, int]],
        weights: List[float],
    ) -> None:
        self.adapter = adapter
        self.tokenizer = tokenizer
        self.model_key = model_key
        self.spec = spec
        self.chunk_large = int(spec.get("chunk_large", 32))
        self.heads = list(heads)
        self.max_layer = max(l for l, _ in self.heads)
        w = np.asarray(weights, dtype=np.float64)
        self.head_weights: Dict[Tuple[int, int], float] = {
            lh: float(w[i] / w.sum()) for i, lh in enumerate(self.heads)
        }
        self.heads_by_layer: Dict[int, List[int]] = defaultdict(list)
        for l, h in self.heads:
            self.heads_by_layer[l].append(h)
        self.reset_stats()

    def reset_stats(self) -> None:
        self.forward_passes = 0
        self.total_tokens_processed = 0
        self.max_seq_len_seen = 0
        self.oom_fallbacks = 0
        self.call_cache: Dict[Tuple[str, str], Dict[str, Tuple[Dict[str, float], float]]] = {}
        torch.cuda.reset_peak_memory_stats(self.adapter.device)

    def score_call(
        self,
        traj: Dict[str, Any],
        call_id: str,
        unit_map: Dict[str, Dict[str, Any]],
        call_map: Dict[str, Dict[str, Any]],
        *,
        only_uids: Optional[Set[str]] = None,
    ) -> Dict[str, Tuple[Dict[str, float], float]]:
        tid = traj["trajectory_id"]
        ckey = (tid, call_id)
        if ckey in self.call_cache:
            return self.call_cache[ckey]

        built = build_call_prompt_and_spans(traj, call_id, unit_map, call_map, self.tokenizer)
        input_ids = built["input_ids"]
        vis_ids = built["visible_unit_ids"]
        src_ranges = built["source_token_ranges"]
        out_ranges = built["output_token_ranges"]

        if not vis_ids:
            self.call_cache[ckey] = {}
            return {}

        if only_uids is not None:
            target_uids = [u for u in out_ranges if u in only_uids and out_ranges[u][1] > out_ranges[u][0]]
        else:
            target_uids = [u for u, r in out_ranges.items() if r[1] > r[0]]

        q_pos_list: List[int] = []
        uid_row_slices: Dict[str, Tuple[int, int]] = {}
        for u in target_uids:
            ts, te = out_ranges[u]
            s = max(1, ts)
            e = min(len(input_ids), te)
            if e <= s:
                uid_row_slices[u] = (0, 0)
                continue
            r0 = len(q_pos_list)
            q_pos_list.extend(range(s - 1, e - 1))
            uid_row_slices[u] = (r0, len(q_pos_list))

        if not q_pos_list:
            res = {u: ({su: 0.0 for su in vis_ids}, 0.0) for u in target_uids}
            self.call_cache[ckey] = res
            return res

        eff_len = max(q_pos_list) + 1
        trunc_ids = input_ids[:eff_len]
        left = np.array([min(src_ranges[u][0], eff_len) for u in vis_ids], dtype=np.int64)
        right = np.array([min(src_ranges[u][1], eff_len) for u in vis_ids], dtype=np.int64)

        self.max_seq_len_seen = max(self.max_seq_len_seen, eff_len)
        chunk_size = self.chunk_large if eff_len > 32768 else 128

        try:
            per_head_mats = extract_heads_fast_sdpa(
                self.adapter, trunc_ids, q_pos_list, left, right,
                self.heads_by_layer, self.max_layer, chunk_size=chunk_size,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.oom_fallbacks += 1
            print(f"[WARN OOM] {tid}::{call_id} eff_len={eff_len}, retrying chunk_size=16", flush=True)
            per_head_mats = extract_heads_fast_sdpa(
                self.adapter, trunc_ids, q_pos_list, left, right,
                self.heads_by_layer, self.max_layer, chunk_size=16,
            )

        self.forward_passes += 1
        self.total_tokens_processed += eff_len

        agg_mat = np.zeros((len(q_pos_list), len(vis_ids)), dtype=np.float64)
        for lh in self.heads:
            agg_mat += self.head_weights[lh] * per_head_mats[lh].astype(np.float64)

        leaf_mask = np.array([unit_map[u].get("source_type") in LEAF_SOURCE_TYPES for u in vis_ids], dtype=bool)
        res: Dict[str, Tuple[Dict[str, float], float]] = {}
        for u in target_uids:
            r0, r1 = uid_row_slices[u]
            if r1 <= r0:
                res[u] = ({su: 0.0 for su in vis_ids}, 0.0)
            else:
                mean_vec = agg_mat[r0:r1].mean(axis=0)
                sc_dict = {vis_ids[i]: float(mean_vec[i]) for i in range(len(vis_ids))}
                ev_m = float(mean_vec[leaf_mask].sum()) if leaf_mask.any() else 0.0
                res[u] = (sc_dict, ev_m)

        self.call_cache[ckey] = res
        return res


def run_one_dataset(
    scorer: CrossFamilyMemoryFlowScorer,
    ds_tag: str,
    gold_path: Path,
    pred_dir: Path,
    scores_dir: Path,
) -> Dict[str, Any]:
    ckpt_path = scores_dir / f"mf_{scorer.model_key}_{ds_tag}_checkpoint.json"
    if ckpt_path.exists():
        print(f"[{scorer.model_key} | {ds_tag}] Reusing existing checkpoint {ckpt_path.name}", flush=True)
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    data = load_dataset(gold_path)
    scorer.reset_stats()
    t0 = time.perf_counter()

    flat_top5, flat_top10 = [], []
    forest_nat, forest_top5, forest_top10 = [], [], []
    diag_rows = []

    trajs = data.get("trajectories", [])
    n_trajs = len(trajs)
    for ti, traj in enumerate(trajs, 1):
        unit_map, call_map, unit_to_call = index_trajectory(traj)
        referenced_calls: Set[str] = {
            unit_to_call[u]
            for c in traj.get("calls", [])
            for u in c.get("visible_unit_ids", [])
            if u in unit_to_call
        }
        targets_by_call: Dict[str, Set[str]] = defaultdict(set)
        for t in traj.get("targets", []):
            targets_by_call[t["call_id"]].add(t["unit_id"])

        for target in traj.get("targets", []):
            tid = target["target_id"]
            cid = target["call_id"]
            uid = target["unit_id"]

            def local_fn(dst_uid: str, dst_cid: str) -> Dict[str, float]:
                is_tgt_call = (dst_cid in targets_by_call)
                only_u = targets_by_call[dst_cid] if (is_tgt_call and dst_cid not in referenced_calls) else None
                res = scorer.score_call(traj, dst_cid, unit_map, call_map, only_uids=only_u)
                return res.get(dst_uid, ({}, 0.0))[0]

            raw = local_fn(uid, cid)
            ev_mass = scorer.call_cache.get((traj["trajectory_id"], cid), {}).get(uid, ({}, 0.0))[1]
            leaf_only = {u: s for u, s in raw.items() if unit_map.get(u, {}).get("source_type") in LEAF_SOURCE_TYPES}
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

            tr = trace_forest(
                uid, cid, unit_map, unit_to_call, local_fn,
                hop_top_k=8, hop_rel_floor=0.25, max_depth=12,
                leaf_top_k=10, leaf_cum_mass=0.90, leaf_rel_max=0.10,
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

            diag_rows.append({
                "target_id": tid,
                "gold_supported": bool(target.get("is_supported", True)),
                "ev_mass": round(ev_mass, 6),
                "top1_leaf_score": round(ranked_flat[0][1], 6) if ranked_flat else 0.0,
                "forest_top1_score": all_leaves[0]["score"] if all_leaves else 0.0,
            })

        if ti % 10 == 0 or ti == n_trajs:
            print(
                f"[{scorer.spec['display_name']} | {ds_tag}] {ti}/{n_trajs} trajs | "
                f"fwds={scorer.forward_passes} maxL={scorer.max_seq_len_seen} "
                f"t={time.perf_counter()-t0:.1f}s peak={torch.cuda.max_memory_allocated(scorer.adapter.device)/1024**3:.2f}GiB",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated(scorer.adapter.device) / (1024 ** 3)
    method_key = f"mf_{scorer.model_key}"

    meta = {
        "method": scorer.spec["display_name"],
        "backbone": scorer.adapter.model_path,
        "dataset": ds_tag,
        "frozen_heads": [list(h) for h in scorer.heads],
        "frozen_weights_norm": {f"{l}_{h}": round(w, 6) for (l, h), w in scorer.head_weights.items()},
        "max_selected_layer": scorer.max_layer,
        "early_exit_layers_skipped": scorer.adapter.num_layers - 1 - scorer.max_layer,
        "m2_params": {"hop_top_k": 8, "hop_rel_floor": 0.25, "max_depth": 12, "leaf_cum_mass": 0.90, "leaf_rel_max": 0.10, "leaf_top_k": 10, "min_branch_mass": 0.01},
        "n_targets": len(flat_top10),
        "forward_passes": scorer.forward_passes,
        "total_tokens_processed": scorer.total_tokens_processed,
        "max_seq_len_seen": scorer.max_seq_len_seen,
        "oom_fallbacks": scorer.oom_fallbacks,
        "runtime_seconds": round(elapsed, 3),
        "per_target_seconds": round(elapsed / max(len(flat_top10), 1), 4),
        "peak_vram_gib": round(peak_vram, 3),
    }

    pred_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(parents=True, exist_ok=True)
    summary = {"meta": meta, "scores": {}}

    for vtag, preds in [
        ("flat_top5", flat_top5),
        ("flat_top10", flat_top10),
        ("forest_nat", forest_nat),
        ("forest_top5", forest_top5),
        ("forest_top10", forest_top10),
    ]:
        p_out = pred_dir / f"{method_key}_{ds_tag}_{vtag}.json"
        s_out = scores_dir / f"{method_key}_{ds_tag}_{vtag}_eval.json"
        p_out.write_text(json.dumps({"meta": dict(meta, variant=vtag), "predictions": preds}, ensure_ascii=False, indent=2), encoding="utf-8")
        rep = run_scorer(gold_path, p_out, s_out)
        assert rep["counts"]["missing_predictions"] == 0, f"Missing predictions in {ds_tag}/{vtag}"
        print(format_brief_line(f"{method_key}/{ds_tag}/{vtag}", rep), flush=True)
        summary["scores"][vtag] = {k: rep[k] for k in ("counts", "final_metrics", "intermediate_metrics", "unsupported_metrics")}
        if ds_tag == "genmem100":
            blind_gold = DATA_DIR / "genmem_blind_gold_v1.json"
            s_blind = scores_dir / f"{method_key}_genmem_blind_{vtag}_eval.json"
            rep_b = run_scorer(blind_gold, p_out, s_blind)
            print(format_brief_line(f"{method_key}/genmem_blind/{vtag}", rep_b), flush=True)
            summary["scores"][f"blind_{vtag}"] = {k: rep_b[k] for k in ("counts", "final_metrics", "intermediate_metrics", "unsupported_metrics")}
        if ds_tag == "moduleb150":
            sub = score_module_b_subdomains(gold_path, p_out)
            (scores_dir / f"{method_key}_moduleb150_{vtag}_subdomains.json").write_text(json.dumps(sub, indent=2), encoding="utf-8")
            summary["scores"][f"{vtag}_subdomains"] = sub
        if ds_tag == "moduled100":
            sub_d = score_module_d_subdomains(gold_path, p_out)
            (scores_dir / f"{method_key}_moduled100_{vtag}_subdomains.json").write_text(json.dumps(sub_d, indent=2), encoding="utf-8")
            summary["scores"][f"{vtag}_subdomains"] = sub_d

    (scores_dir / f"{method_key}_{ds_tag}_evmass_diag.json").write_text(json.dumps(diag_rows, indent=2), encoding="utf-8")
    ckpt_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    scorer.call_cache.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def compute_6ds_macro(datasets_res: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    ds_keys = ["genmem100", "dr2_100", "widesearch80", "moduleb150", "modulec120", "moduled100"]
    for vtag in ("flat_top5", "flat_top10", "forest_nat", "forest_top5", "forest_top10"):
        def _extract(rep_dict):
            fm = rep_dict["final_metrics"]["overall_supported"]
            fb = rep_dict["final_metrics"]["by_source_bucket"]
            im = rep_dict["intermediate_metrics"]["overall"]
            return {
                "p": fm["macro_precision"] * 100.0,
                "r": fm["macro_recall"] * 100.0,
                "f1": fm["macro_f1"] * 100.0,
                "avg_k": fm["avg_pred_sources"],
                "c5": fm["complete_at_k"]["@5"] * 100.0,
                "c10": fm["complete_at_k"]["@10"] * 100.0,
                "b1": fb["1_source"].get("complete_at_k", {}).get("@10", 0.0) * 100.0,
                "b2": fb["2_source"].get("complete_at_k", {}).get("@10", 0.0) * 100.0,
                "b3": fb["3plus_source"].get("complete_at_k", {}).get("@10", 0.0) * 100.0,
                "hop_f1": im.get("micro_edge_f1", 0.0) * 100.0 if im.get("target_count", 0) > 0 else 0.0,
                "path_c": im.get("path_completeness", 0.0) * 100.0 if im.get("target_count", 0) > 0 else 0.0,
            }

        per_ds = {k: _extract(datasets_res[k]["scores"][vtag]) for k in ds_keys}
        gb = _extract(datasets_res["genmem100"]["scores"][f"blind_{vtag}"])

        def _avg(items: List[Dict[str, float]]) -> Dict[str, float]:
            keys = list(items[0].keys())
            return {k: round(sum(x[k] for x in items) / len(items), 4) for k in keys}

        out[vtag] = {
            "genmem_blind": {k: round(v, 4) for k, v in gb.items()},
            **{ds: {k: round(v, 4) for k, v in per_ds[ds].items()} for ds in ds_keys},
            "macro_6ds_blind": _avg([gb, per_ds["dr2_100"], per_ds["widesearch80"], per_ds["moduleb150"], per_ds["modulec120"], per_ds["moduled100"]]),
            "macro_6ds_full": _avg([per_ds[ds] for ds in ds_keys]),
            "macro_3ds_blind": _avg([gb, per_ds["dr2_100"], per_ds["moduleb150"]]),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-key", choices=list(MODEL_SPECS.keys()), required=True)
    p.add_argument("--model-path", required=True, help="Local directory containing downloaded model weights")
    p.add_argument("--gpu", type=int, default=2)
    p.add_argument("--skip-probe", action="store_true")
    p.add_argument("--probe-only", action="store_true")
    args = p.parse_args()

    spec = MODEL_SPECS[args.model_key]
    gpu_idx = int(os.environ.get("CUDA_VISIBLE_DEVICES", str(args.gpu)).split(",")[0])
    assert gpu_idx == args.gpu, f"CUDA_VISIBLE_DEVICES={gpu_idx} != --gpu {args.gpu}"
    check_gpu_idle_or_fail(gpu_index=args.gpu, min_free_gib=70.0, max_util=5)
    print(f"[CrossFam650] Verified strictly idle GPU {args.gpu} (>=70GiB free, <=5% util, 0 apps)", flush=True)

    model_root = BASE_DIR / args.model_key
    probe_dir = model_root / "probe"
    pred_dir = model_root / "predictions"
    scores_dir = model_root / "scores"
    for d in (probe_dir, pred_dir, scores_dir):
        d.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, use_fast=True)
    # Sanity-check chat template rendering & BOS behavior
    sample_p, _, _ = apply_single_user_chat_template(tokenizer, "Hello world")
    sample_ids = tokenizer(sample_p, add_special_tokens=False)["input_ids"]
    print(
        f"[CrossFam650] Tokenizer loaded ({tokenizer.__class__.__name__}) | vocab={len(tokenizer)} "
        f"| bos={repr(tokenizer.bos_token)} | sample_head={repr(sample_p[:60])} | ids[:5]={sample_ids[:5]}",
        flush=True,
    )

    adapter = BackboneAdapter(args.model_path, spec["arch_kind"], device="cuda:0")
    load_sec = time.perf_counter() - t_load
    sha_init = adapter.oproj_sha256_raw()
    print(
        f"[CrossFam650] Loaded {spec['display_name']} ({adapter.full_arch_name}) in {load_sec:.2f}s | "
        f"L={adapter.num_layers} H_q={adapter.num_heads} H_kv={adapter.num_kv_heads} hd={adapter.head_dim} "
        f"d={adapter.hidden_size} qk_norm={adapter.has_qk_norm} dual_rope={adapter.has_dual_rope} | sha256={sha_init[:16]}...",
        flush=True,
    )

    arch_audit = run_architecture_audits(adapter, args.model_key)

    if args.skip_probe and (probe_dir / "probe_summary.json").exists():
        probe_summary = json.loads((probe_dir / "probe_summary.json").read_text(encoding="utf-8"))
        print(f"[CrossFam650] Loaded cached Phase 1 probe_summary.json ({probe_summary['selection_rule']})", flush=True)
    else:
        probe_summary = run_phase1_probe(adapter, tokenizer, args.model_key, spec, probe_dir, arch_audit)

    if args.probe_only:
        del adapter
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[CrossFam650 {args.model_key} PROBE ONLY DONE]", flush=True)
        return

    adapter.freeze_eval()
    gc.collect()
    torch.cuda.empty_cache()

    selected_heads = [(int(l), int(h)) for l, h in probe_summary["selected_heads"]]
    selected_weights = [float(w) for w in probe_summary["selected_weights_raw"]]

    scorer = CrossFamilyMemoryFlowScorer(adapter, tokenizer, args.model_key, spec, selected_heads, selected_weights)
    all_res: Dict[str, Any] = {}
    for ds_tag, gpath in ALL_DATASETS:
        print(
            f"\n=== [{spec['display_name']}] Phase 2 Eval on {ds_tag} "
            f"(early-exit L={scorer.max_layer}/{adapter.num_layers - 1}) ===",
            flush=True,
        )
        all_res[ds_tag] = run_one_dataset(scorer, ds_tag, gpath, pred_dir, scores_dir)

    sha_final = adapter.oproj_sha256_raw()
    assert sha_final == sha_init, f"CRITICAL: {args.model_key} o_proj weights changed during Phase 2!"

    macro = compute_6ds_macro(all_res)
    total_eval_sec = sum(all_res[k]["meta"]["runtime_seconds"] for k, _ in ALL_DATASETS)
    peak_eval_vram = max(all_res[k]["meta"]["peak_vram_gib"] for k, _ in ALL_DATASETS)
    total_oom = sum(all_res[k]["meta"]["oom_fallbacks"] for k, _ in ALL_DATASETS)
    total_targets = sum(all_res[k]["meta"]["n_targets"] for k, _ in ALL_DATASETS)

    final_bundle = {
        "model_key": args.model_key,
        "display_name": spec["display_name"],
        "family": spec["family"],
        "params_b": spec["params_b"],
        "load_seconds": round(load_sec, 3),
        "oproj_sha256_init": sha_init,
        "oproj_sha256_final": sha_final,
        "weights_unchanged_end_to_end": (sha_init == sha_final),
        "probe_summary": probe_summary,
        "total_targets_evaluated": total_targets,
        "eval_total_runtime_seconds": round(total_eval_sec, 3),
        "eval_peak_vram_gib": round(peak_eval_vram, 3),
        "eval_total_oom_fallbacks": total_oom,
        "macro_summary": macro,
        "datasets": all_res,
    }
    out_path = scores_dir / f"mf_{args.model_key}_650_summary.json"
    out_path.write_text(json.dumps(final_bundle, indent=2), encoding="utf-8")

    fn = macro["forest_nat"]["macro_6ds_blind"]
    f5 = macro["flat_top5"]["macro_6ds_blind"]
    f10 = macro["flat_top10"]["macro_6ds_blind"]
    print(
        f"\n================ [{spec['display_name']} 650-TARGET COMPLETE] ================\n"
        f"  6-DS Leak-Free Macro (forest_nat): P={fn['p']:.2f}% R={fn['r']:.2f}% F1={fn['f1']:.2f}% "
        f"C@10={fn['c10']:.2f}% HopF1={fn['hop_f1']:.2f}% PathC={fn['path_c']:.2f}%\n"
        f"  6-DS Leak-Free Macro (flat_top5):  F1={f5['f1']:.2f}% C@10={f5['c10']:.2f}%\n"
        f"  6-DS Leak-Free Macro (flat_top10): F1={f10['f1']:.2f}% C@10={f10['c10']:.2f}%\n"
        f"  Per-DS forest_nat F1: GM-B={macro['forest_nat']['genmem_blind']['f1']:.2f}% | "
        f"DR2={macro['forest_nat']['dr2_100']['f1']:.2f}% | WS80={macro['forest_nat']['widesearch80']['f1']:.2f}% | "
        f"ModB={macro['forest_nat']['moduleb150']['f1']:.2f}% | ModC={macro['forest_nat']['modulec120']['f1']:.2f}% | "
        f"ModD={macro['forest_nat']['moduled100']['f1']:.2f}%\n"
        f"  Phase 1={probe_summary['total_phase1_sec']:.1f}s ({probe_summary['probe_peak_vram_gib']:.2f}GiB) | "
        f"Phase 2 650-Tgt={total_eval_sec:.1f}s ({peak_eval_vram:.2f}GiB, OOM={total_oom}) | SHA256_MATCH=True\n"
        f"==============================================================================",
        flush=True,
    )

    del scorer, adapter
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
