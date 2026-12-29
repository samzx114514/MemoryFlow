#!/usr/bin/env python3
"""Table 3: Fixed-Workload System Efficiency & Multi-Target Amortization Ablation (Qwen2.5-7B-Instruct).

Strictly isolated under /data1/songzhengxing_intern_dccv2/mf_ablation_t2b_t3_20261219/.
Measures REAL GPU wall-clock latency (torch.cuda.synchronize()), peak VRAM (reset_peak_memory_stats()),
exact prefill counts, and exact Macro F1 across TWO complementary real workloads:

  Workload 3A (Real Multi-Target Multi-Call Benchmark):
    GenMem-100 (37 trajs, 100 gold targets, 20 shared calls)
    + DR2-Shared12 (all 12 DR2 trajs with shared target calls, 24 gold targets, 12 shared calls)
    = 49 trajectories, 124 real gold targets, 32 shared target calls (1K..55K+ context).
    Evaluates all 5 progressive configurations:
      1. Baseline (Naive Per-Target Full-28L / 784-Head, AT2 vectorized kernel, no reuse, B=1, post-hoc)
      2. + Sparse 5-Head + L22 Early-Exit (no reuse, B=1, post-hoc)
      3. + Same-Call Multi-Target Prefill Reuse (persistent per-call cache, B=1, post-hoc)
      4. + Independent Call Batching (exact dynamic BFS frontier length-bucketed Flash-SDPA, post-hoc)
         [also reports Intra-Trajectory Frontier Batching separately]
      5. + Execution-Analysis Async Pipeline Overlap (reports BOTH Total GPU Compute Time AND
         real measured Post-Delivery Wait Latency for final target calls + CPU Forest lookup)

  Workload 3B (Multi-Claim Full-Report Amortization Scaling):
    First 10 DR2 trajectories whose target report call has >= 20 output units (claims).
    Measures M in {1, 5, 10, 20} claims on the exact same report call (100% real GPU forwards,
    zero extrapolation) comparing:
      - Baseline (Per-Target Full-28L / 784-Head)
      - Sparse 5-Head + L22 Early-Exit (No Reuse)
      - MemoryFlow (Sparse 5-Head + L22 + Same-Call Prefill Reuse)
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

MAIN_SCRIPTS = Path("/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/scripts")
MAIN_DATA = Path("/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/data")

if str(MAIN_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(MAIN_SCRIPTS))

from mf_common import (  # type: ignore
    LEAF_SOURCE_TYPES,
    build_call_prompt_and_spans,
    check_gpu_idle_or_fail,
    compute_oproj_sha256,
    index_trajectory,
    load_dataset,
    make_yarn_rotary_emb,
    rank_score_dict,
    run_scorer,
    trace_forest,
)
from run_memoryflow_wave1 import (  # type: ignore
    BACKBONE_SPECS,
    apply_rotary_single,
    compute_head_source_matrix_indexed,
)

OUT_BASE = Path("/data1/songzhengxing_intern_dccv2/mf_ablation_t2b_t3_20261219")
BENCH_DIR = OUT_BASE / "bench"
PRED_DIR = OUT_BASE / "predictions"
SCORES_DIR = OUT_BASE / "scores"

MODEL_PATH = BACKBONE_SPECS["qwen25"]["model_path"]
AT2_WEIGHTS_PATH = "/data1/songzhengxing_intern_dccv2/mf_baselines_20261212/cache/at2-qwen2.5-7b-instruct/score_estimator.pt"

M2_PARAMS = dict(
    hop_top_k=8,
    hop_rel_floor=0.25,
    max_depth=12,
    leaf_top_k=10,
    leaf_cum_mass=0.90,
    leaf_rel_max=0.10,
    min_branch_mass=0.01,
)


def sync_time() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


class UnifiedBenchEngine:
    """Single loaded Qwen2.5-7B-Instruct model supporting all 5 progressive configurations fairly."""

    def __init__(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.models.qwen2.modeling_qwen2 import repeat_kv

        self.repeat_kv = repeat_kv
        self.native_max_pos = 32768
        spec = BACKBONE_SPECS["qwen25"]
        self.mf_heads: List[Tuple[int, int]] = list(spec["heads"])
        self.mf_max_layer = max(l for l, _ in self.mf_heads)
        w = np.asarray(spec["weights"], dtype=np.float64)
        self.mf_head_weights: Dict[Tuple[int, int], float] = {
            lh: float(w[i] / w.sum()) for i, lh in enumerate(self.mf_heads)
        }
        self.mf_heads_by_layer: Dict[int, List[int]] = defaultdict(list)
        for l, h in self.mf_heads:
            self.mf_heads_by_layer[l].append(h)

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True, use_fast=True)
        self.pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                MODEL_PATH,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .to("cuda")
            .eval()
        )
        self.model.requires_grad_(False)
        self.sha256_before = compute_oproj_sha256(self.model)

        ckpt = torch.load(AT2_WEIGHTS_PATH, map_location="cpu", weights_only=False)
        self.num_layers = len(self.model.model.layers)
        self.num_heads = self.model.config.num_attention_heads
        self.num_kv_heads = self.model.config.num_key_value_heads
        self.head_dim = self.model.model.layers[0].self_attn.head_dim
        self.group_size = self.num_heads // self.num_kv_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.at2_head_weights = ckpt["state_dict"]["linear.weight"].view(self.num_layers, self.num_heads).float().to("cuda")

        self.native_rotary_emb = self.model.model.rotary_emb
        self.yarn_rotary_emb = make_yarn_rotary_emb(self.model, factor=4.0, max_pos=131072, orig_max_pos=32768)
        self.load_seconds = time.perf_counter() - t0
        self.prompt_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def get_built(self, traj: Dict[str, Any], call_id: str, unit_map: Dict[str, Any], call_map: Dict[str, Any]) -> Dict[str, Any]:
        key = (traj["trajectory_id"], call_id)
        if key not in self.prompt_cache:
            self.prompt_cache[key] = build_call_prompt_and_spans(traj, call_id, unit_map, call_map, self.tokenizer)
        return self.prompt_cache[key]

    def prepare_call_inputs(
        self,
        built: Dict[str, Any],
        only_uids: Optional[Set[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        input_ids = built["input_ids"]
        vis_ids = built["visible_unit_ids"]
        src_ranges = built["source_token_ranges"]
        out_ranges = built["output_token_ranges"]
        if not vis_ids:
            return None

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
            return {
                "empty": True,
                "target_uids": target_uids,
                "vis_ids": vis_ids,
                "uid_row_slices": uid_row_slices,
            }

        eff_len = max(q_pos_list) + 1
        trunc_ids = input_ids[:eff_len]
        left = np.array([min(src_ranges[u][0], eff_len) for u in vis_ids], dtype=np.int64)
        right = np.array([min(src_ranges[u][1], eff_len) for u in vis_ids], dtype=np.int64)
        return {
            "empty": False,
            "trunc_ids": trunc_ids,
            "eff_len": eff_len,
            "q_pos_list": q_pos_list,
            "left": left,
            "right": right,
            "vis_ids": vis_ids,
            "target_uids": target_uids,
            "uid_row_slices": uid_row_slices,
            "use_yarn": eff_len > self.native_max_pos,
        }

    # --- Kernel A: Full 28-Layer / 784-Head (exact AT2 Wave 1 fast vectorized kernel) ---
    def run_full28_784h_single(self, prep: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, float]], float]:
        if prep["empty"]:
            return {u: {su: 0.0 for su in prep["vis_ids"]} for u in prep["target_uids"]}, 0.0

        trunc_ids = prep["trunc_ids"]
        eff_len = prep["eff_len"]
        q_pos_list = prep["q_pos_list"]
        num_q = len(q_pos_list)
        left = prep["left"]
        right = prep["right"]
        use_yarn = prep["use_yarn"]
        q_chunk_size = 16 if eff_len > 32768 else (32 if eff_len > 16384 else 64)

        t0 = sync_time()
        inp = torch.tensor([trunc_ids], dtype=torch.long, device="cuda")
        q_pos_t = torch.tensor(q_pos_list, dtype=torch.long, device="cuda")
        left_t = torch.as_tensor(left, dtype=torch.long, device="cuda")
        right_t = torch.as_tensor(right, dtype=torch.long, device="cuda")
        acc_src = torch.zeros((num_q, len(left)), dtype=torch.float32, device="cuda")
        k_abs = torch.arange(0, eff_len, device="cuda")[None, :]
        rot_emb = self.yarn_rotary_emb if use_yarn else self.native_rotary_emb

        try:
            with torch.inference_mode():
                hs = self.model.model.embed_tokens(inp)
                pos_ids = torch.arange(eff_len, device="cuda").unsqueeze(0)
                pe = rot_emb(hs, pos_ids)
                cos, sin = pe
                min_val = torch.finfo(hs.dtype).min

                for l_idx in range(self.num_layers):
                    layer = self.model.model.layers[l_idx]
                    attn_mod = layer.self_attn
                    normed = layer.input_layernorm(hs)

                    q_hs = normed[:, q_pos_t, :]
                    q = attn_mod.q_proj(q_hs).view(1, num_q, self.num_heads, self.head_dim).transpose(1, 2)
                    k = attn_mod.k_proj(normed).view(1, eff_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                    q = apply_rotary_single(q, cos[:, q_pos_t, :], sin[:, q_pos_t, :])
                    k = apply_rotary_single(k, cos, sin)
                    k = self.repeat_kv(k, attn_mod.num_key_value_groups)
                    k_t = k.transpose(2, 3)

                    w_l = self.at2_head_weights[l_idx]
                    for c0 in range(0, num_q, q_chunk_size):
                        c1 = min(c0 + q_chunk_size, num_q)
                        q_chunk = q[:, :, c0:c1, :]
                        logits = torch.matmul(q_chunk, k_t) * self.scale
                        q_abs = q_pos_t[c0:c1][:, None]
                        logits.masked_fill_((k_abs > q_abs)[None, None, :, :], min_val)
                        probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
                        probs_bf16 = probs[0].to(self.model.dtype).float()
                        weighted_chunk = torch.einsum("h,htk->tk", w_l, probs_bf16)
                        prefix = torch.zeros((c1 - c0, eff_len + 1), dtype=torch.float32, device="cuda")
                        prefix[:, 1:] = torch.cumsum(weighted_chunk, dim=-1)
                        acc_src[c0:c1] += prefix[:, right_t] - prefix[:, left_t]
                        del logits, probs, probs_bf16, weighted_chunk, prefix

                    del normed, q_hs, q, k, k_t
                    if l_idx < self.num_layers - 1:
                        out = layer(hs, attention_mask=None, position_ids=pos_ids, position_embeddings=pe, use_cache=False)
                        hs = out[0] if isinstance(out, tuple) else out

                agg_mat = acc_src.cpu().numpy()
                del hs, pos_ids, pe, cos, sin
        finally:
            del inp, q_pos_t, left_t, right_t, acc_src, k_abs
        gpu_dt = sync_time() - t0

        vis_ids = prep["vis_ids"]
        res: Dict[str, Dict[str, float]] = {}
        for u in prep["target_uids"]:
            r0, r1 = prep["uid_row_slices"][u]
            if r1 <= r0:
                res[u] = {su: 0.0 for su in vis_ids}
            else:
                mv = agg_mat[r0:r1].mean(axis=0)
                res[u] = {vis_ids[i]: float(mv[i]) for i in range(len(vis_ids))}
        return res, gpu_dt

    # --- Kernel B: Sparse 5-Head + L22 Early-Exit (Single Call B=1) ---
    def run_sparse5_l22_single(self, prep: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, float]], float]:
        if prep["empty"]:
            return {u: {su: 0.0 for su in prep["vis_ids"]} for u in prep["target_uids"]}, 0.0

        trunc_ids = prep["trunc_ids"]
        eff_len = prep["eff_len"]
        q_pos_list = prep["q_pos_list"]
        left = prep["left"]
        right = prep["right"]
        use_yarn = prep["use_yarn"]
        chunk_size = 64 if eff_len > 32768 else 128

        t0 = sync_time()
        inp = torch.tensor([trunc_ids], dtype=torch.long, device="cuda")
        q_pos_t = torch.tensor(q_pos_list, dtype=torch.long, device="cuda")
        left_t = torch.as_tensor(left, dtype=torch.long, device="cuda")
        right_t = torch.as_tensor(right, dtype=torch.long, device="cuda")
        rot_emb = self.yarn_rotary_emb if use_yarn else self.native_rotary_emb
        per_head: Dict[Tuple[int, int], np.ndarray] = {}

        try:
            with torch.inference_mode():
                hs = self.model.model.embed_tokens(inp)
                pos_ids = torch.arange(eff_len, device="cuda").unsqueeze(0)
                pe = rot_emb(hs, pos_ids)
                cos, sin = pe

                for l_idx in range(self.mf_max_layer + 1):
                    layer = self.model.model.layers[l_idx]
                    if l_idx in self.mf_heads_by_layer:
                        normed = layer.input_layernorm(hs)
                        attn_mod = layer.self_attn
                        q_hs = normed[:, q_pos_t, :]
                        q_raw = attn_mod.q_proj(q_hs).view(1, q_pos_t.shape[0], -1, attn_mod.head_dim)
                        k_raw = attn_mod.k_proj(normed).view(1, eff_len, -1, attn_mod.head_dim)
                        q = apply_rotary_single(q_raw.transpose(1, 2), cos[:, q_pos_t, :], sin[:, q_pos_t, :])
                        k = apply_rotary_single(k_raw.transpose(1, 2), cos, sin)
                        scale = getattr(attn_mod, "scaling", self.scale)

                        for h in self.mf_heads_by_layer[l_idx]:
                            kvh = h // self.group_size
                            per_head[(l_idx, h)] = compute_head_source_matrix_indexed(
                                q[0, h].to(torch.float32), k[0, kvh].to(torch.float32),
                                q_pos_t, left_t, right_t, scale, chunk_size=chunk_size
                            )
                        del normed, q_hs, q_raw, k_raw, q, k

                    if l_idx < self.mf_max_layer:
                        out = layer(hs, attention_mask=None, position_ids=pos_ids, position_embeddings=pe, use_cache=False)
                        hs = out[0] if isinstance(out, tuple) else out
                del hs, pos_ids, pe, cos, sin
        finally:
            del inp, q_pos_t, left_t, right_t
        gpu_dt = sync_time() - t0

        vis_ids = prep["vis_ids"]
        agg_mat = np.zeros((len(q_pos_list), len(vis_ids)), dtype=np.float64)
        for lh in self.mf_heads:
            agg_mat += self.mf_head_weights[lh] * per_head[lh].astype(np.float64)
        res: Dict[str, Dict[str, float]] = {}
        for u in prep["target_uids"]:
            r0, r1 = prep["uid_row_slices"][u]
            if r1 <= r0:
                res[u] = {su: 0.0 for su in vis_ids}
            else:
                mv = agg_mat[r0:r1].mean(axis=0)
                res[u] = {vis_ids[i]: float(mv[i]) for i in range(len(vis_ids))}
        return res, gpu_dt

    # --- Kernel C: Sparse 5-Head + L22 Early-Exit (Batched Right-Padded Flash-SDPA) ---
    def run_sparse5_l22_batch(self, preps: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Dict[str, float]]], float]:
        if len(preps) == 1:
            r, dt = self.run_sparse5_l22_single(preps[0])
            return [r], dt

        B = len(preps)
        eff_lens = [p["eff_len"] for p in preps]
        max_len = max(eff_lens)
        use_yarn = any(p["use_yarn"] for p in preps)
        assert all(p["use_yarn"] == use_yarn for p in preps), "Never mix native RoPE and YaRN in one batch!"

        t0 = sync_time()
        inp = torch.full((B, max_len), self.pad_token_id, dtype=torch.long, device="cuda")
        for b, p in enumerate(preps):
            inp[b, : p["eff_len"]] = torch.tensor(p["trunc_ids"], dtype=torch.long, device="cuda")

        q_pos_ts = [torch.tensor(p["q_pos_list"], dtype=torch.long, device="cuda") for p in preps]
        left_ts = [torch.as_tensor(p["left"], dtype=torch.long, device="cuda") for p in preps]
        right_ts = [torch.as_tensor(p["right"], dtype=torch.long, device="cuda") for p in preps]
        rot_emb = self.yarn_rotary_emb if use_yarn else self.native_rotary_emb
        per_head_batch: List[Dict[Tuple[int, int], np.ndarray]] = [{} for _ in range(B)]

        try:
            with torch.inference_mode():
                hs = self.model.model.embed_tokens(inp)
                pos_ids = torch.arange(max_len, device="cuda").unsqueeze(0).expand(B, -1)
                pe = rot_emb(hs, pos_ids)
                cos, sin = pe

                for l_idx in range(self.mf_max_layer + 1):
                    layer = self.model.model.layers[l_idx]
                    if l_idx in self.mf_heads_by_layer:
                        normed = layer.input_layernorm(hs)
                        attn_mod = layer.self_attn
                        scale = getattr(attn_mod, "scaling", self.scale)
                        # Project K once for the entire batch (fast GEMM!), slice per item
                        k_all_b = attn_mod.k_proj(normed).view(B, max_len, -1, attn_mod.head_dim)
                        k_rot_b = apply_rotary_single(k_all_b.transpose(1, 2), cos, sin)
                        for b in range(B):
                            elen = eff_lens[b]
                            qp = q_pos_ts[b]
                            q_hs = normed[b : b + 1, qp, :]
                            q_raw = attn_mod.q_proj(q_hs).view(1, qp.shape[0], -1, attn_mod.head_dim)
                            q_rot = apply_rotary_single(q_raw.transpose(1, 2), cos[b : b + 1, qp, :], sin[b : b + 1, qp, :])
                            chunk_size = 64 if elen > 32768 else 128
                            for h in self.mf_heads_by_layer[l_idx]:
                                kvh = h // self.group_size
                                per_head_batch[b][(l_idx, h)] = compute_head_source_matrix_indexed(
                                    q_rot[0, h].to(torch.float32),
                                    k_rot_b[b, kvh, :elen].to(torch.float32),
                                    qp, left_ts[b], right_ts[b], scale, chunk_size=chunk_size
                                )
                            del q_hs, q_raw, q_rot
                        del normed, k_all_b, k_rot_b

                    if l_idx < self.mf_max_layer:
                        # Right-padded causal attention_mask=None -> pure Flash-SDPA, strictly causal!
                        out = layer(hs, attention_mask=None, position_ids=pos_ids, position_embeddings=pe, use_cache=False)
                        hs = out[0] if isinstance(out, tuple) else out
                del hs, pos_ids, pe, cos, sin
        finally:
            del inp, q_pos_ts, left_ts, right_ts
        gpu_dt = sync_time() - t0

        outputs: List[Dict[str, Dict[str, float]]] = []
        for b, p in enumerate(preps):
            vis_ids = p["vis_ids"]
            agg_mat = np.zeros((len(p["q_pos_list"]), len(vis_ids)), dtype=np.float64)
            for lh in self.mf_heads:
                agg_mat += self.mf_head_weights[lh] * per_head_batch[b][lh].astype(np.float64)
            res: Dict[str, Dict[str, float]] = {}
            for u in p["target_uids"]:
                r0, r1 = p["uid_row_slices"][u]
                if r1 <= r0:
                    res[u] = {su: 0.0 for su in vis_ids}
                else:
                    mv = agg_mat[r0:r1].mean(axis=0)
                    res[u] = {vis_ids[i]: float(mv[i]) for i in range(len(vis_ids))}
            outputs.append(res)
        return outputs, gpu_dt


def form_length_buckets(items: List[Tuple[Any, Dict[str, Any]]]) -> List[List[Tuple[Any, Dict[str, Any]]]]:
    """Group independent call items into tight length buckets (ratio <= 1.25, same RoPE regime)."""
    non_empty = [(k, p) for k, p in items if not p["empty"]]
    non_empty.sort(key=lambda kp: kp[1]["eff_len"])
    batches: List[List[Tuple[Any, Dict[str, Any]]]] = []
    cur: List[Tuple[Any, Dict[str, Any]]] = []
    for k, p in non_empty:
        elen = p["eff_len"]
        if elen <= 4096:
            max_b = 8
        elif elen <= 8192:
            max_b = 4
        elif elen <= 16384:
            max_b = 2
        else:
            max_b = 1
        if not cur:
            cur = [(k, p)]
        else:
            min_l = cur[0][1]["eff_len"]
            same_yarn = (cur[0][1]["use_yarn"] == p["use_yarn"])
            if len(cur) < max_b and same_yarn and (elen / max(min_l, 1)) <= 1.25:
                cur.append((k, p))
            else:
                batches.append(cur)
                cur = [(k, p)]
    if cur:
        batches.append(cur)
    return batches


def build_workload_3a() -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    gm = load_dataset(MAIN_DATA / "genmem_100_gold_v1.json")
    dr2 = load_dataset(MAIN_DATA / "dr2_100_gold_v1.json")
    dr2_shared_trajs = []
    for tr in dr2["trajectories"]:
        by_c = Counter(t["call_id"] for t in tr["targets"])
        if any(v >= 2 for v in by_c.values()):
            dr2_shared_trajs.append(tr)
    assert len(dr2_shared_trajs) == 12
    combined_trajs = list(gm["trajectories"]) + list(dr2_shared_trajs)
    dr2_shared_gold = {"trajectories": dr2_shared_trajs}
    return combined_trajs, gm, dr2_shared_gold


def score_workload_3a(preds: List[Dict[str, Any]], gm_gold: Dict[str, Any], dr2_shared_gold: Dict[str, Any], tag: str) -> Dict[str, float]:
    import score_module_a  # type: ignore
    pred_obj = {"predictions": preds}
    gm_blind_gold = load_dataset(MAIN_DATA / "genmem_blind_gold_v1.json")
    r_gm = score_module_a.evaluate(gm_gold, pred_obj)
    r_gb = score_module_a.evaluate(gm_blind_gold, pred_obj)
    r_dr = score_module_a.evaluate(dr2_shared_gold, pred_obj)
    out = {
        "genmem100_f1": round(r_gm["final_metrics"]["overall_supported"]["macro_f1"] * 100.0, 2),
        "genmem_blind_f1": round(r_gb["final_metrics"]["overall_supported"]["macro_f1"] * 100.0, 2),
        "dr2_shared12_f1": round(r_dr["final_metrics"]["overall_supported"]["macro_f1"] * 100.0, 2),
        "workload_macro_f1": round(
            0.5 * (r_gm["final_metrics"]["overall_supported"]["macro_f1"] + r_dr["final_metrics"]["overall_supported"]["macro_f1"]) * 100.0,
            2,
        ),
        "workload_blind_macro_f1": round(
            0.5 * (r_gb["final_metrics"]["overall_supported"]["macro_f1"] + r_dr["final_metrics"]["overall_supported"]["macro_f1"]) * 100.0,
            2,
        ),
    }
    print(f"  [Score {tag}] GM100={out['genmem100_f1']:.2f}% GB={out['genmem_blind_f1']:.2f}% DR2-S12={out['dr2_shared12_f1']:.2f}% | 2-DS Macro F1={out['workload_macro_f1']:.2f}%", flush=True)
    return out


def verify_batch_equivalence(engine: UnifiedBenchEngine, trajs: List[Dict[str, Any]]) -> float:
    """Verify right-padded B=4 Flash-SDPA matches B=1 within bfloat16 rounding (<5e-3)."""
    test_preps = []
    for tr in trajs:
        umap, cmap, _ = index_trajectory(tr)
        for t in tr["targets"][:1]:
            built = engine.get_built(tr, t["call_id"], umap, cmap)
            prep = engine.prepare_call_inputs(built, only_uids={t["unit_id"]})
            if prep and not prep["empty"] and 500 <= prep["eff_len"] <= 4000:
                test_preps.append(prep)
                break
        if len(test_preps) >= 4:
            break
    singles = [engine.run_sparse5_l22_single(p)[0] for p in test_preps]
    batched, _ = engine.run_sparse5_l22_batch(test_preps)
    max_diff = 0.0
    for s_res, b_res in zip(singles, batched):
        for u in s_res:
            for su, sv in s_res[u].items():
                max_diff = max(max_diff, abs(sv - b_res[u][su]))
    print(f"[Batch Equivalence Check] B=4 right-padded Flash-SDPA vs B=1: max_abs_diff = {max_diff:.6e}", flush=True)
    assert max_diff < 5e-3, f"Batch mismatch too large: {max_diff}"
    return max_diff


def run_config_naive_per_target(
    engine: UnifiedBenchEngine,
    trajs: List[Dict[str, Any]],
    mode: str,  # "full28_784h" or "sparse5_l22"
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    preds = []
    gpu_time = 0.0
    prefills = 0
    total_tokens = 0
    t_wall0 = sync_time()

    for ti, traj in enumerate(trajs, 1):
        unit_map, call_map, unit_to_call = index_trajectory(traj)
        referenced_calls: Set[str] = {
            unit_to_call[u]
            for c in traj.get("calls", [])
            for u in c.get("visible_unit_ids", [])
            if u in unit_to_call
        }

        for target in traj.get("targets", []):
            tid = target["target_id"]
            cid = target["call_id"]
            uid = target["unit_id"]
            # Fresh per-target cache (NO reuse across targets in same call or trajectory!)
            per_target_cache: Dict[str, Dict[str, Dict[str, float]]] = {}

            def local_fn(dst_uid: str, dst_cid: str) -> Dict[str, float]:
                nonlocal gpu_time, prefills, total_tokens
                if dst_cid in per_target_cache:
                    return per_target_cache[dst_cid].get(dst_uid, {})
                built = engine.get_built(traj, dst_cid, unit_map, call_map)
                only_u = {uid} if (dst_cid == cid and dst_cid not in referenced_calls) else None
                prep = engine.prepare_call_inputs(built, only_uids=only_u)
                if prep is None:
                    per_target_cache[dst_cid] = {}
                    return {}
                if mode == "full28_784h":
                    res, dt = engine.run_full28_784h_single(prep)
                else:
                    res, dt = engine.run_sparse5_l22_single(prep)
                if not prep["empty"]:
                    prefills += 1
                    total_tokens += prep["eff_len"]
                    gpu_time += dt
                per_target_cache[dst_cid] = res
                return res.get(dst_uid, {})

            tr = trace_forest(uid, cid, unit_map, unit_to_call, local_fn, **M2_PARAMS)
            preds.append({
                "target_id": tid,
                "is_supported": True,
                "final_predicted_sources": tr["final_predicted_sources"],
                "intermediate_predicted_hops": tr["intermediate_predicted_hops"],
            })

        if ti % 10 == 0 or ti == len(trajs):
            print(f"  [{mode} no-reuse] {ti}/{len(trajs)} trajs | prefills={prefills} gpu={gpu_time:.1f}s wall={sync_time()-t_wall0:.1f}s peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB", flush=True)

    wall_s = sync_time() - t_wall0
    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    return preds, {
        "prefills": prefills,
        "total_tokens": total_tokens,
        "gpu_compute_s": round(gpu_time, 3),
        "wall_clock_s": round(wall_s, 3),
        "post_delivery_wait_s": round(wall_s, 3),
        "peak_vram_gib": round(peak_gib, 3),
    }


def run_config3_reuse(
    engine: UnifiedBenchEngine,
    trajs: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[Tuple[str, str], float], Dict[Tuple[str, str], Dict[str, Dict[str, float]]]]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    preds = []
    gpu_time = 0.0
    prefills = 0
    total_tokens = 0
    call_gpu_times: Dict[Tuple[str, str], float] = {}
    full_call_cache: Dict[Tuple[str, str], Dict[str, Dict[str, float]]] = {}
    t_wall0 = sync_time()

    for ti, traj in enumerate(trajs, 1):
        tid_traj = traj["trajectory_id"]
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
                nonlocal gpu_time, prefills, total_tokens
                ckey = (tid_traj, dst_cid)
                if ckey in full_call_cache:
                    return full_call_cache[ckey].get(dst_uid, {})
                built = engine.get_built(traj, dst_cid, unit_map, call_map)
                is_tgt = dst_cid in targets_by_call
                only_u = targets_by_call[dst_cid] if (is_tgt and dst_cid not in referenced_calls) else None
                prep = engine.prepare_call_inputs(built, only_uids=only_u)
                if prep is None:
                    full_call_cache[ckey] = {}
                    call_gpu_times[ckey] = 0.0
                    return {}
                res, dt = engine.run_sparse5_l22_single(prep)
                if not prep["empty"]:
                    prefills += 1
                    total_tokens += prep["eff_len"]
                    gpu_time += dt
                call_gpu_times[ckey] = dt
                full_call_cache[ckey] = res
                return res.get(dst_uid, {})

            tr = trace_forest(uid, cid, unit_map, unit_to_call, local_fn, **M2_PARAMS)
            preds.append({
                "target_id": tid,
                "is_supported": True,
                "final_predicted_sources": tr["final_predicted_sources"],
                "intermediate_predicted_hops": tr["intermediate_predicted_hops"],
            })

        if ti % 10 == 0 or ti == len(trajs):
            print(f"  [Config 3 reuse B=1] {ti}/{len(trajs)} trajs | prefills={prefills} gpu={gpu_time:.1f}s wall={sync_time()-t_wall0:.1f}s peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB", flush=True)

    wall_s = sync_time() - t_wall0
    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    return preds, {
        "prefills": prefills,
        "total_tokens": total_tokens,
        "gpu_compute_s": round(gpu_time, 3),
        "wall_clock_s": round(wall_s, 3),
        "post_delivery_wait_s": round(wall_s, 3),
        "peak_vram_gib": round(peak_gib, 3),
    }, call_gpu_times, full_call_cache


def run_config4_batched_frontier(
    engine: UnifiedBenchEngine,
    trajs: List[Dict[str, Any]],
    intra_traj_only: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Exact Dynamic BFS Frontier Length-Bucketed Batching (zero oracle!)."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    gpu_time = 0.0
    batch_forwards = 0
    unique_calls_scored = 0
    total_tokens = 0
    batch_sizes_used: List[int] = []
    t_wall0 = sync_time()

    def process_group(group_trajs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        nonlocal gpu_time, batch_forwards, unique_calls_scored, total_tokens
        traj_ctx = {}
        call_cache: Dict[Tuple[str, str], Dict[str, Dict[str, float]]] = {}
        # Active target BFS states
        states = []
        for tr in group_trajs:
            tid_tr = tr["trajectory_id"]
            umap, cmap, u2c = index_trajectory(tr)
            ref_calls = {u2c[u] for c in tr["calls"] for u in c.get("visible_unit_ids", []) if u in u2c}
            t_by_c: Dict[str, Set[str]] = defaultdict(set)
            for t in tr["targets"]:
                t_by_c[t["call_id"]].add(t["unit_id"])
            traj_ctx[tid_tr] = (tr, umap, cmap, u2c, ref_calls, t_by_c)
            for t in tr["targets"]:
                states.append({
                    "traj_id": tid_tr,
                    "target_id": t["target_id"],
                    "frontier": [(t["unit_id"], t["call_id"], 1.0, 0)],
                    "expanded": set(),
                    "leaf_scores": {},
                    "hops": [],
                })

        while True:
            # 1. Collect all unique uncached calls needed by the current BFS frontier across active states
            needed_keys: Set[Tuple[str, str]] = set()
            any_frontier = False
            for st in states:
                if st["frontier"]:
                    any_frontier = True
                    for dst_uid, dst_cid, mass, depth in st["frontier"]:
                        if dst_uid in st["expanded"] or depth >= M2_PARAMS["max_depth"] or (depth > 0 and mass < M2_PARAMS["min_branch_mass"]):
                            continue
                        ckey = (st["traj_id"], dst_cid)
                        if ckey not in call_cache:
                            needed_keys.add(ckey)
            if not any_frontier:
                break

            # 2. Batch and execute all independent calls in needed_keys!
            if needed_keys:
                prep_items = []
                for tid_tr, dst_cid in sorted(needed_keys):
                    tr, umap, cmap, u2c, ref_calls, t_by_c = traj_ctx[tid_tr]
                    built = engine.get_built(tr, dst_cid, umap, cmap)
                    is_tgt = dst_cid in t_by_c
                    only_u = t_by_c[dst_cid] if (is_tgt and dst_cid not in ref_calls) else None
                    prep = engine.prepare_call_inputs(built, only_uids=only_u)
                    if prep is None:
                        call_cache[(tid_tr, dst_cid)] = {}
                    elif prep["empty"]:
                        call_cache[(tid_tr, dst_cid)] = {u: {su: 0.0 for su in prep["vis_ids"]} for u in prep["target_uids"]}
                    else:
                        prep_items.append(((tid_tr, dst_cid), prep))

                buckets = form_length_buckets(prep_items)
                for b_items in buckets:
                    b_keys = [k for k, _ in b_items]
                    b_preps = [p for _, p in b_items]
                    outs, dt = engine.run_sparse5_l22_batch(b_preps)
                    gpu_time += dt
                    batch_forwards += 1
                    batch_sizes_used.append(len(b_preps))
                    unique_calls_scored += len(b_preps)
                    total_tokens += sum(p["eff_len"] for p in b_preps)
                    for ck, out_res in zip(b_keys, outs):
                        call_cache[ck] = out_res

            # 3. Advance BFS by one exact level using cached scores (exact match to trace_forest!)
            for st in states:
                if not st["frontier"]:
                    continue
                _, umap, _, u2c, _, _ = traj_ctx[st["traj_id"]]
                next_frontier = []
                for dst_uid, dst_cid, mass, depth in st["frontier"]:
                    if dst_uid in st["expanded"] or depth >= M2_PARAMS["max_depth"] or (depth > 0 and mass < M2_PARAMS["min_branch_mass"]):
                        continue
                    st["expanded"].add(dst_uid)
                    raw_scores = call_cache.get((st["traj_id"], dst_cid), {}).get(dst_uid, {})
                    pos_items = [(u, max(0.0, float(s))) for u, s in raw_scores.items() if u != dst_uid and math.isfinite(float(s))]
                    pos_items = [(u, s) for u, s in pos_items if s > 0.0]
                    if not pos_items:
                        finite = [(u, float(s)) for u, s in raw_scores.items() if u != dst_uid and math.isfinite(float(s))]
                        if not finite:
                            continue
                        finite.sort(key=lambda kv: (-kv[1], kv[0]))
                        top_f = finite[: M2_PARAMS["hop_top_k"]]
                        mn = min(s for _, s in top_f)
                        pos_items = [(u, s - mn + 1e-6) for u, s in top_f]
                    pos_items.sort(key=lambda kv: (-kv[1], kv[0]))
                    top_score = pos_items[0][1]
                    selected = [(u, s) for u, s in pos_items[: M2_PARAMS["hop_top_k"]] if s >= M2_PARAMS["hop_rel_floor"] * top_score]
                    if not selected:
                        selected = pos_items[:1]
                    denom = sum(s for _, s in selected)
                    norm_edges = [(u, s / denom) for u, s in selected]
                    st["hops"].append({
                        "dst_unit_id": dst_uid,
                        "dst_call_id": dst_cid,
                        "predicted_sources": [{"unit_id": u, "score": round(w, 6)} for u, w in norm_edges],
                    })
                    for src_uid, w in norm_edges:
                        u_obj = umap.get(src_uid)
                        if u_obj is None:
                            continue
                        contrib = mass * w
                        if u_obj.get("source_type") in LEAF_SOURCE_TYPES:
                            st["leaf_scores"][src_uid] = st["leaf_scores"].get(src_uid, 0.0) + contrib
                        else:
                            src_cid = u2c.get(src_uid)
                            if src_cid is not None and src_uid not in st["expanded"]:
                                next_frontier.append((src_uid, src_cid, contrib, depth + 1))
                st["frontier"] = next_frontier

        # Finalize leaf pruning (exact match to trace_forest!)
        group_preds = []
        for st in states:
            ranked_leaves = rank_score_dict(st["leaf_scores"])
            if ranked_leaves:
                total = sum(s for _, s in ranked_leaves)
                top_s = ranked_leaves[0][1]
                kept = []
                cum = 0.0
                for u, s in ranked_leaves[: M2_PARAMS["leaf_top_k"]]:
                    if kept and s < M2_PARAMS["leaf_rel_max"] * top_s:
                        continue
                    kept.append((u, s))
                    cum += s / max(total, 1e-12)
                    if cum >= M2_PARAMS["leaf_cum_mass"]:
                        break
                final_ranked = kept
            else:
                final_ranked = []
            group_preds.append({
                "target_id": st["target_id"],
                "is_supported": True,
                "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in final_ranked],
                "intermediate_predicted_hops": st["hops"],
            })
        return group_preds

    if intra_traj_only:
        preds = []
        for tr in trajs:
            preds.extend(process_group([tr]))
    else:
        preds = process_group(trajs)

    wall_s = sync_time() - t_wall0
    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    avg_bs = sum(batch_sizes_used) / max(len(batch_sizes_used), 1)
    max_bs = max(batch_sizes_used) if batch_sizes_used else 1
    label = "Config 4b (Intra-Traj Batching)" if intra_traj_only else "Config 4 (Workload Call Batching)"
    print(f"  [{label}] calls={unique_calls_scored} batches={batch_forwards} avgB={avg_bs:.2f} maxB={max_bs} gpu={gpu_time:.1f}s wall={wall_s:.1f}s peak={peak_gib:.2f}GiB", flush=True)
    return preds, {
        "prefills": batch_forwards,
        "unique_calls_scored": unique_calls_scored,
        "avg_batch_size": round(avg_bs, 2),
        "max_batch_size": max_bs,
        "total_tokens": total_tokens,
        "gpu_compute_s": round(gpu_time, 3),
        "wall_clock_s": round(wall_s, 3),
        "post_delivery_wait_s": round(wall_s, 3),
        "peak_vram_gib": round(peak_gib, 3),
    }


def run_config5_async_pipeline(
    engine: UnifiedBenchEngine,
    trajs: List[Dict[str, Any]],
    c3_call_cache: Dict[Tuple[str, str], Dict[str, Dict[str, float]]],
    c3_call_gpu_times: Dict[Tuple[str, str], float],
    c3_total_gpu_s: float,
    c4_total_gpu_s: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Measure exact real Post-Delivery Wait Latency when earlier calls c_1..c_{T-1} are already
    analyzed asynchronously during Agent execution, so ONLY the target delivery call c_T + CPU Forest
    runs synchronously upon delivery!"""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    preds = []
    per_traj_wait_s: List[float] = []
    per_traj_wait_gm: List[float] = []
    per_traj_wait_dr2: List[float] = []
    per_delivery_call_wait_s: List[float] = []
    per_inter_call_times: List[float] = []
    sync_gpu_s = 0.0
    sync_prefills = 0
    t_wait_total = 0.0

    for traj in trajs:
        tid_tr = traj["trajectory_id"]
        is_dr2 = tid_tr.startswith("sp2::")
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

        # Earlier intermediate calls (not target calls) were already analyzed asynchronously!
        async_cache: Dict[str, Dict[str, Dict[str, float]]] = {}
        for (k_tr, k_cid), val in c3_call_cache.items():
            if k_tr == tid_tr and k_cid not in targets_by_call:
                async_cache[k_cid] = val
                per_inter_call_times.append(c3_call_gpu_times.get((k_tr, k_cid), 0.0))

        # Now measure REAL synchronous Post-Delivery Wait for this trajectory:
        # Analyze ONLY the delivery target call(s) on GPU + run CPU Forest lookup!
        t0_traj = sync_time()
        delivery_cache: Dict[str, Dict[str, Dict[str, float]]] = {}
        for dst_cid in sorted(targets_by_call.keys()):
            built = engine.get_built(traj, dst_cid, unit_map, call_map)
            only_u = targets_by_call[dst_cid] if dst_cid not in referenced_calls else None
            prep = engine.prepare_call_inputs(built, only_uids=only_u)
            if prep is None:
                delivery_cache[dst_cid] = {}
            else:
                res, dt = engine.run_sparse5_l22_single(prep)
                if not prep["empty"]:
                    sync_prefills += 1
                    sync_gpu_s += dt
                    per_delivery_call_wait_s.append(dt)
                delivery_cache[dst_cid] = res

        for target in traj.get("targets", []):
            tid = target["target_id"]
            cid = target["call_id"]
            uid = target["unit_id"]

            def local_fn(dst_uid: str, dst_cid: str) -> Dict[str, float]:
                if dst_cid in delivery_cache:
                    return delivery_cache[dst_cid].get(dst_uid, {})
                return async_cache.get(dst_cid, {}).get(dst_uid, {})

            tr = trace_forest(uid, cid, unit_map, unit_to_call, local_fn, **M2_PARAMS)
            preds.append({
                "target_id": tid,
                "is_supported": True,
                "final_predicted_sources": tr["final_predicted_sources"],
                "intermediate_predicted_hops": tr["intermediate_predicted_hops"],
            })

        dt_traj = sync_time() - t0_traj
        per_traj_wait_s.append(dt_traj)
        if is_dr2:
            per_traj_wait_dr2.append(dt_traj)
        else:
            per_traj_wait_gm.append(dt_traj)
        t_wait_total += dt_traj

    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    waits_sorted = sorted(per_traj_wait_s)
    gm_sorted = sorted(per_traj_wait_gm) if per_traj_wait_gm else [0.0]
    dr2_sorted = sorted(per_traj_wait_dr2) if per_traj_wait_dr2 else [0.0]
    deliv_sorted = sorted(per_delivery_call_wait_s) if per_delivery_call_wait_s else [0.0]
    inter_sorted = sorted(per_inter_call_times) if per_inter_call_times else [0.0]
    res_dict = {
        "prefills_post_delivery": sync_prefills,
        "total_gpu_compute_online_s": round(c3_total_gpu_s, 3),
        "total_gpu_compute_batched_s": round(c4_total_gpu_s, 3),
        "post_delivery_gpu_s": round(sync_gpu_s, 3),
        "post_delivery_wait_s": round(t_wait_total, 3),
        "per_traj_wait_median_s": round(waits_sorted[len(waits_sorted) // 2], 4),
        "per_traj_wait_mean_s": round(sum(waits_sorted) / len(waits_sorted), 4),
        "per_traj_wait_p90_s": round(waits_sorted[int(0.9 * (len(waits_sorted) - 1))], 4),
        "per_delivery_call_median_s": round(deliv_sorted[len(deliv_sorted) // 2], 4),
        "per_delivery_call_mean_s": round(sum(deliv_sorted) / len(deliv_sorted), 4),
        "genmem_traj_wait_median_s": round(gm_sorted[len(gm_sorted) // 2], 4),
        "genmem_traj_wait_sum_s": round(sum(gm_sorted), 3),
        "dr2_traj_wait_median_s": round(dr2_sorted[len(dr2_sorted) // 2], 4),
        "dr2_traj_wait_sum_s": round(sum(dr2_sorted), 3),
        "per_inter_call_async_median_s": round(inter_sorted[len(inter_sorted) // 2], 4),
        "per_inter_call_async_max_s": round(inter_sorted[-1], 4),
        "n_async_inter_calls": len(per_inter_call_times),
        "peak_vram_gib": round(peak_gib, 3),
    }
    print(
        f"  [Config 5 Async Pipeline] post_delivery_wait={t_wait_total:.2f}s "
        f"(median={res_dict['per_traj_wait_median_s']:.3f}s/traj, mean={res_dict['per_traj_wait_mean_s']:.3f}s/traj) | "
        f"async_inter_calls={len(per_inter_call_times)} (med={res_dict['per_inter_call_async_median_s']:.3f}s/call, max={res_dict['per_inter_call_async_max_s']:.3f}s) | "
        f"peak={peak_gib:.2f}GiB",
        flush=True,
    )
    return preds, res_dict


def run_workload_3b_scaling(engine: UnifiedBenchEngine) -> Dict[str, Any]:
    """Workload 3B: Multi-Claim Report Scaling M in {1, 5, 10, 20} on first 10 DR2 report calls with >=20 output units."""
    dr2 = load_dataset(MAIN_DATA / "dr2_100_gold_v1.json")
    selected = []
    for tr in dr2["trajectories"]:
        umap, cmap, _ = index_trajectory(tr)
        tgt_cids = sorted(set(t["call_id"] for t in tr["targets"]))
        best_cid = max(tgt_cids, key=lambda cid: len(cmap[cid].get("output_units", [])))
        outs = cmap[best_cid].get("output_units", [])
        if len(outs) >= 20:
            built = engine.get_built(tr, best_cid, umap, cmap)
            valid_uids = [u["unit_id"] for u in outs if built["output_token_ranges"].get(u["unit_id"], (0, 0))[1] > built["output_token_ranges"].get(u["unit_id"], (0, 0))[0]]
            if len(valid_uids) >= 20:
                selected.append((tr["trajectory_id"], best_cid, built, valid_uids[:20]))
                if len(selected) == 10:
                    break

    assert len(selected) == 10
    tok_lens = [len(b["input_ids"]) for _, _, b, _ in selected]
    print(
        f"\n=== Workload 3B: DR2-Report10 Scaling (10 calls, tok_len min/med/max={min(tok_lens)}/{sorted(tok_lens)[5]}/{max(tok_lens)}) ===",
        flush=True,
    )

    M_VALUES = [1, 5, 10, 20]

    # 1. Naive Per-Target Full-28L / 784-Head (run each of the 20 claims individually -> exact prefix sums for M=1,5,10,20!)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    full784_per_claim = np.zeros((10, 20), dtype=np.float64)
    for i, (tid, cid, built, uids20) in enumerate(selected):
        for k, u in enumerate(uids20):
            prep = engine.prepare_call_inputs(built, only_uids={u})
            _, dt = engine.run_full28_784h_single(prep)
            full784_per_claim[i, k] = dt
        print(f"  [3B Full-28L/784H No-Reuse] call {i+1}/10 ({tid}::{cid}, L={len(built['input_ids'])}) 20-claim sum={full784_per_claim[i].sum():.2f}s", flush=True)
    vram_full784 = torch.cuda.max_memory_allocated() / (1024 ** 3)

    # 2. Sparse 5-Head + L22 (No Reuse: run each of the 20 claims individually)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    sparse_noreuse_per_claim = np.zeros((10, 20), dtype=np.float64)
    for i, (tid, cid, built, uids20) in enumerate(selected):
        for k, u in enumerate(uids20):
            prep = engine.prepare_call_inputs(built, only_uids={u})
            _, dt = engine.run_sparse5_l22_single(prep)
            sparse_noreuse_per_claim[i, k] = dt
        print(f"  [3B Sparse-5H+L22 No-Reuse] call {i+1}/10 ({tid}::{cid}, L={len(built['input_ids'])}) 20-claim sum={sparse_noreuse_per_claim[i].sum():.2f}s", flush=True)
    vram_sparse_nr = torch.cuda.max_memory_allocated() / (1024 ** 3)

    # 3. MemoryFlow (Sparse 5-Head + L22 + Same-Call Prefill Reuse: 1 prefill per call for each M!)
    reuse_times = {}
    reuse_vrams = {}
    for M in M_VALUES:
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        tot = 0.0
        for i, (tid, cid, built, uids20) in enumerate(selected):
            prep = engine.prepare_call_inputs(built, only_uids=set(uids20[:M]))
            _, dt = engine.run_sparse5_l22_single(prep)
            tot += dt
        reuse_times[M] = tot
        reuse_vrams[M] = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"  [3B MemoryFlow Prefill Reuse] M={M:2d} (10 prefills, {10*M:3d} claims): {tot:.3f}s ({tot/(10*M)*1000:.1f} ms/claim) peak={reuse_vrams[M]:.2f}GiB", flush=True)

    rows = []
    print("\n=== WORKLOAD 3B AMORTIZATION CURVE SUMMARY ===", flush=True)
    for M in M_VALUES:
        t_784 = float(full784_per_claim[:, :M].sum())
        t_s_nr = float(sparse_noreuse_per_claim[:, :M].sum())
        t_mf = float(reuse_times[M])
        n_claims = 10 * M
        row = {
            "M_claims_per_report": M,
            "total_claims": n_claims,
            "full28_784h_no_reuse_s": round(t_784, 3),
            "full28_784h_prefills": n_claims,
            "full28_784h_ms_per_claim": round(t_784 / n_claims * 1000.0, 2),
            "sparse5_l22_no_reuse_s": round(t_s_nr, 3),
            "sparse5_l22_no_reuse_prefills": n_claims,
            "sparse5_l22_no_reuse_ms_per_claim": round(t_s_nr / n_claims * 1000.0, 2),
            "mf_reuse_s": round(t_mf, 3),
            "mf_reuse_prefills": 10,
            "mf_reuse_ms_per_claim": round(t_mf / n_claims * 1000.0, 2),
            "speedup_reuse_vs_sparse_noreuse": round(t_s_nr / max(t_mf, 1e-6), 2),
            "speedup_mf_vs_full784_noreuse": round(t_784 / max(t_mf, 1e-6), 2),
            "vram_full784_gib": round(vram_full784, 3),
            "vram_sparse_nr_gib": round(vram_sparse_nr, 3),
            "vram_mf_reuse_gib": round(reuse_vrams[M], 3),
        }
        rows.append(row)
        print(
            f"  M={M:2d} ({n_claims:3d} claims) | Full-784H={t_784:6.2f}s ({row['full28_784h_ms_per_claim']:6.1f}ms/c) | "
            f"Sparse-NoReuse={t_s_nr:6.2f}s ({row['sparse5_l22_no_reuse_ms_per_claim']:6.1f}ms/c) | "
            f"MF-Reuse={t_mf:5.2f}s ({row['mf_reuse_ms_per_claim']:5.1f}ms/c) | "
            f"ReuseGain={row['speedup_reuse_vs_sparse_noreuse']:5.2f}x | TotalGain={row['speedup_mf_vs_full784_noreuse']:5.2f}x",
            flush=True,
        )

    return {
        "selected_calls": [
            {"trajectory_id": tid, "call_id": cid, "seq_len": len(b["input_ids"])}
            for tid, cid, b, _ in selected
        ],
        "rows": rows,
    }


def main() -> None:
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        gpu_idx = check_gpu_idle_or_fail(7)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        print(f"[Table 3] Locked strictly idle GPU {gpu_idx}", flush=True)
    else:
        gpu_idx = int(os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0])
        check_gpu_idle_or_fail(gpu_idx)
        print(f"[Table 3] Verified pre-locked GPU {gpu_idx} is strictly idle", flush=True)

    engine = UnifiedBenchEngine()
    print(f"[Table 3] Loaded Qwen2.5-7B + AT2 weights in {engine.load_seconds:.2f}s | sha256={engine.sha256_before[:16]}...", flush=True)

    trajs_3a, gm_gold, dr2_s12_gold = build_workload_3a()
    print(f"[Table 3] Workload 3A: {len(trajs_3a)} trajs (37 GenMem-100 + 12 DR2-Shared12), {sum(len(t['targets']) for t in trajs_3a)} gold targets", flush=True)

    # Pre-tokenize ALL calls in Workload 3A BEFORE timing Config 1 so zero first-touch tokenization bias exists!
    t_tok = time.perf_counter()
    n_pretok = 0
    for tr in trajs_3a:
        umap, cmap, _ = index_trajectory(tr)
        for c in tr["calls"]:
            engine.get_built(tr, c["call_id"], umap, cmap)
            n_pretok += 1
    print(f"[Table 3] Pre-tokenized {n_pretok} calls across 49 trajs in {time.perf_counter()-t_tok:.2f}s (excluded from GPU/wall timing for apples-to-apples fairness)", flush=True)
    # Warm up GPU + verify right-padded batching equivalence
    batch_max_diff = verify_batch_equivalence(engine, trajs_3a)

    # ---- WORKLOAD 3A: 5 Progressive Configurations ----
    print("\n=== Config 1: Baseline (Naive Per-Target Full-28L / 784-Head, No Reuse, B=1, Post-hoc) ===", flush=True)
    p1, m1 = run_config_naive_per_target(engine, trajs_3a, mode="full28_784h")
    m1["scores"] = score_workload_3a(p1, gm_gold, dr2_s12_gold, "Config 1 (784H Naive)")

    print("\n=== Config 2: + Sparse 5-Head + L22 Early-Exit (No Reuse, B=1, Post-hoc) ===", flush=True)
    p2, m2 = run_config_naive_per_target(engine, trajs_3a, mode="sparse5_l22")
    m2["scores"] = score_workload_3a(p2, gm_gold, dr2_s12_gold, "Config 2 (5H+L22 No-Reuse)")

    print("\n=== Config 3: + Same-Call Multi-Target Prefill Reuse (B=1, Post-hoc) ===", flush=True)
    p3, m3, c3_times, c3_cache = run_config3_reuse(engine, trajs_3a)
    m3["scores"] = score_workload_3a(p3, gm_gold, dr2_s12_gold, "Config 3 (+Prefill Reuse)")

    print("\n=== Config 4: + Independent Call Batching (Dynamic BFS Frontier, Length-Bucketed Flash-SDPA) ===", flush=True)
    p4, m4 = run_config4_batched_frontier(engine, trajs_3a, intra_traj_only=False)
    m4["scores"] = score_workload_3a(p4, gm_gold, dr2_s12_gold, "Config 4 (+Workload Batching)")

    print("\n=== Config 4b: Intra-Trajectory Frontier Batching (Single-Session Reference) ===", flush=True)
    p4b, m4b = run_config4_batched_frontier(engine, trajs_3a, intra_traj_only=True)
    m4b["scores"] = score_workload_3a(p4b, gm_gold, dr2_s12_gold, "Config 4b (Intra-Traj Batching)")

    print("\n=== Config 5: + Execution-Analysis Async Pipeline Overlap (Real Post-Delivery Wait) ===", flush=True)
    p5, m5 = run_config5_async_pipeline(engine, trajs_3a, c3_cache, c3_times, m3["gpu_compute_s"], m4["gpu_compute_s"])
    m5["scores"] = score_workload_3a(p5, gm_gold, dr2_s12_gold, "Config 5 (+Async Pipeline)")

    # ---- WORKLOAD 3B: Multi-Claim Report Scaling (M = 1, 5, 10, 20) ----
    w3b = run_workload_3b_scaling(engine)

    sha_after = compute_oproj_sha256(engine.model)
    assert sha_after == engine.sha256_before, "CRITICAL: o_proj weights changed!"
    print(f"\n[Table 3] o_proj SHA-256 verified unchanged: {sha_after}", flush=True)

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    out_json = BENCH_DIR / "table3_results.json"
    out_json.write_text(
        json.dumps(
            {
                "sha256_verified": sha_after,
                "batch_equivalence_max_abs_diff": batch_max_diff,
                "workload_3a": {
                    "n_trajectories": len(trajs_3a),
                    "n_targets": sum(len(t["targets"]) for t in trajs_3a),
                    "composition": "GenMem-100 (37 trajs, 100 targets, 20 shared calls) + DR2-Shared12 (12 trajs, 24 targets, 12 shared calls)",
                    "config1_baseline_full28_784h": m1,
                    "config2_sparse5_l22_noreuse": m2,
                    "config3_prefill_reuse": m3,
                    "config4_workload_batching": m4,
                    "config4b_intratraj_batching": m4b,
                    "config5_async_pipeline": m5,
                },
                "workload_3b": w3b,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Table 3] Saved complete results to {out_json}", flush=True)

    del engine
    gc.collect()
    torch.cuda.empty_cache()
    print("[Table 3 DONE]", flush=True)


if __name__ == "__main__":
    main()
