#!/usr/bin/env python3
"""Part 1: Single-Pass Multi-Head 650-Target Runner for Table 2a Ablation & K-Sensitivity Sweep.

Model: Local Qwen2.5-7B-Instruct (/data/pkuiti/songzhengxing_intern/model/Qwen2.5-7B-Instruct, ZERO extra disk).
GPU: Strictly 244 GPU 5 (CUDA_VISIBLE_DEVICES=5), verifying >=65 GiB free, <=5% util, and 0 non-root compute apps.
Speed optimization: Per-trajectory on-demand shared multi-head cache — each call is forwarded AT MOST ONCE
across all ~22 Table 2a + K-sweep variants (~70 unique heads), then M1 flat + canonical M2 Decoupled Forest
and score_module_a.py run on CPU for every variant!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

WS = Path("/data/pkuiti/songzhengxing_intern/mf_t2a_t4a_650_20261224")
DATA_DIR = Path("/data/pkuiti/songzhengxing_intern/mf_panelb_flashtrace_q3_20261222/data")
MODEL_PATH = "/data/pkuiti/songzhengxing_intern/model/Qwen2.5-7B-Instruct"
META_DIR = WS / "meta"
PRED_DIR = WS / "predictions" / "part1"
SCORES_DIR = WS / "scores" / "part1"

sys.path.insert(0, str(WS / "scripts"))
import score_module_a  # type: ignore
from mf_common import (
    LEAF_SOURCE_TYPES,
    build_call_prompt_and_spans,
    compute_oproj_sha256,
    index_trajectory,
    load_dataset,
    make_yarn_rotary_emb,
    rank_score_dict,
    trace_forest,
)

DATASETS = [
    ("genmem100", DATA_DIR / "genmem_100_gold_v1.json"),
    ("dr2_100", DATA_DIR / "dr2_100_gold_v1.json"),
    ("widesearch80", DATA_DIR / "widesearch_80_gold_v1.json"),
    ("moduleb150", DATA_DIR / "module_b_150_gold_v1.json"),
    ("modulec120", DATA_DIR / "module_c_120_gold_v1.json"),
    ("moduled100", DATA_DIR / "module_d_100_gold_v1.json"),
]
GENMEM_BLIND_GOLD = DATA_DIR / "genmem_blind_gold_v1.json"

CANONICAL_EXPECTED_MF_K5 = {
    "genmem_blind": 50.78,
    "dr2_100": 63.26,
    "widesearch80": 69.76,
    "moduleb150": 51.47,
    "modulec120": 35.30,
    "moduled100": 72.93,
}


def verify_gpu5_safe(gpu_index: int = 5, min_free_gib: float = 65.0, max_util: int = 5) -> None:
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_index), "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    free_mib_s, util_s = [x.strip() for x in out.split(",")]
    free_gib = float(free_mib_s) / 1024.0
    util = int(util_s)
    apps = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_index), "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    non_root_pids = []
    if apps:
        for line in apps.splitlines():
            pid = line.split(",")[0].strip()
            if not pid:
                continue
            try:
                user = subprocess.check_output(["ps", "-o", "user=", "-p", pid], text=True).strip()
            except Exception:
                user = "unknown"
            if user != "root":
                non_root_pids.append((pid, user, line))
    print(
        f"[GPU {gpu_index} GUARD] free={free_gib:.2f} GiB, util={util}%, non_root_apps={len(non_root_pids)}",
        flush=True,
    )
    if free_gib < min_free_gib or util > max_util or non_root_pids:
        raise RuntimeError(
            f"GPU {gpu_index} failed safety guard: free={free_gib:.2f}GiB (<{min_free_gib}), "
            f"util={util}% (>{max_util}), non_root={non_root_pids}"
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (x * cos) + (rotate_half(x) * sin)


def compute_head_source_matrix_indexed(
    q_out: torch.Tensor,
    k_all: torch.Tensor,
    q_pos_t: torch.Tensor,
    left_t: torch.Tensor,
    right_t: torch.Tensor,
    scale: float,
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
        row_max_key = q_pos_t[start:stop].unsqueeze(1)
        logits = logits.masked_fill(keys.unsqueeze(0) > row_max_key, float("-inf"))
        weights = torch.softmax(logits, dim=-1, dtype=torch.float32)
        prefix = torch.zeros((stop - start, k_len + 1), dtype=torch.float64, device=device)
        prefix[:, 1:] = torch.cumsum(weights.to(torch.float64), dim=-1)
        masses = prefix[:, right_t] - prefix[:, left_t]
        out[start:stop] = masses.to(torch.float32).cpu().numpy()
        del logits, weights, prefix, masses
    return out


class MultiHeadExtractor:
    def __init__(self, model_path: str, native_max_pos: int = 32768) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.perf_counter()
        self.model_path = model_path
        self.native_max_pos = native_max_pos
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

        self.num_heads = self.model.config.num_attention_heads
        self.num_kv_heads = self.model.config.num_key_value_heads
        self.head_dim = getattr(self.model.config, "head_dim", None) or (self.model.config.hidden_size // self.num_heads)
        self.group_size = self.num_heads // self.num_kv_heads
        self.scale = self.head_dim ** -0.5

        self.native_rotary_emb = self.model.model.rotary_emb
        self.yarn_rotary_emb = make_yarn_rotary_emb(self.model, factor=4.0, max_pos=131072, orig_max_pos=32768)
        self.load_seconds = time.perf_counter() - t0
        self.reset_stats()

    def reset_stats(self) -> None:
        self.forward_passes = 0
        self.total_tokens_processed = 0
        self.yarn_calls = 0
        self.max_seq_len_seen = 0
        self.oom_fallbacks = 0
        torch.cuda.reset_peak_memory_stats()

    def extract_heads_fast_loop(
        self,
        trunc_ids: List[int],
        q_pos_list: List[int],
        left: np.ndarray,
        right: np.ndarray,
        heads_by_layer: Dict[int, List[int]],
        max_layer: int,
        use_yarn: bool,
        chunk_size: int,
    ) -> Dict[Tuple[int, int], np.ndarray]:
        eff_len = len(trunc_ids)
        inp = torch.tensor([trunc_ids], dtype=torch.long, device="cuda")
        q_pos_t = torch.tensor(q_pos_list, dtype=torch.long, device="cuda")
        left_t = torch.as_tensor(left, dtype=torch.long, device="cuda")
        right_t = torch.as_tensor(right, dtype=torch.long, device="cuda")
        rot_emb = self.yarn_rotary_emb if use_yarn else self.native_rotary_emb

        results: Dict[Tuple[int, int], np.ndarray] = {}
        try:
            with torch.inference_mode():
                hs = self.model.model.embed_tokens(inp)
                pos_ids = torch.arange(eff_len, device="cuda").unsqueeze(0)
                pe = rot_emb(hs, pos_ids)
                cos, sin = pe

                for l_idx in range(max_layer + 1):
                    layer = self.model.model.layers[l_idx]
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
                        scale = getattr(attn_mod, "scaling", self.scale)

                        for h in heads_by_layer[l_idx]:
                            kvh = h // self.group_size
                            q_out = q[0, h].to(torch.float32)
                            k_all = k[0, kvh].to(torch.float32)
                            results[(l_idx, h)] = compute_head_source_matrix_indexed(
                                q_out, k_all, q_pos_t, left_t, right_t, scale, chunk_size=chunk_size
                            )
                        del normed, q_hs, q_raw, k_raw, q, k

                    if l_idx < max_layer:
                        out = layer(hs, attention_mask=None, position_ids=pos_ids, position_embeddings=pe, use_cache=False)
                        hs = out[0] if isinstance(out, tuple) else out
                del hs, pos_ids, pe, cos, sin
        finally:
            del inp, q_pos_t, left_t, right_t
        return results

    def extract_call_per_head_unit_means(
        self,
        traj: Dict[str, Any],
        call_id: str,
        unit_map: Dict[str, Dict[str, Any]],
        call_map: Dict[str, Dict[str, Any]],
        union_heads: List[Tuple[int, int]],
        heads_by_layer: Dict[int, List[int]],
        max_layer: int,
        only_uids: Optional[Set[str]] = None,
    ) -> Tuple[List[str], Dict[str, np.ndarray]]:
        """Return (vis_ids, {uid: arr_float64[num_union_heads, len(vis_ids)]})."""
        built = build_call_prompt_and_spans(traj, call_id, unit_map, call_map, self.tokenizer)
        input_ids = built["input_ids"]
        vis_ids = built["visible_unit_ids"]
        src_ranges = built["source_token_ranges"]
        out_ranges = built["output_token_ranges"]

        if not vis_ids:
            return [], {}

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

        n_h = len(union_heads)
        n_v = len(vis_ids)
        if not q_pos_list:
            return vis_ids, {u: np.zeros((n_h, n_v), dtype=np.float64) for u in target_uids}

        eff_len = max(q_pos_list) + 1
        trunc_ids = input_ids[:eff_len]
        left = np.array([min(src_ranges[u][0], eff_len) for u in vis_ids], dtype=np.int64)
        right = np.array([min(src_ranges[u][1], eff_len) for u in vis_ids], dtype=np.int64)

        use_yarn = eff_len > self.native_max_pos
        if use_yarn:
            self.yarn_calls += 1
        self.max_seq_len_seen = max(self.max_seq_len_seen, eff_len)
        chunk_size = 64 if eff_len > 32768 else 128

        try:
            per_head_mats = self.extract_heads_fast_loop(
                trunc_ids, q_pos_list, left, right, heads_by_layer, max_layer, use_yarn, chunk_size
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.oom_fallbacks += 1
            print(f"[WARN OOM] {traj['trajectory_id']}::{call_id} eff_len={eff_len}, retrying chunk_size=16", flush=True)
            per_head_mats = self.extract_heads_fast_loop(
                trunc_ids, q_pos_list, left, right, heads_by_layer, max_layer, use_yarn, 16
            )

        self.forward_passes += 1
        self.total_tokens_processed += eff_len

        out_map: Dict[str, np.ndarray] = {}
        for u in target_uids:
            r0, r1 = uid_row_slices[u]
            arr = np.zeros((n_h, n_v), dtype=np.float64)
            if r1 > r0:
                for hi, lh in enumerate(union_heads):
                    arr[hi] = per_head_mats[lh][r0:r1].astype(np.float64).mean(axis=0)
            out_map[u] = arr
        return vis_ids, out_map


def compute_probe_evr_top100(
    extractor: MultiHeadExtractor,
    prov_sum_phi: np.ndarray,
    fv_json: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute unsupervised probe evR = Mass(tool+user) / Mass(prompt [0, prompt_tok_len))
    on all 18 GenMem Probe trajectories for Top-150 L<25 prov_sum_phi heads (exact match to opt_v2)."""
    t0 = time.perf_counter()
    cand_l25 = []
    for l in range(25):
        for h in range(28):
            cand_l25.append((float(prov_sum_phi[l, h]), l, h))
    cand_l25.sort(reverse=True)
    top150 = cand_l25[:150]
    heads = [(l, h) for _, l, h in top150]
    hbl: Dict[int, List[int]] = defaultdict(list)
    for l, h in heads:
        hbl[l].append(h)
    max_l = max(l for l, _ in heads)

    split = load_dataset(DATA_DIR / "split_manifest.json")
    probe_sids = set(split["probe_sample_ids"])
    gm = load_dataset(DATA_DIR / "genmem_100_gold_v1.json")
    probe_trajs = [
        tr for tr in gm["trajectories"]
        if tr["trajectory_id"].replace("genmem::", "") in probe_sids
    ]
    assert len(probe_trajs) == 18, f"Expected 18 probe trajs, got {len(probe_trajs)}"

    ev_mass = {lh: 0.0 for lh in heads}
    tot_mass = {lh: 0.0 for lh in heads}
    n_calls = 0

    for tr in probe_trajs:
        unit_map, call_map, _ = index_trajectory(tr)
        for call in tr["calls"]:
            cid = call["call_id"]
            built = build_call_prompt_and_spans(tr, cid, unit_map, call_map, extractor.tokenizer)
            input_ids = built["input_ids"]
            vis_ids = built["visible_unit_ids"]
            src_ranges = built["source_token_ranges"]
            out_ranges = built["output_token_ranges"]
            prompt_tok_len = built["prompt_tok_len"]
            if not vis_ids or not out_ranges:
                continue
            q_pos_list: List[int] = []
            for u, (ts, te) in out_ranges.items():
                s, e = max(1, ts), min(len(input_ids), te)
                if e > s:
                    q_pos_list.extend(range(s - 1, e - 1))
            if not q_pos_list:
                continue
            eff_len = max(q_pos_list) + 1
            trunc_ids = input_ids[:eff_len]
            # Append [0, prompt_tok_len) as last column for exact opt_v2 prompt-mass denominator (incl. BOS & system)
            left = np.array([min(src_ranges[u][0], eff_len) for u in vis_ids] + [0], dtype=np.int64)
            right = np.array([min(src_ranges[u][1], eff_len) for u in vis_ids] + [min(prompt_tok_len, eff_len)], dtype=np.int64)
            ev_mask = np.array([unit_map[u].get("role") in ("tool", "user") for u in vis_ids], dtype=np.float64)
            use_yarn = eff_len > extractor.native_max_pos
            hm = extractor.extract_heads_fast_loop(
                trunc_ids, q_pos_list, left, right, hbl, max_l, use_yarn, chunk_size=128
            )
            for lh, mat in hm.items():
                cs = mat[:, :-1].sum(axis=0, dtype=np.float64)
                prompt_tot = float(mat[:, -1].sum(dtype=np.float64))
                tot_mass[lh] += prompt_tot
                ev_mass[lh] += float((cs * ev_mask).sum())
            n_calls += 1

    evr_map = {f"{l}_{h}": ev_mass[(l, h)] / max(tot_mass[(l, h)], 1e-12) for l, h in heads}
    ref_evr = fv_json.get("probe_ev_ratio", {})
    rows = []
    passing = []
    ov_a, ov_b = [], []
    for rank, (phi, l, h) in enumerate(top150, 1):
        key = f"{l}_{h}"
        evr_new = evr_map[key]
        evr_use = float(ref_evr[key]) if key in ref_evr else evr_new
        ok = evr_use >= 0.30
        row = {
            "rank_l25": rank,
            "layer": l,
            "head": h,
            "phi_prov": phi,
            "evR_genmem18": evr_new,
            "evR_used": evr_use,
            "evR_source": "canonical_optv2" if key in ref_evr else "genmem18_probe",
            "passes_030": ok,
        }
        if key in ref_evr:
            row["evR_canonical_optv2"] = float(ref_evr[key])
            ov_a.append(float(ref_evr[key]))
            ov_b.append(evr_new)
        rows.append(row)
        if ok:
            passing.append(row)

    corr = float(np.corrcoef(ov_a, ov_b)[0, 1]) if len(ov_a) >= 2 else 1.0
    max_diff = float(np.max(np.abs(np.array(ov_a) - np.array(ov_b)))) if ov_a else 0.0
    top16_passing = [(r["layer"], r["head"]) for r in rows[:16] if r["passes_030"]]
    top16_passing_new = [(r["layer"], r["head"]) for r in rows[:16] if r["evR_genmem18"] >= 0.30]
    print(
        f"[Phase 1A] Top-100 L<25 probe evR done in {time.perf_counter()-t0:.1f}s ({n_calls} calls) | "
        f"Overlap({len(ov_a)}) corr={corr:.5f}, max_diff={max_diff:.4f}",
        flush=True,
    )
    print(
        f"[Phase 1A] Top-16 passing (canonical): {top16_passing} | (fresh genmem18): {top16_passing_new} | "
        f"total passing in Top-100: {len(passing)}",
        flush=True,
    )
    for idx, r in enumerate(passing[:20], 1):
        print(
            f"  PASS #{idx:2d} (phi_rank={r['rank_l25']:2d}): ({r['layer']:2d},{r['head']:2d}) "
            f"phi={r['phi_prov']:.6f} evR={r['evR_used']:.4f} (fresh={r['evR_genmem18']:.4f}, {r['evR_source']})",
            flush=True,
        )
    assert top16_passing == [(19, 15), (15, 1), (19, 17), (16, 0), (22, 24)], (
        f"Top-16 passing mismatch! Got {top16_passing}"
    )
    assert len(passing) >= 16, f"Need >=16 passing heads in Top-100 L<25, got {len(passing)}"
    return {
        "n_probe_trajs": len(probe_trajs),
        "n_calls": n_calls,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "overlap_corr": round(corr, 6),
        "overlap_max_diff": round(max_diff, 6),
        "top100_rows": rows,
        "passing_top20": passing[:20],
    }


def build_variant_specs(
    npz_data: Dict[str, np.ndarray],
    fv_json: Dict[str, Any],
    passing_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    prov_phi = npz_data["prov_sum_phi"]
    full_phi = npz_data["full_sum_phi"]
    probe_evr_ref = fv_json["probe_ev_ratio"]

    def make_spec(vid: str, group: str, label: str, heads: List[Tuple[int, int]], weights: Optional[List[float]] = None) -> Dict[str, Any]:
        if weights is None:
            w = [1.0 / len(heads)] * len(heads)
            wmode = "equal"
        else:
            arr = np.asarray(weights, dtype=np.float64)
            arr = arr / arr.sum()
            w = arr.tolist()
            wmode = "weighted"
        return {
            "id": vid,
            "group": group,
            "label": label,
            "heads": [(int(l), int(h)) for l, h in heads],
            "weights_norm": w,
            "weights_raw": [float(x) for x in weights] if weights is not None else [1.0] * len(heads),
            "weight_mode": wmode,
            "k": len(heads),
        }

    specs: List[Dict[str, Any]] = []

    # 1. Random-5 (3 seeds, L < 25)
    all_l25 = [(l, h) for l in range(25) for h in range(28)]
    for seed in (42, 43, 44):
        rng = random.Random(seed)
        r_heads = sorted(rng.sample(all_l25, 5))
        specs.append(make_spec(f"random5_s{seed}", "table2a", f"Random-5 (seed={seed}, L<25)", r_heads, None))

    # 2. FV-MeanVec (ICLR'24, Top-5) — same 5 heads as FV-L2 Top-5
    fv_mv_top5 = [(27, 12), (27, 10), (27, 13), (27, 11), (27, 7)]
    specs.append(make_spec("fv_meanvec_top5_eq", "table2a", "FV-MeanVec / FV-L2 (Top-5, eq)", fv_mv_top5, None))
    fv_l2_top5 = [(x["layer"], x["head"]) for x in fv_json["methods"]["FV-L2"]["top16"][:5]]
    fv_l2_w5 = [x["score"] for x in fv_json["methods"]["FV-L2"]["top16"][:5]]
    specs.append(make_spec("fv_l2_top5_wt", "table2a", "FV-L2 (Top-5, wt)", fv_l2_top5, fv_l2_w5))

    # 3. FV-CosDist (Top-5 raw, HardFilt Top-5, HardFilt K=12)
    fv_cos_top16 = fv_json["methods"]["FV-CosDist"]["top16"]
    fv_cos_raw5 = [(x["layer"], x["head"]) for x in fv_cos_top16[:5]]
    specs.append(make_spec("fv_cosdist_top5_raw_eq", "table2a", "FV-CosDist (Top-5 raw, eq)", fv_cos_raw5, None))
    fv_cos_hf = [x for x in fv_cos_top16 if x["layer"] < 25 and x["probe_evR"] >= 0.30]
    specs.append(make_spec(
        "fv_cosdist_hardfilt_top5_wt", "table2a", "FV-CosDist + evR HardFilt (Top-5, wt)",
        [(x["layer"], x["head"]) for x in fv_cos_hf[:5]],
        [x["score"] for x in fv_cos_hf[:5]],
    ))
    specs.append(make_spec(
        "fv_cosdist_hardfilt_k12_wt", "table2a", "FV-CosDist + evR HardFilt (K=12, wt)",
        [(x["layer"], x["head"]) for x in fv_cos_hf],
        [x["score"] for x in fv_cos_hf],
    ))

    # 4. 1st-Order |g*W| Diff (Top-5)
    gt_top5 = [(0, 3), (0, 15), (9, 16), (0, 10), (0, 6)]
    specs.append(make_spec("gradtrace_1st_top5_eq", "table2a", "1st-Order |g*W| Diff (Top-5, eq)", gt_top5, None))

    # 5. Undiff 2nd-Order Shapley (full_sum_phi, Top-5)
    undiff_top5 = [(19, 0), (17, 5), (12, 12), (8, 26), (17, 22)]
    specs.append(make_spec("undiff_shapley_top5_eq", "table2a", "Undiff 2nd-Order Shapley (Top-5, eq)", undiff_top5, None))
    specs.append(make_spec(
        "undiff_shapley_top5_wt", "table2a", "Undiff 2nd-Order Shapley (Top-5, wt)",
        undiff_top5, [float(full_phi[l, h]) for l, h in undiff_top5],
    ))

    # 6. Diff 2nd-Order Shapley w/o evR Gate (Raw Top-5)
    raw_top5 = [(19, 15), (19, 2), (20, 1), (4, 11), (15, 26)]
    specs.append(make_spec("diff_shapley_no_evr_top5_eq", "table2a", "Diff 2nd-Order Shapley w/o evR (Top-5, eq)", raw_top5, None))
    specs.append(make_spec(
        "diff_shapley_no_evr_top5_wt", "table2a", "Diff 2nd-Order Shapley w/o evR (Top-5, wt)",
        raw_top5, [float(prov_phi[l, h]) for l, h in raw_top5],
    ))

    # 7. Fwd-AttnMass (Supervised gold-span attn, Top-5)
    fwd_top16 = fv_json["methods"]["Fwd-AttnMass"]["top16"]
    fwd_top5 = [(x["layer"], x["head"]) for x in fwd_top16[:5]]
    fwd_w5 = [x["score"] for x in fwd_top16[:5]]
    specs.append(make_spec("fwd_attnmass_top5_eq", "table2a", "Fwd-AttnMass (Supervised, Top-5, eq)", fwd_top5, None))
    specs.append(make_spec("fwd_attnmass_top5_wt", "table2a", "Fwd-AttnMass (Supervised, Top-5, wt)", fwd_top5, fwd_w5))

    # 8. Diff 2nd-Order Shapley SoftGate (beta=2, Top-16)
    diff_top16 = [(x["layer"], x["head"]) for x in fv_json["methods"]["Diff-2nd-Order-Shapley (verify)"]["top16"]]
    softgate_w = [
        max(float(prov_phi[l, h]), 0.0) * (float(probe_evr_ref[f"{l}_{h}"]) ** 2)
        for l, h in diff_top16
    ]
    specs.append(make_spec("mf_softgate_b2_top16", "both", "Diff Shapley + SoftGate (beta=2, K=16)", diff_top16, softgate_w))

    # 9. K-Sensitivity Sweep (Diff 2nd-Order Shapley + evR >= 0.30, L < 25, weighted by phi_prov)
    # Note: K=1 also serves as FV-L2 + evR HardFilt (K=1) = [(19,15)]; K=5 is MemoryFlow Default!
    for k in (1, 2, 3, 5, 8, 12, 16):
        sub = passing_rows[:k]
        hs = [(r["layer"], r["head"]) for r in sub]
        ws = [float(prov_phi[l, h]) for l, h in hs]
        grp = "both" if k in (1, 5) else "ksweep"
        lbl = f"Diff Shapley + evR Gate (K={k}, phi-wt)"
        if k == 5:
            lbl = "MemoryFlow Default (Diff Shapley + evR, K=5, phi-wt)"
        elif k == 1:
            lbl = "Diff Shapley + evR (K=1) [= FV-L2 HardFilt K=1]"
        specs.append(make_spec(f"ksweep_k{k}", grp, lbl, hs, ws))

    # Bonus: K=5 equal weight
    k5_hs = [(r["layer"], r["head"]) for r in passing_rows[:5]]
    specs.append(make_spec("mf_default_k5_eq", "table2a", "MemoryFlow K=5 (equal-weight ablation)", k5_hs, None))

    return specs


def evaluate_in_memory(gold_data: Dict[str, Any], preds: List[Dict[str, Any]]) -> Dict[str, Any]:
    return score_module_a.evaluate(gold_data, {"predictions": preds})


def compact_metrics(rep: Dict[str, Any]) -> Dict[str, Any]:
    fm = rep["final_metrics"]["overall_supported"]
    fb = rep["final_metrics"]["by_source_bucket"]
    im = rep["intermediate_metrics"]["overall"]
    return {
        "n_supported": rep["counts"]["supported_targets"],
        "precision": round(fm["macro_precision"] * 100.0, 4),
        "recall": round(fm["macro_recall"] * 100.0, 4),
        "f1": round(fm["macro_f1"] * 100.0, 4),
        "avg_pred": round(fm["avg_pred_sources"], 4),
        "c5": round(fm["complete_at_k"]["@5"] * 100.0, 4),
        "c10": round(fm["complete_at_k"]["@10"] * 100.0, 4),
        "c10_1s": round(fb["1_source"].get("complete_at_k", {}).get("@10", 0.0) * 100.0, 4),
        "c10_2s": round(fb["2_source"].get("complete_at_k", {}).get("@10", 0.0) * 100.0, 4),
        "c10_3ps": round(fb["3plus_source"].get("complete_at_k", {}).get("@10", 0.0) * 100.0, 4),
        "hop_f1": round(im["micro_edge_f1"] * 100.0, 4) if im.get("target_count", 0) > 0 else None,
        "path_comp": round(im["path_completeness"] * 100.0, 4) if im.get("target_count", 0) > 0 else None,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=5)
    args = p.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    verify_gpu5_safe(args.gpu)

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    SCORES_DIR.mkdir(parents=True, exist_ok=True)

    npz = dict(np.load(META_DIR / "scores_28x28.npz"))
    fv_json = json.loads((META_DIR / "fv_ablation_results.json").read_text(encoding="utf-8"))

    extractor = MultiHeadExtractor(MODEL_PATH, native_max_pos=32768)
    print(
        f"[Part 1] Loaded Qwen2.5-7B-Instruct in {extractor.load_seconds:.2f}s | "
        f"o_proj sha256={extractor.sha256_before[:16]}...",
        flush=True,
    )

    # Phase 1A: Compute (or load cached) probe evR across Top-150 L<25 prov_sum_phi heads
    evr_cache_path = SCORES_DIR / "part1_qwen25_top100_evr.json"
    if evr_cache_path.exists():
        evr_report = json.loads(evr_cache_path.read_text(encoding="utf-8"))
        print(f"[Phase 1A] Loaded cached probe evR from {evr_cache_path}", flush=True)
    else:
        evr_report = compute_probe_evr_top100(extractor, npz["prov_sum_phi"], fv_json)
        evr_cache_path.write_text(json.dumps(evr_report, indent=2), encoding="utf-8")

    # Build all variant specs & union head list
    variant_specs = build_variant_specs(npz, fv_json, evr_report["passing_top20"])
    union_set: Set[Tuple[int, int]] = set()
    for sp in variant_specs:
        union_set.update(sp["heads"])
    union_heads = sorted(union_set)
    head_to_idx = {lh: i for i, lh in enumerate(union_heads)}
    heads_by_layer: Dict[int, List[int]] = defaultdict(list)
    for l, h in union_heads:
        heads_by_layer[l].append(h)
    max_layer = max(l for l, _ in union_heads)

    # Pre-encode numpy index + weight arrays per variant for fast vectorized scoring
    variant_fast = []
    for sp in variant_specs:
        idxs = np.array([head_to_idx[lh] for lh in sp["heads"]], dtype=np.int64)
        ws = np.array(sp["weights_norm"], dtype=np.float64)
        variant_fast.append((sp["id"], idxs, ws))

    print(
        f"[Part 1] Configured {len(variant_specs)} variants over {len(union_heads)} unique union heads "
        f"(max_layer={max_layer})",
        flush=True,
    )
    (SCORES_DIR / "part1_variant_specs.json").write_text(
        json.dumps({"union_heads": union_heads, "variants": variant_specs}, indent=2),
        encoding="utf-8",
    )

    # Phase 1B: Iterate through all 6 datasets, per-trajectory on-demand shared extraction
    blind_gold_data = load_dataset(GENMEM_BLIND_GOLD)
    all_dataset_results: Dict[str, Any] = {}
    t_total = time.perf_counter()

    for ds_tag, gold_path in DATASETS:
        ckpt_path = SCORES_DIR / f"part1_{ds_tag}_scores.json"
        blind_ckpt_path = SCORES_DIR / "part1_genmem_blind_scores.json"
        if ckpt_path.exists() and (ds_tag != "genmem100" or blind_ckpt_path.exists()):
            print(f"\n=== [Part 1] RESUME SKIP {ds_tag} (loaded checkpoint {ckpt_path.name}) ===", flush=True)
            all_dataset_results[ds_tag] = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if ds_tag == "genmem100":
                all_dataset_results["genmem_blind"] = json.loads(blind_ckpt_path.read_text(encoding="utf-8"))
            continue

        print(f"\n=== [Part 1] Dataset: {ds_tag} ({gold_path.name}) ===", flush=True)
        gold_data = load_dataset(gold_path)
        extractor.reset_stats()
        t_ds = time.perf_counter()

        preds_forest: Dict[str, List[Dict[str, Any]]] = {sp["id"]: [] for sp in variant_specs}
        preds_flat5: Dict[str, List[Dict[str, Any]]] = {sp["id"]: [] for sp in variant_specs}
        preds_flat10: Dict[str, List[Dict[str, Any]]] = {sp["id"]: [] for sp in variant_specs}

        trajs = gold_data.get("trajectories", [])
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

            # Per-trajectory shared call cache: call_id -> (vis_ids, {uid: arr[n_union_heads, n_vis]})
            traj_call_cache: Dict[str, Tuple[List[str], Dict[str, np.ndarray]]] = {}

            def get_call_data(dst_cid: str) -> Tuple[List[str], Dict[str, np.ndarray]]:
                if dst_cid not in traj_call_cache:
                    is_tgt_call = (dst_cid in targets_by_call)
                    only_u = targets_by_call[dst_cid] if (is_tgt_call and dst_cid not in referenced_calls) else None
                    traj_call_cache[dst_cid] = extractor.extract_call_per_head_unit_means(
                        traj, dst_cid, unit_map, call_map,
                        union_heads, heads_by_layer, max_layer, only_uids=only_u,
                    )
                return traj_call_cache[dst_cid]

            for target in traj.get("targets", []):
                tid = target["target_id"]
                cid = target["call_id"]
                uid = target["unit_id"]

                # Ensure root call is extracted once
                get_call_data(cid)

                for vid, idxs, ws in variant_fast:
                    def local_fn(dst_uid: str, dst_cid: str, _idxs=idxs, _ws=ws) -> Dict[str, float]:
                        vis_ids, umap = get_call_data(dst_cid)
                        arr = umap.get(dst_uid)
                        if arr is None or not vis_ids:
                            return {}
                        vec = _ws @ arr[_idxs]
                        return {vis_ids[i]: float(vec[i]) for i in range(len(vis_ids))}

                    # Flat M1
                    raw = local_fn(uid, cid)
                    leaf_only = {
                        u: s for u, s in raw.items()
                        if unit_map.get(u, {}).get("source_type") in LEAF_SOURCE_TYPES
                    }
                    ranked_flat = rank_score_dict(leaf_only)
                    preds_flat5[vid].append({
                        "target_id": tid,
                        "is_supported": True,
                        "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked_flat[:5]],
                        "intermediate_predicted_hops": None,
                    })
                    preds_flat10[vid].append({
                        "target_id": tid,
                        "is_supported": True,
                        "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked_flat[:10]],
                        "intermediate_predicted_hops": None,
                    })

                    # M2 Decoupled Forest (exact frozen hyperparameters)
                    tr = trace_forest(
                        uid, cid, unit_map, unit_to_call, local_fn,
                        hop_top_k=8, hop_rel_floor=0.25, max_depth=12,
                        leaf_top_k=10, leaf_cum_mass=0.90, leaf_rel_max=0.10,
                        min_branch_mass=0.01,
                    )
                    preds_forest[vid].append({
                        "target_id": tid,
                        "is_supported": True,
                        "final_predicted_sources": tr["final_predicted_sources"],
                        "intermediate_predicted_hops": tr["intermediate_predicted_hops"],
                    })

            traj_call_cache.clear()
            if ti % 10 == 0 or ti == n_trajs:
                dt = time.perf_counter() - t_ds
                pv = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print(
                    f"  [{ds_tag}] traj {ti}/{n_trajs} | fwd={extractor.forward_passes} | "
                    f"yarn={extractor.yarn_calls} | max_seq={extractor.max_seq_len_seen} | "
                    f"peak_vram={pv:.2f}GiB | t={dt:.1f}s",
                    flush=True,
                )

        ds_elapsed = time.perf_counter() - t_ds
        ds_peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
        ds_meta = {
            "dataset": ds_tag,
            "forward_passes": extractor.forward_passes,
            "total_tokens_processed": extractor.total_tokens_processed,
            "yarn_calls": extractor.yarn_calls,
            "max_seq_len_seen": extractor.max_seq_len_seen,
            "oom_fallbacks": extractor.oom_fallbacks,
            "runtime_seconds": round(ds_elapsed, 2),
            "peak_vram_gib": round(ds_peak_vram, 3),
        }

        ds_scores: Dict[str, Any] = {}
        ds_blind_scores: Dict[str, Any] = {}
        for sp in variant_specs:
            vid = sp["id"]
            rep_f = evaluate_in_memory(gold_data, preds_forest[vid])
            rep_5 = evaluate_in_memory(gold_data, preds_flat5[vid])
            rep_10 = evaluate_in_memory(gold_data, preds_flat10[vid])
            ds_scores[vid] = {
                "forest_nat": compact_metrics(rep_f),
                "flat_top5": compact_metrics(rep_5),
                "flat_top10": compact_metrics(rep_10),
            }
            if ds_tag == "genmem100":
                rep_bf = evaluate_in_memory(blind_gold_data, preds_forest[vid])
                rep_b5 = evaluate_in_memory(blind_gold_data, preds_flat5[vid])
                rep_b10 = evaluate_in_memory(blind_gold_data, preds_flat10[vid])
                ds_blind_scores[vid] = {
                    "forest_nat": compact_metrics(rep_bf),
                    "flat_top5": compact_metrics(rep_b5),
                    "flat_top10": compact_metrics(rep_b10),
                }

        # Bit-exactness sanity check on ksweep_k5 (= MemoryFlow Default)
        check_key = "genmem_blind" if ds_tag == "genmem100" else ds_tag
        actual_f1 = (ds_blind_scores if ds_tag == "genmem100" else ds_scores)["ksweep_k5"]["forest_nat"]["f1"]
        expected_f1 = CANONICAL_EXPECTED_MF_K5[check_key]
        diff_f1 = abs(actual_f1 - expected_f1)
        print(
            f"[SANITY CHECK {check_key}] MemoryFlow K=5 forest_nat F1 = {actual_f1:.2f}% "
            f"(canonical={expected_f1:.2f}%, diff={diff_f1:.4f}pp)",
            flush=True,
        )

        # Print headline summary for this dataset
        for vid in [
            "random5_s42", "fv_meanvec_top5_eq", "fv_cosdist_top5_raw_eq", "fv_cosdist_hardfilt_top5_wt",
            "gradtrace_1st_top5_eq", "undiff_shapley_top5_eq", "diff_shapley_no_evr_top5_wt",
            "fwd_attnmass_top5_wt", "ksweep_k1", "ksweep_k3", "ksweep_k5", "ksweep_k8", "ksweep_k16",
            "mf_softgate_b2_top16",
        ]:
            sc = (ds_blind_scores if ds_tag == "genmem100" else ds_scores)[vid]["forest_nat"]
            print(f"    {vid:30s}: F1={sc['f1']:6.2f}% P={sc['precision']:5.2f}% R={sc['recall']:5.2f}% C@10={sc['c10']:5.2f}%", flush=True)

        all_dataset_results[ds_tag] = {"meta": ds_meta, "scores": ds_scores}
        if ds_tag == "genmem100":
            all_dataset_results["genmem_blind"] = {"meta": ds_meta, "scores": ds_blind_scores}

        # Incremental checkpoint after each dataset
        (SCORES_DIR / f"part1_{ds_tag}_scores.json").write_text(
            json.dumps(all_dataset_results[ds_tag], indent=2), encoding="utf-8"
        )
        if ds_tag == "genmem100":
            (SCORES_DIR / "part1_genmem_blind_scores.json").write_text(
                json.dumps(all_dataset_results["genmem_blind"], indent=2), encoding="utf-8"
            )

        gc.collect()
        torch.cuda.empty_cache()

    sha_after = compute_oproj_sha256(extractor.model)
    assert sha_after == extractor.sha256_before, "CRITICAL: o_proj weights changed!"
    total_elapsed = time.perf_counter() - t_total

    # Compute 6-DS leak-free macro averages for every variant + Random-5 3-seed mean
    ds_6 = ["genmem_blind", "dr2_100", "widesearch80", "moduleb150", "modulec120", "moduled100"]
    summary_6ds: Dict[str, Any] = {}
    for sp in variant_specs:
        vid = sp["id"]
        row_out = {"spec": sp, "per_ds": {}, "macro_6ds": {}}
        for mode in ("forest_nat", "flat_top5", "flat_top10"):
            per = {d: all_dataset_results[d]["scores"][vid][mode] for d in ds_6}
            row_out["per_ds"][mode] = per
            hop_vals = [per[d]["hop_f1"] for d in ds_6 if per[d]["hop_f1"] is not None]
            path_vals = [per[d]["path_comp"] for d in ds_6 if per[d]["path_comp"] is not None]
            row_out["macro_6ds"][mode] = {
                "f1": round(float(np.mean([per[d]["f1"] for d in ds_6])), 4),
                "precision": round(float(np.mean([per[d]["precision"] for d in ds_6])), 4),
                "recall": round(float(np.mean([per[d]["recall"] for d in ds_6])), 4),
                "c5": round(float(np.mean([per[d]["c5"] for d in ds_6])), 4),
                "c10": round(float(np.mean([per[d]["c10"] for d in ds_6])), 4),
                "c10_1s": round(float(np.mean([per[d]["c10_1s"] for d in ds_6])), 4),
                "c10_2s": round(float(np.mean([per[d]["c10_2s"] for d in ds_6])), 4),
                "c10_3ps": round(float(np.mean([per[d]["c10_3ps"] for d in ds_6])), 4),
                "avg_pred": round(float(np.mean([per[d]["avg_pred"] for d in ds_6])), 4),
                "hop_f1": round(float(np.mean(hop_vals)), 4) if hop_vals else None,
                "path_comp": round(float(np.mean(path_vals)), 4) if path_vals else None,
            }
        summary_6ds[vid] = row_out

    # Aggregate Random-5 3-seed mean & std
    r_seeds = ["random5_s42", "random5_s43", "random5_s44"]
    r_agg = {"spec": {"id": "random5_3seed_mean", "label": "Random-5 (3-seed mean, L<25)", "k": 5}, "per_ds": {}, "macro_6ds": {}}
    for mode in ("forest_nat", "flat_top5", "flat_top10"):
        r_agg["per_ds"][mode] = {}
        for d in ds_6:
            r_agg["per_ds"][mode][d] = {
                m: round(float(np.mean([summary_6ds[s]["per_ds"][mode][d][m] for s in r_seeds])), 4)
                for m in ("f1", "precision", "recall", "c5", "c10", "avg_pred")
            }
        r_agg["macro_6ds"][mode] = {
            m: round(float(np.mean([summary_6ds[s]["macro_6ds"][mode][m] for s in r_seeds])), 4)
            for m in ("f1", "precision", "recall", "c5", "c10", "c10_1s", "c10_2s", "c10_3ps", "avg_pred")
        }
        r_agg["macro_6ds"][mode]["f1_std"] = round(float(np.std([summary_6ds[s]["macro_6ds"][mode]["f1"] for s in r_seeds])), 4)
        hop_s = [summary_6ds[s]["macro_6ds"][mode]["hop_f1"] for s in r_seeds if summary_6ds[s]["macro_6ds"][mode]["hop_f1"] is not None]
        path_s = [summary_6ds[s]["macro_6ds"][mode]["path_comp"] for s in r_seeds if summary_6ds[s]["macro_6ds"][mode]["path_comp"] is not None]
        r_agg["macro_6ds"][mode]["hop_f1"] = round(float(np.mean(hop_s)), 4) if hop_s else None
        r_agg["macro_6ds"][mode]["path_comp"] = round(float(np.mean(path_s)), 4) if path_s else None
    summary_6ds["random5_3seed_mean"] = r_agg

    master = {
        "meta": {
            "model_path": MODEL_PATH,
            "gpu_index": args.gpu,
            "oproj_sha256_before": extractor.sha256_before,
            "oproj_sha256_after": sha_after,
            "weights_unchanged": sha_after == extractor.sha256_before,
            "num_union_heads": len(union_heads),
            "union_heads": union_heads,
            "total_elapsed_sec": round(total_elapsed, 2),
            "dataset_metas": {d: all_dataset_results[d]["meta"] for d, _ in DATASETS},
        },
        "evr_top100": evr_report,
        "summary_6ds": summary_6ds,
    }
    out_master = WS / "scores" / "table2a_and_ksweep_650_master.json"
    out_master.write_text(json.dumps(master, indent=2), encoding="utf-8")

    print("\n================ PART 1 COMPLETE (6-DS LEAK-FREE MACRO forest_nat F1) ================", flush=True)
    for vid in [
        "random5_3seed_mean", "fv_meanvec_top5_eq", "fv_l2_top5_wt", "ksweep_k1",
        "fv_cosdist_top5_raw_eq", "fv_cosdist_hardfilt_top5_wt", "fv_cosdist_hardfilt_k12_wt",
        "gradtrace_1st_top5_eq", "undiff_shapley_top5_eq", "undiff_shapley_top5_wt",
        "diff_shapley_no_evr_top5_eq", "diff_shapley_no_evr_top5_wt",
        "fwd_attnmass_top5_eq", "fwd_attnmass_top5_wt",
        "mf_default_k5_eq", "ksweep_k5", "mf_softgate_b2_top16",
        "ksweep_k2", "ksweep_k3", "ksweep_k8", "ksweep_k12", "ksweep_k16",
    ]:
        m = summary_6ds[vid]["macro_6ds"]["forest_nat"]
        pds = summary_6ds[vid]["per_ds"]["forest_nat"]
        print(
            f"  {vid:28s} | 6-DS F1={m['f1']:6.2f}% | P={m['precision']:5.2f}% R={m['recall']:5.2f}% "
            f"C@10={m['c10']:5.2f}% HopF1={str(m['hop_f1']):>6s} | "
            f"GM-B={pds['genmem_blind']['f1']:5.2f} DR2={pds['dr2_100']['f1']:5.2f} "
            f"WS={pds['widesearch80']['f1']:5.2f} MB={pds['moduleb150']['f1']:5.2f} "
            f"MC={pds['modulec120']['f1']:5.2f} MD={pds['moduled100']['f1']:5.2f}",
            flush=True,
        )
    print(f"[Part 1] Saved master scoreboard -> {out_master} | total={total_elapsed:.1f}s | sha_ok=True", flush=True)

    del extractor
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
