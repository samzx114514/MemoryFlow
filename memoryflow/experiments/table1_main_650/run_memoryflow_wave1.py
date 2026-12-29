#!/usr/bin/env python3
"""Wave 1 Runner 2 & 5: MemoryFlow (Frozen 5 Cross-Role Diff Shapley Heads + M2 Decoupled Forest).

Bit-exact fast implementation for 350 targets (up to 78.5K tokens) on A800-80GB:
  - Direct Flash-SDPA layer loop (`attention_mask=None`, `use_cache=False`) avoiding transformers 4.57's
    6.2 GB 4D bool mask (3.55x faster + 4-6 GB less VRAM, 100% causal for batch=1 unpadded).
  - Early-stops right after `max_layer` (layer 22 for Qwen2.5-7B, layer 29 for Qwen3-8B).
  - Never forwards any call twice: pure target calls extract only target units + causal truncation;
    intermediate (referenced) calls extract and cache all output units in one single forward pass.
  - Native RoPE for seq_len <= native_max_pos (32768 Q2.5 / 40960 Q3); dynamic YaRN swap ONLY above.
  - Verifies o_proj SHA-256 unchanged before and after execution (`torch.inference_mode()`).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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

BACKBONE_SPECS = {
    "qwen25": {
        "name": "MemoryFlow-Qwen2.5-7B",
        "model_path": "/data2/pkuiti/songzhengxing_intern/model/Qwen2.5-7B-Instruct",
        "native_max_pos": 32768,
        "heads": [(19, 15), (15, 1), (19, 17), (16, 0), (22, 24)],
        "weights": [
            0.03690264197587291,
            0.02449441260905317,
            0.021624966338517952,
            0.020838740214994465,
            0.019506993012982615,
        ],
    },
    "qwen3": {
        "name": "MemoryFlow-Qwen3-8B",
        "model_path": "/data1/models/Qwen/Qwen3-8B",
        "native_max_pos": 40960,
        "heads": [(15, 9), (21, 11), (29, 11), (28, 3), (12, 24)],
        "weights": [
            0.071945289502,
            0.066145532042,
            0.045655673870,
            0.038221667942,
            0.038148521590,
        ],
    },
}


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


class MemoryFlowScorer:
    def __init__(self, backbone_key: str) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        spec = BACKBONE_SPECS[backbone_key]
        self.backbone_key = backbone_key
        self.spec = spec
        self.model_path = spec["model_path"]
        self.native_max_pos = int(spec["native_max_pos"])
        self.heads: List[Tuple[int, int]] = list(spec["heads"])
        self.max_layer = max(l for l, _ in self.heads)
        w = np.asarray(spec["weights"], dtype=np.float64)
        self.head_weights: Dict[Tuple[int, int], float] = {
            lh: float(w[i] / w.sum()) for i, lh in enumerate(self.heads)
        }
        self.heads_by_layer: Dict[int, List[int]] = defaultdict(list)
        for l, h in self.heads:
            self.heads_by_layer[l].append(h)

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True, use_fast=True)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                self.model_path,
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

    def reset_stats(self, preserve_call_cache: Optional[Dict[Tuple[str, str], Dict[str, Tuple[Dict[str, float], float]]]] = None) -> None:
        self.forward_passes = 0
        self.total_tokens_processed = 0
        self.yarn_calls = 0
        self.max_seq_len_seen = 0
        self.oom_fallbacks = 0
        self.call_cache: Dict[Tuple[str, str], Dict[str, Tuple[Dict[str, float], float]]] = (
            dict(preserve_call_cache) if preserve_call_cache is not None else {}
        )
        torch.cuda.reset_peak_memory_stats()

    def _extract_heads_fast_loop(
        self,
        trunc_ids: List[int],
        q_pos_list: List[int],
        left: np.ndarray,
        right: np.ndarray,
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

                for l_idx in range(self.max_layer + 1):
                    layer = self.model.model.layers[l_idx]
                    if l_idx in self.heads_by_layer:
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

                        for h in self.heads_by_layer[l_idx]:
                            kvh = h // self.group_size
                            q_out = q[0, h].to(torch.float32)
                            k_all = k[0, kvh].to(torch.float32)
                            results[(l_idx, h)] = compute_head_source_matrix_indexed(
                                q_out, k_all, q_pos_t, left_t, right_t, scale, chunk_size=chunk_size
                            )
                        del normed, q_hs, q_raw, k_raw, q, k

                    if l_idx < self.max_layer:
                        out = layer(hs, attention_mask=None, position_ids=pos_ids, position_embeddings=pe, use_cache=False)
                        hs = out[0] if isinstance(out, tuple) else out
                del hs, pos_ids, pe, cos, sin
        finally:
            del inp, q_pos_t, left_t, right_t
        return results

    def score_call(
        self,
        traj: Dict[str, Any],
        call_id: str,
        unit_map: Dict[str, Dict[str, Any]],
        call_map: Dict[str, Dict[str, Any]],
        *,
        only_uids: Optional[Set[str]] = None,
        strip_target_unit_ids: Optional[Set[str]] = None,
    ) -> Dict[str, Tuple[Dict[str, float], float]]:
        tid = traj["trajectory_id"]
        ckey = (tid, call_id)
        if ckey in self.call_cache:
            return self.call_cache[ckey]

        built = build_call_prompt_and_spans(
            traj, call_id, unit_map, call_map, self.tokenizer,
            strip_target_unit_ids=strip_target_unit_ids,
        )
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

        use_yarn = eff_len > self.native_max_pos
        if use_yarn:
            self.yarn_calls += 1
        self.max_seq_len_seen = max(self.max_seq_len_seen, eff_len)
        chunk_size = 64 if eff_len > 32768 else 128

        try:
            per_head_mats = self._extract_heads_fast_loop(trunc_ids, q_pos_list, left, right, use_yarn, chunk_size)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.oom_fallbacks += 1
            print(f"[WARN OOM] {tid}::{call_id} eff_len={eff_len}, retrying chunk_size=16", flush=True)
            per_head_mats = self._extract_heads_fast_loop(trunc_ids, q_pos_list, left, right, use_yarn, 16)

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
    scorer: MemoryFlowScorer,
    ds_tag: str,
    gold_path: Path,
    *,
    strip_target_tags: bool = False,
    reuse_intermediate_cache: Optional[Dict[Tuple[str, str], Dict[str, Tuple[Dict[str, float], float]]]] = None,
) -> Tuple[Dict[str, Any], Dict[Tuple[str, str], Dict[str, Tuple[Dict[str, float], float]]]]:
    data = load_dataset(gold_path)
    scorer.reset_stats(preserve_call_cache=reuse_intermediate_cache)
    t0 = time.perf_counter()

    flat_top5, flat_top10 = [], []
    forest_nat, forest_top5, forest_top10 = [], [], []
    diag_rows = []

    trajs = data.get("trajectories", [])
    n_trajs = len(trajs)
    for ti, traj in enumerate(trajs, 1):
        unit_map, call_map, unit_to_call = index_trajectory(traj)
        # Calls whose outputs are visible in some later call (intermediate calls -> cache all output units once)
        referenced_calls: Set[str] = {
            unit_to_call[u]
            for c in traj.get("calls", [])
            for u in c.get("visible_unit_ids", [])
            if u in unit_to_call
        }
        targets_by_call: Dict[str, Set[str]] = defaultdict(set)
        for t in traj.get("targets", []):
            targets_by_call[t["call_id"]].add(t["unit_id"])
        strip_uids = {t["unit_id"] for t in traj.get("targets", [])} if strip_target_tags else None

        for target in traj.get("targets", []):
            tid = target["target_id"]
            cid = target["call_id"]
            uid = target["unit_id"]

            def local_fn(dst_uid: str, dst_cid: str) -> Dict[str, float]:
                is_tgt_call = (dst_cid in targets_by_call)
                st = strip_uids if (strip_target_tags and is_tgt_call) else None
                # Pure non-referenced target call -> extract ONLY target units (50x faster on DR2 10K reports!)
                only_u = targets_by_call[dst_cid] if (is_tgt_call and dst_cid not in referenced_calls) else None
                res = scorer.score_call(
                    traj, dst_cid, unit_map, call_map,
                    only_uids=only_u, strip_target_unit_ids=st,
                )
                return res.get(dst_uid, ({}, 0.0))[0]

            # M1 Flat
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

            # M1 + M2 Decoupled Forest (frozen opt_v2: tk=8, hr=0.25, cum=0.90, mr=0.10, min_branch_mass=0.01)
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

        if ti % 5 == 0 or ti == n_trajs:
            print(
                f"[{scorer.spec['name']} | {ds_tag}] {ti}/{n_trajs} trajs | "
                f"fwds={scorer.forward_passes} yarn={scorer.yarn_calls} maxL={scorer.max_seq_len_seen} "
                f"t={time.perf_counter()-t0:.1f}s peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    method_key = f"mf_{scorer.backbone_key}"

    meta = {
        "method": scorer.spec["name"],
        "backbone": scorer.model_path,
        "dataset": ds_tag,
        "strip_target_tags": strip_target_tags,
        "reused_unmodified_intermediate_cache": reuse_intermediate_cache is not None,
        "frozen_heads": [list(h) for h in scorer.heads],
        "frozen_weights_norm": {f"{l}_{h}": round(w, 6) for (l, h), w in scorer.head_weights.items()},
        "m2_params": {"hop_top_k": 8, "hop_rel_floor": 0.25, "max_depth": 12, "leaf_cum_mass": 0.90, "leaf_rel_max": 0.10, "leaf_top_k": 10, "min_branch_mass": 0.01},
        "n_targets": len(flat_top10),
        "forward_passes": scorer.forward_passes,
        "total_tokens_processed": scorer.total_tokens_processed,
        "yarn_calls": scorer.yarn_calls,
        "max_seq_len_seen": scorer.max_seq_len_seen,
        "oom_fallbacks": scorer.oom_fallbacks,
        "load_seconds": round(scorer.load_seconds, 3),
        "runtime_seconds": round(elapsed, 3),
        "per_target_seconds": round(elapsed / max(len(flat_top10), 1), 4),
        "peak_vram_gib": round(peak_vram, 3),
    }

    summary = {"meta": meta, "scores": {}}
    for vtag, preds in [
        ("flat_top5", flat_top5),
        ("flat_top10", flat_top10),
        ("forest_nat", forest_nat),
        ("forest_top5", forest_top5),
        ("forest_top10", forest_top10),
    ]:
        p_out = PRED_DIR / f"{method_key}_{ds_tag}_{vtag}.json"
        s_out = SCORES_DIR / f"{method_key}_{ds_tag}_{vtag}_eval.json"
        p_out.write_text(json.dumps({"meta": dict(meta, variant=vtag), "predictions": preds}, ensure_ascii=False, indent=2), encoding="utf-8")
        rep = run_scorer(gold_path, p_out, s_out)
        print(format_brief_line(f"{method_key}/{ds_tag}/{vtag}", rep), flush=True)
        summary["scores"][vtag] = {k: rep[k] for k in ("counts", "final_metrics", "intermediate_metrics", "unsupported_metrics")}
        if ds_tag == "genmem100":
            blind_gold = DATA_DIR / "genmem_blind_gold_v1.json"
            s_blind = SCORES_DIR / f"{method_key}_genmem_blind_{vtag}_eval.json"
            rep_b = run_scorer(blind_gold, p_out, s_blind)
            print(format_brief_line(f"{method_key}/genmem_blind/{vtag}", rep_b), flush=True)
            summary["scores"][f"blind_{vtag}"] = {k: rep_b[k] for k in ("counts", "final_metrics", "intermediate_metrics", "unsupported_metrics")}
        if ds_tag == "moduleb150":
            sub = score_module_b_subdomains(gold_path, p_out)
            (SCORES_DIR / f"{method_key}_moduleb150_{vtag}_subdomains.json").write_text(json.dumps(sub, indent=2), encoding="utf-8")
            summary["scores"][f"{vtag}_subdomains"] = sub

    (SCORES_DIR / f"{method_key}_{ds_tag}_evmass_diag.json").write_text(json.dumps(diag_rows, indent=2), encoding="utf-8")

    target_calls_all = {(t_tr["trajectory_id"], tgt["call_id"]) for t_tr in trajs for tgt in t_tr.get("targets", [])}
    inter_cache = {k: v for k, v in scorer.call_cache.items() if k not in target_calls_all}
    gc.collect()
    torch.cuda.empty_cache()
    return summary, inter_cache


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", choices=["qwen25", "qwen3"], required=True)
    p.add_argument("--gpu", type=int, default=7)
    p.add_argument(
        "--datasets",
        nargs="+",
        default=["genmem100", "dr2_100", "dr2_100_tagstripped", "moduleb150"],
    )
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        gpu_idx = check_gpu_idle_or_fail(args.gpu)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        print(f"[MemoryFlow] Locked strictly idle GPU {gpu_idx}", flush=True)
    else:
        gpu_idx = int(os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0])
        check_gpu_idle_or_fail(gpu_idx)
        print(f"[MemoryFlow] Verified pre-locked GPU {gpu_idx} is strictly idle", flush=True)

    scorer = MemoryFlowScorer(args.backbone)
    print(f"[MemoryFlow] Loaded {scorer.spec['name']} in {scorer.load_seconds:.2f}s | sha256={scorer.sha256_before[:16]}...", flush=True)

    ds_map = {
        "genmem100": (DATA_DIR / "genmem_100_gold_v1.json", False),
        "dr2_100": (DATA_DIR / "dr2_100_gold_v1.json", False),
        "dr2_100_tagstripped": (DATA_DIR / "dr2_100_gold_v1.json", True),
        "moduleb150": (DATA_DIR / "module_b_150_gold_v1.json", False),
    }

    all_res = {}
    dr2_inter_cache = None
    for ds_tag in args.datasets:
        gpath, strip_tags = ds_map[ds_tag]
        print(f"\n=== Running {scorer.spec['name']} on {ds_tag} (strip_tags={strip_tags}) ===", flush=True)
        reuse = dr2_inter_cache if ds_tag == "dr2_100_tagstripped" else None
        res, icache = run_one_dataset(scorer, ds_tag, gpath, strip_target_tags=strip_tags, reuse_intermediate_cache=reuse)
        all_res[ds_tag] = res
        if ds_tag == "dr2_100":
            dr2_inter_cache = icache

    sha_after = compute_oproj_sha256(scorer.model)
    assert sha_after == scorer.sha256_before, "CRITICAL: o_proj weights changed!"
    print(f"\n[MemoryFlow] Weight SHA-256 verified unchanged: {sha_after[:16]}...", flush=True)

    out_sum = SCORES_DIR / f"mf_{args.backbone}_wave1_summary.json"
    out_sum.write_text(json.dumps({"sha256_verified": sha_after, "datasets": all_res}, indent=2), encoding="utf-8")

    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[MemoryFlow {args.backbone} DONE]", flush=True)


if __name__ == "__main__":
    main()
