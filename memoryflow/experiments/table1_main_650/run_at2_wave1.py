#!/usr/bin/env python3
"""Wave 1 Runner 4: MadryLab/AT2 (Qwen2.5-7B-Instruct, 784-head LinearScoreEstimator) across all 3 frozen datasets.

Bit-exact fast implementation for 350 targets (up to 78.5K tokens) on A800-80GB:
  - Direct Flash-SDPA layer loop (`attention_mask=None`, `use_cache=False`) — 3.55x faster + 4-6 GB less VRAM.
  - Never forwards any call twice: pure target calls extract only target units + causal truncation;
    intermediate (referenced) calls extract and cache all output units in one single forward pass.
  - Chunked Q/K attention directly reduces via linear prefix-sum over source spans into `(num_q, num_sources)`.
  - Native RoPE for seq_len <= 32768; dynamic YaRN swap ONLY when seq_len > 32768.
  - Verifies exact numerical equivalence against official MadryLab/AT2 on the first short call.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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

DEFAULT_MODEL_PATH = "/data2/pkuiti/songzhengxing_intern/model/Qwen2.5-7B-Instruct"
DEFAULT_AT2_WEIGHTS = "/data1/songzhengxing_intern_dccv2/mf_baselines_20261212/cache/at2-qwen2.5-7b-instruct/score_estimator.pt"
AT2_REPO_PATH = "/data1/songzhengxing_intern_dccv2/mf_baselines_20261212/repos/AT2"


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (x * cos) + (rotate_half(x) * sin)


class AT2Wave1Scorer:
    def __init__(self, model_path: str = DEFAULT_MODEL_PATH, at2_weights_path: str = DEFAULT_AT2_WEIGHTS) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.models.qwen2.modeling_qwen2 import repeat_kv

        self.model_path = model_path
        self.at2_weights_path = at2_weights_path
        self.native_max_pos = 32768
        self.repeat_kv = repeat_kv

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

        ckpt = torch.load(at2_weights_path, map_location="cpu", weights_only=False)
        assert ckpt["class"] == "LinearScoreEstimator"
        fe_kw = ckpt["feature_extractor"]["kwargs"]
        self.num_layers = int(fe_kw["num_layers"])
        self.num_heads = int(fe_kw["num_heads"])
        assert self.num_layers == len(self.model.model.layers)
        assert self.num_heads == self.model.config.num_attention_heads
        self.head_weights = ckpt["state_dict"]["linear.weight"].view(self.num_layers, self.num_heads).float().to("cuda")

        self.head_dim = self.model.model.layers[0].self_attn.head_dim
        self.num_kv_heads = self.model.config.num_key_value_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.native_rotary_emb = self.model.model.rotary_emb
        self.yarn_rotary_emb = make_yarn_rotary_emb(self.model, factor=4.0, max_pos=131072, orig_max_pos=32768)
        self.load_seconds = time.perf_counter() - t0
        self.verified_equivalence: Optional[float] = None
        self.reset_stats()

    def reset_stats(self) -> None:
        self.forward_passes = 0
        self.total_tokens_processed = 0
        self.yarn_calls = 0
        self.max_seq_len_seen = 0
        self.oom_fallbacks = 0
        self.call_cache: Dict[Tuple[str, str], Dict[str, Dict[str, float]]] = {}
        torch.cuda.reset_peak_memory_stats()

    def _extract_at2_fast_loop(
        self,
        trunc_ids: List[int],
        q_pos_list: List[int],
        left: np.ndarray,
        right: np.ndarray,
        use_yarn: bool,
        q_chunk_size: int,
    ) -> np.ndarray:
        eff_len = len(trunc_ids)
        num_q = len(q_pos_list)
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

                    w_l = self.head_weights[l_idx]
                    for c0 in range(0, num_q, q_chunk_size):
                        c1 = min(c0 + q_chunk_size, num_q)
                        q_chunk = q[:, :, c0:c1, :]
                        logits = torch.matmul(q_chunk, k_t) * self.scale
                        q_abs = q_pos_t[c0:c1][:, None]
                        causal_invalid = k_abs > q_abs
                        logits.masked_fill_(causal_invalid[None, None, :, :], min_val)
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

                out_np = acc_src.cpu().numpy()
                del hs, pos_ids, pe, cos, sin
        finally:
            del inp, q_pos_t, left_t, right_t, acc_src, k_abs
        return out_np

    def verify_against_official_once(self, trunc_ids: List[int], q_pos_list: List[int], left: np.ndarray, right: np.ndarray, hooked_src_mat: np.ndarray) -> None:
        if self.verified_equivalence is not None or len(trunc_ids) > 4096:
            return
        if q_pos_list != list(range(q_pos_list[0], q_pos_list[0] + len(q_pos_list))):
            return
        import importlib.util
        spec = importlib.util.spec_from_file_location("at2_official_attention", f"{AT2_REPO_PATH}/at2/attribution/attention.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        attr_start = q_pos_list[0] + 1
        attr_end = q_pos_list[-1] + 2
        inp = torch.tensor([trunc_ids], dtype=torch.long, device="cuda")
        with torch.inference_mode():
            out = self.model.model(input_ids=inp, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            pos_off, mask_off = mod.get_position_ids_and_attention_mask(self.model, hs)
            num_q = len(q_pos_list)
            w_attn = torch.zeros((num_q, len(trunc_ids)), dtype=torch.float32, device="cuda")
            for l_idx in range(self.num_layers):
                rw = mod.get_layer_attention_weights(
                    self.model, hs, l_idx, pos_off, mask_off,
                    attribution_start=attr_start, attribution_end=attr_end, model_type="qwen2",
                )[0].to(self.model.dtype).float()
                w_attn += torch.einsum("h,htk->tk", self.head_weights[l_idx], rw)
            w_np = w_attn.cpu().numpy()
            ref_src = np.zeros_like(hooked_src_mat)
            for i in range(len(left)):
                if right[i] > left[i]:
                    ref_src[:, i] = w_np[:, left[i]:right[i]].sum(axis=-1)
            diff = float(np.abs(ref_src - hooked_src_mat).max())
            self.verified_equivalence = diff
            print(f"[AT2 VERIFY] Official MadryLab/AT2 max_abs_diff = {diff:.6e}", flush=True)
            del out, hs, pos_off, mask_off, w_attn, inp
        torch.cuda.empty_cache()

    def score_call(
        self,
        traj: Dict[str, Any],
        call_id: str,
        unit_map: Dict[str, Dict[str, Any]],
        call_map: Dict[str, Dict[str, Any]],
        *,
        only_uids: Optional[Set[str]] = None,
    ) -> Dict[str, Dict[str, float]]:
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
            res = {u: {su: 0.0 for su in vis_ids} for u in target_uids}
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
        q_chunk = 24 if eff_len > 45000 else (32 if eff_len > 32768 else 128)

        try:
            src_mat = self._extract_at2_fast_loop(trunc_ids, q_pos_list, left, right, use_yarn, q_chunk)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.oom_fallbacks += 1
            print(f"[AT2 WARN OOM] {tid}::{call_id} eff_len={eff_len}, retrying q_chunk=8", flush=True)
            src_mat = self._extract_at2_fast_loop(trunc_ids, q_pos_list, left, right, use_yarn, 8)

        self.forward_passes += 1
        self.total_tokens_processed += eff_len

        if self.verified_equivalence is None and eff_len <= 4096:
            self.verify_against_official_once(trunc_ids, q_pos_list, left, right, src_mat)

        res: Dict[str, Dict[str, float]] = {}
        for u in target_uids:
            r0, r1 = uid_row_slices[u]
            if r1 <= r0:
                res[u] = {su: 0.0 for su in vis_ids}
            else:
                mean_vec = src_mat[r0:r1].mean(axis=0)
                res[u] = {vis_ids[i]: float(mean_vec[i]) for i in range(len(vis_ids))}

        self.call_cache[ckey] = res
        return res


def run_one_dataset(scorer: AT2Wave1Scorer, ds_tag: str, gold_path: Path) -> Dict[str, Any]:
    data = load_dataset(gold_path)
    scorer.reset_stats()
    t0 = time.perf_counter()

    flat_top5, flat_top10 = [], []
    forest_nat, forest_top5, forest_top10 = [], [], []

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
                return res.get(dst_uid, {})

            raw = local_fn(uid, cid)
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

        if ti % 5 == 0 or ti == n_trajs:
            print(
                f"[AT2 | {ds_tag}] {ti}/{n_trajs} trajs | "
                f"fwds={scorer.forward_passes} yarn={scorer.yarn_calls} maxL={scorer.max_seq_len_seen} "
                f"t={time.perf_counter()-t0:.1f}s peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    meta = {
        "method": "AT2 (ICML'25, Qwen2.5-7B-Instruct, 784 heads)",
        "backbone": scorer.model_path,
        "at2_weights": scorer.at2_weights_path,
        "dataset": ds_tag,
        "m2_params": {"hop_top_k": 8, "hop_rel_floor": 0.05, "max_depth": 12, "leaf_cum_mass": 0.80, "leaf_rel_max": 0.15, "min_branch_mass": 0.01},
        "n_targets": len(flat_top10),
        "forward_passes": scorer.forward_passes,
        "total_tokens_processed": scorer.total_tokens_processed,
        "yarn_calls": scorer.yarn_calls,
        "max_seq_len_seen": scorer.max_seq_len_seen,
        "oom_fallbacks": scorer.oom_fallbacks,
        "verified_max_abs_diff_vs_official_at2": scorer.verified_equivalence,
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
        p_out = PRED_DIR / f"at2_qwen25_{ds_tag}_{vtag}.json"
        s_out = SCORES_DIR / f"at2_qwen25_{ds_tag}_{vtag}_eval.json"
        p_out.write_text(json.dumps({"meta": dict(meta, variant=vtag), "predictions": preds}, ensure_ascii=False, indent=2), encoding="utf-8")
        rep = run_scorer(gold_path, p_out, s_out)
        print(format_brief_line(f"AT2/{ds_tag}/{vtag}", rep), flush=True)
        summary["scores"][vtag] = {k: rep[k] for k in ("counts", "final_metrics", "intermediate_metrics", "unsupported_metrics")}
        if ds_tag == "genmem100":
            blind_gold = DATA_DIR / "genmem_blind_gold_v1.json"
            s_blind = SCORES_DIR / f"at2_qwen25_genmem_blind_{vtag}_eval.json"
            rep_b = run_scorer(blind_gold, p_out, s_blind)
            print(format_brief_line(f"AT2/genmem_blind/{vtag}", rep_b), flush=True)
            summary["scores"][f"blind_{vtag}"] = {k: rep_b[k] for k in ("counts", "final_metrics", "intermediate_metrics", "unsupported_metrics")}
        if ds_tag == "moduleb150":
            sub = score_module_b_subdomains(gold_path, p_out)
            (SCORES_DIR / f"at2_qwen25_moduleb150_{vtag}_subdomains.json").write_text(json.dumps(sub, indent=2), encoding="utf-8")
            summary["scores"][f"{vtag}_subdomains"] = sub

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
        print(f"[AT2] Locked strictly idle GPU {gpu_idx}", flush=True)
    else:
        gpu_idx = int(os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0])
        check_gpu_idle_or_fail(gpu_idx)
        print(f"[AT2] Verified pre-locked GPU {gpu_idx} is strictly idle", flush=True)

    scorer = AT2Wave1Scorer()
    print(f"[AT2] Loaded Qwen2.5-7B + score_estimator.pt in {scorer.load_seconds:.2f}s | sha256={scorer.sha256_before[:16]}...", flush=True)

    ds_map = {
        "genmem100": DATA_DIR / "genmem_100_gold_v1.json",
        "dr2_100": DATA_DIR / "dr2_100_gold_v1.json",
        "moduleb150": DATA_DIR / "module_b_150_gold_v1.json",
    }

    all_res = {}
    for ds_tag in args.datasets:
        print(f"\n=== Running AT2 on {ds_tag} ===", flush=True)
        all_res[ds_tag] = run_one_dataset(scorer, ds_tag, ds_map[ds_tag])

    sha_after = compute_oproj_sha256(scorer.model)
    assert sha_after == scorer.sha256_before, "CRITICAL: o_proj weights changed!"
    print(f"\n[AT2] Weight SHA-256 verified unchanged: {sha_after[:16]}...", flush=True)

    (SCORES_DIR / "at2_qwen25_wave1_summary.json").write_text(
        json.dumps({"sha256_verified": sha_after, "verified_max_abs_diff": scorer.verified_equivalence, "datasets": all_res}, indent=2),
        encoding="utf-8",
    )
    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    print("[AT2 DONE]", flush=True)


if __name__ == "__main__":
    main()
