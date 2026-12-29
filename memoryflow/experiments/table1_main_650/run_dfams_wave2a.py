#!/usr/bin/env python3
"""Wave 2A Runner 1: True DFAMS (ACL 2026, Qwen2.5-7B-Instruct, 2000-d L23+L18 DIF + 3-seed Align-MLP).

Strictly reuses the read-only Stage 1 DIF neuron index and Stage 2 Align-MLP checkpoints trained ONLY
on the 18 GenMem probe trajectories (100% zero-leakage on GenMem-Blind, DR2-100, and ModuleB-150).

Long-context & memory engineering matching Wave 1:
  - Direct Flash-SDPA layer loop (`attention_mask=None`, `use_cache=False`, skipping `lm_head`).
  - Early-stops right after `max_layer = max(top_layers) = 23`.
  - Dynamic YaRN (`factor=4.0, orig=32768, max=131072`) engaged ONLY when `seq_len > 32768`.
  - On-demand lazy call extraction (only forwards calls actually visited by Flat targets or M2 Forest).
  - Zero weight updates (`torch.inference_mode()`, `requires_grad_(False)`, SHA-256 verified).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mf_common import (
    BASE_DIR,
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
DFAMS_CACHE_DIR = BASE_DIR / "cache" / "dfams_true"
STAGE1_JSON = DFAMS_CACHE_DIR / "stage1_ffn_shapley" / "dif_selected_neurons.json"
CKPT_DIR = DFAMS_CACHE_DIR / "checkpoints"


def compute_upproj_sha256(model) -> str:
    h = hashlib.sha256()
    for layer in model.model.layers:
        arr = layer.mlp.up_proj.weight.detach().cpu().contiguous().view(torch.uint8).numpy()
        h.update(arr.tobytes())
    return h.hexdigest()


class AlignMLP(nn.Module):
    """Exact DFAMS Appendix G / `ImprovedProbe` 3-layer MLP: 2000 -> 512 -> 512 -> 2000."""

    def __init__(
        self,
        input_size: int = 2000,
        hidden_size: int = 512,
        output_size: int = 2000,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layer_norm_input = nn.LayerNorm(normalized_shape=input_size)
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)
        self.silu = nn.SiLU()
        self.dropout = nn.Dropout(p=dropout)
        self.layer_norm1 = nn.LayerNorm(normalized_shape=hidden_size)
        self.layer_norm2 = nn.LayerNorm(normalized_shape=hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm_input(x)
        x = self.dropout(self.layer_norm1(self.silu(self.fc1(x))))
        x = self.dropout(self.layer_norm2(self.silu(self.fc2(x))))
        return self.fc3(x)


class TrueDFAMSScorer:
    def __init__(self, seeds: Sequence[int] = (0, 1, 2), forest_temp: float = 0.07) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.stage1 = json.loads(STAGE1_JSON.read_text(encoding="utf-8"))
        self.top_layers: List[int] = [int(x) for x in self.stage1["top_layers"]]
        self.max_layer = max(self.top_layers)
        self.layer_indices: Dict[int, List[int]] = {
            int(k): [int(i) for i in v] for k, v in self.stage1["layer_indices"].items()
        }
        self.dif_dim = int(self.stage1["total_dif_dim"])
        self.native_max_pos = 32768
        self.forest_temp = forest_temp

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True, use_fast=True)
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
        self.oproj_sha_before = compute_oproj_sha256(self.model)
        self.upproj_sha_before = compute_upproj_sha256(self.model)
        expected_up = self.stage1.get("up_proj_sha256")
        if expected_up and expected_up != self.upproj_sha_before:
            raise RuntimeError(f"up_proj SHA256 mismatch vs stage1! got={self.upproj_sha_before} exp={expected_up}")

        self.native_rotary_emb = self.model.model.rotary_emb
        self.yarn_rotary_emb = make_yarn_rotary_emb(self.model, factor=4.0, max_pos=131072, orig_max_pos=32768)

        self.layer_idx_tensors: Dict[int, torch.Tensor] = {
            l: torch.tensor(self.layer_indices[l], dtype=torch.long, device="cuda") for l in self.top_layers
        }

        self.align_models: List[AlignMLP] = []
        for s in seeds:
            ckpt_path = CKPT_DIR / f"align_mlp_cl_pcl_seed{s}.pt"
            m = AlignMLP(input_size=self.dif_dim, hidden_size=512, output_size=self.dif_dim, dropout=0.1).to("cuda")
            sd = torch.load(ckpt_path, map_location="cuda")
            m.load_state_dict(sd)
            m.eval()
            m.requires_grad_(False)
            self.align_models.append(m)

        self.load_seconds = time.perf_counter() - t0
        self.reset_stats()

    def reset_stats(self) -> None:
        self.forward_passes = 0
        self.total_tokens_processed = 0
        self.yarn_calls = 0
        self.max_seq_len_seen = 0
        self.oom_fallbacks = 0
        self._active_traj_id: Optional[str] = None
        self._call_proj_cache: Dict[str, Dict[str, np.ndarray]] = {}
        torch.cuda.reset_peak_memory_stats()

    def start_trajectory(self, traj_id: str) -> None:
        if self._active_traj_id != traj_id:
            self._call_proj_cache.clear()
            self._active_traj_id = traj_id

    def _extract_dif_seq_fast(self, input_ids: List[int], use_yarn: bool) -> torch.Tensor:
        """Direct Flash-SDPA loop up to max_layer, hooking only selected mlp.up_proj neurons."""
        seq_len = len(input_ids)
        inp = torch.tensor([input_ids], dtype=torch.long, device="cuda")
        rot_emb = self.yarn_rotary_emb if use_yarn else self.native_rotary_emb

        captured: Dict[int, torch.Tensor] = {}
        hooks = []

        def make_hook(l_idx: int):
            idx_t = self.layer_idx_tensors[l_idx]

            def hook_fn(_mod, _inp, out):
                captured[l_idx] = out[0, :, idx_t].detach().float()

            return hook_fn

        for l_idx in self.top_layers:
            hooks.append(self.model.model.layers[l_idx].mlp.up_proj.register_forward_hook(make_hook(l_idx)))

        try:
            with torch.inference_mode():
                hs = self.model.model.embed_tokens(inp)
                pos_ids = torch.arange(seq_len, device="cuda").unsqueeze(0)
                pe = rot_emb(hs, pos_ids)
                for l_idx in range(self.max_layer + 1):
                    layer = self.model.model.layers[l_idx]
                    out = layer(hs, attention_mask=None, position_ids=pos_ids, position_embeddings=pe, use_cache=False)
                    hs = out[0] if isinstance(out, tuple) else out
                del hs, pos_ids, pe
        finally:
            for h in hooks:
                h.remove()
            del inp

        # Preserve EXACT top_layers order [23, 18] matching trained AlignMLP weights!
        dif_seq = torch.cat([captured[l] for l in self.top_layers], dim=-1)  # [seq_len, 2000] float32
        captured.clear()
        return dif_seq

    def verify_fast_loop_equivalence(self, sample_ids: List[int]) -> float:
        """Verify fast loop matches standard model.model(input_ids, use_cache=False) on a short call."""
        dif_fast = self._extract_dif_seq_fast(sample_ids, use_yarn=False)
        captured: Dict[int, torch.Tensor] = {}
        hooks = []
        for l_idx in self.top_layers:
            idx_t = self.layer_idx_tensors[l_idx]
            hooks.append(
                self.model.model.layers[l_idx].mlp.up_proj.register_forward_hook(
                    lambda _m, _i, out, li=l_idx, it=idx_t: captured.__setitem__(li, out[0, :, it].detach().float())
                )
            )
        try:
            inp = torch.tensor([sample_ids], dtype=torch.long, device="cuda")
            with torch.inference_mode():
                _ = self.model.model(input_ids=inp, use_cache=False)
            del inp
        finally:
            for h in hooks:
                h.remove()
        dif_ref = torch.cat([captured[l] for l in self.top_layers], dim=-1)
        diff = float((dif_fast - dif_ref).abs().max().item())
        mad = float((dif_fast - dif_ref).abs().mean().item())
        max_v = float(dif_ref.abs().max().item())
        min_cos = float(F.cosine_similarity(dif_fast, dif_ref, dim=-1).min().item())
        print(f"[DFAMS Equiv] max_abs={diff:.4f} mean_abs={mad:.5f} max_val={max_v:.2f} min_cos={min_cos:.6f}", flush=True)
        assert min_cos > 0.999, f"Cosine similarity too low: {min_cos}"
        del dif_fast, dif_ref, captured
        return diff

    def _get_call_projected_vecs(
        self,
        traj: Dict[str, Any],
        call_id: str,
        unit_map: Dict[str, Dict[str, Any]],
        call_map: Dict[str, Dict[str, Any]],
    ) -> Dict[str, np.ndarray]:
        if call_id in self._call_proj_cache:
            return self._call_proj_cache[call_id]

        sp = build_call_prompt_and_spans(traj, call_id, unit_map, call_map, self.tokenizer)
        input_ids = sp["input_ids"]
        seq_len = len(input_ids)
        use_yarn = seq_len > self.native_max_pos
        if use_yarn:
            self.yarn_calls += 1
        self.max_seq_len_seen = max(self.max_seq_len_seen, seq_len)

        dif_seq = self._extract_dif_seq_fast(input_ids, use_yarn=use_yarn)
        self.forward_passes += 1
        self.total_tokens_processed += seq_len

        all_spans: Dict[str, Tuple[int, int]] = {}
        all_spans.update(sp["source_token_ranges"])
        all_spans.update(sp["output_token_ranges"])
        uids = list(all_spans.keys())
        if not uids:
            del dif_seq
            self._call_proj_cache[call_id] = {}
            return {}

        # Mean-pool on GPU for speed, then project through 3-seed AlignMLP ensemble
        raw_vecs = []
        for uid in uids:
            ts, te = all_spans[uid]
            ts_c = max(0, min(seq_len, int(ts)))
            te_c = max(0, min(seq_len, int(te)))
            if te_c > ts_c:
                raw_vecs.append(dif_seq[ts_c:te_c].mean(dim=0))
            else:
                raw_vecs.append(torch.zeros(self.dif_dim, dtype=torch.float32, device="cuda"))
        mat = torch.stack(raw_vecs, dim=0)  # [N_units, 2000] on GPU
        del dif_seq, raw_vecs

        scale = 1.0 / math.sqrt(len(self.align_models))
        per_seed = []
        with torch.inference_mode():
            for m in self.align_models:
                r = F.normalize(m(mat), p=2, dim=-1) * scale
                per_seed.append(r.cpu().numpy().astype(np.float32))
        del mat
        stacked = np.concatenate(per_seed, axis=1)  # [N_units, 6000]
        proj_map = {u: stacked[i] for i, u in enumerate(uids)}
        self._call_proj_cache[call_id] = proj_map
        return proj_map

    def score_unit_in_call(
        self,
        traj: Dict[str, Any],
        dst_uid: str,
        dst_cid: str,
        unit_map: Dict[str, Dict[str, Any]],
        call_map: Dict[str, Dict[str, Any]],
        *,
        for_forest: bool = False,
    ) -> Dict[str, float]:
        cvecs = self._get_call_projected_vecs(traj, dst_cid, unit_map, call_map)
        if dst_uid not in cvecs:
            return {}
        tv = cvecs[dst_uid]
        vis_ids = call_map[dst_cid].get("visible_unit_ids", [])
        raw_sims: Dict[str, float] = {}
        for suid in vis_ids:
            sv = cvecs.get(suid)
            if sv is not None:
                raw_sims[suid] = float(np.dot(tv, sv))
        if not for_forest or self.forest_temp is None or not raw_sims:
            return raw_sims
        mx = max(raw_sims.values())
        return {u: math.exp((s - mx) / self.forest_temp) for u, s in raw_sims.items()}


def run_one_dataset(scorer: TrueDFAMSScorer, ds_tag: str, gold_path: Path) -> Dict[str, Any]:
    data = load_dataset(gold_path)
    scorer.reset_stats()
    t0 = time.perf_counter()

    flat_top5, flat_top10 = [], []
    forest_nat, forest_top5, forest_top10 = [], [], []

    trajs = data.get("trajectories", [])
    for ti, traj in enumerate(trajs, 1):
        tid_traj = traj["trajectory_id"]
        scorer.start_trajectory(tid_traj)
        unit_map, call_map, unit_to_call = index_trajectory(traj)

        for target in traj.get("targets", []):
            tid = target["target_id"]
            cid = target["call_id"]
            uid = target["unit_id"]

            raw = scorer.score_unit_in_call(traj, uid, cid, unit_map, call_map, for_forest=False)
            leaf_only = {u: s for u, s in raw.items() if unit_map.get(u, {}).get("source_type") in LEAF_SOURCE_TYPES}
            ranked = rank_score_dict(leaf_only)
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

            tr = trace_forest(
                uid, cid, unit_map, unit_to_call,
                lambda du, dc: scorer.score_unit_in_call(traj, du, dc, unit_map, call_map, for_forest=True),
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

        if ti % 10 == 0 or ti == len(trajs):
            print(
                f"[DFAMS {ds_tag}] {ti}/{len(trajs)} trajs | fwds={scorer.forward_passes} "
                f"yarn={scorer.yarn_calls} max_seq={scorer.max_seq_len_seen} "
                f"elapsed={time.perf_counter()-t0:.1f}s peak_vram={torch.cuda.max_memory_allocated()/1024**3:.2f} GiB",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    n_targets = len(flat_top5)

    base_meta = {
        "method_family": "dfams_true_qwen25",
        "backbone": MODEL_PATH,
        "top_layers": scorer.top_layers,
        "dif_dim": scorer.dif_dim,
        "forest_temp": scorer.forest_temp,
        "dataset": ds_tag,
        "n_targets": n_targets,
        "forward_passes": scorer.forward_passes,
        "total_tokens_processed": scorer.total_tokens_processed,
        "yarn_calls": scorer.yarn_calls,
        "max_seq_len_seen": scorer.max_seq_len_seen,
        "oom_fallbacks": scorer.oom_fallbacks,
        "runtime_seconds": round(elapsed, 3),
        "per_target_seconds": round(elapsed / max(n_targets, 1), 4),
        "peak_vram_gib": round(peak_vram, 3),
    }

    summary = {"meta": base_meta, "reports": {}}
    outputs = [
        ("flat_top5", flat_top5),
        ("flat_top10", flat_top10),
        ("forest_nat", forest_nat),
        ("forest_top5", forest_top5),
        ("forest_top10", forest_top10),
    ]
    for tag, preds in outputs:
        p_out = PRED_DIR / f"dfams_true_qwen25_{ds_tag}_{tag}.json"
        e_out = SCORES_DIR / f"dfams_true_qwen25_{ds_tag}_{tag}_eval.json"
        p_out.write_text(
            json.dumps({"meta": dict(base_meta, variant=tag), "predictions": preds}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        rep = run_scorer(gold_path, p_out, e_out)
        print(format_brief_line(f"DFAMS {ds_tag} {tag}", rep), flush=True)
        summary["reports"][tag] = {
            "final": rep["final_metrics"]["overall_supported"],
            "buckets": rep["final_metrics"]["by_source_bucket"],
            "intermediate": rep["intermediate_metrics"]["overall"],
            "unsupported": rep["unsupported_metrics"],
        }
        if ds_tag == "genmem100":
            blind_gold = DATA_DIR / "genmem_blind_gold_v1.json"
            e_blind = SCORES_DIR / f"dfams_true_qwen25_genmem_blind_{tag}_eval.json"
            rep_b = run_scorer(blind_gold, p_out, e_blind)
            print(format_brief_line(f"DFAMS genmem_blind {tag}", rep_b), flush=True)
            summary["reports"][f"blind_{tag}"] = {
                "final": rep_b["final_metrics"]["overall_supported"],
                "buckets": rep_b["final_metrics"]["by_source_bucket"],
                "intermediate": rep_b["intermediate_metrics"]["overall"],
                "unsupported": rep_b["unsupported_metrics"],
            }
        if ds_tag == "moduleb150":
            sub_rep = score_module_b_subdomains(gold_path, p_out)
            (SCORES_DIR / f"dfams_true_qwen25_moduleb150_{tag}_subdomains.json").write_text(
                json.dumps(sub_rep, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            summary["reports"][f"subdomains_{tag}"] = sub_rep

    scorer._call_proj_cache.clear()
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
        print(f"[DFAMS] Locked strictly idle GPU {gpu_idx}", flush=True)
    else:
        gpu_idx = int(os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0])
        check_gpu_idle_or_fail(gpu_idx)
        print(f"[DFAMS] Verified pre-locked GPU {gpu_idx} is strictly idle", flush=True)

    scorer = TrueDFAMSScorer(seeds=(0, 1, 2), forest_temp=0.07)
    print(
        f"[DFAMS] Loaded Qwen2.5-7B + 3-seed AlignMLP in {scorer.load_seconds:.2f}s | "
        f"layers={scorer.top_layers} | up_proj_sha={scorer.upproj_sha_before[:16]}... "
        f"o_proj_sha={scorer.oproj_sha_before[:16]}...",
        flush=True,
    )

    # Quick equivalence check on a short 64-token synthetic sequence
    eq_diff = scorer.verify_fast_loop_equivalence(list(range(100, 164)))
    print(f"[DFAMS] Fast-loop vs HF model.model max_abs_diff = {eq_diff:.3e}", flush=True)
    assert eq_diff < 2.0, f"Fast-loop mismatch too large: {eq_diff}"

    ds_map = {
        "genmem100": DATA_DIR / "genmem_100_gold_v1.json",
        "dr2_100": DATA_DIR / "dr2_100_gold_v1.json",
        "moduleb150": DATA_DIR / "module_b_150_gold_v1.json",
    }

    all_res = {}
    for ds_tag in args.datasets:
        print(f"\n=== Running True DFAMS (Qwen2.5-7B) on {ds_tag} ===", flush=True)
        all_res[ds_tag] = run_one_dataset(scorer, ds_tag, ds_map[ds_tag])

    up_after = compute_upproj_sha256(scorer.model)
    op_after = compute_oproj_sha256(scorer.model)
    assert up_after == scorer.upproj_sha_before, "CRITICAL: up_proj weights changed!"
    assert op_after == scorer.oproj_sha_before, "CRITICAL: o_proj weights changed!"
    print(f"\n[DFAMS] Weight SHA-256 verified unchanged: up_proj={up_after[:16]}... o_proj={op_after[:16]}...", flush=True)

    out_sum = SCORES_DIR / "dfams_true_qwen25_wave2a_summary.json"
    out_sum.write_text(
        json.dumps(
            {
                "up_proj_sha256_verified": up_after,
                "o_proj_sha256_verified": op_after,
                "fast_loop_max_abs_diff": eq_diff,
                "datasets": all_res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    print("[DFAMS Wave 2A DONE]", flush=True)


if __name__ == "__main__":
    main()
