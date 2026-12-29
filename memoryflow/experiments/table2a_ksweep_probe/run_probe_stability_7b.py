#!/usr/bin/env python3
"""Part 1B: Probe-Size Stability Check (N_probe in {4, 8, 12, 16, 18}) for Qwen2.5-7B-Instruct.

Computes exact per-target Differential 2nd-Order Fisher Model Shapley (s = <g, W> in float64)
across the exact 18 GenMem Probe trajectories / 46 supported targets on GPU 5 (zero weight updates,
o_proj SHA-256 verified unchanged), then runs 200-trial trajectory-level subsampling stability analysis.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WS = Path("/data/pkuiti/songzhengxing_intern/mf_t2a_t4a_650_20261224")
DATA_DIR = Path("/data/pkuiti/songzhengxing_intern/mf_panelb_flashtrace_q3_20261222/data")
MODEL_PATH = "/data/pkuiti/songzhengxing_intern/model/Qwen2.5-7B-Instruct"
SCORES_DIR = WS / "scores" / "part1"

sys.path.insert(0, str(WS / "scripts"))
from mf_common import build_call_prompt_and_spans, index_trajectory, load_dataset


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
    non_root = []
    if apps:
        for line in apps.splitlines():
            pid = line.split(",")[0].strip()
            if not pid:
                continue
            user = subprocess.check_output(["ps", "-o", "user=", "-p", pid], text=True).strip()
            if user != "root":
                non_root.append((pid, user))
    if free_gib < min_free_gib or util > max_util or non_root:
        raise RuntimeError(f"GPU {gpu_index} unsafe: free={free_gib:.2f}GiB util={util}% non_root={non_root}")
    print(f"[GPU {gpu_index} GUARD] free={free_gib:.2f} GiB, util={util}%, non_root_apps=0", flush=True)


def compute_oproj_sha256_raw(model) -> str:
    h = hashlib.sha256()
    for layer in model.model.layers:
        w = layer.self_attn.o_proj.weight
        h.update(w.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def remove_token_spans(tokens: List[int], spans: List[Tuple[int, int]]) -> List[int]:
    if not spans:
        return list(tokens)
    merged: List[Tuple[int, int]] = []
    for a, b in sorted(spans):
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    out: List[int] = []
    cur = 0
    for a, b in merged:
        out.extend(tokens[cur:a])
        cur = b
    out.extend(tokens[cur:])
    return out


def compute_s_matrix(o_projs: List[torch.nn.Linear], num_heads: int) -> np.ndarray:
    """Exact streaming s[l, h] = <g_{l,h}, W_{l,h}> in float64 per head."""
    L = len(o_projs)
    out = np.zeros((L, num_heads), dtype=np.float64)
    for l, mod in enumerate(o_projs):
        w = mod.weight.detach()  # [hidden, hidden]
        g = mod.weight.grad.detach()
        hd = w.shape[1] // num_heads
        w_h = w.view(w.shape[0], num_heads, hd).to(torch.float64)
        g_h = g.view(g.shape[0], num_heads, hd).to(torch.float64)
        out[l] = (w_h * g_h).sum(dim=(0, 2)).cpu().numpy()
        mod.weight.grad = None
    return out


def phi_from_s(s_arr: np.ndarray) -> np.ndarray:
    """Exact 2nd-order block-Fisher Model Shapley from per-target s[N, L, H]:
       sum_phi = sum_n (-s_n - 0.5 * s_n^2) / N? Wait: match shapley_core.py exact formula!
       In shapley_core.py:
         first_order = -mean_n(s_n)
         second_order = -0.5 * mean_n(s_n^2)
         phi = first_order + second_order = -(mean_n(s_n) + 0.5 * mean_n(s_n^2))
       Verify sign: -s - 0.5 * s^2 averaged over N samples.
    """
    return -(s_arr.mean(axis=0) + 0.5 * (s_arr ** 2).mean(axis=0))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=5)
    args = p.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    verify_gpu5_safe(args.gpu)
    SCORES_DIR.mkdir(parents=True, exist_ok=True)

    split = load_dataset(DATA_DIR / "split_manifest.json")
    probe_sids = list(split["probe_sample_ids"])
    probe_cids = set(split["probe_case_ids"])
    gm = load_dataset(DATA_DIR / "genmem_100_gold_v1.json")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True, use_fast=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to("cuda")
        .eval()
    )
    sha_before = compute_oproj_sha256_raw(model)
    # Match shapley_core.prepare_model_for_oproj_probing: HF gradient_checkpointing requires model.train()
    # (Qwen2.5 has attention_dropout=0.0, zero dropout layers), dropping peak VRAM from ~76 GiB to ~24 GiB.
    model.config.use_cache = False
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    for param in model.parameters():
        param.requires_grad_(False)
    o_projs = [layer.self_attn.o_proj for layer in model.model.layers]
    for mod in o_projs:
        mod.weight.requires_grad_(True)
    num_heads = model.config.num_attention_heads
    num_layers = model.config.num_hidden_layers

    # Build 46 exact probe samples
    samples = []
    for tr in gm["trajectories"]:
        sid = tr["trajectory_id"].replace("genmem::", "")
        if sid not in probe_sids:
            continue
        unit_map, call_map, _ = index_trajectory(tr)
        for t in tr["targets"]:
            if not t.get("is_supported", False):
                continue
            cid = t["call_id"]
            uid = t["unit_id"]
            built = build_call_prompt_and_spans(tr, cid, unit_map, call_map, tokenizer)
            input_ids = built["input_ids"]
            p_len = built["prompt_tok_len"]
            prompt_ids = input_ids[:p_len]
            gen_ids = input_ids[p_len:]
            ts, te = built["output_token_ranges"][uid]
            out_l, out_r = ts - p_len, te - p_len
            if out_r <= out_l or out_l < 0:
                continue

            # Gold evidence spans visible in this call (union of final gold_source_sets + direct intermediate sources)
            gold_uids: Set[str] = set()
            fl = t.get("final_labels") or {}
            if isinstance(fl, dict):
                for sset in fl.get("gold_source_sets", []):
                    for x in sset:
                        gold_uids.add(x)
                for x in fl.get("gold_source_unit_ids", []):
                    gold_uids.add(x)
            il = t.get("intermediate_labels") or []
            if isinstance(il, list):
                for hop in il:
                    if isinstance(hop, dict) and hop.get("dst_unit_id") == uid:
                        for sset in hop.get("direct_source_sets", []):
                            for x in sset:
                                gold_uids.add(x)
                        for x in hop.get("gold_source_unit_ids", []):
                            gold_uids.add(x)
            src_ranges = built["source_token_ranges"]
            gold_spans = [src_ranges[u] for u in gold_uids if u in src_ranges and src_ranges[u][1] > src_ranges[u][0]]
            if not gold_spans:
                continue
            prompt_no_gold = remove_token_spans(prompt_ids, gold_spans)
            if len(prompt_ids) <= len(prompt_no_gold):
                continue
            samples.append({
                "sample_id": sid,
                "target_id": t["target_id"],
                "legacy_id": t.get("legacy_id", ""),
                "prompt_ids": prompt_ids,
                "prompt_no_gold": prompt_no_gold,
                "gen_ids": gen_ids,
                "out_l": out_l,
                "out_r": out_r,
            })

    assert len(samples) >= 40, f"Expected >=40 supported probe samples, got {len(samples)}"
    print(f"[Stability] Prepared {len(samples)} exact supported Probe targets across {len(probe_sids)} trajectories", flush=True)

    N = len(samples)
    s_full_all = np.zeros((N, num_layers, num_heads), dtype=np.float64)
    s_nogold_all = np.zeros((N, num_layers, num_heads), dtype=np.float64)
    losses_full, losses_nogold = [], []

    def run_pass(prompt_ids: List[int], gen_ids: List[int], out_l: int, out_r: int) -> Tuple[float, np.ndarray]:
        p_len = len(prompt_ids)
        seq = prompt_ids + gen_ids[:out_r]
        inp = torch.tensor([seq], dtype=torch.long, device="cuda")
        out = model.model(input_ids=inp, use_cache=False, output_attentions=False)
        target_h = out.last_hidden_state[0, p_len - 1 + out_l : p_len - 1 + out_r, :]
        logits = model.lm_head(target_h).float()
        targets = torch.tensor(gen_ids[out_l:out_r], dtype=torch.long, device="cuda")
        loss = F.cross_entropy(logits, targets, reduction="mean")
        lv = float(loss.item())
        loss.backward()
        s_mat = compute_s_matrix(o_projs, num_heads)
        del inp, out, target_h, logits, targets, loss
        return lv, s_mat

    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for i, smp in enumerate(samples):
        lf, sf = run_pass(smp["prompt_ids"], smp["gen_ids"], smp["out_l"], smp["out_r"])
        ln, sn = run_pass(smp["prompt_no_gold"], smp["gen_ids"], smp["out_l"], smp["out_r"])
        s_full_all[i] = sf
        s_nogold_all[i] = sn
        losses_full.append(lf)
        losses_nogold.append(ln)
        if (i + 1) % 10 == 0 or (i + 1) == N:
            dl = np.array(losses_nogold) - np.array(losses_full)
            print(
                f"  [{i+1:2d}/{N}] mean_dL={dl.mean():+.4f} (pos={(dl>0).mean()*100:.1f}%) "
                f"t={time.perf_counter()-t0:.1f}s peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB",
                flush=True,
            )

    sha_after = compute_oproj_sha256_raw(model)
    assert sha_after == sha_before, "CRITICAL: o_proj weights changed during stability probing!"
    elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

    np.savez(
        SCORES_DIR / "per_target_shapley_qwen25_7b.npz",
        s_full=s_full_all,
        s_nogold=s_nogold_all,
        sample_ids=np.array([s["sample_id"] for s in samples]),
        target_ids=np.array([s["target_id"] for s in samples]),
    )

    # Full 18-traj ranking check
    full_prov = phi_from_s(s_full_all) - phi_from_s(s_nogold_all)
    # Also load canonical scores_28x28.npz & top100 evR to evaluate canonical 5-head recovery
    evr_data = json.loads((SCORES_DIR / "part1_qwen25_top100_evr.json").read_text(encoding="utf-8"))
    evr_lookup = {(r["layer"], r["head"]): r["evR_used"] for r in evr_data["top100_rows"]}
    canonical_5 = {(19, 15), (15, 1), (19, 17), (16, 0), (22, 24)}

    def rank_heads(mat: np.ndarray) -> List[Tuple[int, int]]:
        items = [(float(mat[l, h]), l, h) for l in range(num_layers) for h in range(num_heads)]
        items.sort(reverse=True)
        return [(l, h) for _, l, h in items]

    ref_rank = rank_heads(full_prov)
    ref_top5 = set(ref_rank[:5])
    ref_top16 = set(ref_rank[:16])
    ref_19_15_rank = ref_rank.index((19, 15)) + 1
    print(f"[Stability] Full 18-traj (19,15) rank = #{ref_19_15_rank}/784 | Top-5 = {ref_rank[:5]}", flush=True)

    # Map trajectories -> sample indices
    traj_to_idxs: Dict[str, List[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        traj_to_idxs[s["sample_id"]].append(i)
    unique_trajs = sorted(traj_to_idxs.keys())

    # 200-trial trajectory-level bootstrap for N_probe in {4, 8, 12, 16, 18}
    rng = random.Random(20261224)
    stability_rows = []
    for n_tr in (4, 8, 12, 16, 18):
        n_trials = 1 if n_tr == 18 else 200
        ranks_1915 = []
        j5_list, j16_list, rec5_list = [], [], []
        for _ in range(n_trials):
            chosen = unique_trajs if n_tr == 18 else rng.sample(unique_trajs, n_tr)
            idxs = [idx for tid in chosen for idx in traj_to_idxs[tid]]
            mat = phi_from_s(s_full_all[idxs]) - phi_from_s(s_nogold_all[idxs])
            rk = rank_heads(mat)
            r19 = rk.index((19, 15)) + 1
            ranks_1915.append(r19)
            t5, t16 = set(rk[:5]), set(rk[:16])
            j5_list.append(len(t5 & ref_top5) / len(t5 | ref_top5))
            j16_list.append(len(t16 & ref_top16) / len(t16 | ref_top16))
            # Check how many of canonical 5 appear in Top-16 L<25 (passing evR >= 0.30)
            top16_pass = [lh for lh in rk[:16] if lh[0] < 25 and evr_lookup.get(lh, 0.0) >= 0.30]
            rec5_list.append(len(set(top16_pass[:5]) & canonical_5) / 5.0)
        row = {
            "n_probe_trajs": n_tr,
            "n_trials": n_trials,
            "rank_19_15_median": float(np.median(ranks_1915)),
            "rank_19_15_mean": round(float(np.mean(ranks_1915)), 2),
            "rank_19_15_top1_rate": round(float(np.mean([r == 1 for r in ranks_1915])) * 100.0, 2),
            "rank_19_15_top3_rate": round(float(np.mean([r <= 3 for r in ranks_1915])) * 100.0, 2),
            "rank_19_15_top5_rate": round(float(np.mean([r <= 5 for r in ranks_1915])) * 100.0, 2),
            "top5_jaccard_mean": round(float(np.mean(j5_list)), 4),
            "top16_jaccard_mean": round(float(np.mean(j16_list)), 4),
            "canonical5_recall_mean": round(float(np.mean(rec5_list)) * 100.0, 2),
        }
        stability_rows.append(row)
        print(
            f"  N_probe={n_tr:2d} ({n_trials:3d} trials): (19,15) med_rank={row['rank_19_15_median']:.1f} "
            f"Top1={row['rank_19_15_top1_rate']:5.1f}% Top3={row['rank_19_15_top3_rate']:5.1f}% | "
            f"J@5={row['top5_jaccard_mean']:.3f} J@16={row['top16_jaccard_mean']:.3f} | "
            f"Canon5_Rec={row['canonical5_recall_mean']:5.1f}%",
            flush=True,
        )

    out_report = {
        "meta": {
            "model_path": MODEL_PATH,
            "elapsed_sec": round(elapsed, 2),
            "peak_vram_gib": round(peak_vram, 3),
            "oproj_sha256_before": sha_before,
            "oproj_sha256_after": sha_after,
            "weights_unchanged": sha_after == sha_before,
            "mean_loss_full": round(float(np.mean(losses_full)), 4),
            "mean_loss_nogold": round(float(np.mean(losses_nogold)), 4),
            "mean_delta_loss": round(float(np.mean(np.array(losses_nogold) - np.array(losses_full))), 4),
            "positive_delta_rate": round(float(np.mean(np.array(losses_nogold) > np.array(losses_full))) * 100.0, 2),
        },
        "full_18_rank_19_15": ref_19_15_rank,
        "full_18_top16": ref_rank[:16],
        "stability_sweep": stability_rows,
    }
    (WS / "scores" / "probe_size_stability_7b.json").write_text(json.dumps(out_report, indent=2), encoding="utf-8")
    print("[Stability] DONE", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
