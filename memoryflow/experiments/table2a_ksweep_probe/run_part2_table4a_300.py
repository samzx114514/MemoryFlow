#!/usr/bin/env python3
"""Part 2: Table 4a Qwen Scaling Completion (Remaining 300 Targets: WideSearch-80 + ModC-120 + ModD-100).

Sequential Download-Run-Delete with STRICT disk guard on 244 GPU 5 (CUDA_VISIBLE_DEVICES=5):
  1. Qwen/Qwen2.5-1.5B-Instruct (~2.9 GiB) -> run 300 targets -> delete weights -> verify df
  2. Qwen/Qwen3-4B              (~7.5 GiB) -> run 300 targets -> delete weights -> verify df
  3. Qwen/Qwen3-14B            (~27.5 GiB) -> run 300 targets -> delete weights -> verify df

Uses EXACT frozen 5-head lists & normalized weights from 243:/data1/songzhengxing_intern_dccv2/mf_table4a_20261220/probe/,
verifies raw-bit o_proj SHA-256 against 243's probe_summary.json before and after evaluation,
and merges with completed 350-target results + Qwen2.5-7B & Qwen3-8B into unified 650-target Table 4a!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

WS = Path("/data/pkuiti/songzhengxing_intern/mf_t2a_t4a_650_20261224")
DATA_DIR = Path("/data/pkuiti/songzhengxing_intern/mf_panelb_flashtrace_q3_20261222/data")
TMP_MODEL_ROOT = Path("/data/pkuiti/songzhengxing_intern/tmp_models_gpu5")
META_DIR = WS / "meta"
PRED_DIR = WS / "predictions" / "part2"
SCORES_DIR = WS / "scores" / "part2"

sys.path.insert(0, str(WS / "scripts"))
import score_module_a  # type: ignore
from mf_common import (
    LEAF_SOURCE_TYPES,
    build_call_prompt_and_spans,
    format_brief_line,
    index_trajectory,
    load_dataset,
    make_yarn_rotary_emb,
    rank_score_dict,
    run_scorer,
    trace_forest,
)

MODELS_ORDER = [
    {
        "model_key": "qwen25_1.5b",
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "display_name": "MemoryFlow-Qwen2.5-1.5B",
        "size_gib_est": 3.2,
        "native_max_pos": 32768,
        "chunk_large": 64,
    },
    {
        "model_key": "qwen3_4b",
        "repo_id": "Qwen/Qwen3-4B",
        "display_name": "MemoryFlow-Qwen3-4B",
        "size_gib_est": 8.0,
        "native_max_pos": 40960,
        "chunk_large": 64,
    },
    {
        "model_key": "qwen3_14b",
        "repo_id": "Qwen/Qwen3-14B",
        "display_name": "MemoryFlow-Qwen3-14B",
        "size_gib_est": 28.5,
        "native_max_pos": 40960,
        "chunk_large": 32,
    },
]

REMAINING_300 = [
    ("widesearch80", DATA_DIR / "widesearch_80_gold_v1.json"),
    ("modulec120", DATA_DIR / "module_c_120_gold_v1.json"),
    ("moduled100", DATA_DIR / "module_d_100_gold_v1.json"),
]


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
    my_pid = str(os.getpid())
    non_root = []
    if apps:
        for line in apps.splitlines():
            pid = line.split(",")[0].strip()
            if not pid or pid == my_pid:
                continue
            user = subprocess.check_output(["ps", "-o", "user=", "-p", pid], text=True).strip()
            if user != "root":
                non_root.append((pid, user))
    print(f"[GPU {gpu_index} GUARD] free={free_gib:.2f} GiB, util={util}%, non_root_apps={len(non_root)}", flush=True)
    if free_gib < min_free_gib or util > max_util or non_root:
        raise RuntimeError(f"GPU {gpu_index} unsafe: free={free_gib:.2f}GiB util={util}% non_root={non_root}")


def get_data_avail_gib() -> float:
    st = os.statvfs("/data")
    return (st.f_bavail * st.f_frsize) / (1024 ** 3)


def wait_for_disk_guard(model_size_gib: float, safety_buffer_gib: float = 60.0, max_wait_min: int = 90) -> float:
    needed = model_size_gib + safety_buffer_gib
    waited = 0
    while True:
        avail = get_data_avail_gib()
        print(f"[DISK GUARD] /data avail={avail:.2f} GiB | required>={needed:.2f} GiB (model {model_size_gib:.1f} + 60)", flush=True)
        if avail >= needed:
            return avail
        if waited >= max_wait_min * 60:
            raise RuntimeError(f"Disk guard timeout: /data avail={avail:.2f} GiB < {needed:.2f} GiB after {max_wait_min}m")
        print(f"[DISK GUARD] Waiting 60s for /data space...", flush=True)
        time.sleep(60)
        waited += 60


KNOWN_FILES = {
    "Qwen/Qwen3-14B": [
        ("LICENSE", 11343),
        ("README.md", 16670),
        ("config.json", 728),
        ("configuration.json", 73),
        ("generation_config.json", 239),
        ("merges.txt", 1671853),
        ("model-00001-of-00008.safetensors", 3841788544),
        ("model-00002-of-00008.safetensors", 3963750816),
        ("model-00003-of-00008.safetensors", 3963750880),
        ("model-00004-of-00008.safetensors", 3963750880),
        ("model-00005-of-00008.safetensors", 3963750880),
        ("model-00006-of-00008.safetensors", 3963750880),
        ("model-00007-of-00008.safetensors", 3963750880),
        ("model-00008-of-00008.safetensors", 1912371880),
        ("model.safetensors.index.json", 36514),
        ("tokenizer.json", 11422654),
        ("tokenizer_config.json", 9732),
        ("vocab.json", 2776833),
    ],
}


def download_from_modelscope(repo_id: str, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    if repo_id in KNOWN_FILES:
        files = list(KNOWN_FILES[repo_id])
    else:
        api_url = f"https://www.modelscope.cn/api/v1/models/{repo_id}/repo/files?Revision=master&Recursive=True"
        data = None
        for api_try in range(1, 6):
            try:
                req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except Exception as e:
                print(f"  [API RETRY {api_try}/5] {repo_id}: {e}", flush=True)
                time.sleep(5 * api_try)
        if data is None:
            raise RuntimeError(f"Failed fetching ModelScope file list for {repo_id}")
        files = [
            (f["Path"], int(f["Size"]))
            for f in data["Data"]["Files"]
            if f["Type"] == "blob" and not f["Path"].startswith(".")
        ]
    base_url = f"https://www.modelscope.cn/models/{repo_id}/resolve/master"
    tot_gib = sum(sz for _, sz in files) / (1024 ** 3)
    print(f"[DOWNLOAD] {repo_id} -> {dst_dir} ({len(files)} files, {tot_gib:.2f} GiB)", flush=True)

    def dl_one(item: Tuple[str, int]) -> Tuple[str, bool]:
        rel_path, expected_size = item
        out_path = dst_dir / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists() and out_path.stat().st_size == expected_size:
            return rel_path, True
        url = f"{base_url}/{rel_path}"
        for attempt in range(1, 10):
            t0 = time.perf_counter()
            rc = subprocess.run(
                [
                    "curl", "-sS", "-L", "-C", "-",
                    "--connect-timeout", "30", "--retry", "8", "--retry-delay", "5",
                    "-o", str(out_path), url,
                ]
            ).returncode
            if rc == 0 and out_path.exists() and out_path.stat().st_size == expected_size:
                dt = time.perf_counter() - t0
                if expected_size > 10_000_000:
                    mb_s = (expected_size / 1024 ** 2) / max(dt, 1e-3)
                    print(f"  [OK] {rel_path} ({expected_size/1024**2:.1f} MiB) in {dt:.1f}s ({mb_s:.1f} MiB/s)", flush=True)
                return rel_path, True
            cur = out_path.stat().st_size if out_path.exists() else 0
            print(f"  [RETRY {attempt}] {rel_path} rc={rc} size={cur}/{expected_size}", flush=True)
            time.sleep(5)
        return rel_path, False

    t_dl = time.perf_counter()
    small = [f for f in files if f[1] < 100_000_000]
    large = [f for f in files if f[1] >= 100_000_000]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        res_s = list(ex.map(dl_one, small))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        res_l = list(ex.map(dl_one, large))
    bad = [p for p, ok in res_s + res_l if not ok]
    if bad:
        raise RuntimeError(f"Failed downloading files for {repo_id}: {bad}")
    print(f"[DOWNLOAD DONE] {repo_id} in {time.perf_counter()-t_dl:.1f}s | /data avail={get_data_avail_gib():.2f} GiB", flush=True)


def compute_oproj_sha256_raw(model) -> str:
    h = hashlib.sha256()
    for layer in model.model.layers:
        w = layer.self_attn.o_proj.weight
        h.update(w.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos.unsqueeze(1)) + (rotate_half(x) * sin.unsqueeze(1))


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


class FrozenScalingScorer:
    def __init__(self, model_dir: Path, heads: List[Tuple[int, int]], weights_raw: List[float], native_max_pos: int, chunk_large: int) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.heads = [(int(l), int(h)) for l, h in heads]
        w = np.asarray(weights_raw, dtype=np.float64)
        self.head_weights = {lh: float(w[i] / w.sum()) for i, lh in enumerate(self.heads)}
        self.heads_by_layer: Dict[int, List[int]] = defaultdict(list)
        for l, h in self.heads:
            self.heads_by_layer[l].append(h)
        self.max_layer = max(l for l, _ in self.heads)
        self.native_max_pos = native_max_pos
        self.chunk_large = chunk_large

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=True)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                str(model_dir), local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .to("cuda")
            .eval()
        )
        self.model.requires_grad_(False)
        self.sha256_before = compute_oproj_sha256_raw(self.model)

        self.num_heads = self.model.config.num_attention_heads
        self.num_kv_heads = self.model.config.num_key_value_heads
        self.head_dim = getattr(self.model.config, "head_dim", None) or (self.model.config.hidden_size // self.num_heads)
        self.group_size = self.num_heads // self.num_kv_heads
        self.scale = self.head_dim ** -0.5

        self.native_rotary_emb = self.model.model.rotary_emb
        self.yarn_rotary_emb = make_yarn_rotary_emb(self.model, factor=4.0, max_pos=131072, orig_max_pos=native_max_pos)
        self.load_seconds = time.perf_counter() - t0
        self.reset_stats()

    def reset_stats(self) -> None:
        self.forward_passes = 0
        self.total_tokens_processed = 0
        self.yarn_calls = 0
        self.max_seq_len_seen = 0
        self.oom_fallbacks = 0
        self.call_cache: Dict[Tuple[str, str], Dict[str, Tuple[Dict[str, float], float]]] = {}
        torch.cuda.reset_peak_memory_stats()

    def _extract_heads(self, trunc_ids, q_pos_list, left, right, use_yarn, chunk_size):
        eff_len = len(trunc_ids)
        inp = torch.tensor([trunc_ids], dtype=torch.long, device="cuda")
        q_pos_t = torch.tensor(q_pos_list, dtype=torch.long, device="cuda")
        left_t = torch.as_tensor(left, dtype=torch.long, device="cuda")
        right_t = torch.as_tensor(right, dtype=torch.long, device="cuda")
        rot_emb = self.yarn_rotary_emb if use_yarn else self.native_rotary_emb
        results = {}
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
                        sc = getattr(attn_mod, "scaling", self.scale)
                        for h in self.heads_by_layer[l_idx]:
                            kvh = h // self.group_size
                            results[(l_idx, h)] = compute_head_source_matrix_indexed(
                                q[0, h].to(torch.float32), k[0, kvh].to(torch.float32),
                                q_pos_t, left_t, right_t, sc, chunk_size=chunk_size,
                            )
                        del normed, q_hs, q_raw, k_raw, q, k
                    if l_idx < self.max_layer:
                        out = layer(hs, attention_mask=None, position_ids=pos_ids, position_embeddings=pe, use_cache=False)
                        hs = out[0] if isinstance(out, tuple) else out
                del hs, pos_ids, pe, cos, sin
        finally:
            del inp, q_pos_t, left_t, right_t
        return results

    def score_call(self, traj, call_id, unit_map, call_map, *, only_uids=None):
        ckey = (traj["trajectory_id"], call_id)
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
            s, e = max(1, ts), min(len(input_ids), te)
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
        chunk_size = self.chunk_large if eff_len > 32768 else 128

        try:
            per_head_mats = self._extract_heads(trunc_ids, q_pos_list, left, right, use_yarn, chunk_size)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.oom_fallbacks += 1
            print(f"[WARN OOM] {traj['trajectory_id']}::{call_id} eff_len={eff_len}, retrying chunk=16", flush=True)
            per_head_mats = self._extract_heads(trunc_ids, q_pos_list, left, right, use_yarn, 16)

        self.forward_passes += 1
        self.total_tokens_processed += eff_len

        agg_mat = np.zeros((len(q_pos_list), len(vis_ids)), dtype=np.float64)
        for lh in self.heads:
            agg_mat += self.head_weights[lh] * per_head_mats[lh].astype(np.float64)

        leaf_mask = np.array([unit_map[u].get("source_type") in LEAF_SOURCE_TYPES for u in vis_ids], dtype=bool)
        res = {}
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


def run_dataset(scorer: FrozenScalingScorer, model_key: str, ds_tag: str, gold_path: Path) -> Dict[str, Any]:
    data = load_dataset(gold_path)
    scorer.reset_stats()
    t0 = time.perf_counter()

    flat_top5, flat_top10 = [], []
    forest_nat, forest_top5, forest_top10 = [], [], []

    trajs = data.get("trajectories", [])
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
                is_tgt = dst_cid in targets_by_call
                only_u = targets_by_call[dst_cid] if (is_tgt and dst_cid not in referenced_calls) else None
                res = scorer.score_call(traj, dst_cid, unit_map, call_map, only_uids=only_u)
                return res.get(dst_uid, ({}, 0.0))[0]

            raw = local_fn(uid, cid)
            leaf_only = {u: s for u, s in raw.items() if unit_map.get(u, {}).get("source_type") in LEAF_SOURCE_TYPES}
            ranked_flat = rank_score_dict(leaf_only)

            flat_top5.append({
                "target_id": tid, "is_supported": True,
                "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked_flat[:5]],
                "intermediate_predicted_hops": None,
            })
            flat_top10.append({
                "target_id": tid, "is_supported": True,
                "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked_flat[:10]],
                "intermediate_predicted_hops": None,
            })

            tr = trace_forest(
                uid, cid, unit_map, unit_to_call, local_fn,
                hop_top_k=8, hop_rel_floor=0.25, max_depth=12,
                leaf_top_k=10, leaf_cum_mass=0.90, leaf_rel_max=0.10,
                min_branch_mass=0.01,
            )
            forest_nat.append({
                "target_id": tid, "is_supported": True,
                "final_predicted_sources": tr["final_predicted_sources"],
                "intermediate_predicted_hops": tr["intermediate_predicted_hops"],
            })
            forest_top5.append({
                "target_id": tid, "is_supported": True,
                "final_predicted_sources": tr["all_leaf_scores"][:5],
                "intermediate_predicted_hops": tr["intermediate_predicted_hops"],
            })
            forest_top10.append({
                "target_id": tid, "is_supported": True,
                "final_predicted_sources": tr["all_leaf_scores"][:10],
                "intermediate_predicted_hops": tr["intermediate_predicted_hops"],
            })

        if ti % 15 == 0 or ti == len(trajs):
            pv = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(
                f"  [{model_key}/{ds_tag}] traj {ti}/{len(trajs)} | fwd={scorer.forward_passes} | "
                f"yarn={scorer.yarn_calls} | max_seq={scorer.max_seq_len_seen} | "
                f"peak={pv:.2f}GiB | t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    method_key = f"mf_{model_key}"
    meta = {
        "method": method_key,
        "dataset": ds_tag,
        "heads": scorer.heads,
        "head_weights": {f"{l}_{h}": round(w, 6) for (l, h), w in scorer.head_weights.items()},
        "n_targets": len(flat_top10),
        "forward_passes": scorer.forward_passes,
        "total_tokens_processed": scorer.total_tokens_processed,
        "yarn_calls": scorer.yarn_calls,
        "max_seq_len_seen": scorer.max_seq_len_seen,
        "oom_fallbacks": scorer.oom_fallbacks,
        "load_seconds": round(scorer.load_seconds, 3),
        "runtime_seconds": round(elapsed, 3),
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
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def run_one_model(spec: Dict[str, Any], gpu_idx: int) -> Dict[str, Any]:
    mkey = spec["model_key"]
    out_summary = SCORES_DIR / f"mf_{mkey}_remaining300_summary.json"
    if out_summary.exists():
        print(f"[SKIP] {mkey} remaining300 summary already exists: {out_summary}", flush=True)
        return json.loads(out_summary.read_text(encoding="utf-8"))

    probe = json.loads((META_DIR / f"probe_{mkey}.json").read_text(encoding="utf-8"))
    heads = [tuple(x) for x in probe["selected_heads"]]
    weights_raw = list(probe["selected_weights_raw"])
    expected_sha = probe["oproj_sha256_before"]

    verify_gpu5_safe(gpu_idx)
    wait_for_disk_guard(spec["size_gib_est"], safety_buffer_gib=60.0)

    tmp_dir = TMP_MODEL_ROOT / mkey
    cache_dir = tmp_dir / "_cache"
    os.environ["HF_HOME"] = str(cache_dir / "hf")
    os.environ["MODELSCOPE_CACHE"] = str(cache_dir / "ms")

    scorer = None
    try:
        download_from_modelscope(spec["repo_id"], tmp_dir)
        scorer = FrozenScalingScorer(
            tmp_dir, heads, weights_raw,
            native_max_pos=spec["native_max_pos"], chunk_large=spec["chunk_large"],
        )
        print(
            f"[{mkey}] Loaded in {scorer.load_seconds:.2f}s | max_layer={scorer.max_layer} | "
            f"sha_before={scorer.sha256_before[:16]}... (expected={expected_sha[:16]}...)",
            flush=True,
        )
        assert scorer.sha256_before == expected_sha, (
            f"SHA-256 mismatch vs 243 probe_summary! got={scorer.sha256_before} expected={expected_sha}"
        )

        ds_results = {}
        for ds_tag, gpath in REMAINING_300:
            print(f"\n=== [Part 2: {mkey}] Running {ds_tag} ===", flush=True)
            ds_results[ds_tag] = run_dataset(scorer, mkey, ds_tag, gpath)

        sha_after = compute_oproj_sha256_raw(scorer.model)
        assert sha_after == scorer.sha256_before, f"CRITICAL: {mkey} o_proj weights mutated!"
        print(f"[{mkey}] o_proj SHA-256 verified unchanged & identical to 243: {sha_after[:16]}...", flush=True)

        res = {
            "model_key": mkey,
            "display_name": spec["display_name"],
            "repo_id": spec["repo_id"],
            "oproj_sha256_verified": sha_after,
            "matches_243_probe_sha256": sha_after == expected_sha,
            "selected_heads": probe["selected_heads"],
            "selected_weights_raw": probe["selected_weights_raw"],
            "datasets": ds_results,
        }
        out_summary.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res
    finally:
        if scorer is not None:
            del scorer
        gc.collect()
        torch.cuda.empty_cache()
        if tmp_dir.exists():
            print(f"[CLEANUP] Deleting temp model directory: {tmp_dir}", flush=True)
            shutil.rmtree(tmp_dir, ignore_errors=False)
        avail_after = get_data_avail_gib()
        print(f"[CLEANUP DONE] {mkey} deleted | /data avail={avail_after:.2f} GiB", flush=True)


def extract_metric_pack(sc_block: Dict[str, Any]) -> Dict[str, Any]:
    fm = sc_block["final_metrics"]["overall_supported"]
    fb = sc_block["final_metrics"]["by_source_bucket"]
    im = sc_block["intermediate_metrics"]["overall"]
    return {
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


def merge_table4a_650(part2_results: Dict[str, Any]) -> Dict[str, Any]:
    ds_6 = ["genmem_blind", "dr2_100", "widesearch80", "moduleb150", "modulec120", "moduled100"]
    merged_models: Dict[str, Any] = {}

    for mkey in ("qwen25_1.5b", "qwen3_4b", "qwen3_14b"):
        s350 = json.loads((META_DIR / f"t4a_350_{mkey}.json").read_text(encoding="utf-8"))
        s300 = part2_results[mkey]
        probe = json.loads((META_DIR / f"probe_{mkey}.json").read_text(encoding="utf-8"))

        per_ds: Dict[str, Dict[str, Any]] = {mode: {} for mode in ("forest_nat", "flat_top5", "flat_top10")}
        for mode in ("forest_nat", "flat_top5", "flat_top10"):
            per_ds[mode]["genmem_blind"] = extract_metric_pack(s350["datasets"]["genmem100"]["scores"][f"blind_{mode}"])
            per_ds[mode]["genmem100"] = extract_metric_pack(s350["datasets"]["genmem100"]["scores"][mode])
            per_ds[mode]["dr2_100"] = extract_metric_pack(s350["datasets"]["dr2_100"]["scores"][mode])
            per_ds[mode]["moduleb150"] = extract_metric_pack(s350["datasets"]["moduleb150"]["scores"][mode])
            per_ds[mode]["widesearch80"] = extract_metric_pack(s300["datasets"]["widesearch80"]["scores"][mode])
            per_ds[mode]["modulec120"] = extract_metric_pack(s300["datasets"]["modulec120"]["scores"][mode])
            per_ds[mode]["moduled100"] = extract_metric_pack(s300["datasets"]["moduled100"]["scores"][mode])

        macro_6ds = {}
        for mode in ("forest_nat", "flat_top5", "flat_top10"):
            hop_vals = [per_ds[mode][d]["hop_f1"] for d in ds_6 if per_ds[mode][d]["hop_f1"] is not None]
            path_vals = [per_ds[mode][d]["path_comp"] for d in ds_6 if per_ds[mode][d]["path_comp"] is not None]
            macro_6ds[mode] = {
                "f1": round(float(np.mean([per_ds[mode][d]["f1"] for d in ds_6])), 4),
                "precision": round(float(np.mean([per_ds[mode][d]["precision"] for d in ds_6])), 4),
                "recall": round(float(np.mean([per_ds[mode][d]["recall"] for d in ds_6])), 4),
                "c5": round(float(np.mean([per_ds[mode][d]["c5"] for d in ds_6])), 4),
                "c10": round(float(np.mean([per_ds[mode][d]["c10"] for d in ds_6])), 4),
                "c10_1s": round(float(np.mean([per_ds[mode][d]["c10_1s"] for d in ds_6])), 4),
                "c10_2s": round(float(np.mean([per_ds[mode][d]["c10_2s"] for d in ds_6])), 4),
                "c10_3ps": round(float(np.mean([per_ds[mode][d]["c10_3ps"] for d in ds_6])), 4),
                "avg_pred": round(float(np.mean([per_ds[mode][d]["avg_pred"] for d in ds_6])), 4),
                "hop_f1": round(float(np.mean(hop_vals)), 4) if hop_vals else None,
                "path_comp": round(float(np.mean(path_vals)), 4) if path_vals else None,
            }

        t_350 = sum(s350["datasets"][d]["meta"]["runtime_seconds"] for d in ("genmem100", "dr2_100", "moduleb150"))
        t_300 = sum(s300["datasets"][d]["meta"]["runtime_seconds"] for d in ("widesearch80", "modulec120", "moduled100"))
        vram_350 = max(s350["datasets"][d]["meta"]["peak_vram_gib"] for d in ("genmem100", "dr2_100", "moduleb150"))
        vram_300 = max(s300["datasets"][d]["meta"]["peak_vram_gib"] for d in ("widesearch80", "modulec120", "moduled100"))
        oom_350 = sum(s350["datasets"][d]["meta"]["oom_fallbacks"] for d in ("genmem100", "dr2_100", "moduleb150"))
        oom_300 = sum(s300["datasets"][d]["meta"]["oom_fallbacks"] for d in ("widesearch80", "modulec120", "moduled100"))

        merged_models[mkey] = {
            "display_name": s300["display_name"],
            "family": probe["family"],
            "params_b": probe["params_b"],
            "architecture": probe["architecture"],
            "selected_heads": probe["selected_heads"],
            "selected_weights_raw": probe["selected_weights_raw"],
            "oproj_sha256": s300["oproj_sha256_verified"],
            "matches_243_probe_sha256": s300["matches_243_probe_sha256"],
            "runtime_350_sec": round(t_350, 2),
            "runtime_300_sec": round(t_300, 2),
            "runtime_650_sec": round(t_350 + t_300, 2),
            "peak_vram_650_gib": round(max(vram_350, vram_300), 3),
            "oom_fallbacks_650": int(oom_350 + oom_300),
            "per_ds_300_meta": {d: s300["datasets"][d]["meta"] for d in ("widesearch80", "modulec120", "moduled100")},
            "per_ds": per_ds,
            "macro_6ds": macro_6ds,
        }

    # Include authoritative 650-target references from full_6paradigm_650_master_scoreboard.json
    master_650 = json.loads((META_DIR / "full_6paradigm_650_master_scoreboard.json").read_text(encoding="utf-8"))
    out = {
        "meta": {
            "benchmark": "MemoryFlow Unified 650-Target 6-Dataset Qwen Scaling (Table 4a)",
            "datasets_6ds_leak_free": ds_6,
            "new_300_datasets": ["widesearch80", "modulec120", "moduled100"],
            "reused_350_source": "243:/data1/songzhengxing_intern_dccv2/mf_table4a_20261220/scores/",
            "reference_650_source": "243:/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/scores/full_6paradigm_650_master_scoreboard.json",
        },
        "models_new_300_merged_650": merged_models,
        "reference_650_scoreboard_keys": list(master_650.keys()),
    }
    out_path = WS / "scores" / "table4a_qwen_650_master.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n================ PART 2 UNIFIED 650-TARGET TABLE 4A ================", flush=True)
    for mkey in ("qwen25_1.5b", "qwen3_4b", "qwen3_14b"):
        m = merged_models[mkey]
        mf = m["macro_6ds"]["forest_nat"]
        pds = m["per_ds"]["forest_nat"]
        print(
            f"  {m['display_name']:24s} | 6-DS F1={mf['f1']:6.2f}% P={mf['precision']:5.2f}% R={mf['recall']:5.2f}% "
            f"C@10={mf['c10']:5.2f}% HopF1={mf['hop_f1']:5.2f}% PathC={mf['path_comp']:5.2f}% | "
            f"GM-B={pds['genmem_blind']['f1']:5.2f} DR2={pds['dr2_100']['f1']:5.2f} "
            f"WS={pds['widesearch80']['f1']:5.2f} MB={pds['moduleb150']['f1']:5.2f} "
            f"MC={pds['modulec120']['f1']:5.2f} MD={pds['moduled100']['f1']:5.2f} | "
            f"t650={m['runtime_650_sec']:.1f}s peak={m['peak_vram_650_gib']:.2f}GiB OOM={m['oom_fallbacks_650']}",
            flush=True,
        )
    print(f"[Part 2] Saved unified master scoreboard -> {out_path}", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=5)
    args = p.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    TMP_MODEL_ROOT.mkdir(parents=True, exist_ok=True)

    part2_results = {}
    for spec in MODELS_ORDER:
        part2_results[spec["model_key"]] = run_one_model(spec, args.gpu)

    # Remove empty TMP_MODEL_ROOT if empty
    if TMP_MODEL_ROOT.exists() and not any(TMP_MODEL_ROOT.iterdir()):
        TMP_MODEL_ROOT.rmdir()

    merge_table4a_650(part2_results)
    print("[Part 2 ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
