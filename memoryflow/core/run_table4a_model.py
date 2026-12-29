#!/usr/bin/env python3
"""Table 4a Model Scaling Runner: Zero-Prior Cross-Scale & Cross-Generation Generalization of MemoryFlow.

Runs Phase 1 (Zero-Prior Differential TITO Replay 2nd-Order Fisher Model Shapley + Unsupervised Probe evR)
and Phase 2 (Full 350-Target Blind Evaluation: GenMem-All100/Blind + DR2-100 + ModuleB-150) for a given backbone.

Strict Isolation & Safety:
  - Writes ALL outputs strictly under /data1/songzhengxing_intern_dccv2/mf_table4a_20261220/
  - Zero parameter updates (no optimizer.step()); verifies o_proj raw-bit SHA-256 before/after probing and eval.
  - Exact algebraic streaming s = <g, W> in float64 (O(L*H) memory, algebraically bit-exact to OProjShapleyAccumulator).
  - Direct Flash-SDPA layer loop with early-exit at max_selected_layer + dynamic per-call YaRN (>32K/40K).
"""
from __future__ import annotations

import argparse
import gc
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
from transformers import AutoModelForCausalLM, AutoTokenizer

PILOT = Path("/data1/songzhengxing_intern_dccv2/mf_probing_pilot_20261211")
MAIN350 = Path("/data1/songzhengxing_intern_dccv2/mf_main_350_20261219")
TABLE4A = Path("/data1/songzhengxing_intern_dccv2/mf_table4a_20261220")
DATA_DIR = MAIN350 / "data"
PROBE_ROOT = TABLE4A / "probe"
PRED_DIR = TABLE4A / "predictions"
SCORES_DIR = TABLE4A / "scores"

for p in (str(PILOT / "code"), str(MAIN350 / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_engine import CASES_PATH, MF_ROOT, TABLES_DIR, load_episode_static
from shapley_core import prepare_model_for_oproj_probing, topk_heads
if str(MF_ROOT) not in sys.path:
    sys.path.insert(0, str(MF_ROOT))
from source_path_v1.replay_rich import token_span

from mf_common import (
    LEAF_SOURCE_TYPES,
    build_call_prompt_and_spans,
    check_gpu_idle_or_fail,
    format_brief_line,
    index_trajectory,
    load_dataset,
    make_yarn_rotary_emb,
    rank_score_dict,
    run_scorer,
    score_module_b_subdomains,
    trace_forest,
)

MODEL_SPECS = {
    "qwen25_1.5b": {
        "display_name": "MemoryFlow-Qwen2.5-1.5B",
        "model_path": "/data/Qwen/Qwen2.5-1.5B-Instruct",
        "family": "Qwen2.5",
        "params_b": 1.5,
        "native_max_pos": 32768,
        "chunk_large": 64,
    },
    "qwen3_4b": {
        "display_name": "MemoryFlow-Qwen3-4B",
        "model_path": "/data/Qwen/Qwen3-4B",
        "family": "Qwen3",
        "params_b": 4.0,
        "native_max_pos": 40960,
        "chunk_large": 64,
    },
    "qwen3_14b": {
        "display_name": "MemoryFlow-Qwen3-14B",
        "model_path": "/data/Qwen/Qwen3-14B",
        "family": "Qwen3",
        "params_b": 14.0,
        "native_max_pos": 40960,
        "chunk_large": 32,
    },
}


def compute_oproj_sha256_raw(model) -> str:
    h = hashlib.sha256()
    for layer in model.model.layers:
        w = layer.self_attn.o_proj.weight
        arr = w.detach().cpu().contiguous().view(torch.uint8).numpy()
        h.update(arr.tobytes())
    return h.hexdigest()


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


def extract_heads_fast_sdpa(
    model,
    rot_emb,
    trunc_ids: List[int],
    q_pos_list: List[int],
    left: np.ndarray,
    right: np.ndarray,
    heads_by_layer: Dict[int, List[int]],
    max_layer: int,
    group_size: int,
    default_scale: float,
    chunk_size: int = 64,
) -> Dict[Tuple[int, int], np.ndarray]:
    eff_len = len(trunc_ids)
    device = next(model.parameters()).device
    inp = torch.tensor([trunc_ids], dtype=torch.long, device=device)
    q_pos_t = torch.tensor(q_pos_list, dtype=torch.long, device=device)
    left_t = torch.as_tensor(left, dtype=torch.long, device=device)
    right_t = torch.as_tensor(right, dtype=torch.long, device=device)

    results: Dict[Tuple[int, int], np.ndarray] = {}
    try:
        with torch.inference_mode():
            hs = model.model.embed_tokens(inp)
            pos_ids = torch.arange(eff_len, device=device).unsqueeze(0)
            pe = rot_emb(hs, pos_ids)
            cos, sin = pe

            for l_idx in range(max_layer + 1):
                layer = model.model.layers[l_idx]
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
                    scale = getattr(attn_mod, "scaling", default_scale)

                    for h in heads_by_layer[l_idx]:
                        kvh = h // group_size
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


# ---------------- Phase 1: Zero-Prior Differential TITO Probing ----------------

def find_gold_token_spans(case: dict, cols: list):
    occ_set = set()
    gold_texts = set()
    for g in case["evidence_groups"]:
        for item in g["items"]:
            for alt in item["alternatives"]:
                occ_set.add((alt["event"], alt["start"], alt["end"]))
                t = alt["text"].strip()
                if len(t) >= 15:
                    gold_texts.add(t)
                for cand in case["candidates"]:
                    if cand["artifact_id"] == alt["artifact_id"] and min(cand["end"], alt["end"]) > max(cand["start"], alt["start"]):
                        ct = cand["text"].strip()
                        if len(ct) >= 15:
                            gold_texts.add(ct)
                        for o in cand["occurrences"]:
                            occ_set.add((o["event"], o["span"][0], o["span"][1]))

    raw_spans = []
    matched_cols = 0
    for col in cols:
        hit = False
        mspan = col.get("message_char_span")
        if mspan is not None:
            cs, ce = mspan
            for oe, os_, oe_ in occ_set:
                if col["message_index"] == oe and min(ce, oe_) > max(cs, os_):
                    hit = True
                    break
        if not hit:
            ctxt = col.get("text", "").strip()
            if len(ctxt) >= 15:
                for gt in gold_texts:
                    if gt in ctxt or ctxt in gt:
                        hit = True
                        break
        if hit and col.get("token_span") is not None:
            l, r = col["token_span"]
            if r > l:
                raw_spans.append((int(l), int(r)))
                matched_cols += 1

    raw_spans.sort()
    merged = []
    for l, r in raw_spans:
        if not merged or l > merged[-1][1]:
            merged.append([l, r])
        else:
            merged[-1][1] = max(merged[-1][1], r)
    return [(l, r) for l, r in merged], matched_cols


def remove_token_spans(prompt_ids: list, spans: list) -> list:
    if not spans:
        return list(prompt_ids)
    keep = []
    cursor = 0
    n = len(prompt_ids)
    for l, r in spans:
        l = max(0, min(l, n))
        r = max(0, min(r, n))
        if l > cursor:
            keep.extend(prompt_ids[cursor:l])
        cursor = max(cursor, r)
    if cursor < n:
        keep.extend(prompt_ids[cursor:])
    return keep


class StreamingOProjShapleyAccumulator:
    """Exact algebraic O(L*H) streaming 2nd-order block-Fisher Model Shapley accumulator.

    Exact identity (zero approximation vs full elementwise OProjShapleyAccumulator):
      For head block W in R^{d_model x d_h}, gradient g^{(n)}, scalar s^{(n)} = <g^{(n)}, W>:
        sum_first_order(l, h)  = sum_{i,j} (-mean(g) * W)           = -(1/N) sum_n s^{(n)}
        sum_second_order(l, h) = sum_{i,j} (-0.5 * W * mean(s * g)) = -0.5 * (1/N) sum_n (s^{(n)})^2
        sum_phi(l, h)          = sum_first_order(l, h) + sum_second_order(l, h)
    """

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


def run_extractor_selftest(model, num_layers: int, num_heads: int, group_size: int, scale: float, device: torch.device) -> float:
    """Verify fast SDPA extractor against exact FP32 Q@K^T + HF eager attention (handling bf16 high-logit ULP in Qwen2.5)."""
    model.eval()
    test_p = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    test_g = [1100, 1200, 1300, 1400, 1500, 1600]
    test_heads = sorted({(0, 0), (num_layers // 2, num_heads // 3), (num_layers - 1, num_heads - 1)})
    hbl = defaultdict(list)
    for l, h in test_heads:
        hbl[l].append(h)
    tokens = test_p + test_g[:-1]
    q_pos = list(range(len(test_p) - 1, len(test_p) - 1 + len(test_g)))
    left = np.array([0, 3, 7], dtype=np.int64)
    right = np.array([3, 7, 10], dtype=np.int64)

    ext_out = extract_heads_fast_sdpa(
        model, model.model.rotary_emb, tokens, q_pos, left, right, hbl,
        max_layer=max(l for l, _ in test_heads), group_size=group_size, default_scale=scale, chunk_size=64,
    )

    # Compare against exact FP32-logit reference using HF model hidden states (avoids bf16 matmul ULP=2.0 when |logit|>256)
    ids_t = torch.tensor([tokens], dtype=torch.long, device=device)
    with torch.no_grad():
        hf_out = model.model(input_ids=ids_t, use_cache=False, output_hidden_states=True)
        pos_ids = torch.arange(len(tokens), device=device).unsqueeze(0)
        cos, sin = model.model.rotary_emb(hf_out.hidden_states[0], pos_ids)

        max_err = 0.0
        for (l, h) in test_heads:
            layer = model.model.layers[l]
            normed = layer.input_layernorm(hf_out.hidden_states[l])
            attn = layer.self_attn
            q_raw = attn.q_proj(normed).view(1, len(tokens), -1, attn.head_dim)
            k_raw = attn.k_proj(normed).view(1, len(tokens), -1, attn.head_dim)
            if hasattr(attn, "q_norm") and attn.q_norm is not None:
                q_raw = attn.q_norm(q_raw)
            if hasattr(attn, "k_norm") and attn.k_norm is not None:
                k_raw = attn.k_norm(k_raw)
            q_rot = apply_rotary_single(q_raw.transpose(1, 2), cos, sin)
            k_rot = apply_rotary_single(k_raw.transpose(1, 2), cos, sin)
            kvh = h // group_size
            sc = getattr(attn, "scaling", scale)
            logits = torch.matmul(q_rot[0, h].float(), k_rot[0, kvh].float().T) * sc
            causal = torch.triu(torch.full((len(tokens), len(tokens)), float("-inf"), device=device), diagonal=1)
            w = torch.softmax(logits + causal, dim=-1)[len(test_p) - 1 : len(test_p) - 1 + len(test_g)].cpu().numpy()
            ref = np.stack([w[:, 0:3].sum(axis=1), w[:, 3:7].sum(axis=1), w[:, 7:10].sum(axis=1)], axis=1)
            err = float(np.max(np.abs(ext_out[(l, h)] - ref)))
            max_err = max(max_err, err)

    del ids_t, hf_out
    torch.cuda.empty_cache()
    assert max_err < 1.5e-2, f"Extractor self-test mismatch: {max_err}"
    return max_err


def run_phase1_probe(model, tokenizer, model_key: str, spec: dict, probe_dir: Path) -> dict:
    device = next(model.parameters()).device
    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads
    num_kv = model.config.num_key_value_heads
    head_dim = getattr(model.config, "head_dim", None) or (model.config.hidden_size // num_heads)
    group_size = num_heads // num_kv
    scale = head_dim ** -0.5
    has_qk_norm = hasattr(model.model.layers[0].self_attn, "q_norm") and model.model.layers[0].self_attn.q_norm is not None

    split = json.loads((PILOT / "split_manifest.json").read_text())
    all_cases = {c["case_id"]: c for c in json.loads(CASES_PATH.read_text())}
    probe_cases = [all_cases[cid] for cid in split["probe_case_ids"]]

    vocab_sz = len(tokenizer)
    inputs_cache = {}
    samples = []
    max_tid_seen = 0
    for c in probe_cases:
        sid = c["sample_id"]
        cid = c["call_id"]
        if sid not in inputs_cache:
            inputs_cache[sid] = json.loads((TABLES_DIR / sid / "inputs.json").read_text())
        call_idx = int(cid.replace("call", ""))
        job = inputs_cache[sid][call_idx]
        meta = json.loads((TABLES_DIR / sid / "episode" / "matrices" / f"{cid}.json").read_text())
        resp = json.loads((TABLES_DIR / sid / cid / job["output_receipt"]).read_text())
        gen_ids = resp["choices"][0]["token_ids"]
        prompt_ids = job["prompt_ids"]
        max_tid_seen = max(max_tid_seen, max(prompt_ids), max(gen_ids))
        assert len(prompt_ids) == meta["prompt_tokens"]
        assert len(gen_ids) == meta["output_tokens"]

        rows = token_span(meta["output_offsets"], c["target"]["start"], c["target"]["end"])
        assert rows is not None and rows[1] > rows[0]
        out_l, out_r = rows

        gold_spans, matched_cols = find_gold_token_spans(c, meta["columns"])
        prompt_no_gold = remove_token_spans(prompt_ids, gold_spans)
        removed_toks = len(prompt_ids) - len(prompt_no_gold)
        assert removed_toks > 0
        samples.append({
            "case_id": c["case_id"],
            "sample_id": sid,
            "call_id": cid,
            "prompt_ids": prompt_ids,
            "prompt_no_gold": prompt_no_gold,
            "gen_ids": gen_ids,
            "out_l": out_l,
            "out_r": out_r,
            "removed_toks": removed_toks,
            "matched_cols": matched_cols,
        })
    assert max_tid_seen < vocab_sz, f"Token ID {max_tid_seen} >= vocab {vocab_sz}"
    print(f"[{model_key}] Prepared {len(samples)} Probe TITO samples (18 trajs, max_tid={max_tid_seen} < vocab={vocab_sz})", flush=True)

    max_err = run_extractor_selftest(model, num_layers, num_heads, group_size, scale, device)
    print(f"[{model_key}] Extractor Self-Test vs Eager: max_abs_err={max_err:.2e} (PASS)", flush=True)

    sha_before = compute_oproj_sha256_raw(model)
    o_projs = prepare_model_for_oproj_probing(model)
    print(f"[{model_key}] o_proj SHA256 before probing: {sha_before[:16]}...", flush=True)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    acc_full = StreamingOProjShapleyAccumulator(o_projs, num_heads=num_heads)
    acc_nogold = StreamingOProjShapleyAccumulator(o_projs, num_heads=num_heads)

    def run_one_pass(prompt_ids, gen_ids, out_l, out_r, acc, check_nonzero=False, verify_algebra=False):
        p = len(prompt_ids)
        seq = prompt_ids + gen_ids[:out_r]
        input_ids = torch.tensor([seq], dtype=torch.long, device=device)
        base_out = model.model(input_ids=input_ids, use_cache=False, output_attentions=False)
        target_h = base_out.last_hidden_state[0, p - 1 + out_l : p - 1 + out_r, :]
        logits = model.lm_head(target_h).float()
        targets = torch.tensor(gen_ids[out_l:out_r], dtype=torch.long, device=device)
        loss = F.cross_entropy(logits, targets, reduction="mean")
        loss_val = float(loss.item())
        loss.backward()
        acc.update(o_projs, check_nonzero=check_nonzero, verify_algebra=verify_algebra)
        del input_ids, base_out, target_h, logits, targets, loss
        return loss_val

    t_probe = time.perf_counter()
    losses_full, losses_nogold, delta_losses = [], [], []
    for idx, s in enumerate(samples):
        lf = run_one_pass(s["prompt_ids"], s["gen_ids"], s["out_l"], s["out_r"], acc_full, check_nonzero=(idx == 0), verify_algebra=(idx == 0))
        ln = run_one_pass(s["prompt_no_gold"], s["gen_ids"], s["out_l"], s["out_r"], acc_nogold, check_nonzero=(idx == 0), verify_algebra=False)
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
    sha_after_probe = compute_oproj_sha256_raw(model)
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
    np.savez(probe_dir / f"scores_{num_layers}x{num_heads}.npz", **save_dict)
    (probe_dir / "probe_raw_meta.json").write_text(
        json.dumps(
            {
                "extractor_selftest_max_abs_err": max_err,
                "algebraic_streaming_selftest_max_diff": acc_full.selftest_max_diff,
                "num_probe_samples": len(samples),
                "loss_sanity": {
                    "mean_full": float(np.mean(losses_full)),
                    "mean_nogold": float(np.mean(losses_nogold)),
                    "mean_delta": float(np.mean(delta_losses)),
                    "median_delta": float(np.median(delta_losses)),
                    "positive_delta_rate": pos_rate,
                },
                "probe_sec": round(probe_sec, 3),
                "probe_peak_vram_gib": round(probe_peak_gib, 3),
                "oproj_sha256_before": sha_before,
                "oproj_sha256_after_probe": sha_after_probe,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    top24 = topk_heads(aggs_prov["sum_phi"], 24, descending=True)
    top24_heads = [(int(x["layer"]), int(x["head"])) for x in top24]
    top24_scores = {(int(x["layer"]), int(x["head"])): float(x["score"]) for x in top24}
    print(f"[{model_key}] Top-16 prov_sum_phi:", [(x["layer"], x["head"], round(x["score"], 5)) for x in top24[:16]], flush=True)

    model.gradient_checkpointing_disable()
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    probe_sids = split["probe_sample_ids"][:6]
    hbl_top24: Dict[int, List[int]] = defaultdict(list)
    for l, h in top24_heads:
        hbl_top24[l].append(h)
    max_l_24 = max(l for l, _ in top24_heads)

    ev_mass = {lh: 0.0 for lh in top24_heads}
    tot_mass = {lh: 0.0 for lh in top24_heads}
    t_ev = time.perf_counter()
    n_ev_calls = 0
    for sid in probe_sids:
        _, meta_by_call, inputs = load_episode_static(sid)
        for idx, job in enumerate(inputs):
            cid = f"call{idx:02d}"
            resp = json.loads((TABLES_DIR / sid / cid / job["output_receipt"]).read_text())
            gen_ids = resp["choices"][0]["token_ids"]
            prompt_ids = job["prompt_ids"]
            tokens = prompt_ids + gen_ids[:-1]
            p_len = len(prompt_ids)
            t_len = len(gen_ids)
            q_pos = list(range(p_len - 1, p_len - 1 + t_len))
            ranges = np.array([s["token_span"] for s in job["sources"]], dtype=np.int64)
            left = np.clip(ranges[:, 0], 0, len(tokens))
            right = np.clip(ranges[:, 1], 0, len(tokens))
            cols = meta_by_call[cid]["columns"]
            assert len(cols) == len(job["sources"])
            ev_mask = np.array([c.get("role") in ("tool", "user") for c in cols], dtype=np.float64)

            hm = extract_heads_fast_sdpa(
                model, model.model.rotary_emb, tokens, q_pos, left, right, hbl_top24,
                max_layer=max_l_24, group_size=group_size, default_scale=scale, chunk_size=64,
            )
            for lh, mat in hm.items():
                cs = mat.sum(axis=0, dtype=np.float64)
                tot_mass[lh] += float(cs.sum())
                ev_mass[lh] += float((cs * ev_mask).sum())
            n_ev_calls += 1

    ev_sec = time.perf_counter() - t_ev
    ev_peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    sha_after_ev = compute_oproj_sha256_raw(model)
    assert sha_before == sha_after_ev, f"CRITICAL: {model_key} o_proj weights changed during evR!"

    ev_ratios = {lh: ev_mass[lh] / max(tot_mass[lh], 1e-12) for lh in top24_heads}
    layer_cap = 0.90 * num_layers

    top24_table = []
    passing_top16 = []
    passing_top24 = []
    for rk, (l, h) in enumerate(top24_heads, 1):
        phi = top24_scores[(l, h)]
        evr = ev_ratios[(l, h)]
        passes = (l < layer_cap) and (evr >= 0.30) and (phi > 0.0)
        softgate = max(phi, 0.0) * (evr ** 2) if l < layer_cap else 0.0
        row = {
            "rank_phi": rk,
            "layer": l,
            "head": h,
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

    print(f"\n[{model_key}] Unsupervised Probe evR ({n_ev_calls} calls, {ev_sec:.1f}s, {ev_peak_gib:.2f} GiB) | layer_cap < {layer_cap:.1f}:", flush=True)
    for row in top24_table:
        flag = "  <-- PASS" if row["passes_exact_rule"] else ("  [>=0.9L]" if not row["below_09L"] else "")
        print(
            f"  #{row['rank_phi']:2d} ({row['layer']:2d},{row['head']:2d}) "
            f"phi={row['phi_prov']:+.6f}  evR={row['evR']:.3f}  sg={row['softgate_score']:.6f}{flag}",
            flush=True,
        )

    if len(passing_top24) >= 5:
        selected_heads = passing_top24[:5]
        selected_weights = [top24_scores[lh] for lh in selected_heads]
        if len(passing_top16) >= 5:
            selection_rule = "exact_zero_prior_top16_L<0.9L_evR>=0.30_top5"
        else:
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

    print(
        f"[{model_key}] SELECTED HEADS ({selection_rule}): "
        f"{[(l, h, round(ev_ratios[(l, h)], 3), round(top24_scores[(l, h)], 5)) for l, h in selected_heads]}",
        flush=True,
    )

    summary = {
        "model_key": model_key,
        "display_name": spec["display_name"],
        "model_path": spec["model_path"],
        "family": spec["family"],
        "params_b": spec["params_b"],
        "architecture": {
            "num_layers": num_layers,
            "num_heads": num_heads,
            "num_kv_heads": num_kv,
            "gqa_ratio": f"{group_size}:1",
            "head_dim": head_dim,
            "hidden_size": model.config.hidden_size,
            "total_heads": num_layers * num_heads,
            "qk_norm": has_qk_norm,
            "native_max_pos": spec["native_max_pos"],
        },
        "extractor_selftest_max_abs_err": max_err,
        "algebraic_streaming_selftest_max_diff": acc_full.selftest_max_diff,
        "num_probe_samples": len(samples),
        "num_probe_trajs": len(split["probe_sample_ids"]),
        "loss_sanity": {
            "mean_full": float(np.mean(losses_full)),
            "mean_nogold": float(np.mean(losses_nogold)),
            "mean_delta": float(np.mean(delta_losses)),
            "median_delta": float(np.median(delta_losses)),
            "positive_delta_rate": pos_rate,
        },
        "probe_sec": round(probe_sec, 3),
        "probe_peak_vram_gib": round(probe_peak_gib, 3),
        "evr_probe_sids": probe_sids,
        "evr_n_calls": n_ev_calls,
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
        "selection_rule": selection_rule,
        "selected_heads": [[l, h] for l, h in selected_heads],
        "selected_weights_raw": [float(w) for w in selected_weights],
        "selected_heads_detail": [
            {
                "layer": l,
                "head": h,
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


# ---------------- Phase 2: Full 350-Target Blind Evaluation ----------------

class Table4aMemoryFlowScorer:
    def __init__(
        self,
        model,
        tokenizer,
        model_key: str,
        spec: dict,
        heads: List[Tuple[int, int]],
        weights: List[float],
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_key = model_key
        self.spec = spec
        self.native_max_pos = int(spec["native_max_pos"])
        self.chunk_large = int(spec.get("chunk_large", 64))
        self.heads = list(heads)
        self.max_layer = max(l for l, _ in self.heads)
        w = np.asarray(weights, dtype=np.float64)
        self.head_weights: Dict[Tuple[int, int], float] = {
            lh: float(w[i] / w.sum()) for i, lh in enumerate(self.heads)
        }
        self.heads_by_layer: Dict[int, List[int]] = defaultdict(list)
        for l, h in self.heads:
            self.heads_by_layer[l].append(h)

        self.num_heads = model.config.num_attention_heads
        self.num_kv_heads = model.config.num_key_value_heads
        self.head_dim = getattr(model.config, "head_dim", None) or (model.config.hidden_size // self.num_heads)
        self.group_size = self.num_heads // self.num_kv_heads
        self.scale = self.head_dim ** -0.5

        self.native_rotary_emb = model.model.rotary_emb
        self.yarn_rotary_emb = make_yarn_rotary_emb(model, factor=4.0, max_pos=131072, orig_max_pos=32768)
        self.reset_stats()

    def reset_stats(self) -> None:
        self.forward_passes = 0
        self.total_tokens_processed = 0
        self.yarn_calls = 0
        self.max_seq_len_seen = 0
        self.oom_fallbacks = 0
        self.call_cache: Dict[Tuple[str, str], Dict[str, Tuple[Dict[str, float], float]]] = {}
        torch.cuda.reset_peak_memory_stats()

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

        use_yarn = eff_len > self.native_max_pos
        if use_yarn:
            self.yarn_calls += 1
        self.max_seq_len_seen = max(self.max_seq_len_seen, eff_len)
        rot_emb = self.yarn_rotary_emb if use_yarn else self.native_rotary_emb
        chunk_size = self.chunk_large if eff_len > 32768 else 128

        try:
            per_head_mats = extract_heads_fast_sdpa(
                self.model, rot_emb, trunc_ids, q_pos_list, left, right,
                self.heads_by_layer, self.max_layer, self.group_size, self.scale, chunk_size=chunk_size,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.oom_fallbacks += 1
            print(f"[WARN OOM] {tid}::{call_id} eff_len={eff_len}, retrying chunk_size=16", flush=True)
            per_head_mats = extract_heads_fast_sdpa(
                self.model, rot_emb, trunc_ids, q_pos_list, left, right,
                self.heads_by_layer, self.max_layer, self.group_size, self.scale, chunk_size=16,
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


def run_one_dataset(scorer: Table4aMemoryFlowScorer, ds_tag: str, gold_path: Path) -> Dict[str, Any]:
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

        if ti % 5 == 0 or ti == n_trajs:
            print(
                f"[{scorer.spec['display_name']} | {ds_tag}] {ti}/{n_trajs} trajs | "
                f"fwds={scorer.forward_passes} yarn={scorer.yarn_calls} maxL={scorer.max_seq_len_seen} "
                f"t={time.perf_counter()-t0:.1f}s peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    method_key = f"mf_{scorer.model_key}"

    meta = {
        "method": scorer.spec["display_name"],
        "backbone": scorer.spec["model_path"],
        "dataset": ds_tag,
        "frozen_heads": [list(h) for h in scorer.heads],
        "frozen_weights_norm": {f"{l}_{h}": round(w, 6) for (l, h), w in scorer.head_weights.items()},
        "max_selected_layer": scorer.max_layer,
        "m2_params": {"hop_top_k": 8, "hop_rel_floor": 0.25, "max_depth": 12, "leaf_cum_mass": 0.90, "leaf_rel_max": 0.10, "leaf_top_k": 10, "min_branch_mass": 0.01},
        "n_targets": len(flat_top10),
        "forward_passes": scorer.forward_passes,
        "total_tokens_processed": scorer.total_tokens_processed,
        "yarn_calls": scorer.yarn_calls,
        "max_seq_len_seen": scorer.max_seq_len_seen,
        "oom_fallbacks": scorer.oom_fallbacks,
        "runtime_seconds": round(elapsed, 3),
        "per_target_seconds": round(elapsed / max(len(flat_top10), 1), 4),
        "peak_vram_gib": round(peak_vram, 3),
    }

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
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
    (SCORES_DIR / f"{method_key}_{ds_tag}_checkpoint.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    scorer.call_cache.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def compute_macro_summary(datasets_res: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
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

        gb = _extract(datasets_res["genmem100"]["scores"][f"blind_{vtag}"])
        ga = _extract(datasets_res["genmem100"]["scores"][vtag])
        dr = _extract(datasets_res["dr2_100"]["scores"][vtag])
        mb = _extract(datasets_res["moduleb150"]["scores"][vtag])

        def _avg(a, b, c):
            return {k: round((a[k] + b[k] + c[k]) / 3.0, 4) for k in a}

        out[vtag] = {
            "genmem_blind": {k: round(v, 4) for k, v in gb.items()},
            "genmem100": {k: round(v, 4) for k, v in ga.items()},
            "dr2_100": {k: round(v, 4) for k, v in dr.items()},
            "moduleb150": {k: round(v, 4) for k, v in mb.items()},
            "macro_blind": _avg(gb, dr, mb),
            "macro_full": _avg(ga, dr, mb),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-key", choices=list(MODEL_SPECS.keys()), required=True)
    p.add_argument("--gpu", type=int, default=7)
    p.add_argument("--skip-probe", action="store_true")
    p.add_argument("--probe-only", action="store_true")
    args = p.parse_args()

    spec = MODEL_SPECS[args.model_key]
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        gpu_idx = check_gpu_idle_or_fail(args.gpu)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        print(f"[Table4a] Locked strictly idle GPU {gpu_idx}", flush=True)
    else:
        gpu_idx = int(os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0])
        check_gpu_idle_or_fail(gpu_idx)
        print(f"[Table4a] Verified pre-locked GPU {gpu_idx} is strictly idle", flush=True)

    probe_dir = PROBE_ROOT / args.model_key
    probe_dir.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(spec["model_path"], local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        spec["model_path"],
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda:0")
    load_sec = time.perf_counter() - t_load
    sha_init = compute_oproj_sha256_raw(model)
    print(
        f"[Table4a] Loaded {spec['display_name']} in {load_sec:.2f}s | "
        f"L={model.config.num_hidden_layers} H_q={model.config.num_attention_heads} "
        f"H_kv={model.config.num_key_value_heads} d={model.config.hidden_size} | sha256={sha_init[:16]}...",
        flush=True,
    )

    if args.skip_probe and (probe_dir / "probe_summary.json").exists():
        probe_summary = json.loads((probe_dir / "probe_summary.json").read_text(encoding="utf-8"))
        print(f"[Table4a] Loaded cached Phase 1 probe_summary.json ({probe_summary['selection_rule']})", flush=True)
    else:
        probe_summary = run_phase1_probe(model, tokenizer, args.model_key, spec, probe_dir)

    if args.probe_only:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[Table4a {args.model_key} PROBE ONLY DONE]", flush=True)
        return

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    gc.collect()
    torch.cuda.empty_cache()

    selected_heads = [(int(l), int(h)) for l, h in probe_summary["selected_heads"]]
    selected_weights = [float(w) for w in probe_summary["selected_weights_raw"]]

    scorer = Table4aMemoryFlowScorer(model, tokenizer, args.model_key, spec, selected_heads, selected_weights)
    ds_map = [
        ("genmem100", DATA_DIR / "genmem_100_gold_v1.json"),
        ("dr2_100", DATA_DIR / "dr2_100_gold_v1.json"),
        ("moduleb150", DATA_DIR / "module_b_150_gold_v1.json"),
    ]
    all_res = {}
    for ds_tag, gpath in ds_map:
        print(f"\n=== [{spec['display_name']}] Phase 2 Eval on {ds_tag} (early-exit L={scorer.max_layer}/{model.config.num_hidden_layers-1}) ===", flush=True)
        all_res[ds_tag] = run_one_dataset(scorer, ds_tag, gpath)

    sha_final = compute_oproj_sha256_raw(model)
    assert sha_final == sha_init, f"CRITICAL: {args.model_key} o_proj weights changed during Phase 2!"

    macro = compute_macro_summary(all_res)
    total_eval_sec = sum(all_res[k]["meta"]["runtime_seconds"] for k in ("genmem100", "dr2_100", "moduleb150"))
    peak_eval_vram = max(all_res[k]["meta"]["peak_vram_gib"] for k in ("genmem100", "dr2_100", "moduleb150"))
    total_oom = sum(all_res[k]["meta"]["oom_fallbacks"] for k in ("genmem100", "dr2_100", "moduleb150"))

    final_bundle = {
        "model_key": args.model_key,
        "display_name": spec["display_name"],
        "load_seconds": round(load_sec, 3),
        "oproj_sha256_init": sha_init,
        "oproj_sha256_final": sha_final,
        "weights_unchanged_end_to_end": (sha_init == sha_final),
        "probe_summary": probe_summary,
        "eval_total_runtime_seconds": round(total_eval_sec, 3),
        "eval_peak_vram_gib": round(peak_eval_vram, 3),
        "eval_total_oom_fallbacks": total_oom,
        "macro_summary": macro,
        "datasets": all_res,
    }
    out_path = SCORES_DIR / f"mf_{args.model_key}_table4a_summary.json"
    out_path.write_text(json.dumps(final_bundle, indent=2), encoding="utf-8")

    fn = macro["forest_nat"]["macro_blind"]
    f10 = macro["flat_top10"]["macro_blind"]
    print(
        f"\n================ [{spec['display_name']} COMPLETE] ================\n"
        f"  3-Dataset Leak-Free Macro (forest_nat): P={fn['p']:.2f}% R={fn['r']:.2f}% F1={fn['f1']:.2f}% "
        f"C@10={fn['c10']:.2f}% HopF1={fn['hop_f1']:.2f}% PathC={fn['path_c']:.2f}%\n"
        f"  3-Dataset Leak-Free Macro (flat_top10): C@10={f10['c10']:.2f}% R={f10['r']:.2f}% F1={f10['f1']:.2f}%\n"
        f"  Per-dataset forest_nat F1: GenMem-Blind={macro['forest_nat']['genmem_blind']['f1']:.2f}% | "
        f"DR2-100={macro['forest_nat']['dr2_100']['f1']:.2f}% | ModuleB-150={macro['forest_nat']['moduleb150']['f1']:.2f}%\n"
        f"  Phase 1 Probe={probe_summary['total_phase1_sec']:.1f}s ({probe_summary['probe_peak_vram_gib']:.2f}GiB) | "
        f"Phase 2 350-Target Eval={total_eval_sec:.1f}s ({peak_eval_vram:.2f}GiB, OOM={total_oom}) | SHA256_MATCH=True\n"
        f"===================================================================",
        flush=True,
    )

    del scorer, model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
