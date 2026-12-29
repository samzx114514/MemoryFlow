"""Part B (GPU): Zero-prior Differential TITO Replay Model Shapley probing + Eval head extraction
on next-generation backbone Qwen3-8B (36 layers x 32 query heads = 1,152 heads, GQA 4:1, QK-Norm).
Strict safety:
  - Zero optimizer.step(); verifies o_proj SHA256 before probing, after probing, and after extraction.
  - Verifies QK-Norm attention extractor numerically against eager HF attention before extraction.
  - Saves all outputs strictly under opt_v2/ and releases GPU immediately upon completion.
"""
from __future__ import annotations

import gc
import json
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

PILOT = Path("/data1/songzhengxing_intern_dccv2/mf_probing_pilot_20261211")
OPT_V2 = PILOT / "opt_v2"
sys.path.insert(0, str(PILOT / "code"))
sys.path.insert(0, str(OPT_V2 / "code"))

from common_extractor import UnifiedMultiHeadAttentionExtractor
from eval_engine import CASES_PATH, MF_ROOT, TABLES_DIR, load_episode_static
from shapley_core import (
    OProjShapleyAccumulator,
    compute_oproj_sha256,
    prepare_model_for_oproj_probing,
    topk_heads,
)

if str(MF_ROOT) not in sys.path:
    sys.path.insert(0, str(MF_ROOT))
from source_path_v1.replay_rich import token_span

QWEN3_PATH = Path("/data1/models/Qwen/Qwen3-8B")
split = json.loads((PILOT / "split_manifest.json").read_text())
all_cases = {c["case_id"]: c for c in json.loads(CASES_PATH.read_text())}
probe_cases = [all_cases[cid] for cid in split["probe_case_ids"]]
eval_sids = split["eval_sample_ids"]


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


# 1. Verify tokenizer compatibility across ALL Probe + Eval samples
tok3 = AutoTokenizer.from_pretrained(QWEN3_PATH, local_files_only=True)
vocab_sz = len(tok3)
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

assert max_tid_seen < vocab_sz, f"Token ID {max_tid_seen} >= Qwen3 vocab {vocab_sz}"
print(f"Qwen3-8B prepared {len(samples)} Probe TITO samples (max_tid={max_tid_seen} < vocab={vocab_sz})", flush=True)

device = torch.device("cuda:0")
t_load = time.perf_counter()
model = AutoModelForCausalLM.from_pretrained(
    QWEN3_PATH,
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
    local_files_only=True,
).to(device)
num_layers = model.config.num_hidden_layers
num_heads = model.config.num_attention_heads
num_kv = model.config.num_key_value_heads
head_dim = model.config.head_dim
print(
    f"Loaded Qwen3-8B in {time.perf_counter()-t_load:.1f}s | L={num_layers}, H_q={num_heads}, H_kv={num_kv}, d_h={head_dim} (total={num_layers*num_heads} heads)",
    flush=True,
)

# 2. Numerical self-test of UnifiedMultiHeadAttentionExtractor (QK-Norm + RoPE) vs eager HF attention
model.eval()
with torch.no_grad():
    test_p = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    test_g = [1100, 1200, 1300, 1400, 1500, 1600]
    test_sources = [{"token_span": [0, 3]}, {"token_span": [3, 7]}, {"token_span": [7, 10]}]
    test_heads = [(0, 0), (18, 11), (35, 31)]
    model.config._attn_implementation = "eager"
    with UnifiedMultiHeadAttentionExtractor(model, test_heads) as ext:
        ext_out = ext.extract_call(test_p, test_g, test_sources, device)
    ids_t = torch.tensor([test_p + test_g[:-1]], dtype=torch.long, device=device)
    eager_out = model(input_ids=ids_t, use_cache=False, output_attentions=True)
    model.config._attn_implementation = "sdpa"
    max_err = 0.0
    for (l, h) in test_heads:
        w = eager_out.attentions[l][0, h, len(test_p) - 1 : len(test_p) - 1 + len(test_g), :].float().cpu().numpy()
        ref = np.stack([w[:, 0:3].sum(axis=1), w[:, 3:7].sum(axis=1), w[:, 7:10].sum(axis=1)], axis=1)
        err = float(np.max(np.abs(ext_out[(l, h)] - ref)))
        max_err = max(max_err, err)
    del ids_t, eager_out
    torch.cuda.empty_cache()
    print(f"QK-Norm Extractor Self-Test vs Eager Attention: max_abs_err = {max_err:.2e} (PASS={max_err < 1.5e-2})", flush=True)
    assert max_err < 1.5e-2, f"QK-Norm extractor mismatch: {max_err}"

# 3. Differential TITO Replay Model Shapley Probing (Probe Split, 46 targets)
o_projs = prepare_model_for_oproj_probing(model)
sha_before = compute_oproj_sha256(o_projs)
print(f"o_proj SHA256 before probing: {sha_before[:16]}...", flush=True)

torch.cuda.reset_peak_memory_stats(device)
acc_full = OProjShapleyAccumulator(o_projs, num_heads=num_heads)
acc_nogold = OProjShapleyAccumulator(o_projs, num_heads=num_heads)


def run_one_pass(prompt_ids, gen_ids, out_l, out_r, acc, check_nonzero=False):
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
    acc.update(o_projs, check_nonzero=check_nonzero)
    del input_ids, base_out, target_h, logits, targets, loss
    return loss_val


t_probe = time.perf_counter()
losses_full, losses_nogold, delta_losses = [], [], []
for idx, s in enumerate(samples):
    lf = run_one_pass(s["prompt_ids"], s["gen_ids"], s["out_l"], s["out_r"], acc_full, check_nonzero=(idx == 0))
    ln = run_one_pass(s["prompt_no_gold"], s["gen_ids"], s["out_l"], s["out_r"], acc_nogold, check_nonzero=(idx == 0))
    losses_full.append(lf)
    losses_nogold.append(ln)
    delta_losses.append(ln - lf)
    if (idx + 1) % 8 == 0 or (idx + 1) == len(samples):
        print(
            f"  [Qwen3-8B Probe] {idx+1}/{len(samples)} | full={lf:.4f} nogold={ln:.4f} dL={ln-lf:+.4f} "
            f"| mean_dL={np.mean(delta_losses):+.4f} | elapsed={time.perf_counter()-t_probe:.1f}s",
            flush=True,
        )

probe_sec = time.perf_counter() - t_probe
probe_peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
sha_after_probe = compute_oproj_sha256(o_projs)
assert sha_before == sha_after_probe, "CRITICAL: Qwen3 o_proj weights changed during probing!"
pos_rate = float(np.mean([d > 0 for d in delta_losses]))
print(
    f"Qwen3-8B Probe DONE in {probe_sec:.1f}s | peak_vram={probe_peak_gib:.2f} GiB | SHA256 MATCH={sha_before==sha_after_probe}\n"
    f"  Sanity: mean L_full={np.mean(losses_full):.4f}, mean L_nogold={np.mean(losses_nogold):.4f}, "
    f"mean dL={np.mean(delta_losses):+.4f} (median={np.median(delta_losses):+.4f}, L_nogold>L_full in {pos_rate*100:.1f}%)",
    flush=True,
)

phi_f, fo_f, so_f, gw_f = acc_full.finalize_elem()
phi_n, fo_n, so_n, gw_n = acc_nogold.finalize_elem()
aggs_full = acc_full.aggregate_heads(phi_f, fo_f, so_f, gw_f)
aggs_nogold = acc_nogold.aggregate_heads(phi_n, fo_n, so_n, gw_n)
phi_prov = [pf - pn for pf, pn in zip(phi_f, phi_n)]
fo_prov = [ff - fn for ff, fn in zip(fo_f, fo_n)]
so_prov = [sf - sn for sf, sn in zip(so_f, so_n)]
gw_diff = gw_n - gw_f
aggs_prov = acc_full.aggregate_heads(phi_prov, fo_prov, so_prov, gw_diff)

# Free large CPU accumulators right away
del acc_full, acc_nogold, phi_f, fo_f, so_f, phi_n, fo_n, so_n, phi_prov, fo_prov, so_prov
gc.collect()

probe_dir = OPT_V2 / "outputs" / "qwen3_probe"
probe_dir.mkdir(parents=True, exist_ok=True)
save_dict = {}
for k, v in aggs_full.items():
    save_dict[f"full_{k}"] = v
for k, v in aggs_nogold.items():
    save_dict[f"nogold_{k}"] = v
for k, v in aggs_prov.items():
    save_dict[f"prov_{k}"] = v
np.savez(probe_dir / "scores_36x32.npz", **save_dict)

top16_q3 = {
    "prov_sum_phi_desc": topk_heads(aggs_prov["sum_phi"], 16, descending=True),
    "prov_sum_first_order_desc": topk_heads(aggs_prov["sum_first_order"], 16, descending=True),
    "prov_mean_abs_phi_desc": topk_heads(aggs_prov["mean_abs_phi"], 16, descending=True),
    "full_sum_phi_desc": topk_heads(aggs_full["sum_phi"], 16, descending=True),
}
print("Qwen3-8B Top-16 prov_sum_phi_desc:", [(x["layer"], x["head"], round(x["score"], 5)) for x in top16_q3["prov_sum_phi_desc"]], flush=True)

probe_summary = {
    "model": str(QWEN3_PATH),
    "architecture": {"num_layers": num_layers, "num_heads": num_heads, "num_kv_heads": num_kv, "head_dim": head_dim, "total_heads": num_layers * num_heads, "qk_norm": True},
    "extractor_selftest_max_abs_err": max_err,
    "num_probe_samples": len(samples),
    "loss_sanity": {
        "mean_full": float(np.mean(losses_full)),
        "mean_nogold": float(np.mean(losses_nogold)),
        "mean_delta": float(np.mean(delta_losses)),
        "median_delta": float(np.median(delta_losses)),
        "positive_delta_rate": pos_rate,
    },
    "probe_sec": probe_sec,
    "probe_peak_vram_gib": probe_peak_gib,
    "oproj_sha256_before": sha_before,
    "oproj_sha256_after_probe": sha_after_probe,
    "top16": top16_q3,
}
(probe_dir / "summary.json").write_text(json.dumps(probe_summary, indent=2) + "\n")

# 4. Switch to inference mode and extract Eval Split heads (Top-16 sum_phi + Top-8 sum_fo + Random 3 seeds K<=8)
model.gradient_checkpointing_disable()
for p in model.parameters():
    p.requires_grad_(False)
model.eval()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats(device)

shapley_top16 = [(int(x["layer"]), int(x["head"])) for x in top16_q3["prov_sum_phi_desc"]]
shapley_scores = {(int(x["layer"]), int(x["head"])): float(x["score"]) for x in top16_q3["prov_sum_phi_desc"]}
fo_top8 = [(int(x["layer"]), int(x["head"])) for x in top16_q3["prov_sum_first_order_desc"][:8]]
fo_scores = {(int(x["layer"]), int(x["head"])): float(x["score"]) for x in top16_q3["prov_sum_first_order_desc"][:8]}

all_1152 = [(l, h) for l in range(num_layers) for h in range(num_heads)]
random_sets = {}
for seed in (101, 202, 303):
    rng = random.Random(seed)
    perm = list(all_1152)
    rng.shuffle(perm)
    random_sets[seed] = perm[:8]

union_heads = sorted(set(shapley_top16) | set(fo_top8) | {lh for arr in random_sets.values() for lh in arr})
print(f"\nExtracting {len(union_heads)} unique Qwen3-8B heads across 19 Eval trajectories...", flush=True)

per_head_eval = {lh: {sid: {} for sid in eval_sids} for lh in union_heads}
t_ext = time.perf_counter()
total_calls = 0
with UnifiedMultiHeadAttentionExtractor(model, union_heads) as ext:
    for s_idx, sid in enumerate(eval_sids, 1):
        _, _, inputs = load_episode_static(sid)
        for idx, job in enumerate(inputs):
            cid = f"call{idx:02d}"
            resp = json.loads((TABLES_DIR / sid / cid / job["output_receipt"]).read_text())
            gen_ids = resp["choices"][0]["token_ids"]
            head_mats = ext.extract_call(job["prompt_ids"], gen_ids, job["sources"], device)
            for lh, mat in head_mats.items():
                per_head_eval[lh][sid][cid] = mat
            total_calls += 1
        if s_idx % 5 == 0 or s_idx == len(eval_sids):
            print(f"  [Qwen3-8B Eval Ext] {s_idx}/{len(eval_sids)} traj ({total_calls} calls) | elapsed={time.perf_counter()-t_ext:.1f}s", flush=True)

ext_sec = time.perf_counter() - t_ext
ext_peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
sha_after_ext = compute_oproj_sha256(o_projs)
assert sha_before == sha_after_ext, "CRITICAL: Qwen3 o_proj weights changed during extraction!"

cache_path = OPT_V2 / "cache" / "qwen3_eval_heads.pkl"
with cache_path.open("wb") as f:
    pickle.dump({
        "model": str(QWEN3_PATH),
        "shapley_top16": shapley_top16,
        "shapley_scores": shapley_scores,
        "fo_top8": fo_top8,
        "fo_scores": fo_scores,
        "random_sets": random_sets,
        "per_head": per_head_eval,
        "ext_sec": ext_sec,
        "ext_peak_gib": ext_peak_gib,
        "total_calls": total_calls,
    }, f, protocol=pickle.HIGHEST_PROTOCOL)

probe_summary["eval_extract_calls"] = total_calls
probe_summary["eval_extract_unique_heads"] = len(union_heads)
probe_summary["eval_extract_sec"] = ext_sec
probe_summary["eval_extract_peak_vram_gib"] = ext_peak_gib
probe_summary["oproj_sha256_after_extract"] = sha_after_ext
probe_summary["weights_unchanged"] = (sha_before == sha_after_probe == sha_after_ext)
(probe_dir / "summary.json").write_text(json.dumps(probe_summary, indent=2) + "\n")

print(f"\nALL QWEN3-8B GPU WORK DONE! Ext={total_calls} calls ({ext_sec:.1f}s, {ext_peak_gib:.2f} GiB), SHA256 MATCH={probe_summary['weights_unchanged']}", flush=True)
