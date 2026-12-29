"""Plan B: Differential TITO Replay Probing via exact block-Fisher Model Shapley on Probe Split (18 traj, 46 targets).
Runs each sample twice:
  (1) Full TITO replay context [prompt_ids + generated_ids], CE loss ONLY on target statement output tokens.
  (2) Gold-removed TITO replay context [prompt_no_gold_ids + generated_ids], CE loss ONLY on the exact same target tokens.
Uses Model Shapley linearity axiom: phi_prov = phi_full - phi_no_gold.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from eval_engine import CASES_PATH, MF_ROOT, MODEL_PATH, TABLES_DIR
from shapley_core import (
    OProjShapleyAccumulator,
    compute_oproj_sha256,
    prepare_model_for_oproj_probing,
    topk_heads,
)

if str(MF_ROOT) not in sys.path:
    sys.path.insert(0, str(MF_ROOT))
from source_path_v1.replay_rich import token_span

WORK = Path("/data1/songzhengxing_intern_dccv2/mf_probing_pilot_20261211")
split = json.loads((WORK / "split_manifest.json").read_text())
all_cases = {c["case_id"]: c for c in json.loads(CASES_PATH.read_text())}
probe_cases = [all_cases[cid] for cid in split["probe_case_ids"]]


def find_gold_token_spans(case: dict, cols: list):
    """Identify all token spans in prompt columns that correspond to gold evidence (across all evidence_groups)."""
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

    # Merge overlapping spans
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


# Pre-build all 46 Probe samples
inputs_cache = {}
samples = []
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
    assert len(prompt_ids) == meta["prompt_tokens"]
    assert len(gen_ids) == meta["output_tokens"]

    rows = token_span(meta["output_offsets"], c["target"]["start"], c["target"]["end"])
    assert rows is not None and rows[1] > rows[0], f"Empty target token span for {c['case_id']}"
    out_l, out_r = rows

    gold_spans, matched_cols = find_gold_token_spans(c, meta["columns"])
    prompt_no_gold = remove_token_spans(prompt_ids, gold_spans)
    removed_toks = len(prompt_ids) - len(prompt_no_gold)
    assert removed_toks > 0, f"No gold tokens removed for {c['case_id']}"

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

full_lens = [len(s["prompt_ids"]) + len(s["gen_ids"]) for s in samples]
rm_toks = [s["removed_toks"] for s in samples]
print(f"Plan B prepared {len(samples)} TITO samples:")
print(f"  full seq len: min={min(full_lens)}, median={int(np.median(full_lens))}, max={max(full_lens)}")
print(f"  removed gold tokens: min={min(rm_toks)}, median={int(np.median(rm_toks))}, max={max(rm_toks)}")

device = torch.device("cuda:0")
t_load = time.perf_counter()
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
    local_files_only=True,
).to(device)
o_projs = prepare_model_for_oproj_probing(model)
sha_before = compute_oproj_sha256(o_projs)
print(f"Loaded model in {time.perf_counter()-t_load:.1f}s | o_proj SHA256 before: {sha_before[:16]}...")

torch.cuda.reset_peak_memory_stats(device)
acc_full = OProjShapleyAccumulator(o_projs, num_heads=model.config.num_attention_heads)
acc_nogold = OProjShapleyAccumulator(o_projs, num_heads=model.config.num_attention_heads)


def run_one_pass(prompt_ids, gen_ids, out_l, out_r, acc, check_nonzero=False):
    p = len(prompt_ids)
    # Only need tokens up to p + out_r (nothing after out_r affects causal loss on [out_l:out_r]!)
    seq = prompt_ids + gen_ids[:out_r]
    input_ids = torch.tensor([seq], dtype=torch.long, device=device)
    base_out = model.model(input_ids=input_ids, use_cache=False, output_attentions=False)
    # Predict gen_ids[out_l:out_r] from hidden states at [p - 1 + out_l : p - 1 + out_r]
    target_h = base_out.last_hidden_state[0, p - 1 + out_l : p - 1 + out_r, :]
    logits = model.lm_head(target_h).float()
    targets = torch.tensor(gen_ids[out_l:out_r], dtype=torch.long, device=device)
    loss = F.cross_entropy(logits, targets, reduction="mean")
    loss_val = float(loss.item())
    loss.backward()
    acc.update(o_projs, check_nonzero=check_nonzero)
    del input_ids, base_out, target_h, logits, targets, loss
    return loss_val


t0 = time.perf_counter()
losses_full, losses_nogold, delta_losses = [], [], []
for idx, s in enumerate(samples):
    lf = run_one_pass(s["prompt_ids"], s["gen_ids"], s["out_l"], s["out_r"], acc_full, check_nonzero=(idx == 0))
    ln = run_one_pass(s["prompt_no_gold"], s["gen_ids"], s["out_l"], s["out_r"], acc_nogold, check_nonzero=(idx == 0))
    losses_full.append(lf)
    losses_nogold.append(ln)
    delta_losses.append(ln - lf)

    if (idx + 1) % 8 == 0 or (idx + 1) == len(samples):
        print(
            f"  [Plan B] {idx+1}/{len(samples)} | full={lf:.4f} nogold={ln:.4f} dL={ln-lf:+.4f} "
            f"| mean_dL={np.mean(delta_losses):+.4f} | elapsed={time.perf_counter()-t0:.1f}s",
            flush=True,
        )

elapsed = time.perf_counter() - t0
peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
sha_after = compute_oproj_sha256(o_projs)
assert sha_before == sha_after, "CRITICAL: o_proj weights changed during probing!"
pos_rate = float(np.mean([d > 0 for d in delta_losses]))
print(
    f"Plan B DONE in {elapsed:.1f}s | peak_vram={peak_gib:.2f} GiB | o_proj SHA256 MATCH={sha_before == sha_after}\n"
    f"  Sanity Check: mean L_full={np.mean(losses_full):.4f}, mean L_nogold={np.mean(losses_nogold):.4f}, "
    f"mean dL={np.mean(delta_losses):+.4f} (median={np.median(delta_losses):+.4f}, L_nogold > L_full in {pos_rate*100:.1f}% cases)"
)

phi_f, fo_f, so_f, gw_f = acc_full.finalize_elem()
phi_n, fo_n, so_n, gw_n = acc_nogold.finalize_elem()

aggs_full = acc_full.aggregate_heads(phi_f, fo_f, so_f, gw_f)
aggs_nogold = acc_nogold.aggregate_heads(phi_n, fo_n, so_n, gw_n)

# Linearity axiom: phi_prov = phi_full - phi_no_gold (element-wise exact difference)
phi_prov = [pf - pn for pf, pn in zip(phi_f, phi_n)]
fo_prov = [ff - fn for ff, fn in zip(fo_f, fo_n)]
so_prov = [sf - sn for sf, sn in zip(so_f, so_n)]
gw_diff = gw_n - gw_f  # increase in |g*W| when gold evidence is removed
aggs_prov = acc_full.aggregate_heads(phi_prov, fo_prov, so_prov, gw_diff)

out_dir = WORK / "outputs" / "plan_b"
out_dir.mkdir(parents=True, exist_ok=True)
save_dict = {}
for k, v in aggs_full.items():
    save_dict[f"full_{k}"] = v
for k, v in aggs_nogold.items():
    save_dict[f"nogold_{k}"] = v
for k, v in aggs_prov.items():
    save_dict[f"prov_{k}"] = v
# Also store mean_abs_phi_nogold - mean_abs_phi_full
save_dict["diff_of_mean_abs_phi"] = aggs_nogold["mean_abs_phi"] - aggs_full["mean_abs_phi"]
np.savez(out_dir / "scores_28x28.npz", **save_dict)

# Compute Plan A vs Plan B overlap (Jaccard on Top-16)
plan_a_summary = json.loads((WORK / "outputs" / "plan_a" / "summary.json").read_text())
def jaccard(list1, list2, k=16):
    s1 = {(x["layer"], x["head"]) for x in list1[:k]}
    s2 = {(x["layer"], x["head"]) for x in list2[:k]}
    return len(s1 & s2) / len(s1 | s2) if (s1 | s2) else 0.0, sorted(s1 & s2)

top16_b = {
    "prov_sum_phi_desc": topk_heads(aggs_prov["sum_phi"], 16, descending=True),
    "prov_sum_phi_asc": topk_heads(aggs_prov["sum_phi"], 16, descending=False),
    "prov_mean_abs_phi_desc": topk_heads(aggs_prov["mean_abs_phi"], 16, descending=True),
    "diff_of_mean_abs_phi_desc": topk_heads(save_dict["diff_of_mean_abs_phi"], 16, descending=True),
    "prov_grad_trace_diff_desc": topk_heads(aggs_prov["grad_trace_abs_gw"], 16, descending=True),
    "prov_mean_abs_first_order_desc": topk_heads(aggs_prov["mean_abs_first_order"], 16, descending=True),
    "prov_sum_first_order_desc": topk_heads(aggs_prov["sum_first_order"], 16, descending=True),
    "full_mean_abs_phi_desc": topk_heads(aggs_full["mean_abs_phi"], 16, descending=True),
    "full_sum_phi_desc": topk_heads(aggs_full["sum_phi"], 16, descending=True),
    "full_sum_phi_asc": topk_heads(aggs_full["sum_phi"], 16, descending=False),
}

overlaps = {}
for ka in ("mean_abs_phi_desc", "sum_phi_desc", "sum_phi_asc", "grad_trace_abs_gw_desc"):
    for kb in ("prov_sum_phi_desc", "prov_mean_abs_phi_desc", "diff_of_mean_abs_phi_desc", "prov_grad_trace_diff_desc", "full_mean_abs_phi_desc"):
        j, inter = jaccard(plan_a_summary["top16"][ka], top16_b[kb], 16)
        overlaps[f"A:{ka}__vs__B:{kb}"] = {"jaccard_top16": j, "overlap_count": len(inter), "overlap_heads": inter}

summary = {
    "plan": "B_differential_TITO_replay_probing",
    "num_samples": len(samples),
    "full_seq_len_stats": {"min": int(min(full_lens)), "median": float(np.median(full_lens)), "max": int(max(full_lens))},
    "removed_gold_tokens_stats": {"min": int(min(rm_toks)), "median": float(np.median(rm_toks)), "max": int(max(rm_toks))},
    "loss_sanity": {
        "mean_full": float(np.mean(losses_full)),
        "mean_nogold": float(np.mean(losses_nogold)),
        "mean_delta": float(np.mean(delta_losses)),
        "median_delta": float(np.median(delta_losses)),
        "positive_delta_rate": pos_rate,
    },
    "elapsed_sec": elapsed,
    "peak_vram_gib": peak_gib,
    "oproj_sha256_before": sha_before,
    "oproj_sha256_after": sha_after,
    "weights_unchanged": sha_before == sha_after,
    "score_stats": {
        k: {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}
        for k, v in save_dict.items()
    },
    "top16": top16_b,
    "plan_a_vs_b_overlaps": overlaps,
}
(out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

for name in ("prov_sum_phi_desc", "prov_mean_abs_phi_desc", "diff_of_mean_abs_phi_desc", "prov_grad_trace_diff_desc", "full_mean_abs_phi_desc"):
    print(f"Top-8 {name}:", [(x["layer"], x["head"], round(x["score"], 6)) for x in top16_b[name][:8]])
print("Key Jaccard@16 overlaps:")
for k in ("A:mean_abs_phi_desc__vs__B:prov_mean_abs_phi_desc", "A:mean_abs_phi_desc__vs__B:prov_sum_phi_desc", "A:grad_trace_abs_gw_desc__vs__B:prov_grad_trace_diff_desc"):
    print(f"  {k}: {overlaps[k]}")
