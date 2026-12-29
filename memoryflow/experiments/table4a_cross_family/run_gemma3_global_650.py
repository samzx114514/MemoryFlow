#!/usr/bin/env python3
"""Run Architecture-Aware Global-Only (`full_attention`) Zero-Prior Phase 2 (650 Targets) for Gemma-3-12B-it.

Reuses the exact frozen Phase 1 probe outputs from `gemma3_12b/probe/probe_summary.json`
and applies the structural full-context filter (`layer_type == 'full_attention'`, i.e., `sliding_window is None`)
intersected with the exact zero-prior rule (`layer < 0.90*L` & `evR >= 0.30` -> Top-5 by `phi_prov`).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import torch
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mf_common_xfam import BASE_DIR, check_gpu_idle_or_fail
from run_cross_family_650 import (
    ALL_DATASETS,
    BackboneAdapter,
    CrossFamilyMemoryFlowScorer,
    compute_6ds_macro,
    run_one_dataset,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--gpu", type=int, default=2)
    args = p.parse_args()

    gpu_idx = int(os.environ.get("CUDA_VISIBLE_DEVICES", str(args.gpu)).split(",")[0])
    assert gpu_idx == args.gpu, f"CUDA_VISIBLE_DEVICES={gpu_idx} != --gpu {args.gpu}"
    check_gpu_idle_or_fail(gpu_index=args.gpu, min_free_gib=70.0, max_util=5)
    print(f"[Gemma3-Global] Verified strictly idle GPU {args.gpu}", flush=True)

    src_probe = BASE_DIR / "gemma3_12b" / "probe" / "probe_summary.json"
    probe_raw = json.loads(src_probe.read_text(encoding="utf-8"))

    # Exact zero-prior selection restricted strictly to full_attention (sliding_window is None) layers
    global_passing = [
        r for r in probe_raw["top24_candidates"]
        if r["layer_type"] == "full_attention" and r["passes_exact_rule"]
    ]
    assert len(global_passing) >= 5, f"Expected >=5 global passing heads, got {len(global_passing)}"
    top5 = global_passing[:5]
    selected_heads = [(int(r["layer"]), int(r["head"])) for r in top5]
    selected_weights = [float(r["phi_prov"]) for r in top5]
    w_sum = sum(selected_weights)

    model_key = "gemma3_12b_global"
    spec = {
        "display_name": "MemoryFlow-Gemma-3-12B-it (Global-Only)",
        "family": "Gemma-3",
        "params_b": 12.2,
        "native_max_pos": 131072,
        "chunk_large": 32,
        "arch_kind": "gemma3",
    }

    model_root = BASE_DIR / model_key
    probe_dir = model_root / "probe"
    pred_dir = model_root / "predictions"
    scores_dir = model_root / "scores"
    for d in (probe_dir, pred_dir, scores_dir):
        d.mkdir(parents=True, exist_ok=True)

    probe_global = dict(probe_raw)
    probe_global["model_key"] = model_key
    probe_global["display_name"] = spec["display_name"]
    probe_global["selection_rule"] = "exact_zero_prior_full_attention_only_top24_L<0.9L_evR>=0.30_top5"
    probe_global["selected_heads"] = [[l, h] for l, h in selected_heads]
    probe_global["selected_weights_raw"] = selected_weights
    probe_global["selected_heads_detail"] = [
        {
            "layer": int(r["layer"]),
            "head": int(r["head"]),
            "layer_type": r["layer_type"],
            "sliding_window": r["sliding_window"],
            "phi_prov": float(r["phi_prov"]),
            "evR": float(r["evR"]),
            "weight_norm": float(r["phi_prov"]) / w_sum,
        }
        for r in top5
    ]
    probe_global["global_vs_local_diagnostic"] = dict(
        probe_raw["global_vs_local_diagnostic"],
        selected_global_count=5,
        selected_local_count=0,
    )
    (probe_dir / "probe_summary.json").write_text(json.dumps(probe_global, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Gemma3-Global] Selected 5/5 GLOBAL heads (early-exit L={max(l for l,_ in selected_heads)}/47): "
        f"{[(r['layer'], r['head'], round(r['evR'], 3), round(r['phi_prov'], 5)) for r in top5]}",
        flush=True,
    )

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, use_fast=True)
    adapter = BackboneAdapter(args.model_path, "gemma3", device="cuda:0")
    adapter.freeze_eval()
    load_sec = time.perf_counter() - t_load
    sha_init = adapter.oproj_sha256_raw()
    assert sha_init == probe_raw["oproj_sha256_before"], "SHA-256 mismatch vs Phase 1 probe!"
    print(f"[Gemma3-Global] Loaded in {load_sec:.2f}s | sha256={sha_init[:16]}... (MATCH Phase 1)", flush=True)

    scorer = CrossFamilyMemoryFlowScorer(adapter, tokenizer, model_key, spec, selected_heads, selected_weights)
    all_res = {}
    for ds_tag, gpath in ALL_DATASETS:
        print(
            f"\n=== [{spec['display_name']}] Phase 2 Eval on {ds_tag} "
            f"(early-exit L={scorer.max_layer}/{adapter.num_layers - 1}) ===",
            flush=True,
        )
        all_res[ds_tag] = run_one_dataset(scorer, ds_tag, gpath, pred_dir, scores_dir)

    sha_final = adapter.oproj_sha256_raw()
    assert sha_final == sha_init, "CRITICAL: o_proj SHA-256 changed!"

    macro = compute_6ds_macro(all_res)
    total_eval_sec = sum(all_res[k]["meta"]["runtime_seconds"] for k, _ in ALL_DATASETS)
    peak_eval_vram = max(all_res[k]["meta"]["peak_vram_gib"] for k, _ in ALL_DATASETS)
    total_oom = sum(all_res[k]["meta"]["oom_fallbacks"] for k, _ in ALL_DATASETS)
    total_targets = sum(all_res[k]["meta"]["n_targets"] for k, _ in ALL_DATASETS)

    final_bundle = {
        "model_key": model_key,
        "display_name": spec["display_name"],
        "family": spec["family"],
        "params_b": spec["params_b"],
        "load_seconds": round(load_sec, 3),
        "oproj_sha256_init": sha_init,
        "oproj_sha256_final": sha_final,
        "weights_unchanged_end_to_end": (sha_init == sha_final),
        "probe_summary": probe_global,
        "total_targets_evaluated": total_targets,
        "eval_total_runtime_seconds": round(total_eval_sec, 3),
        "eval_peak_vram_gib": round(peak_eval_vram, 3),
        "eval_total_oom_fallbacks": total_oom,
        "macro_summary": macro,
        "datasets": all_res,
    }
    (scores_dir / f"mf_{model_key}_650_summary.json").write_text(json.dumps(final_bundle, indent=2), encoding="utf-8")

    fn = macro["forest_nat"]["macro_6ds_blind"]
    f5 = macro["flat_top5"]["macro_6ds_blind"]
    f10 = macro["flat_top10"]["macro_6ds_blind"]
    print(
        f"\n================ [{spec['display_name']} 650-TARGET COMPLETE] ================\n"
        f"  6-DS Leak-Free Macro (forest_nat): P={fn['p']:.2f}% R={fn['r']:.2f}% F1={fn['f1']:.2f}% "
        f"C@10={fn['c10']:.2f}% HopF1={fn['hop_f1']:.2f}% PathC={fn['path_c']:.2f}%\n"
        f"  6-DS Leak-Free Macro (flat_top5):  F1={f5['f1']:.2f}% C@10={f5['c10']:.2f}%\n"
        f"  6-DS Leak-Free Macro (flat_top10): F1={f10['f1']:.2f}% C@10={f10['c10']:.2f}%\n"
        f"  Per-DS forest_nat F1: GM-B={macro['forest_nat']['genmem_blind']['f1']:.2f}% | "
        f"DR2={macro['forest_nat']['dr2_100']['f1']:.2f}% | WS80={macro['forest_nat']['widesearch80']['f1']:.2f}% | "
        f"ModB={macro['forest_nat']['moduleb150']['f1']:.2f}% | ModC={macro['forest_nat']['modulec120']['f1']:.2f}% | "
        f"ModD={macro['forest_nat']['moduled100']['f1']:.2f}%\n"
        f"  Phase 2 650-Tgt={total_eval_sec:.1f}s ({peak_eval_vram:.2f}GiB, OOM={total_oom}) | SHA256_MATCH=True\n"
        f"==============================================================================",
        flush=True,
    )
    del scorer, adapter
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
