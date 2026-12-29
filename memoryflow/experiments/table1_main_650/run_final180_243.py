#!/usr/bin/env python3
"""
Final-180 (WideSearch-80 + ModuleD-100) stage runner on Server 243 (GPU 7) for Stages 4-7
(True DFAMS, Bespoke-MiniCheck-7B, FlashTrace, ContextCite Native Flat Option A)
plus optional ModuleC-120 5-head cache extraction for complete 650-target Table 2b.
Strictly isolated: never overwrites any existing genmem100 / dr2_100 / moduleb150 / modulec120 files.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

BASE_DIR = Path("/data1/songzhengxing_intern_dccv2/mf_main_350_20261219")
SCRIPTS_DIR = BASE_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mf_common import (
    DATA_DIR,
    PRED_DIR,
    SCORES_DIR,
    check_gpu_idle_or_fail,
    compute_oproj_sha256,
    format_brief_line,
    run_scorer,
)

DATASETS: List[Tuple[str, Path]] = [
    ("widesearch80", DATA_DIR / "widesearch_80_gold_v1.json"),
    ("moduled100", DATA_DIR / "module_d_100_gold_v1.json"),
]


def compact_rep(rep: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "counts": rep["counts"],
        "final_metrics": rep["final_metrics"],
        "intermediate_metrics": rep["intermediate_metrics"],
        "unsupported_metrics": rep["unsupported_metrics"],
    }


def score_moduled_breakdowns(gold_path: Path, pred_path: Path) -> Dict[str, Any]:
    import score_module_a  # type: ignore

    gold = score_module_a.load_json(gold_path)
    pred = score_module_a.load_json(pred_path)
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    by_fw: Dict[str, List[Dict[str, Any]]] = {}
    for traj in gold.get("trajectories", []):
        dom = traj.get("source_domain", "unknown")
        by_dom.setdefault(dom, []).append(traj)
        fw = (traj.get("execution_env") or {}).get("framework", "unknown")
        by_fw.setdefault(fw, []).append(traj)
    out: Dict[str, Any] = {"by_domain": {}, "by_framework": {}}
    for k, trajs in sorted(by_dom.items()):
        if trajs:
            out["by_domain"][k] = compact_rep(score_module_a.evaluate({"trajectories": trajs}, pred))
    for k, trajs in sorted(by_fw.items()):
        if trajs:
            out["by_framework"][k] = compact_rep(score_module_a.evaluate({"trajectories": trajs}, pred))
    return out


def score_all_breakdowns_for_prefix(prefix: str, ds_tag: str, gold_path: Path) -> Dict[str, Any]:
    if ds_tag != "moduled100":
        return {}
    pattern = f"{prefix}_{ds_tag}_*.json"
    out: Dict[str, Any] = {}
    for pred_path in sorted(PRED_DIR.glob(pattern)):
        stem = pred_path.stem
        variant = stem[len(f"{prefix}_{ds_tag}_"):]
        bd = score_moduled_breakdowns(gold_path, pred_path)
        bd_path = SCORES_DIR / f"{prefix}_{ds_tag}_{variant}_breakdowns.json"
        bd_path.write_text(json.dumps(bd, ensure_ascii=False, indent=2), encoding="utf-8")
        out[variant] = bd
    return out


def lock_gpu(gpu_id: int, label: str) -> int:
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        gpu_idx = check_gpu_idle_or_fail(gpu_id)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        print(f"[{label}] Locked strictly idle GPU {gpu_idx}", flush=True)
    else:
        gpu_idx = int(os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0])
        check_gpu_idle_or_fail(gpu_idx)
        print(f"[{label}] Verified pre-locked GPU {gpu_idx} is strictly idle", flush=True)
    return gpu_idx


def run_stage_dfams(gpu_id: int) -> None:
    lock_gpu(gpu_id, "TrueDFAMS")
    import torch
    import run_dfams_wave2a  # type: ignore

    scorer = run_dfams_wave2a.TrueDFAMSScorer(seeds=(0, 1, 2), forest_temp=0.07)
    print(
        f"[DFAMS] Loaded Qwen2.5-7B + 3-seed AlignMLP in {scorer.load_seconds:.2f}s | "
        f"layers={scorer.top_layers} | up_proj={scorer.upproj_sha_before[:16]}... "
        f"o_proj={scorer.oproj_sha_before[:16]}...",
        flush=True,
    )
    eq_diff = scorer.verify_fast_loop_equivalence(list(range(100, 164)))
    print(f"[DFAMS] Fast-loop vs HF max_abs_diff = {eq_diff:.3e}", flush=True)
    assert eq_diff < 2.0, f"Fast-loop mismatch too large: {eq_diff}"

    for ds_tag, gold_path in DATASETS:
        t0 = time.perf_counter()
        res = run_dfams_wave2a.run_one_dataset(scorer, ds_tag, gold_path)
        up_after = run_dfams_wave2a.compute_upproj_sha256(scorer.model)
        op_after = compute_oproj_sha256(scorer.model)
        assert up_after == scorer.upproj_sha_before, "CRITICAL: up_proj weights changed!"
        assert op_after == scorer.oproj_sha_before, "CRITICAL: o_proj weights changed!"
        print(
            f"[DFAMS] {ds_tag} SHA-256 verified unchanged: up_proj={up_after[:16]}... o_proj={op_after[:16]}...",
            flush=True,
        )

        bd = score_all_breakdowns_for_prefix("dfams_true_qwen25", ds_tag, gold_path)
        out_sum = SCORES_DIR / f"dfams_true_qwen25_{ds_tag}_summary.json"
        out_sum.write_text(
            json.dumps(
                {
                    "stage": "dfams_true_qwen25",
                    "dataset": ds_tag,
                    "up_proj_sha256_verified": up_after,
                    "o_proj_sha256_verified": op_after,
                    "fast_loop_max_abs_diff": eq_diff,
                    "elapsed_seconds": round(time.perf_counter() - t0, 3),
                    "result": res,
                    "breakdowns": bd,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[STAGE dfams {ds_tag} DONE] saved {out_sum}", flush=True)

    del scorer
    gc.collect()
    torch.cuda.empty_cache()


def run_stage_minicheck(gpu_id: int) -> None:
    lock_gpu(gpu_id, "MiniCheck-7B")
    import run_minicheck_wave2a  # type: ignore

    scorer = run_minicheck_wave2a.MiniCheckWave2AScorer(
        run_minicheck_wave2a.DEFAULT_MODEL_PATH, backend="auto"
    )
    print(
        f"[MiniCheck] Loaded Bespoke-MiniCheck-7B (backend={scorer.backend_used}) in "
        f"{scorer.load_seconds:.2f}s | yes_ids={sorted(scorer.yes_ids)}",
        flush=True,
    )
    for ds_tag, gold_path in DATASETS:
        t0 = time.perf_counter()
        res = run_minicheck_wave2a.run_one_dataset(
            scorer, ds_tag, gold_path, threshold=0.5, run_forest=True
        )
        bd = score_all_breakdowns_for_prefix("minicheck7b", ds_tag, gold_path)
        out_sum = SCORES_DIR / f"minicheck7b_{ds_tag}_summary.json"
        out_sum.write_text(
            json.dumps(
                {
                    "stage": "minicheck7b",
                    "dataset": ds_tag,
                    "backend": scorer.backend_used,
                    "elapsed_seconds": round(time.perf_counter() - t0, 3),
                    "result": res,
                    "breakdowns": bd,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[STAGE minicheck {ds_tag} DONE] saved {out_sum}", flush=True)

    del scorer
    gc.collect()


def run_stage_flashtrace(gpu_id: int) -> None:
    lock_gpu(gpu_id, "FlashTrace")
    import torch
    import run_flashtrace_wave2a  # type: ignore

    scorer = run_flashtrace_wave2a.FlashTraceWave2AScorer(run_flashtrace_wave2a.MODEL_PATH)
    print(
        f"[FlashTrace] Loaded Qwen2.5-7B in {scorer.load_seconds:.2f}s | "
        f"sha256={scorer.sha256_before[:16]}...",
        flush=True,
    )
    for idx, (ds_tag, gold_path) in enumerate(DATASETS):
        t0 = time.perf_counter()
        res = run_flashtrace_wave2a.run_one_dataset(scorer, ds_tag, gold_path, verify_once=(idx == 0))
        sha_after = compute_oproj_sha256(scorer.model)
        assert sha_after == scorer.sha256_before, "CRITICAL: o_proj weights changed!"
        print(f"[FlashTrace] {ds_tag} o_proj SHA-256 verified unchanged: {sha_after[:16]}...", flush=True)

        bd = score_all_breakdowns_for_prefix("flashtrace_qwen25", ds_tag, gold_path)
        out_sum = SCORES_DIR / f"flashtrace_qwen25_{ds_tag}_summary.json"
        out_sum.write_text(
            json.dumps(
                {
                    "stage": "flashtrace_qwen25",
                    "dataset": ds_tag,
                    "o_proj_sha256_verified": sha_after,
                    "elapsed_seconds": round(time.perf_counter() - t0, 3),
                    "result": res,
                    "breakdowns": bd,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[STAGE flashtrace {ds_tag} DONE] saved {out_sum}", flush=True)

    del scorer
    gc.collect()
    torch.cuda.empty_cache()


def run_stage_contextcite(gpu_id: int) -> None:
    lock_gpu(gpu_id, "ContextCite")
    import torch
    import run_contextcite_wave2b  # type: ignore

    cpu_test = run_contextcite_wave2b.run_cpu_selftest()
    print(f"[ContextCite CPU SelfTest] {json.dumps(cpu_test)}", flush=True)

    for ds_tag, gold_path in DATASETS:
        run_contextcite_wave2b.DATASET_SPECS[ds_tag] = {
            "gold": gold_path,
            "blind_gold": None,
            "is_module_b": False,
        }

    scorer = run_contextcite_wave2b.ContextCiteScorer(
        run_contextcite_wave2b.DEFAULT_MODEL_PATH,
        num_ablations=64,
        ablation_keep_prob=0.5,
        lasso_alpha=0.01,
        base_seed=0,
        max_batch_size=8,
        batch_len_threshold=1536,
    )
    print(
        f"[ContextCite] Loaded Qwen2.5-7B-Instruct in {scorer.load_seconds:.2f}s | "
        f"o_proj_sha256={scorer.sha256_before[:16]}...",
        flush=True,
    )

    for ds_tag, gold_path in DATASETS:
        t0 = time.perf_counter()
        res = run_contextcite_wave2b.run_dataset(
            scorer,
            ds_tag,
            run_forest=False,
            forest_max_seconds=0.0,
            cpu_test=cpu_test,
        )
        sha_after = compute_oproj_sha256(scorer.model)
        assert sha_after == scorer.sha256_before, "CRITICAL: o_proj weights changed!"
        print(f"[ContextCite] {ds_tag} o_proj SHA-256 verified unchanged: {sha_after[:16]}...", flush=True)

        bd = score_all_breakdowns_for_prefix("contextcite_qwen25", ds_tag, gold_path)
        out_sum = SCORES_DIR / f"contextcite_qwen25_{ds_tag}_summary.json"
        out_sum.write_text(
            json.dumps(
                {
                    "stage": "contextcite_qwen25",
                    "dataset": ds_tag,
                    "o_proj_sha256_verified": sha_after,
                    "cpu_selftest": cpu_test,
                    "online_equivalence": scorer.verified_equivalence,
                    "elapsed_seconds": round(time.perf_counter() - t0, 3),
                    "result": res,
                    "breakdowns": bd,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[STAGE contextcite {ds_tag} DONE] saved {out_sum}", flush=True)

    del scorer
    gc.collect()
    torch.cuda.empty_cache()


def run_stage_t2b_modc120(gpu_id: int) -> None:
    """Cache Qwen2.5-7B 5-head call scores on ModuleC-120 and compute Table 2b ablation."""
    lock_gpu(gpu_id, "T2b-ModC120")
    import torch
    t2b_scripts = Path("/data1/songzhengxing_intern_dccv2/mf_ablation_t2b_t3_20261219/scripts")
    if str(t2b_scripts) not in sys.path:
        sys.path.insert(0, str(t2b_scripts))
    import run_table2b_ablation as t2b  # type: ignore

    scorer = t2b.MemoryFlowScorer("qwen25")
    gold_path = DATA_DIR / "module_c_120_gold_v1.json"
    res = t2b.run_dataset_ablation(scorer, "modulec120", gold_path)
    sha_after = compute_oproj_sha256(scorer.model)
    assert sha_after == scorer.sha256_before, "CRITICAL: o_proj weights changed!"
    out_path = t2b.SCORES_DIR / "table2b_modulec120_summary.json"
    out_path.write_text(
        json.dumps({"sha256_verified": sha_after, "modulec120": res}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[STAGE t2b_modc120 DONE] saved {out_path}", flush=True)
    del scorer
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        required=True,
        choices=["dfams", "minicheck", "flashtrace", "contextcite", "t2b_modc120"],
    )
    p.add_argument("--gpu", type=int, default=7)
    args = p.parse_args()

    if args.stage == "dfams":
        run_stage_dfams(args.gpu)
    elif args.stage == "minicheck":
        run_stage_minicheck(args.gpu)
    elif args.stage == "flashtrace":
        run_stage_flashtrace(args.gpu)
    elif args.stage == "contextcite":
        run_stage_contextcite(args.gpu)
    elif args.stage == "t2b_modc120":
        run_stage_t2b_modc120(args.gpu)


if __name__ == "__main__":
    main()
