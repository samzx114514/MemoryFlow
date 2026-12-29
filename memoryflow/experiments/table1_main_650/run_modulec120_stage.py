#!/usr/bin/env python3
"""
Isolated Module C 120 (DCC Complex Rule Compliance: 40 NBA + 40 CLAUSE + 40 FinAuditing
across 5 Agent Frameworks) stage runner.
Strictly reuses the proven 350-target runners under mf_main_350_20261219/scripts/
without modifying or overwriting any genmem100 / dr2_100 / moduleb150 artifacts.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

SCRIPTS_DIR = Path("/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mf_common import (
    DATA_DIR,
    PRED_DIR,
    SCORES_DIR,
    SCORER_PATH,
    check_gpu_idle_or_fail,
    compute_oproj_sha256,
    format_brief_line,
    run_scorer,
)

DS_TAG = "modulec120"
GOLD_PATH = DATA_DIR / "module_c_120_gold_v1.json"

BENCHMARK_NAME_MAP = {
    "dcc_nba_cba": "NBA",
    "dcc_clause_legal": "CLAUSE",
    "dcc_finauditing_xbrl": "FinAuditing",
}

FRAMEWORK_NAME_MAP = {
    "SP2 (sp2_closed_mono)": "SP2",
    "Codex CLI": "Codex CLI",
    "OpenHands SDK": "OpenHands SDK",
    "mini-SWE-agent": "mini-SWE-agent",
    "OpenCode": "OpenCode",
}


def compact_rep(rep: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "counts": rep["counts"],
        "final_metrics": rep["final_metrics"],
        "intermediate_metrics": rep["intermediate_metrics"],
        "unsupported_metrics": rep["unsupported_metrics"],
    }


def score_module_c_breakdowns(gold_path: Path, pred_path: Path) -> Dict[str, Any]:
    import score_module_a  # type: ignore

    gold = score_module_a.load_json(gold_path)
    pred = score_module_a.load_json(pred_path)

    by_bench: Dict[str, List[Dict[str, Any]]] = {}
    by_fw: Dict[str, List[Dict[str, Any]]] = {}
    for traj in gold.get("trajectories", []):
        raw_dom = traj.get("source_domain", "unknown")
        bname = BENCHMARK_NAME_MAP.get(raw_dom, raw_dom)
        by_bench.setdefault(bname, []).append(traj)

        raw_fw = (traj.get("execution_env") or {}).get("framework", "unknown")
        fname = FRAMEWORK_NAME_MAP.get(raw_fw, raw_fw)
        by_fw.setdefault(fname, []).append(traj)

    out: Dict[str, Any] = {"by_benchmark": {}, "by_framework": {}}
    for bname in ("NBA", "CLAUSE", "FinAuditing"):
        trajs = by_bench.get(bname, [])
        if trajs:
            rep = score_module_a.evaluate({"trajectories": trajs}, pred)
            out["by_benchmark"][bname] = compact_rep(rep)
    for fname in ("SP2", "Codex CLI", "OpenHands SDK", "mini-SWE-agent", "OpenCode"):
        trajs = by_fw.get(fname, [])
        if trajs:
            rep = score_module_a.evaluate({"trajectories": trajs}, pred)
            out["by_framework"][fname] = compact_rep(rep)
    return out


def score_all_breakdowns_for_prefix(prefix: str) -> Dict[str, Any]:
    pattern = f"{prefix}_{DS_TAG}_*.json"
    out: Dict[str, Any] = {}
    for pred_path in sorted(PRED_DIR.glob(pattern)):
        stem = pred_path.stem
        variant = stem[len(f"{prefix}_{DS_TAG}_"):]
        bd = score_module_c_breakdowns(GOLD_PATH, pred_path)
        bd_path = SCORES_DIR / f"{prefix}_{DS_TAG}_{variant}_breakdowns.json"
        bd_path.write_text(json.dumps(bd, ensure_ascii=False, indent=2), encoding="utf-8")
        out[variant] = bd
        # Print concise benchmark + framework F1 summary
        b_str = " | ".join(
            f"{k}:{v['final_metrics']['overall_supported']['macro_f1']*100:.2f}%"
            for k, v in bd["by_benchmark"].items()
        )
        f_str = " | ".join(
            f"{k}:{v['final_metrics']['overall_supported']['macro_f1']*100:.2f}%"
            for k, v in bd["by_framework"].items()
        )
        print(f"  [BD {prefix}/{variant}] Bench[{b_str}] || FW[{f_str}]", flush=True)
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


def run_stage_bm25() -> None:
    import run_bm25_wave1  # type: ignore

    t0 = time.perf_counter()
    res = run_bm25_wave1.run_dataset(DS_TAG, GOLD_PATH)
    bd = score_all_breakdowns_for_prefix("bm25")
    out_sum = SCORES_DIR / f"bm25_{DS_TAG}_summary.json"
    out_sum.write_text(
        json.dumps(
            {
                "stage": "bm25",
                "dataset": DS_TAG,
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "result": res,
                "breakdowns": bd,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[STAGE bm25 DONE] saved {out_sum}", flush=True)


def run_stage_mf(backbone: str, gpu_id: int) -> None:
    lock_gpu(gpu_id, f"MemoryFlow-{backbone}")
    import torch
    import run_memoryflow_wave1  # type: ignore

    t0 = time.perf_counter()
    scorer = run_memoryflow_wave1.MemoryFlowScorer(backbone)
    print(
        f"[MemoryFlow-{backbone}] Loaded {scorer.spec['name']} in {scorer.load_seconds:.2f}s | "
        f"sha256={scorer.sha256_before[:16]}...",
        flush=True,
    )
    res, _ = run_memoryflow_wave1.run_one_dataset(
        scorer, DS_TAG, GOLD_PATH, strip_target_tags=False, reuse_intermediate_cache=None
    )
    sha_after = compute_oproj_sha256(scorer.model)
    assert sha_after == scorer.sha256_before, "CRITICAL: o_proj weights changed!"
    print(f"[MemoryFlow-{backbone}] o_proj SHA-256 verified unchanged: {sha_after[:16]}...", flush=True)

    prefix = f"mf_{backbone}"
    bd = score_all_breakdowns_for_prefix(prefix)
    out_sum = SCORES_DIR / f"{prefix}_{DS_TAG}_summary.json"
    out_sum.write_text(
        json.dumps(
            {
                "stage": prefix,
                "dataset": DS_TAG,
                "sha256_verified": sha_after,
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "result": res,
                "breakdowns": bd,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[STAGE {prefix} DONE] saved {out_sum}", flush=True)


def run_stage_at2(gpu_id: int) -> None:
    lock_gpu(gpu_id, "AT2")
    import torch
    import run_at2_wave1  # type: ignore

    t0 = time.perf_counter()
    scorer = run_at2_wave1.AT2Wave1Scorer()
    print(
        f"[AT2] Loaded Qwen2.5-7B + score_estimator.pt in {scorer.load_seconds:.2f}s | "
        f"sha256={scorer.sha256_before[:16]}...",
        flush=True,
    )
    res = run_at2_wave1.run_one_dataset(scorer, DS_TAG, GOLD_PATH)
    sha_after = compute_oproj_sha256(scorer.model)
    assert sha_after == scorer.sha256_before, "CRITICAL: o_proj weights changed!"
    print(f"[AT2] o_proj SHA-256 verified unchanged: {sha_after[:16]}...", flush=True)

    bd = score_all_breakdowns_for_prefix("at2_qwen25")
    out_sum = SCORES_DIR / f"at2_qwen25_{DS_TAG}_summary.json"
    out_sum.write_text(
        json.dumps(
            {
                "stage": "at2_qwen25",
                "dataset": DS_TAG,
                "sha256_verified": sha_after,
                "verified_max_abs_diff": scorer.verified_equivalence,
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "result": res,
                "breakdowns": bd,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[STAGE at2 DONE] saved {out_sum}", flush=True)


def run_stage_dfams(gpu_id: int) -> None:
    lock_gpu(gpu_id, "TrueDFAMS")
    import torch
    import run_dfams_wave2a  # type: ignore

    t0 = time.perf_counter()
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

    res = run_dfams_wave2a.run_one_dataset(scorer, DS_TAG, GOLD_PATH)
    up_after = run_dfams_wave2a.compute_upproj_sha256(scorer.model)
    op_after = compute_oproj_sha256(scorer.model)
    assert up_after == scorer.upproj_sha_before, "CRITICAL: up_proj weights changed!"
    assert op_after == scorer.oproj_sha_before, "CRITICAL: o_proj weights changed!"
    print(
        f"[DFAMS] SHA-256 verified unchanged: up_proj={up_after[:16]}... o_proj={op_after[:16]}...",
        flush=True,
    )

    bd = score_all_breakdowns_for_prefix("dfams_true_qwen25")
    out_sum = SCORES_DIR / f"dfams_true_qwen25_{DS_TAG}_summary.json"
    out_sum.write_text(
        json.dumps(
            {
                "stage": "dfams_true_qwen25",
                "dataset": DS_TAG,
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
    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[STAGE dfams DONE] saved {out_sum}", flush=True)


def run_stage_minicheck(gpu_id: int) -> None:
    lock_gpu(gpu_id, "MiniCheck-7B")
    import run_minicheck_wave2a  # type: ignore

    t0 = time.perf_counter()
    scorer = run_minicheck_wave2a.MiniCheckWave2AScorer(
        run_minicheck_wave2a.DEFAULT_MODEL_PATH, backend="auto"
    )
    print(
        f"[MiniCheck] Loaded Bespoke-MiniCheck-7B (backend={scorer.backend_used}) in "
        f"{scorer.load_seconds:.2f}s | yes_ids={sorted(scorer.yes_ids)}",
        flush=True,
    )
    res = run_minicheck_wave2a.run_one_dataset(
        scorer, DS_TAG, GOLD_PATH, threshold=0.5, run_forest=True
    )
    bd = score_all_breakdowns_for_prefix("minicheck7b")
    out_sum = SCORES_DIR / f"minicheck7b_{DS_TAG}_summary.json"
    out_sum.write_text(
        json.dumps(
            {
                "stage": "minicheck7b",
                "dataset": DS_TAG,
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
    del scorer
    gc.collect()
    print(f"[STAGE minicheck DONE] saved {out_sum}", flush=True)


def run_stage_gate() -> None:
    t0 = time.perf_counter()
    thresh = 0.5
    diag_path = SCORES_DIR / f"minicheck7b_{DS_TAG}_diagnostics.json"
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    fd_scores = {str(row["target_id"]): float(row["p_fulldoc"]) for row in diag["diagnostics"]}
    print(f"[Gate] Loaded {len(fd_scores)} FullDoc scores for {DS_TAG}", flush=True)

    summary: Dict[str, Any] = {"stage": "gate", "dataset": DS_TAG, "threshold": thresh, "models": {}}
    for mf_key in ("mf_qwen25", "mf_qwen3"):
        summary["models"][mf_key] = {}
        for variant in ("forest_nat", "flat_top5", "flat_top10"):
            src_pred_path = PRED_DIR / f"{mf_key}_{DS_TAG}_{variant}.json"
            src_obj = json.loads(src_pred_path.read_text(encoding="utf-8"))
            gated_preds: List[Dict[str, Any]] = []
            n_abstained = 0
            for p in src_obj["predictions"]:
                tid = str(p["target_id"])
                p_fd = fd_scores[tid]
                sup = p_fd >= thresh
                if not sup:
                    n_abstained += 1
                hops = p.get("intermediate_predicted_hops")
                gated_preds.append({
                    "target_id": tid,
                    "is_supported": sup,
                    "final_predicted_sources": p["final_predicted_sources"] if sup else [],
                    "intermediate_predicted_hops": (hops if sup else ([] if hops is not None else None)),
                })

            out_pred = PRED_DIR / f"{mf_key}_mcgate_{DS_TAG}_{variant}.json"
            out_eval = SCORES_DIR / f"{mf_key}_mcgate_{DS_TAG}_{variant}_eval.json"
            out_meta = dict(
                src_obj.get("meta", {}),
                decoupled_gate="Bespoke-MiniCheck-7B FullDoc Gate",
                gate_threshold=thresh,
                n_abstained=n_abstained,
                variant=f"{variant}_mcgate",
            )
            out_pred.write_text(
                json.dumps({"meta": out_meta, "predictions": gated_preds}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            rep = run_scorer(GOLD_PATH, out_pred, out_eval)
            print(format_brief_line(f"{mf_key}+MCGate {DS_TAG} {variant}", rep), flush=True)
            bd = score_module_c_breakdowns(GOLD_PATH, out_pred)
            (SCORES_DIR / f"{mf_key}_mcgate_{DS_TAG}_{variant}_breakdowns.json").write_text(
                json.dumps(bd, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            summary["models"][mf_key][variant] = {
                "main": compact_rep(rep),
                "n_abstained": n_abstained,
                "breakdowns": bd,
            }

    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    out_sum = SCORES_DIR / f"mf_mcgate_{DS_TAG}_summary.json"
    out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[STAGE gate DONE] saved {out_sum} in {summary['elapsed_seconds']:.2f}s", flush=True)


def run_stage_flashtrace(gpu_id: int) -> None:
    lock_gpu(gpu_id, "FlashTrace")
    import torch
    import run_flashtrace_wave2a  # type: ignore

    t0 = time.perf_counter()
    scorer = run_flashtrace_wave2a.FlashTraceWave2AScorer(run_flashtrace_wave2a.MODEL_PATH)
    print(
        f"[FlashTrace] Loaded Qwen2.5-7B in {scorer.load_seconds:.2f}s | "
        f"sha256={scorer.sha256_before[:16]}...",
        flush=True,
    )
    res = run_flashtrace_wave2a.run_one_dataset(scorer, DS_TAG, GOLD_PATH, verify_once=True)
    sha_after = compute_oproj_sha256(scorer.model)
    assert sha_after == scorer.sha256_before, "CRITICAL: o_proj weights changed!"
    print(f"[FlashTrace] o_proj SHA-256 verified unchanged: {sha_after[:16]}...", flush=True)

    bd = score_all_breakdowns_for_prefix("flashtrace_qwen25")
    out_sum = SCORES_DIR / f"flashtrace_qwen25_{DS_TAG}_summary.json"
    out_sum.write_text(
        json.dumps(
            {
                "stage": "flashtrace_qwen25",
                "dataset": DS_TAG,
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
    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[STAGE flashtrace DONE] saved {out_sum}", flush=True)


def run_stage_contextcite(gpu_id: int) -> None:
    lock_gpu(gpu_id, "ContextCite")
    import torch
    import run_contextcite_wave2b  # type: ignore

    t0 = time.perf_counter()
    cpu_test = run_contextcite_wave2b.run_cpu_selftest()
    print(f"[ContextCite CPU SelfTest] {json.dumps(cpu_test)}", flush=True)

    run_contextcite_wave2b.DATASET_SPECS[DS_TAG] = {
        "gold": GOLD_PATH,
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
    # Option A: STRICTLY NATIVE FLAT ONLY (run_forest=False)
    res = run_contextcite_wave2b.run_dataset(
        scorer,
        DS_TAG,
        run_forest=False,
        forest_max_seconds=0.0,
        cpu_test=cpu_test,
    )
    sha_after = compute_oproj_sha256(scorer.model)
    assert sha_after == scorer.sha256_before, "CRITICAL: o_proj weights changed!"
    print(f"[ContextCite] o_proj SHA-256 verified unchanged: {sha_after[:16]}...", flush=True)

    bd = score_all_breakdowns_for_prefix("contextcite_qwen25")
    out_sum = SCORES_DIR / f"contextcite_qwen25_{DS_TAG}_summary.json"
    out_sum.write_text(
        json.dumps(
            {
                "stage": "contextcite_qwen25",
                "dataset": DS_TAG,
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
    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[STAGE contextcite DONE] saved {out_sum}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        required=True,
        choices=[
            "bm25",
            "mf_qwen25",
            "mf_qwen3",
            "at2",
            "dfams",
            "minicheck",
            "gate",
            "flashtrace",
            "contextcite",
        ],
    )
    p.add_argument("--gpu", type=int, default=7)
    args = p.parse_args()

    if args.stage == "bm25":
        run_stage_bm25()
    elif args.stage == "mf_qwen25":
        run_stage_mf("qwen25", args.gpu)
    elif args.stage == "mf_qwen3":
        run_stage_mf("qwen3", args.gpu)
    elif args.stage == "at2":
        run_stage_at2(args.gpu)
    elif args.stage == "dfams":
        run_stage_dfams(args.gpu)
    elif args.stage == "minicheck":
        run_stage_minicheck(args.gpu)
    elif args.stage == "gate":
        run_stage_gate()
    elif args.stage == "flashtrace":
        run_stage_flashtrace(args.gpu)
    elif args.stage == "contextcite":
        run_stage_contextcite(args.gpu)


if __name__ == "__main__":
    main()
