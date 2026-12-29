#!/usr/bin/env python3
"""
Isolated Final-180 (WideSearch-80 + ModuleD-100) stage runner on Server 244 (GPU 1).
100% protocol parity with 243's run_modulec120_stage.py and 470-target suite.
Strictly zero weight updates; verifies SHA-256 before/after and GPU-idle pre-flight.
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

BASE_DIR = Path("/data/pkuiti/songzhengxing_intern/mf_final_180_20261221")
SCRIPTS_DIR = BASE_DIR / "scripts"
CACHE_DIR = BASE_DIR / "cache"
FM_SITE_PKGS = Path("/data/pkuiti/songzhengxing_intern/mf_baselines_20261212/flashtrace_minicheck/site_packages")
CC_SITE_PKGS = Path("/data/pkuiti/songzhengxing_intern/mf_baselines_20261212/contextcite/site_packages")

for p in (str(SCRIPTS_DIR), str(FM_SITE_PKGS), str(CC_SITE_PKGS)):
    if p not in sys.path:
        sys.path.insert(0, p)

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


def run_stage_bm25() -> None:
    import run_bm25_wave1  # type: ignore

    for ds_tag, gold_path in DATASETS:
        t0 = time.perf_counter()
        res = run_bm25_wave1.run_dataset(ds_tag, gold_path)
        bd = score_all_breakdowns_for_prefix("bm25", ds_tag, gold_path)
        out_sum = SCORES_DIR / f"bm25_{ds_tag}_summary.json"
        out_sum.write_text(
            json.dumps(
                {
                    "stage": "bm25",
                    "dataset": ds_tag,
                    "elapsed_seconds": round(time.perf_counter() - t0, 3),
                    "result": res,
                    "breakdowns": bd,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[STAGE bm25 {ds_tag} DONE] saved {out_sum}", flush=True)


def run_stage_mf(backbone: str, gpu_id: int) -> None:
    lock_gpu(gpu_id, f"MemoryFlow-{backbone}")
    import torch
    import run_memoryflow_wave1  # type: ignore

    scorer = run_memoryflow_wave1.MemoryFlowScorer(backbone)
    print(
        f"[MemoryFlow-{backbone}] Loaded {scorer.spec['name']} in {scorer.load_seconds:.2f}s | "
        f"sha256={scorer.sha256_before[:16]}...",
        flush=True,
    )
    prefix = f"mf_{backbone}"
    for ds_tag, gold_path in DATASETS:
        t0 = time.perf_counter()
        res, _ = run_memoryflow_wave1.run_one_dataset(
            scorer, ds_tag, gold_path, strip_target_tags=False, reuse_intermediate_cache=None
        )
        # Save lightweight 5-head per-call score cache for Table 2b Decoupled Forest ablation (Qwen2.5)
        if backbone == "qwen25":
            cache_path = CACHE_DIR / f"qwen25_5head_cache_{ds_tag}.pkl.gz"
            with gzip.open(cache_path, "wb") as f:
                pickle.dump(dict(scorer.call_cache), f, protocol=pickle.HIGHEST_PROTOCOL)
            print(
                f"[MemoryFlow-qwen25] Saved Table 2b cache: {cache_path} "
                f"({len(scorer.call_cache)} calls, {cache_path.stat().st_size / 1024:.1f} KiB)",
                flush=True,
            )

        sha_after = compute_oproj_sha256(scorer.model)
        assert sha_after == scorer.sha256_before, "CRITICAL: o_proj weights changed!"
        print(f"[MemoryFlow-{backbone}] {ds_tag} o_proj SHA-256 verified unchanged: {sha_after[:16]}...", flush=True)

        bd = score_all_breakdowns_for_prefix(prefix, ds_tag, gold_path)
        out_sum = SCORES_DIR / f"{prefix}_{ds_tag}_summary.json"
        out_sum.write_text(
            json.dumps(
                {
                    "stage": prefix,
                    "dataset": ds_tag,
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
        print(f"[STAGE {prefix} {ds_tag} DONE] saved {out_sum}", flush=True)

    del scorer
    gc.collect()
    torch.cuda.empty_cache()


def run_stage_at2(gpu_id: int) -> None:
    lock_gpu(gpu_id, "AT2")
    import torch
    import run_at2_wave1  # type: ignore

    scorer = run_at2_wave1.AT2Wave1Scorer()
    print(
        f"[AT2] Loaded Qwen2.5-7B + score_estimator.pt in {scorer.load_seconds:.2f}s | "
        f"sha256={scorer.sha256_before[:16]}...",
        flush=True,
    )
    for ds_tag, gold_path in DATASETS:
        t0 = time.perf_counter()
        res = run_at2_wave1.run_one_dataset(scorer, ds_tag, gold_path)
        sha_after = compute_oproj_sha256(scorer.model)
        assert sha_after == scorer.sha256_before, "CRITICAL: o_proj weights changed!"
        print(f"[AT2] {ds_tag} o_proj SHA-256 verified unchanged: {sha_after[:16]}...", flush=True)

        bd = score_all_breakdowns_for_prefix("at2_qwen25", ds_tag, gold_path)
        out_sum = SCORES_DIR / f"at2_qwen25_{ds_tag}_summary.json"
        out_sum.write_text(
            json.dumps(
                {
                    "stage": "at2_qwen25",
                    "dataset": ds_tag,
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
        print(f"[STAGE at2 {ds_tag} DONE] saved {out_sum}", flush=True)

    del scorer
    gc.collect()
    torch.cuda.empty_cache()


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
    import torch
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
    torch.cuda.empty_cache()


def run_stage_gate() -> None:
    thresh = 0.5
    for ds_tag, gold_path in DATASETS:
        t0 = time.perf_counter()
        diag_path = SCORES_DIR / f"minicheck7b_{ds_tag}_diagnostics.json"
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        fd_scores = {str(row["target_id"]): float(row["p_fulldoc"]) for row in diag["diagnostics"]}
        print(f"[Gate] Loaded {len(fd_scores)} FullDoc scores for {ds_tag}", flush=True)

        summary: Dict[str, Any] = {"stage": "gate", "dataset": ds_tag, "threshold": thresh, "models": {}}
        for mf_key in ("mf_qwen25", "mf_qwen3"):
            summary["models"][mf_key] = {}
            for variant in ("forest_nat", "flat_top5", "flat_top10"):
                src_pred_path = PRED_DIR / f"{mf_key}_{ds_tag}_{variant}.json"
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

                out_pred = PRED_DIR / f"{mf_key}_mcgate_{ds_tag}_{variant}.json"
                out_eval = SCORES_DIR / f"{mf_key}_mcgate_{ds_tag}_{variant}_eval.json"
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
                rep = run_scorer(gold_path, out_pred, out_eval)
                print(format_brief_line(f"{mf_key}+MCGate {ds_tag} {variant}", rep), flush=True)
                bd = score_moduled_breakdowns(gold_path, out_pred) if ds_tag == "moduled100" else {}
                if bd:
                    (SCORES_DIR / f"{mf_key}_mcgate_{ds_tag}_{variant}_breakdowns.json").write_text(
                        json.dumps(bd, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                summary["models"][mf_key][variant] = {
                    "main": compact_rep(rep),
                    "n_abstained": n_abstained,
                    "breakdowns": bd,
                }

        summary["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
        out_sum = SCORES_DIR / f"mf_mcgate_{ds_tag}_summary.json"
        out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[STAGE gate {ds_tag} DONE] saved {out_sum} in {summary['elapsed_seconds']:.2f}s", flush=True)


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
        # Option A: STRICTLY NATIVE FLAT ONLY (run_forest=False)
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
            "chain_4to7",
        ],
    )
    p.add_argument("--gpu", type=int, default=1)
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
    elif args.stage == "chain_4to7":
        # Lock strictly idle GPU ONCE, then run stages 4->5->6->7 continuously with zero GPU gap!
        gpu_idx = lock_gpu(args.gpu, "Chain-4to7")
        import torch
        # Keep CUDA context pinned while switching models so no external job preempts mid-chain
        _sentinel = torch.zeros(1, device="cuda")
        lg = BASE_DIR / "logs"
        status_f = lg / "pipeline_status.txt"

        def _log_status(msg: str) -> None:
            ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            line = f"[{ts}] {msg}\n"
            print(line, end="", flush=True)
            with status_f.open("a", encoding="utf-8") as f:
                f.write(line)

        def _skip_lock(_gpu_id: int, _label: str) -> int:
            return gpu_idx

        # Bypass repeated idle check inside the already-owned single process
        globals()["lock_gpu"] = _skip_lock

        for name, fn in [
            ("4_dfams", lambda: run_stage_dfams(gpu_idx)),
            ("5_minicheck", lambda: run_stage_minicheck(gpu_idx)),
            ("6_flashtrace", lambda: run_stage_flashtrace(gpu_idx)),
            ("7_contextcite", lambda: run_stage_contextcite(gpu_idx)),
        ]:
            marker = lg / f"stage_{name}.done"
            if marker.exists():
                _log_status(f"=== SKIP {name} (already done) ===")
                continue
            _log_status(f"=== START {name} (GPU {gpu_idx}, pinned chain) ===")
            fn()
            marker.write_text("DONE\n", encoding="utf-8")
            _log_status(f"=== DONE {name} (GPU {gpu_idx}) ===")

        del _sentinel
        gc.collect()
        torch.cuda.empty_cache()

        # Run CPU gate right after
        gate_marker = lg / "stage_5b_gate.done"
        if not gate_marker.exists():
            _log_status("=== START 5b_gate (CPU) ===")
            run_stage_gate()
            gate_marker.write_text("DONE\n", encoding="utf-8")
            _log_status("=== DONE 5b_gate (CPU) ===")
        (lg / "all_gpu1.done").write_text("ALL_DONE\n", encoding="utf-8")
        _log_status("=== ALL CHAIN 4-7 + GATE DONE ===")


if __name__ == "__main__":
    main()
