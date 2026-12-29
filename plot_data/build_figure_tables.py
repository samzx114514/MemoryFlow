#!/usr/bin/env python3
"""Generate verified flat CSV tables in plot_data/figure_tables/ from results/*.json.

Every number is read directly from the authoritative JSON scoreboards in results/
so figures stay 100% consistent with paper tables.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
OUT_DIR = REPO_ROOT / "plot_data" / "figure_tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_json(name: str) -> Any:
    with (RESULTS_DIR / name).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(filename: str, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    out_path = OUT_DIR / filename
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return out_path


def r2(val: float | None) -> str:
    if val is None:
        return ""
    return f"{float(val):.2f}"


def build_fig_pareto_650() -> None:
    m650 = load_json("full_6paradigm_650_master_scoreboard.json")
    pb = load_json("panelb_flashtrace_q3_650_scoreboard.json")
    t4a = load_json("table4a_qwen_650_master.json")
    xf = load_json("cross_family_650_scoreboard.json")

    rows: list[dict[str, Any]] = []

    # Key Table 1 methods (Panel A Qwen2.5-7B + CPU/MiniCheck + Qwen3-8B)
    selected_m650 = {
        ("BM25 (CPU)", "flat_top5"),
        ("BM25 + M2 Forest (CPU)", "forest_nat"),
        ("Bespoke-MiniCheck-7B (EMNLP'24)", "flat_top5"),
        ("Bespoke-MiniCheck-7B + M2 Forest", "forest_nat"),
        ("True DFAMS (ACL'26, Qwen2.5-7B)", "flat_top5"),
        ("True DFAMS + M2 Forest (Qwen2.5-7B)", "forest_nat"),
        ("ContextCite (NeurIPS'24, Qwen2.5-7B)", "flat_top5"),
        ("FlashTrace (ICML'26 Oral, Qwen2.5-7B)", "flat_top5"),
        ("FlashTrace Native (ICML'26 Oral)", "recursive_top5"),
        ("FlashTrace + M2 Forest (Qwen2.5-7B)", "forest_nat"),
        ("AT2 (ICML'25, Qwen2.5-7B)", "flat_top5"),
        ("AT2 + M2 Forest (Qwen2.5-7B)", "forest_nat"),
        ("MemoryFlow (Ours, Qwen2.5-7B)", "flat_top5"),
        ("MemoryFlow (Ours, Qwen2.5-7B)", "forest_nat"),
        ("MemoryFlow (Ours, Qwen3-8B)", "flat_top5"),
        ("MemoryFlow (Ours, Qwen3-8B)", "forest_nat"),
    }

    for r in m650["rows"]:
        key = (r["method"], r["variant"])
        if key not in selected_m650:
            continue
        mb = r["macro6_blind"]
        t_s = float(r["runtime_650_s"])
        backbone = "CPU"
        if "Qwen3-8B" in r["method"]:
            backbone = "Qwen3-8B"
        elif "Qwen2.5-7B" in r["method"] or "FlashTrace Native" in r["method"]:
            backbone = "Qwen2.5-7B"
        elif "MiniCheck" in r["method"]:
            backbone = "Bespoke-MiniCheck-7B"
        rows.append(
            {
                "group": "Table1_Main",
                "paradigm": r["paradigm"],
                "method": r["method"],
                "variant": r["variant"],
                "backbone": backbone,
                "macro6_f1": r2(mb["f1"]),
                "macro6_precision": r2(mb["p"]),
                "macro6_recall": r2(mb["r"]),
                "macro6_c10": r2(mb["c10"]),
                "hop_f1": r2(mb["hop_f1"]),
                "path_comp": r2(mb["path_c"]),
                "runtime_650_s": r2(t_s),
                "runtime_650_min": r2(t_s / 60.0),
                "peak_vram_gib": r2(r["peak_vram_650_gib"]),
            }
        )

    # Panel B FlashTrace Qwen3-8B (fractions -> percentages)
    pb_rt = float(pb["runtime_650_s"])
    pb_vram = float(pb["peak_vram_650_gib"])
    for vkey, label in [
        ("flat_top5", "FlashTrace (ICML'26 Oral, Qwen3-8B)"),
        ("recursive_top5", "FlashTrace Native (ICML'26 Oral, Qwen3-8B)"),
        ("forest_nat", "FlashTrace + M2 Forest (Qwen3-8B)"),
    ]:
        mb = pb["variants"][vkey]["macro6_blind"]
        rows.append(
            {
                "group": "PanelB_Qwen3",
                "paradigm": "5. Training-Free IFR",
                "method": label,
                "variant": vkey,
                "backbone": "Qwen3-8B",
                "macro6_f1": r2(mb["macro_f1"] * 100.0),
                "macro6_precision": r2(mb["macro_precision"] * 100.0),
                "macro6_recall": r2(mb["macro_recall"] * 100.0),
                "macro6_c10": r2(mb["complete_at_10"] * 100.0),
                "hop_f1": r2(mb["hop_f1"] * 100.0),
                "path_comp": r2(mb["path_completeness"] * 100.0),
                "runtime_650_s": r2(pb_rt),
                "runtime_650_min": r2(pb_rt / 60.0),
                "peak_vram_gib": r2(pb_vram),
            }
        )

    # Table 4a Qwen scale models (forest_nat)
    for mkey in ["qwen25_1.5b", "qwen3_4b", "qwen3_14b"]:
        m = t4a["models_new_300_merged_650"][mkey]
        fn = m["macro_6ds"]["forest_nat"]
        t_s = float(m["runtime_650_sec"])
        dname = m["display_name"].removeprefix("MemoryFlow-")
        rows.append(
            {
                "group": "Table4a_QwenScale",
                "paradigm": "6b. MemoryFlow (Ours)",
                "method": f"MemoryFlow ({dname})",
                "variant": "forest_nat",
                "backbone": dname,
                "macro6_f1": r2(fn["f1"]),
                "macro6_precision": r2(fn["precision"]),
                "macro6_recall": r2(fn["recall"]),
                "macro6_c10": r2(fn["c10"]),
                "hop_f1": r2(fn["hop_f1"]),
                "path_comp": r2(fn["path_comp"]),
                "runtime_650_s": r2(t_s),
                "runtime_650_min": r2(t_s / 60.0),
                "peak_vram_gib": r2(m["peak_vram_650_gib"]),
            }
        )

    # Table 4a Cross-Family models (forest_nat)
    for mkey in ["llama31_8b", "mistral_nemo_12b", "gemma3_12b_global", "gemma3_12b"]:
        m = xf["models"][mkey]
        p2 = m["phase2"]
        fn = p2["macro_summary"]["forest_nat"]["macro_6ds_blind"]
        t_s = float(p2["total_runtime_seconds"])
        dname = m["display_name"].removeprefix("MemoryFlow-")
        if mkey == "gemma3_12b":
            dname = f"{dname} (Unfiltered)"
        rows.append(
            {
                "group": "Table4a_CrossFamily",
                "paradigm": "6b. MemoryFlow (Ours)",
                "method": f"MemoryFlow ({dname})",
                "variant": "forest_nat",
                "backbone": dname,
                "macro6_f1": r2(fn["f1"]),
                "macro6_precision": r2(fn["p"]),
                "macro6_recall": r2(fn["r"]),
                "macro6_c10": r2(fn["c10"]),
                "hop_f1": r2(fn["hop_f1"]),
                "path_comp": r2(fn["path_c"]),
                "runtime_650_s": r2(t_s),
                "runtime_650_min": r2(t_s / 60.0),
                "peak_vram_gib": r2(p2["peak_vram_gib"]),
            }
        )

    fieldnames = [
        "group",
        "paradigm",
        "method",
        "variant",
        "backbone",
        "macro6_f1",
        "macro6_precision",
        "macro6_recall",
        "macro6_c10",
        "hop_f1",
        "path_comp",
        "runtime_650_s",
        "runtime_650_min",
        "peak_vram_gib",
    ]
    write_csv("fig_pareto_650.csv", fieldnames, rows)
    print(f"Wrote fig_pareto_650.csv ({len(rows)} rows)")


def build_fig_efficiency_table3() -> None:
    t3 = load_json("table3_results.json")
    w3a = t3["workload_3a"]
    base_gpu = float(w3a["config1_baseline_full28_784h"]["gpu_compute_s"])
    base_wait = float(w3a["config1_baseline_full28_784h"]["post_delivery_wait_s"])

    specs = [
        ("config1_baseline_full28_784h", "C1: Full-Layer (28L, 784H)"),
        ("config2_sparse5_l22_noreuse", "C2: + Sparse Top-5 Heads (L<=22)"),
        ("config3_prefill_reuse", "C3: + Intra-Call Prefill Reuse"),
        ("config4_workload_batching", "C4: + Workload Call Batching"),
        ("config5_async_pipeline", "C5: + Async Inter-Call Pipeline"),
    ]
    rows: list[dict[str, Any]] = []
    for cid, label in specs:
        c = w3a[cid]
        if cid == "config5_async_pipeline":
            gpu_s = float(c["total_gpu_compute_online_s"])
            wall_s = float(c["post_delivery_wait_s"])
            wait_s = float(c["post_delivery_wait_s"])
            prefills = int(c["prefills_post_delivery"])
            tokens = int(w3a["config3_prefill_reuse"]["total_tokens"])
        else:
            gpu_s = float(c["gpu_compute_s"])
            wall_s = float(c["wall_clock_s"])
            wait_s = float(c["post_delivery_wait_s"])
            prefills = int(c["prefills"])
            tokens = int(c["total_tokens"])
        rows.append(
            {
                "config_id": cid,
                "config_label": label,
                "prefills": prefills,
                "total_tokens": tokens,
                "gpu_compute_s": r2(gpu_s),
                "wall_clock_s": r2(wall_s),
                "post_delivery_wait_s": r2(wait_s),
                "gpu_speedup_vs_c1": r2(base_gpu / gpu_s),
                "wait_speedup_vs_c1": r2(base_wait / wait_s),
                "workload_blind_macro_f1": r2(c["scores"]["workload_blind_macro_f1"]),
                "workload_full_macro_f1": r2(c["scores"]["workload_macro_f1"]),
                "peak_vram_gib": r2(c["peak_vram_gib"]),
            }
        )

    fieldnames = list(rows[0].keys())
    write_csv("fig_efficiency_table3.csv", fieldnames, rows)
    print(f"Wrote fig_efficiency_table3.csv ({len(rows)} rows)")


def build_fig_amortization_dr2() -> None:
    t3 = load_json("table3_results.json")
    rows: list[dict[str, Any]] = []
    for item in t3["workload_3b"]["rows"]:
        rows.append(
            {
                "M_claims_per_report": item["M_claims_per_report"],
                "total_claims": item["total_claims"],
                "full28_784h_s": r2(item["full28_784h_no_reuse_s"]),
                "full28_784h_ms_per_claim": r2(item["full28_784h_ms_per_claim"]),
                "full28_784h_prefills": item["full28_784h_prefills"],
                "sparse_nr_s": r2(item["sparse5_l22_no_reuse_s"]),
                "sparse_nr_ms_per_claim": r2(item["sparse5_l22_no_reuse_ms_per_claim"]),
                "sparse_nr_prefills": item["sparse5_l22_no_reuse_prefills"],
                "mf_reuse_s": r2(item["mf_reuse_s"]),
                "mf_reuse_ms_per_claim": r2(item["mf_reuse_ms_per_claim"]),
                "mf_reuse_prefills": item["mf_reuse_prefills"],
                "speedup_reuse_vs_sparse_nr": r2(item["speedup_reuse_vs_sparse_noreuse"]),
                "speedup_mf_vs_full784": r2(item["speedup_mf_vs_full784_noreuse"]),
                "vram_full784_gib": r2(item["vram_full784_gib"]),
                "vram_sparse_nr_gib": r2(item["vram_sparse_nr_gib"]),
                "vram_mf_reuse_gib": r2(item["vram_mf_reuse_gib"]),
            }
        )
    write_csv("fig_amortization_dr2.csv", list(rows[0].keys()), rows)
    print(f"Wrote fig_amortization_dr2.csv ({len(rows)} rows)")


def build_fig_k_sweep_650() -> None:
    t2a = load_json("table2a_and_ksweep_650_master.json")
    s6 = t2a["summary_6ds"]
    rows: list[dict[str, Any]] = []
    for k in [1, 2, 3, 5, 8, 12, 16]:
        fn = s6[f"ksweep_k{k}"]["macro_6ds"]["forest_nat"]
        rows.append(
            {
                "K": k,
                "macro6_f1": r2(fn["f1"]),
                "macro6_precision": r2(fn["precision"]),
                "macro6_recall": r2(fn["recall"]),
                "c5": r2(fn["c5"]),
                "c10": r2(fn["c10"]),
                "c10_1s": r2(fn["c10_1s"]),
                "c10_2s": r2(fn["c10_2s"]),
                "c10_3ps": r2(fn["c10_3ps"]),
                "hop_f1": r2(fn["hop_f1"]),
                "path_comp": r2(fn["path_comp"]),
                "avg_pred": r2(fn["avg_pred"]),
            }
        )
    write_csv("fig_k_sweep_650.csv", list(rows[0].keys()), rows)
    print(f"Wrote fig_k_sweep_650.csv ({len(rows)} rows)")


def build_fig_gemma3_ablation() -> None:
    xf = load_json("cross_family_650_scoreboard.json")
    unfilt = xf["models"]["gemma3_12b"]["phase2"]["macro_summary"]["forest_nat"]
    glob = xf["models"]["gemma3_12b_global"]["phase2"]["macro_summary"]["forest_nat"]

    subset_specs = [
        ("genmem_blind", "Multi-Hop QA (Blind-49)"),
        ("dr2_100", "DeepResearch-2 (100)"),
        ("widesearch80", "WideSearch (80)"),
        ("moduleb150", "Code/Tool-Use (150)"),
        ("modulec120", "Agentic RAG (120)"),
        ("moduled100", "Compaction/State (100)"),
        ("macro_6ds_blind", "6-Dataset Macro"),
    ]
    rows: list[dict[str, Any]] = []
    for key, label in subset_specs:
        u = unfilt[key]
        g = glob[key]
        rows.append(
            {
                "subset_key": key,
                "subset_label": label,
                "unfiltered_f1": r2(u["f1"]),
                "global_only_f1": r2(g["f1"]),
                "delta_f1": r2(float(g["f1"]) - float(u["f1"])),
                "unfiltered_precision": r2(u["p"]),
                "global_only_precision": r2(g["p"]),
                "unfiltered_recall": r2(u["r"]),
                "global_only_recall": r2(g["r"]),
                "unfiltered_c10": r2(u["c10"]),
                "global_only_c10": r2(g["c10"]),
                "unfiltered_hop_f1": r2(u["hop_f1"]),
                "global_only_hop_f1": r2(g["hop_f1"]),
                "unfiltered_path_comp": r2(u["path_c"]),
                "global_only_path_comp": r2(g["path_c"]),
            }
        )
    write_csv("fig_gemma3_ablation.csv", list(rows[0].keys()), rows)
    print(f"Wrote fig_gemma3_ablation.csv ({len(rows)} rows)")


def build_fig_cross_model_replay() -> None:
    cmr = load_json("cross_model_replay_matrix_650.json")
    d1 = cmr["deliverable_1_cross_model_replay_matrix"]

    tracers = [
        "Qwen2.5-1.5B",
        "Qwen2.5-7B",
        "Qwen3-4B",
        "Qwen3-8B",
        "Qwen3-14B",
        "Llama-3.1-8B",
        "Gemma-3-12B (Global)",
        "Mistral-Nemo-12B",
        "AT2 + M2 (Q2.5-7B)",
        "FlashTrace + M2 (Q2.5-7B)",
        "FlashTrace + M2 (Q3-8B)",
    ]

    rows: list[dict[str, Any]] = []
    for section, cohort_type in [
        ("primary_cohorts_forest_nat", "primary"),
        ("rollup_cohorts_forest_nat", "rollup"),
    ]:
        for cohort_name, cdata in d1[section].items():
            row: dict[str, Any] = {
                "cohort_type": cohort_type,
                "generator_cohort": cohort_name,
                "n_trajs": cdata["n_trajs"],
                "n_targets": cdata["n_targets"],
                "n_supported": cdata["n_sup"],
            }
            for tr in tracers:
                col = tr.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus")
                row[f"{col}_f1"] = r2(cdata["tracers"][tr]["f1"])
            rows.append(row)

    write_csv("fig_cross_model_replay.csv", list(rows[0].keys()), rows)
    print(f"Wrote fig_cross_model_replay.csv ({len(rows)} rows)")


def main() -> None:
    build_fig_pareto_650()
    build_fig_efficiency_table3()
    build_fig_amortization_dr2()
    build_fig_k_sweep_650()
    build_fig_gemma3_ablation()
    build_fig_cross_model_replay()


if __name__ == "__main__":
    main()
