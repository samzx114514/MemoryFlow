#!/usr/bin/env python3
"""Aggregate all 6 datasets (GenMem-Blind/100, DR2-100, WideSearch-80, ModuleB-150, ModuleC-120, ModuleD-100)
= 650 targets across all 6 paradigms + decoupled gating into the authoritative
`full_6paradigm_650_master_scoreboard.json` and `table2b_650_master_summary.json`.
Strictly read-only on all historical 350/470-target artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCORES_DIR = Path("/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/scores")
T2B_DIR = Path("/data1/songzhengxing_intern_dccv2/mf_ablation_t2b_t3_20261219/scores")


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def extract_metrics(rep: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if rep is None:
        return None
    c = rep["counts"]
    fm = rep["final_metrics"]["overall_supported"]
    fb = rep["final_metrics"]["by_source_bucket"]
    im = rep["intermediate_metrics"]["overall"]
    um = rep["unsupported_metrics"]

    n_sup = int(c.get("supported_targets", 0))
    n_unsup = int(c.get("unsupported_targets", 0))
    n_tot = int(c.get("total_targets", n_sup + n_unsup))
    ur = (um.get("unsupported_rejection_rate") or 0.0) * 100.0
    fa = (um.get("false_abstention_rate_on_supported") or 0.0) * 100.0
    if fm.get("count", 0) == 0 or "macro_f1" not in fm:
        return {
            "n_total": n_tot,
            "n_sup": n_sup,
            "n_unsup": n_unsup,
            "missing": int(c.get("missing_predictions", 0)),
            "p": None,
            "r": None,
            "f1": None,
            "overall_f1": ur if n_unsup > 0 else None,
            "avg_k": None,
            "c5": None,
            "c10": None,
            "b1": None,
            "b2": None,
            "b3": None,
            "hop_f1": None,
            "path_c": None,
            "ur": ur,
            "fa": fa,
            "sup_acc": (um.get("support_classification_acc") or 0.0) * 100.0,
            "sup_bin_f1": (um.get("support_classification_f1") or 0.0) * 100.0,
            "kappa": um.get("cohens_kappa"),
        }
    sup_f1 = fm["macro_f1"] * 100.0
    overall_f1 = (n_sup * sup_f1 + n_unsup * ur) / max(n_tot, 1)

    return {
        "n_total": n_tot,
        "n_sup": n_sup,
        "n_unsup": n_unsup,
        "missing": int(c.get("missing_predictions", 0)),
        "p": fm["macro_precision"] * 100.0,
        "r": fm["macro_recall"] * 100.0,
        "f1": sup_f1,
        "overall_f1": overall_f1,
        "avg_k": fm["avg_pred_sources"],
        "c5": fm["complete_at_k"]["@5"] * 100.0,
        "c10": fm["complete_at_k"]["@10"] * 100.0,
        "b1": fb["1_source"].get("complete_at_k", {}).get("@10", 0.0) * 100.0,
        "b2": fb["2_source"].get("complete_at_k", {}).get("@10", 0.0) * 100.0,
        "b3": fb["3plus_source"].get("complete_at_k", {}).get("@10", 0.0) * 100.0,
        "hop_f1": im["micro_edge_f1"] * 100.0 if im.get("target_count", 0) > 0 else None,
        "path_c": im["path_completeness"] * 100.0 if im.get("target_count", 0) > 0 else None,
        "ur": ur,
        "fa": fa,
        "sup_acc": (um.get("support_classification_acc") or 0.0) * 100.0,
        "sup_bin_f1": (um.get("support_classification_f1") or 0.0) * 100.0,
        "kappa": um.get("cohens_kappa"),
    }


def macro_n(items: List[Optional[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    if any(x is None for x in items):
        return None
    n = float(len(items))
    out: Dict[str, Any] = {}
    for k in ("p", "r", "f1", "avg_k", "c5", "c10", "b1", "b2", "b3", "ur", "fa"):
        out[k] = sum(float(x[k]) for x in items) / n  # type: ignore[index]
    if all(x.get("overall_f1") is not None for x in items):  # type: ignore[union-attr]
        out["overall_f1"] = sum(float(x["overall_f1"]) for x in items) / n  # type: ignore[index]
    if all(x.get("hop_f1") is not None for x in items):  # type: ignore[union-attr]
        out["hop_f1"] = sum(float(x["hop_f1"]) for x in items) / n  # type: ignore[index]
        out["path_c"] = sum(float(x["path_c"]) for x in items) / n  # type: ignore[index]
    else:
        out["hop_f1"] = None
        out["path_c"] = None
    return out


def get_ds_runtime_vram(prefix: str, ds_tag: str) -> Tuple[float, float, Dict[str, Any]]:
    base_prefix = prefix.replace("_mcgate", "")
    d = load_json(SCORES_DIR / f"{base_prefix}_{ds_tag}_summary.json")
    if d is None:
        return 0.0, 0.0, {}
    res = d.get("result") or {}
    meta = res.get("meta") if isinstance(res.get("meta"), dict) else res
    if base_prefix == "contextcite_qwen25":
        rt = float(meta.get("flat_runtime_seconds", meta.get("runtime_seconds", 0.0)))
        vram = float(meta.get("peak_vram_gib", 0.0))
        return rt, vram, meta
    rt = float(meta.get("runtime_seconds", d.get("elapsed_seconds", 0.0)))
    vram = float(meta.get("peak_vram_gib", 0.0))
    return rt, vram, meta


def ensure_overall_f1(m: Optional[Dict[str, Any]], n_sup: int, n_unsup: int) -> Optional[Dict[str, Any]]:
    if m is None:
        return None
    out = dict(m)
    if "overall_f1" not in out:
        n_tot = n_sup + n_unsup
        out["n_total"] = n_tot
        out["n_sup"] = n_sup
        out["n_unsup"] = n_unsup
        out["overall_f1"] = (n_sup * float(out["f1"]) + n_unsup * float(out["ur"])) / max(n_tot, 1)
    return out


def aggregate_table2b() -> Optional[Dict[str, Any]]:
    t2b_350 = load_json(T2B_DIR / "table2b_ablation_summary.json")
    t2b_mc = load_json(T2B_DIR / "table2b_modulec120_summary.json")
    t2b_f180 = load_json(SCORES_DIR / "table2b_final180_summary.json")
    if not t2b_350 or not t2b_f180:
        return None

    rows350 = {r["variant"]: r for r in t2b_350["rows"]}
    variants = list(t2b_f180["datasets"]["widesearch80"]["variants"].keys())

    ds_map_blind: Dict[str, Dict[str, Any]] = {
        "genmem_blind": {v: rows350[v]["genmem_blind"] for v in variants},
        "dr2_100": {v: rows350[v]["dr2_100"] for v in variants},
        "moduleb150": {v: rows350[v]["moduleb150"] for v in variants},
        "widesearch80": t2b_f180["datasets"]["widesearch80"]["variants"],
        "moduled100": t2b_f180["datasets"]["moduled100"]["variants"],
    }
    ds_map_full: Dict[str, Dict[str, Any]] = {
        "genmem100": {v: rows350[v]["genmem100"] for v in variants},
        "dr2_100": {v: rows350[v]["dr2_100"] for v in variants},
        "moduleb150": {v: rows350[v]["moduleb150"] for v in variants},
        "widesearch80": t2b_f180["datasets"]["widesearch80"]["variants"],
        "moduled100": t2b_f180["datasets"]["moduled100"]["variants"],
    }
    has_mc = False
    if t2b_mc and "modulec120" in t2b_mc:
        mc_vars = t2b_mc["modulec120"].get("variants", {})
        if isinstance(mc_vars, dict) and "full_decoupled_forest" in mc_vars:
            ds_map_blind["modulec120"] = mc_vars
            ds_map_full["modulec120"] = mc_vars
            has_mc = True

    order_blind = ["genmem_blind", "dr2_100", "widesearch80", "moduleb150"] + (["modulec120"] if has_mc else []) + ["moduled100"]
    order_full = ["genmem100", "dr2_100", "widesearch80", "moduleb150"] + (["modulec120"] if has_mc else []) + ["moduled100"]

    summary_rows: Dict[str, Any] = {}
    for v in variants:
        per_ds = {k: ds_map_blind[k][v] for k in order_blind}
        per_ds["genmem100"] = ds_map_full["genmem100"][v]
        summary_rows[v] = {
            "per_dataset": per_ds,
            "macro_blind": macro_n([ds_map_blind[k][v] for k in order_blind]),
            "macro_full": macro_n([ds_map_full[k][v] for k in order_full]),
        }

    out = {
        "n_subsets": len(order_blind),
        "has_modulec120": has_mc,
        "subsets_blind": order_blind,
        "subsets_full": order_full,
        "variants": summary_rows,
        "final180_convergence": {
            "widesearch80": t2b_f180["datasets"]["widesearch80"]["convergence"],
            "moduled100": t2b_f180["datasets"]["moduled100"]["convergence"],
        },
        "final180_parity_max_diff": {
            "widesearch80": t2b_f180["datasets"]["widesearch80"]["parity_max_diff"],
            "moduled100": t2b_f180["datasets"]["moduled100"]["parity_max_diff"],
        },
    }
    return out


def main() -> None:
    m470 = load_json(SCORES_DIR / "full_6paradigm_470_master_scoreboard.json")
    assert m470 is not None, "Missing full_6paradigm_470_master_scoreboard.json"

    rows_650: List[Dict[str, Any]] = []
    ws_workloads: Dict[str, Any] = {}
    md_workloads: Dict[str, Any] = {}

    for r470 in m470["rows"]:
        prefix = r470["prefix"]
        variant = r470["variant"]

        ws_eval = load_json(SCORES_DIR / f"{prefix}_widesearch80_{variant}_eval.json")
        md_eval = load_json(SCORES_DIR / f"{prefix}_moduled100_{variant}_eval.json")
        ws = extract_metrics(ws_eval)
        md = extract_metrics(md_eval)

        rt_ws, vram_ws, meta_ws = get_ds_runtime_vram(prefix, "widesearch80")
        rt_md, vram_md, meta_md = get_ds_runtime_vram(prefix, "moduled100")

        if prefix not in ws_workloads and meta_ws:
            ws_workloads[prefix] = {
                k: v for k, v in meta_ws.items()
                if not isinstance(v, (dict, list)) or k in ("frozen_heads", "top_layers")
            }
        if prefix not in md_workloads and meta_md:
            md_workloads[prefix] = {
                k: v for k, v in meta_md.items()
                if not isinstance(v, (dict, list)) or k in ("frozen_heads", "top_layers")
            }

        gb = ensure_overall_f1(r470["genmem_blind"], 45, 4)
        g100 = ensure_overall_f1(r470["genmem100"], 91, 9)
        dr2 = ensure_overall_f1(r470["dr2_100"], 90, 10)
        mb = ensure_overall_f1(r470["moduleb150"], 118, 32)
        mc = ensure_overall_f1(r470["modulec120"], 104, 16)

        if prefix == "contextcite_qwen25" and variant == "forest_nat":
            rt_650 = r470["runtime_470_s"]
            vram_650 = r470["peak_vram_470_gib"]
            macro6_blind = None
            macro6_full = None
        else:
            rt_650 = round(float(r470["runtime_470_s"]) + rt_ws + rt_md, 1)
            vram_650 = round(max(float(r470["peak_vram_470_gib"]), vram_ws, vram_md), 2)
            macro6_blind = macro_n([gb, dr2, ws, mb, mc, md])
            macro6_full = macro_n([g100, dr2, ws, mb, mc, md])

        bd_md_raw = load_json(SCORES_DIR / f"{prefix}_moduled100_{variant}_breakdowns.json")
        bd_md = None
        if bd_md_raw is not None:
            bd_md = {
                "by_domain": {k: extract_metrics(v) for k, v in bd_md_raw.get("by_domain", {}).items()},
                "by_framework": {k: extract_metrics(v) for k, v in bd_md_raw.get("by_framework", {}).items()},
            }

        rows_650.append({
            "paradigm": r470["paradigm"],
            "method": r470["method"],
            "variant": variant,
            "prefix": prefix,
            "has_hop": r470["has_hop"],
            "runtime_470_s": r470["runtime_470_s"],
            "runtime_ws_s": round(rt_ws, 1),
            "runtime_md_s": round(rt_md, 1),
            "runtime_650_s": rt_650,
            "peak_vram_470_gib": r470["peak_vram_470_gib"],
            "peak_vram_ws_gib": round(vram_ws, 2),
            "peak_vram_md_gib": round(vram_md, 2),
            "peak_vram_650_gib": vram_650,
            "genmem_blind": gb,
            "genmem100": g100,
            "dr2_100": dr2,
            "widesearch80": ws,
            "moduleb150": mb,
            "modulec120": mc,
            "moduled100": md,
            "macro4_blind": r470["macro4_blind"],
            "macro6_blind": macro6_blind,
            "macro6_full": macro6_full,
            "modulec_breakdowns": r470.get("modulec_breakdowns"),
            "moduled_breakdowns": bd_md,
        })

    cc_meta = dict(m470.get("contextcite_meta", {}))
    cc_diag = dict(m470.get("contextcite_diagnostics", {}))
    for ds_tag in ("widesearch80", "moduled100"):
        s = load_json(SCORES_DIR / f"contextcite_qwen25_{ds_tag}_summary.json")
        if s is not None:
            cc_meta[ds_tag] = (s.get("result") or {}).get("meta")
            cc_diag[ds_tag] = (s.get("result") or {}).get("diagnostics_summary")

    t2b_650 = aggregate_table2b()

    master_650 = {
        "benchmark_total_targets": 650,
        "subsets": ["genmem_blind (49/100)", "dr2_100 (100)", "widesearch80 (80)", "moduleb150 (150)", "modulec120 (120)", "moduled100 (100)"],
        "rows": rows_650,
        "widesearch80_workloads": ws_workloads,
        "moduled100_workloads": md_workloads,
        "modc_workloads": m470.get("modc_workloads"),
        "contextcite_meta": cc_meta,
        "contextcite_diagnostics": cc_diag,
        "modb_subdomains": m470.get("modb_subdomains"),
        "table2b_650": t2b_650,
    }

    out_path = SCORES_DIR / "full_6paradigm_650_master_scoreboard.json"
    out_path.write_text(json.dumps(master_650, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {out_path} ({len(rows_650)} rows)")

    if t2b_650 is not None:
        t2b_out = SCORES_DIR / "table2b_650_master_summary.json"
        t2b_out.write_text(json.dumps(t2b_650, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved {t2b_out} ({t2b_650['n_subsets']} subsets)")

    print("\n=== TABLE 1: LEAK-FREE 6-SUBSET MACRO (650 TARGETS) ===")
    for r in rows_650:
        m = r["macro6_blind"]
        if m is None:
            continue
        hop_s = f"{m['hop_f1']:5.2f}%" if r["has_hop"] and m["hop_f1"] is not None else "  —   "
        print(
            f"{r['method']:40s} | {r['variant']:22s} | "
            f"GB={r['genmem_blind']['f1']:5.2f} DR2={r['dr2_100']['f1']:5.2f} "
            f"WS={r['widesearch80']['f1']:5.2f} MB={r['moduleb150']['f1']:5.2f} "
            f"MC={r['modulec120']['f1']:5.2f} MD={r['moduled100']['f1']:5.2f} | "
            f"6DS-F1={m['f1']:5.2f}% C@10={m['c10']:5.2f}% Hop={hop_s} | "
            f"UR/FA={m['ur']:4.1f}/{m['fa']:4.1f}% | t650={r['runtime_650_s']:7.1f}s vram={r['peak_vram_650_gib']:5.2f}"
        )


if __name__ == "__main__":
    main()
