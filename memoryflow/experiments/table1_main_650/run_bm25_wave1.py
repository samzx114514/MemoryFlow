#!/usr/bin/env python3
"""Wave 1 Runner 1: BM25 (CPU-only, GroupBM25 + mixed_v1_tokenize) across all 3 frozen datasets."""
from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Mapping

from mf_common import (
    DATA_DIR,
    PRED_DIR,
    SCORES_DIR,
    format_brief_line,
    get_visible_candidates,
    index_trajectory,
    load_dataset,
    rank_score_dict,
    run_scorer,
    score_module_b_subdomains,
    trace_forest,
)

K1 = 1.2
B = 0.75


def mixed_v1_tokenize(text: str) -> List[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    tokens: List[str] = []
    for match in re.finditer(r"[a-z0-9]+|[\u3400-\u9fff]+", normalized):
        span = match.group(0)
        if "\u3400" <= span[0] <= "\u9fff":
            tokens.extend(span)
            tokens.extend(span[i : i + 2] for i in range(len(span) - 1))
        else:
            tokens.append(span)
    return tokens


class GroupBM25:
    def __init__(self, documents: Mapping[str, str]) -> None:
        self._tf = {sid: Counter(mixed_v1_tokenize(txt)) for sid, txt in documents.items()}
        self._len = {sid: sum(c.values()) for sid, c in self._tf.items()}
        self._avg_len = max(sum(self._len.values()) / max(len(self._len), 1), 1e-12)
        df: Counter[str] = Counter()
        for c in self._tf.values():
            df.update(c.keys())
        n = len(documents)
        self._idf = {
            tok: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def score(self, query: str) -> Dict[str, float]:
        q_terms = set(mixed_v1_tokenize(query))
        out: Dict[str, float] = {}
        for sid, tf in self._tf.items():
            norm = K1 * (1.0 - B + B * self._len[sid] / self._avg_len)
            out[sid] = sum(
                self._idf[tok] * (freq * (K1 + 1.0) / (freq + norm))
                for tok in q_terms
                if (freq := tf.get(tok, 0))
            )
        return out


def run_dataset(ds_name: str, gold_path: Path) -> Dict:
    data = load_dataset(gold_path)
    t0 = time.perf_counter()
    flat_top5, flat_top10 = [], []
    forest_nat, forest_top5, forest_top10 = [], [], []

    for traj in data.get("trajectories", []):
        unit_map, call_map, unit_to_call = index_trajectory(traj)
        # Cache GroupBM25 per (call_id, leaves_only)
        bm25_cache: Dict[tuple, GroupBM25] = {}

        def get_bm25(cid: str, leaves_only: bool) -> GroupBM25 | None:
            key = (cid, leaves_only)
            if key not in bm25_cache:
                cands = get_visible_candidates(traj, cid, unit_map, call_map, leaves_only=leaves_only)
                docs = {u["unit_id"]: u.get("text", "") for u in cands}
                bm25_cache[key] = GroupBM25(docs) if docs else None
            return bm25_cache[key]

        for target in traj.get("targets", []):
            tid = target["target_id"]
            cid = target["call_id"]
            uid = target["unit_id"]
            t_text = target["text"]

            # Flat
            b_flat = get_bm25(cid, True)
            scores = b_flat.score(t_text) if b_flat else {}
            ranked = rank_score_dict(scores)
            flat_top5.append({
                "target_id": tid,
                "is_supported": True,
                "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked[:5]],
                "intermediate_predicted_hops": None,
            })
            flat_top10.append({
                "target_id": tid,
                "is_supported": True,
                "final_predicted_sources": [{"unit_id": u, "score": round(s, 6)} for u, s in ranked[:10]],
                "intermediate_predicted_hops": None,
            })

            # Forest
            def local_fn(dst_uid: str, dst_cid: str) -> Dict[str, float]:
                b_all = get_bm25(dst_cid, False)
                if b_all is None:
                    return {}
                sc = b_all.score(unit_map[dst_uid].get("text", ""))
                sc.pop(dst_uid, None)
                return sc

            tr = trace_forest(
                uid, cid, unit_map, unit_to_call, local_fn,
                hop_top_k=5, hop_rel_floor=0.20, max_depth=12,
                leaf_top_k=10, leaf_cum_mass=0.80, leaf_rel_max=0.15,
            )
            all_l = tr["all_leaf_scores"]
            forest_nat.append({
                "target_id": tid,
                "is_supported": True,
                "final_predicted_sources": tr["final_predicted_sources"],
                "intermediate_predicted_hops": tr["intermediate_predicted_hops"],
            })
            forest_top5.append({
                "target_id": tid,
                "is_supported": True,
                "final_predicted_sources": all_l[:5],
                "intermediate_predicted_hops": tr["intermediate_predicted_hops"],
            })
            forest_top10.append({
                "target_id": tid,
                "is_supported": True,
                "final_predicted_sources": all_l[:10],
                "intermediate_predicted_hops": tr["intermediate_predicted_hops"],
            })

    elapsed = time.perf_counter() - t0
    meta = {
        "method": "bm25",
        "dataset": ds_name,
        "n_targets": len(flat_top10),
        "runtime_seconds": round(elapsed, 3),
        "peak_vram_gib": 0.0,
    }
    summary = {"meta": meta, "scores": {}}
    for tag, preds in [
        ("flat_top5", flat_top5),
        ("flat_top10", flat_top10),
        ("forest_nat", forest_nat),
        ("forest_top5", forest_top5),
        ("forest_top10", forest_top10),
    ]:
        p_out = PRED_DIR / f"bm25_{ds_name}_{tag}.json"
        s_out = SCORES_DIR / f"bm25_{ds_name}_{tag}_eval.json"
        p_out.write_text(json.dumps({"meta": dict(meta, variant=tag), "predictions": preds}, ensure_ascii=False, indent=2), encoding="utf-8")
        rep = run_scorer(gold_path, p_out, s_out)
        print(format_brief_line(f"BM25/{ds_name}/{tag}", rep), flush=True)
        summary["scores"][tag] = {k: rep[k] for k in ("counts", "final_metrics", "intermediate_metrics", "unsupported_metrics")}
        if ds_name == "genmem100":
            blind_gold = DATA_DIR / "genmem_blind_gold_v1.json"
            s_blind = SCORES_DIR / f"bm25_genmem_blind_{tag}_eval.json"
            rep_b = run_scorer(blind_gold, p_out, s_blind)
            print(format_brief_line(f"BM25/genmem_blind/{tag}", rep_b), flush=True)
            summary["scores"][f"blind_{tag}"] = {k: rep_b[k] for k in ("counts", "final_metrics", "intermediate_metrics", "unsupported_metrics")}
        if ds_name == "moduleb150":
            sub = score_module_b_subdomains(gold_path, p_out)
            (SCORES_DIR / f"bm25_moduleb150_{tag}_subdomains.json").write_text(json.dumps(sub, indent=2), encoding="utf-8")
            summary["scores"][f"{tag}_subdomains"] = sub
    return summary


def main() -> None:
    all_res = {}
    for ds_name, fname in [
        ("genmem100", "genmem_100_gold_v1.json"),
        ("dr2_100", "dr2_100_gold_v1.json"),
        ("moduleb150", "module_b_150_gold_v1.json"),
    ]:
        print(f"\n=== Running BM25 on {ds_name} ===", flush=True)
        all_res[ds_name] = run_dataset(ds_name, DATA_DIR / fname)
    (SCORES_DIR / "bm25_wave1_summary.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print("\n[BM25 WAVE 1 COMPLETE]")


if __name__ == "__main__":
    main()
