#!/usr/bin/env python3
"""
Stage zero-leakage blind batches for DeepSeek Harness under:
  F:\MemoryFlow_Harness_Annotate\module_b_batch_run\
and run comprehensive structural, visibility, zero-leakage, and validate_output.py dry-run checks.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set

PIPELINE_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_b_pipeline")
MASTER_PATH = PIPELINE_DIR / "module_b_targets.json"
META_PATH = PIPELINE_DIR / "scoring_only" / "module_b_attribution_meta.json"

HARNESS_ROOT = Path(r"F:\MemoryFlow_Harness_Annotate")
BATCH_RUN_DIR = HARNESS_ROOT / "module_b_batch_run"
BATCHES_DIR = BATCH_RUN_DIR / "batches"
OUTPUT_DIR = BATCH_RUN_DIR / "output"
TOOLS_DIR = BATCH_RUN_DIR / "tools"

SCORE_MODULE_A = Path(r"f:\AntigravityProject\MemoryFlow\module_a_pipeline\score_module_a.py")
VALIDATE_OUTPUT = HARNESS_ROOT / "validate_output.py"

NUM_BATCHES = 10  # 118 targets / 10 batches -> 11–12 targets per batch!

FORBIDDEN_LEAK_PATTERNS = [
    "mistake_step",
    "mistake_agent",
    "mistake_reason",
    "critical_error_step",
    "critical_error_type",
    "failed_checkpoint",
    "scoring_only",
    "tests_status",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
    "module_b_attribution_meta",
]


def stage_harness_directory(master: Dict[str, Any]) -> List[Path]:
    # Clean recreate batches/ and tools/ while preserving output/
    BATCH_RUN_DIR.mkdir(parents=True, exist_ok=True)
    if BATCHES_DIR.exists():
        shutil.rmtree(BATCHES_DIR)
    BATCHES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)

    # Copy shared skill, few-shot exemplars, and validator (exact copies matching genmem81_batch_run)
    for fname in ("ANNOTATION_SKILL.md", "few_shot_examples.json", "validate_output.py"):
        src = HARNESS_ROOT / fname
        if src.exists():
            shutil.copy2(src, BATCH_RUN_DIR / fname)

    # Write blind master input (strip any mention of "scoring_only" from description!)
    blind_master = {
        "schema_version": master["schema_version"],
        "dataset_split": "module_b_organic_failures_blind",
        "description": (
            "MemoryFlow Module B blind provenance annotation dataset covering non-search multi-step "
            "agent trajectories across Code/SWE, Tool-Policy Workflow, and Enterprise Cowork."
        ),
        "num_trajectories": len(master["trajectories"]),
        "num_targets": sum(len(tr["targets"]) for tr in master["trajectories"]),
        "trajectories": master["trajectories"],
    }
    blind_master_path = BATCH_RUN_DIR / "module_b_blind_input.json"
    blind_master_path.write_text(json.dumps(blind_master, ensure_ascii=False, indent=2), encoding="utf-8")

    # Balanced greedy bin-packing into NUM_BATCHES (~11-12 targets & ~2.5-3.3 MB per batch)
    trajs = master["trajectories"]
    traj_weights = [
        (len(json.dumps(tr, ensure_ascii=False)), len(tr["targets"]), i, tr)
        for i, tr in enumerate(trajs)
    ]
    # Sort largest byte-size first so giant SWE-Pro files spread evenly across all 10 batches
    traj_weights.sort(key=lambda x: (-x[0], -x[1], x[2]))

    bins: List[List[Dict[str, Any]]] = [[] for _ in range(NUM_BATCHES)]
    bin_bytes = [0] * NUM_BATCHES
    bin_tgts = [0] * NUM_BATCHES
    max_tgts_per_bin = 12

    for bsz, nt, _, tr in traj_weights:
        # Pick bin with room for nt targets (preferring <= 12 targets) and smallest byte size
        eligible = [bi for bi in range(NUM_BATCHES) if bin_tgts[bi] + nt <= max_tgts_per_bin]
        if not eligible:
            eligible = list(range(NUM_BATCHES))
        chosen = min(eligible, key=lambda bi: (bin_tgts[bi] >= 11, bin_bytes[bi], bin_tgts[bi]))
        bins[chosen].append(tr)
        bin_bytes[chosen] += bsz
        bin_tgts[chosen] += nt

    batch_paths: List[Path] = []
    for bi, btrajs in enumerate(bins, 1):
        # Stable sort trajectories within each batch by trajectory_id
        btrajs.sort(key=lambda t: t["trajectory_id"])
        bid = f"batch_{bi:02d}"
        bobj = {
            "schema_version": "memoryflow.module_a.v1",
            "batch_id": bid,
            "dataset_split": "module_b_organic_failures_blind",
            "num_trajectories": len(btrajs),
            "num_targets": sum(len(t["targets"]) for t in btrajs),
            "trajectories": btrajs,
        }
        bp = BATCHES_DIR / f"{bid}.json"
        bp.write_text(json.dumps(bobj, ensure_ascii=False, indent=2), encoding="utf-8")
        batch_paths.append(bp)
        print(
            f"  Staged {bid}.json: {len(btrajs):2d} trajs, {bobj['num_targets']:2d} targets, "
            f"{bp.stat().st_size / (1024*1024):.2f} MB | domains={dict(Counter(t['source_domain'] for t in btrajs))}"
        )

    # Write clean helper tools/inspect.py for DeepSeek Harness
    inspect_py = r'''#!/usr/bin/env python3
"""Quick inspection CLI for Module B blind batches (zero external dependencies)."""
import json, re, sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent


def load_data(src: str):
    p = Path(src)
    if not p.exists():
        p = BASE / "batches" / src
    if not p.exists():
        p = BASE / src
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    if len(sys.argv) < 3:
        print("Usage:")
        print("  python tools/inspect.py <batch_01.json|module_b_blind_input.json> targets")
        print("  python tools/inspect.py <file> find <traj_idx_or_id_substr> <regex>")
        print("  python tools/inspect.py <file> show <traj_idx_or_id_substr> <unit_id> [...]")
        print("  python tools/inspect.py <file> call <traj_idx_or_id_substr> <call_id>")
        print("  python tools/inspect.py <file> out <traj_idx_or_id_substr> <before_call_id>")
        sys.exit(0)

    data = load_data(sys.argv[1])
    cmd = sys.argv[2]
    trajs = data["trajectories"]

    if cmd == "targets":
        for i, tr in enumerate(trajs):
            print(f"[{i}] {tr['trajectory_id']} ({tr['source_domain']}, calls={len(tr['calls'])})")
            for t in tr["targets"]:
                print(f"    {t['target_id']} @ {t['call_id']}/{t['unit_id']} ({t['target_role']}): {t['text']}")
        return

    sel = sys.argv[3]
    if sel.isdigit():
        tr = trajs[int(sel)]
    else:
        matches = [t for t in trajs if sel in t["trajectory_id"]]
        if not matches:
            print(f"No trajectory matching {sel!r}")
            sys.exit(1)
        tr = matches[0]

    if cmd == "find":
        pat = re.compile(sys.argv[4], re.IGNORECASE)
        for c in tr["calls"]:
            for u in c["new_context_units"] + c["output_units"]:
                if pat.search(u["text"]):
                    print(f"[{c['call_id']}] {u['unit_id']} ({u['role']}/{u['source_type']}): {u['text']}")
    elif cmd == "show":
        wanted = set(sys.argv[4:])
        for c in tr["calls"]:
            for u in c["new_context_units"] + c["output_units"]:
                if u["unit_id"] in wanted:
                    print(f"=== {c['call_id']} :: {u['unit_id']} ({u['role']}/{u['source_type']}) ===")
                    print(u["text"])
    elif cmd == "call":
        cid = sys.argv[4]
        for c in tr["calls"]:
            if c["call_id"] == cid:
                print(f"=== {cid} (step {c['step_index']}, visible={len(c['visible_unit_ids'])}) ===")
                print("--- NEW CONTEXT UNITS ---")
                for u in c["new_context_units"]:
                    print(f"  {u['unit_id']} ({u['role']}/{u['source_type']}): {u['text']}")
                print("--- OUTPUT UNITS ---")
                for u in c["output_units"]:
                    print(f"  {u['unit_id']} ({u['role']}/{u['source_type']}): {u['text']}")
    elif cmd == "out":
        before_cid = sys.argv[4]
        for c in tr["calls"]:
            if c["call_id"] == before_cid:
                break
            for u in c["output_units"]:
                if not u["text"].startswith("[tool_calls]") and u["text"] != "[No text content; tool call invoked]":
                    print(f"[{c['call_id']}] {u['unit_id']}: {u['text']}")


if __name__ == "__main__":
    main()
'''
    (TOOLS_DIR / "inspect.py").write_text(inspect_py, encoding="utf-8")

    # Write concise, copy-pasteable RUN_PROMPT.md
    total_t = blind_master["num_targets"]
    total_tr = blind_master["num_trajectories"]
    run_prompt = f"""# DeepSeek Harness Blind Annotation Run Prompt — MemoryFlow Module B ({total_t} Targets)

> **Working Directory**: `F:\\MemoryFlow_Harness_Annotate\\module_b_batch_run\\`
> **Strict Isolation Rule**: Read and write **ONLY** inside `F:\\MemoryFlow_Harness_Annotate\\`. Do not search or access any directories outside it.

---

## Copy-Pasteable Run Instruction for DeepSeek Harness

```text
You are annotating MemoryFlow Module B ({total_tr} multi-step non-search agent trajectories across Code/SWE, Tool-Policy Workflow, and Enterprise Cowork; {total_t} targets total) into dual-layer provenance labels (`intermediate_labels` + `final_labels`).

Before annotating, read:
1. `F:\\MemoryFlow_Harness_Annotate\\ANNOTATION_SKILL.md` (exact v1.1 schema, BFS `hop_depth` rules, intermediate summary tracing, and equivalent minimal leaf-set rules)
2. `F:\\MemoryFlow_Harness_Annotate\\few_shot_examples.json` (gold format reference)
3. `F:\\MemoryFlow_Harness_Annotate\\validate_output.py` (strict automated structural & visibility validator)

Domain-Specific Notes for Module B (Non-Search Trajectories):
- Valid leaf units (`gold_source_sets`) are ANY input unit with `role` in `{{tool, user}}`:
  - Tool returns (`cXX.tool.sYY`, `role="tool"`): bash outputs, code files, pytest logs, JSON API/DB records, spreadsheet/chat/AXTree observations.
  - System policies & task prompts (`u00.sys.sYY`, `u00.user.sYY`, `role="user"`): authoritative domain policy rules (e.g., airline/retail/telecom rules) and PR/task instructions.
  - Multi-turn user inputs (`cXX.user.sYY`, `role="user"`): customer requests, IDs, constraints, and follow-up clarifications.
- Be extra vigilant for **unsupported / hallucinated / misread claims** (`is_supported: false`)! Because these are real-world multi-step agent trajectories, some target claims may contradict tool outputs, miscalculate numbers, misread policy clauses, or fabricate facts not present in visible context — mark those `is_supported: false` with the appropriate `unsupported_reason` (`hallucination`, `ungrounded_extrapolation`, or `parametric_world_knowledge`), and leave `intermediate_labels: []`, `gold_source_sets: []`, `required_source_count: 0`, `source_bucket: "unsupported"`, `strata: "unsupported"`.
- Never guess `unit_id`s from memory. Use `python tools/inspect.py batches/batch_XX.json ...` (set `$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'`) to inspect exact `unit_id`s and verbatim `dst_text`.

Execution Plan (Batch-by-Batch with 0-Error Gate):
1. Process `batches/batch_01.json` through `batches/batch_{NUM_BATCHES:02d}.json` sequentially (10–12 targets per batch).
2. For each batch `XX`, write annotations to `output/batch_XX_out.json` with top-level structure:
   `{{"dataset_split": "module_b_organic_failures", "annotator": "deepseek-harness-v1.1", "annotations": [...]}}`
3. Immediately validate each batch with:
   `python F:\\MemoryFlow_Harness_Annotate\\validate_output.py --input batches/batch_XX.json --pred output/batch_XX_out.json`
   Fix any error until it prints `PASS: 0 errors across N/N targets!` before moving to the next batch.
4. After all {NUM_BATCHES} batches pass, merge all `annotations` into `output/deepseek_module_b_{total_t}.json` and run full validation:
   `python F:\\MemoryFlow_Harness_Annotate\\validate_output.py --input module_b_blind_input.json --pred output/deepseek_module_b_{total_t}.json`
5. Report total annotated targets (`{total_t}/{total_t}`), strata breakdown (`1_source / 2_source / 3plus_source / unsupported`), total intermediate hops, and 5–8 borderline target IDs recommended for priority human review.
```
"""
    (BATCH_RUN_DIR / "RUN_PROMPT.md").write_text(run_prompt, encoding="utf-8")
    return batch_paths


# ---------------------------------------------------------------------------
# Comprehensive Verification Suite
# ---------------------------------------------------------------------------

def verify_structural_and_tito(master: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    seen_trajs: Set[str] = set()
    seen_targets: Set[str] = set()

    valid_roles = {"user", "assistant", "tool"}
    valid_source_types = {"user_query", "tool_return", "intermediate_assistant", "final_assistant"}
    asst_uid_re = re.compile(r"^c\d{2,3}\.asst\.s\d{2,4}$")

    for tr in master["trajectories"]:
        tid = tr["trajectory_id"]
        if tid in seen_trajs:
            errs.append(f"Duplicate trajectory_id: {tid}")
        seen_trajs.add(tid)

        calls = tr.get("calls", [])
        if not calls:
            errs.append(f"[{tid}] Empty calls[]")
            continue

        expected_visible: List[str] = []
        call_map: Dict[str, Dict[str, Any]] = {}
        unit_role_map: Dict[str, str] = {}

        for ci, c in enumerate(calls, 1):
            cid = c["call_id"]
            if c["step_index"] != ci:
                errs.append(f"[{tid}] Non-monotonic step_index at {cid}: got {c['step_index']}, expected {ci}")
            if cid != f"call_{ci:02d}":
                errs.append(f"[{tid}] Unexpected call_id: {cid} vs call_{ci:02d}")
            call_map[cid] = c

            for u in c["new_context_units"]:
                if u["role"] not in valid_roles:
                    errs.append(f"[{tid}/{cid}] Invalid input role: {u['role']}")
                if u["source_type"] not in valid_source_types:
                    errs.append(f"[{tid}/{cid}] Invalid input source_type: {u['source_type']}")
                if u["unit_id"] in unit_role_map:
                    errs.append(f"[{tid}/{cid}] Duplicate unit_id: {u['unit_id']}")
                unit_role_map[u["unit_id"]] = u["role"]
                expected_visible.append(u["unit_id"])

            # Strict TITO prefix visibility check
            if c["visible_unit_ids"] != expected_visible:
                errs.append(f"[{tid}/{cid}] Strict TITO prefix mismatch (len got {len(c['visible_unit_ids'])} vs expected {len(expected_visible)})")

            for u in c["output_units"]:
                if u["role"] != "assistant":
                    errs.append(f"[{tid}/{cid}] Output unit non-assistant role: {u['role']}")
                if u["source_type"] not in ("intermediate_assistant", "final_assistant"):
                    errs.append(f"[{tid}/{cid}] Invalid output source_type: {u['source_type']}")
                if not asst_uid_re.match(u["unit_id"]):
                    errs.append(f"[{tid}/{cid}] Unexpected assistant unit_id format: {u['unit_id']}")
                if u["unit_id"] in unit_role_map:
                    errs.append(f"[{tid}/{cid}] Duplicate output unit_id: {u['unit_id']}")
                unit_role_map[u["unit_id"]] = u["role"]
                expected_visible.append(u["unit_id"])

        targets = tr.get("targets", [])
        if not targets:
            errs.append(f"[{tid}] Trajectory has 0 targets")
        for t in targets:
            tgid = t["target_id"]
            if tgid in seen_targets:
                errs.append(f"Duplicate target_id: {tgid}")
            seen_targets.add(tgid)

            cid = t["call_id"]
            uid = t["unit_id"]
            txt = t["text"]
            if cid not in call_map:
                errs.append(f"[{tgid}] Target call_id {cid} not in calls[]")
                continue
            c = call_map[cid]
            matched = [u for u in c["output_units"] if u["unit_id"] == uid]
            if not matched:
                errs.append(f"[{tgid}] Target unit_id {uid} not found in {cid}.output_units")
            elif matched[0]["text"] != txt:
                errs.append(f"[{tgid}] Target text does not match verbatim text of {uid}")
            # Check non-empty upstream leaf candidates
            leaves = [v for v in c["visible_unit_ids"] if unit_role_map.get(v) in ("tool", "user")]
            if len(leaves) < 2:
                errs.append(f"[{tgid}] Insufficient upstream leaf candidates ({len(leaves)}) at {cid}")

    return errs


def verify_zero_leakage(batch_run_dir: Path, meta_path: Path) -> List[str]:
    errs: List[str] = []
    # Also collect concrete mistake_reason strings from scoring_only to verify NONE appear in blind dir
    meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
    reason_snippets = []
    for rec in meta_doc.get("records", []):
        mr = (rec.get("mistake_reason") or "").strip()
        if len(mr) >= 35:
            reason_snippets.append(mr[:50])

    for fp in sorted(batch_run_dir.rglob("*")):
        if not fp.is_file():
            continue
        if fp.name in ("validate_output.py", "ANNOTATION_SKILL.md", "few_shot_examples.json"):
            continue
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        for pat in FORBIDDEN_LEAK_PATTERNS:
            if pat in txt:
                errs.append(f"LEAK DETECTED: pattern {pat!r} found in {fp}")
        for snip in reason_snippets:
            if snip in txt:
                errs.append(f"LEAK DETECTED: mistake_reason snippet {snip!r} found in {fp}")
    return errs


def run_validator_dry_runs(batch_paths: List[Path], blind_master_path: Path) -> List[str]:
    """
    Build synthetic schema-compliant annotations (covering 1_source, 2_source, multi-hop,
    [System Policy] leaf citation, and unsupported targets) and run BOTH:
      - F:\MemoryFlow_Harness_Annotate\validate_output.py on every batch + full blind master
      - f:\AntigravityProject\MemoryFlow\module_a_pipeline\score_module_a.py --validate-only
    """
    errs: List[str] = []

    def make_synthetic_pred(blind_obj: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        annots = []
        gold_trajs = []
        t_counter = 0
        for tr in blind_obj["trajectories"]:
            tid = tr["trajectory_id"]
            calls = tr["calls"]
            unit_meta = {}
            for ci, c in enumerate(calls):
                for u in c["new_context_units"]:
                    unit_meta[u["unit_id"]] = (ci, c["call_id"], u["role"], u["text"], "in")
                for u in c["output_units"]:
                    unit_meta[u["unit_id"]] = (ci, c["call_id"], u["role"], u["text"], "out")

            g_targets = []
            for t in tr["targets"]:
                t_counter += 1
                cid = t["call_id"]
                uid = t["unit_id"]
                c_obj = next(c for c in calls if c["call_id"] == cid)
                c_idx = c_obj["step_index"] - 1

                vis_leaves = [v for v in c_obj["visible_unit_ids"] if unit_meta[v][2] in ("tool", "user")]
                vis_sys = [v for v in vis_leaves if v.startswith("u00.sys.")]
                vis_assts = [v for v in c_obj["visible_unit_ids"] if unit_meta[v][2] == "assistant" and unit_meta[v][0] < c_idx]

                if t_counter % 9 == 0:
                    # Test unsupported target
                    ann = {
                        "target_id": t["target_id"],
                        "trajectory_id": tid,
                        "call_id": cid,
                        "unit_id": uid,
                        "text": t["text"],
                        "target_role": t["target_role"],
                        "strata": "unsupported",
                        "is_supported": False,
                        "unsupported_reason": "hallucination",
                        "intermediate_labels": [],
                        "final_labels": {
                            "is_supported": False,
                            "gold_source_sets": [],
                            "required_source_count": 0,
                            "source_bucket": "unsupported",
                            "provenance_summary": "Synthetic unsupported dry-run test.",
                        },
                        "annotation_meta": {"annotator": "dry_run_test", "review_status": "draft", "notes": ""},
                    }
                elif vis_assts and len(vis_leaves) >= 2 and t_counter % 3 == 0:
                    # Test 2-hop multi-source (assistant parent + leaf, citing [System Policy] if present!)
                    prev_asst = vis_assts[-1]
                    pa_idx, pa_cid, _, pa_txt, _ = unit_meta[prev_asst]
                    pa_call = calls[pa_idx]
                    pa_leaves = [v for v in pa_call["visible_unit_ids"] if unit_meta[v][2] in ("tool", "user")]
                    leaf1 = vis_sys[0] if (vis_sys and vis_sys[0] in pa_leaves) else pa_leaves[0]
                    leaf2 = next((v for v in reversed(vis_leaves) if v != leaf1), None)
                    gset = [leaf1, leaf2] if leaf2 else [leaf1]
                    bkt = "2_source" if len(gset) == 2 else "1_source"
                    h1_src = [prev_asst, leaf2] if leaf2 else [prev_asst]
                    ann = {
                        "target_id": t["target_id"],
                        "trajectory_id": tid,
                        "call_id": cid,
                        "unit_id": uid,
                        "text": t["text"],
                        "target_role": t["target_role"],
                        "strata": bkt,
                        "is_supported": True,
                        "unsupported_reason": None,
                        "intermediate_labels": [
                            {
                                "hop_id": "h1",
                                "hop_depth": 1,
                                "dst_call_id": cid,
                                "dst_unit_id": uid,
                                "dst_text": t["text"],
                                "direct_source_sets": [h1_src],
                                "hop_type": "multi_source_synthesis" if len(h1_src) > 1 else "carry_forward",
                                "rationale": "Synthetic 2-hop dry-run.",
                            },
                            {
                                "hop_id": "h2",
                                "hop_depth": 2,
                                "dst_call_id": pa_cid,
                                "dst_unit_id": prev_asst,
                                "dst_text": pa_txt,
                                "direct_source_sets": [[leaf1]],
                                "hop_type": "direct_extract",
                                "rationale": "Synthetic leaf ground dry-run.",
                            },
                        ],
                        "final_labels": {
                            "is_supported": True,
                            "gold_source_sets": [gset],
                            "required_source_count": len(gset),
                            "source_bucket": bkt,
                            "provenance_summary": "Synthetic 2-hop dry-run.",
                        },
                        "annotation_meta": {"annotator": "dry_run_test", "review_status": "draft", "notes": ""},
                    }
                else:
                    # Test direct 1-source (using sys policy leaf when available!)
                    leaf = vis_sys[0] if vis_sys else vis_leaves[-1]
                    ann = {
                        "target_id": t["target_id"],
                        "trajectory_id": tid,
                        "call_id": cid,
                        "unit_id": uid,
                        "text": t["text"],
                        "target_role": t["target_role"],
                        "strata": "1_source",
                        "is_supported": True,
                        "unsupported_reason": None,
                        "intermediate_labels": [
                            {
                                "hop_id": "h1",
                                "hop_depth": 1,
                                "dst_call_id": cid,
                                "dst_unit_id": uid,
                                "dst_text": t["text"],
                                "direct_source_sets": [[leaf]],
                                "hop_type": "direct_extract",
                                "rationale": "Synthetic 1-hop dry-run.",
                            }
                        ],
                        "final_labels": {
                            "is_supported": True,
                            "gold_source_sets": [[leaf]],
                            "required_source_count": 1,
                            "source_bucket": "1_source",
                            "provenance_summary": "Synthetic 1-hop dry-run.",
                        },
                        "annotation_meta": {"annotator": "dry_run_test", "review_status": "draft", "notes": ""},
                    }
                annots.append(ann)
                g_targets.append(ann)

            gtr = dict(tr)
            gtr["targets"] = g_targets
            gold_trajs.append(gtr)

        return {"dataset_split": "dry_run", "annotations": annots}, {
            "schema_version": "memoryflow.module_a.v1",
            "dataset_split": "dry_run_gold",
            "trajectories": gold_trajs,
        }

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        # 1. Dry-run validate_output.py on every single staged batch
        for bp in batch_paths:
            bobj = json.loads(bp.read_text(encoding="utf-8"))
            pred_obj, _ = make_synthetic_pred(bobj)
            pp = tmp / f"{bp.stem}_pred.json"
            pp.write_text(json.dumps(pred_obj, ensure_ascii=False), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(VALIDATE_OUTPUT), "--input", str(bp), "--pred", str(pp)],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                errs.append(f"validate_output.py FAILED on {bp.name}:\n{proc.stdout}\n{proc.stderr}")

        # 2. Dry-run validate_output.py on full module_b_blind_input.json
        mobj = json.loads(blind_master_path.read_text(encoding="utf-8"))
        full_pred, full_gold = make_synthetic_pred(mobj)
        fpp = tmp / "full_pred.json"
        fgp = tmp / "full_gold.json"
        fpp.write_text(json.dumps(full_pred, ensure_ascii=False), encoding="utf-8")
        fgp.write_text(json.dumps(full_gold, ensure_ascii=False), encoding="utf-8")

        proc_full = subprocess.run(
            [sys.executable, str(VALIDATE_OUTPUT), "--input", str(blind_master_path), "--pred", str(fpp)],
            capture_output=True, text=True,
        )
        if proc_full.returncode != 0:
            errs.append(f"validate_output.py FAILED on full blind input:\n{proc_full.stdout}\n{proc_full.stderr}")
        else:
            print("  validate_output.py (full blind dry-run):", proc_full.stdout.strip().splitlines()[-1])

        # 3. Dry-run score_module_a.py --validate-only on full synthetic gold
        proc_score = subprocess.run(
            [sys.executable, str(SCORE_MODULE_A), "--gold", str(fgp), "--validate-only"],
            capture_output=True, text=True,
        )
        if proc_score.returncode != 0:
            errs.append(f"score_module_a.py --validate-only FAILED:\n{proc_score.stdout}\n{proc_score.stderr}")
        else:
            print("  score_module_a.py --validate-only (dry-run):", proc_score.stdout.strip().splitlines()[-1])

    return errs


def main() -> None:
    master = json.loads(MASTER_PATH.read_text(encoding="utf-8"))
    print("=== 1. STAGING BLIND BATCHES ===")
    batch_paths = stage_harness_directory(master)
    blind_master_path = BATCH_RUN_DIR / "module_b_blind_input.json"

    print("\n=== 2. STRUCTURAL & STRICT TITO PREFIX VALIDATION ===")
    s_errs = verify_structural_and_tito(master)
    print(f"  Structural/TITO errors: {len(s_errs)}")
    for e in s_errs[:20]:
        print("   -", e)

    print("\n=== 3. ZERO-LEAKAGE AUDIT ===")
    l_errs = verify_zero_leakage(BATCH_RUN_DIR, META_PATH)
    print(f"  Zero-leakage errors: {len(l_errs)}")
    for e in l_errs[:20]:
        print("   -", e)

    print("\n=== 4. VALIDATE_OUTPUT.PY & SCORE_MODULE_A.PY DRY-RUN COMPATIBILITY ===")
    v_errs = run_validator_dry_runs(batch_paths, blind_master_path)
    print(f"  Dry-run validator errors: {len(v_errs)}")
    for e in v_errs[:20]:
        print("   -", e)

    # Also verify exact batch partition sum == master totals
    batch_tids = []
    batch_traj_ids = []
    for bp in batch_paths:
        bo = json.loads(bp.read_text(encoding="utf-8"))
        for tr in bo["trajectories"]:
            batch_traj_ids.append(tr["trajectory_id"])
            for t in tr["targets"]:
                batch_tids.append(t["target_id"])
    master_tids = [t["target_id"] for tr in master["trajectories"] for t in tr["targets"]]
    assert sorted(batch_tids) == sorted(master_tids), "Batch target partition mismatch!"
    assert len(set(batch_traj_ids)) == len(master["trajectories"]), "Batch trajectory partition mismatch!"
    print(f"  Partition completeness check: PASSED ({len(batch_traj_ids)} trajs, {len(batch_tids)} targets across {len(batch_paths)} batches)")

    if s_errs or l_errs or v_errs:
        print("\nOVERALL VALIDATION: FAILED")
        sys.exit(1)
    print("\nOVERALL VALIDATION: ALL 4 CHECKS PASSED WITH 0 ERRORS!")


if __name__ == "__main__":
    main()
