#!/usr/bin/env python3
r"""
Stage zero-leakage blind batches for DeepSeek Harness under:
  F:\MemoryFlow_Harness_Annotate\module_c_batch_run\
and run all 4 mandatory structural, strict-TITO visibility, zero-leakage,
and validate_output.py / score_module_a.py dry-run checks.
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
from typing import Any, Dict, List, Set, Tuple

PIPELINE_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_c_pipeline")
MASTER_PATH = PIPELINE_DIR / "module_c_targets.json"
META_PATH = PIPELINE_DIR / "scoring_only" / "module_c_meta.json"

HARNESS_ROOT = Path(r"F:\MemoryFlow_Harness_Annotate")
BATCH_RUN_DIR = HARNESS_ROOT / "module_c_batch_run"
BATCHES_DIR = BATCH_RUN_DIR / "batches"
OUTPUT_DIR = BATCH_RUN_DIR / "output"
TOOLS_DIR = BATCH_RUN_DIR / "tools"

SCORE_MODULE_A = Path(r"f:\AntigravityProject\MemoryFlow\module_a_pipeline\score_module_a.py")
VALIDATE_OUTPUT = HARNESS_ROOT / "validate_output.py"

NUM_BATCHES = 10  # 120 targets / 10 batches -> EXACTLY 12 targets per batch!

FORBIDDEN_LEAK_PATTERNS = [
    "scoring_only",
    "module_c_meta",
    "evaluation_version",
    "rule_metrics_enabled",
    "normalized_gap",
    "signed_balance",
    "matched_groups",
    "unscored_harness",
    "raw_metrics",
    "score_val",
]


def stage_harness_directory(master: Dict[str, Any]) -> List[Path]:
    BATCH_RUN_DIR.mkdir(parents=True, exist_ok=True)
    if BATCHES_DIR.exists():
        shutil.rmtree(BATCHES_DIR)
    BATCHES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)

    # Copy shared skill, few-shot exemplars, and validator for self-contained batch_run dir
    for fname in ("ANNOTATION_SKILL.md", "few_shot_examples.json", "validate_output.py"):
        src = HARNESS_ROOT / fname
        if src.exists():
            shutil.copy2(src, BATCH_RUN_DIR / fname)

    blind_master = {
        "schema_version": master["schema_version"],
        "dataset_split": "module_c_dcc_compliance_blind",
        "description": (
            "MemoryFlow Module C blind provenance annotation dataset covering Complex Rule "
            "Compliance Long-Horizon Workflows across NBA CBA Salary Cap, CLAUSE Legal "
            "Contract Auditing, and FinAuditing XBRL Compliance."
        ),
        "num_trajectories": len(master["trajectories"]),
        "num_targets": sum(len(tr["targets"]) for tr in master["trajectories"]),
        "trajectories": master["trajectories"],
    }
    blind_master_path = BATCH_RUN_DIR / "module_c_blind_input.json"
    blind_master_path.write_text(json.dumps(blind_master, ensure_ascii=False, indent=2), encoding="utf-8")

    # Balanced bin-packing into 10 batches (EXACTLY 12 targets & <= 3.5 MB each!)
    # Place 2-target trajectories first (largest bytes first), then 1-target trajectories (largest bytes first)
    trajs = master["trajectories"]
    two_t = [(len(json.dumps(tr, ensure_ascii=False)), len(tr["targets"]), i, tr) for i, tr in enumerate(trajs) if len(tr["targets"]) == 2]
    one_t = [(len(json.dumps(tr, ensure_ascii=False)), len(tr["targets"]), i, tr) for i, tr in enumerate(trajs) if len(tr["targets"]) == 1]
    two_t.sort(key=lambda x: (-x[0], x[2]))
    one_t.sort(key=lambda x: (-x[0], x[2]))

    bins: List[List[Dict[str, Any]]] = [[] for _ in range(NUM_BATCHES)]
    bin_bytes = [0] * NUM_BATCHES
    bin_tgts = [0] * NUM_BATCHES
    target_per_bin = blind_master["num_targets"] // NUM_BATCHES  # 12

    for group in (two_t, one_t):
        for bsz, nt, _, tr in group:
            eligible = [bi for bi in range(NUM_BATCHES) if bin_tgts[bi] + nt <= target_per_bin]
            if not eligible:
                eligible = list(range(NUM_BATCHES))
            chosen = min(eligible, key=lambda bi: (bin_bytes[bi], bin_tgts[bi]))
            bins[chosen].append(tr)
            bin_bytes[chosen] += bsz
            bin_tgts[chosen] += nt

    batch_paths: List[Path] = []
    for bi, btrajs in enumerate(bins, 1):
        btrajs.sort(key=lambda t: t["trajectory_id"])
        bid = f"batch_{bi:02d}"
        bobj = {
            "schema_version": "memoryflow.module_a.v1",
            "batch_id": bid,
            "dataset_split": "module_c_dcc_compliance_blind",
            "num_trajectories": len(btrajs),
            "num_targets": sum(len(t["targets"]) for t in btrajs),
            "trajectories": btrajs,
        }
        bp = BATCHES_DIR / f"{bid}.json"
        bp.write_text(json.dumps(bobj, ensure_ascii=False, indent=2), encoding="utf-8")
        batch_paths.append(bp)
        mb = bp.stat().st_size / (1024 * 1024)
        assert mb <= 3.5, f"Batch {bid} exceeded 3.5 MB ({mb:.2f} MB)!"
        print(
            f"  Staged {bid}.json: {len(btrajs):2d} trajs, {bobj['num_targets']:2d} targets, "
            f"{mb:.2f} MB | domains={dict(Counter(t['source_domain'] for t in btrajs))}"
        )

    # Write clean helper tools/inspect.py for DeepSeek Harness
    inspect_py = r'''#!/usr/bin/env python3
"""Quick inspection CLI for Module C blind batches (zero external dependencies)."""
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
        print("  python tools/inspect.py <batch_01.json|module_c_blind_input.json> targets")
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
            fw = tr.get("execution_env", {}).get("framework", "")
            print(f"[{i}] {tr['trajectory_id']} ({tr['source_domain']} | {fw}, calls={len(tr['calls'])})")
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

    # Write concise, copy-pasteable RUN_PROMPT.md tailored for DCC Complex Rule Compliance
    total_t = blind_master["num_targets"]
    total_tr = blind_master["num_trajectories"]
    run_prompt = f"""# DeepSeek Harness Blind Annotation Run Prompt — MemoryFlow Module C ({total_t} Targets)

> **Working Directory**: `F:\\MemoryFlow_Harness_Annotate\\module_c_batch_run\\`
> **Strict Isolation Rule**: Read and write **ONLY** inside `F:\\MemoryFlow_Harness_Annotate\\`. Do not search or access any directories outside it.

---

## Copy-Pasteable Run Instruction for DeepSeek Harness

```text
You are annotating MemoryFlow Module C — DCC: Complex Rule Compliance Long-Horizon Workflows ({total_tr} multi-step agent trajectories across NBA CBA Salary Cap, CLAUSE Legal Contract Auditing, and FinAuditing XBRL Compliance; {total_t} targets total) into dual-layer provenance labels (`intermediate_labels` + `final_labels`).

Before annotating, read:
1. `F:\\MemoryFlow_Harness_Annotate\\ANNOTATION_SKILL.md` (exact v1.1 schema, BFS `hop_depth` rules, intermediate summary tracing, and equivalent minimal leaf-set rules)
2. `F:\\MemoryFlow_Harness_Annotate\\few_shot_examples.json` (gold format reference)
3. `F:\\MemoryFlow_Harness_Annotate\\validate_output.py` (strict automated structural & visibility validator)

Domain-Specific Notes for Module C (Complex Rule Compliance Workflows):
- Valid leaf units (`gold_source_sets`) are ANY visible input unit with `role` in `{{tool, user}}`:
  - Tool returns (`cXX.tool.sYY`, `role="tool"`): CBA rulebook excerpts (`dcc-rule-0.txt`), contract clauses (`document.txt`), XBRL taxonomy/linkbase/instance XML filings (`dcc-rule-*.txt`, `dcc-document-*.txt`), and Python/bash verification outputs.
  - Task prompts & policies (`u00.user.sYY`, `u00.sys.sYY`, `role="user"`): NBA trade/signing scenarios, contract audit prompts, XBRL target concept queries, and system instructions.
- **Multi-Rule / Multi-Source Synthesis is Core to Module C**:
  - **NBA CBA (`dcc_nba_cba`)**: Compliance claims routinely combine (a) scenario facts (player draft year, years of service, prior salary, team salary, proposed operation) + (b) specific CBA rule clauses/thresholds (First/Second Apron levels, Non-Taxpayer/Taxpayer/Room MLE caps, Bird/Early Bird/Over-38/TPE rules) + (c) arithmetic checks. Cite ALL minimal required leaf units (often 2–3+ sources)!
  - **CLAUSE Legal (`dcc_clause_legal`)**: Conflict/ambiguity/omission claims routinely compare TWO OR MORE distinct contract clauses, definitions, schedules, or cross-referenced sections. Trace EVERY conflicting clause leaf unit!
  - **FinAuditing XBRL (`dcc_finauditing_xbrl`)**: Audit claims routinely combine (a) taxonomy/rule definitions (concept balance, period type, abstract flag), (b) linkbase arcs (`calculationArc` / `presentationArc` / `label`), and (c) instance facts/contexts (`contextRef`, dates, dimensions, truncation checks).
- **Strict Grounding & Unsupported Verification (`is_supported: false`)**:
  - Real compliance trajectories include BOTH accurate rule audits AND misread/miscalculated/unsupported verdicts! Verify every claimed threshold, clause number, arithmetic sum, and rule interpretation against the visible leaf units BEFORE marking `is_supported: true`.
  - If a target claim contradicts visible rule/document text, miscalculates an arithmetic threshold, cites a clause/fact absent from visible context, or relies on ungrounded external legal/NBA/accounting knowledge not shown in context, mark `is_supported: false` with the appropriate `unsupported_reason` (`hallucination`, `ungrounded_extrapolation`, or `parametric_world_knowledge`), and leave `intermediate_labels: []`, `gold_source_sets: []`, `required_source_count: 0`, `source_bucket: "unsupported"`, `strata: "unsupported"`.
- Never guess `unit_id`s from memory. Use `python tools/inspect.py batches/batch_XX.json ...` (set `$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'`) to inspect exact `unit_id`s and verbatim `dst_text`.

Execution Plan (Batch-by-Batch with 0-Error Gate):
1. Process `batches/batch_01.json` through `batches/batch_{NUM_BATCHES:02d}.json` sequentially (12 targets per batch).
2. For each batch `XX`, write annotations to `output/batch_XX_out.json` with top-level structure:
   `{{"dataset_split": "module_c_dcc_compliance", "annotator": "deepseek-harness-v1.1", "annotations": [...]}}`
3. Immediately validate each batch with:
   `python F:\\MemoryFlow_Harness_Annotate\\validate_output.py --input batches/batch_XX.json --pred output/batch_XX_out.json`
   Fix any error until it prints `PASS: 0 errors across 12/12 targets!` before moving to the next batch.
4. After all {NUM_BATCHES} batches pass, merge all `annotations` into `output/deepseek_module_c_{total_t}.json` and run full validation:
   `python F:\\MemoryFlow_Harness_Annotate\\validate_output.py --input module_c_blind_input.json --pred output/deepseek_module_c_{total_t}.json`
5. Report total annotated targets (`{total_t}/{total_t}`), strata breakdown (`1_source / 2_source / 3plus_source / unsupported`) by benchmark (`NBA / CLAUSE / FinAuditing`), total intermediate hops, and 5–8 borderline target IDs recommended for priority human review.
```
"""
    (BATCH_RUN_DIR / "RUN_PROMPT.md").write_text(run_prompt, encoding="utf-8")
    return batch_paths


# ---------------------------------------------------------------------------
# 4-Check Comprehensive Verification Suite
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
        call_idx_map: Dict[str, int] = {}
        unit_role_map: Dict[str, str] = {}

        for ci, c in enumerate(calls, 1):
            cid = c["call_id"]
            if c["step_index"] != ci:
                errs.append(f"[{tid}] Non-monotonic step_index at {cid}: got {c['step_index']}, expected {ci}")
            if cid != f"call_{ci:02d}":
                errs.append(f"[{tid}] Unexpected call_id: {cid} vs call_{ci:02d}")
            call_map[cid] = c
            call_idx_map[cid] = ci

            for u in c["new_context_units"]:
                if u["role"] not in valid_roles:
                    errs.append(f"[{tid}/{cid}] Invalid input role: {u['role']}")
                if u["source_type"] not in valid_source_types:
                    errs.append(f"[{tid}/{cid}] Invalid input source_type: {u['source_type']}")
                if u["unit_id"] in unit_role_map:
                    errs.append(f"[{tid}/{cid}] Duplicate unit_id: {u['unit_id']}")
                unit_role_map[u["unit_id"]] = u["role"]
                expected_visible.append(u["unit_id"])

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
        if len(targets) >= 2:
            cidxs = sorted(call_idx_map.get(t["call_id"], -1) for t in targets)
            for a, b in zip(cidxs, cidxs[1:]):
                if b - a < 2:
                    errs.append(f"[{tid}] Multi-target spacing violation: call indices {cidxs} (< 2 apart)")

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
            leaves = [v for v in c["visible_unit_ids"] if unit_role_map.get(v) in ("tool", "user")]
            if len(leaves) < 2:
                errs.append(f"[{tgid}] Insufficient upstream leaf candidates ({len(leaves)}) at {cid}")

    if len(seen_targets) != 120:
        errs.append(f"Expected exactly 120 unique targets, found {len(seen_targets)}")
    return errs


def verify_zero_leakage(batch_run_dir: Path, meta_path: Path) -> List[str]:
    errs: List[str] = []
    # Check that NO forbidden scoring/outcome keys or isolated metadata appear anywhere in batch_run_dir
    for fp in sorted(batch_run_dir.rglob("*")):
        if not fp.is_file():
            continue
        if fp.name in ("validate_output.py", "ANNOTATION_SKILL.md", "few_shot_examples.json"):
            continue
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        for pat in FORBIDDEN_LEAK_PATTERNS:
            if pat in txt:
                errs.append(f"LEAK DETECTED: pattern {pat!r} found in {fp}")
        if fp.suffix == ".json":
            obj = json.loads(txt)
            for tr in obj.get("trajectories", []):
                for bad_k in ("outcome", "score_val", "raw_metrics", "accuracy", "passed", "gold_answer", "ground_truth"):
                    if bad_k in tr:
                        errs.append(f"LEAK DETECTED: forbidden key {bad_k!r} in trajectory {tr.get('trajectory_id')} of {fp.name}")
    # Also verify meta_path sits outside batch_run_dir
    assert str(batch_run_dir.resolve()) not in str(meta_path.resolve()), "scoring_only meta must live outside batch_run_dir!"
    return errs


def run_validator_dry_runs(batch_paths: List[Path], blind_master_path: Path) -> List[str]:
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
                vis_tools = [v for v in vis_leaves if unit_meta[v][2] == "tool"]
                vis_assts = [v for v in c_obj["visible_unit_ids"] if unit_meta[v][2] == "assistant" and unit_meta[v][0] < c_idx]

                if t_counter % 10 == 0:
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
                    prev_asst = vis_assts[-1]
                    pa_idx, pa_cid, _, pa_txt, _ = unit_meta[prev_asst]
                    pa_call = calls[pa_idx]
                    pa_leaves = [v for v in pa_call["visible_unit_ids"] if unit_meta[v][2] in ("tool", "user")]
                    leaf1 = vis_sys[0] if (vis_sys and vis_sys[0] in pa_leaves) else pa_leaves[0]
                    leaf2 = next((v for v in reversed(vis_tools or vis_leaves) if v != leaf1), None)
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
                    leaf = vis_tools[-1] if vis_tools else vis_leaves[-1]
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
            else:
                last_ln = proc.stdout.strip().splitlines()[-1]
                print(f"  validate_output.py ({bp.name}): {last_ln}")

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
    blind_master_path = BATCH_RUN_DIR / "module_c_blind_input.json"

    print("\n=== 2. CHECK 1 & 2a: VERBATIM TARGETS, 0 DUPLICATES, & STRICT TITO PREFIX ===")
    s_errs = verify_structural_and_tito(master)
    print(f"  Structural/TITO errors: {len(s_errs)}")
    for e in s_errs[:20]:
        print("   -", e)

    print("\n=== 3. CHECK 3: ZERO-LEAKAGE AUDIT ===")
    l_errs = verify_zero_leakage(BATCH_RUN_DIR, META_PATH)
    print(f"  Zero-leakage errors: {len(l_errs)}")
    for e in l_errs[:20]:
        print("   -", e)

    print("\n=== 4. CHECK 2b & 4: VALIDATE_OUTPUT.PY (ALL 10 BATCHES + FULL) & SCORE_MODULE_A.PY ===")
    v_errs = run_validator_dry_runs(batch_paths, blind_master_path)
    print(f"  Dry-run validator errors: {len(v_errs)}")
    for e in v_errs[:20]:
        print("   -", e)

    # Exact partition completeness verification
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
    print("\nOVERALL VALIDATION: ALL 4 MANDATORY CHECKS PASSED WITH 0 ERRORS!")


if __name__ == "__main__":
    main()
