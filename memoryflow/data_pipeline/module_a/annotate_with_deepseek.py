#!/usr/bin/env python3
"""
Batch DeepSeek-assisted provenance annotation script for MemoryFlow Module A.

Features:
  - OpenAI-compatible Chat Completions client (stdlib urllib; zero third-party deps).
  - Reads `DEEPSEEK_API_KEY` from environment (or `--api-key`).
  - Automatically loads System/User Prompt templates from `ANNOTATION_SKILL.md`
    and real exemplars from `few_shot_examples.json`.
  - Supports `--mode intermediate_only` (preserve verified `final_labels`, trace
    missing `intermediate_labels` for `intermediate_pending` targets) and
    `--mode full` (annotate both `intermediate_labels` and `final_labels`).
  - Batching (1-3 targets per trajectory request, truncated strictly at max target
    call to prevent future leakage and cut token usage).
  - Crash-safe JSONL checkpointing with `--resume`, `--limit`, and `--dry-run`.
  - Built-in per-target structural, visibility & leaf-purity validation via
    `score_module_a.validate_gold_dataset()`.
  - Merges completed annotations back into a valid `memoryflow.module_a.v1` JSON.

Examples:
  # 1. Dry-run (no API key needed) — inspect exact request payloads & token/cost estimate:
  python annotate_with_deepseek.py --input genmem_100_targets.json --mode intermediate_only --dry-run

  # 2. Smoke-test 2 batches with DeepSeek API:
  set DEEPSEEK_API_KEY=sk-...
  python annotate_with_deepseek.py --input genmem_100_targets.json --mode intermediate_only --limit 2 --resume

  # 3. Full run on all 89 intermediate_pending targets (resumable):
  python annotate_with_deepseek.py --input genmem_100_targets.json --mode intermediate_only --model deepseek-reasoner --resume
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PIPELINE_DIR = SCRIPT_DIR.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from score_module_a import validate_gold_dataset  # noqa: E402

# Pricing reference (USD per 1M tokens, DeepSeek official public rates as reference estimates)
MODEL_PRICING_USD_PER_1M: Dict[str, Dict[str, float]] = {
    "deepseek-reasoner": {
        "input_cache_miss": 0.55,
        "input_cache_hit": 0.14,
        "output": 2.19,
    },
    "deepseek-chat": {
        "input_cache_miss": 0.27,
        "input_cache_hit": 0.07,
        "output": 1.10,
    },
}

FALLBACK_SYSTEM_PROMPT = """You are a provenance annotation expert for multi-step LLM Agent trajectories.
Given an input trajectory and target sentence(s), output BOTH:
1. `intermediate_labels`: step-by-step direct dependency hops tracing backward from each target sentence through intermediate assistant rewrites/summaries to leaf evidence, using only `visible_unit_ids` of each `dst_call_id`.
2. `final_labels`: minimal, sufficient sets of original leaf units (`tool_return` or `user_query` ONLY; never `intermediate_assistant`) that jointly entail the target sentence, listing all equivalent minimal combinations in `gold_source_sets` when a fact appears in multiple leaf units.

Rules:
- If any key factual claim in the target sentence has no support in prior visible context (parametric world knowledge, hallucination, or ungrounded extrapolation), set `is_supported: false`, fill `unsupported_reason`, set `intermediate_labels: []`, `final_labels.gold_source_sets: []`, `required_source_count: 0`, `source_bucket: "unsupported"`.
- Trivial arithmetic/date comparisons need no extra source, but every compared entity and value must be grounded.
- Output ONLY valid JSON matching the exact schema in the examples, using exact `unit_id`s from the input."""

FALLBACK_USER_PROMPT = """### Few-Shot Examples
{FEW_SHOT_JSON}

### Input Trajectory
{TARGET_TRAJECTORY_JSON}

### Target Unit(s) to Annotate
{TARGET_UNITS_JSON}

Return JSON strictly in the format:
{
  "trajectory_id": "<same as input>",
  "annotations": [ /* TargetAnnotation objects matching the examples above */ ]
}"""

INTERMEDIATE_ONLY_ADDENDUM = """

MODE = intermediate_only:
- Each target below ALREADY has human-verified `final_labels` (`is_supported: true` and verified leaf `gold_source_sets`).
- Keep `is_supported: true` and preserve the given `final_labels.gold_source_sets` unchanged unless you detect a blatant error (which you may note in `annotation_meta.notes` without breaking schema).
- Your primary task is to accurately construct `intermediate_labels`: trace backward hop-by-hop from `dst_unit_id` (`call_id`) through any intermediate assistant summaries/rewrites (`cXX.asst.sYY`) until every branch lands on the verified leaf units in `final_labels.gold_source_sets`.
- Prefix visibility rule: a hop at `dst_call_id = call_k` may ONLY reference units from `call_01..call_k` `new_context_units` and `call_01..call_{k-1}` `output_units` (never same-call or future `output_units`, never future `new_context_units`)."""


def load_prompts_from_skill(skill_path: pathlib.Path) -> Tuple[str, str]:
    """Extract System Prompt and User Prompt code blocks from ANNOTATION_SKILL.md."""
    if not skill_path.exists():
        return FALLBACK_SYSTEM_PROMPT, FALLBACK_USER_PROMPT
    text = skill_path.read_text(encoding="utf-8")
    sys_m = re.search(r"###\s*System Prompt\s*```(?:text)?\s*\n(.*?)\n```", text, re.DOTALL)
    usr_m = re.search(r"###\s*User Prompt\s*```(?:text)?\s*\n(.*?)\n```", text, re.DOTALL)
    sys_prompt = sys_m.group(1).strip() if sys_m else FALLBACK_SYSTEM_PROMPT
    usr_prompt = usr_m.group(1).strip() if usr_m else FALLBACK_USER_PROMPT
    return sys_prompt, usr_prompt


def compact_trajectory_for_prompt(traj: Dict[str, Any], max_step_index: Optional[int] = None) -> Dict[str, Any]:
    """
    Build a token-efficient prompt view of a trajectory:
      - Truncate calls strictly at `max_step_index` (no future calls leaked).
      - Omit redundant cumulative `visible_unit_ids` arrays (prefix visibility is deterministic
        from chronological `calls[]` order; full `visible_unit_ids` is enforced during validation).
      - Retain exact `call_id`, `step_index`, `unit_id`, `source_type`, `role`, and verbatim `text`.
    """
    compact_calls = []
    for c in traj.get("calls", []):
        if max_step_index is not None and c["step_index"] > max_step_index:
            break
        compact_calls.append(
            {
                "call_id": c["call_id"],
                "step_index": c["step_index"],
                "new_context_units": [
                    {
                        "unit_id": u["unit_id"],
                        "source_type": u["source_type"],
                        "text": u["text"],
                    }
                    for u in c.get("new_context_units", [])
                ],
                "output_units": [
                    {
                        "unit_id": u["unit_id"],
                        "source_type": u["source_type"],
                        "text": u["text"],
                    }
                    for u in c.get("output_units", [])
                ],
            }
        )
    return {
        "trajectory_id": traj["trajectory_id"],
        "source_domain": traj.get("source_domain", "genmem"),
        "sub_dataset": traj.get("sub_dataset"),
        "query": traj.get("query", ""),
        "visibility_rule": "Prefix visibility: call_k can cite any unit in call_01..call_k new_context_units and call_01..call_{k-1} output_units.",
        "calls": compact_calls,
    }


def compact_few_shot_for_prompt(few_shot_data: Dict[str, Any]) -> Dict[str, Any]:
    """Compact few_shot_examples.json by stripping redundant visible_unit_ids arrays while keeping all labels verbatim."""
    out_trajs = []
    for tr in few_shot_data.get("trajectories", []):
        ct = compact_trajectory_for_prompt(tr)
        ct["targets"] = tr.get("targets", [])
        out_trajs.append(ct)
    return {
        "schema_version": few_shot_data.get("schema_version", "memoryflow.module_a.v1"),
        "trajectories": out_trajs,
    }


def estimate_tokens(text: str) -> int:
    """
    Conservative token estimator (~3.7 chars/token for English/JSON mixed with unit IDs).
    """
    if not text:
        return 0
    # Count non-ASCII (CJK) at ~1.5 tokens/char and ASCII at ~1 token per 3.7 chars
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_chars = len(text) - non_ascii
    return int(round(ascii_chars / 3.7 + non_ascii * 1.5))


def build_target_prompt_items(targets: Sequence[Dict[str, Any]], mode: str) -> List[Dict[str, Any]]:
    items = []
    for t in targets:
        item: Dict[str, Any] = {
            "target_id": t["target_id"],
            "call_id": t["call_id"],
            "unit_id": t["unit_id"],
            "text": t["text"],
            "target_role": t.get("target_role", "final_response"),
        }
        if mode == "intermediate_only" and "final_labels" in t:
            item["verified_final_labels"] = t["final_labels"]
        items.append(item)
    return items


def build_messages(
    system_prompt: str,
    user_template: str,
    few_shot_json_str: str,
    traj: Dict[str, Any],
    batch_targets: Sequence[Dict[str, Any]],
    mode: str,
) -> List[Dict[str, str]]:
    call_step_map = {c["call_id"]: c["step_index"] for c in traj.get("calls", [])}
    max_step = max(call_step_map[t["call_id"]] for t in batch_targets)
    compact_traj = compact_trajectory_for_prompt(traj, max_step_index=max_step)
    target_items = build_target_prompt_items(batch_targets, mode=mode)

    sys_content = system_prompt
    if mode == "intermediate_only":
        sys_content = system_prompt + INTERMEDIATE_ONLY_ADDENDUM

    usr_content = (
        user_template.replace("{FEW_SHOT_JSON}", few_shot_json_str)
        .replace("{TARGET_TRAJECTORY_JSON}", json.dumps(compact_traj, ensure_ascii=False, indent=2))
        .replace("{TARGET_UNITS_JSON}", json.dumps(target_items, ensure_ascii=False, indent=2))
    )
    return [
        {"role": "system", "content": sys_content},
        {"role": "user", "content": usr_content},
    ]


def extract_json_payload(raw_text: str) -> Dict[str, Any]:
    """Robustly parse JSON object from LLM response (handles ```json fences)."""
    txt = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*\n(.*?)\n```", txt, re.DOTALL)
    if fence:
        txt = fence.group(1).strip()
    # Find outermost {...}
    start = txt.find("{")
    end = txt.rfind("}")
    if start >= 0 and end > start:
        txt = txt[start : end + 1]
    return json.loads(txt)


def call_openai_compatible_chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout_sec: int = 180,
    max_retries: int = 3,
) -> Tuple[str, Dict[str, Any]]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    # deepseek-reasoner ignores or rejects some sampling params; deepseek-chat supports temperature & json_object
    if "reasoner" not in model.lower():
        payload["temperature"] = temperature
        payload["response_format"] = {"type": "json_object"}

    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
            choice = resp_data["choices"][0]["message"]
            content = choice.get("content") or ""
            usage = resp_data.get("usage", {})
            return content, usage
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError):
                err_body = exc.read().decode("utf-8", errors="ignore")[:400]
                print(f"  [Attempt {attempt}/{max_retries}] HTTP {exc.code}: {err_body}", file=sys.stderr)
            else:
                print(f"  [Attempt {attempt}/{max_retries}] Error: {exc}", file=sys.stderr)
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 15))
    raise RuntimeError(f"API call failed after {max_retries} attempts: {last_err}")


def validate_single_target_annotation(
    traj: Dict[str, Any], annotated_target: Dict[str, Any]
) -> List[str]:
    """Validate one annotated target against the full trajectory using score_module_a.py."""
    mini_dataset = {
        "schema_version": "memoryflow.module_a.v1",
        "trajectories": [
            {
                **{k: v for k, v in traj.items() if k != "targets"},
                "targets": [annotated_target],
            }
        ],
    }
    return validate_gold_dataset(mini_dataset)


def merge_annotation_onto_target(
    orig_target: Dict[str, Any],
    pred_ann: Dict[str, Any],
    mode: str,
    model_name: str,
) -> Dict[str, Any]:
    merged = copy.deepcopy(orig_target)
    if mode == "intermediate_only":
        merged["intermediate_labels"] = pred_ann.get("intermediate_labels", [])
        meta = merged.setdefault("annotation_meta", {})
        meta["intermediate_annotator"] = model_name
        meta["intermediate_status"] = "deepseek_draft"
        meta["review_status"] = "draft"
        if pred_ann.get("annotation_meta", {}).get("notes"):
            prev = meta.get("notes", "")
            extra = pred_ann["annotation_meta"]["notes"]
            meta["notes"] = f"{prev} | [DeepSeek] {extra}".strip(" |")
    else:
        for key in (
            "target_role",
            "strata",
            "is_supported",
            "unsupported_reason",
            "intermediate_labels",
            "final_labels",
        ):
            if key in pred_ann:
                merged[key] = pred_ann[key]
        meta = merged.setdefault("annotation_meta", {})
        meta["annotator"] = model_name
        meta["review_status"] = "draft"
        meta["intermediate_status"] = (
            "deepseek_draft" if merged.get("is_supported") else "not_applicable_unsupported"
        )
    return merged


def select_batches(
    data: Dict[str, Any],
    mode: str,
    completed_ids: Set[str],
    batch_size: int,
) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    batches: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
    for traj in data.get("trajectories", []):
        pending: List[Dict[str, Any]] = []
        for t in traj.get("targets", []):
            tid = t["target_id"]
            if tid in completed_ids:
                continue
            if mode == "intermediate_only":
                if not t.get("is_supported", False):
                    continue
                istatus = t.get("annotation_meta", {}).get("intermediate_status")
                if istatus == "human_verified" or (t.get("intermediate_labels") and istatus != "intermediate_pending"):
                    continue
            pending.append(t)
        for i in range(0, len(pending), batch_size):
            batches.append((traj, pending[i : i + batch_size]))
    return batches


def load_completed_jsonl(path: pathlib.Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tid = row.get("target_id")
            if tid and row.get("status") in ("ok", "validation_failed"):
                done[tid] = row
    return done


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch DeepSeek provenance annotator for MemoryFlow Module A."
    )
    parser.add_argument(
        "--input",
        type=pathlib.Path,
        default=SCRIPT_DIR / "genmem_100_targets.json",
        help="Input dataset JSON in memoryflow.module_a.v1 format.",
    )
    parser.add_argument(
        "--skill-md",
        type=pathlib.Path,
        default=PIPELINE_DIR / "ANNOTATION_SKILL.md",
        help="Path to ANNOTATION_SKILL.md (source of System & User prompts).",
    )
    parser.add_argument(
        "--few-shot",
        type=pathlib.Path,
        default=PIPELINE_DIR / "few_shot_examples.json",
        help="Path to few_shot_examples.json.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=pathlib.Path,
        default=SCRIPT_DIR / "deepseek_annotations.jsonl",
        help="Checkpoint JSONL file storing per-target outputs & validation results.",
    )
    parser.add_argument(
        "--output-merged",
        type=pathlib.Path,
        default=SCRIPT_DIR / "genmem_100_targets_deepseek_draft.json",
        help="Merged memoryflow.module_a.v1 output JSON after batch run.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        help="OpenAI-compatible API base URL (default: https://api.deepseek.com/v1).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key (defaults to env DEEPSEEK_API_KEY).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="deepseek-reasoner",
        help="Model name (default: deepseek-reasoner; also supports deepseek-chat).",
    )
    parser.add_argument(
        "--mode",
        choices=["intermediate_only", "full"],
        default="intermediate_only",
        help="intermediate_only: fill intermediate_labels for pending supported targets; full: annotate both layers.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Targets per trajectory API call (1-3 recommended; default: 2).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for non-reasoner models (default: 0.0).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Max completion tokens per API call (default: 4096).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of API batches to execute.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip target_ids already recorded in --output-jsonl.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Construct real API payloads without network calls; print token & cost summary.",
    )
    parser.add_argument(
        "--dry-run-report",
        type=pathlib.Path,
        default=SCRIPT_DIR / "deepseek_dry_run_report.json",
        help="Where to write dry-run cost & sample request report.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    data = json.loads(args.input.read_text(encoding="utf-8"))
    system_prompt, user_template = load_prompts_from_skill(args.skill_md)
    few_shot_raw = json.loads(args.few_shot.read_text(encoding="utf-8"))
    few_shot_compact = compact_few_shot_for_prompt(few_shot_raw)
    few_shot_json_str = json.dumps(few_shot_compact, ensure_ascii=False, indent=2)

    completed_map = load_completed_jsonl(args.output_jsonl) if args.resume else {}
    completed_ids = set(completed_map.keys())

    batches = select_batches(data, mode=args.mode, completed_ids=completed_ids, batch_size=args.batch_size)
    if args.limit is not None:
        batches = batches[: args.limit]

    total_targets_in_run = sum(len(b[1]) for b in batches)
    print(
        f"[Config] input={args.input.name} | mode={args.mode} | model={args.model} | "
        f"batches={len(batches)} | targets_to_annotate={total_targets_in_run} | "
        f"already_done={len(completed_ids)} | dry_run={args.dry_run}"
    )

    if args.dry_run:
        prompt_tokens_list: List[int] = []
        shared_prefix_tokens = estimate_tokens(system_prompt + INTERMEDIATE_ONLY_ADDENDUM + few_shot_json_str)
        est_output_per_target = 650 if "reasoner" in args.model.lower() else 350
        sample_request: Optional[Dict[str, Any]] = None

        for idx, (traj, b_targets) in enumerate(batches):
            msgs = build_messages(
                system_prompt=system_prompt,
                user_template=user_template,
                few_shot_json_str=few_shot_json_str,
                traj=traj,
                batch_targets=b_targets,
                mode=args.mode,
            )
            ptok = sum(estimate_tokens(m["content"]) for m in msgs)
            prompt_tokens_list.append(ptok)
            if idx == 0:
                sample_request = {
                    "endpoint": args.base_url.rstrip("/") + "/chat/completions",
                    "model": args.model,
                    "trajectory_id": traj["trajectory_id"],
                    "target_ids": [t["target_id"] for t in b_targets],
                    "estimated_prompt_tokens": ptok,
                    "system_prompt_chars": len(msgs[0]["content"]),
                    "user_prompt_chars": len(msgs[1]["content"]),
                    "system_prompt_preview": msgs[0]["content"][:400],
                    "user_prompt_tail_preview": msgs[1]["content"][-600:],
                }

        total_in = sum(prompt_tokens_list)
        # First call pays cache-miss on shared prefix; subsequent calls benefit from DeepSeek automatic prefix caching
        cache_hit_in = max(0, len(batches) - 1) * shared_prefix_tokens
        cache_miss_in = max(0, total_in - cache_hit_in)
        total_out_reasoner = total_targets_in_run * 900  # includes CoT reasoning + JSON
        total_out_chat = total_targets_in_run * 350

        cost_estimates: Dict[str, Any] = {}
        for mname, p in MODEL_PRICING_USD_PER_1M.items():
            out_tok = total_out_reasoner if "reasoner" in mname else total_out_chat
            no_cache_usd = (total_in / 1e6) * p["input_cache_miss"] + (out_tok / 1e6) * p["output"]
            with_cache_usd = (
                (cache_miss_in / 1e6) * p["input_cache_miss"]
                + (cache_hit_in / 1e6) * p["input_cache_hit"]
                + (out_tok / 1e6) * p["output"]
            )
            cost_estimates[mname] = {
                "estimated_input_tokens": total_in,
                "estimated_cache_hit_input_tokens": cache_hit_in,
                "estimated_output_tokens": out_tok,
                "estimated_cost_usd_no_cache": round(no_cache_usd, 4),
                "estimated_cost_usd_with_prefix_cache": round(with_cache_usd, 4),
            }

        report = {
            "mode": args.mode,
            "input": str(args.input),
            "batch_size": args.batch_size,
            "total_batches": len(batches),
            "total_targets_to_annotate": total_targets_in_run,
            "shared_few_shot_prefix_tokens": shared_prefix_tokens,
            "prompt_tokens_per_batch": {
                "min": min(prompt_tokens_list) if prompt_tokens_list else 0,
                "mean": round(total_in / len(prompt_tokens_list), 1) if prompt_tokens_list else 0,
                "max": max(prompt_tokens_list) if prompt_tokens_list else 0,
                "total": total_in,
            },
            "cost_estimates_usd": cost_estimates,
            "sample_request": sample_request,
        }
        args.dry_run_report.parent.mkdir(parents=True, exist_ok=True)
        args.dry_run_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"\n[Dry-Run] Saved report to: {args.dry_run_report}")
        return 0

    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print(
            "Error: DEEPSEEK_API_KEY environment variable (or --api-key) is required unless --dry-run is set.",
            file=sys.stderr,
        )
        return 2

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    ok_cnt = 0
    val_fail_cnt = 0
    err_cnt = 0

    with args.output_jsonl.open("a", encoding="utf-8") as fout:
        for b_idx, (traj, b_targets) in enumerate(batches, start=1):
            tids = [t["target_id"] for t in b_targets]
            print(f"[{b_idx}/{len(batches)}] {traj['trajectory_id']} -> {tids}")
            msgs = build_messages(
                system_prompt=system_prompt,
                user_template=user_template,
                few_shot_json_str=few_shot_json_str,
                traj=traj,
                batch_targets=b_targets,
                mode=args.mode,
            )
            try:
                raw_reply, usage = call_openai_compatible_chat(
                    base_url=args.base_url,
                    api_key=api_key,
                    model=args.model,
                    messages=msgs,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
                parsed = extract_json_payload(raw_reply)
                anns = parsed.get("annotations", [])
                ann_by_tid = {a.get("target_id"): a for a in anns if isinstance(a, dict)}

                for orig_t in b_targets:
                    tid = orig_t["target_id"]
                    pred_ann = ann_by_tid.get(tid)
                    if pred_ann is None:
                        rec = {
                            "target_id": tid,
                            "trajectory_id": traj["trajectory_id"],
                            "status": "missing_in_reply",
                            "validation_errors": ["Target missing from model JSON reply."],
                            "usage": usage,
                        }
                        err_cnt += 1
                    else:
                        merged_t = merge_annotation_onto_target(
                            orig_t, pred_ann, mode=args.mode, model_name=args.model
                        )
                        v_errs = validate_single_target_annotation(traj, merged_t)
                        status = "ok" if not v_errs else "validation_failed"
                        if v_errs:
                            val_fail_cnt += 1
                        else:
                            ok_cnt += 1
                        rec = {
                            "target_id": tid,
                            "trajectory_id": traj["trajectory_id"],
                            "status": status,
                            "validation_errors": v_errs,
                            "annotated_target": merged_t,
                            "usage": usage,
                        }
                        completed_map[tid] = rec
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
            except Exception as exc:
                print(f"  [ERROR] Batch failed: {exc}", file=sys.stderr)
                for orig_t in b_targets:
                    err_cnt += 1
                    rec = {
                        "target_id": orig_t["target_id"],
                        "trajectory_id": traj["trajectory_id"],
                        "status": "api_error",
                        "error": str(exc),
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()

    # Merge all valid completed records into output_merged JSON
    merged_dataset = copy.deepcopy(data)
    applied = 0
    for traj in merged_dataset.get("trajectories", []):
        for i, t in enumerate(traj.get("targets", [])):
            rec = completed_map.get(t["target_id"])
            if rec and rec.get("status") == "ok" and "annotated_target" in rec:
                traj["targets"][i] = rec["annotated_target"]
                applied += 1

    merged_errs = validate_gold_dataset(merged_dataset)
    args.output_merged.write_text(
        json.dumps(merged_dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"\n[Done] ok={ok_cnt}, validation_failed={val_fail_cnt}, api_or_parse_errors={err_cnt} | "
        f"merged_applied={applied} | merged_validation_errors={len(merged_errs)}"
    )
    print(f"  JSONL checkpoint: {args.output_jsonl}")
    print(f"  Merged dataset:   {args.output_merged}")
    return 0 if not merged_errs else 1


if __name__ == "__main__":
    raise SystemExit(main())
