# Naive LLM Prompting Baseline Report (`Prompt-Direct` & `Prompt-Recursive`, `Qwen2.5-7B-Instruct`, 650 Targets)

**Completion Date**: 2026-12-29  
**Backbone**: Local `/data1/zzx/Harness-RL-MemE-search-20260910/models/Qwen2.5-7B-Instruct` (`Qwen3-8B` text checkpoint not present locally on `245`; no weights downloaded per tight-disk safety policy)  
**Hardware & Integrity**: Server `245` **GPU 3 ONLY** (`NVIDIA A800-SXM4-80GB`), vLLM `0.11.0` (`bfloat16`, FlashAttention-2, `enable_prefix_caching=True`, `enforce_eager=True`, greedy `temperature=0.0`, `max_new_tokens=128`). Two-engine RoPE parity: **Engine 1** Native RoPE (`max_model_len=32,768`) for all `<= 32.2K`-token prompts (`1,194` prompts); **Engine 2** YaRN `4.0×` (`max_model_len=98,304`, `original_max_position_embeddings=32,768`) for `> 32.2K` prompts up to `87,261` tokens (`559` prompts). **`0` OOM fallbacks**, **`0` missing predictions**, bit-identical `model.layers.0.self_attn.o_proj.weight` SHA-256 before & after (`1433c2fedec7a47a940f764f9436c68c822c1f67e8819f09ee457ee9c1822b29`).  
**Authoritative Synced Artifacts (`243`, `yangzb` read-only ACL verified)**:
- Scoreboard: `243:/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/scores/prompt_baseline_q25_650_scoreboard.json`
- Predictions (`36` files = `6` datasets × `6` variants): `243:/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/predictions/prompt_qwen25_*_preds.json`

---

## 1. Fair Zero-Leakage Prompting Protocol

All 650 targets across the 6 frozen gold datasets (`GenMem-100` / `GenMem-Blind`, `DR2-100`, `WideSearch-80`, `ModuleB-150`, `ModuleC-120`, `ModuleD-100`) are evaluated with canonical `score_module_a.py` (`DR2-100` `[S#]` / `(m#)` citation tags stripped at inference time on both target claims and intermediate assistant units).

1. **`Prompt-Direct` (Single-Call Native Prompting)**: Presents ONLY the visible input units of call $d$ in chronological order (`[unit_id] (role): <text>`) followed by target claim $c$, requesting strict JSON `{"sources": ["unit_id_1", ...]}` (up to 5 valid visible IDs ordered by importance, or `[]` if unsupported). Parsed via JSON-first + boundary-safe regex fallback. Evaluated as:
   - `prompt_direct_top5` (ungated, `is_supported=True`, apples-to-apples with `BM25 / DFAMS / ContextCite / AT2 / FlashTrace / MemoryFlow` `flat_top5`),
   - `prompt_direct_gated` (`is_supported = len(valid_ids) > 0`, evaluating native LLM abstention UR/FA),
   - `prompt_direct_leaf_top5` (diagnostic: filtering Depth-0 predictions to `tool_return`/`user_query` leaves only).
2. **`Prompt-Recursive` (Multi-Call Recursive Prompting — "Prompt + Cross-Call")**: BFS starting from `Prompt-Direct`'s valid IDs (`max_depth=6`, `max_expansions=20` per target, each intermediate assistant unit expanded at most once, prompt results cached by `(dataset, trajectory_id, call_id, unit_id)`). Leaves (`tool_return`, `user_query`) accumulate additive rank-decay weights `path_w / (rank + 1)`; intermediate `assistant` units with an earlier originating call $\kappa(M)$ are recursively prompted on call $\kappa(M)$. Evaluated as `prompt_recursive_top5` (capped at 5 leaves), `prompt_recursive_nat` (up to 10 leaves), and `prompt_recursive_gated` (`is_supported = len(leaves) > 0`), all emitting full `intermediate_predicted_hops`.

---

## 2. Main 6-Subset Leak-Free Scoreboard (650 Targets, Canonical `score_module_a.py`)

| Method (`Qwen2.5-7B-Instruct`) | Variant | GenMem-B | DR2-100 | WS-80 | ModB-150 | ModC-120 | ModD-100 | **6-DS Macro F1** | **P / R** | **C@10** (`1s/2s/3+s`) | **Hop F1** | **PathC** | **Time (s)** | **Peak VRAM** |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|---:|---:|---:|
| **Prompt-Direct** (Single-Call) | `prompt_direct_top5` | 22.07% | 8.55% | 20.09% | 14.86% | 4.32% | 14.91% | **14.13%** | 12.73 / 19.77 | 12.54% (`24.5/14.4/0.0`) | 0.00% | 0.00% | 991.1s | 70.52 GiB |
| **Prompt-Direct** (Gated `[]`) | `prompt_direct_gated` | 22.07% | 8.55% | 20.09% | 14.86% | 4.32% | 14.91% | **14.13%** | 12.73 / 19.77 | 12.54% (`24.5/14.4/0.0`) | 0.00% | 0.00% | 991.1s | 70.52 GiB |
| **Prompt-Direct** (Leaf-Filtered) | `prompt_direct_leaf_top5` | 22.07% | 9.96% | 22.97% | 17.54% | 4.48% | 15.24% | **15.38%** | 15.12 / 19.77 | 12.54% (`24.5/14.4/0.0`) | 0.00% | 0.00% | 991.1s | 70.52 GiB |
| **Prompt-Recursive** (BFS Top-5) | `prompt_recursive_top5` | 23.97% | 7.34% | 22.52% | 18.05% | 4.32% | 15.22% | **15.24%** | 13.81 / 21.67 | 13.77% (`26.3/15.1/0.0`) | **8.79%** | **10.89%** | 1,687.9s | 70.52 GiB |
| **Prompt-Recursive** (BFS Nat@10) | `prompt_recursive_nat` | 24.10% | 7.54% | 22.16% | 17.49% | 4.41% | 15.10% | **15.13%** | 13.59 / 22.29 | 13.91% (`26.3/15.7/0.0`) | **8.79%** | **10.89%** | 1,687.9s | 70.52 GiB |
| **Prompt-Recursive** (Gated `[]`) | `prompt_recursive_gated` | 23.97% | 7.34% | 22.52% | 18.05% | 4.32% | 15.22% | **15.24%** | 13.81 / 21.67 | 13.77% (`26.3/15.1/0.0`) | **8.79%** | **10.89%** | 1,687.9s | 70.52 GiB |
| *Ref:* BM25 (CPU) | `flat_top5` | 42.63% | 35.73% | 38.51% | 28.21% | 28.17% | 32.55% | **34.30%** | 26.35 / 63.40 | 48.30% | — | — | 26.6s | 0.00 GiB |
| *Ref:* BM25 + M2 Forest (CPU) | `forest_nat` | 44.85% | 42.63% | 46.63% | 31.17% | 28.71% | 27.52% | **36.92%** | 31.50 / 56.71 | 40.37% | 12.46% | — | 26.6s | 0.00 GiB |
| *Ref:* FlashTrace + M2 (Q2.5-7B) | `forest_nat` | 44.55% | 61.49% | 47.69% | 43.48% | 31.90% | 53.52% | **47.10%** | 39.83 / 72.78 | 57.28% | 15.48% | — | 13,000.8s | 38.84 GiB |
| *Ref:* AT2 + M2 (Q2.5-7B) | `forest_nat` | 48.29% | 64.51% | 72.23% | 43.32% | 29.99% | 51.66% | **51.67%** | 46.66 / 68.39 | 51.20% | 15.24% | — | 5,044.6s | 23.82 GiB |
| *Ref:* **MemoryFlow (Ours, Q2.5-7B)** | `flat_top5` | 42.52% | 47.94% | 39.61% | 40.43% | 37.25% | 52.65% | **43.40%** | 34.58 / 75.97 | 60.44% | 0.00% | 0.00% | 1,810.0s | 23.84 GiB |
| *Ref:* **MemoryFlow (Ours, Q2.5-7B)** | `forest_nat` | **50.78%** | **63.26%** | **69.76%** | **51.47%** | **35.30%** | **72.93%** | **57.25%** | 54.95 / 71.61 | 53.14% | **28.32%** | **51.62%** | 1,810.0s | 23.84 GiB |

*Full-650 (`GenMem-100` instead of `GenMem-Blind`) 6-DS Macro F1*: `prompt_direct_top5` = `14.59%` (`GenMem-100 = 24.82%`), `prompt_recursive_top5` = `15.53%` (`GenMem-100 = 25.76%`), `prompt_recursive_nat` = `15.42%` (`GenMem-100 = 25.83%`).  
*`ModuleC-120` Subdomains (`prompt_direct_top5` / `prompt_recursive_top5`)*: `NBA CBA = 11.75% / 11.75%`, `CLAUSE Legal = 2.18% / 2.18%`, `FinAuditing XBRL = 1.00% / 1.00%`.

---

## 3. 9-Task Breakdown (Matching Draft Main Table 1)

| Method (`Qwen2.5-7B-Instruct`) | QA (GM-B) | Deep Res. (DR2) | Wide Search (WS-80) | DRBench | BC-Plus | SWE-agent | SWE-Pro | τ² | TAC | **9-Task Avg** |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prompt-Direct** (`top5` / `gated`) | 22.07% | 8.55% | 20.09% | 15.03% | 14.31% | 14.15% | 8.91% | 16.09% | 18.56% | **15.31%** |
| **Prompt-Direct** (`leaf_top5`) | 22.07% | 9.96% | 22.97% | 15.42% | 14.31% | 14.67% | 12.16% | 19.20% | 22.44% | **17.02%** |
| **Prompt-Recursive** (`top5` / `gated`) | 23.97% | 7.34% | 22.52% | 15.40% | 14.31% | 14.15% | 7.40% | 17.83% | 30.75% | **17.07%** |
| **Prompt-Recursive** (`nat@10`) | 24.10% | 7.54% | 22.16% | 15.25% | 14.31% | 14.15% | 6.64% | 16.29% | 31.14% | **16.84%** |
| *Ref:* BM25 + M2 Forest (CPU) | 44.85% | 42.63% | 46.63% | 24.63% | 42.20% | 32.53% | 20.94% | 28.62% | 41.35% | **36.04%** |
| *Ref:* FlashTrace + M2 (Q2.5-7B) | 44.55% | 61.49% | 47.69% | 54.65% | 47.78% | 48.97% | 31.08% | 39.45% | 53.13% | **47.64%** |
| *Ref:* AT2 + M2 (Q2.5-7B) | 48.29% | 64.51% | 72.23% | 49.23% | 64.00% | 53.96% | 20.24% | 44.14% | 49.29% | **51.77%** |
| *Ref:* **MemoryFlow (Ours, Q2.5-7B)** | **50.78%** | **63.26%** | **69.76%** | **73.02%** | **72.45%** | **59.71%** | **40.04%** | **47.19%** | **57.88%** | **59.34%** |

---

## 4. Native Abstention & Failure-Mode Diagnostics

1. **Catastrophic Long-Context & Multi-Source Collapse (`0.0%` 3+-Source Completeness)**:
   - Across all 6 datasets, **both `Prompt-Direct` (`14.13%`) and `Prompt-Recursive` (`15.24%`) achieve `0.0%` 3+-source C@10**, trailing `MemoryFlow (Q2.5-7B)` by **`-43.12 pp`** (Direct) and **`-42.01 pp`** (Recursive) on 6-DS Macro F1 (`-44.03 pp` / `-42.27 pp` on 9-Task Avg), and even trailing CPU `BM25` (`34.30%` / `36.92%`) by `> 20 pp`.
   - Performance collapses most severely on long-context multi-hop and dense-evidence regimes: `ModuleC-120` (`4.32%` F1; `FinAuditing XBRL = 1.00%`, `CLAUSE Legal = 2.18%`), `DR2-100` (`8.55%` Direct → **`7.34%`** Recursive), and `SWE-Pro` (`8.91%` → `7.40%`).
2. **Why Naive Recursive Prompting Fails to Fix Provenance Collapse**:
   - Even with `1,103` additional recursive LLM calls (`1,753` total unique prompts; `28.46%` of targets expanded, avg `1.83` expansions/target, avg max depth `0.56`), `Prompt-Recursive` gains only **`+1.11 pp`** 6-DS Macro F1 (`14.13% → 15.24%`), **`8.79%`** Hop F1 (vs. MemoryFlow `28.32%`), and **`10.89%`** Path Completeness (vs. MemoryFlow `51.62%`).
   - On `DR2-100`, `61/100` targets trigger `608` recursive expansions (`586.4s` extra compute — `84.2%` of all recursive runtime), yet F1 **degrades** (`8.55% → 7.34%`, `Hop F1 = 2.51%`) as lost-in-the-middle errors and hallucinated IDs compound across hops. Only short/clean enterprise traces (`TAC`: `18.56% → 30.75%`) see noticeable recursive gains.
3. **JSON Drift & Hallucinated Unit IDs**:
   - Overall JSON parse rate across all `1,753` unique prompts is **`97.09%`** (`95.08%` on the 650 Direct prompts), but drops to **`62.5%` (`50/80`) on bilingual `WideSearch-80`** (requiring regex fallback on 30 targets).
   - **`9.94%`** of all emitted IDs (`614 / 6,179`) are **hallucinated / non-visible IDs** (`7.95%` on Direct; `15.23%` of all prompts and `14.77%` of Direct targets emit ≥1 invalid ID, peaking at `25/80 = 31.3%` on `WideSearch-80` and `21/100 = 21.0%` on `DR2-100`).
   - In Direct mode, `20.26%` of valid cited IDs are intermediate `assistant` units (`52.5%` on `DR2-100`), confirming single-call prompting frequently stops at intermediate summaries; yet even stripping non-leaf IDs (`prompt_direct_leaf_top5`) raises 6-DS F1 to only `15.38%`.
4. **Inability to Self-Abstain on Unsupported Claims (`WideSearch-80`)**:
   - Despite explicit instructions to output `{"sources": []}` when unsupported, `prompt_direct_gated` / `prompt_recursive_gated` achieve only **`UR = 7.0%`** (`FA = 2.7%`, `Acc = 48.75%`, `κ = 0.040`, `Overall All-80 F1 = 13.04% / 14.17%`) on `WideSearch-80` (`53.75%` unsupported) — fabricating citations on **`93.0%`** of unsupported claims (6-DS macro `UR = 10.9%`, `FA = 5.6%–6.0%`).
5. **Compute & Memory Efficiency**:
   - Even with vLLM continuous batching + FlashAttention-2 + automatic prefix caching, `Prompt-Direct` takes **`991.1s` (`16.52 min`)** and `Prompt-Recursive` takes **`1,687.9s` (`28.13 min`)** at **`70.52 GiB` peak VRAM** (`2.96×` MemoryFlow's `23.84 GiB`), comparable in total latency to MemoryFlow's full-DAG `1,810.0s` while scoring **`-42.01 pp`** lower.

---

## 5. Post-Run GPU, Disk & Weight-Integrity Audit (`245`)

- **Weight Integrity**: `model.layers.0.self_attn.o_proj.weight` SHA-256 identical pre/post (`1433c2fedec7a47a...`).
- **GPU 3 Release**: `nvidia-smi -i 3` verified **`1 MiB / 81,920 MiB used` (`81,222 MiB` free), `0%` GPU util, `0` compute processes**.
- **Disk Cleanup**: Deleted all copied gold datasets (`~/mf_prompt_baseline_20261229/data/`) and sync tarball (`outputs_sync.tar.gz`). Workspace reduced to **`2.3 MB`**; `245` disk cleanly restored (`8.1 GiB` free on `/`, `11 GiB` free on `/data1`).
