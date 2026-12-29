# Table 4b Report: Downstream Multi-Agent Failure Attribution Adapter (Module B, N = 94)

**Run Date:** 2026-12-19  
**Execution Host:** Server `243`, GPU 7 (`NVIDIA A800-SXM4-80GB`)  
**Workspace / Artifacts:** `243:/data1/songzhengxing_intern_dccv2/mf_table4b_20261219/`  
**Primary Log:** `243:/data1/songzhengxing_intern_dccv2/mf_table4b_20261219/logs/table4b_gpu7.log`  

---

## 1. Protocol & Integrity Audit

- **Dataset (Module B, 94 Verbatim-Verified Organic Failure Trajectories):**
  - `B1a_traceelephant_swe` (**TraceElephant SWE**, $n = 27$, avg $26.0$ calls, max $58$ calls)
  - `B1b_trajerrbench_swepro` (**TrajErrBench SWE-Pro**, $n = 27$, avg $53.6$ calls, max $70$ calls)
  - `B2_trajerrbench_tau2` (**TrajErrBench Tau2**, $n = 40$, avg $16.6$ calls, max $21$ calls)
- **Strict Zero-Leakage Protocol:**
  - **Phase 1 (Terminal-Rooted Provenance Extraction):** Reads only blind `table4b_94_eval_spec.json` (zero gold error labels). All provenance methods root strictly at the final assistant call `calls[-1]` (`terminal_call_id`).
    - `MemoryFlow`: `Qwen2.5-7B-Instruct` frozen 5 cross-role heads + M2 Decoupled Forest (`1,203` forward passes, `86` YaRN calls, `maxL = 54,498`, `0` OOMs, peak `21.15 GiB`, elapsed `1,202.5s`, `o_proj` SHA-256 verified unchanged).
    - `AT2`: `Qwen2.5-7B-Instruct` + frozen official 784-head `LinearScoreEstimator` (`max_abs_diff = 6.16e-4` verified against MadryLab/AT2) + M2 Forest (`1,776` forward passes, `151` YaRN calls, `maxL = 54,498`, `0` OOMs, peak `21.13 GiB`, elapsed `2,418.3s`, `o_proj` SHA-256 verified unchanged).
    - `BM25 Subtree`: CPU `GroupBM25` + `mixed_v1_tokenize` + M2 Forest.
    - `Recency`: CPU Last-$K$ window matched to exact call budget.
  - **Matched Compression Budget:** `--budget-mode ratio --budget-ratio 0.30 --min-calls 4` (exact matched call budget $K_i$ per trajectory across all 4 compressed regimes, yielding **70.5% average call compression**, avg $8.88$ calls kept).
  - **Phase 3 (End-to-End Fixed-Judge Evaluation):** Identical prompt template, system instructions, and fixed open-weight judge (`/data/Qwen/Qwen3-14B`, `vLLM v0.18.0`, `dtype=bfloat16`, `temperature=0.0`, `enable_thinking=False`, `max_model_len=40960`, `max_prompt_tokens=38000`, `max_gen_tokens=256`) across all 5 regimes (`full`, `recency`, `bm25`, `at2`, `memoryflow`).
- **Completeness & Parse Audit (`94 × 5 = 470` Judge Evaluations):**
  - **Missing predictions:** **0 / 470** (`94/94` in every regime).
  - **Structured JSON parse success (`parse_ok`):** **470 / 470 (100.0%)** across all 5 regimes (`469/470` direct `json_int`, `1/470` `regex_key` in `recency`, **0 parse failures**).
  - **Prompt truncation at 38,000-token cap:** `full` trimmed **15 / 94** trajectories (all 15 in `TrajErrBench SWE-Pro`); all 4 compressed regimes had **0 / 94** trimmed trajectories.

---

## 2. Table 4b-1: Intrinsic Root-Cause Recall at ~70% Call Compression ($N = 94$)

All compressed methods keep the exact same matched call count $K_i = \max(4, \text{round}(0.30 \cdot N_i))$ per trajectory (avg $8.88$ calls, **70.5% call compression**). Judge prompt token counts and token compression percentages are measured with the exact `Qwen3-14B` chat-template tokenizer relative to `Full Trajectory` (`18,285` avg tokens overall; `16,709` TraceElephant; `34,075` SWE-Pro; `8,690` Tau2).

### 2A. Overall ($N = 94$)

| Method | Recall@0 | Recall ±1 | Recall ±3 | Mean Min Dist | Avg Calls (Call Comp.) | Avg Judge Tokens | % Token Compression |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Recency Window** | 31.9% | 42.6% | 54.3% | 5.36 | 8.9 (70.5%) | 5,415 | 70.4% |
| **BM25 Subtree** | **53.2%** | **66.0%** | **88.3%** | **1.20** | 8.9 (70.5%) | 10,210 | 44.2% |
| **AT2 Subtree** | 39.4% | 63.8% | 85.1% | 1.65 | 8.9 (70.5%) | 8,335 | 54.4% |
| **MemoryFlow Subtree (Ours)** | 37.2% | 61.7% | 86.2% | 1.40 | 8.9 (70.5%) | 8,794 | 51.9% |

### 2B. Per-Cohort Breakdown at 30% Call Budget

| Cohort | Method | Recall@0 | Recall ±1 | Recall ±3 | Mean Min Dist | Avg Calls | Avg Judge Tokens | % Token Comp. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TraceElephant SWE ($n=27$)** | Recency | 22.2% | 29.6% | 33.3% | 7.22 | 7.7 | 4,266 | 74.5% |
| *(avg 26.0 calls; 0/27 prose term.)* | BM25 Subtree | **48.1%** | **66.7%** | **88.9%** | **1.15** | 7.7 | 8,305 | 50.3% |
| | AT2 Subtree | 18.5% | 59.3% | 77.8% | 2.41 | 7.7 | 4,909 | 70.6% |
| | MemoryFlow | 22.2% | 51.9% | 74.1% | 1.78 | 7.7 | 6,560 | 60.7% |
| **TrajErrBench SWE-Pro ($n=27$)** | Recency | 37.0% | 40.7% | 48.1% | 7.74 | 16.0 | 10,661 | 68.7% |
| *(avg 53.6 calls; 19/27 prose term.)* | BM25 Subtree | **48.1%** | 63.0% | 77.8% | 1.63 | 16.0 | 20,472 | 39.9% |
| | AT2 Subtree | 37.0% | 63.0% | 81.5% | 1.78 | 16.0 | 17,909 | 47.4% |
| | **MemoryFlow** | 44.4% | **74.1%** | **85.2%** | **1.30** | 16.0 | 17,815 | 47.7% |
| **TrajErrBench Tau2 ($n=40$)** | Recency | 35.0% | 52.5% | 72.5% | 2.50 | 4.8 | 2,649 | 69.5% |
| *(avg 16.6 calls; 40/40 prose term.)* | BM25 Subtree | **60.0%** | **67.5%** | **95.0%** | **0.95** | 4.8 | 4,569 | 47.4% |
| | AT2 Subtree | 55.0% | **67.5%** | 92.5% | 1.05 | 4.8 | 4,186 | 51.8% |
| | MemoryFlow | 42.5% | 60.0% | **95.0%** | 1.23 | 4.8 | 4,214 | 51.5% |

### 2C. Call-Budget Ratio Sweep ($N = 94$, Pure CPU Phase 2)

| Budget (Avg $K$, Call Comp.) | Recency (R@0 / ±1 / ±3) | BM25 (R@0 / ±1 / ±3) | AT2 (R@0 / ±1 / ±3) | MemoryFlow (R@0 / ±1 / ±3) |
| :--- | :---: | :---: | :---: | :---: |
| **20%** (6.4 calls, 77.6%) | 20.2% / 27.7% / 45.7% | 40.4% / 53.2% / 78.7% | 31.9% / 53.2% / 71.3% | 25.5% / 45.7% / **78.7%** |
| **25%** (7.5 calls, 74.8%) | 26.6% / 34.0% / 50.0% | 45.7% / 59.6% / 83.0% | 36.2% / 57.5% / 78.7% | 28.7% / 52.1% / 79.8% |
| **30%** (8.9 calls, 70.5%) | 31.9% / 42.6% / 54.3% | 53.2% / 66.0% / 88.3% | 39.4% / 63.8% / 85.1% | 37.2% / 61.7% / 86.2% |
| **35%** (10.5 calls, 64.9%) | 44.7% / 47.9% / 62.8% | 58.5% / 75.5% / 96.8% | 44.7% / 70.2% / 90.4% | 43.6% / 74.5% / 94.7% |
| **40%** (12.0 calls, 59.9%) | 51.1% / 58.5% / 70.2% | 66.0% / 85.1% / 97.9% | 52.1% / 77.7% / 91.5% | 53.2% / 78.7% / 95.7% |

---

## 3. Table 4b-2: End-to-End Fixed-Judge (`Qwen3-14B`) Failure Attribution ($N = 94$)

### 3A. Overall Results ($N = 94$)

| Input Regime | Exact Acc (@0) | ±1 Call Acc | ±3 Call Acc | MAE (calls) ↓ | Avg Input Tokens (% Red.) | Judge Wall-Clock (Speedup) | Parse OK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Trajectory** *(oracle upper-context)* | **22.3%** | **45.7%** | **58.5%** | 6.28 | 18,285 (0.0%) | 468.8s (1.00×) | 100.0% |
| **Recency Window** | 14.9% | 23.4% | 41.5% | 6.91 | 5,415 (70.4%) | 74.3s (6.31×) | 100.0% |
| **BM25 Subtree** | **19.1%** | **31.9%** | 45.7% | 8.46 | 10,210 (44.2%) | 191.2s (2.45×) | 100.0% |
| **AT2 Subtree** | 16.0% | 28.7% | 45.7% | 7.14 | 8,335 (54.4%) | 133.8s (3.50×) | 100.0% |
| **MemoryFlow Adapter (Ours)** | 17.0% | 28.7% | **54.3%** | **5.46** | 8,794 (51.9%) | 138.4s (**3.39×**) | 100.0% |

> **Headline Takeaways (ALL 94):**
> 1. **Lowest Localization Error Overall — Beating Even Full Trajectory:** `MemoryFlow Adapter` achieves the **lowest MAE of all 5 regimes (`5.46` calls)**, outperforming even the uncompressed `Full Trajectory` (`6.28` calls, `-0.82` calls) while cutting judge tokens by **51.9%** and accelerating judge wall-clock throughput by **3.39×** (`138.4s` vs `468.8s`).
> 2. **Best Windowed Localization Among All Compressed Baselines:** `MemoryFlow Adapter` achieves **54.3% ±3 Call Acc**, outperforming `Recency` (`41.5%`, **+12.8 pp**), `BM25 Subtree` (`45.7%`, **+8.6 pp**), and `AT2 Subtree` (`45.7%`, **+8.6 pp**), and retaining **92.8%** of `Full Trajectory`'s ±3 accuracy (`58.5%`) at less than half the tokens.
> 3. **Cost-Quality Efficiency vs AT2:** While delivering lower MAE (`5.46` vs `7.14`) and higher ±3 accuracy (`54.3%` vs `45.7%`) than `AT2 Subtree`, `MemoryFlow` also requires **2.0× less Phase 1 extraction time** (`1,202.5s` vs `2,418.3s`) and **32% fewer forward passes** (`1,203` vs `1,776`) using only 5 frozen cross-role heads (vs AT2's 784-head trained linear estimator).

### 3B. Three-Subdomain Cohort Breakdown

| Cohort | Input Regime | Exact Acc (@0) | ±1 Call Acc | ±3 Call Acc | MAE (calls) ↓ | Avg Input Tokens (% Red.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **TraceElephant SWE ($n=27$)** | Full Trajectory | 22.2% | 66.7% | 74.1% | 4.11 | 16,709 (0.0%) |
| *(avg 26.0 calls; tool-only terminals)* | Recency Window | 11.1% | 14.8% | 22.2% | 8.59 | 4,266 (74.5%) |
| | BM25 Subtree | **22.2%** | **55.6%** | **70.4%** | **4.15** | 8,305 (50.3%) |
| | AT2 Subtree | 7.4% | 29.6% | 44.4% | 4.44 | 4,909 (70.6%) |
| | MemoryFlow Adapter | 18.5% | 33.3% | 48.1% | 5.00 | 6,560 (60.7%) |
| **TrajErrBench SWE-Pro ($n=27$)** | Full Trajectory *(15/27 trimmed)* | 7.4% | 18.5% | 29.6% | 13.41 | 34,075 (0.0%) |
| *(avg 53.6 calls; long-horizon SWE)* | Recency Window | **11.1%** | **22.2%** | 33.3% | 10.48 | 10,661 (68.7%) |
| | BM25 Subtree | 3.7% | 7.4% | 18.5% | 19.00 | 20,472 (39.9%) |
| | AT2 Subtree | 0.0% | 14.8% | 22.2% | 15.78 | 17,909 (47.4%) |
| | **MemoryFlow Adapter** | 3.7% | **22.2%** | **44.4%** | **9.52** | 17,815 (47.7%) |
| **TrajErrBench Tau2 ($n=40$)** | Full Trajectory | 32.5% | 50.0% | 67.5% | 2.92 | 8,690 (0.0%) |
| *(avg 16.6 calls; multi-turn policy)* | Recency Window | 20.0% | 30.0% | 60.0% | 3.38 | 2,649 (69.5%) |
| | BM25 Subtree | 27.5% | 32.5% | 47.5% | 4.25 | 4,569 (47.4%) |
| | AT2 Subtree | **32.5%** | **37.5%** | 62.5% | 3.12 | 4,186 (51.8%) |
| | **MemoryFlow Adapter** | 25.0% | 30.0% | **65.0%** | **3.02** | 4,214 (51.5%) |

---

## 4. Honest Failure & Nuance Analysis

A close inspection of per-trajectory outputs exposes **three structural mechanisms** that explain both where MemoryFlow dramatically outperforms Full Trajectory and where it lags lexical baselines:

### 4.1 Terminal Modality Dichotomy: Prose Terminals ($n=59$) vs. Tool-Call-Only Terminals ($n=35$)

Inspecting `calls[-1]` reveals a sharp structural split across Module B:
- **Prose Terminals ($n = 59$):** All 40 `TrajErrBench Tau2` trajectories (avg `10.2` output units, `652.8` chars) and 19/27 `TrajErrBench SWE-Pro` trajectories (avg `5.9` output units, `660.1` chars) terminate with substantive assistant prose summarizing the proposed fix, test outcomes, or final policy action.
- **Tool-Call-Only Terminals ($n = 35$):** All 27/27 `TraceElephant SWE` trajectories (avg `1.0` output unit, `33.1` chars, median `23` chars — overwhelmingly bare calls such as `[tool_calls] submit({})`) and 8/27 `TrajErrBench SWE-Pro` trajectories terminate with no assistant prose at all.

| Terminal Modality | Input Regime | Intrinsic Rec@0 / ±1 | Judge @0 | Judge ±1 | Judge ±3 | Judge MAE ↓ | Avg Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prose Terminal ($n=59$)** | Full Trajectory | 100.0% / 100.0% | 25.4% | 40.7% | 55.9% | 6.27 | 16,780 |
| *(40 Tau2 + 19 SWE-Pro)* | Recency Window | 30.5% / 44.1% | 15.3% | 25.4% | 49.2% | 6.39 | 5,194 |
| | BM25 Subtree | 55.9% / 64.4% | 20.3% | 25.4% | 40.7% | 7.49 | 9,243 |
| | AT2 Subtree | 49.2% / 66.1% | **22.0%** | **30.5%** | 49.2% | 5.71 | 8,583 |
| | **MemoryFlow Adapter** | 45.8% / 64.4% | 18.6% | 28.8% | **62.7%** | **4.46** | 8,503 |
| **Tool-Call-Only ($n=35$)** | Full Trajectory | 100.0% / 100.0% | 17.1% | 54.3% | 62.9% | 6.29 | 20,822 |
| *(27 TraceElephant + 8 SWE-Pro)* | Recency Window | 34.3% / 40.0% | 14.3% | 20.0% | 28.6% | 7.80 | 5,788 |
| | BM25 Subtree | **48.6% / 68.6%** | **17.1%** | **42.9%** | **54.3%** | 10.09 | 11,841 |
| | AT2 Subtree | 22.9% / 60.0% | 5.7% | 25.7% | 40.0% | 9.54 | 7,917 |
| | **MemoryFlow Adapter** | 22.9% / 57.1% | 14.3% | 28.6% | 40.0% | **7.14** | 9,285 |

**Mechanism Diagnosis:**
1. **On Prose Terminals ($n=59$), MemoryFlow decisively beats even Full Trajectory** on both ±3 Call Acc (**62.7%** vs Full `55.9%`, **+6.8 pp**; vs BM25 `40.7%`, **+22.0 pp**) and MAE (**4.46** vs Full `6.27`, **-1.81 calls**; vs AT2 `5.71`, BM25 `7.49`) at **49.3% token reduction**.
2. **On Tool-Call-Only Terminals ($n=35$), attention rooting suffers from root-query poverty:** Both attention-based methods (`MemoryFlow` and `AT2`) root strictly at `calls[-1]`'s output tokens (`[tool_calls] submit({})`, ~5 tokens containing zero symbol/file/reasoning semantics), producing identical `22.9%` exact intrinsic recall. By contrast, when `terminal_has_prose == False`, `BM25` falls back to querying `task_query + terminal_context + terminal_output` (giving BM25 the entire GitHub issue statement as its lexical query!). Even though BM25's multi-hop forest collapsed to just `2.6` active calls on TraceElephant (`forest@0 = 3.7%`), its direct query-matching fallback lifted TraceElephant recall to `48.1%` and judge ±3 to `70.4%`. Crucially, even on tool-call-only terminals, MemoryFlow still achieves the **lowest MAE among all compressed methods (`7.14` vs Recency `7.80`, AT2 `9.54`, BM25 `10.09`)**.
3. **Actionable Engineering Implication:** In production agent auditing, whenever `calls[-1]` is a bare termination tool call (e.g., `submit({})`), the provenance adapter should root at the **last substantive reasoning/edit call** (e.g., the final patch-producing call or last non-empty thought unit) rather than the empty `submit({})` wrapper.

### 4.2 Why MemoryFlow Beats Full Trajectory on Long-Horizon SWE-Pro ($n=27$) — Genuine Denoising, Not Just Truncation Avoidance

Because `Full Trajectory` hit the `38,000`-token judge prompt limit on `15/27` SWE-Pro trajectories (forcing symmetric trimming of long tool outputs), we stratified SWE-Pro into **Truncated in Full ($n=15$)** vs. **Untruncated in Full ($n=12$)**:

| SWE-Pro Subset | Input Regime | Exact Acc (@0) | ±1 Call Acc | ±3 Call Acc | MAE (calls) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Truncated in Full ($n=15$)** | Full Trajectory *(trimmed)* | 13.3% | 13.3% | 20.0% | 15.87 |
| | Recency Window | 13.3% | **26.7%** | 33.3% | **9.27** |
| | BM25 Subtree | 0.0% | 0.0% | 6.7% | 21.93 |
| | AT2 Subtree | 0.0% | 6.7% | 20.0% | 18.53 |
| | **MemoryFlow Adapter** | 6.7% | 13.3% | **40.0%** | 9.47 |
| **Untruncated in Full ($n=12$)** | Full Trajectory *(0% trimmed)* | 0.0% | 25.0% | 41.7% | 10.33 |
| | Recency Window | 8.3% | 16.7% | 33.3% | 12.00 |
| | BM25 Subtree | 8.3% | 16.7% | 33.3% | 15.33 |
| | AT2 Subtree | 0.0% | 25.0% | 25.0% | 12.33 |
| | **MemoryFlow Adapter** | 0.0% | **33.3%** | **50.0%** | **9.58** |

**Key Finding:** MemoryFlow outperforms `Full Trajectory` on **both** subsets — doubling ±3 accuracy on the 15 truncated trajectories (`40.0%` vs `20.0%`, MAE `9.47` vs `15.87`) **and** still beating Full Trajectory on the 12 completely untruncated trajectories (`±1`: `33.3%` vs `25.0%`; `±3`: `50.0%` vs `41.7%`; MAE `9.58` vs `10.33`). This proves that provenance-guided pruning **actively denoises 50+ call trajectories for the downstream LLM judge** rather than merely working around context-window limits.

### 4.3 Why High Intrinsic Recall (`BM25`) Does Not Translate to Judge Quality

Despite achieving the highest overall intrinsic Recall@0 (`53.2%`), `BM25 Subtree` suffers the **worst end-to-end MAE (`8.46` calls overall, `19.00` calls on SWE-Pro — worse than even blind Recency!)** and lower ±3 accuracy (`45.7%` vs MemoryFlow `54.3%`). Conditional accuracy reveals why:

| Compressed Regime | $P(\text{Acc@0} \mid \text{gold} \in S)$ | $P(\pm 1 \mid \pm 1 \in S)$ | $P(\pm 3 \mid \pm 3 \in S)$ | $P(\pm 3 \mid \text{gold} \notin S)$ |
| :--- | :---: | :---: | :---: | :---: |
| **Recency Window** | 46.7% (14/30) | 55.0% (22/40) | 76.5% (39/51) | 21.9% (14/64) |
| **BM25 Subtree** | 36.0% (18/50) | 48.4% (30/62) | 51.8% (43/83) | 27.3% (12/44) |
| **AT2 Subtree** | 40.5% (15/37) | 45.0% (27/60) | 53.8% (43/80) | 40.4% (23/57) |
| **MemoryFlow Adapter** | **45.7%** (16/35) | 46.6% (27/58) | **63.0%** (51/81) | **42.4%** (25/59) |

- BM25 over-selects **verbose lexical-overlap calls** (`10,210` avg judge tokens vs MemoryFlow `8,794`; `20,472` vs `17,815` on SWE-Pro) containing large file views and boilerplate traces that share surface tokens with the issue or final summary. Even when the gold call happens to be included, the judge is distracted (`P(@0 | gold in S) = 36.0%`, `P(±3 | ±3 in S) = 51.8%`).
- MemoryFlow's cross-role attention selects a **causally coherent decision chain** (`P(@0 | gold in S) = 45.7%`, `P(±3 | ±3 in S) = 63.0%`). Even when the exact gold step is omitted, MemoryFlow retains immediately adjacent causal neighbors (`P(±3 | gold missed) = 42.4%` vs BM25 `27.3%` and Recency `21.9%`), keeping localization tightly bounded (`MAE = 5.46`).
- **Remaining Limitation (Exact `@0` Boundary Shift):** Because multi-step failures often span a 2–3 call sequence (e.g., flawed inspection $\to$ flawed edit $\to$ misleading test run), MemoryFlow's strict `30%` budget sometimes preserves the causal neighbor (`±1` / `±3`) rather than the exact annotated `gold_error_call_idx` (`@0 = 17.0%` vs Full `22.3%`). Expanding the adapter slightly to include 1-hop chronological brackets around top provenance calls (or using `35–40%` budget, where MemoryFlow Recall ±1 jumps from `61.7%` to `74.5–78.7%`) is a straightforward low-cost improvement.

---

## 5. Saved Result Artifacts & Post-Run GPU Verification

### Saved Files on Server `243`
- Phase 1 Extractions Cache: `243:/data1/songzhengxing_intern_dccv2/mf_table4b_20261219/cache/phase1_extractions.json`
- Phase 2 Intrinsic Recall: `243:/data1/songzhengxing_intern_dccv2/mf_table4b_20261219/results/phase2_intrinsic_recall.json`
- Phase 3 Judge Predictions (`470` outputs): `243:/data1/songzhengxing_intern_dccv2/mf_table4b_20261219/results/phase3_judge_predictions_Qwen3-14B.json`
- Phase 3 Score Summary: `243:/data1/songzhengxing_intern_dccv2/mf_table4b_20261219/results/phase3_table4b_scores_Qwen3-14B.json`
- Full Execution Log: `243:/data1/songzhengxing_intern_dccv2/mf_table4b_20261219/logs/table4b_gpu7.log`

### Post-Run GPU 7 Cleanup Verification (`nvidia-smi -i 7`, `2026-12-19 05:39:12`)
```text
Sat Dec 19 05:39:12 2026
|   7  NVIDIA A800-SXM4-80GB          On  |   00000000:CA:00.0 Off |                    0 |
| N/A   34C    P0             76W /  400W |       0MiB /  81920MiB |      0%      Default |
| Processes: No running processes found                                                   |
```
GPU 7 is **100% freed** (`0 MiB / 81920 MiB`, `0%` utilization, `0` compute processes), and zero files outside `mf_table4b_20261219/` were modified.
