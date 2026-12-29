# MemoryFlow — Complete 6-Paradigm 650-Target 6-Dataset Master Report (Table 1 & Table 2b)

**Completion Date**: 2026-12-21  
**Benchmark Coverage**: **650 / 650 targets (100.0%, `0` missing predictions, `0` OOM failures)** across **6 heterogeneous agentic datasets** spanning **14+ agent harnesses/frameworks** and sequence lengths up to **`75,740` tokens**:
- **`GenMem-100` / `GenMem-Blind`** (`243`): 37 trajs / 100 targets (`91` supported, `9` unsupported); strictly leak-free `GenMem-Blind`: 19 trajs / 49 targets (`45` supported, `4` unsupported).
- **`DR2-100`** (`243`): 50 DeepResearch trajs / 100 targets (`90` supported, `10` unsupported; up to `74.9K` tokens).
- **`WideSearch-80`** (`244` & `243`): 71 trajs / 80 targets (**`37` supported, `43` unsupported = `53.75%` hallucination stress test**; `StackPlanner2-DCCv2 HarnessRL`; up to `17.9K` tokens; SHA-256 `fc3d68bee8d3557a...`).
- **`ModuleB-150`** (`243`): 124 trajs / 150 targets (`118` supported, `32` unsupported) across 4 zero-shot domains (`SWE-agent`, `SWE-bench Pro`, `Tau2 Airline+Retail`, `TheAgentCompany`).
- **`ModuleC-120`** (`243`): 98 trajs / 120 targets (`104` supported, `16` unsupported; `82.7%` 3+-source) across 3 DCC compliance benchmarks (`NBA CBA`, `CLAUSE Legal`, `FinAuditing XBRL`) and 5 agent frameworks (`SP2`, `Codex CLI`, `OpenHands SDK`, `mini-SWE-agent`, `OpenCode`).
- **`ModuleD-100`** (`244` & `243`): 58 trajs / 100 targets (`79` supported, `21` unsupported; `80` Report Generation + `20` Search across 9 heterogeneous harnesses including `OpenHands-GCC`, `TCRAG-GCC`, `TCRAG`, `StackPlanner`, `OpenHands-Qwen`; up to **`75,740` tokens**; SHA-256 `069aaff22f6e4fa3...`).

**Hardware, Zero Weight Updates & Protocol Parity Audit**:
- **Execution Split (100% Bit-Exact Canonical Scripts & `score_module_a.py`)**: Stages 1–3 (`MemoryFlow Q2.5-7B`, `MemoryFlow Q3-8B`, `AT2`) + Stage 8 (`BM25`) + Table 2b CPU ablation on `WideSearch-80` & `ModuleD-100` executed on strictly idle `244` GPU 1 (`NVIDIA A800-SXM4-80GB`). After another user's process preempted `244` GPU 1 during the Stage 3→4 boundary (caught cleanly by `check_gpu_idle_or_fail`), Stages 4–7 (`True DFAMS`, `Bespoke-MiniCheck-7B` vLLM, `FlashTrace`, `ContextCite` Native Flat Option A) + Stage 5b (`Decoupled Gate`) + Stage 9 (`ModuleC-120` Table 2b cache) executed on strictly idle `243` GPU 7 (`NVIDIA A800-SXM4-80GB`, `0 MiB / 0%`).
- **Zero Weight Updates**: Strictly `torch.inference_mode()` + `requires_grad_(False)`. Bit-identical `o_proj` SHA-256 verified before & after every stage on both servers: `Qwen2.5-7B-Instruct` (`b7fbf533c1290efe...`, `up_proj` `3532d28fc01ba113...`) and `Qwen3-8B` (`d4ec1dc94061f33b...`).
- **Authoritative Scoreboards**:
  - `243:/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/scores/full_6paradigm_650_master_scoreboard.json`
  - `244:/data/pkuiti/songzhengxing_intern/mf_final_180_20261221/scores/full_6paradigm_650_master_scoreboard.json`
  - `243:/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/scores/table2b_650_master_summary.json`
  - `244:/data/pkuiti/songzhengxing_intern/mf_final_180_20261221/scores/table2b_650_master_summary.json`
  - `244:/data/pkuiti/songzhengxing_intern/mf_panelb_flashtrace_q3_20261222/scores/panelb_flashtrace_q3_650_scoreboard.json`
  - `243:/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/scores/panelb_flashtrace_q3_650_scoreboard.json`

---

## 1. Table 1 — Main 650-Target Benchmark Across All 6 Paradigms

### 1A. Panel A — Fair Single-Backbone Comparison (`Qwen2.5-7B-Instruct` + CPU Lexical & NLI Baselines, Strictly Leak-Free 6-Subset Macro)

Each dataset cell reports the single primary **Supported Macro F1 (%)** under canonical `score_module_a.py` (`GenMem-Blind` excludes all 18 probe trajectories). **6-DS Macro F1** is the unweighted macro average across all 6 subsets (`GenMem-Blind`, `DR2-100`, `WideSearch-80`, `ModB-150`, `ModC-120`, `ModD-100`).

| Paradigm | Method | Variant | GenMem-B | DR2-100 | WideSearch-80 | ModB-150 | ModC-120 | ModD-100 | **6-DS Macro F1** | **6-DS C@10** | **Hop F1** | **650-Tgt Time** | **Peak VRAM** |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Lexical | BM25 (CPU) | `flat_top5` | 42.63% | 35.73% | 38.51% | 28.21% | 28.17% | 32.55% | **34.30%** | 48.30% | — | 26.6s | 0.00 GiB |
| 1. Lexical | BM25 + M2 Forest (CPU) | `forest_nat` | 44.85% | 42.63% | 46.63% | 31.17% | 28.71% | 27.52% | **36.92%** | 40.37% | **12.46%** | 26.6s | 0.00 GiB |
| 2. NLI Fact-Check | Bespoke-MiniCheck-7B (EMNLP'24) | `flat_top5` | 27.39% | 10.23% | 30.09% | 21.86% | 14.88% | 35.74% | **23.36%** | 32.80% | — | 3,129.8s | 69.75 GiB |
| 2. NLI Fact-Check | Bespoke-MiniCheck-7B (FullDoc Gate) | `flat_fulldoc_thresh05` | 26.28% | 16.14% | 47.75% | 20.89% | 5.08% | 24.22% | **23.39%** | 21.31% | — | 3,129.8s | 69.75 GiB |
| 2. NLI Fact-Check | Bespoke-MiniCheck-7B + M2 Forest | `forest_nat` | 29.23% | 8.73% | 35.15% | 24.83% | 14.71% | 24.86% | **22.92%** | 31.48% | **6.55%** | 3,129.8s | 69.75 GiB |
| 2. NLI Fact-Check | Bespoke-MiniCheck-7B + M2 (Gated) | `forest_nat_gated` | 26.71% | 7.05% | 24.48% | 16.38% | 5.72% | 14.23% | **15.76%** | 23.11% | **6.54%** | 3,129.8s | 69.75 GiB |
| 3. FFN DIF Probe | True DFAMS (ACL'26, Qwen2.5-7B) | `flat_top5` | 34.92% | 29.94% | 29.92% | 25.16% | 17.10% | 25.41% | **27.08%** | 33.14% | — | 2,172.7s | 24.40 GiB |
| 3. FFN DIF Probe | True DFAMS + M2 Forest (Qwen2.5-7B) | `forest_nat` | 38.53% | 22.65% | 37.58% | 23.08% | 15.26% | 13.60% | **25.12%** | 25.40% | **8.16%** | 2,172.7s | 24.40 GiB |
| 4. Perturbation LASSO | ContextCite (NeurIPS'24, Qwen2.5-7B) | `flat_top5` | 29.70% | 36.85% | 30.18% | 25.51% | 23.95% | 31.77% | **29.66%** | 42.11% | — | 29,182.2s | 31.97 GiB |
| 4. Perturbation LASSO | ContextCite (NeurIPS'24, Qwen2.5-7B) | `flat_sparse_pos` | 17.03% | 24.31% | 14.75% | 17.15% | 18.30% | 39.69% | **21.87%** | 45.57% | — | 29,182.2s | 31.97 GiB |
| 5. Training-Free IFR | FlashTrace (ICML'26 Oral, Qwen2.5-7B) | `flat_top5` | 42.12% | 44.52% | 38.71% | 39.40% | 31.27% | 45.28% | **40.22%** | 57.65% | — | 13,000.8s | 38.84 GiB |
| 5. Training-Free IFR | FlashTrace Native (ICML'26 Oral) | `recursive_top5` | 41.72% | 42.71% | 38.67% | 39.99% | 31.81% | 46.65% | **40.26%** | 57.32% | 30.83%† | 13,000.8s | 38.84 GiB |
| 5. Training-Free IFR | FlashTrace + M2 Forest (Qwen2.5-7B) | `forest_nat` | 44.55% | 61.49% | 47.69% | 43.48% | 31.90% | 53.52% | **47.10%** | 57.28% | **15.48%** | 13,000.8s | 38.84 GiB |
| 6a. Attention Probe | AT2 (ICML'25, Qwen2.5-7B) | `flat_top5` | 43.70% | 44.71% | 37.71% | 34.30% | 30.04% | 37.84% | **38.05%** | 53.00% | — | 5,044.6s | 23.82 GiB |
| 6a. Attention Probe | AT2 + M2 Forest (Qwen2.5-7B) | `forest_nat` | 48.29% | 64.51% | 72.23% | 43.32% | 29.99% | 51.66% | **51.67%** | 51.20% | **15.24%** | 5,044.6s | 23.82 GiB |
| 6b. MemoryFlow (Ours) | MemoryFlow (Ours, Qwen2.5-7B) | `flat_top5` | 42.52% | 47.94% | 39.61% | 40.43% | 37.25% | 52.65% | **43.40%** | 60.44% | — | 1,810.0s | 23.84 GiB |
| 6b. MemoryFlow (Ours) | MemoryFlow (Ours, Qwen2.5-7B) | `flat_top10` | 30.34% | 32.20% | 24.04% | 30.78% | 33.70% | 34.90% | **30.99%** | 70.39% | — | 1,810.0s | 23.84 GiB |
| 6b. MemoryFlow (Ours) | **MemoryFlow (Ours, Qwen2.5-7B)** | `forest_nat` | 50.78% | 63.26% | 69.76% | 51.47% | 35.30% | 72.93% | **57.25%** | 53.14% | **28.32%** | 1,810.0s | 23.84 GiB |
| 6c. MemoryFlow + Gate | MemoryFlow (Q2.5-7B) + MiniCheck Gate | `forest_nat` | 47.11% | 48.09% | 44.23% | 32.35% | 9.18% | 30.25% | **35.20%** | 35.16% | **24.45%** | 1,810.0s (+gate) | 23.84 GiB |

> **†Note on `FlashTrace Native (recursive_top5)` Hop F1**: FlashTrace's single-context recursive mode emits depth-0 direct edges only (no cross-call multi-hop DAG backtracking), whereas all `+ M2 Forest` rows emit full multi-hop DAGs (depths 0..12). Across full-DAG methods, **`MemoryFlow (Ours, Qwen2.5-7B)` (`28.32%`)** outperforms every competing paradigm by **`+12.84 pp` to `+21.77 pp`** (`FlashTrace + M2`: `15.48%`, `AT2 + M2`: `15.24%`, `BM25 + M2`: `12.46%`, `True DFAMS + M2`: `8.16%`, `MiniCheck-7B + M2`: `6.55%`).  
> **Note on `ContextCite` (Option A)**: Per approved protocol, ContextCite is evaluated strictly in Native Flat mode across all 650 targets (`29,182.2s` = **`8.11 hours`**, **`16.12×` slower** than full-DAG MemoryFlow `Q2.5-7B` at `1,810.0s`).

### 1B. Panel B — Zero-Prior Cross-Architecture Transfer (`Qwen3-8B` Backbone)

Head-to-head `Qwen3-8B` comparison across all 650 targets (6 datasets, strictly leak-free `GenMem-Blind` macro). `FlashTrace (Qwen3-8B)` incorporates exact per-head **QK-Norm (`q_norm`/`k_norm`)** prior to RoPE across all 36 layers (`attn_max_abs_diff = 1.953e-03` vs. HF eager `Qwen3ForCausalLM`, `ifr_max_abs_diff = 4.905e-03` vs. official `wbopan/flashtrace` at `T=2,440`), `native_max_pos = 40,960` + YaRN `4.0×` above `40,960`, `0` OOMs, `0` NaNs, and bit-identical `o_proj` SHA-256 (`d4ec1dc94061f33b...`).

| Paradigm | Method | Variant | GenMem-B | DR2-100 | WideSearch-80 | ModB-150 | ModC-120 | ModD-100 | **6-DS Macro F1** | **6-DS C@10** | **Hop F1** | **650-Tgt Time** | **Peak VRAM** |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6a. Attention Probe | AT2 (ICML'25, Qwen3-8B) | *N/A* | — | — | — | — | — | — | *N/A (requires per-backbone retraining)* | — | — | — | — |
| 5. Training-Free IFR | FlashTrace (ICML'26 Oral, Qwen3-8B) | `flat_top5` | 44.80% | 43.69% | 38.80% | 39.88% | 33.44% | 43.92% | **40.76%** | 56.41% | — | 29,897.9s‡ | 41.50 GiB |
| 5. Training-Free IFR | FlashTrace (ICML'26 Oral, Qwen3-8B) | `flat_top10` | 31.13% | 29.72% | 22.58% | 30.43% | 32.25% | 32.32% | **29.74%** | 69.74% | — | 29,897.9s‡ | 41.50 GiB |
| 5. Training-Free IFR | FlashTrace Native (ICML'26 Oral, Qwen3-8B) | `recursive_top5` | 43.82% | 42.81% | 38.16% | 41.37% | 33.66% | 43.28% | **40.52%** | 55.94% | 31.74%† | 29,897.9s‡ | 41.50 GiB |
| 5. Training-Free IFR | FlashTrace Native (ICML'26 Oral, Qwen3-8B) | `recursive_top10` | 31.13% | 29.13% | 22.58% | 30.66% | 32.19% | 32.75% | **29.74%** | 70.03% | 31.74%† | 29,897.9s‡ | 41.50 GiB |
| 5. Training-Free IFR | FlashTrace + M2 Forest (Qwen3-8B) | `forest_nat` | 46.53% | 59.32% | 46.27% | 46.49% | 33.39% | 52.65% | **47.44%** | 56.74% | **15.92%** | 29,897.9s‡ | 41.50 GiB |
| 6b. MemoryFlow (Ours) | MemoryFlow (Ours, Qwen3-8B) | `flat_top5` | 44.31% | 47.14% | 38.71% | 37.41% | 35.46% | 44.65% | **41.28%** | 57.29% | — | 2,371.9s | 22.27 GiB |
| 6b. MemoryFlow (Ours) | MemoryFlow (Ours, Qwen3-8B) | `flat_top10` | 31.10% | 31.54% | 24.04% | 29.45% | 32.42% | 32.90% | **30.24%** | 70.07% | — | 2,371.9s | 22.27 GiB |
| 6b. MemoryFlow (Ours) | **MemoryFlow (Ours, Qwen3-8B)** | `forest_nat` | 50.24% | 63.28% | 67.62% | 46.30% | 36.00% | 61.60% | **54.17%** | 53.17% | **26.95%** | 2,371.9s | 22.27 GiB |
| 6c. MemoryFlow + Gate | MemoryFlow (Q3-8B) + MiniCheck Gate | `forest_nat` | 46.75% | 47.76% | 44.17% | 30.96% | 9.91% | 26.84% | **34.40%** | 36.34% | **23.99%** | 2,371.9s (+gate) | 22.27 GiB |

> **Panel B Head-to-Head Summary (`Qwen3-8B`)**: **`MemoryFlow (Ours, Qwen3-8B)` (`forest_nat`: `54.17%`)** outperforms **`FlashTrace + M2 Forest (Qwen3-8B)` (`47.44%`)** by **`+6.73 pp`** 6-DS Macro F1 and **`+11.03 pp`** full-DAG Hop F1 (`26.95%` vs. `15.92%`), and outperforms **`FlashTrace Native (recursive_top5)` (`40.52%`)** by **`+13.65 pp`** — while also leading in flat mode (`flat_top5`: `41.28%` vs. `40.76%`, C@10 `57.29%` vs. `56.41%`) and using **`1.86×` less peak VRAM** (`22.27 GiB` vs. `41.50 GiB`).  
> **‡Note on `FlashTrace (Qwen3-8B)` Runtime**: Total wall-clock was `29,897.9s` (`259.8s` GenMem-100 + `447.2s` WS-80 + `3,630.5s` ModC-120 + `5,147.2s` ModD-100 + `7,789.1s` ModB-150 + `12,624.1s` DR2-100; note another user process co-occupied `244` GPU 5 during `ModB-150`/`DR2-100`, while on strictly uncontended GPU 5 `ModD-100` alone took `5,147.2s` vs. `MemoryFlow Q3-8B`'s `499.0s` = **`10.31×` slower**, and `WS-80` took `447.2s` vs. `79.8s` = **`5.60×` slower**). `†`Same depth-0-only Hop F1 caveat as Panel A.

### 1C. Full-Benchmark Reference (`GenMem-100` Full + 5 Zero-Shot Subsets = 650 Targets, All 37 Active Rows)

> **Leakage Note**: `GenMem-100` includes the 18 probe trajectories used to train `True DFAMS`'s Align-MLP (`58.14%` Full vs `38.53%` Blind). Always use **Panel A (`GenMem-Blind`)** as the primary leak-free Table 1.

| Method | Variant | GenMem-100 | DR2-100 | WS-80 | ModB-150 | ModC-120 | ModD-100 | **6-DS Full F1** | **6-DS Blind F1** | **Blind P / R** | **Flat/Forest C@10** |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| BM25 (CPU) | `flat_top5` | 40.35% | 35.73% | 38.51% | 28.21% | 28.17% | 32.55% | **33.92%** | **34.30%** | 26.35% / 63.40% | 48.30% |
| BM25 (CPU) | `flat_top10` | 27.39% | 23.85% | 23.41% | 22.33% | 27.36% | 27.49% | **25.30%** | **25.54%** | 16.81% / 73.30% | 58.90% |
| BM25 + M2 Forest (CPU) | `forest_nat` | 43.71% | 42.63% | 46.63% | 31.17% | 28.71% | 27.52% | **36.73%** | **36.92%** | 31.50% / 56.71% | 40.37% |
| Bespoke-MiniCheck-7B (EMNLP'24) | `flat_top5` | 25.25% | 10.23% | 30.09% | 21.86% | 14.88% | 35.74% | **23.01%** | **23.36%** | 17.40% / 47.72% | 32.80% |
| Bespoke-MiniCheck-7B (EMNLP'24) | `flat_top10` | 18.94% | 6.64% | 18.54% | 15.96% | 13.64% | 27.71% | **16.90%** | **17.27%** | 11.17% / 54.96% | 38.83% |
| Bespoke-MiniCheck-7B (EMNLP'24) | `flat_thresh05` | 26.16% | 13.91% | 56.31% | 18.73% | 4.50% | 14.51% | **22.35%** | **22.16%** | 22.11% / 26.69% | 23.58% |
| Bespoke-MiniCheck-7B (FullDoc Gate) | `flat_fulldoc_thresh05` | 28.68% | 16.14% | 47.75% | 20.89% | 5.08% | 24.22% | **23.79%** | **23.39%** | 26.13% / 26.39% | 21.31% |
| Bespoke-MiniCheck-7B (FullDoc Gate) | `flat_fulldoc_top5` | 21.62% | 8.39% | 20.76% | 13.99% | 5.89% | 14.10% | **14.12%** | **14.64%** | 10.37% / 32.01% | 23.54% |
| Bespoke-MiniCheck-7B + M2 Forest | `forest_nat` | 26.42% | 8.73% | 35.15% | 24.83% | 14.71% | 24.86% | **22.45%** | **22.92%** | 17.40% / 45.96% | 31.48% |
| Bespoke-MiniCheck-7B + M2 (Gated) | `forest_nat_gated` | 23.12% | 7.05% | 24.48% | 16.38% | 5.72% | 14.23% | **15.16%** | **15.76%** | 11.86% / 31.97% | 23.11% |
| True DFAMS (ACL'26, Qwen2.5-7B) | `flat_top5` | 44.18% | 29.94% | 29.92% | 25.16% | 17.10% | 25.41% | **28.62%** | **27.08%** | 20.77% / 50.57% | 33.14% |
| True DFAMS (ACL'26, Qwen2.5-7B) | `flat_top10` | 30.33% | 21.33% | 19.46% | 22.15% | 18.39% | 21.89% | **22.26%** | **21.73%** | 14.28% / 63.24% | 43.84% |
| True DFAMS + M2 Forest (Qwen2.5-7B) | `forest_nat` | 58.14% | 22.65% | 37.58% | 23.08% | 15.26% | 13.60% | **28.39%** | **25.12%** | 21.80% / 41.32% | 25.40% |
| ContextCite (NeurIPS'24, Qwen2.5-7B) | `flat_top5` | 30.65% | 36.85% | 30.18% | 25.51% | 23.95% | 31.77% | **29.82%** | **29.66%** | 22.87% / 56.01% | 42.11% |
| ContextCite (NeurIPS'24, Qwen2.5-7B) | `flat_top10` | 20.52% | 24.09% | 17.65% | 18.21% | 19.92% | 20.31% | **20.12%** | **20.21%** | 13.26% / 61.06% | 46.23% |
| ContextCite (NeurIPS'24, Qwen2.5-7B) | `flat_sparse_pos` | 18.68% | 24.31% | 14.75% | 17.15% | 18.30% | 39.69% | **22.15%** | **21.87%** | 16.19% / 63.55% | 45.57% |
| ContextCite (NeurIPS'24, Qwen2.5-7B) | `flat_sparse_pos_abst` | 18.68% | 24.31% | 14.75% | 17.15% | 18.30% | 39.69% | **22.15%** | **21.87%** | 16.19% / 63.55% | 45.57% |
| FlashTrace (ICML'26 Oral, Qwen2.5-7B) | `flat_top5` | 41.23% | 44.52% | 38.71% | 39.40% | 31.27% | 45.28% | **40.07%** | **40.22%** | 31.37% / 72.38% | 57.65% |
| FlashTrace (ICML'26 Oral, Qwen2.5-7B) | `flat_top10` | 28.22% | 29.81% | 22.58% | 30.07% | 30.61% | 31.57% | **28.81%** | **28.96%** | 19.30% / 80.74% | 66.98% |
| FlashTrace Native (ICML'26 Oral) | `recursive_top5` | 41.34% | 42.71% | 38.67% | 39.99% | 31.81% | 46.65% | **40.20%** | **40.26%** | 31.39% / 72.53% | 57.32% |
| FlashTrace Native (ICML'26 Oral) | `recursive_top10` | 28.56% | 28.58% | 22.58% | 29.95% | 31.02% | 32.33% | **28.84%** | **28.93%** | 19.27% / 80.77% | 66.03% |
| FlashTrace + M2 Forest (Qwen2.5-7B) | `forest_nat` | 44.17% | 61.49% | 47.69% | 43.48% | 31.90% | 53.52% | **47.04%** | **47.10%** | 39.83% / 72.78% | 57.28% |
| AT2 (ICML'25, Qwen2.5-7B) | `flat_top5` | 42.38% | 44.71% | 37.71% | 34.30% | 30.04% | 37.84% | **37.83%** | **38.05%** | 29.81% / 68.64% | 53.00% |
| AT2 (ICML'25, Qwen2.5-7B) | `flat_top10` | 28.58% | 30.70% | 22.28% | 26.26% | 28.76% | 25.13% | **26.95%** | **27.07%** | 18.16% / 75.46% | 61.28% |
| AT2 + M2 Forest (Qwen2.5-7B) | `forest_nat` | 49.97% | 64.51% | 72.23% | 43.32% | 29.99% | 51.66% | **51.95%** | **51.67%** | 46.66% / 68.39% | 51.20% |
| MemoryFlow (Ours, Qwen2.5-7B) | `flat_top5` | 42.28% | 47.94% | 39.61% | 40.43% | 37.25% | 52.65% | **43.36%** | **43.40%** | 34.58% / 75.97% | 60.44% |
| MemoryFlow (Ours, Qwen2.5-7B) | `flat_top10` | 29.73% | 32.20% | 24.04% | 30.78% | 33.70% | 34.90% | **30.89%** | **30.99%** | 20.91% / 83.89% | 70.39% |
| MemoryFlow (Ours, Qwen2.5-7B) | `forest_nat` | 52.98% | 63.26% | 69.76% | 51.47% | 35.30% | 72.93% | **57.62%** | **57.25%** | 54.95% / 71.61% | 53.14% |
| MemoryFlow (Ours, Qwen3-8B) | `flat_top5` | 43.10% | 47.14% | 38.71% | 37.41% | 35.46% | 44.65% | **41.08%** | **41.28%** | 32.51% / 73.49% | 57.29% |
| MemoryFlow (Ours, Qwen3-8B) | `flat_top10` | 29.20% | 31.54% | 24.04% | 29.45% | 32.42% | 32.90% | **29.93%** | **30.24%** | 20.26% / 82.62% | 70.07% |
| MemoryFlow (Ours, Qwen3-8B) | `forest_nat` | 51.51% | 63.28% | 67.62% | 46.30% | 36.00% | 61.60% | **54.38%** | **54.17%** | 51.29% / 70.33% | 53.17% |
| MemoryFlow (Q2.5-7B) + MiniCheck Gate | `forest_nat` | 45.14% | 48.09% | 44.23% | 32.35% | 9.18% | 30.25% | **34.87%** | **35.20%** | 33.53% / 44.75% | 35.16% |
| MemoryFlow (Q2.5-7B) + MiniCheck Gate | `flat_top5` | 36.73% | 35.01% | 24.42% | 25.40% | 10.28% | 17.76% | **24.93%** | **25.46%** | 19.05% / 48.05% | 39.95% |
| MemoryFlow (Q2.5-7B) + MiniCheck Gate | `flat_top10` | 26.22% | 21.69% | 14.60% | 18.57% | 9.17% | 11.28% | **16.92%** | **17.36%** | 11.15% / 52.33% | 46.36% |
| MemoryFlow (Q3-8B) + MiniCheck Gate | `forest_nat` | 44.13% | 47.76% | 44.17% | 30.96% | 9.91% | 26.84% | **33.96%** | **34.40%** | 32.14% / 44.89% | 36.34% |
| MemoryFlow (Q3-8B) + MiniCheck Gate | `flat_top5` | 37.86% | 35.19% | 23.78% | 24.96% | 10.54% | 15.17% | **24.58%** | **25.21%** | 18.89% / 47.72% | 39.57% |
| MemoryFlow (Q3-8B) + MiniCheck Gate | `flat_top10` | 25.70% | 21.68% | 14.60% | 17.89% | 9.56% | 10.35% | **16.63%** | **17.23%** | 11.03% / 51.95% | 46.84% |

---

## 2. Unsupported Gating Analysis (High-Hallucination `WideSearch-80` & Cross-Suite Trade-Off)

`WideSearch-80` contains **43 / 80 (`53.75%`) unsupported claims** (`37` supported, `43` unsupported), making it the flagship hallucination stress test in the 650-target benchmark. Below we report **Unsupported Rejection Rate (`UR`)**, **False Abstention Rate on Supported (`FA`)**, **Supported Macro F1**, **Overall All-Targets F1** (`(N_sup × SupF1 + N_unsup × UR) / N_total`, where correctly abstaining on an unsupported claim scores `100%` and false-positive citing scores `0%`), **Support Classification Accuracy & Cohen's κ**, and **Hop Edge F1**.

| Method | Variant | WS-80 UR | WS-80 FA | WS-80 Sup F1 | **WS-80 Overall F1 (All 80)** | WS-80 Acc / κ | WS-80 Hop F1 | MD-100 UR / FA | **6-DS Macro UR / FA** | **6-DS Macro Overall F1** |
|:---|:---|---:|---:|---:|---:|:---:|---:|:---:|:---:|---:|
| MemoryFlow (Ours, Qwen2.5-7B) | `forest_nat` | 0.0% | 0.0% | 69.76% | **32.26%** | 46.25% / 0.000 | 50.45% | 0.0% / 0.0% | 0.0% / 0.0% | **44.09%** |
| MemoryFlow (Ours, Qwen3-8B) | `forest_nat` | 0.0% | 0.0% | 67.62% | **31.27%** | 46.25% / 0.000 | 51.58% | 0.0% / 0.0% | 0.0% / 0.0% | **41.78%** |
| Bespoke-MiniCheck-7B + M2 Forest | `forest_nat` | 0.0% | 0.0% | 35.15% | **16.26%** | 46.25% / 0.000 | 10.87% | 0.0% / 0.0% | 0.0% / 0.0% | **17.15%** |
| Bespoke-MiniCheck-7B + M2 (Gated) | `forest_nat_gated` | 69.8% | 35.1% | 24.48% | **48.82%** | 67.50% / 0.346 | 11.63% | 90.5% / 62.0% | 71.1% / 40.9% | **27.07%** |
| Bespoke-MiniCheck-7B (FullDoc Gate) | `flat_fulldoc_thresh05` | 69.8% | 35.1% | 47.75% | **59.59%** | 67.50% / 0.346 | — | 90.5% / 62.0% | 71.1% / 40.9% | **31.97%** |
| Bespoke-MiniCheck-7B (EMNLP'24) | `flat_thresh05` | 79.1% | 29.7% | 56.31% | **68.54%** | 75.00% / 0.495 | — | 100.0% / 84.8% | 85.9% / 63.7% | **33.49%** |
| **MemoryFlow (Q2.5-7B) + MiniCheck Gate** | `forest_nat` | 69.8% | 35.1% | 44.23% | **57.96%** | 67.50% / 0.346 | 46.84% | 90.5% / 62.0% | 71.1% / 40.9% | **42.57%** |
| MemoryFlow (Q3-8B) + MiniCheck Gate | `forest_nat` | 69.8% | 35.1% | 44.17% | **57.93%** | 67.50% / 0.346 | 48.72% | 90.5% / 62.0% | 71.1% / 40.9% | **41.94%** |
| ContextCite (NeurIPS'24, Qwen2.5-7B) | `flat_sparse_pos_abst` | 11.6% | 2.7% | 14.75% | **13.07%** | 51.25% / 0.083 | — | 19.1% / 21.5% | 13.0% / 4.4% | **20.08%** |

### Key Gating Takeaways
1. **Massive Orthogonal Gain on High-Hallucination `WideSearch-80`**: On `WideSearch-80` (`53.75%` unsupported), attaching the decoupled `Bespoke-MiniCheck-7B FullDoc Gate` (`P_fulldoc >= 0.5`) raises `MemoryFlow (Q2.5-7B)` from `32.26%` to **`57.96%` Overall All-80 F1 (`+25.70 pp`)** (`UR = 69.8%`, `FA = 35.1%`, `κ = 0.346`), beating `MiniCheck-7B + M2 (Gated)` (`48.82%`) by **`+9.14 pp`** Overall F1 and **`+35.21 pp`** Hop Edge F1 (`46.84%` vs `11.63%`)!
2. **Why Decoupling Attribution from Verification Is Essential**: `MiniCheck-7B` suffers severe **over-abstention on long multi-source syntheses** (`FA = 66.3%` on `ModuleC-120`, `62.0%` on `ModuleD-100`, `40.9%` 6-subset macro FA), collapsing `MiniCheck-7B + M2 (Gated)` to `15.76%` Supported F1 / `27.07%` Overall F1 across the 6-dataset suite. Because MemoryFlow keeps attribution and verification strictly orthogonal, `MemoryFlow (Q2.5-7B)` leads **both** Supported F1 (**`57.25%`**) and 6-Subset Overall All-Targets F1 (**`44.09%`** ungated / **`42.57%`** with FullDoc Gate, beating `MiniCheck-7B + M2 Gated` by `+15.50 pp` and `ContextCite Abstention` by `+22.49 pp`), while letting deployments toggle the gate specifically for hallucination-prone domains.
3. **Failure of LASSO-Zero Abstention (`ContextCite`)**: ContextCite's native `all_zero_pos_leaves` abstention achieves only `11.6%` UR on `WideSearch-80` (`13.0%` 6-DS macro UR, `κ = 0.083`), proving perturbation sparsity cannot serve as a hallucination detector.

---

## 3. New Final-180 Subsets Detailed Scoreboards (`WideSearch-80` & `ModuleD-100`)

### 3A. `WideSearch-80` (71 Trajs / 80 Targets: 37 Supported, 43 Unsupported)

| Method | Variant | Macro P | Macro R | **Sup F1** | Avg# | **C@10** (1s / 2s / 3+s) | **Hop F1** | Path Comp | UR / FA | Time | Peak VRAM |
|:---|:---|---:|---:|---:|---:|:---:|---:|---:|:---:|---:|---:|
| BM25 (CPU) | `flat_top5` | 25.41% | 94.47% | **38.51%** | 5.00 | 89.19% (100.0/50.0/100.0) | — | — | 0.0% / 0.0% | 1.1s | 0.00 GiB |
| BM25 + M2 Forest (CPU) | `forest_nat` | 35.00% | 86.81% | **46.63%** | 3.68 | 75.68% (96.4/12.5/0.0) | 22.40% | 78.38% | 0.0% / 0.0% | 1.1s | 0.00 GiB |
| Bespoke-MiniCheck-7B (EMNLP'24) | `flat_top5` | 18.92% | 82.88% | **30.09%** | 5.00 | 75.68% (100.0/0.0/0.0) | — | — | 0.0% / 0.0% | 109.5s | 69.75 GiB |
| Bespoke-MiniCheck-7B (EMNLP'24) | `flat_thresh05` | 51.44% | 70.27% | **56.31%** | 1.27 | 70.27% (92.9/0.0/0.0) | — | — | 79.1% / 29.7% | 109.5s | 69.75 GiB |
| Bespoke-MiniCheck-7B + M2 Forest | `forest_nat` | 22.91% | 85.81% | **35.15%** | 5.11 | 78.38% (100.0/12.5/0.0) | 10.87% | 75.68% | 0.0% / 0.0% | 109.5s | 69.75 GiB |
| Bespoke-MiniCheck-7B + M2 (Gated) | `forest_nat_gated` | 16.03% | 58.78% | **24.48%** | 3.16 | 54.05% (71.4/0.0/0.0) | 11.63% | 51.35% | 69.8% / 35.1% | 109.5s | 69.75 GiB |
| True DFAMS (ACL'26, Qwen2.5-7B) | `flat_top5` | 18.92% | 78.83% | **29.92%** | 5.00 | 70.27% (85.7/25.0/0.0) | — | — | 0.0% / 0.0% | 72.0s | 16.66 GiB |
| True DFAMS + M2 Forest (Qwen2.5-7B) | `forest_nat` | 28.01% | 73.42% | **37.58%** | 4.38 | 62.16% (75.0/25.0/0.0) | 11.32% | 75.68% | 0.0% / 0.0% | 72.0s | 16.66 GiB |
| ContextCite (NeurIPS'24, Qwen2.5-7B) | `flat_top5` | 19.46% | 80.89% | **30.18%** | 5.00 | 75.68% (96.4/12.5/0.0) | — | — | 0.0% / 0.0% | 1759.2s | 20.66 GiB |
| ContextCite (NeurIPS'24, Qwen2.5-7B) | `flat_sparse_pos` | 9.14% | 81.27% | **14.75%** | 15.19 | 75.68% (96.4/12.5/0.0) | — | — | 0.0% / 0.0% | 1759.2s | 20.66 GiB |
| FlashTrace (ICML'26 Oral, Qwen2.5-7B) | `flat_top5` | 24.86% | 97.30% | **38.71%** | 5.00 | 94.59% (100.0/75.0/100.0) | — | — | 0.0% / 0.0% | 275.9s | 29.26 GiB |
| FlashTrace Native (ICML'26 Oral) | `recursive_top5` | 24.86% | 96.40% | **38.67%** | 5.00 | 91.89% (100.0/75.0/0.0) | 26.63% | 78.38% | 0.0% / 0.0% | 275.9s | 29.26 GiB |
| FlashTrace + M2 Forest (Qwen2.5-7B) | `forest_nat` | 33.26% | 97.30% | **47.69%** | 4.30 | 94.59% (100.0/75.0/100.0) | 17.57% | 94.59% | 0.0% / 0.0% | 275.9s | 29.26 GiB |
| AT2 (ICML'25, Qwen2.5-7B) | `flat_top5` | 24.86% | 94.79% | **37.71%** | 5.00 | 91.89% (96.4/87.5/0.0) | — | — | 0.0% / 0.0% | 123.0s | 16.51 GiB |
| AT2 + M2 Forest (Qwen2.5-7B) | `forest_nat` | 62.43% | 98.17% | **72.23%** | 2.68 | 94.59% (100.0/87.5/0.0) | 22.22% | 97.30% | 0.0% / 0.0% | 123.0s | 16.51 GiB |
| MemoryFlow (Ours, Qwen2.5-7B) | `flat_top5` | 26.49% | 96.14% | **39.61%** | 5.00 | 91.89% (100.0/62.5/100.0) | — | — | 0.0% / 0.0% | 62.7s | 16.51 GiB |
| MemoryFlow (Ours, Qwen2.5-7B) | `flat_top10` | 14.32% | 99.61% | **24.04%** | 10.00 | 100.00% (100.0/100.0/100.0) | — | — | 0.0% / 0.0% | 62.7s | 16.51 GiB |
| MemoryFlow (Ours, Qwen2.5-7B) | `forest_nat` | 62.12% | 95.05% | **69.76%** | 2.62 | 89.19% (100.0/62.5/0.0) | 50.45% | 86.49% | 0.0% / 0.0% | 62.7s | 16.51 GiB |
| MemoryFlow (Q2.5-7B) + MiniCheck Gate | `forest_nat` | 39.28% | 61.26% | **44.23%** | 1.62 | 56.76% (71.4/12.5/0.0) | 46.84% | 54.05% | 69.8% / 35.1% | 62.7s | 16.51 GiB |
| MemoryFlow (Ours, Qwen3-8B) | `forest_nat` | 58.41% | 96.40% | **67.62%** | 2.92 | 91.89% (100.0/75.0/0.0) | 51.58% | 89.19% | 0.0% / 0.0% | 79.8s | 16.92 GiB |
| MemoryFlow (Q3-8B) + MiniCheck Gate | `forest_nat` | 37.95% | 62.61% | **44.17%** | 1.76 | 59.46% (71.4/25.0/0.0) | 48.72% | 56.76% | 69.8% / 35.1% | 79.8s | 16.92 GiB |

### 3B. `ModuleD-100` (58 Trajs / 100 Targets: 79 Supported, 21 Unsupported; up to `75.7K` Tokens)

| Method | Variant | Macro P | Macro R | **Sup F1** | Avg# | **C@10** (1s / 2s / 3+s) | **Hop F1** | Path Comp | ReportGen (80t) | Search (20t) | Time | Peak VRAM |
|:---|:---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| BM25 (CPU) | `flat_top5` | 25.06% | 55.09% | **32.55%** | 5.00 | 40.51% (60.0/60.0/14.7) | — | — | 30.89% | 40.98% | 3.6s | 0.00 GiB |
| BM25 + M2 Forest (CPU) | `forest_nat` | 23.90% | 38.20% | **27.52%** | 3.18 | 27.85% (50.0/40.0/5.9) | 10.79% | 29.11% | 24.63% | 42.20% | 3.6s | 0.00 GiB |
| Bespoke-MiniCheck-7B (EMNLP'24) | `flat_top5` | 27.34% | 63.80% | **35.74%** | 5.00 | 40.51% (95.0/32.0/14.7) | — | — | 34.10% | 44.08% | 550.1s | 69.75 GiB |
| Bespoke-MiniCheck-7B (FullDoc Gate) | `flat_fulldoc_thresh05` | 27.43% | 23.00% | **24.22%** | 0.41 | 18.99% (70.0/4.0/0.0) | — | — | 27.98% | 5.13% | 550.1s | 69.75 GiB |
| Bespoke-MiniCheck-7B + M2 Forest | `forest_nat` | 20.75% | 40.45% | **24.86%** | 7.28 | 26.58% (75.0/16.0/5.9) | 2.12% | 25.32% | 23.96% | 29.41% | 550.1s | 69.75 GiB |
| Bespoke-MiniCheck-7B + M2 (Gated) | `forest_nat_gated` | 12.23% | 22.57% | **14.23%** | 2.33 | 18.99% (60.0/12.0/0.0) | 1.74% | 16.46% | 16.19% | 4.26% | 550.1s | 69.75 GiB |
| True DFAMS (ACL'26, Qwen2.5-7B) | `flat_top5` | 19.49% | 43.13% | **25.41%** | 5.00 | 24.05% (50.0/24.0/8.8) | — | — | 24.82% | 28.42% | 449.4s | 24.40 GiB |
| True DFAMS + M2 Forest (Qwen2.5-7B) | `forest_nat` | 11.71% | 21.83% | **13.60%** | 5.91 | 12.66% (25.0/16.0/2.9) | 2.30% | 13.92% | 11.36% | 24.96% | 449.4s | 24.40 GiB |
| ContextCite (NeurIPS'24, Qwen2.5-7B) | `flat_top5` | 23.80% | 58.12% | **31.77%** | 5.00 | 49.37% (90.0/60.0/17.6) | — | — | 28.42% | 48.76% | 8417.2s | 31.97 GiB |
| ContextCite (NeurIPS'24, Qwen2.5-7B) | `flat_sparse_pos` | 35.44% | 59.47% | **39.69%** | 4.62 | 50.63% (90.0/60.0/20.6) | — | — | 41.52% | 30.38% | 8417.2s | 31.97 GiB |
| FlashTrace (ICML'26 Oral, Qwen2.5-7B) | `flat_top5` | 34.18% | 78.54% | **45.28%** | 5.00 | 65.82% (95.0/84.0/35.3) | — | — | 44.76% | 47.90% | 2862.3s | 35.65 GiB |
| FlashTrace Native (ICML'26 Oral) | `recursive_top5` | 35.44% | 80.78% | **46.65%** | 5.00 | 67.09% (100.0/84.0/35.3) | 36.66% | 62.03% | 45.65% | 51.75% | 2862.3s | 35.65 GiB |
| FlashTrace + M2 Forest (Qwen2.5-7B) | `forest_nat` | 42.54% | 83.80% | **53.52%** | 5.24 | 69.62% (100.0/92.0/35.3) | 24.38% | 73.42% | 54.65% | 47.78% | 2862.3s | 35.65 GiB |
| AT2 (ICML'25, Qwen2.5-7B) | `flat_top5` | 28.86% | 66.77% | **37.84%** | 5.00 | 51.90% (95.0/60.0/20.6) | — | — | 33.21% | 61.31% | 1457.9s | 23.81 GiB |
| AT2 + M2 Forest (Qwen2.5-7B) | `forest_nat` | 44.37% | 70.33% | **51.66%** | 4.56 | 55.70% (100.0/64.0/23.5) | 18.90% | 55.70% | 49.23% | 64.00% | 1457.9s | 23.81 GiB |
| MemoryFlow (Ours, Qwen2.5-7B) | `flat_top5` | 40.76% | 88.22% | **52.65%** | 5.00 | 75.95% (100.0/88.0/52.9) | — | — | 49.87% | 66.78% | 392.1s | 23.84 GiB |
| MemoryFlow (Ours, Qwen2.5-7B) | `flat_top10` | 22.53% | 94.61% | **34.90%** | 10.00 | 87.34% (100.0/96.0/73.5) | — | — | 32.16% | 48.79% | 392.1s | 23.84 GiB |
| MemoryFlow (Ours, Qwen2.5-7B) | `forest_nat` | 67.96% | 86.78% | **72.93%** | 3.72 | 68.35% (100.0/92.0/32.4) | 41.66% | 65.82% | 73.02% | 72.45% | 392.1s | 23.84 GiB |
| MemoryFlow (Q2.5-7B) + MiniCheck Gate | `forest_nat` | 28.10% | 35.65% | **30.25%** | 1.20 | 31.65% (70.0/32.0/8.8) | 24.84% | 31.65% | 33.82% | 12.12% | 392.1s | 23.84 GiB |
| MemoryFlow (Ours, Qwen3-8B) | `forest_nat` | 57.28% | 78.85% | **61.60%** | 4.32 | 59.49% (100.0/76.0/23.5) | 34.05% | 59.49% | 61.67% | 61.22% | 499.0s | 22.27 GiB |
| MemoryFlow (Q3-8B) + MiniCheck Gate | `forest_nat` | 24.36% | 33.54% | **26.84%** | 1.34 | 29.11% (70.0/24.0/8.8) | 21.21% | 29.11% | 30.21% | 9.74% | 499.0s | 22.27 GiB |

---

## 4. Table 2b — Complete 650-Target (All 6 Subsets) Module 2 Decoupled Forest Ablation (`Qwen2.5-7B-Instruct`)

All variants share the **exact same frozen 5 cross-role Diff Shapley heads** on `Qwen2.5-7B-Instruct` (`[(19,15), (15,1), (19,17), (16,0), (22,24)]`), verified bit-exact (`max_abs_diff = 0.00000000`) against the main Table 1 runs across all 6 subsets (`GenMem-Blind`, `DR2-100`, `WideSearch-80`, `ModB-150`, `ModC-120`, `ModD-100`).

| # | Module 2 Variant | GenMem-B | DR2-100 | WS-80 | ModB-150 | ModC-120 | ModD-100 | **6-DS P / R / F1** | **6-DS C@10** (`1s / 2s / 3+s`) | **Hop F1** | **Path Comp** | **Avg#** |
|---:|:---|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|---:|---:|
| 1 | `M1 Flat (Top-5)` | 42.52% | 47.94% | 39.61% | 40.43% | 37.25% | 52.65% | 34.58% / 75.97% / **43.40%** | **60.44%** (93.8 / 73.5 / 37.9) | 0.00% | 0.00% | 5.00 |
| 2 | `M1 Flat (Top-10)` | 30.34% | 32.20% | 24.04% | 30.78% | 33.70% | 34.90% | 20.91% / 83.89% / **30.99%** | **70.39%** (93.8 / 87.6 / 50.8) | 0.00% | 0.00% | 9.99 |
| 3a | `Naive Greedy Recursion (k=1, Max-Path)` | 52.52% | 51.26% | 90.54% | 42.11% | 18.36% | 58.06% | 72.83% / 45.31% / **52.14%** | **29.03%** (79.2 / 0.0 / 0.0) | 38.57% | 28.93% | 1.00 |
| 3b | `Naive Hard-Pruning (k=2, No Leaf Prune)` | 50.23% | 57.81% | 79.46% | 49.88% | 27.62% | 71.44% | 61.23% / 59.22% / **56.07%** | **39.91%** (82.8 / 34.8 / 0.0) | 41.21% | 38.15% | 2.20 |
| 3c | `Naive Hard-Pruning (k=2 + Leaf Prune)` | 50.59% | 58.60% | 79.46% | 50.59% | 27.77% | 72.21% | 62.07% / 58.98% / **56.54%** | **39.77%** (82.8 / 34.2 / 0.0) | 41.21% | 38.15% | 2.03 |
| 3d | `Narrow-Hop Pruning (k=3 + Leaf Prune)` | 54.71% | 60.67% | 73.42% | 49.85% | 32.81% | 73.68% | 58.29% / 65.72% / **57.52%** | **47.38%** (88.3 / 52.5 / 6.2) | 36.55% | 44.77% | 2.74 |
| 4a | `Wide Exploration Only (No Leaf Prune — All)` | 48.00% | 54.53% | 68.61% | 42.46% | 34.61% | 66.20% | 48.34% / 74.82% / **52.40%** | **55.84%** (88.9 / 66.7 / 16.3) | 28.32% | 51.62% | 6.72 |
| 4b | `Wide Exploration Only (No Leaf Prune — Cap@10)` | 48.64% | 57.57% | 68.68% | 44.88% | 35.83% | 67.14% | 49.78% / 73.90% / **53.79%** | **55.84%** (88.9 / 66.7 / 16.3) | 28.32% | 51.62% | 5.03 |
| 5 | `Decoupled Forest w/o Path Agg (Max-Path)` | 50.81% | 63.65% | 69.95% | 50.61% | 36.26% | 73.30% | 55.15% / 71.76% / **57.43%** | **53.45%** (88.9 / 63.2 / 13.2) | 28.32% | 51.62% | 3.80 |
| 6 | **`Full Decoupled Forest (MemoryFlow Default)`** | 50.78% | 63.26% | 69.76% | 51.47% | 35.30% | 72.93% | 54.95% / 71.61% / **57.25%** | **53.14%** (88.9 / 62.6 / 13.0) | 28.32% | 51.62% | 3.75 |

### Table 2b 650-Target Mechanistic Takeaways
1. **Provenance Collapse (Flat vs. Forest)**: `M1 Flat (Top-5 / Top-10)` yields `0.00%` Hop F1 / `0.00%` Path Completeness and trails Full Decoupled Forest by **`-13.85 pp` / `-26.26 pp`** 6-subset Macro F1 (`43.40%` / `30.99%` vs. `57.25%`).
2. **Multi-Source Collapse (Narrow Hard-Pruning vs. Wide Exploration)**: While `k=1` greedy appears artificially strong on single-source-heavy `WideSearch-80` (`90.54%` F1, yet `0.0%` 2s/3+s completeness), it **catastrophically collapses on multi-source compliance (`ModC-120`: `18.36%` vs `35.30%`, `0.0%` C@10!)** and `ModD-100` (`58.06%` vs `72.93%`). Across all 650 targets, `k=1` and `k=2` have **`0.0%` 3+-source completeness** and lose **`-22.69 pp` / `-13.47 pp` Path Completeness** (`28.93%` / `38.15%` vs **`51.62%`**) and **`-24.11 pp` / `-13.23 pp` C@10** vs Full Decoupled Forest. Even `k=3` still loses **`-5.76 pp` C@10**, **`-6.8 pp` 3+s**, **`-5.89 pp` Recall**, and **`-6.85 pp` Path Completeness** (`44.77%` vs `51.62%`).
3. **Precision Collapse (Wide Only vs. Adaptive Leaf Pruning)**: Removing adaptive leaf pruning (`cum=0.90, rel=0.10`) inflates `Avg#` from `3.75` to **`6.72`** (`+79.2%` noisy leaves), slashing 6-subset Precision by **`-6.61 pp`** (`54.95% → 48.34%`) and Macro F1 by **`-4.85 pp`** (`57.25% → 52.40%`, or `-3.46 pp` even with a hard Cap@10).

---

## 5. 0-OOM & Post-Run GPU Release Audit

- **0 OOM Verification**: Across all **180 new targets** (`WideSearch-80` + `ModuleD-100`, up to `75,740` tokens) and all **650 total targets**, every single paradigm recorded **`oom_fallbacks = 0`** and **`missing_predictions = 0`**:
  - `MemoryFlow (Q2.5-7B)`: `0` OOMs, `1,810.0s` total (`62.7s` WS-80 + `392.1s` MD-100), peak `23.84 GiB`.
  - `MemoryFlow (Q3-8B)`: `0` OOMs, `2,371.9s` total (`79.8s` WS-80 + `499.0s` MD-100), peak `22.27 GiB`.
  - `AT2 (ICML'25)`: `0` OOMs, `5,044.6s` total (`123.0s` WS-80 + `1,457.9s` MD-100), peak `23.82 GiB`.
  - `True DFAMS (ACL'26)`: `0` OOMs, `2,172.7s` total (`72.0s` WS-80 + `449.4s` MD-100), peak `24.40 GiB`.
  - `Bespoke-MiniCheck-7B (EMNLP'24, vLLM)`: `0` OOMs, `3,129.8s` total (`109.5s` WS-80 + `550.1s` MD-100), peak `69.75 GiB`.
  - `FlashTrace (ICML'26 Oral, Qwen2.5-7B)`: `0` OOMs, `13,000.8s` total (`275.9s` WS-80 + `2,862.3s` MD-100), peak `38.84 GiB`.
  - `FlashTrace (ICML'26 Oral, Qwen3-8B, Panel B)`: `0` OOMs, `0` NaNs, `29,897.9s` total (`259.8s` GM-100 + `447.2s` WS-80 + `3,630.5s` ModC-120 + `5,147.2s` MD-100 + `7,789.1s` ModB-150 + `12,624.1s` DR2-100; `100` YaRN calls, max seq `75,719`), peak `41.50 GiB`, `o_proj` SHA-256 unchanged (`d4ec1dc94061f33b...`).
  - `ContextCite (NeurIPS'24, Native Flat Option A)`: `0` OOMs, `29,182.2s` (`8.11 hours`) total (`1,759.2s` WS-80 + `8,417.2s` MD-100), peak `31.97 GiB`.
  - `BM25 (CPU)`: `26.6s` total (`1.1s` WS-80 + `3.6s` MD-100), `0.00 GiB` VRAM.
- **Post-Run GPU Release Audit**:
  - **`243` GPU 7** (`nvidia-smi -i 7` at `2026-12-21T20:13Z`): **`0 MiB / 81920 MiB | 0% util | 0 compute processes`** (completely released).
  - **`244` GPU 1** (`ps -ef` & `nvidia-smi -i 1` at `2026-12-21T20:13Z`): **0 processes belonging to `songzhengxing_intern`** remain on `244` (our Stages 1–3 cleanly released GPU 1 at `14:49Z` before other cluster users `lrq` and `qiuzh` subsequently occupied GPU 1).
  - **`244` GPU 5** (`nvidia-smi -i 5` & `ps -u songzhengxing_intern` after Panel B completion): **`2567 MiB / 81920 MiB | 0% util | 0 processes belonging to songzhengxing_intern`** (only the 4 permanent `root` `ragflow` processes remain).
