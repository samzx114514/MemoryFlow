# MemoryFlow: Tracing How Information Flows and Transforms in Agent Harnesses

**MemoryFlow** is a white-box, training-free provenance tracing framework that reconstructs multi-hop information lineages across multi-call LLM agent trajectories. Instead of treating an agent's final output as a black box or paying quadratic perturbation costs, MemoryFlow performs a one-time **Differential Shapley head probe** on a tiny calibration split ($N = 18$ trajectories) to identify $K = 5$ sparse provenance attention heads, and then runs **streaming, layer-truncated, prefill-reused recursive forest tracing** at inference time with zero model fine-tuning.

> **Branch:** `acl2027-release` — Complete ACL 2027 / ARR research release containing verified evaluation & experiment code (`memoryflow/`), authoritative 650-target JSON scoreboards (`results/`), a plug-and-play visualization kit (`plot_data/`), the current ARR LaTeX manuscript (`paper/acl_arr_draft/`), and full audit reports & team handbooks (`docs/`).

---

## 1. Architecture Overview

MemoryFlow operates in two cleanly decoupled stages:

1. **Phase 1 — One-Time Differential Shapley Head Probing (`memoryflow/core/`)**
   - Given a frozen open-weight backbone, we run paired full vs. gold-ablated forward/backward passes on $N = 18$ probe trajectories (46 targets; ~9–15 min once per model, zero weight updates verified via `o_proj` SHA-256).
   - Computing the second-order Differential Shapley contrast $\Delta \phi_{\ell, h} = \phi^{\text{full}}_{\ell, h} - \phi^{\text{no-gold}}_{\ell, h}$ combined with an evidence-focus ratio gate isolates the **Top-$K = 5$ provenance heads** (e.g., `(L19, H15)` is rank-1 with 100% Top-1 stability at $N = 18$ on `Qwen2.5-7B-Instruct`).
   - For hybrid sliding-window architectures (`Gemma-3-12B-it`), restricting probing to **global full-attention layers** (`layer % 6 == 5`) prevents sliding-window masking collapse and lifts 6-dataset Macro F1 from `12.93` to `57.77` (+44.84 F1).

2. **Phase 2 — Streaming Sparse Recursive Forest Tracing (`memoryflow/experiments/`)**
   - Truncates forward execution immediately after the deepest selected provenance head (`L <= 22` on Qwen2.5-7B) and computes attention scores *only* for the $K = 5$ heads in streaming $O(T_{\text{target}} \cdot T_{\text{ctx}})$ memory (zero full $N \times N$ materialization; handles 83k+ token agent trajectories with 0 OOM fallbacks).
   - Reconstructs multi-hop provenance forests recursively across tool calls, intermediate notes, and compaction checkpoints while **reusing per-call prefill states** across all target claims in the same call ($25.19\times$ speedup at $M = 20$ claims/report).

---

## 2. Benchmark Summary (650 Targets across 6 Agentic Subsets)

All experiments are evaluated on a frozen **650-target** benchmark (599 leak-free evaluation targets when holding out the 51 probe-split targets in Multi-Hop QA) spanning 6 real-world agentic paradigms:

| # | Public Subset Name | Targets | Domain & Harness Type | Frozen SHA-256 (Prefix) |
|---|---|---:|---|---|
| 1 | **QA (Multi-Hop QA)** *(Blind-49 / Full-100)* | 100 *(49 blind)* | Multi-turn research QA trajectories (probe split = 51, blind eval = 49) | `f11c0fa3...` *(blind: `66ea269a...`)* |
| 2 | **DeepResearch-2** | 100 | Long-horizon multi-search synthesis reports (up to 83k tokens) | `9d11e8b0...` |
| 3 | **WideSearch** | 80 | Broad tabular web-information gathering agents | `fc3d68be...` |
| 4 | **Code & Tool-Use (Module B)** | 150 | SWE-bench / τ²-bench / multi-tool coding & debugging trajectories | `da9c17b0...` |
| 5 | **Agentic RAG (Module C)** | 120 | Multi-step retrieval, document reading, and evidence aggregation | `541bc981...` |
| 6 | **Compaction & State (Module D)** | 100 | Context-compaction, scratchpad, and memory-consolidation trajectories | `069aaff2...` |
| — | **Total Frozen Benchmark** | **650** *(599 blind)* | **6 paradigms, 10+ generator model families** | See [data/README.md](data/README.md) |

---

## 3. Headline Verified Results

All numbers below are pulled verbatim from [`results/`](results/) and [`plot_data/figure_tables/`](plot_data/figure_tables/).

### Table 1 — Main 6-Paradigm Benchmark (6-Dataset Leak-Free Macro, $N = 599$ Blind Targets)

| Paradigm | Method (Backbone) | Output Mode | Macro F1 | Prec. | Recall | C@10 | Hop F1 | PathC | 650-Target Time | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Lexical | BM25 (CPU) | `forest_nat` | 36.92 | 31.50 | 56.71 | 40.37 | 12.46 | 42.70 | 0.44 min | 0.00 GiB |
| 2. NLI Fact-Check | Bespoke-MiniCheck-7B (EMNLP'24) | `flat_top5` | 23.36 | 17.40 | 47.72 | 32.80 | 0.00 | 0.00 | 52.16 min | 69.75 GiB |
| 3. FFN DIF Probe | True DFAMS (ACL'26, Qwen2.5-7B) | `flat_top5` | 27.08 | 20.77 | 50.57 | 33.14 | 0.00 | 0.00 | 36.21 min | 24.40 GiB |
| 4. Perturbation LASSO | ContextCite (NeurIPS'24, Qwen2.5-7B) | `flat_top5` | 29.66 | 22.87 | 56.01 | 42.11 | 0.00 | 0.00 | 486.37 min | 31.97 GiB |
| 5. Training-Free IFR | FlashTrace Native (ICML'26 Oral, Q2.5-7B) | `recursive_top5` | 40.26 | 31.39 | 72.53 | 57.32 | **30.83** | 51.57 | 216.68 min | 38.84 GiB |
| 5. Training-Free IFR | FlashTrace + M2 Forest (Q2.5-7B) | `forest_nat` | 47.10 | 39.83 | 72.78 | 57.28 | 15.48 | 60.74 | 216.68 min | 38.84 GiB |
| 5. Training-Free IFR | FlashTrace + M2 Forest (Qwen3-8B, Panel B) | `forest_nat` | 47.44 | 39.94 | **73.52** | 56.74 | 15.92 | **62.26** | 498.30 min | 41.50 GiB |
| 6a. Attention Probe | AT2 + M2 Forest (ICML'25, Qwen2.5-7B) | `forest_nat` | 51.67 | 46.66 | 68.39 | 51.20 | 15.24 | 57.62 | 84.08 min | 23.82 GiB |
| **6b. Ours** | **MemoryFlow (Qwen2.5-7B)** | **`forest_nat`** | **57.25** | **54.95** | 71.61 | 53.14 | 28.32 | 51.62 | **30.17 min** | **23.84 GiB** |
| **6b. Ours** | **MemoryFlow (Qwen3-8B)** | **`forest_nat`** | **54.17** | 51.29 | 70.33 | 53.17 | 26.95 | 52.95 | 39.53 min | 22.27 GiB |

### Table 2a & K-Sweep — Head Selection Mechanism Ablation (Qwen2.5-7B, 6-DS Macro `forest_nat`)

- **Random 5 Heads (3-seed mean):** `30.73` F1 (17.34–55.78 high variance)
- **Function-Vector Mean / L2:** `12.99` / `12.98` F1; **FV Cosine-Distance (Hard-Filtered Top-5):** `52.91` F1
- **1st-Order GradTrace:** `9.33` F1; **Undifferentiated Shapley:** `22.37` F1
- **Differential Shapley (w/o EvR gate):** `55.76` F1 → **MemoryFlow Default ($K = 5$ w/ EvR gate):** **`57.41`** F1 (`57.25` in Table 1 default config; optimal peak across $K \in \{1, 2, 3, 5, 8, 12, 16\}$)
- **Forward Attention Mass Top-5 (Oracle Diagnostic):** `58.50` F1
- **Probe-Size Stability:** Anchor head `(L19, H15)` reaches 100% Top-3 stability by $N = 16$ and 100% Top-1 stability at $N = 18$ trajectories.

### Table 3 — Systems Efficiency & Multi-Claim Amortization (A800 80GB, Qwen2.5-7B)

- **Workload 3A (49 trajectories, 124 targets):**
  - `C1` Full-Layer (28L, 784H): `522.08 s` GPU / `523.13 s` wait (`1.00×`, F1 `61.73`)
  - `C2` + Sparse Top-5 Heads (`L <= 22`): `166.61 s` GPU / `171.11 s` wait (`3.13×` GPU, F1 `63.14`)
  - `C3` + Intra-Call Prefill Reuse: `88.65 s` GPU / `90.94 s` wait (`5.89×` GPU, `5.75×` wait)
  - `C5` + Async Inter-Call Pipeline: `88.65 s` GPU / **`56.71 s`** post-delivery wait (**`9.22×`** wait speedup, lossless F1 `63.14`)
- **Workload 3B (DR2 Multi-Claim Amortization, $M = 1 \to 20$ claims/report across 10 long reports):**
  - At $M = 20$ (200 claims): Full-784H takes `576.71 s` (`2,883.5 ms/claim`) vs. **MemoryFlow-Reuse `22.90 s` (`114.5 ms/claim`)** — a **`25.19×`** speedup with fixed `20.64 GiB` peak VRAM.

### Table 4a — Cross-Scale & Cross-Family Generalization (8 Backbones across 4 Model Families)

| Model Family | Backbone | Params | 6-DS Macro F1 | Hop F1 | PathC | 650-Target Time | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|
| **Llama-3** | **Llama-3.1-8B-Instruct** | 8B | **58.12** | 29.43 | 53.28 | **20.61 min** | 23.00 GiB |
| **Gemma-3** | **Gemma-3-12B-it (Global-Only)** | 12B | **57.77** | **29.90** | **54.08** | 71.49 min | 30.96 GiB |
| **Qwen-2.5** | **Qwen2.5-7B-Instruct** | 7B | **57.25** | 28.32 | 51.62 | 30.17 min | 23.84 GiB |
| **Qwen-2.5** | Qwen2.5-1.5B-Instruct | 1.5B | 54.73 | 26.86 | 51.02 | **10.16 min** | **7.36 GiB** |
| **Qwen-3** | Qwen3-8B | 8B | 54.17 | 26.95 | 52.95 | 39.53 min | 22.27 GiB |
| **Qwen-3** | Qwen3-14B | 14B | 54.17 | 25.60 | 54.21 | 50.04 min | 37.09 GiB |
| **Qwen-3** | Qwen3-4B | 4B | 52.24 | 25.59 | 52.60 | 21.94 min | 12.78 GiB |
| **Mistral** | Mistral-Nemo-12B-Instruct | 12B | 50.05 | 24.52 | 48.80 | 29.29 min | 31.96 GiB |
| *Ablation* | *Gemma-3-12B-it (Unfiltered SWA)* | *12B* | *12.93* | *7.09* | *9.71* | *45.01 min* | *30.97 GiB* |

### Cross-Model Replay (Black-Box Closed Frontier Agents Traced by Open 7B/8B Replay Models)

Because MemoryFlow traces trajectories via teacher-forced replay, a small open-weight tracer accurately attributes trajectories generated by **closed-source frontier models** (`GPT-4o`, `GPT-5`, `Claude-3.7`, `Claude-Opus-4.6`, `DeepSeek-R1/V4`, `Kimi-K2.6`, `Grok-4.20`):
- **All Closed Frontier Combined ($N = 132$ targets):** `Qwen2.5-7B` achieves **`51.06`** F1 (`Llama-3.1-8B`: `50.33`), outperforming `AT2 + M2` (`42.47`) and `FlashTrace + M2` (`42.81`).
- **All Cross-Model Open/API ($N = 470$ targets, excluding self-replay):** `Llama-3.1-8B` achieves **`54.46`** F1 (`Qwen2.5-7B`: `54.22`, `Gemma-3-12B Global`: `53.80`).

### Table 4b — Downstream Application: Failure Attribution Context Pruning ($N = 94$ Failed Trajectories, Judge = Qwen3-14B)

- **Full Unpruned Trajectory:** `18,285` avg prompt tokens, `468.8 s` judge time, `±3 Acc = 58.51%`, `MAE = 6.28` calls.
- **MemoryFlow-Pruned Context (51.9% token compression, `8,794` avg tokens, `3.39×` faster judge at `138.4 s`):** Achieves the **lowest MAE of all methods (`5.46` calls, beating Full Trajectory's `6.28`)** and highest `±3 Acc` among all pruners (`54.26%` vs. BM25 `45.74%`, AT2 `45.74%`, Recency `41.49%`), with `+14.81 pp` gain over Full Trajectory on long SWE-pro failures (`44.44%` vs `29.63%`).

---

## 4. Repository Directory Map

```text
MemoryFlow/
├── README.md                         # Project overview & verified headline tables
├── .gitignore                        # Allows plot_data/shapley_matrices/**/*.npz; blocks weights/raw data/secrets
├── memoryflow/                       # Core verified codebase
│   ├── core/                         # Canonical mf_common.py, Differential Shapley probing & cross-model runners
│   ├── eval/                         # Authoritative evaluator (score_module_a.py) & schema validator (validate_output.py)
│   ├── experiments/                  # Reproducible runners organized by paper table:
│   │   ├── table1_main_650/          # 6-paradigm 650-target runners & master aggregator
│   │   ├── panelb_flashtrace_qwen3/  # Panel B FlashTrace Qwen3-8B (with QK-Norm fix)
│   │   ├── table2a_ksweep_probe/     # Head-selection ablation, K-sweep, probe stability & Table 4a Qwen scale
│   │   ├── table2b_table3/           # M2 forest ablation (Table 2b) & systems efficiency benchmark (Table 3)
│   │   ├── table4a_cross_family/     # Cross-family runners (Llama-3.1, Mistral-Nemo, Gemma-3 global/unfiltered)
│   │   └── table4b_attribution/      # Downstream failure attribution pruning benchmark
│   └── data_pipeline/                # Benchmark construction, conversion & forensic audit scripts (module_a..d)
├── results/                          # 11 authoritative verified JSON scoreboards (~2 MB total)
├── plot_data/                        # Plug-and-play visualization kit for figures (~0.6 MB total)
│   ├── README.md                     # Column definitions & plotting recipes for Fig A / B / C
│   ├── build_figure_tables.py        # Reproducible JSON -> CSV generator
│   ├── shapley_matrices/             # 5 LxH Differential Shapley .npz + probe_summary.json across 4 families
│   └── figure_tables/                # 6 flat CSVs (Pareto, Table 3, Amortization, K-sweep, Gemma-3, Cross-Model)
├── paper/
│   └── acl_arr_draft/                # Current ACL ARR LaTeX manuscript baseline (memoryflow.tex + sections + figs)
├── data/
│   └── README.md                     # Frozen 650-target dataset inventory, SHA-256 checksums & server paths
└── docs/
    ├── reports/                      # 7 authoritative experiment reports (Table 1 through Cross-Model Replay)
    └── guides/                       # Team task allocation, final revision TODO checklist & writing guide
```

---

## 5. Quickstart: Reproducing Plots & LaTeX

### Regenerate Figure CSV Tables from Verified Scoreboards
```bash
python plot_data/build_figure_tables.py
```
This deterministically regenerates all 6 CSVs in `plot_data/figure_tables/` directly from `results/*.json`. See [plot_data/README.md](plot_data/README.md) for `.npz` array keys, CSV schemas, and plotting blueprints for Figures A, B, and C.

### Compile the ACL ARR LaTeX Draft
```bash
cd paper/acl_arr_draft
pdflatex memoryflow.tex && bibtex memoryflow && pdflatex memoryflow.tex && pdflatex memoryflow.tex
```

### Evaluate Any Prediction File Against Gold Annotations
```bash
python memoryflow/eval/score_module_a.py \
  --gold /path/to/<subset>_gold_v1.json \
  --pred /path/to/<predictions>.json \
  --out  /path/to/<eval_out>.json
```
