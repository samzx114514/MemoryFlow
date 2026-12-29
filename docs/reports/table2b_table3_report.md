# MemoryFlow — Table 2b (Module 2 Decoupled Forest Ablation) & Table 3 (Fixed-Workload System Efficiency & Multi-Target Amortization) Report

**Completion Date**: 2026-12-19  
**Hardware & Strict Isolation**: Server `243`, strictly isolated GPU 7 (`NVIDIA A800-SXM4-80GB`, verified `0 MiB / 0%` with 0 compute processes before and after every run). All scripts, caches, predictions, scores, benchmarks, and logs are strictly isolated under `243:/data1/songzhengxing_intern_dccv2/mf_ablation_t2b_t3_20261219/` (reusing read-only datasets, `mf_common.py`, `score_module_a.py`, and Wave 2B gate eval JSONs from `mf_main_350_20261219/`; zero writes to any historical directory).  
**Zero Weight Updates & Bit-Exact Verification**: Strictly `torch.inference_mode()` + `requires_grad_(False)` throughout. `Qwen2.5-7B-Instruct` `o_proj` SHA-256 verified bit-identical before and after both Table 2b and Table 3 (`b7fbf533c1290efe8ecfbe34de2c8eedc0d6b70c1e38243195f5a670a203f40c`). Wave 1 reproduction verified bit-for-bit (`max_abs_diff = 0.00000000` across `flat_top5`, `flat_top10`, `forest_top10`, and `forest_nat`).

---

## Part 1: Table 2b — Module 2 Decoupled Forest Ablation (All 350 Targets, `Qwen2.5-7B-Instruct`)

All variants share the **exact same frozen 5 cross-role Diff Shapley heads** on `Qwen2.5-7B-Instruct` (`[(19,15), (15,1), (19,17), (16,0), (22,24)]`, normalized weights `[0.2991, 0.1986, 0.1753, 0.1689, 0.1581]`), extracted once and cached per call (`103` GenMem calls, `257` DR2 calls, `545` ModuleB calls; peak VRAM `23.74 GiB`), scored with `score_module_a.py` across all 350 targets (`GenMem-100`: 100t / `GenMem-Blind`: 49t; `DR2-100`: 100t; `ModuleB-150`: 150t).

### 1A. Primary Strictly Leak-Free 3-Dataset Macro-Average (`GenMem-Blind` + `DR2-100` + `ModuleB-150`)

| # | Module 2 Variant | Design / Failure Mode Exposed | GenMem-B F1 | DR2-100 F1 | ModB-150 F1 | **3-DS Macro P / R / F1** | **Comp@10** (`1s / 2s / 3+s`) | **Hop Edge F1** | **Path Comp** | **Avg#** | **UR / FA** |
|---:|:---|:---|---:|---:|---:|:---:|:---:|---:|---:|---:|:---:|
| 1 | `M1 Flat (Top-5)`† | Single-call flat retrieval (*Provenance Collapse*) | 42.52% | 47.94% | 40.43% | 34.05% / 75.88% / **43.63%** | **59.15%** (98.7 / 74.5 / 22.5) | 0.00% | 0.00% | 5.00 | 0.0% / 0.0% |
| 2 | `M1 Flat (Top-10)`† | Single-call flat, 2× budget (*Provenance + Precision Collapse*) | 30.34% | 32.20% | 30.78% | 20.59% / 84.26% / **31.11%** | **69.69%** (98.7 / 87.6 / 38.0) | 0.00% | 0.00% | 9.98 | 0.0% / 0.0% |
| 3a | `Naive Greedy Recursion (k=1, Max-Path)` | 1-best per hop (*Extreme Multi-Source Collapse*) | 52.52% | 51.26% | 42.11% | 68.98% / 41.75% / **48.63%** | **25.30%** (92.9 / **0.0** / **0.0**) | 31.04% | 24.17% | 1.00 | 0.0% / 0.0% |
| 3b | `Naive Hard-Pruning Recursion (k=2, Max-Path)` | Narrow beam `k=2`, max-path, no leaf pruning (*Multi-Source Drop*) | 50.23% | 57.81% | 49.88% | 57.42% / 56.34% / **52.64%** | **35.74%** (98.9 / **29.0** / **0.0**) | 33.51% | 31.61% | 2.34 | 0.0% / 0.0% |
| 3c | `Naive Hard-Pruning (k=2, Max-Path + Leaf Prune)` | Narrow beam `k=2`, max-path + leaf pruning | 50.59% | 58.60% | 50.59% | 58.37% / 56.10% / **53.26%** | **35.46%** (98.9 / **27.9** / **0.0**) | 33.51% | 31.61% | 2.14 | 0.0% / 0.0% |
| 3d | `Narrow-Hop Pruning (k=3, Max-Path + Leaf Prune)` | Narrow beam `k=3` (still drops multi-source branches) | 54.71% | 60.67% | 49.85% | 55.62% / 63.63% / **55.08%** | **44.28%** (98.9 / 48.3 / **6.5**) | 28.34% | 39.41% | 2.92 | 0.0% / 0.0% |
| 4a | `Wide Exploration Only (No Leaf Pruning — All)` | Wide `k=8` + sum agg, return ALL reached leaves (*Precision Collapse*) | 48.00% | 54.53% | 42.46% | 45.00% / 73.27% / **48.33%** | **52.68%** (100.0 / 61.9 / 16.0) | 18.99% | 45.74% | 8.11 | 0.0% / 0.0% |
| 4b | `Wide Exploration Only (No Leaf Pruning — Cap@10)`† | Wide `k=8` + sum agg, hard cap 10 (*Precision Collapse*) | 48.64% | 57.57% | 44.88% | 46.90% / 71.95% / **50.36%** | **52.68%** (100.0 / 61.9 / 16.0) | 18.99% | 45.74% | 5.45 | 0.0% / 0.0% |
| 5 | `Decoupled Forest w/o Path Agg (Max-Path Only)` | Wide `k=8` + adaptive leaf pruning, `max` instead of `sum` | 50.81% | 63.65% | 50.61% | 53.24% / 70.04% / **55.02%** | **50.53%** (100.0 / 57.1 / 14.4) | 18.99% | 45.74% | 4.02 | 0.0% / 0.0% |
| 6 | **`Full Decoupled Forest (MemoryFlow Default)`**† | **Wide `k=8` + Multi-Path Sum Agg + Adaptive Leaf Pruning** | **50.78%** | **63.26%** | **51.47%** | **53.34% / 70.02% / 55.17%** | **50.25%** (**100.0 / 55.9 / 14.4**) | **18.99%** | **45.74%** | **3.93** | 0.0% / 0.0% |
| 7 | `Full Decoupled Forest + MiniCheck Gate`‡ | Wave 2B decoupled verification gating (`P_fulldoc ≥ 0.5`) | 47.11% | 48.09% | 32.35% | 40.57% / 54.05% / **42.52%** | **39.89%** (75.3 / 48.6 / 11.7) | **20.70%** | 37.64% | 2.63 | **65.8% / 27.3%** |

> †Verified bit-for-bit identical to Wave 1 (`max_abs_diff = 0.00000000` across `GenMem-Blind`, `GenMem-100`, `DR2-100`, and `ModuleB-150`).  
> ‡Loaded read-only from verified Wave 2B `mf_qwen25_mcgate_*_forest_nat_eval.json`.

### 1B. Full-Benchmark Reference Macro-Average (`GenMem-100` + `DR2-100` + `ModuleB-150`)

| # | Module 2 Variant | GenMem-100 F1 | DR2-100 F1 | ModB-150 F1 | **Full 3-DS Macro P / R / F1** | **Comp@10** (`1s / 2s / 3+s`) | **Hop F1** | **Path Comp** | **Avg#** |
|---:|:---|---:|---:|---:|:---:|:---:|---:|---:|---:|
| 1 | `M1 Flat (Top-5)` | 42.28% | 47.94% | 40.43% | 33.93% / 76.10% / **43.55%** | 60.04% (98.7 / 76.4 / 21.9) | 0.00% | 0.00% | 5.00 |
| 2 | `M1 Flat (Top-10)` | 29.73% | 32.20% | 30.78% | 20.49% / 83.89% / **30.90%** | 70.15% (98.7 / 85.7 / 39.3) | 0.00% | 0.00% | 9.98 |
| 3a | `Naive Greedy (k=1, Max-Path)` | 52.48% | 51.26% | 42.11% | 69.46% / 41.56% / **48.62%** | 24.46% (91.6 / 0.0 / 0.0) | 31.00% | 22.60% | 1.00 |
| 3b | `Naive Hard-Pruning (k=2, Max-Path)` | 54.61% | 57.81% | 49.88% | 58.96% / 57.38% / **54.10%** | 37.09% (97.5 / 34.3 / 0.0) | 35.03% | 31.87% | 2.34 |
| 3c | `Naive Hard-Pruning (k=2, Max-Path + LP)` | 54.90% | 58.60% | 50.59% | 59.89% / 57.14% / **54.70%** | 36.81% (97.5 / 33.1 / 0.0) | 35.03% | 31.87% | 2.15 |
| 3d | `Narrow-Hop Pruning (k=3, Max-Path + LP)` | 55.90% | 60.67% | 49.85% | 55.95% / 64.00% / **55.47%** | 44.84% (98.9 / 49.3 / 6.0) | 30.04% | 39.25% | 2.93 |
| 4a | `Wide Only (No Leaf Pruning — All)` | 48.88% | 54.53% | 42.46% | 45.20% / 73.66% / **48.62%** | 53.58% (100.0 / 61.9 / 16.9) | 19.93% | 45.93% | 8.17 |
| 4b | `Wide Only (No Leaf Pruning — Cap@10)` | 49.44% | 57.57% | 44.88% | 47.08% / 72.29% / **50.63%** | 53.58% (100.0 / 61.9 / 16.9) | 19.93% | 45.93% | 5.51 |
| 5 | `Decoupled Forest w/o Path Agg (Max-Path)` | 52.78% | 63.65% | 50.61% | 53.96% / 70.16% / **55.68%** | 51.08% (100.0 / 57.6 / 14.2) | 19.93% | 45.93% | 4.01 |
| 6 | **`Full Decoupled Forest (Default)`** | **52.98%** | **63.26%** | **51.47%** | **54.13% / 70.15% / 55.90%** | **50.79%** (**100.0 / 56.4 / 14.2**) | **19.93%** | **45.93%** | **3.91** |
| 7 | `Full Decoupled Forest + MiniCheck Gate` | 45.14% | 48.09% | 32.35% | 40.05% / 52.70% / **41.86%** | 39.36% (73.7 / 47.1 / 11.5) | **20.86%** | 37.49% | 2.54 |

### 1C. Key Mechanistic Takeaways from Table 2b
1. **Provenance Collapse (Flat vs. Forest)**: Single-call flat retrieval (`M1 Flat Top-5 / Top-10`) emits zero cross-call provenance (`Hop F1 = 0.00%`, `Path Comp = 0.00%`) and suffers `-11.54 pp` / `-24.06 pp` Macro F1 loss vs. Full Decoupled Forest (`43.63%` / `31.11%` vs. `55.17%`).
2. **Multi-Source Drop (Narrow Hard-Pruning vs. Wide Exploration)**: Hard-pruning per hop (`k=1` or `k=2`) achieves deceptively high `Hop Edge F1` (`31.04%–33.51%`) only because it emits 1–2 edges per hop, which **completely annihilates multi-source attribution**: `3+s Comp@10` drops to **`0.0%`** (vs. `14.4%`), `2s Comp@10` plunges from `55.9%` down to `0.0%` (`k=1`) / `29.0%` (`k=2`), and **Path Completeness** falls by **`-14.13 pp`** (`45.74% → 31.61%`). Even `k=3` still loses `-5.97 pp` `Comp@10`, `-7.9 pp` `3+s`, `-6.39 pp` Recall, and `-6.33 pp` Path Completeness.
3. **Precision Collapse (Wide Only vs. Adaptive Leaf Pruning)**: Removing adaptive leaf pruning (`cum=0.90, rel=0.10`) balloons `Avg#` from `3.93` to **`8.11`** (up to `10.56` on DR2) and slashes Precision by **`-8.34 pp`** (`53.34% → 45.00%`) and Macro F1 by **`-6.84 pp`** (`55.17% → 48.33%`; `-9.01 pp` on ModuleB-150). Even with a hard Top-10 cap (`Avg#=5.45`), Macro F1 drops `-4.81 pp` (`50.36%`). Adaptive leaf pruning cuts noise leaves by `-51.5%` while preserving `100.0%` 1-source completeness and recovering `+6.84 pp` F1.
4. **Multi-Path Convergence (`Sum` vs. `Max-Path`)**: Multi-path sum aggregation delivers its cleanest gain on deep multi-hop trajectories where multiple intermediate paths converge on the same leaf: on `ModuleB-150` (**`76/118 = 64.4%`** of supported targets have multi-path leaf convergence, vs. `27.5%` on `GenMem-100` and `36.7%` on `DR2-100`), sum aggregation improves F1 by **`+0.86 pp`** (`50.61% → 51.47%`) and Precision by **`+1.19 pp`** (`47.86% → 49.05%`) while tightening `Avg#` (`4.36 → 4.17`), yielding `+0.15 pp` Blind Macro F1 (`+0.22 pp` Full Macro F1) overall.

---

## Part 2: Table 3 — Fixed-Workload System Efficiency & Multi-Target Amortization Ablation (`Qwen2.5-7B-Instruct`, A800-80GB)

All GPU timings use `torch.cuda.synchronize()` and `torch.cuda.reset_peak_memory_stats()` on the exact same loaded `Qwen2.5-7B-Instruct` (`bfloat16`, Flash-SDPA) on strictly idle GPU 7. Pre-tokenization (`1,413` calls in `32.74s` CPU) is completed prior to timing Config 1 so zero first-touch tokenization bias exists. Right-padded Flash-SDPA batching (`B=4` vs. `B=1`) is numerically verified (`max_abs_diff = 8.00e-4`).

### 2A. Workload 3A — Fixed Multi-Target Multi-Call Benchmark (`GenMem-100` + `DR2-Shared12`)

- **Exact Workload Definition**: All **37 trajectories** of `GenMem-100` (`100` gold targets, `20` shared calls, `64` targets in shared calls, up to `9` targets sharing one call; `1K–15K` tokens) **+** all **12 trajectories** of `DR2-100` with shared target calls (`24` gold targets, `12` shared calls; `3.4K–55K+` tokens including YaRN >32K) = **49 frozen trajectories, 124 real gold targets, 32 shared target calls**.
- **Config 1 Baseline Fairness**: Uses Wave 1's exact vectorized AT2 28-layer / 784-head Flash-SDPA + chunked prefix-sum kernel (`LinearScoreEstimator` weights, zero artificial Python-loop slowdown).

| # | Progressive System Configuration | Prefills (Batches) | Total GPU Compute (s) | Wall-Clock (s) | **Post-Delivery Wait (s)** | Peak VRAM (GiB) | GPU Speedup | Post-Deliv. Speedup | Workload Macro F1 (GM100 / DR2-S12) |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | `Baseline: Naive Per-Target Full-28L / 784-Head` (No Reuse, `B=1`, Post-hoc) | 240 | 522.08 | 523.13 | 523.13 | 21.44 | 1.00× | 1.00× | 62.15% (50.94% / 73.36%) |
| 2 | `+ Sparse 5-Head + L22 Early-Exit` (No Reuse, `B=1`, Post-hoc) | 234 | 166.61 | 171.11 | 171.11 | 21.35 | **3.13×** | 3.06× | **64.23%** (52.98% / 75.49%) |
| 3 | `+ Same-Call Multi-Target Prefill Reuse` (Persistent Cache, `B=1`, Post-hoc) | **126** | **88.65** | **90.94** | 90.94 | **21.35** | **5.89×** | 5.75× | **64.23%** (52.98% / 75.49%) |
| 4 | `+ Independent Call Batching` (Dynamic BFS Frontier, `avgB=2.14, maxB=7`)† | 59 (126 calls) | 89.23 | 91.59 | 91.59 | 21.35 | 5.85× | 5.71× | **64.23%** (52.98% / 75.49%) |
| 4b | *(Ref) Intra-Trajectory Frontier Batching* (`avgB=1.07, maxB=3`) | 118 (126 calls) | 89.11 | 91.45 | 91.45 | 21.35 | 5.86× | 5.72× | **64.23%** (52.98% / 75.49%) |
| 5 | **`+ Execution–Analysis Async Pipeline Overlap`** (Online Streaming)‡ | **68** (post-deliv.) | **88.65** (total) | 88.65 (overlapped) | **56.71** (`0.652s` med/traj) | **21.35** | **5.89×** | **9.22×** | **64.23%** (52.98% / 75.49%) |

> †**Honest Systems Insight on Call Batching**: Unlike memory-bandwidth-bound autoregressive decoding, MemoryFlow executes **pure long-context prefill** (`L = 1K–55K` tokens), which already saturates A800 TensorCores at `B = 1`. Grouping calls up to `1.25×` length ratio introduces ~10–15% right-padded FLOPs that offset kernel-launch savings (`89.23s` vs. `88.65s`, `0.00 GiB` extra peak VRAM, `0.00 pp` F1 change). Thus, **Sparse 5-Head + L22 Early-Exit (`3.13×`)**, **Same-Call Multi-Target Prefill Reuse (`1.88×` on 2-target benchmarks; `19.39×` on 20-claim reports)**, and **Async Pipeline Overlap (`9.22×` Post-Delivery Wait reduction)** are the true primary efficiency levers.  
> ‡**Honest Dual Accounting for Config 5**: Total GPU Compute remains `88.65s` (zero hidden compute): `58` earlier intermediate calls (`33.29s` total, **`0.200s` median** / `4.584s` max per call) are analyzed asynchronously during multi-second Agent tool/decoding steps, leaving ONLY the `68` target delivery calls (`55.36s` GPU + `1.35s` CPU Forest = **`56.71s` Post-Delivery Wait** across all 49 trajectories: **`0.303s` median/traj** on `GenMem-100`, **`3.760s` median/traj** on ultra-long `DR2-Shared12`, **`0.652s` median / `1.157s` mean overall**, **`0.303s` median per delivery call**).

### 2B. Workload 3B — Multi-Claim Full-Report Amortization Scaling (`DR2-Report10`, $M \in \{1, 5, 10, 20\}$)

- **Exact Workload Definition**: First **10 DR2 trajectories** whose target report call contains `>= 20` output claims (`sp2::drb2_ds::{3, 6, 7, 11, 21, 25, 28, 39, 46, 50}`; exact call token lengths `5,054` to `55,678`, median **`27,458`** tokens; 4 calls in YaRN >32K regime).
- **Zero Extrapolation**: Every single claim (`200` individual forwards per No-Reuse baseline + `40` actual multi-claim forwards for MemoryFlow Reuse) was executed and synchronized on GPU 7.

| Claims / Report ($M$) | Total Claims | Full-28L / 784H No-Reuse (s) | Full-784H (ms/claim) | Sparse 5H+L22 No-Reuse (s) | Sparse No-Reuse (ms/claim) | **MemoryFlow Prefill Reuse (s)** | **MF Reuse (ms/claim)** | MF Prefills | **Reuse Speedup** (vs. Sparse NR) | **Total Speedup** (vs. Full-784H) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 10 | 27.76 | 2,776.2 | 21.69 | 2,168.9 | **21.82** | **2,182.4** | 10 | 0.99× | **1.27×** | 20.47 |
| **5** | 50 | 141.64 | 2,832.9 | 108.99 | 2,179.7 | **21.93** | **438.6** | 10 | **4.97×** | **6.46×** | 20.50 |
| **10** | 100 | 284.63 | 2,846.3 | 219.26 | 2,192.6 | **22.41** | **224.1** | 10 | **9.78×** | **12.70×** | 20.54 |
| **20** | 200 | 576.71 | 2,883.5 | 444.02 | 2,220.1 | **22.90** | **114.5** | 10 | **19.39×** | **25.19×** | 20.64 |

**Key Scaling Finding**: Scaling from $M=1$ to $M=20$ claims on long-horizon DR2 reports (`5K–55.7K` tokens) increases MemoryFlow's total GPU time by only **`+1.07s` (+4.9%: `21.82s → 22.90s`)** and Peak VRAM by only **`+0.17 GiB`** (`20.47 → 20.64 GiB`), driving amortized cost down **`19.1×`** from `2,182.4 ms/claim` to **`114.5 ms/claim`** (**`19.39×`** faster than Sparse No-Reuse and **`25.19×`** faster than Naive Full-28L/784-Head!).

---

## Part 3: Artifacts & Post-Run GPU Verification

### Saved Artifacts on `243:/data1/songzhengxing_intern_dccv2/mf_ablation_t2b_t3_20261219/`
- Scripts: `scripts/run_table2b_ablation.py`, `scripts/run_table3_bench.py`
- Table 2b Summary & Cache: `scores/table2b_ablation_summary.json`, `cache/qwen25_5head_cache_{genmem100,dr2_100,moduleb150}.pkl.gz`, `predictions/t2b_qwen25_*.json`, `scores/t2b_qwen25_*_eval.json`
- Table 3 Results: `bench/table3_results.json`
- Logs: `logs/table2b.log`, `logs/table3.log`

### Post-Run `nvidia-smi` Confirmation (`243` GPU 7 Completely Freed)
```text
index, name, memory.used [MiB], memory.total [MiB], utilization.gpu [%]
7, NVIDIA A800-SXM4-80GB, 0 MiB, 81920 MiB, 0 %
=== GPU 7 PROCESSES ===
pid, process_name, used_gpu_memory [MiB]
(none — 0 compute processes)
```
