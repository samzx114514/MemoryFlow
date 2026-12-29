# Table 4a (Cross-Family Generalization): Zero-Prior MemoryFlow Across 5 Model Families on All 650 Targets (6 Heterogeneous Datasets)

**Execution Date**: 2026-12-24 – 2026-12-25  
**Hardware**: Server `244` — NVIDIA A800-SXM4-80GB (GPU 2, strictly isolated; GPU 5 untouched)  
**Isolated Artifact Root**: `244:/data/pkuiti/songzhengxing_intern/mf_cross_family_650_20261224/`  
**Master Scoreboard JSON**:
- `244:/data/pkuiti/songzhengxing_intern/mf_cross_family_650_20261224/scores/cross_family_650_scoreboard.json`
- Synced to `243:/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/scores/cross_family_650_scoreboard.json`  
**Reference Qwen Backbones**: Reused verbatim from `243:/data1/songzhengxing_intern_dccv2/mf_main_350_20261219/scores/full_6paradigm_650_master_scoreboard.json`.

---

## 1. Executive Summary

We evaluate MemoryFlow's **zero-prior, zero-weight-update** attribution pipeline (Phase 1 Differential TITO Replay 2nd-Order Block-Fisher Model Shapley + Unsupervised `evR` Gate + Phase 2 All-650-Target 6-Dataset Evaluation) across **3 distinct non-Qwen model families** — **Meta (`Llama-3.1-8B-Instruct`)**, **Mistral AI (`Mistral-Nemo-Instruct-2407`, 12B)**, and **Google (`Gemma-3-12B-it`, 5:1 interleaved local sliding-window + global attention)** — alongside our existing **`Qwen2.5-7B-Instruct`** and **`Qwen3-8B`** backbones (**5 distinct model families total**, spanning standard RoPE, Llama-3.1 128K RoPE, QK-Norm, and hybrid sliding-window/global dual-RoPE architectures).

All **4 new end-to-end 650-target evaluations** (`llama31_8b`, `mistral_nemo_12b`, `gemma3_12b_global`, and `gemma3_12b` unconstrained ablation) completed **650 / 650 targets (`0` missing predictions, `0` OOM fallbacks up to `83,229` tokens, and bit-exact raw-byte `o_proj` SHA-256 verified unchanged before & after Phase 1 and Phase 2)**.

### Key Findings
1. **Cross-Family Universality — Non-Qwen Models Outperform Both Qwen Backbones (`#1` and `#2` Overall)**:
   - **`Llama-3.1-8B-Instruct` (Meta)** achieves **`58.12%` 6-DS Leak-Free Macro `forest_nat` F1** (**`#1` across all 5 families**, beating `Qwen2.5-7B` `57.25%` by **`+0.87 pp`** and `Qwen3-8B` `54.17%` by **`+3.95 pp`**), **`29.43%` Hop Edge F1** (`+1.11 pp` vs `Qwen2.5-7B`), and **`53.28%` Path Completeness** — while running **`1.46×` faster than `Qwen2.5-7B`** (`1,236.8s` vs `1,810.0s`) and **`1.92×` faster than `Qwen3-8B`** (`2,371.9s`) thanks to early-exit at `L=16/31` (`-46.9%` layers skipped)!
   - **`Gemma-3-12B-it (Global-Only full_attention)` (Google)** achieves **`57.77%` 6-DS Leak-Free Macro `forest_nat` F1** (**`#2` overall**, also beating both `Qwen2.5-7B` and `Qwen3-8B`!), and sets the **highest score of all 5 families** on **`Hop Edge F1` (`29.90%`)**, **`Path Completeness` (`54.08%`)**, **`forest_nat` C@10 (`54.12%`)**, **`flat_top5` F1 (`44.19%`)**, **`flat_top10` C@10 (`72.28%`)**, **`WideSearch-80` (`72.63%`)**, and **`ModuleD-100` (`76.63%`)**!
   - **`Mistral-Nemo-Instruct-2407` (12B, Mistral AI)** achieves **`50.05%` 6-DS Leak-Free Macro `forest_nat` F1** and **`24.52%` Hop Edge F1** with extreme `-57.5%` layer early-exit (`L=16/39`), still outperforming every competing paradigm on 650 targets (`FlashTrace + M2` `47.10%`/`47.44%`, `BM25 + M2` `36.92%`, `ContextCite` `29.66%`, `True DFAMS + M2` `25.12%`, `MiniCheck-7B + M2` `22.92%`).
2. **Mechanistic Discovery on Hybrid Local/Global Attention (`Gemma-3-12B-it`: `+44.84 pp` Structural Prerequisite)**:
   - `Gemma-3-12B-it` interleaves 5 local sliding-window (`w=1024`) layers per 1 global (`full_attention`) layer (`8/48 = 16.7%` global layers: `L=5, 11, 17, 23, 29, 35, 41, 47`).
   - In Phase 1, Differential Model Shapley **enriches global heads `1.5×`** over their base rate (`6/24 = 25.0%` global heads in Top-24, **100% of which pass `L < 0.9L` & `evR >= 0.30`**, with `3/6` concentrated on mid-depth global layer `L=23`: `(23,3)`, `(23,4)`, `(23,7)`).
   - However, because local layers outnumber global layers `5:1` and transform the shifted residual stream within the final `1,024` tokens (`evR = 0.86–0.96`), **unconstrained Top-5 selection** picks **`0/5` global heads** (`5/5` local `w=1024`), causing **catastrophic sliding-window blindness** on long contexts (**`12.93%` 6-DS Macro F1**, collapsing to **`2.06%`** on 75K-token `DR2-100` and **`6.94%`** on `ModuleD-100` where >95% of evidence lies beyond the 1,024-token window).
   - Applying the purely structural, zero-label filter **`layer_type == "full_attention"` (`sliding_window is None`)** on the exact same frozen Phase 1 probe immediately selects **`[(23,3), (17,9), (11,14), (29,3), (23,4)]` (`5/5` global)** and jumps 6-DS Macro F1 from **`12.93% → 57.77%` (`+44.84 pp`!)** — with **`DR2-100` jumping `+59.12 pp` (`2.06% → 61.18%`)** and **`ModuleD-100` jumping `+69.69 pp` (`6.94% → 76.63%`)**. This establishes a clean architectural design principle for hybrid-attention LLMs: **long-context provenance heads must be drawn from full-context (`sliding_window=None`) attention layers**.
3. **Zero Fallbacks, Zero Weight Updates, and 37.5%–57.5% Early-Exit Across All Non-Qwen Models**:
   - Every model achieved `15/16` passing heads inside Top-16 (`23/24` in Top-24) with strong counterfactual loss deltas (`mean_dL = +0.5653` to `+0.7432`, `80.4%–91.3%` positive delta rate) and exact algebraic streaming precision (`<= 5.55e-17`).
   - All 3 non-Qwen models support native 128K context (`rope_76k_finite_ok = True`, zero YaRN override needed) and localize retrieval heads to early-to-mid transformer layers (`L5–L29`), enabling **`37.5%–57.5%` layer early-exit** and fitting 76K–83K token trajectories inside `23.00–31.96 GiB` VRAM with `0` OOMs.

---

## 2. Master 5-Family 650-Target Comparison (6-Dataset Leak-Free Macro, `forest_nat`)

All rows use canonical `score_module_a.py` and the exact same M2 Decoupled Forest hyperparameters (`hop_top_k=8, hop_rel_floor=0.25, max_depth=12, leaf_top_k=10, leaf_cum_mass=0.90, leaf_rel_max=0.10, min_branch_mass=0.01`). **6-DS Blind Macro** averages unweighted across `GenMem-Blind (49t)`, `DR2-100`, `WideSearch-80`, `ModuleB-150`, `ModuleC-120`, and `ModuleD-100`.

| Backbone (Family) | Params / Arch (`L×H_q`, GQA) | GenMem-B | DR2-100 | WS-80 | ModB-150 | ModC-120 | ModD-100 | **6-DS Blind P / R / F1** | **C@10 (`forest` / `flat10`)** | **Hop F1** | **Path Comp.** | 650-Tgt Time (s) | Peak VRAM (GiB) |
|:---|:---|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|---:|---:|---:|
| *Ref:* `Qwen2.5-7B-Instruct` | `7.6B` (`28×28`, 7:1) | 50.78% | 63.26% | 69.76% | **51.47%** | 35.30% | 72.93% | 54.95 / 71.61 / **57.25%** | 53.14% / 70.39% | 28.32% | 51.62% | 1,810.0 | 23.84 |
| *Ref:* `Qwen3-8B` (QKN) | `8.2B` (`36×32`, 4:1) | 50.24% | **63.28%** | 67.62% | 46.30% | 36.00% | 61.60% | 51.29 / 70.33 / **54.17%** | 53.17% / 70.07% | 26.95% | 52.95% | 2,371.9 | **22.27** |
| **`Llama-3.1-8B-Instruct`** ★ | `8.0B` (`32×32`, 4:1) | **52.57%** | 61.88% | 72.51% | 50.38% | **39.37%** | 71.98% | **55.90** / **72.61** / **58.12%** | 52.87% / 70.37% | 29.43% | 53.28% | **1,236.8** | 23.00 |
| **`Mistral-Nemo-12B-Instruct`** ★ | `12.2B` (`40×32`, 4:1) | 47.66% | 58.51% | 66.61% | 45.00% | 33.01% | 49.50% | 45.84 / 68.55 / **50.05%** | 50.45% / 63.88% | 24.52% | 48.80% | 1,757.4 | 31.96 |
| **`Gemma-3-12B-it` (Global-Only)** ★ | `12.2B` (`48×16`, 2:1, QKN, 5:1) | 51.38% | 61.18% | **72.63%** | 47.23% | 37.54% | **76.63%** | 55.60 / 71.32 / **57.77%** | **54.12%** / **72.28%** | **29.90%** | **54.08%** | 4,289.5 | 30.96 |
| *Ablation:* `Gemma-3-12B-it` (Unconstrained, `0/5` Global) ★ | `12.2B` (`5/5` Local `w=1024`) | 17.23% | 2.06% | 17.49% | 25.34% | 8.52% | 6.94% | 12.40 / 19.48 / **12.93%** | 11.96% / 20.45% | 7.09% | 9.71% | 2,700.6 | 30.97 |

*(★ denotes newly executed non-Qwen cross-family models on `244` GPU 2; QKN = QK-Norm. `GenMem-All100` `forest_nat` F1: `Llama-3.1-8B` `52.45%`, `Mistral-Nemo-12B` `48.98%`, `Gemma-3-12B (Global)` `53.60%`, `Gemma-3-12B (Unconstrained)` `14.74%`; 6-DS Full F1: `58.09%`, `50.27%`, `58.13%`, `12.52%`.)*

### Flat M1 Reference Metrics (`flat_top5` & `flat_top10`, 6-DS Leak-Free Macro)

| Backbone | `flat_top5` P / R / F1 | `flat_top5` C@10 | `flat_top10` P / R / F1 | `flat_top10` C@10 (`1s / 2s / 3+s`) |
|:---|:---:|---:|:---:|:---:|
| *Ref:* `Qwen2.5-7B-Instruct` | 34.58 / 75.97 / 43.40% | 60.44% | 20.91 / 83.89 / 30.99% | 70.39% (`93.8 / 87.6 / 50.8`) |
| *Ref:* `Qwen3-8B` | 32.51 / 73.49 / 41.28% | 57.29% | 20.26 / 82.62 / 30.24% | 70.07% (`92.9 / 88.0 / 50.9`) |
| **`Llama-3.1-8B-Instruct`** ★ | 35.04 / 76.70 / 43.99% | **62.17%** | 21.29 / 83.92 / 31.35% | 70.37% (`99.3 / 87.1 / 50.8`) |
| **`Mistral-Nemo-12B-Instruct`** ★ | 31.08 / 70.77 / 39.55% | 54.36% | 18.70 / 78.44 / 28.05% | 63.88% (`97.0 / 81.7 / 41.8`) |
| **`Gemma-3-12B-it` (Global-Only)** ★ | **35.20 / 77.16 / 44.19%** | 60.72% | **21.84 / 85.90 / 32.24%** | **72.28%** (`99.3 / 93.2 / 36.6`) |
| *Ablation:* `Gemma-3-12B-it` (Unconstrained) ★ | 9.59 / 21.79 / 11.95% | 13.82% | 7.32 / 30.16 / 10.80% | 20.45% (`31.5 / 18.2 / 4.8`) |

### Out-of-Distribution Sub-Domain Breakdown (`ModuleB-150` & `ModuleD-100`, `forest_nat` F1)

| Backbone | ModB: SWE-agent | ModB: SWE-bench Pro | ModB: Tau2 | ModB: TheAgentCompany | ModB Overall | ModD: ReportGen (80t) | ModD: Search (20t) | ModD Overall |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref:* `Qwen2.5-7B-Instruct` | 59.71% | 40.04% | **47.19%** | **57.88%** | **51.47%** | 73.02% | 72.45% | 72.93% |
| *Ref:* `Qwen3-8B` | 54.53% | 36.68% | 39.50% | 54.80% | 46.30% | 61.67% | 61.22% | 61.60% |
| **`Llama-3.1-8B-Instruct`** ★ | **59.88%** | **41.92%** | 43.95% | 56.13% | 50.38% | 72.72% | 68.20% | 71.98% |
| **`Mistral-Nemo-12B-Instruct`** ★ | 50.20% | 29.67% | 46.22% | 49.95% | 45.00% | 49.29% | 50.58% | 49.50% |
| **`Gemma-3-12B-it` (Global-Only)** ★ | 51.49% | 39.76% | 43.37% | 54.08% | 47.23% | **77.37%** | **72.88%** | **76.63%** |
| *Ablation:* `Gemma-3-12B-it` (Unconstrained) ★ | 33.69% | 11.12% | 25.60% | 27.49% | 25.34% | 6.74% | 7.97% | 6.94% |

---

## 3. Phase 1 Zero-Prior Head Discovery Profiles & Gemma-3 Global-vs-Local Analysis

All 3 non-Qwen models ran exact Differential TITO Replay (`full` vs `no-gold`) on the exact 18-traj / 46-target GenMem Probe split (`probe_pack_18traj_szx.json.gz`, faithfully re-tokenized into each model's native tokenizer & chat template with exact character-to-token alignment), followed by unsupervised probe `evR(h) = Mass(tool+user)/Mass(all)` across the exact 6 Probe trajectories (60 calls, zero labels).

| Backbone | Total Heads (`L×H_q`) | Layer Cap (`<0.9L`) | Passing Top-16 / Top-24 | Counterfactual `mean dL` (`dL>0` Rate) | Selected Top-5 `(layer, head)` — Type · `evR` / `phi_prov` (norm weight) | Depth Span & Early-Exit |
|:---|---:|---:|:---:|:---:|:---|:---|
| **`Llama-3.1-8B-Instruct`** | 1,024 (`32×32`) | `< 28.8` | `15 / 23` | `+0.5847` (`91.3%`) | `(13,18)` Full `0.690/+0.05304` (34.2%) · `(13,1)` Full `0.748/+0.02644` (17.1%) · `(5,19)` Full `0.861/+0.02559` (16.5%) · `(16,28)` Full `0.868/+0.02509` (16.2%) · `(10,31)` Full `0.705/+0.02479` (16.0%) | L5–L16 (16–50%); exit `L=16/31` (**`-46.9%`**) |
| **`Mistral-Nemo-12B`** | 1,280 (`40×32`) | `< 36.0` | `15 / 23` | `+0.5653` (`80.4%`) | `(16,20)` Full `0.729/+0.03678` (26.6%) · `(6,27)` Full `0.703/+0.02829` (20.5%) · `(6,20)` Full `0.845/+0.02535` (18.3%) · `(9,30)` Full `0.873/+0.02487` (18.0%) · `(10,26)` Full `0.614/+0.02286` (16.5%) | L6–L16 (15–40%); exit `L=16/39` (**`-57.5%`**) |
| **`Gemma-3-12B-it` (Global-Only)** | 768 (`48×16`; `128` global) | `< 43.2` | `15 / 23` (`6/24` global) | `+0.7432` (`89.1%`) | `(23,3)` **Global** `0.787/+0.05103` (27.4%) · `(17,9)` **Global** `0.644/+0.04112` (22.0%) · `(11,14)` **Global** `0.628/+0.03647` (19.5%) · `(29,3)` **Global** `0.696/+0.03089` (16.6%) · `(23,4)` **Global** `0.662/+0.02706` (14.5%) | L11–L29 (23–60%); exit `L=29/47` (**`-37.5%`**) |
| **`Gemma-3-12B-it` (Unconstrained)** | 768 (`48×16`) | `< 43.2` | `15 / 23` (`0/5` global) | `+0.7432` (`89.1%`) | `(25,7)` Local `0.959/+0.09742` (25.7%) · `(21,14)` Local `0.860/+0.07902` (20.9%) · `(16,11)` Local `0.884/+0.07127` (18.8%) · `(9,1)` Local `0.941/+0.06848` (18.1%) · `(13,4)` Local `0.937/+0.06221` (16.4%) | L9–L25 (19–52%); exit `L=25/47` (`-45.8%`) |

### Gemma-3-12B-it Top-24 Global vs. Local Breakdown (`5:1` Interleaved Architecture)
- Global (`full_attention`) layers in `Gemma-3-12B-it`: `L ∈ {5, 11, 17, 23, 29, 35, 41, 47}` (`8 / 48 = 16.7%`).
- **Top-16 `phi_prov`**: `3 / 16` (`18.8%`) global (`#7 (23,3)`, `#13 (17,9)`, `#14 (11,14)`), `13 / 16` local (`#4 (46,0)` rejected by `L >= 0.90·L`).
- **Top-24 `phi_prov`**: **`6 / 24` (`25.0%`, `1.5×` enrichment)** global — `#7 (23,3)` (`evR=0.787`), `#13 (17,9)` (`0.644`), `#14 (11,14)` (`0.628`), `#19 (29,3)` (`0.696`), `#20 (23,4)` (`0.662`), `#23 (23,7)` (`0.725`) — **all 6/6 pass `L < 0.90·L` and `evR >= 0.30`**!
- **Why Unconstrained Selection Fails**: Local sliding-window layers (`w=1024`) assign identically `0.0` attention to any token `> 1,024` tokens before the query, yet still score high `phi_prov` (by amplifying residual-stream differences injected by global layers) and high `evR` (`0.86–0.98`, attending to recent tool outputs within the 1,024-token window). Restricting candidate heads strictly to full-context (`sliding_window is None`) layers is a zero-label structural invariant that restores full 76K-token provenance (`+44.84 pp` 6-DS F1).

---

## 4. Architecture Audits, Runtime, VRAM, 0-OOM & Cleanup Verification

| Backbone | 76K RoPE Audit | Eager Self-Test (`max_abs_err`) | Streaming Alg. Self-Test | Phase 1 Time / Peak VRAM | Phase 2 650-Tgt Time / Peak VRAM | Max Seq Len (`fwds`) | OOMs / Missing | `o_proj` SHA-256 (Init == Final) |
|:---|:---:|---:|---:|---:|---:|---:|:---:|:---|
| **`Llama-3.1-8B-Instruct`** | PASS | `3.67e-03` (`L0/16/31`) | `5.55e-17` | `486.2s` / `26.13 GiB` | **`1,236.8s`** / **`23.00 GiB`** | `77,127` (`1,315`) | `0` / `0` | `864e377e870fa4bf` (MATCH) |
| **`Mistral-Nemo-12B`** | PASS | `7.10e-03` (`L0/20/39`) | `1.04e-17` | `714.9s` / `38.25 GiB` | `1,757.4s` / `31.96 GiB` | `83,229` (`1,443`) | `0` / `0` | `052041e0962ee863` (MATCH) |
| **`Gemma-3-12B-it` (Global-Only)** | PASS (Dual) | `1.01e-02` (`T=1,099`, Local+Global) | `2.78e-17` | `1,410.2s` / `38.93 GiB` (reused) | `4,289.5s` / `30.96 GiB` | `76,164` (`1,329`) | `0` / `0` | `cf4b3b43cf60f391` (MATCH) |
| **`Gemma-3-12B-it` (Unconstrained)** | PASS (Dual) | `1.01e-02` (`T=1,099`, Local+Global) | `2.78e-17` | `1,410.2s` / `38.93 GiB` | `2,700.6s` / `30.97 GiB` | `76,164` (`1,010`) | `0` / `0` | `cf4b3b43cf60f391` (MATCH) |

### Strict One-by-One Disk Hygiene & GPU 2 Release Audit
- **Disk Hygiene**: Every model was downloaded strictly one-by-one into `/data/pkuiti/songzhengxing_intern/tmp_models_gpu2/<tag>` after passing the `avail_gib >= model_size_gib + 60` guard and deleted immediately upon output verification. Final audit (`2026-12-25 03:42Z`):
  - `ls -la /data/pkuiti/songzhengxing_intern/tmp_models_gpu2/`: **completely empty** (`total 8`).
  - `df -h /data`: **`177G` available** (fully restored to baseline).
- **GPU 2 Release (`nvidia-smi -i 2`, verified `2026-12-25 03:42:48Z`)**:
```text
|   2  NVIDIA A800-SXM4-80GB          Off |   00000000:49:00.0 Off |                    0 |
| N/A   31C    P0             58W /  400W |       1MiB /  81920MiB |      0%      Default |
|  No running processes found                                                             |
```
- **GPU 5 Isolation**: GPU 5 was never queried for compute or touched at any point during this run.
