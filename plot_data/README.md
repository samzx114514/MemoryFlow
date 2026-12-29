# MemoryFlow Plug-and-Play Visualization Kit (`plot_data/`)

This directory contains **all lightweight, publication-ready numerical arrays and flat CSV tables (~0.6 MB total)** needed to generate every figure in the ACL 2027 paper—without needing GPU access or large raw logs.

All CSVs in `figure_tables/` are deterministically generated from [`results/*.json`](../results/) via:
```bash
python plot_data/build_figure_tables.py
```

---

## 1. Differential Shapley Head Matrices (`shapley_matrices/`)

Five frozen open-weight backbones across **4 distinct model families** (`.npz` arrays + `probe_summary*.json`):

| Directory | Backbone | Shape `(L, H)` | Key Architectural Feature | Top-5 Selected Heads `(layer, head)` |
|---|---|---:|---|---|
| `qwen25_7b/` | `Qwen2.5-7B-Instruct` | `(28, 28)` | GQA 7:1, dense global RoPE | `(19, 15), (19, 2), (20, 1), ...` *(see `probe_summary.json`)* |
| `qwen3_8b/` | `Qwen3-8B` | `(36, 32)` | GQA 4:1, QK-Norm | `(35, 8), (21, 1), (21, 13), ...` *(see `probe_summary.json`)* |
| `llama31_8b/` | `Llama-3.1-8B-Instruct` | `(32, 32)` | GQA 4:1, Llama-3 RoPE scaling | `(13, 18), (13, 1), (5, 19), (16, 28), (10, 31)` |
| `mistral_nemo_12b/` | `Mistral-Nemo-12B-Instruct` | `(40, 32)` | GQA 4:1, `head_dim=128` | `(16, 20), (6, 27), (6, 20), (9, 30), (10, 26)` |
| `gemma3_12b/` | `Gemma-3-12B-it` | `(48, 16)` | 5:1 Local SWA / Global hybrid + QK-Norm | **Global-Only (`layer % 6 == 5`):** `(23, 3), (17, 9), (11, 14), (29, 3), (23, 4)`<br>**Unfiltered:** `(25, 7), (21, 14), (16, 11), (9, 1), (13, 4)` |

### Common `.npz` Array Keys (All 5 Files)

Every `.npz` file stores `float64` arrays of shape `(num_layers, num_heads)`:
- **`prov_sum_phi`** *(Primary plotting array)*: Differential Shapley provenance score $\Delta \phi_{\ell, h} = \phi^{\text{full}}_{\ell, h} - \phi^{\text{no-gold}}_{\ell, h}$ summed over the probe split. Higher values indicate stronger causal provenance specialization.
- **`full_sum_phi` / `nogold_sum_phi`**: Raw Shapley scores on full-context vs. gold-ablated trajectories.
- **`prov_sum_first_order` / `prov_sum_second_order`**: First-order (gradient-trace) and second-order (Hessian/interaction) components of $\Delta \phi_{\ell, h}$.

Quick load snippet:
```python
import numpy as np
data = np.load("plot_data/shapley_matrices/qwen25_7b/scores_28x28.npz")
mat = data["prov_sum_phi"]  # shape (28, 28), rows = layers 0..27, cols = heads 0..27
```

---

## 2. Flat Figure Tables (`figure_tables/`)

| CSV File | Rows | Key Columns | Intended Paper Figure |
|---|---:|---|---|
| `fig_pareto_650.csv` | 26 | `group`, `paradigm`, `method`, `variant`, `backbone`, `macro6_f1`, `macro6_precision`, `macro6_recall`, `macro6_c10`, `hop_f1`, `path_comp`, `runtime_650_s`, `runtime_650_min`, `peak_vram_gib` | **Fig B (Pareto Frontier Bubble Chart):** x = `runtime_650_min` (log scale), y = `macro6_f1`, bubble size = `peak_vram_gib`, color = `paradigm`. |
| `fig_efficiency_table3.csv` | 5 | `config_id`, `config_label`, `prefills`, `total_tokens`, `gpu_compute_s`, `wall_clock_s`, `post_delivery_wait_s`, `gpu_speedup_vs_c1`, `wait_speedup_vs_c1`, `workload_blind_macro_f1`, `peak_vram_gib` | **Fig C-Left (Systems Optimization Waterfall):** C1 → C5 progressive speedup (`523.1s` → `56.7s`, `9.22×` wait speedup) at lossless F1. |
| `fig_amortization_dr2.csv` | 4 | `M_claims_per_report`, `total_claims`, `full28_784h_s`, `full28_784h_ms_per_claim`, `sparse_nr_s`, `sparse_nr_ms_per_claim`, `mf_reuse_s`, `mf_reuse_ms_per_claim`, `speedup_reuse_vs_sparse_nr`, `speedup_mf_vs_full784` | **Fig C-Middle (Multi-Claim Amortization Curve):** $M \in \{1, 5, 10, 20\}$ total runtime & `ms/claim` showing flat `~22s` MemoryFlow-Reuse vs. linear blowup (`25.19×` at $M=20$). |
| `fig_k_sweep_650.csv` | 7 | `K`, `macro6_f1`, `macro6_precision`, `macro6_recall`, `c5`, `c10`, `c10_1s`, `c10_2s`, `c10_3ps`, `hop_f1`, `path_comp`, `avg_pred` | **Fig C-Right (Sparsity $K$-Sweep Curve):** $K \in \{1, 2, 3, 5, 8, 12, 16\}$ showing optimal peak at $K = 5$ (`57.41` F1) and graceful degradation beyond. |
| `fig_gemma3_ablation.csv` | 7 | `subset_key`, `subset_label`, `unfiltered_f1`, `global_only_f1`, `delta_f1`, `unfiltered_c10`, `global_only_c10`, `unfiltered_hop_f1`, `global_only_hop_f1` | **Fig A-Companion / Analysis Bar Chart:** Gemma-3-12B Unfiltered (Local SWA) vs. Global-Only across all 6 subsets (`12.93` → `57.77`, `+44.84` F1). |
| `fig_cross_model_replay.csv` | 10 | `cohort_type`, `generator_cohort`, `n_trajs`, `n_targets`, `n_supported`, `<tracer>_f1` (8 MemoryFlow tracers + 3 baselines) | **Cross-Model Replay Heatmap / Grouped Bar:** Generator Cohorts (GPT, Claude, DeepSeek, Qwen3, etc.) × Open-Weight Replay Tracers. |

---

## 3. Recommended Figure Recipes

- **Figure A (Multi-Family Differential Shapley Heatmaps, 2×2 Panel):**
  Plot `prov_sum_phi` from `qwen25_7b`, `qwen3_8b`, `llama31_8b`, and `gemma3_12b` side-by-side (`Layer` on y-axis, `Head` on x-axis). Overlay stars on the Top-5 selected heads from each `probe_summary*.json`. On the `gemma3_12b` panel, draw subtle horizontal bands at `layer % 6 == 5` (`L5, L11, L17, L23, L29, L35, L41, L47`) to visually explain why local sliding-window layers fail and global layers unlock `57.77` F1 (paired with `fig_gemma3_ablation.csv`).
- **Figure B (Accuracy–Efficiency Pareto Frontier):**
  Load `fig_pareto_650.csv` and plot `runtime_650_min` (log-scale x-axis) vs. `macro6_f1` (y-axis), sizing markers by `peak_vram_gib`. Highlight the upper-left Pareto frontier dominated by `MemoryFlow (Qwen2.5-1.5B)` (`10.2 min`, `7.4 GiB`, `54.73 F1`), `MemoryFlow (Llama-3.1-8B)` (`20.6 min`, `23.0 GiB`, `58.12 F1`), and `MemoryFlow (Qwen2.5-7B)` (`30.2 min`, `23.8 GiB`, `57.25 F1`) versus `FlashTrace` (`216.7 min`, `47.10 F1`) and `ContextCite` (`486.4 min`, `29.66 F1`).
- **Figure C (3-Panel Systems & Sparsity Panel):**
  Combine `fig_efficiency_table3.csv` (left), `fig_amortization_dr2.csv` (middle), and `fig_k_sweep_650.csv` (right) in a single horizontal 3-column figure matching ACL two-column width (`\textwidth`).
