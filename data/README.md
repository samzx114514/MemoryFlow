# MemoryFlow Frozen Benchmark Datasets (`N = 650` Targets)

The 6 frozen gold benchmark files total **~132 MB** (including the 74 MB long-context `dr2_100_gold_v1.json`), so raw JSON datasets are excluded from Git version control via `.gitignore` and stored on read-only institutional data volumes. All scripts verify dataset integrity against the SHA-256 checksums below before running.

---

## 1. Frozen Dataset Inventory & SHA-256 Checksums

| # | Public Paper Subset | Canonical Filename | Targets | Role / Strata | Size | SHA-256 Checksum |
|---|---|---|---:|---|---:|---|
| 1a | **QA (Multi-Hop QA — Full)** | `genmem_100_gold_v1.json` | 100 | 51 probe-split + 49 blind-eval multi-hop research QA targets | 3.7 MB | `f11c0fa375f135c31f79693d103e65ce802074956b1125f039e9b581601fed73` |
| 1b | **QA (Multi-Hop QA — Blind Eval)** | `genmem_blind_gold_v1.json` | 49 | Strictly held-out blind evaluation slice of QA (0 overlap with $N=18$ probe trajectories) | 2.8 MB | `66ea269a4a782d17a20a92bc29e4ac036b1581ae082bd4cdc6294864b151e301` |
| 2 | **DeepResearch-2** | `dr2_100_gold_v1.json` | 100 | Long-horizon multi-search synthesis reports (up to 83k tokens) | 74 MB | `9d11e8b0c7685a2fe63aab3a2824a83e8f19f6cbebadd41c2de75bb6fed5f6cd` |
| 3 | **WideSearch** | `widesearch_80_gold_v1.json` | 80 | Broad tabular web-information gathering trajectories | 4.5 MB | `fc3d68bee8d3557ab68ed7432f49cdf4b5a3ba98dafeb95827c2a308e740ccf7` |
| 4 | **Code & Tool-Use (Module B)** | `module_b_150_gold_v1.json` | 150 | Multi-tool coding, SWE debugging, and τ²-bench trajectories | 23 MB | `da9c17b08f19f3288c0f75653ea650a2639438f0e99360d3b3f59fe2bb35c509` |
| 5 | **Agentic RAG (Module C)** | `module_c_120_gold_v1.json` | 120 | Multi-step retrieval, reading, and multi-document synthesis | 14 MB | `541bc981b713914570ca9732bb31342aa505758bd245df9c3d71c98de744a7b1` |
| 6 | **Compaction & State (Module D)** | `module_d_100_gold_v1.json` | 100 | Context-compaction, scratchpad, and memory-consolidation chains | 11 MB | `069aaff22f6e4fa328ea0ed3b953c5a896e2bc4840e60a3d4173ab732ae396b1` |

- **Total Benchmark Scale:** `100 + 100 + 80 + 150 + 120 + 100 = 650` annotated targets.
- **Leak-Free Main Evaluation Protocol (`macro6_blind`):** Uses `genmem_blind_gold_v1.json` (`49` targets) + all `550` targets from Subsets 2–6 = **`599` strictly leak-free targets**, averaged equally across the 6 subsets (6-dataset macro average).
- **Table 4b Failure Attribution Benchmark:** `94` failed trajectories (`27` TraceElephant SWE + `27` TrajErrBench SWE-pro + `40` TrajErrBench τ²-bench) curated from Module B (`table4b_94_eval_spec.json`, 33 MB).

---

## 2. Read-Only Institutional Server Locations

For internal lab members reproducing experiments on our A800 servers:

- **Server `243` (Primary Canonical Directory — all 7 files):**
  ```text
  /data1/songzhengxing_intern_dccv2/mf_main_350_20261219/data/
    ├── dr2_100_gold_v1.json
    ├── genmem_100_gold_v1.json
    ├── genmem_blind_gold_v1.json
    ├── module_b_150_gold_v1.json
    ├── module_c_120_gold_v1.json
    ├── module_d_100_gold_v1.json
    └── widesearch_80_gold_v1.json
  ```
  Table 4b evaluation spec (33 MB):
  ```text
  /data1/songzhengxing_intern_dccv2/mf_table4b_20261219/table4b_94_eval_spec.json
  ```

- **Server `244` (Mirror Directory — symlinked/staged unified view):**
  ```text
  /data/pkuiti/songzhengxing_intern/mf_panelb_flashtrace_q3_20261222/data/
  ```
  (Backing files stored under `mf_table4a_scaling_20261220/data/` and `mf_final_180_20261221/data/`.)

---

## 3. Why Raw JSONs Are Kept Out of Git

1. **Repository Size & Clone Speed:** Keeping the ~132 MB benchmark JSONs and 33 MB Table 4b spec out of Git keeps the repository lightweight (~5 MB total) for fast cloning, review, and anonymous camera-ready packaging.
2. **Data Construction Reproducibility:** All dataset construction, schema conversion, and forensic audit scripts are tracked in [`memoryflow/data_pipeline/`](../memoryflow/data_pipeline/), and all schema validation rules are enforced by [`memoryflow/eval/validate_output.py`](../memoryflow/eval/validate_output.py).
3. **Verify Integrity Locally:**
   ```bash
   sha256sum /path/to/data/*_gold_v1.json
   ```
   Match the hashes against Section 1 above.
