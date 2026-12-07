# Code for: asynchronous but coupled metabolic ageing of human organs (FDG-PET organ networks)

This repository holds the analysis code used for the manuscript. The code is in nine numbered steps, run in order:
1. the compressed organ uptake distributions;
2. the individual networks;
3. scan screening and exclusion;
4–8. one step per main figure (Figs. 1–5);
9. the supplementary items.

Every step has numbered sub-folders `<step>.<n>_<role>`, one per unit of work, in the order in which they are run.
`MANIFEST.tsv` lists every file with its original location. Only scripts that produced the published results are included; superseded versions, backups and exploratory scripts are left out.

No data are included. Patient-derived images and tables cannot be shared (see Data availability in the paper). Scan identifiers that appeared in scripts have been replaced by codes (`SCAN_01`–`SCAN_08`). Notebook outputs have been cleared.

## Layout

```
01_compression_K4000/              1.1_compression_module  1.2_k_selection_pilot
02_individual_networks/            2.1_petmri  2.2_petct  2.3_test_retest  2.4_hfref  2.5_hfref_resegmentation  2.6_nicms
03_scan_screening_and_exclusion/   3.1_global_uptake  3.2_technical_covariates_and_extreme_scans
04_Figure1_edge_age_effects/       4.1_edge_gam  4.2_network_tables  4.3_rerun_without_extreme_scans  4.4_figure1
05_Figure2_organ_coageing/         5.1_organ_scores  5.2_coageing  5.3_figure2
06_Figure3_fat_and_prediction/     6.1_metrics_and_fatlike_fraction  6.2_organ_fat  6.3_age_prediction  6.4_panel_a_example  6.5_figure3
07_Figure4_blood_pool_and_GTEx/    7.1_shift_function  7.2_blood_pool  7.3_gtex_sample_list  7.4_gtex_muscle  7.5_gtex_spleen  7.6_figure4
08_Figure5_obesity_metabolic_HF/   8.1_bmi_ageing_axis_score  8.2_metabolic_markers  8.3_hf_clinical_measures  8.4_hfref_vs_nicms
                                   8.5_within_cohort_age_direction  8.6_mace_cox  8.7_figure5
09_supplementary/                  9.1_supplementary_items
```

## Paths in the code

The scripts were run on one server and refer to each other and to their run folders by absolute paths under the analysis root `/mnt/HDD_1/HDD2_users/hanfei/age` (GTEx and histology under `/mnt/HDD_1/HDD2_users/hanfei`). The paths are set in the shared modules:
- `*_common.py`
- `f3common.py`
- `sstyle.py`
- `se_common.py`
- `fig5_style.py`
- the driver scripts `run_all.sh`

Python modules import each other across sub-folders. For example, `spatial_k4000.py` is imported in steps 2–7, and `organ_aging_common.py`, `organ_vulnerability.py`, `coaging.py` and `age_effects.py` are imported in steps 4–6.

To run the code elsewhere:
1. Change the root in those modules.
2. Make each original code folder in the table below resolve to its sub-folder here, for example with symbolic links, or by putting the sub-folders on `PYTHONPATH`.
3. Point the data paths to local copies.

| Original code folder (below the analysis root) | Sub-folder here |
|---|---|
| `age_pet_connectomes/` | 1.1, 1.2, 2.1, 4.1, 5.1, 5.2 |
| `age2_pet_connectomes/` | 2.2 |
| `R1_test_retest/code/` | 2.3 |
| `anzhen_hf_122/scripts/`, `figure5_bmi_hf/code/` (network build) | 2.4 |
| `figure5_bmi_hf/amendment2_reseg/code/` | 2.5 |
| `figure5_bmi_hf/nicms/code/` | 2.6 (01–04), 8.4 (05–06) |
| `R3_global_scale_check/code/` | 3.1 |
| `R3_global_scale_check/R3b_common_factor/code/` | 3.2 |
| `R5_obesity_direction/code/` | 4.2 |
| `sensitivity_extreme_scans/code/` | 4.3 |
| `sensitivity_extreme_scans/figures_final/code/` | 4.4, 5.3 |
| `R7_metric_benchmark/code/` | 6.1 |
| `R8_fat_mediation/code/` | 6.2 |
| `R9_prediction/code/` | 6.3 |
| `figure3_final/panel_a/code/` | 6.4 |
| `figure3_final/code/` | 6.5 |
| `organ_distribution_age/code/` | 7.1 |
| `R10_blood_pool/code/` | 7.2 |
| `../GTEx_v8/scripts/` | 7.3 |
| `../基因关联/muscle/code/`, `../基因关联/spleen/code/` | 7.4, 7.5 |
| `figure4_final/code/` | 7.6 |
| `figure5_bmi_hf/code/` (Figure 5) | 8.1, 8.7 |
| `figure5_bmi_hf/metabolic_upstream/code/` | 8.2 |
| `figure5_bmi_hf/hf_ageing_branches/code/` | 8.3 |
| `figure5_bmi_hf/within_age_direction/code/` | 8.5 |
| `figure5_bmi_hf/two_burden_bnp/code/` | 8.6 |
| `supplementary/code/` | 9.1 |

Sub-folders inside a sub-folder (`R5/` in 4.3, 6.1 and 6.2; `frozen_r7/` in 6.3) are part of that code folder and keep their names because the code refers to them.
Each analysis writes into a run folder named by a hash of its configuration (`runs/<hash>/`). That folder holds `config.json`, logs and `complete.json` (SHA-256 of code, inputs and outputs). Random seeds are fixed in these configurations.

## Software

- Python 3.10.20 (conda env `pet_seg`): numpy 2.2.5, scipy 1.15.3, pandas 2.3.3, nibabel 5.4.2, statsmodels 0.14.6, scikit-learn 1.7.2, scikit-image 0.25.2, pydicom 3.0.2, h5py 3.16.0, ANTsPy 0.6.3, matplotlib 3.10.9 (Arial).
- R 4.5.2 (conda env `R452`): mgcv 1.9.4, data.table 1.18.4, survival 3.8.6, ggplot2 4.0.3, patchwork 1.3.2, ggrepel 0.9.8, readxl 1.5.0, jsonlite 2.0.0, digest.
- External tools: TotalSegmentator 2.0.5 and dcm2niix (2.5, 2.6), poppler `pdftoppm` (6.5, image checks only).

## Steps

### 1. Compression of organ uptake distributions — `01_compression_K4000/`
- **1.1_compression_module** — `spatial_k4000.py`, the frozen module used for every cohort:
  - maps segmentation labels to the 15 nodes;
  - reads PET (SUV) and labels;
  - runs the spatially aware iterative merging. Neighbouring voxels with similar SUV become weighted points (positions in mm; k = 8 nearest neighbours rebuilt in each iteration; intensity weight 0.25; at most K = 4,000 points per organ);
  - checks that voxel mass and mean SUV are conserved exactly;
  - also provides `distribution()` and the weighted energy distance.
- **1.2_k_selection_pilot** — `01_spatial_compression_plateau.ipynb`: the pilot used to choose K, comparing against exact full-voxel calculations:
  - 70 PET/MRI participants (50 for calibration, 20 for validation);
  - K = 1,000–5,000;
  - run folder `spatial_compression_results/pilot_f9a6df635d79`.
  - Feeds Supplementary Fig. 8 and Supplementary Table 12 (9.1: `f08_compression.py`, `t07_compression.py`).
  - The optional cross-check against the reference implementation of Labarthe et al. loads that code from its own location; it is not redistributed here.

### 2. Individual networks — `02_individual_networks/`
The energy distance between the weighted SUV distributions of two organs gives W = exp(−ED), a 15 × 15 network per participant. All cohorts use `spatial_k4000.py`.
- **2.1_petmri** (discovery, n = 870 before exclusion) — `individual_connectomes.py`, driven by `02_individualized_connectomes_K4000.ipynb` (`run_pipeline(mode='all')`):
  - uses the first scan per person;
  - requires ≥ 20 voxels in every node;
  - output: `individual_connectome_results/all_1cd32a1d4672`.
- **2.2_petct** (replication, n = 220):
  - `06_petct_external_validation.py` does clinical matching, CT labels → 15 nodes, nearest-neighbour resampling to the PET grid, compression and networks;
  - `audit_dicom_units.py` checks DICOM units;
  - `petct_statistics.py` writes the cohort network tables and organ scores;
  - `verify_petct_outputs.py` checks the outputs.
- **2.3_test_retest** (n = 48) — `run_all.sh` runs:
  - `00_audit.py`;
  - `01_images.py` (compression, networks);
  - `02_stats.py` (ICC, Bland–Altman, wSD, MDC95);
  - `03_figures.R`;
  - `04_report.py`.
  - Feeds Supplementary Fig. 2.
- **2.4_hfref** — runs in this order:
  - `run.py`: NIfTI files and existing segmentations;
  - `step0_partB.py`: DICOM headers and SUV factors;
  - `geometry_fix_check.py`;
  - `build_anzhen_connectomes.py`: networks.
- **2.5_hfref_resegmentation** — final set n = 122:
  - `01_fix_ct.py`: corrects CT slice direction;
  - `02_totalseg*.sh`: re-segmentation;
  - `03_build.py`: rebuilt networks;
  - `07_dose_check.py`, `08_build_dosecorr.py`: dose correction;
  - `04_blind.py`: outcome-blind feature tables;
  - `05_norm.R`: healthy normalisation;
  - `06_outcome.R`: outcomes.
- **2.6_nicms** (same-scanner comparison, n = 62) — runs in this order:
  - `01_convert.py` (dcm2niix, SUV factor);
  - `02_totalseg_one.sh`;
  - `03_build.py`;
  - `04_prep.py`.

### 3. Scan screening and exclusion — `03_scan_screening_and_exclusion/`
- **3.1_global_uptake** — global uptake level m for each scan:
  - `00_inputs.py` and `01_scores.py`, with `r3_common.py`;
  - driver: `run_all.sh`.
- **3.2_technical_covariates_and_extreme_scans**:
  - `s02_tech_covariates.py` reads injected activity, uptake time and glucose from DICOM;
  - `s03_extreme_scans.py` flags any organ residual > 10 SD from the age-, sex- and BMI-adjusted organ GAM, and draws maximum-intensity projections for review.
  - The seven excluded scans are listed in `se_common.py` (4.3; Supplementary Table 13).
  - The EX rules are applied in `s01_screening.py` (4.3).

### 4. Figure 1 — edge age effects and replication — `04_Figure1_edge_age_effects/`
- **4.1_edge_gam** — the original edge GAM, W ~ s(age, cr, k = 6) + sex + BMI (REML):
  - files: `age_effects.py`, `age_effects_gam.py`, `age_effects_gam_backend.R`, `03_continuous_age_effects_GAM_K4000.ipynb`;
  - fixes the 41/68-year endpoints and the subject lists.
- **4.2_network_tables** — `prepare_R5_inputs.py` (+ `config.locked.json`, `R5_lib.R`): network and subject tables for both cohorts.
- **4.3_rerun_without_extreme_scans** — the final run without the seven extreme scans (run `33be5720fd2d`). Shared modules: `se_common.py`, `se_lib.py`. `run_all.sh` runs these stages:
  - `s00_reproduce.py`: reproduction gate;
  - `s01_screening.py`: EX rules;
  - `s02_fig1.py` + `se_edge_gam_backend.R`: edge age effects Δ, n = 863;
  - `s03_r5.py` + `R5/*.R`: PET/CT effects with scanner adjustment, the ageing direction A, bootstrap and QAP. Also used in Fig. 5;
  - `s04_fig2.py` + `se_organ_gam.R`: co-ageing for Fig. 2;
  - `s05_r4.py`, `s06_figures.R`, `s07_report.py`: checks and report.
- **4.4_figure1**:
  - `make_figure1.py` draws Fig. 1a–f and computes the cross-cohort Spearman correlation with a 10,000-permutation QAP test;
  - `export_panels.py` runs `make_figure1.py` and `make_figure2.py` and exports single panels.

### 5. Figure 2 — organ trajectories and residual co-ageing — `05_Figure2_organ_coageing/`
- **5.1_organ_scores** — `organ_vulnerability.py` (+ `organ_aging_common.py`, `organ_aging_gam.R`, `04_organ_vulnerability_K4000.ipynb`): the organ score is the mean ED to the same organ of each young-reference member (< 45 years).
- **5.2_coageing** — `coaging.py` (+ `05_coaging_K4000.ipynb`):
  - computes residual co-ageing, permutation blocks (sex × age decade × BMI half) and trajectory similarity;
  - the final values come from `s04_fig2.py` (4.3), which imports these functions.
- **5.3_figure2**:
  - `make_fig2d_reference_change.py` writes the panel d table and must run first;
  - `make_figure2.py` draws Fig. 2a–f and computes the Spearman co-ageing matrix, 4,999 stratified permutations, Benjamini–Hochberg q and the PET/CT QAP test.

### 6. Figure 3 — organ fat and age prediction — `06_Figure3_fat_and_prediction/`
- **6.1_metrics_and_fatlike_fraction** — run `937f8570af28`, driver `run_all.sh`:
  - alternative distance metrics (Supplementary Fig. 1);
  - fat-like fraction (`s02_metrics.py`, `s07_fat.py`) → Fig. 3c.
- **6.2_organ_fat** — run `cfedae007c14`, driver `run_all.sh`:
  - `s01_ff.py`: Dixon fat fraction;
  - `s02_hu.py`: CT fat index;
  - `s03_qc.py`: fat–water swap QC (Supplementary Fig. 9);
  - `s04_desc.py`: organ-fat age effects (Fig. 3b);
  - `s05_mediation.py`: fat-adjusted edge effects and partial correlations (Fig. 3d; Supplementary Tables 2–4).
- **6.3_age_prediction** — run `023f3d1b967b`:
  - `s00`–`s03`, `s12`–`s14`: feature sets from the networks, organ scores and radiomic baselines;
  - `s16_noEX_summary.py` with `R16_MODEL=lasso`: Lasso age prediction in nested cross-validation (10 outer folds × 5 repeats; corrected resampled t test) → Fig. 3e.
- **6.4_panel_a_example** — PET/MR fusion example (Fig. 3a). Runs in this order:
  - `fig3a_select.py`;
  - `fig3a_render.py`;
  - `fig3a_fusion.py`;
  - `fig3a_report.py`.
- **6.5_figure3** — runs in this order:
  - `build_sources.py`;
  - `make_figure3.py`;
  - `finalize.py` (source data, checks).

### 7. Figure 4 — blood pool, skeletal muscle and spleen — `07_Figure4_blood_pool_and_GTEx/`
- **7.1_shift_function** — `make_distribution_figure_v5.py` (+ helpers in `make_distribution_figure.py`): pooled voxel distributions and the per-participant shift function (Fig. 4a,b).
- **7.2_blood_pool** (Fig. 4c,d; Supplementary Fig. 3):
  - `01_extract_blood_pool.py`: aortic and caval blood-pool SUV, voxels ≥ 6 mm from the vessel surface;
  - `02_blood_pool_tests.py`: age effects and blood-pool-normalised organ slopes.
- **7.3_gtex_sample_list** — `00_gtex_sample_list.py`. Run it first:
  - writes the GTEx v8 sample lists: skeletal muscle n = 803, spleen n = 241;
  - each list is every sample of the tissue in the public v8 gene TPM matrix (one per donor), with age bin and sex from SubjectPhenotypes;
  - it reproduces byte for byte the `sample_metadata.csv` files read in 7.4 and 7.5.
- **7.4_gtex_muscle** — single-nucleus atlas UMAP and markers, GTEx v8 skeletal-muscle marker scores, pathology fat % and ECM programmes (Fig. 4e–g; Supplementary Fig. 4a,b). Runs in this order:
  - `02_export_umap.py`;
  - `04_prepare_reference.py`;
  - `09_atlas_markers.py`;
  - `10_marker_scores.py`;
  - `12_inflammation_fibrosis.py`;
  - `11_figure.py` (with `03_figure.py`).
- **7.5_gtex_spleen** — `run_all.sh`, `run_stroma_rp.sh`; helpers in `common.py`. GTEx H&E histology (Fig. 4h–j; Supplementary Fig. 4c,d). Runs in this order:
  - `01_extract.py`: GTEx H&E slides;
  - `02_segment.py`: white pulp;
  - `03_rna_scores.py`;
  - `05_stroma_redpulp.py`;
  - `06_models_stroma_rp.py`;
  - `10_fig_spleen_main.py` (+ `07_fig_schematic.py`).
- **7.6_figure4** — `make_figure4.py` assembles Fig. 4 from the scripts above.

### 8. Figure 5 — obesity, metabolic markers and heart failure — `08_Figure5_obesity_metabolic_HF/`
The ageing direction A comes from 4.3 (`03_R5/E7/02_age_axis/frozen_age_axis.csv`).
- **8.1_bmi_ageing_axis_score** (Fig. 5a):
  - `extract_R5_boot.R` → `partA_reuse.py`: the A78 axis, BMI compass points and organ contributions;
  - `run_partA.R` (launched by `run_partA_rest*.sh`) → `partA_summarize.py`: the ageing-axis score sᵢ by BMI.
- **8.2_metabolic_markers** — `01_inputs.py` → `02_models.R` → `03_summarise.R` (Fig. 5b,c; Supplementary Tables 5–7):
  - the BMI projection with and without CT fat indices and metabolic indices;
  - the projection of each index.
- **8.3_hf_clinical_measures** — `01_hu.py`, `02_bloodpool.py`, `03_clinical.py`, `04_models.py`, `06_posthoc_uptake.py`: HF clinical, CT and blood-pool measures.
- **8.4_hfref_vs_nicms** — `05_healthy_norm_for_nicms.R`, `06_cross.py`: HFrEF vs NICMS on A, with bootstrap and QAP (Fig. 5d; Supplementary Fig. 6).
- **8.5_within_cohort_age_direction** — age effect along A within each cohort (Fig. 5e).
- **8.6_mace_cox** — MACE Cox models (Fig. 5f; Supplementary Fig. 7; Supplementary Tables 8–10). Runs in this order:
  - `00_clinical_verified.py`;
  - `01_bnp_burden.R`;
  - `02_mi_bnp.R`: multiple imputation, m = 100, Rubin's rules;
  - `03_mi_bnp_fcs.R`: chained equations;
  - `04`–`06`: Kaplan–Meier and curves;
  - `07_mi_combined_hr.R`.
- **8.7_figure5** — `make_figure5_v2.py` (+ `fig5_style.py`) draws Fig. 5.

### 9. Supplementary figures, tables and data — `09_supplementary/`
- **9.1_supplementary_items** — one script per item. Shared style and paths are in `sstyle.py`:
  - `f01`–`f09`: Supplementary Figs. 1–9;
  - `t01`–`t07`: Supplementary Tables 1–13;
  - `d01_supplementary_data.py`: Supplementary Data 1–2;
  - `c01_combine_tables.py`: the combined table files;
  - `t07_compression.py` needs `f08_compression.py` to have run first.

## Segmentation

Organs and tissues were segmented with TotalSegmentator, and in PET/MRI the MR was registered to the PET with ANTs (see Methods). The code starts from the PET image and the label maps on the PET grid. The re-segmentation scripts for HFrEF and NICMS (`02_totalseg*.sh` in 2.5 and 2.6) are included because they belong to those cohorts' network builds.

## License

MIT (see `LICENSE`). The license covers the code in this repository only, not the cohort data or third-party resources (GTEx, the skeletal muscle atlas, TotalSegmentator).
