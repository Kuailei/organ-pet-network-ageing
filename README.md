# Code for: asynchronous but coupled metabolic ageing of human organs (FDG-PET organ networks)

This folder holds the analysis code used for the manuscript (`manuscript_draft_v4`). The steps are numbered in the order they were run: first the compressed organ uptake distributions, then the individual networks, then one folder for each main figure (Figs. 1–5), and finally the supplementary items.
Below each step folder the scripts keep their original relative paths (for example `04_Figure1_edge_age_effects/sensitivity_extreme_scans/code/run_all.sh`), so imports and driver scripts work as they did originally.
`MANIFEST.tsv` lists every file and where it came from. Only scripts that produced the published results are included; superseded versions, backups and exploratory scripts are left out.

No data are included. Patient-derived images and tables cannot be shared (see Data availability). Scan identifiers that were written directly into scripts have been replaced by codes (`SCAN_01`–`SCAN_08`). Notebook outputs have been cleared.

## Software

- Python 3.10.20 (conda env `pet_seg`): numpy 2.2.5, scipy 1.15.3, pandas 2.3.3, nibabel 5.4.2, statsmodels 0.14.6, scikit-learn 1.7.2, scikit-image 0.25.2, pydicom 3.0.2, h5py 3.16.0, ANTsPy 0.6.3, matplotlib 3.10.9 (Arial).
- R 4.5.2 (conda env `R452`): mgcv 1.9.4, data.table 1.18.4, survival 3.8.6, ggplot2 4.0.3, patchwork 1.3.2, ggrepel 0.9.8, readxl 1.5.0, jsonlite 2.0.0, digest.
- External tools: TotalSegmentator 2.0.5 and dcm2niix (steps 2 and 8 only), poppler `pdftoppm` (step 6, image checks only).

Paths are written as absolute paths in the shared modules (`*_common.py`, `f3common.py`, `sstyle.py`, `se_common.py`, `fig5_style.py`). To run elsewhere, change the root (`/mnt/HDD_1/HDD2_users/hanfei/age`) and the data locations there.
Each analysis writes into a run folder named by a hash of its configuration (`runs/<hash>/`). That folder holds `config.json`, logs and `complete.json` (SHA-256 of the code, inputs and outputs). Random seeds are fixed in these configurations.

## Steps

### 1. Compression of organ uptake distributions — `01_compression_K4000/`
- `age_pet_connectomes/spatial_k4000.py`: the frozen module that every cohort uses. It maps the segmentation labels to the 15 nodes, reads PET (SUV) and labels, and runs the spatially aware iterative merging. Neighbouring voxels with similar SUV become weighted points: positions in mm, k = 8 nearest neighbours rebuilt each iteration, intensity weight 0.25, at most K = 4,000 points per organ. Voxel mass and mean SUV are conserved exactly, and the module checks this. It also provides `distribution()` and the weighted energy distance.
- `age_pet_connectomes/01_spatial_compression_plateau.ipynb`: the pilot used to choose K (70 PET/MRI participants, 50 calibration / 20 validation, K = 1,000–5,000) by comparing results with exact full-voxel calculations. Run folder `spatial_compression_results/pilot_f9a6df635d79`. → Supplementary Fig. 8, Supplementary Table 12 (step 9: `f08_compression.py`, `t07_compression.py`).
  The optional cross-check against the reference implementation of Labarthe et al. loads that code from its own location; it is not redistributed here.

### 2. Individual networks — `02_individual_networks/`
The energy distance between the weighted SUV distributions of two organs gives W = exp(−ED), a 15 × 15 network per participant. Every cohort imports `spatial_k4000.py`.
- **PET/MRI** (discovery, n = 870 before exclusion): `age_pet_connectomes/individual_connectomes.py`, driven by `02_individualized_connectomes_K4000.ipynb` (`run_pipeline(mode='all')`). It takes the first scan per person and requires every node to have ≥ 20 voxels. Output: `individual_connectome_results/all_1cd32a1d4672`.
- **PET/CT** (replication, n = 220): `age2_pet_connectomes/06_petct_external_validation.py` handles clinical matching, maps CT labels to the 15 nodes, resamples them to the PET grid by nearest-neighbour interpolation, then compresses and builds networks. `audit_dicom_units.py` checks DICOM units, `petct_statistics.py` writes the cohort network tables and organ scores, and `verify_petct_outputs.py` checks the outputs.
- **Test–retest** (n = 48): `R1_test_retest/code/`. Driver `run_all.sh`; stages 00 audit → 01 images (compression, networks) → 02 statistics (ICC, Bland–Altman, wSD, MDC95) → 03 figures → 04 report. → Supplementary Fig. 2.
- **HFrEF**: `anzhen_hf_122/scripts/run.py` collects the NIfTI files and segmentations. `figure5_bmi_hf/code/step0_partB.py` reads DICOM headers and SUV factors, `geometry_fix_check.py` checks CT geometry, and `build_anzhen_connectomes.py` builds the networks. In `figure5_bmi_hf/amendment2_reseg/code/`, `01_fix_ct.py` corrects the CT slice direction, `02_totalseg*.sh` re-segments, `03_build.py` rebuilds those networks, `07_dose_check.py` and `08_build_dosecorr.py` apply the dose correction, `04_blind.py` writes the outcome-blind feature tables, and `05_norm.R` and `06_outcome.R` produce the healthy normalisation and the outcomes. The final set is n = 122.
- **NICMS** (same-scanner comparison, n = 62): `figure5_bmi_hf/nicms/code/01_convert.py` (dcm2niix, SUV factor) → `02_totalseg_one.sh` → `03_build.py` → `04_prep.py`.

### 3. Scan screening and exclusion — `03_scan_screening_and_exclusion/`
- `R3_global_scale_check/code/` (`00_inputs.py`, `01_scores.py`, `r3_common.py`; driver `run_all.sh`): global uptake level m for each scan.
- `R3_global_scale_check/R3b_common_factor/code/`: `s02_tech_covariates.py` reads injected activity, uptake time and glucose from DICOM. `s03_extreme_scans.py` applies the extreme-value screen (any organ residual > 10 SD from the age-, sex- and BMI-adjusted organ GAM) and draws maximum-intensity projections for review. The seven excluded scans are listed in `se_common.py` (step 4; Supplementary Table 13).
- The EX screening rules for the sensitivity sample are applied in `s01_screening.py` (step 4).

### 4. Figure 1 — edge age effects and replication — `04_Figure1_edge_age_effects/`
- `age_pet_connectomes/age_effects.py`, `age_effects_gam.py`, `age_effects_gam_backend.R`, `03_continuous_age_effects_GAM_K4000.ipynb`: the original edge GAM run, W ~ s(age, cr, k = 6) + sex + BMI (REML). It fixes the 41/68-year endpoints and the subject lists.
- `R5_obesity_direction/code/prepare_R5_inputs.py` (+ `config.locked.json`, `R5_lib.R`): network and subject tables for both cohorts.
- `sensitivity_extreme_scans/code/`: the final re-run without the seven extreme scans (run `33be5720fd2d`), driven by `run_all.sh`:
  `s00_reproduce.py` (reproduction gate) → `s01_screening.py` (EX rules) → `s02_fig1.py` + `se_edge_gam_backend.R` (edge age effects Δ, n = 863) → `s03_r5.py` + `R5/*.R` (PET/CT effects with scanner adjustment, the ageing direction A, bootstrap, QAP; also used in Fig. 5) → `s04_fig2.py` + `se_organ_gam.R` (step 5) → `s05_r4.py`, `s06_figures.R`, `s07_report.py` (checks and report).
  Shared modules: `se_common.py`, `se_lib.py`.
- `sensitivity_extreme_scans/figures_final/code/make_figure1.py` draws Fig. 1a–f and computes the cross-cohort Spearman correlation with its 10,000-permutation QAP test. `export_panels.py` runs `make_figure1.py` and `make_figure2.py` and exports single panels.

### 5. Figure 2 — organ trajectories and residual co-ageing — `05_Figure2_organ_coageing/`
- `age_pet_connectomes/organ_vulnerability.py` (+ `organ_aging_common.py`, `organ_aging_gam.R`, `04_organ_vulnerability_K4000.ipynb`): the organ score, defined as the mean ED to the same organ of each young-reference member (< 45 years).
- `age_pet_connectomes/coaging.py` (+ `05_coaging_K4000.ipynb`): residual co-ageing, permutation blocks (sex × age decade × BMI half) and trajectory similarity. The final values come from `s04_fig2.py` (step 4), which imports these functions.
- `make_fig2d_reference_change.py` (run first) writes the panel d table. `make_figure2.py` draws Fig. 2a–f and computes the Spearman co-ageing matrix, 4,999 stratified permutations, Benjamini–Hochberg q values and the PET/CT QAP test.

### 6. Figure 3 — organ fat and age prediction — `06_Figure3_fat_and_prediction/`
- `R7_metric_benchmark/code/` (run `937f8570af28`, `run_all.sh`): alternative distance metrics (Supplementary Fig. 1) and the fat-like fraction (`s02_metrics.py`, `s07_fat.py`) → Fig. 3c.
- `R8_fat_mediation/code/` (run `cfedae007c14`, `run_all.sh`): `s01_ff.py` computes the Dixon fat fraction and `s02_hu.py` the CT fat index. `s03_qc.py` performs fat–water swap QC (Supplementary Fig. 9). `s04_desc.py` fits organ-fat age effects (Fig. 3b), and `s05_mediation.py` fits the fat-adjusted edge effects and partial correlations (Fig. 3d; Supplementary Tables 2–4).
- `R9_prediction/code/` (run `023f3d1b967b`): feature sets from the networks, organ scores and radiomic baselines (`s00`–`s03`, `s12`–`s14`), then Lasso age prediction in nested cross-validation (10 outer folds × 5 repeats; corrected resampled t test), `s16_noEX_summary.py` with `R16_MODEL=lasso` → Fig. 3e.
- `figure3_final/panel_a/code/`: `fig3a_select.py` → `fig3a_render.py` → `fig3a_fusion.py` (PET/MR fusion example, Fig. 3a) → `fig3a_report.py`.
- `figure3_final/code/`: `build_sources.py` → `make_figure3.py` → `finalize.py` (source data, checks).

### 7. Figure 4 — blood pool, skeletal muscle and spleen — `07_Figure4_blood_pool_and_GTEx/`
- `organ_distribution_age/code/make_distribution_figure_v5.py` (+ helpers in `make_distribution_figure.py`): pooled voxel distributions and the per-participant shift function (Fig. 4a,b).
- `R10_blood_pool/code/01_extract_blood_pool.py` measures aortic and caval blood-pool SUV (voxels ≥ 6 mm from the vessel surface). `02_blood_pool_tests.py` gives the age effects and blood-pool-normalised organ slopes (Fig. 4c,d; Supplementary Fig. 3).
- `GTEx_v8/scripts/00_gtex_sample_list.py`: the GTEx v8 sample lists (skeletal muscle n = 803, spleen n = 241). Every sample of the tissue in the public v8 gene TPM matrix (one per donor), with age bin and sex from SubjectPhenotypes. It reproduces byte for byte the `sample_metadata.csv` files that the muscle and spleen scripts read (run it first).
- `基因关联/muscle/code/`: `02_export_umap.py` → `04_prepare_reference.py` → `09_atlas_markers.py` → `10_marker_scores.py` → `12_inflammation_fibrosis.py` → `11_figure.py` (with `03_figure.py`). These cover the single-nucleus atlas UMAP and markers, GTEx v8 skeletal-muscle marker scores, pathology fat % and ECM programmes (Fig. 4e–g; Supplementary Fig. 4a,b).
- `基因关联/spleen/code/` (`run_all.sh`, `run_stroma_rp.sh`; helpers in `common.py`): `01_extract.py` (GTEx H&E slides) → `02_segment.py` (white pulp) → `03_rna_scores.py` → `05_stroma_redpulp.py` → `06_models_stroma_rp.py` → `10_fig_spleen_main.py` (+ `07_fig_schematic.py`) (Fig. 4h–j; Supplementary Fig. 4c,d).
- `figure4_final/code/make_figure4.py`: assembles Fig. 4 from the scripts above.

### 8. Figure 5 — obesity, metabolic markers and heart failure — `08_Figure5_obesity_metabolic_HF/`
- The ageing direction A comes from step 4 (`03_R5/E7/02_age_axis/frozen_age_axis.csv`).
- `figure5_bmi_hf/code/`:
  - `extract_R5_boot.R` → `partA_reuse.py`: the A78 axis, BMI compass points and organ contributions.
  - `run_partA.R` (launched by `run_partA_rest*.sh`) → `partA_summarize.py`: the ageing-axis score sᵢ by BMI (Fig. 5a).
- `figure5_bmi_hf/metabolic_upstream/code/`: `01_inputs.py` → `02_models.R` → `03_summarise.R`. These cover the BMI projection with and without CT fat indices and metabolic indices, and the per-index projections (Fig. 5b,c; Supplementary Tables 5–7).
- `figure5_bmi_hf/hf_ageing_branches/code/`: `01_hu.py`, `02_bloodpool.py`, `03_clinical.py`, `04_models.py`, `06_posthoc_uptake.py`. These produce the HF clinical, CT and blood-pool measures.
- `figure5_bmi_hf/nicms/code/05_healthy_norm_for_nicms.R`, `06_cross.py`: HFrEF vs NICMS on A with bootstrap and QAP (Fig. 5d; Supplementary Fig. 6).
- `figure5_bmi_hf/within_age_direction/code/`: the age effect along A within each cohort (Fig. 5e).
- `figure5_bmi_hf/two_burden_bnp/code/`: `00_clinical_verified.py` → `01_bnp_burden.R` → `02_mi_bnp.R` (multiple imputation, m = 100, Rubin's rules) → `03_mi_bnp_fcs.R` (chained equations) → `04`–`06` (Kaplan–Meier and curves) → `07_mi_combined_hr.R`. These give the MACE Cox models (Fig. 5f; Supplementary Fig. 7; Supplementary Tables 8–10).
- `figure5_bmi_hf/code/make_figure5_v2.py` (+ `fig5_style.py`): draws Fig. 5.

### 9. Supplementary figures, tables and data — `09_supplementary/`
`supplementary/code/`: one script per item, all reading results from the steps above. Shared style and paths are in `sstyle.py`.
- `f01`–`f09` produce Supplementary Figs. 1–9.
- `t01`–`t07` produce Supplementary Tables 1–13.
- `d01_supplementary_data.py` produces Supplementary Data 1–2.
- `c01_combine_tables.py` produces the combined table files.
- `t07_compression.py` needs `f08_compression.py` to have run first.

## Segmentation

Organs and tissues were segmented with TotalSegmentator, and in PET/MRI the MR was registered to the PET with ANTs, as described in Methods. The code starts from the PET image and the label maps on the PET grid. The re-segmentation scripts for HFrEF and NICMS (`02_totalseg*.sh`) are included because they belong to those cohorts' network builds.

## License

MIT (see `LICENSE`). The license covers the code in this repository only, not the cohort data or third-party resources (GTEx, the skeletal muscle atlas, TotalSegmentator).
