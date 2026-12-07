"""Stage 14: source data. Figure 3 files in the fixed section-11 format (14_source_data/fig3/) + check-figure CSVs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r7_lib import *  # noqa

SD = RUN / '14_source_data'
F3 = SD / 'fig3'


def main():
    ensure_dirs(); F3.mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(RUN / '05_replication' / 'metric_summary.csv')
    S = S[S.metric.isin(METRIC_CODES)].copy()
    S['metric_code'] = S.metric; S['metric_label'] = S.metric.map(lambda m: METRICS[m][0]); S['family'] = S.metric.map(lambda m: METRICS[m][1])
    b = S[['metric_code', 'metric_label', 'family', 'rho', 'rho_ci_low', 'rho_ci_high', 'rho_diff_vs_M0', 'rho_diff_ci_low', 'rho_diff_ci_high', 'qap_p',
           'icc_median', 'icc_q25', 'icc_q75', 'icc_diff_vs_M0', 'icc_diff_ci_low', 'icc_diff_ci_high']]
    b.to_csv(F3 / 'fig3b_metric_benchmark.csv', index=False)
    ls = pd.read_csv(RUN / '09_decomposition' / 'location_shape_edges.csv')
    ls[['edge_id', 'a_full_MRI', 'a_shape_MRI', 'a_full_CT', 'a_shape_CT', 'q_full_MRI', 'sig_direction']].to_csv(F3 / 'fig3c_location_shape.csv', index=False)
    lss = pd.read_csv(RUN / '09_decomposition' / 'location_shape_summary.csv')
    lss[['cohort', 'spearman_full_vs_shape', 'shape_share_median', 'shape_share_ci_low', 'shape_share_ci_high']].to_csv(F3 / 'fig3c_summary.csv', index=False)
    bd = pd.read_csv(RUN / '10_bands' / 'band_contrasts_main_with_ci.csv')
    bd[['cohort', 'edge_id', 'total', 'low', 'mid', 'high', 'total_ci_low', 'total_ci_high', 'low_share']].to_csv(F3 / 'fig3d_band_decomposition.csv', index=False)
    bs = pd.read_csv(RUN / '10_bands' / 'band_low_share_summary.csv')
    bs[['cohort', 'low_share_convergent', 'low_share_divergent', 'difference', 'ci_low', 'ci_high']].to_csv(F3 / 'fig3d_summary.csv', index=False)
    cu = pd.read_csv(RUN / '11_fat_fraction' / 'fat_fraction_curves.csv')
    cu[['cohort', 'organ', 'age', 'fit', 'ci_low', 'ci_high']].to_csv(F3 / 'fig3e_fat_fraction_curves.csv', index=False)
    fc = pd.read_csv(RUN / '11_fat_fraction' / 'fat_fraction_contrasts.csv')
    fc = fc.rename(columns={'contrast_raw': 'contrast', 'p_contrast_one_sided': 'p', 'q_top3': 'q'})
    fc[['cohort', 'organ', 'contrast', 'ci_low', 'ci_high', 'p', 'q', 'contrast_std']].to_csv(F3 / 'fig3e_fat_fraction_contrasts.csv', index=False)
    md = pd.read_csv(RUN / '11_fat_fraction' / 'internal_mediation.csv')
    md[['cohort', 'edge_id', 'a_total', 'a_adjusted', 'proportion_explained', 'ci_low', 'ci_high']].to_csv(F3 / 'fig3e_internal_mediation.csv', index=False)
    (F3 / 'README.txt').write_text(
        'Figure 3 source data (R7). Organs: lower-case underscore names; edges organA__organB (R5 Supp_S3 order).\n'
        'Cohorts: PETMRI = E7 sample (n=863), PETCT = all 220.\n'
        'b: C3 cross-platform Spearman rho of 105 age effects (PET/MRI vs PET/CT, both / PET/MRI E7 SD), 95% CI = paired R5 subject bootstrap '
        '(1000 replicates), diff vs M0 paired; qap_p = two-sided QAP (4999 synchronous organ-label permutations); icc = R1 ICC(2,1) over 105 edges, '
        'diff CI = R1 subject bootstrap (2000).\n'
        'c: a_full = M0 standardized age effect (41->68 / SD), a_shape = M5 (ED after removing each organ\'s weighted median), own SD; '
        'sig_direction from E7 PET/MRI M0 (q<0.05). shape_share = median over Figure 1 significant edges of contrast(M5)/contrast(M1), '
        'CI from paired R5 bootstrap.\n'
        'd: -delta of ED split into SUV bands (low < own subcutaneous P90; high >= P75 of the 15-organ union; mid between); fixed-sp additive GAM '
        'contrasts / PET/MRI SD of ED; convergence positive. low_share = low/total (NA if |total| < 0.1). Summary: medians over convergent / '
        'divergent Figure 1 edges with |total| >= 0.1; CI bootstrap (1000, R5 draws). PET/CT = test, PET/MRI = description.\n'
        'e: fat-like fraction = weighted fraction of points with SUV < own subcutaneous P90; curves on 45-88 (observed range), male=0, BMI at '
        'PET/MRI mean (PET/CT: first scanner level; contrast unaffected); contrast = f(68)-f(41) (fraction units), CI = GAM (unconditional), '
        'p one-sided (> 0), q = BH over pancreas/adrenal/vertebrae; contrast_std = / organ SD. Mediation: M0 edge GAM + fat fractions of the '
        'non-fat organ(s); a = contrast / PET/MRI SD of W; proportion = 1 - a_adjusted/a_total, CI bootstrap (1000).\n')
    # ---- check-figure source data
    keep = ['metric', 'label', 'family', 'icc_median', 'icc_diff_ci_low', 'icc_diff_ci_high', 'rho', 'rho_diff_ci_low', 'rho_diff_ci_high', 'qap_p',
            'C4_cos_A_vs_M0_MRI', 'C4_cos_A_vs_M0_CT', 'C5_score_CT', 'C5_p_CT', 'C5_score_MRI', 'C5_diff_CT_ci_low', 'C5_diff_CT_ci_high',
            'C6_cosine_MRI', 'C6_cosine_MRI_ci_low', 'C6_cosine_MRI_ci_high', 'C6_cosine_CT', 'C6_cosine_CT_ci_low', 'C6_cosine_CT_ci_high',
            'C6_cosine_diff_MRI_ci_low', 'C6_cosine_diff_MRI_ci_high', 'C6_cosine_diff_CT_ci_low', 'C6_cosine_diff_CT_ci_high',
            'C7_median_abs_r_MRI', 'C7_median_abs_r_CT', 'C7_diff_MRI_ci_low', 'C7_diff_MRI_ci_high', 'C7_diff_CT_ci_low', 'C7_diff_CT_ci_high',
            'rho_ci_low', 'rho_ci_high', 'icc_q25', 'icc_q75', 'C2_n_sig_MRI', 'C5_score_CT_ci_low', 'C5_score_CT_ci_high', 'C6_c_MRI', 'C6_c_MRI_ci_low',
            'C6_c_MRI_ci_high', 'C6_c_CT', 'C6_c_CT_ci_low', 'C6_c_CT_ci_high']
    S0 = pd.read_csv(RUN / '05_replication' / 'metric_summary.csv')
    S0[[c for c in keep if c in S0]].to_csv(SD / 'check1_metric_criteria.csv', index=False)
    pd.read_csv(RUN / '05_replication' / 'direction_cosine_matrix.csv').to_csv(SD / 'check2_direction_cosine.csv', index=False)
    S0[['metric', 'rho', 'rho_ci_low', 'rho_ci_high', 'icc_median', 'icc_median_ci_low', 'icc_median_ci_high']].to_csv(SD / 'check3_rho_icc.csv', index=False)
    bw = pd.read_csv(RUN / '09_decomposition' / 'between_within.csv')
    top = rjs(RUN / '09_decomposition' / 'decomposition_checks.json')
    sel = top['top5_convergent'] + top['top5_divergent']
    bw = bw[bw.edge_id.isin(sel)].assign(group=lambda x: np.where(x.edge_id.isin(top['top5_convergent']), 'convergent', 'divergent'))
    shp = ls[ls.edge_id.isin(sel)][['edge_id', 'a_full_MRI', 'a_shape_MRI', 'shape_share_MRI', 'shape_share_CT']]
    bw.merge(shp, on='edge_id', how='left').to_csv(SD / 'check4_decomposition.csv', index=False)
    bd.to_csv(SD / 'check5_band_contrasts.csv', index=False)
    pd.read_csv(RUN / '10_bands' / 'band_sensitivity_summary.csv').to_csv(SD / 'check5_band_sensitivity.csv', index=False)
    cu.to_csv(SD / 'check6_fat_curves.csv', index=False)
    pd.concat([fc.assign(version='P90'), pd.read_csv(RUN / '11_fat_fraction' / 'fat_fraction_sensitivity.csv')
               .rename(columns={'contrast_raw': 'contrast'})], ignore_index=True).to_csv(SD / 'check6_fat_contrasts_sensitivity.csv', index=False)
    S0[['metric'] + [c for c in S0 if c.startswith(('C5_', 'C6_'))]].to_csv(SD / 'check7_mechanism_bmi.csv', index=False)
    mark('14_source_data')
    print('source data written', flush=True)


if __name__ == '__main__':
    main()
