"""Stage 07: Figure 3 f source data (section 9 format) + check-figure CSVs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r8_common import *  # noqa

SD = RUN / '07_source_data'


def main():
    ensure_dirs(); (SD / 'fig3').mkdir(parents=True, exist_ok=True)
    P = pd.read_csv(RUN / '05_mediation' / 'mediation_105_edges.csv')
    P = P.rename(columns={'edge': 'edge_id'})
    P[['cohort', 'mediator', 'edge_id', 'group', 'n', 'a_total', 'a_total_ci_low', 'a_total_ci_high', 'a_adj', 'a_adj_ci_low', 'a_adj_ci_high',
       'proportion', 'prop_ci_low', 'prop_ci_high']].to_csv(SD / 'fig3' / 'fig3f_mediation.csv', index=False)
    S = pd.read_csv(RUN / '05_mediation' / 'mediation_summary.csv')
    S[['cohort', 'mediator', 'prop_convergent_median', 'prop_divergent_median', 'difference', 'ci_low', 'ci_high']].to_csv(SD / 'fig3' / 'fig3f_summary.csv', index=False)
    C = pd.read_csv(RUN / '04_fat_descriptives' / 'fat_index_curves.csv')
    C[['cohort', 'organ', 'age', 'fit', 'ci_low', 'ci_high']].to_csv(SD / 'fig3' / 'supp_fat_index_curves.csv', index=False)
    K = pd.read_csv(RUN / '04_fat_descriptives' / 'fat_index_contrasts.csv')
    K[['cohort', 'organ', 'contrast', 'ci_low', 'ci_high', 'contrast_std', 'n']].to_csv(SD / 'fig3' / 'supp_fat_index_contrasts.csv', index=False)
    (SD / 'fig3' / 'README.txt').write_text(
        'R8 Figure 3 f source data. PETMRI: E7 sample, mediator dixon_ff = Dixon signal fat fraction (%), fat/(fat+water) on magnitude images, '
        'no T2*/T1/noise correction (not quantitative PDFF), median over the organ mask eroded by 1 voxel (MR space). PETCT: mediator ct_fat_index = '
        '-median HU (-250..250 HU; vertebrae interior, erosion 2, -250..1000 HU).\n'
        'a_total: edge age contrast [f(68)-f(41)] / sigma_e (E7 PET/MRI SD of W) from W ~ s(age)+sex+BMI(+scanner) on the complete-case subset; '
        'a_adj: same model + s(F_i, k=4) + s(F_j, k=4). CIs: subject bootstrap (2000, stratified). proportion = (a_total - a_adj)/a_total, '
        'reported only when the a_total CI excludes 0. group from Figure 1 (E7 PET/MRI q<0.05). PET/MRI thyroid has no MR label: thyroid edges '
        'adjusted for the other organ only.\n'
        'summary: median proportion over eligible convergent vs divergent edges, bootstrap CI of the difference.\n'
        'supp: fat-index age curves (45-88, observed range; male=0, BMI at PET/MRI mean) and contrasts 68 vs 41 (raw units, / SD).\n')
    # check-figure data
    P.to_csv(SD / 'check2_3_mediation_105.csv', index=False)
    C.to_csv(SD / 'check1_fat_index_curves.csv', index=False)
    f = RUN / '04_fat_descriptives' / 'fat_index_vs_R7.csv'
    if f.exists():
        pd.read_csv(f).to_csv(SD / 'check4_fat_index_vs_R7.csv', index=False)
    pd.read_csv(RUN / '03_qc' / 'dixon_qc.csv').to_csv(SD / 'check5_dixon_qc.csv', index=False)
    pd.read_csv(RUN / '05_mediation' / 'mediation_sensitivity_key6.csv').to_csv(SD / 'mediation_sensitivity_key6.csv', index=False)
    mark('07_source_data')


if __name__ == '__main__':
    main()
