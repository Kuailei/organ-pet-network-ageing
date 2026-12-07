"""Stage 08: Figure 3 c source data (section 10 formats) + check-figure source data."""
import sys
import shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r9_common import *  # noqa


def main():
    o = RUN / '08_source_data' / 'fig3'; o.mkdir(parents=True, exist_ok=True)
    A = pd.read_csv(RUN / '02_external' / 'A_mae.csv'); A['setting'] = 'A'
    B = pd.read_csv(RUN / '03_cv_mri' / 'B_mae.csv'); C = pd.read_csv(RUN / '04_cv_ct' / 'C_mae.csv')
    cols = ['target', 'setting', 'feature_set', 'n_train', 'n_test', 'mae', 'mae_ci_low', 'mae_ci_high', 'rmse', 'r2', 'pearson_r', 'calib_slope']
    pd.concat([A[cols], B[cols], C[cols]]).to_csv(o / 'fig3c_mae.csv', index=False)
    GA = pd.read_csv(RUN / '02_external' / 'A_gains.csv'); GA['setting'] = 'A'
    GB = pd.read_csv(RUN / '03_cv_mri' / 'B_gains.csv'); GC = pd.read_csv(RUN / '04_cv_ct' / 'C_gains.csv')
    G = pd.concat([GA, GB, GC])
    gc = ['target', 'setting', 'comparison', 'set_x', 'set_ref', 'gain', 'gain_ci_low', 'gain_ci_high', 'p', 'q']
    G[G.comparison.isin(list(COMPARISONS))][gc].to_csv(o / 'fig3c_gain.csv', index=False)
    G[~G.comparison.isin(list(COMPARISONS))][gc[:-1]].to_csv(RUN / '08_source_data' / 'supp_descriptive_gains.csv', index=False)
    P = pd.read_csv(RUN / '02_external' / 'A_predictions.csv')
    P[['target', 'subject_hash', 'cohort', 'true_value', 'pred_P2', 'pred_P0', 'pred_P3']].to_csv(o / 'fig3c_predictions.csv', index=False)
    S = pd.read_csv(RUN / '05_sensitivity' / 'sensitivity_gains.csv')
    GA2 = GA.copy(); GA2['variant'] = 'main_ridge'
    S = pd.concat([GA2, S])
    S[S.comparison.isin(list(COMPARISONS))][['target', 'variant', 'comparison', 'gain', 'gain_ci_low', 'gain_ci_high']].to_csv(
        o / 'fig3c_sensitivity.csv', index=False)
    (o / 'README.txt').write_text(
        'Figure 3 c source data (R9 run %s).\n'
        'fig3c_mae.csv: setting A = PET/MRI-trained ridge evaluated once on PET/CT (MAE CI: 2000 paired bootstrap, strata sex x scanner);\n'
        '  B/C = nested repeated CV (10 x 5) in PET/MRI / PET/CT; mae = mean fold MAE, CI = Nadeau-Bengio corrected t interval;\n'
        '  rmse, r2, pearson_r, calib_slope from pooled out-of-fold predictions per repeat, averaged over repeats.\n'
        'fig3c_gain.csv: gain = MAE(set_ref) - MAE(set_x) (> 0: set_x better). A: bootstrap CI, paired sign-flip permutation P (10000);\n'
        '  B/C: corrected repeated-CV t test. q = BH over H1-H5 within target (x setting).\n'
        'fig3c_predictions.csv: PET/CT subjects (subject_hash = sha256(PID)[:12]).\n'
        'fig3c_sensitivity.csv: setting A, variants main_ridge, elastic_net, gbm, platform_std, EX.\n'
        'Feature sets: C0 covariates; P0 105 W = exp(-ED); P1 105 |mean diff|; P2 15 organ SUVmean; P3 = P2 + P0; '
        'P4 15 x 8 first-order; P0s 15 ED strengths.\n' % config_hash())
    # check-figure source data
    c = RUN / '08_source_data' / 'check_figures'; c.mkdir(exist_ok=True)
    for f in [RUN / '02_external' / 'A_mae.csv', RUN / '02_external' / 'A_gains.csv', RUN / '03_cv_mri' / 'B_fold_mae.csv',
              RUN / '04_cv_ct' / 'C_fold_mae.csv', RUN / '02_external' / 'A_predictions.csv', RUN / '06_supplementary' / 'learning_curve.csv',
              RUN / '05_sensitivity' / 'sensitivity_gains.csv', RUN / '06_supplementary' / 'P3_coefficients_importance.csv']:
        shutil.copy(f, c / f.name)
    mark('08_source_data')


if __name__ == '__main__':
    main()
