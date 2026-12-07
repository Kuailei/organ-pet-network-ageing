"""R9 individual prediction comparison (Figure 3 c): locked configuration and shared helpers.
Upstream folders are READ ONLY. Every output goes to R9_prediction/runs/<config_hash>[_pilot]/.
Subjects are identified only by subject_hash = sha256(PID)[:12] in every written file."""
import os
import sys
import json
import time
import hashlib
from pathlib import Path

sys.dont_write_bytecode = True
for _v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_v] = '1'

import numpy as np   # noqa: E402
import pandas as pd  # noqa: E402

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
OUT = AGE / 'R9_prediction'
CODE = OUT / 'code'
DISC = AGE / 'age_pet_connectomes'
CT = AGE / 'age2_pet_connectomes' / 'PETCT_external_validation'
SRC = DISC / 'individual_connectome_results' / 'all_1cd32a1d4672'
S04 = DISC / 'organ_vulnerability_results' / 'organ_vulnerability_6d4b0dce22d3'
R7 = AGE / 'R7_metric_benchmark' / 'runs' / '937f8570af28'
SENS = AGE / 'sensitivity_extreme_scans' / 'runs' / '33be5720fd2d'
EXCL = AGE / 'sensitivity_extreme_scans' / 'exclusion_lists'
RSCRIPT = '/home/hanfei/miniconda3/envs/R452/bin/Rscript'
PILOT = os.environ.get('R9_PILOT', '0') == '1'
WORKERS = min(4, int(os.environ.get('R9_WORKERS', '4')))

NAMES = ['brain', 'spleen', 'kidney', 'liver', 'stomach', 'pancreas', 'adrenal_glands', 'lung', 'thyroid_gland',
         'intestine', 'heart', 'subcutaneous_fat', 'torso_fat', 'skeletal_muscle', 'vertebrae']
IU = np.triu_indices(15, 1)
EDGE_ID = [f'{NAMES[i]}__{NAMES[j]}' for i, j in zip(*IU)]
FEAT8 = ['mean', 'sd', 'skew', 'kurt', 'entropy', 'p10', 'p50', 'p90']
SETS = ['C0', 'P0', 'P1', 'P2', 'P3', 'P4', 'P0s']
TARGETS = ['age', 'bmi']
COMPARISONS = {  # code: (set_x, set_ref, question)
    'H1': ('P3', 'P2', 'ED network on top of organ SUVmean (incremental value; primary)'),
    'H2': ('P0', 'P2', 'ED network alone vs organ SUVmean'),
    'H3': ('P0', 'P1', 'network vs network: distribution distance vs mean difference'),
    'H4': ('P4', 'P2', 'first-order radiomics vs organ SUVmean'),
    'H5': ('P3', 'P4', 'ED network (+SUVmean) vs distribution-based first-order features'),
}
DESCRIPTIVE = {**{f'{s}_vs_C0': (s, 'C0', 'better than covariates only') for s in SETS[1:]},
               'P0s_vs_P2': ('P0s', 'P2', 'equal feature count (15 vs 15)'),
               'P0s_vs_P0': ('P0s', 'P0', 'node strength vs full ED network (feature-count check)')}

SEED = 20261117
CONFIG = dict(
    analysis='R9 individual prediction comparison: ED network vs organ SUVmean (Figure 3 c); prompt R9_预测比较_服务器执行Prompt.md',
    config_version=1, pilot=PILOT,
    pilot_design='PET/MRI 100 (stratified by age), PET/CT 40; bootstrap 200, permutations 1000, CV repeats 2, learning curve 3 draws, '
                 'permutation importance 5 repeats' if PILOT else None,
    targets=dict(age='continuous, primary', bmi='continuous, secondary'),
    samples=dict(train='PET/MRI E7 = 870 minus 7 extreme scans = 863, INCLUDING the < 45 y reference group',
                 test='PET/CT all 220', EX='EX list: PET/MRI minus in_EX, PET/CT minus in_EX; only the main external test (setting A)',
                 subject_table='R7 00_QC/subjects_<cohort>.csv (R5 E7 row order; verified vs exclusion list and Stage 04 table)',
                 bmi_missing='excluded from BMI analyses only (count reported)'),
    features=dict(
        C0='covariates only (age model: male; BMI model: age + male)',
        P0='105 W = exp(-ED) (R7 02_metrics matrices M0; verified vs all_connectomes.npz)',
        P1='105 |weighted mean difference| (= -R7 M3; deterministic function of P2)',
        P2='15 organ weighted mean SUV (R7 N2_mean); primary reference',
        P3='P2 + P0 (120)',
        P4='15 organs x 8 first-order features (weighted mean, SD, skewness, excess kurtosis, entropy [0.1 SUV bins from 0, log2], '
           'P10, P50, P90), exactly the R7 M11 inputs (recomputed from the K=4000 caches with the frozen R7 code; no z-scoring across organs); '
           'contains P2',
        P0s='15 ED node strengths: mean W of each organ with the other 14 (sensitivity: same feature count as P2)',
        covariates='enter the model together with the features; standardised and penalised like the features',
        PETCT_setting_C='scanner (Discovery MI vs uMI 550, one binary column) added as covariate in setting C only'),
    model=dict(main='sklearn Ridge; StandardScaler fitted on training data only (inside the pipeline, so also inside inner folds)',
               alpha_grid='logspace(-3, 4, 50)', inner_cv='KFold(10, shuffle=True, random_state=seed); selection by mean absolute error',
               seed=SEED),
    settings=dict(
        A='train on all PET/MRI (inner 10-fold picks alpha), predict PET/CT once; nothing tuned on PET/CT (primary)',
        B='PET/MRI nested CV: outer RepeatedStratifiedKFold 10 x 5 (strata age decile x sex), inner 10-fold; identical splits for all sets',
        C='PET/CT nested CV: outer 10 x 5 (strata age quintile x sex x scanner; coarser than deciles because n = 220), inner 10-fold; '
          'scanner covariate',
        strata_fallback='if no stratum has >= 10 members (sklearn cannot split; pilot only), age bins are coarsened 10 -> 5 -> 3 -> 1; '
                        'the bins used are recorded (B_strata.json / C_strata.json)'),
    sensitivity=dict(
        elastic_net='ElasticNet, l1_ratio {0.1, 0.5, 0.9} x alpha logspace(-4, 1, 30) (sklearn ElasticNet objective scale), '
                    'inner 10-fold MAE, max_iter 50000',
        gbm='HistGradientBoostingRegressor, learning_rate {0.03, 0.1} x max_depth {2, 3} x max_iter {200, 500}, inner 10-fold MAE, '
            'early_stopping off, random_state seed; no feature scaling',
        platform='PET/CT feature columns z-scored with PET/CT own mean/SD (no labels), covariates with the training scaler; model unchanged',
        EX='EX sample, ridge, setting A',
        inference='paired bootstrap CI of gains (same scheme as setting A)'),
    metrics=dict(primary='MAE (age: years; BMI: kg/m2)', secondary=['RMSE', 'R2 (1 - SSE/SST on the test set)', 'Pearson r',
                 'calibration slope = slope of true on predicted (OLS)']),
    inference=dict(
        gain='Gain = MAE(reference) - MAE(comparison); > 0 means the comparison set has the smaller error',
        A_bootstrap='2000 paired bootstrap resamples of PET/CT test subjects stratified by sex x scanner, models not refitted; percentile 95% CI',
        A_permutation='10000 paired sign-flips of per-subject absolute-error differences; two-sided P',
        A_multiplicity='BH over H1-H5 within each target',
        BC='mean and SD of MAE over repeats x folds; paired difference by Nadeau-Bengio corrected repeated-CV t test '
           '(variance x (1/J + n_test/n_train), df = J - 1); CI from the same t distribution; BH over H1-H5 within target x setting',
        mae_ci_A='MAE 95% CI from the same bootstrap; B/C: corrected t interval of the fold MAEs'),
    decision_rules=dict(
        H1_pos='setting A age: H1 gain 95% CI > 0 -> ED network adds individual information beyond organ SUVmean',
        H2_pos='H2 gain CI > 0 -> ED network alone better than organ SUVmean',
        complementary='H2 CI < 0 and H1 CI > 0 -> ED alone worse than SUVmean but complementary',
        comparable='H1 and H2 CIs both include 0 -> ED comparable to organ SUVmean',
        inconsistent='a positive A conclusion (H1 or H2 CI > 0) whose mean gain is < 0 in BOTH setting B and setting C -> downgrade to '
                     '"inconsistent"',
        feature_count='P0s close to P0: paired bootstrap 95% CI of MAE(P0s) - MAE(P0) includes 0 (setting A) -> advantage not from '
                      'feature count',
        better='claimed only when the 95% CI of the gain excludes 0; otherwise "comparable"', bmi='same rules, secondary'),
    supplementary=dict(coefficients='P3 ridge on all PET/MRI, standardised coefficients, top 15 by |coef|',
                       permutation_importance='P3 model on PET/CT, each feature permuted 50 times, increase in MAE',
                       learning_curve='setting A, training fractions 25/50/75/100% x 20 random subsamples (100% is a single '
                                      'deterministic fit), sets P0, P2, P3, both targets',
                       predictions='per subject setting A predictions'),
    n_boot=200 if PILOT else 2000, n_perm=1000 if PILOT else 10000, cv_repeats=2 if PILOT else 5, cv_folds=10, inner_folds=10,
    lc_draws=3 if PILOT else 20, pi_repeats=5 if PILOT else 50,
    resources=dict(max_cpus=4, threads_per_process=1, parallel='only across CV folds / independent fits'),
    privacy='subjects identified by sha256(PID)[:12]; no names in outputs or logs',
)


def config_hash():
    return hashlib.sha256(json.dumps(CONFIG, sort_keys=True, default=str, ensure_ascii=False).encode()).hexdigest()[:12]


RUN = OUT / 'runs' / (config_hash() + ('_pilot' if PILOT else ''))
DIRS = ['00_QC', '01_features', '02_external', '03_cv_mri', '04_cv_ct', '05_sensitivity', '06_supplementary', '07_figures',
        '08_source_data', '09_report', 'logs']


def ensure_dirs():
    for d in DIRS:
        (RUN / d).mkdir(parents=True, exist_ok=True)


def shash(pid):
    return hashlib.sha256(str(pid).encode()).hexdigest()[:12]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()


def _clean(o):
    import math
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(float(o)) else float(o)
    return o


def js(obj, path):
    Path(path).write_text(json.dumps(_clean(obj), ensure_ascii=False, indent=2, default=str))


def rjs(path):
    return json.loads(Path(path).read_text())


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def done(stage):
    return (RUN / 'logs' / f'{stage}.done').exists()


def mark(stage, info=None):
    js(dict(stage=stage, time=now(), info=info or {}), RUN / 'logs' / f'{stage}.done')


def assert_locked():
    """Every stage that touches a test set calls this first: the locked configuration must exist and match."""
    f = RUN / '00_QC' / 'config_locked.json'
    lk = rjs(f)
    assert lk['config_hash'] == config_hash(), 'configuration changed after locking'
    return lk


# ------------------------------------------------------------------------------------------------ data
def subjects(co):
    return pd.read_csv(RUN / '00_QC' / f'subjects_{co}.csv')


def features(co):
    """Feature table (rows in subjects order). Returns dict set -> (X, names), plus covariate frame."""
    z = np.load(RUN / '01_features' / f'features_{co}.npz', allow_pickle=False)
    return z


def design(co, target, fset, s=None, F=None, scanner=False):
    """X (features + covariates), y, column names, and the number of covariate columns (last columns)."""
    s = subjects(co) if s is None else s
    F = features(co) if F is None else F
    cov = (['male'] if target == 'age' else ['age', 'male']) + (['scanner_dmi'] if scanner else [])
    C = s[cov].to_numpy(float)
    if fset == 'C0':
        X, names = C, list(cov)
    else:
        X = np.column_stack([F[fset], C]); names = [str(n) for n in F[fset + '_names']] + list(cov)
    y = s['age' if target == 'age' else 'BMI'].to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    return X, y, names, len(cov), ok


# ------------------------------------------------------------------------------------------------ models
ALPHAS = np.logspace(-3, 4, 50)


def ridge_search(seed):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, KFold
    return GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {'ridge__alpha': ALPHAS},
                        cv=KFold(CONFIG['inner_folds'], shuffle=True, random_state=seed), scoring='neg_mean_absolute_error', n_jobs=1)


def enet_search(seed):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import ElasticNet
    from sklearn.model_selection import GridSearchCV, KFold
    return GridSearchCV(make_pipeline(StandardScaler(), ElasticNet(max_iter=50000)),
                        {'elasticnet__alpha': np.logspace(-4, 1, 30), 'elasticnet__l1_ratio': [0.1, 0.5, 0.9]},
                        cv=KFold(CONFIG['inner_folds'], shuffle=True, random_state=seed), scoring='neg_mean_absolute_error', n_jobs=1)


def gbm_search(seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GridSearchCV, KFold
    return GridSearchCV(HistGradientBoostingRegressor(early_stopping=False, random_state=seed),
                        {'learning_rate': [0.03, 0.1], 'max_depth': [2, 3], 'max_iter': [200, 500]},
                        cv=KFold(CONFIG['inner_folds'], shuffle=True, random_state=seed), scoring='neg_mean_absolute_error', n_jobs=1)


SEARCH = {'ridge': ridge_search, 'enet': enet_search, 'gbm': gbm_search}


def best_param(gs):
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in gs.best_params_.items()}


def at_boundary(gs):
    a = gs.best_params_.get('ridge__alpha')
    return None if a is None else bool(np.isclose(a, ALPHAS[0]) or np.isclose(a, ALPHAS[-1]))


def scores(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); e = p - y
    sst = float(((y - y.mean()) ** 2).sum())
    vp = float(np.var(p))
    return dict(mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())), r2=1 - float((e ** 2).sum()) / sst,
                pearson_r=float(np.corrcoef(y, p)[0, 1]) if vp > 0 else np.nan,
                calib_slope=float(np.cov(y, p, ddof=0)[0, 1] / vp) if vp > 0 else np.nan)


def strat_boot(strata, B, seed):
    """Index matrix (B x n), resampling within strata."""
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata)
    groups = [np.flatnonzero(strata == g) for g in pd.unique(strata)]
    out = np.empty((B, len(strata)), dtype=np.int64)
    for b in range(B):
        out[b] = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
    return out


def paired_perm(abs_ref, abs_x, B, seed):
    d = np.asarray(abs_ref) - np.asarray(abs_x)
    obs = d.mean()
    rng = np.random.default_rng(seed)
    null = np.empty(B)
    for b0 in range(0, B, 1000):
        k = min(1000, B - b0)
        sg = rng.choice([-1.0, 1.0], size=(k, len(d)))
        null[b0:b0 + k] = (sg * d).mean(1)
    return float((1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (B + 1))


def nb_ttest(d, n_train, n_test):
    """Nadeau-Bengio corrected repeated CV t test. d: per-fold differences (J). Returns mean, CI, p."""
    from scipy import stats
    d = np.asarray(d, float); J = len(d)
    v = d.var(ddof=1) * (1 / J + n_test / n_train)
    se = np.sqrt(v)
    if se == 0:
        return float(d.mean()), float(d.mean()), float(d.mean()), 1.0
    t = d.mean() / se
    q = stats.t.ppf(.975, J - 1)
    return float(d.mean()), float(d.mean() - q * se), float(d.mean() + q * se), float(2 * stats.t.sf(abs(t), J - 1))


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def pool(fn, tasks):
    from concurrent.futures import ProcessPoolExecutor
    if WORKERS <= 1:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(WORKERS) as ex:
        return list(ex.map(fn, tasks, chunksize=1))
