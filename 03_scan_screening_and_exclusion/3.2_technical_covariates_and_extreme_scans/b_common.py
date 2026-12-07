"""R3b common-component tracing: locked configuration and shared helpers.

All upstream folders are READ ONLY. Every output goes to
R3_global_scale_check/R3b_common_factor/runs/<config_hash>[_pilot]/ .
"""
import os
import sys
import json
import hashlib
from pathlib import Path

sys.dont_write_bytecode = True
for _v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_v] = '1'
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ['R3_PILOT'] = '0'          # r3_common.load_cohort must never subsample on its own

import numpy as np   # noqa: E402
import pandas as pd  # noqa: E402

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
OUT = AGE / 'R3_global_scale_check' / 'R3b_common_factor'
CODE = OUT / 'code'
R3G = AGE / 'R3_global_scale_check' / 'runs' / '最终'          # complete.json config_hash = abeda74d21e2
R3G_HASH = 'abeda74d21e2'
R3G_CODE = AGE / 'R3_global_scale_check' / 'code'
DISC = AGE / 'age_pet_connectomes'
ROOT = AGE / 'age2_pet_connectomes'
CT = ROOT / 'PETCT_external_validation'
S05 = DISC / 'coaging_results' / 'coaging_246be65e8a64'        # hash-verified Stage 05 (identical to 38fff343b896)
S05_NAMED = DISC / 'coaging_results' / 'coaging_38fff343b896'
R5_RUN = AGE / 'R5_obesity_direction' / 'runs' / '5cd2063a451c'
DICOM_MRI = Path('/mnt/HDD_2/Screen/Dongfang-old/data/Dicom/Dongfang')          # <PID>/wb/<series>/*.dcm
DICOM_CT = Path('/mnt/HDD_1/Screen/Shaoyifu_screen/data/Dicom/Dicom_healthy')    # <name>/<series>/*.dcm
CT_CLINICAL = Path('/mnt/HDD_1/Screen/Shaoyifu_screen/Info/临床信息.xlsx')         # 220 rows; 登记号 = PID column
MRI_SELECTED = DISC / 'individual_connectome_results' / 'all_1cd32a1d4672' / 'selected_subjects.csv'
MRI_SUBJ = DISC / 'individual_connectome_results' / 'all_1cd32a1d4672' / 'subjects'
CT_SUBJ = CT / 'subjects'
PY = '/home/hanfei/miniconda3/envs/pet_seg/bin/python'
RSCRIPT = '/home/hanfei/miniconda3/envs/R452/bin/Rscript'
os.environ.setdefault('GAM_RSCRIPT', RSCRIPT)

sys.path.insert(0, str(DISC))
import coaging                 # noqa: E402  frozen correlation / residual_inference / trajectory_similarity
import organ_aging_common as oac  # noqa: E402  bh, read_wide

NAMES = ['brain', 'spleen', 'kidney', 'liver', 'stomach', 'pancreas', 'adrenal_glands', 'lung', 'thyroid_gland',
         'intestine', 'heart', 'subcutaneous_fat', 'torso_fat', 'skeletal_muscle', 'vertebrae']
COHORTS = ['PETMRI', 'PETCT']
SEEDS = {'PETMRI': 20260917, 'PETCT': 20260920}
IU = np.triu_indices(15, 1)
PILOT = os.environ.get('R3B_PILOT', '0') == '1'
WORKERS = min(12, int(os.environ.get('R3B_WORKERS', '12')))
VERSIONS = ['T0', 'T1', 'T2', 'T3', 'T4', 'T5']
METHODS = ['pearson', 'spearman']

CONFIG = dict(
    analysis='R3b common-component tracing (Figure 2 b)', config_version=1, pilot=PILOT,
    pilot_design=('80 random non-reference subjects per cohort (seed 1); 99 permutations, 100 bootstrap; '
                  'DICOM extraction on all subjects of the pilot sample') if PILOT else None,
    r3g_run=str(R3G), r3g_config_hash=R3G_HASH, stage05=str(S05), stage05_named_in_prompt=str(S05_NAMED), petct=str(CT),
    dicom=dict(PETMRI=str(DICOM_MRI), PETCT=str(DICOM_CT),
               series_rule_PETMRI='wb/ sub-series whose name contains pet or PMR_WB (no UMAP/MIP/scout), FDG only; '
                                  'the series whose DICOM SUV factor (weight g / decay-corrected dose) matches frozen '
                                  'selected_subjects.SUV_ratio (rel. diff < 1e-2) is the scored series; a single FDG series is used as is (difference reported)',
               series_rule_PETCT='folder <matched_imaging_subject>/<analysis_subjects.series>; SUV factor checked against SUV_ratio',
               blood_glucose=dict(location='RadiopharmaceuticalInformationSequence[0] > (0061,1606) private ST, JSON key "BloodGlucose" '
                                           '(UIH; mirrored in (0067,100D) SH, creator PrivateCreator10)',
                                  units='string "x.xmmol/L" or bare number; mg/dL if unit says so or cohort median > 30 (then /18)',
                                  valid_range_mmol_L=[2, 30],
                                  GE_Discovery_MI='no glucose element in GE PET headers; (0009,10F3) unnamed GEMS_PETD_01 value '
                                                  'extracted as an UNVERIFIED candidate for description only (never used)')),
    ct_clinical=str(CT_CLINICAL),
    organ_score='organ_vulnerability.mean_reference_energy, R3G V0 (= frozen stage-04 / PET/CT scores)',
    base_gam="A ~ s(age,bs='cr',k=6) + male + BMI_c, Gaussian REML, non-reference cohort",
    versions=dict(T0='base model, covariate-complete cases', T1='+ log(m_median)',
                  T2='+ log(dose/kg) + s(uptake,bs=cr,k=4) + glucose + s(scan_date,bs=cr,k=4)',
                  T3='T1 + T2 (primary, Figure 2 b2)', T4='T3 refit without extreme scans (|z|>10 in V0 residuals)',
                  T5='T3 residuals with PC1 of standardized residuals removed',
                  T3_noglucose='T3 without glucose (run when glucose missing > 20% in that cohort)'),
    glucose_missing_threshold=0.20,
    inference=dict(function='coaging.residual_inference (Pearson, frozen); identical algorithm with per-sample ranks (Spearman)',
                   n_permutations=99 if PILOT else 4999, n_bootstrap=100 if PILOT else 1000, seeds=SEEDS),
    median_boot=dict(B=100 if PILOT else 1000, seed=20260917),
    qap=dict(n_perm=99 if PILOT else 4999, seed=20260917),
    pca_boot=dict(B=100 if PILOT else 1000, seed=20261115),
    cov_boot=dict(B=100 if PILOT else 1000, seed=20261116),
    extreme=dict(z_primary=10, z_secondary=5, z_definition='V0 non-reference residual / SD(residual) per organ (ddof=1)',
                 controls=3, control_seed=1, control_rule='random 3 of the subjects with max |z| < 0.5'),
    flags=dict(uptake_min_low=40, uptake_min_high=120, dose_per_kg_quantiles=[0.01, 0.99]),
    tolerances=dict(r_abs=1e-8, residual_abs=1e-8, suv_ratio_rel=1e-2),
    classification=dict(
        primary='PETMRI, T3, Spearman; Pearson and PET/CT reported as support',
        retained='relative median (version / T0) >= 0.75', lost='relative median < 0.50',
        structure='Spearman of the 105 correlations vs T0 > 0 with QAP P < 0.05',
        replication='PET/MRI vs PET/CT of the same version: Spearman > 0 with QAP P < 0.05',
        tech_R2_small='R2 of PC1 ~ measured technical variables (without log m) < 0.10',
        biological='T2 and T3 retained AND T3 structure AND replication AND tech_R2_small',
        m_bound='T1 relative median < 0.75 AND T2 retained',
        technical='T2 or T3 relative median < 0.50 OR T3 structure not retained',
        extreme_driven='T4 vs T3: |median change| / T3 median > 0.25 OR Spearman(T4, T3) < 0.80',
        note='all rules are evaluated and every one that applies is reported; nothing is reconciled'),
    resources=dict(max_cpus=12),
)


def config_hash():
    return hashlib.sha256(json.dumps(CONFIG, sort_keys=True, default=str).encode()).hexdigest()[:12]


RUN = OUT / 'runs' / (config_hash() + ('_pilot' if PILOT else ''))
DIRS = ['00_QC', '01_reproduce', '02_tech_covariates', '03_extreme_scans', '04_common_component', '05_adjusted_coaging',
        '06_petct', '07_figures', '08_source_data', '09_report', 'logs']


def ensure_dirs():
    for d in DIRS:
        (RUN / d).mkdir(parents=True, exist_ok=True)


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
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(float(o)) else float(o)
    return o


def js(obj, path):
    Path(path).write_text(json.dumps(_clean(obj), ensure_ascii=False, indent=2, default=str, allow_nan=False))


def pilot_pids(co, nonref_pids):
    rng = np.random.default_rng(1)
    pids = np.asarray(nonref_pids)
    return set(pids[rng.choice(len(pids), min(80, len(pids)), replace=False)])


def cohort(co):
    """Frozen non-reference cohort (R3G tables) with m_median; PID order = R3G V0 residual file order."""
    lv = pd.read_csv(R3G / '02_global_level' / f'global_level_{co}.csv', dtype={'PID': str})
    res = pd.read_csv(R3G / '04_gam_residuals' / co / 'V0' / 'nonref' / 'organ_gam_residuals.csv', dtype={'PID': str})
    d = lv[~lv.is_ref.astype(bool)].reset_index(drop=True)
    assert d.PID.tolist() == res.PID.tolist(), 'R3G non-reference order mismatch'
    if PILOT:
        keep = pilot_pids(co, d.PID)
        d = d[d.PID.isin(keep)].reset_index(drop=True)
    return d


def all_subjects(co):
    lv = pd.read_csv(R3G / '02_global_level' / f'global_level_{co}.csv', dtype={'PID': str})
    if PILOT:
        keep = pilot_pids(co, lv.PID[~lv.is_ref.astype(bool)])
        lv = lv[lv.PID.isin(keep)].reset_index(drop=True)
    return lv


def read_rows(path, pids):
    t = pd.read_csv(path, dtype={'PID': str})
    assert not t.PID.duplicated().any() and set(pids) <= set(t.PID), f'PID mismatch: {path}'
    return t.set_index('PID').loc[list(pids), NAMES].to_numpy(float)


def v0_residuals(co, pids):
    return read_rows(R3G / '04_gam_residuals' / co / 'V0' / 'nonref' / 'organ_gam_residuals.csv', pids)


def organ_scores(co, pids):
    s = pd.read_csv(R3G / '03_organ_scores' / f'organ_scores_{co}_V0.csv', dtype={'PID': str}).set_index('PID')
    return s.loc[list(pids), NAMES].to_numpy(float)


# ----------------------------------------------------------------------------------------------- inference
def rank_cols(X):
    from scipy.stats import rankdata
    return np.column_stack([rankdata(X[:, j]) for j in range(X.shape[1])])


def infer(E, d, method, n_perm, n_boot, seed):
    """Pearson: frozen coaging.residual_inference. Spearman: the same algorithm, same RNG stream
    (identical permutations and bootstrap rows), applied to ranks; bootstrap samples are re-ranked."""
    names = np.array(NAMES)
    if method == 'pearson':
        edges, R, blocks = coaging.residual_inference(E, d, names, n_perm, n_boot, seed)
        return edges, R, blocks
    E = np.asarray(E, float)
    n, p = E.shape
    Rk = rank_cols(E)
    observed = coaging.correlation(Rk)
    iu = np.triu_indices(p, 1)
    valid = np.isfinite(observed[iu])
    Z = Rk - Rk.mean(0)
    Z /= np.sqrt((Z ** 2).sum(0))
    labels, blocks = coaging.permutation_blocks(d)
    if sum(len(b) for b in blocks if len(b) > 1) < max(20, n // 2):
        raise ValueError('Too few subjects exchangeable within permutation blocks')
    rng = np.random.default_rng(seed)
    exceed = np.zeros(len(iu[0]), int)
    for b in range(n_perm):
        sh = Z.copy()
        for ix in blocks:
            if len(ix) > 1:
                for j in range(p):
                    sh[ix, j] = Z[rng.permutation(ix), j]
        null = (sh.T @ sh)[iu]
        exceed += valid & (np.abs(null) >= np.abs(observed[iu]) - 1e-14)
    pv = (1 + exceed) / (n_perm + 1)
    boot = np.full((n_boot, len(iu[0])), np.nan)
    for b in range(n_boot):
        draw = rng.integers(0, n, n)
        boot[b] = coaging.correlation(rank_cols(E[draw]))[iu]
    lo, hi = np.nanquantile(boot, [.025, .975], axis=0)
    edges = pd.DataFrame(dict(roi_i=names[iu[0]], roi_j=names[iu[1]], n=n, r=observed[iu], p_permutation=pv,
                              q_fdr=oac.bh(pv), ci_low=lo, ci_high=hi, r_spearman=observed[iu],
                              status=np.where(valid, 'ok', 'constant_or_unavailable_organ')))
    edges['significant'] = edges.q_fdr.lt(.05) & edges.status.eq('ok')
    return edges, observed, pd.DataFrame(dict(PID=d.PID, block=labels))


def corr_m(E, method):
    return coaging.correlation(rank_cols(E) if method == 'spearman' else E)


def median_boot(E, method, B, seed):
    rng = np.random.default_rng(seed)
    return np.array([np.nanmedian(corr_m(E[rng.integers(0, len(E), len(E))], method)[IU]) for _ in range(B)])


def pca(E):
    """Standardize per organ, PCA of the correlation matrix, PC1 sign: mean loading > 0."""
    Z = (E - E.mean(0)) / E.std(0, ddof=1)
    val, vec = np.linalg.eigh(np.corrcoef(Z, rowvar=False))
    o = np.argsort(val)[::-1]
    val, vec = val[o], vec[:, o]
    v1 = vec[:, 0] * (1 if vec[:, 0].mean() >= 0 else -1)
    sc = Z @ v1
    return Z, v1, val, sc


def qap(x, y, B, seed):
    """Spearman over 105 elements; synchronous organ-label permutation of matrix y; two-sided (R3G definition)."""
    from scipy import stats
    rng = np.random.default_rng(seed)
    M = np.zeros((15, 15)); M[IU] = y; M += M.T
    rho = stats.spearmanr(x, y).statistic
    null = np.array([stats.spearmanr(x, M[np.ix_(q, q)][IU]).statistic for q in (rng.permutation(15) for _ in range(B))])
    return rho, (1 + np.sum(np.abs(null) >= abs(rho) - 1e-14)) / (B + 1)
