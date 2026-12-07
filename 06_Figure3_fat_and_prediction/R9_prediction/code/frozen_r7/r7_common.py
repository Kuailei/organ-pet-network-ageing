"""R7 metric benchmark and fat-like tissue analysis (Figure 3): locked configuration and shared helpers.
All upstream folders are READ ONLY. Every output goes to R7_metric_benchmark/runs/<config_hash>[_pilot]/."""
import os
import sys
import json
import hashlib
import subprocess
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
for _v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_v] = '1'
os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np   # noqa: E402
import pandas as pd  # noqa: E402

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
OUT = AGE / 'R7_metric_benchmark'
CODE = OUT / 'code'
DISC = AGE / 'age_pet_connectomes'
ROOT = AGE / 'age2_pet_connectomes'
CT = ROOT / 'PETCT_external_validation'
SRC = DISC / 'individual_connectome_results' / 'all_1cd32a1d4672'
S04 = DISC / 'organ_vulnerability_results' / 'organ_vulnerability_6d4b0dce22d3'
R1 = AGE / 'R1_test_retest' / 'runs' / 'ab939b59c2e0'
R3G = AGE / 'R3_global_scale_check' / 'runs' / '最终'          # config_hash abeda74d21e2 (folder renamed by the user)
R5_WORK = AGE / 'R5_obesity_direction'
SENS = AGE / 'sensitivity_extreme_scans' / 'runs' / '33be5720fd2d'
EXCL = AGE / 'sensitivity_extreme_scans' / 'exclusion_lists'
PY = '/home/hanfei/miniconda3/envs/pet_seg/bin/python'
RSCRIPT = '/home/hanfei/miniconda3/envs/R452/bin/Rscript'

sys.path.insert(0, str(DISC))
import organ_vulnerability as ov    # noqa: E402  frozen distribution / energy / mean_reference_energy
import coaging                      # noqa: E402  frozen residual_inference
import organ_aging_common as oac    # noqa: E402

NAMES = ['brain', 'spleen', 'kidney', 'liver', 'stomach', 'pancreas', 'adrenal_glands', 'lung', 'thyroid_gland',
         'intestine', 'heart', 'subcutaneous_fat', 'torso_fat', 'skeletal_muscle', 'vertebrae']
FAT = ['subcutaneous_fat', 'torso_fat']
NONFAT = [n for n in NAMES if n not in FAT]
IU = np.triu_indices(15, 1)
EDGE_ID = [f'{NAMES[i]}__{NAMES[j]}' for i, j in zip(*IU)]
KEYS = {'PETMRI': ('__suv', '__weight'), 'PETCT': ('__x', '__w'), 'R1': ('__x', '__w')}
PILOT = os.environ.get('R7_PILOT', '0') == '1'
WORKERS = min(12, int(os.environ.get('R7_WORKERS', '12')))

METRICS = {   # code: (label, family, definition)
    'M0': ('ED (original)', 'dist', 'W = exp(-ED), frozen energy()'),
    'M1': ('ED (linear)', 'dist', 's = -ED'),
    'M2': ('ED (log SUV)', 'dist', 's = -ED(log max(SUV, 0.01))'),
    'M3': ('Mean difference', 'loc', 's = -|weighted mean difference|'),
    'M4': ('Median difference', 'loc', 's = -|weighted median difference|'),
    'M5': ('ED (shape only)', 'shape', 's = -ED after subtracting each organ\'s weighted median'),
    'M6': ('Wasserstein-1', 'dist', 's = -integral |F_A - F_B|'),
    'M7': ('Kolmogorov-Smirnov', 'dist', 's = -max |F_A - F_B|'),
    'M8': ('Jensen-Shannon', 'dist', 's = -JS divergence (log2), weighted histogram, bins 0.1 SUV from 0'),
    'M9': ('|ΔEntropy|', 'rad', 's = -|H_A - H_B| (Shannon, log2, bins 0.1 SUV)'),
    'M10': ('|ΔVariance|', 'rad', 's = -|weighted variance difference|'),
    'M11': ('First-order feature network (MSN-like)', 'rad', 'Pearson r of 8 z-scored first-order features'),
}
METRIC_CODES = list(METRICS)
EXTRA_METRICS = {'M8s': 'Jensen-Shannon, bins 0.25 SUV (sensitivity, point estimates only)'}

CONFIG = dict(
    analysis='R7 metric benchmark + fat-like tissue analysis (Figure 3), prompt version 2 (2026-11-16)', config_version=1, pilot=PILOT,
    pilot_design='30 PET/MRI (age span covering 41-68), 30 PET/CT, 10 retest; reduced permutations/bootstrap' if PILOT else None,
    samples=dict(PETMRI='E7 = 870 minus 7 extreme scans (863; reference 130 unchanged)', PETCT='all 220', R1='QUADRA_HC 48 x 2',
                 EX='supplementary: EX list (PET/MRI 23 incl. E7, PET/CT 4); only C3 and section 6 (2, 4)',
                 exclusion_E7=str(EXCL / 'E7.csv'), exclusion_EX=str(EXCL / 'EX.csv')),
    sources=dict(SRC=str(SRC), CT=str(CT), R1=str(R1), R3G=str(R3G), SENS=str(SENS), R5_code='R5_WORK/code copied (fit_R5_edges.R = '
                 'sensitivity_extreme_scans copy: endpoints asserted 41/68, R2 path absolute)'),
    representation='K=4000 compressed caches, voxel-count weights; PET/MRI keys <roi>__suv/__weight, PET/CT and R1 keys <roi>__x/__w',
    metrics={k: dict(label=v[0], family=v[1], definition=v[2]) for k, v in METRICS.items()},
    extra_metrics=EXTRA_METRICS,
    metric_details=dict(quantile='weighted quantile = x[k], k = first index with normalised cumulative weight >= q (R1 wmedian rule)',
                        log_floor=0.01, hist_bin=0.1, hist_bin_sensitivity=0.25, hist_origin=0.0,
                        hist_rule='bins [0, w), [w, 2w), ...; SUV < 0 counted in the first bin; common bins per pair',
                        variance='weighted population variance', skew_kurt='weighted moment skewness and excess kurtosis',
                        M11='features: weighted mean, SD, skewness, kurtosis, entropy (0.1 bins), P10, P50, P90; each feature z-scored over the '
                            '15 organs of the person; edge = Pearson r of the two 8-vectors',
                        textures='2D texture features (GLCM etc.) need the voxel grid; not computable from the compressed representation'),
    age_model=dict(PETMRI="y ~ s(age, bs='cr', k=6) + male + BMI (R2 backend copy, fixed 41/68; R5 refit with BMI5)",
                   PETCT="y ~ s(age, bs='cr', k=6) + male + BMI5 + factor(scanner) (R5 frozen code)",
                   endpoints=[41.0, 68.0], sigma='SD (ddof=1) of each edge in PET/MRI E7, used for both cohorts (R5 frozen definition)',
                   similarity_direction='M0 = W; M1-M10 s = -d; M11 r', A='a / ||a||, computed by R5 frozen fit_R5_edges.R (stage axis/edges)',
                   R5_stages=['axis', 'edges', 'qap', 'boot_main', 'boot_summary'],
                   R5_bootstrap='frozen config: B_main 2000, seed 20261109, strata sex (PET/MRI), sex x scanner (PET/CT); same subject draws for '
                                'every metric (identical inputs and seeds) -> paired comparisons'),
    criteria=dict(
        C1='R1: ICC(2,1) of 105 edges (similarity scale); median, IQR; Wilcoxon signed-rank of per-edge ICC vs M0; subject bootstrap '
           '(B=2000, seed 20261111, R1 boot_indices) of median ICC and of the paired median difference',
        C2='PET/MRI: number of edges with BH q < 0.05 for the overall age smooth (descriptive only)',
        C3='Spearman rho of 105 a_MRI vs a_CT (both / discovery sigma); 95% CI from the first 1000 R5 bootstrap replicates valid for '
           'every metric (fixed sigma); QAP 4999 synchronous organ-label permutations, two-sided |rho| (one-sided also reported), seed 20260917; '
           'same-direction fraction (all 105 edges and PET/MRI q<0.05 edges); cosine of the two age directions; rho difference vs M0 '
           'with paired bootstrap CI',
        C4='cosine(A_metric, A_M0) per cohort (PET/CT: A = a_CT / ||a_CT||)',
        C5='F = {skeletal_muscle, pancreas, vertebrae, liver}; score = mean a over 6 F-internal edges - mean a over 4 spleen-F edges; '
           '4999 organ-label permutations, one-sided (score > 0), seed 20261116; test only in PET/CT, descriptive in PET/MRI',
        C6='R5 frozen BMI projection c and cosine with the metric\'s own A; fixed-axis subject bootstrap 95% CI (R5 summarize)',
        C7='per edge Spearman r(metric value, log m_median) across subjects (R3G m_median), median |r| over 105 edges, per cohort'),
    decomposition=dict(
        between_within='-ED = -2C + W_A + W_B; GAM on ED (REML) gives sp; C, W_A, W_B refitted with that sp fixed (linear smoother) so '
                       'contrasts add exactly; all / sigma_ED (PET/MRI SD of ED); similarity direction (convergence positive); '
                       'between share = (-2 dC) / d(-ED); within share = (dW_A + dW_B) / d(-ED)',
        location_shape='shape share per edge = contrast(M5) / contrast(M1) (both distance scale, own REML fits, sigma cancels); '
                       'summary = median over edges with PET/MRI E7 q_age < 0.05 for M0; CI from paired R5 bootstrap replicates',
        top_edges='5 strongest convergent and 5 strongest divergent edges by E7 Figure 1 delta_std (q<0.05)'),
    bands=dict(
        identity='ED = 2 * integral (F_A - F_B)^2 dt split at person-specific cut points (exact step-function integration)',
        main=dict(tau_fat='P90 of subcutaneous_fat', tau_high='P75 of the voxel-weighted union of the 15 organs'),
        sensitivity=dict(fatP75='tau_fat = P75 subcutaneous', fatP95='tau_fat = P95 subcutaneous', visceralP90='tau_fat = P90 torso_fat',
                         highP90='tau_high = P90 union', fixed='low < 0.6 SUV, high >= 2.0 SUV (sensitive to global uptake scale)'),
        empty_mid='if tau_fat >= tau_high the mid band is empty for that person (counted and reported)',
        age='ED GAM (REML) -> sp; band components refitted with sp fixed; contrasts additive; / sigma_ED; reported as -delta',
        low_share='low / total, only for edges with |total| >= 0.1 SD; group summary = median over edges',
        comparison='Figure 1 convergent vs divergent significant edges (E7 PET/MRI q<0.05): median low share difference; '
                   'bootstrap CI (B=1000, R5 seeds/strata); test in PET/CT, descriptive in PET/MRI',
        key_edges=['pancreas__skeletal_muscle', 'skeletal_muscle__vertebrae', 'pancreas__subcutaneous_fat', 'pancreas__torso_fat',
                   'spleen__pancreas', 'spleen__vertebrae']),
    fat_fraction=dict(
        definition='weighted fraction of an organ\'s representative points with SUV < tau_fat (main: own subcutaneous P90); 13 non-fat organs',
        sensitivity=['tau_fat P75', 'tau_fat P95', 'fixed 0.6 SUV', 'logit(frac) with frac clipped to [0.001, 0.999]'],
        model="frac ~ s(age, bs='cr', k=6) + male + BMI5 (+ factor(scanner) PET/CT), REML; contrast f(68) - f(41), raw and / organ SD",
        grid='ages 45-88 step 0.5, restricted to the observed age range of each cohort',
        top_row=['pancreas', 'adrenal_glands', 'vertebrae'], bottom_row=['skeletal_muscle', 'liver', 'spleen'],
        tests='PET/CT only: one-sided contrast > 0 for top row (normal approx. of the GAM contrast, unconditional covariance; BH over 3); '
              'mean(top row) - spleen > 0 by bootstrap CI (B=1000); PET/MRI descriptive',
        mediation='key 6 edges: M0 W GAM + fat fraction of the non-fat organ(s) of the edge as linear covariates; proportion explained = '
                  '1 - a_adjusted / a_total, bootstrap CI (B=1000); statistical, not causal'),
    nodes=dict(N0='frozen mean_reference_energy organ score', N1='within E|X-X\'| (frozen distribution())', N2='weighted mean SUV',
               N3='entropy (0.1 bins)', N4='weighted variance',
               age='full analysis sample, same GAM as edges, contrast 41/68 / organ SD, BH over 15 organs per measure',
               residual='non-reference cohort organ GAM (PET/CT + scanner) residuals; coaging-style Spearman inference (4999 permutations, '
                        '1000 bootstrap, seeds PET/MRI 20260917, PET/CT 20260920); cross-platform Spearman + QAP (4999, seed 20260917)'),
    n_perm=199 if PILOT else 4999, n_boot_custom=30 if PILOT else 1000, n_boot_C3=20 if PILOT else 1000, n_boot_C1=200 if PILOT else 2000,
    r5_bootstrap_B=40 if PILOT else 2000,
    seeds=dict(qap=20260917, mechanism=20261116, r5=20261109, retest=20261111, coaging=dict(PETMRI=20260917, PETCT=20260920)),
    tolerances=dict(W_abs=1e-10, delta_abs=1e-8, A_cosine=1 - 1e-10, cdf_rel=1e-10, band_rel=1e-10, band_contrast_abs=1e-8),
    decision_rules=dict(
        invariance='>= 3 of M2, M6, M7, M8 with cosine(A, A_M0) >= 0.7 in both cohorts AND C3 QAP P < 0.05 -> finding does not depend on ED',
        critique='only M0 (or M0/M1) meet C3 (QAP P < 0.05), none of M2-M8 -> supervisor critique holds',
        shape='M5 C3 QAP P < 0.05 OR shape-share bootstrap CI excludes 0 -> distributions carry reproducible information beyond the mean',
        ed_vs_mean='M0 - M3 C3 rho difference CI excludes 0 (M0 higher) -> ED better than SUVmean',
        ed_eq_mean='M3 - M0 differences in C1, C3, C5, C6 all include 0 -> comparable; "mainly location-driven"',
        radiomics_weak='M9-M11 C2 significant but C3 or C5 clearly weaker (rho diff CI excludes 0 or C5 P >= 0.05 while M0 < 0.05)',
        radiomics_equal='M9-M11 comparable to M0 in C3 and C5',
        within='convergence mainly from within-organ term (median within share > 0.5 over top-5 convergent edges) -> weaken identity-loss reading',
        bands='PET/CT low-band share convergent > divergent with CI excluding 0 -> convergence from low-uptake tissue',
        fat='PET/CT top-row organs fat fraction increases (BH q < 0.05, all three) and mean(top) - spleen CI > 0 -> organ-specific shift toward fat',
        better='claimed only when the 95% CI of the difference excludes 0; otherwise "comparable"',
        primary='M0 vs M3 and M0 vs M6/M7/M8; other comparisons supportive'),
    resources=dict(max_cpus=12, threads_per_process=1),
)


def config_hash():
    return hashlib.sha256(json.dumps(CONFIG, sort_keys=True, default=str, ensure_ascii=False).encode()).hexdigest()[:12]


RUN = OUT / 'runs' / (config_hash() + ('_pilot' if PILOT else ''))
DIRS = ['00_QC', '01_reproduce', '02_metrics', '03_age_effects', '04_retest', '05_replication', '06_mechanism', '07_bmi', '08_scale',
        '09_decomposition', '10_bands', '11_fat_fraction', '12_nodes', '13_figures', '14_source_data', '15_report', 'logs']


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
    Path(path).write_text(json.dumps(_clean(obj), ensure_ascii=False, indent=2, default=str, allow_nan=False))


def rjs(path):
    return json.loads(Path(path).read_text())


def run_r(script, *args, log=None, env=None):
    p = subprocess.run([RSCRIPT, str(script), *map(str, args)], text=True, capture_output=True, env={**os.environ, **(env or {})})
    if log:
        Path(log).write_text(p.stdout + '\n' + p.stderr)
    if p.returncode:
        raise RuntimeError(f'{script} failed: ' + p.stderr[-3000:])
    return p


# ------------------------------------------------------------------------------------------------ cohorts
def e7():
    return set(pd.read_csv(EXCL / 'E7.csv', dtype={'PID': str}).PID)


def ex(co):
    t = pd.read_csv(EXCL / 'EX.csv', dtype={'PID': str})
    return set(t.PID[t.cohort == co])


def subjects(co):
    """Analysis tables in R5 E7 row order (PET/MRI 863, PET/CT 220) or R1 (48). Pilot: subsets (written by s00)."""
    f = RUN / '00_QC' / f'subjects_{co}.csv'
    return pd.read_csv(f, dtype={'PID': str, 'clinical_pid': str})


def cache_path(co, pid, ses=None):
    if co == 'PETMRI':
        return SRC / 'subjects' / pid / 'compressed_K4000.npz'
    if co == 'PETCT':
        return CT / 'subjects' / pid / 'compressed_K4000.npz'
    return R1 / '02_compression' / pid / ses / 'compressed_K4000.npz'


# ------------------------------------------------------------------------------------------------ stats helpers
def spearman(x, y):
    from scipy import stats
    return float(stats.spearmanr(x, y).statistic)


def vec2mat(v, k=15):
    M = np.zeros((k, k)); iu = np.triu_indices(k, 1); M[iu] = v; M += M.T
    return M


def qap(x, y, B, seed):
    """Spearman over pair values; synchronous organ-label permutation of y. Returns rho, two-sided P, one-sided P."""
    from scipy import stats
    x = np.asarray(x, float); y = np.asarray(y, float)
    k = int(round((1 + np.sqrt(1 + 8 * len(y))) / 2)); iu = np.triu_indices(k, 1)
    M = vec2mat(y, k)
    rng = np.random.default_rng(seed)
    rho = stats.spearmanr(x, y).statistic
    null = np.array([stats.spearmanr(x, M[np.ix_(q, q)][iu]).statistic for q in (rng.permutation(k) for _ in range(B))])
    return float(rho), float((1 + np.sum(np.abs(null) >= abs(rho) - 1e-14)) / (B + 1)), float((1 + np.sum(null >= rho - 1e-14)) / (B + 1))


def cos(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return (float(np.quantile(x, .025)), float(np.quantile(x, .975))) if len(x) else (np.nan, np.nan)


def bh(p):
    return oac.bh(np.asarray(p, float))


def done(stage):
    return (RUN / 'logs' / f'{stage}.done').exists()


def mark(stage, info=None):
    js(dict(stage=stage, info=info or {}), RUN / 'logs' / f'{stage}.done')
