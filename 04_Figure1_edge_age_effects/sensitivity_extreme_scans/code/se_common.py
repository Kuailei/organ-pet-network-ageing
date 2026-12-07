"""Re-run of Figure 1 (R2), R5, Figure 2 (R3) and R4 without extreme scans: locked configuration and shared helpers.
All upstream folders are READ ONLY. Every output goes to sensitivity_extreme_scans/runs/<config_hash>[_pilot]/
(plus sensitivity_extreme_scans/exclusion_lists/)."""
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
OUT = AGE / 'sensitivity_extreme_scans'
CODE = OUT / 'code'
DISC = AGE / 'age_pet_connectomes'
ROOT = AGE / 'age2_pet_connectomes'
CT = ROOT / 'PETCT_external_validation'
SRC = DISC / 'individual_connectome_results' / 'all_1cd32a1d4672'          # all_connectomes.npz, selected_subjects.csv, subjects/
R2 = DISC / 'age_effect_results_gam' / 'age_effects_gam_4e059e9499d4'
S04 = DISC / 'organ_vulnerability_results' / 'organ_vulnerability_6d4b0dce22d3'
S05 = DISC / 'coaging_results' / 'coaging_38fff343b896'
S05_HASHED = DISC / 'coaging_results' / 'coaging_246be65e8a64'
R5_WORK = AGE / 'R5_obesity_direction'
R5_RUN = R5_WORK / 'runs' / '5cd2063a451c'
R3G = AGE / 'R3_global_scale_check' / 'runs' / '最终'                      # config_hash abeda74d21e2
R3B = AGE / 'R3_global_scale_check' / 'R3b_common_factor' / 'runs' / '极端值'   # config_hash 56ece7a87e61
R3B_CODE = AGE / 'R3_global_scale_check' / 'R3b_common_factor' / 'code'
GTEX = Path('/mnt/HDD_1/HDD2_users/hanfei/GTEx_v8')
PY = '/home/hanfei/miniconda3/envs/pet_seg/bin/python'
RSCRIPT = '/home/hanfei/miniconda3/envs/R452/bin/Rscript'
os.environ.setdefault('GAM_RSCRIPT', RSCRIPT)

sys.path.insert(0, str(DISC))
import coaging                      # noqa: E402
import organ_aging_common as oac    # noqa: E402

NAMES = ['brain', 'spleen', 'kidney', 'liver', 'stomach', 'pancreas', 'adrenal_glands', 'lung', 'thyroid_gland',
         'intestine', 'heart', 'subcutaneous_fat', 'torso_fat', 'skeletal_muscle', 'vertebrae']
IU = np.triu_indices(15, 1)
EDGE_ID = [f'{NAMES[i]}__{NAMES[j]}' for i, j in zip(*IU)]
SEEDS = {'PETMRI': 20260917, 'PETCT': 20260920}
PILOT = os.environ.get('SE_PILOT', '0') == '1'
WORKERS = min(12, int(os.environ.get('SE_WORKERS', '12')))

E7 = {
    'SCAN_01': 'SUV 定量失败（MIP 几乎无摄取，m 第 0 百分位）',
    'SCAN_02': 'SUV 定量失败（MIP 几乎无摄取，m 第 0 百分位）',
    'SCAN_03': 'SUV 定量失败（MIP 几乎无摄取，m 第 0 百分位）',
    'SCAN_04': 'SUV 被高估（m 第 100 百分位、剂量/kg 第 0 百分位，疑剂量录入错误）',
    'SCAN_05': '非禁食或胰岛素摄取模式（肌肉高、脑低），PET 序列与剂量信息缺失',
    'SCAN_06': '注射前血糖 12.3 mmol/L（> 11.1），脾弥漫高摄取',
    'SCAN_07': '双肺多发 FDG 高摄取病变',
}

CONFIG = dict(
    analysis='Re-run without extreme scans (Figure 1 / R5 / Figure 2 / R4)', config_version=1, pilot=PILOT,
    pilot_design=('PET/MRI: random 200 of 870 (all 7 E7 kept in the draw); PET/CT: all 220; 99 permutations, 100 bootstrap, '
                  'R5 bootstrap R5_DEBUG_B=20; QAP 199') if PILOT else None,
    E7=E7,
    EX_rules=dict(C1='m < cohort P0.5 or > P99.5', C2='(dose/kg < P1 and m > P99) or (dose/kg > P99 and m < P1)',
                  C3='pre-injection glucose > 11.1 mmol/L', C4='no FDG PET series found, or injected dose / injection time missing',
                  C5='uptake < 40 or > 120 min (reported only, not in EX)',
                  C6=('PET/MRI 2023-07-01..2023-09-30 window: batch problem if any ISO week in the window has median m outside '
                      'P5..P95 of the m distribution outside the window; if so, scans in the window with m outside '
                      'median +/- 3*1.4826*MAD of the outside distribution are flagged'),
                  EX='E7 union C1, C2, C3, C4, C6 (each cohort); C5 reported only'),
    sources=dict(R2=str(R2), S04=str(S04), S05=str(S05), R5_run=str(R5_RUN), R3G=str(R3G), R3B=str(R3B), CT=str(CT), GTEx=str(GTEX)),
    fig1=dict(model="W ~ s(age,bs='cr',k=6) + male + BMI_centered (age_effects_gam_backend.R; Gaussian REML)",
              endpoints_primary=[41.0, 68.0], endpoints_sensitivity='sample P10/P90 of the re-run sample',
              crossplatform_a_CT='original R5 Supp_S3_age_axis.csv a_CT', qap_n=199 if PILOT else 10000, qap_seed=20261116,
              qap_rule='one-sided, as make_figure1.py: P = (1 + #(null >= rho)) / (1 + B), synchronous organ-label permutation'),
    r5=dict(code='copy of R5_WORK/code with the axis endpoint assertion changed to fixed 41/68 (sample quantile no longer asserted)',
            debug_B=20 if PILOT else 0),
    fig2=dict(model="A ~ s(age,bs='cr',k=6) + male + BMI_centered, non-reference cohort (organ_aging_gam.R)",
              PETCT_scanner='organ GAM + factor(scanner) (uMI 550 vs Discovery MI; GE software versions merged), se_organ_gam.R',
              inference='coaging.residual_inference (Pearson); identical permutation/bootstrap stream on ranks (Spearman)',
              n_permutations=99 if PILOT else 4999, n_bootstrap=100 if PILOT else 1000, seeds=SEEDS,
              median_boot=dict(B=100 if PILOT else 1000, seed=20260917), qap=dict(n=99 if PILOT else 4999, seed=20260917),
              trajectory='organ GAM predictions on the full sample (incl. reference), as Stage 04'),
    tolerances=dict(delta_abs=1e-8, q_abs=1e-8, r_abs=1e-8, score_abs=0.0, pred_abs=1e-8),
    decision_rules=dict(fig1='Spearman(E7 delta, original delta) >= 0.95 AND top-4 |delta| edges unchanged AND |change in cross-platform rho| < 0.05',
                        r5='cosine(A_E7, A_original) >= 0.98 AND c and cosine 95% CIs exclude 0',
                        fig2='no criterion; report E7 strength and structure', r4='|change in rho| < 0.05 AND QAP P < 0.05',
                        note='all papers use E7 regardless; EX only as supplementary sensitivity; exclusion list not changed after results'),
    resources=dict(max_cpus=12),
)


def config_hash():
    return hashlib.sha256(json.dumps(CONFIG, sort_keys=True, default=str, ensure_ascii=False).encode()).hexdigest()[:12]


RUN = OUT / 'runs' / (config_hash() + ('_pilot' if PILOT else ''))
DIRS = ['00_reproduce', '01_screening', '02_fig1_edge_gam', '03_R5', '04_fig2_coaging', '05_R4', '06_figures', '07_source_data',
        '08_report', 'logs']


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
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(float(o)) else float(o)
    return o


def js(obj, path):
    Path(path).write_text(json.dumps(_clean(obj), ensure_ascii=False, indent=2, default=str, allow_nan=False))


def pilot_mri_pids():
    """Pilot: 200 random PET/MRI subjects (seed 1), always including E7; full PET/CT."""
    d = pd.read_csv(S04 / 'analysis_subjects.csv', dtype={'PID': str})
    rng = np.random.default_rng(1)
    rest = d.PID[~d.PID.isin(E7)].to_numpy()
    return set(rng.choice(rest, 193, replace=False)) | set(E7)


def exclusion(name):
    """PID sets per cohort for sample name 'orig', 'E7', 'EX'."""
    if name == 'orig':
        return {'PETMRI': set(), 'PETCT': set()}
    if name == 'E7':
        return {'PETMRI': set(E7), 'PETCT': set()}
    ex = pd.read_csv(RUN / '01_screening' / 'EX.csv', dtype={'PID': str})
    return {co: set(ex.PID[ex.cohort == co]) for co in ['PETMRI', 'PETCT']}


# ------------------------------------------------------------------------------------------------ correlations
def rank_cols(X):
    from scipy.stats import rankdata
    return np.column_stack([rankdata(X[:, j]) for j in range(X.shape[1])])


def infer(E, d, method, n_perm, n_boot, seed):
    """Pearson: frozen coaging.residual_inference. Spearman: same algorithm and RNG stream on ranks (re-ranked bootstrap)."""
    names = np.array(NAMES)
    if method == 'pearson':
        return coaging.residual_inference(E, d, names, n_perm, n_boot, seed)
    E = np.asarray(E, float); n, p = E.shape
    Rk = rank_cols(E); observed = coaging.correlation(Rk); iu = np.triu_indices(p, 1); valid = np.isfinite(observed[iu])
    Z = Rk - Rk.mean(0); Z /= np.sqrt((Z ** 2).sum(0))
    labels, blocks = coaging.permutation_blocks(d)
    if sum(len(b) for b in blocks if len(b) > 1) < max(20, n // 2):
        raise ValueError('Too few subjects exchangeable within permutation blocks')
    rng = np.random.default_rng(seed); exceed = np.zeros(len(iu[0]), int)
    for _ in range(n_perm):
        sh = Z.copy()
        for ix in blocks:
            if len(ix) > 1:
                for j in range(p):
                    sh[ix, j] = Z[rng.permutation(ix), j]
        exceed += valid & (np.abs((sh.T @ sh)[iu]) >= np.abs(observed[iu]) - 1e-14)
    pv = (1 + exceed) / (n_perm + 1)
    boot = np.array([coaging.correlation(rank_cols(E[rng.integers(0, n, n)]))[iu] for _ in range(n_boot)])
    lo, hi = np.nanquantile(boot, [.025, .975], axis=0)
    edges = pd.DataFrame(dict(roi_i=names[iu[0]], roi_j=names[iu[1]], n=n, r=observed[iu], p_permutation=pv, q_fdr=oac.bh(pv),
                              ci_low=lo, ci_high=hi, r_spearman=observed[iu], status=np.where(valid, 'ok', 'constant_or_unavailable_organ')))
    edges['significant'] = edges.q_fdr.lt(.05) & edges.status.eq('ok')
    return edges, observed, pd.DataFrame(dict(PID=d.PID, block=labels))


def corr_m(E, method):
    return coaging.correlation(rank_cols(E) if method == 'spearman' else E)


def median_boot(E, method, B, seed):
    rng = np.random.default_rng(seed)
    return np.array([np.nanmedian(corr_m(E[rng.integers(0, len(E), len(E))], method)[IU]) for _ in range(B)])


def pca(E):
    Z = (E - E.mean(0)) / E.std(0, ddof=1)
    val, vec = np.linalg.eigh(np.corrcoef(Z, rowvar=False))
    o = np.argsort(val)[::-1]; val, vec = val[o], vec[:, o]
    v1 = vec[:, 0] * (1 if vec[:, 0].mean() >= 0 else -1)
    return Z, v1, val, Z @ v1


def qap(x, y, B, seed, one_sided=False):
    """Spearman over 105 (or 45) pair values; synchronous organ-label permutation of y."""
    from scipy import stats
    x = np.asarray(x, float); y = np.asarray(y, float)
    k = int(round((1 + np.sqrt(1 + 8 * len(y))) / 2)); iu = np.triu_indices(k, 1)
    M = np.zeros((k, k)); M[iu] = y; M += M.T
    rng = np.random.default_rng(seed)
    rho = stats.spearmanr(x, y).statistic
    null = np.array([stats.spearmanr(x, M[np.ix_(q, q)][iu]).statistic for q in (rng.permutation(k) for _ in range(B))])
    p = (1 + np.sum(null >= rho)) / (B + 1) if one_sided else (1 + np.sum(np.abs(null) >= abs(rho) - 1e-14)) / (B + 1)
    return rho, p


def run_r(script, *args, log=None):
    p = subprocess.run([RSCRIPT, str(script), *map(str, args)], text=True, capture_output=True, env={**os.environ})
    if log:
        Path(log).write_text(p.stdout + '\n' + p.stderr)
    if p.returncode:
        raise RuntimeError(f'{script} failed: ' + p.stderr[-3000:])
    return p
