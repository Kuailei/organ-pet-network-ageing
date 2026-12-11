"""R3c: residual co-ageing after adjustment for blood-pool SUV (PET/MRI, E7 sample, n = 733 non-reference).

Reuses, read-only: E7 organ scores and subjects (sensitivity_extreme_scans run 33be5720fd2d, the main-text Fig. 2 input),
R10 blood-pool SUV, R3b technical covariates, R3b GAM script (b_gam.R) and R3b inference (b_common.infer = frozen
coaging.residual_inference; Spearman = same algorithm on ranks, same RNG stream).

Versions (organ score ~ s(age,k=6) + male + BMI_c + extra):
  B0          none                                   (must reproduce main text: 57 significant, 56 positive)
  B1          + log(aorta BP)                        primary blood-pool version
  B2          + s(log aorta BP, k=4)                 non-linear sensitivity
  B3          + log(vena cava BP)                    alternative blood-pool region
  B0c         none, covariate-complete subset        baseline for B4/B5
  B5          + T3 technical (logm + log dose/kg + s(uptake) + glucose + s(scan date))   = R3b T3 on E7
  B4          + log(aorta BP) + T3 technical
  B6          B1 residuals with PC1 removed           descriptive only (mechanically lowers correlations)
Outputs: R3_global_scale_check/R3c_blood_pool/results/
"""
import os
import sys
import json
import subprocess
import tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, '/mnt/HDD_1/HDD2_users/hanfei/age/R3_global_scale_check/R3b_common_factor/code')
import b_common as c  # noqa: E402  (sets BLAS threads = 1, imports frozen coaging)
import numpy as np    # noqa: E402
import pandas as pd   # noqa: E402
from scipy import stats  # noqa: E402

AGE = c.AGE
SAMPLE = os.environ.get('R3C_SAMPLE', 'E7')   # E7 (main text, n = 733) or EX (sensitivity, n = 720)
E7 = AGE / f'sensitivity_extreme_scans/runs/33be5720fd2d/04_fig2_coaging/PETMRI_{SAMPLE}'
BP = AGE / 'R10_blood_pool/results/blood_pool_PETMRI.csv'
TECH = AGE / 'R3_global_scale_check/R3b_common_factor/runs/极端值/02_tech_covariates/tech_covariates_PETMRI.csv'
OUT = AGE / 'R3_global_scale_check/R3c_blood_pool' / ('results' if SAMPLE == 'E7' else f'results_{SAMPLE}')
NAMES = c.NAMES
SEED = c.SEEDS['PETMRI']
N_PERM = int(os.environ.get('R3C_NPERM', 4999))
N_BOOT = int(os.environ.get('R3C_NBOOT', 1000))
TECHF = "logm + log_dose_kg + s(uptake_min, bs = 'cr', k = 4) + glucose + s(scan_date_days, bs = 'cr', k = 4)"
VERS = {
    'B0': ('none', 'all'),
    'B1': ('log_bp_aorta', 'all'),
    'B2': ("s(log_bp_aorta, bs = 'cr', k = 4)", 'all'),
    'B3': ('log_bp_cava', 'all'),
    'B0c': ('none', 'complete'),
    'B5': (TECHF, 'complete'),
    'B4': ('log_bp_aorta + ' + TECHF, 'complete'),
}
COVS = ['log_bp_aorta', 'log_bp_cava', 'logm', 'log_dose_kg', 'uptake_min', 'glucose', 'scan_date_days']


def load():
    s = pd.read_csv(E7 / 'analysis_subjects.csv', dtype={'PID': str})
    assert len(s) == {'E7': 733, 'EX': 720}[SAMPLE] and not s.is_ref.any()
    bp = pd.read_csv(BP, dtype={'PID': str})
    t = pd.read_csv(TECH, dtype={'PID': str})[['PID', 'logm', 'log_dose_kg', 'uptake_min', 'glucose', 'scan_date_days']]
    d = s.merge(bp[['PID', 'aorta_median', 'vena_cava_median']], on='PID', how='left').merge(t, on='PID', how='left')
    assert len(d) == len(s) and d.aorta_median.notna().all() and d.vena_cava_median.notna().all()
    d['log_bp_aorta'] = np.log(d.aorta_median)
    d['log_bp_cava'] = np.log(d.vena_cava_median)
    sc = pd.read_csv(E7 / 'organ_scores.csv', dtype={'PID': str}).set_index('PID').loc[d.PID, NAMES]
    return d, sc


def fit(v, d, sc):
    extra, samp = VERS[v]
    dd = d if samp == 'all' else d[d[COVS].notna().all(1)]
    dd = dd.reset_index(drop=True)
    out = OUT / v / 'gam'
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        dd[['PID', 'age', 'gender', 'BMI'] + COVS].to_csv(td / 's.csv', index=False)
        sc.loc[dd.PID].reset_index(drop=True).to_csv(td / 'y.csv', index=False)
        p = subprocess.run([c.RSCRIPT, str(c.CODE / 'b_gam.R'), str(td / 's.csv'), str(td / 'y.csv'), str(out), extra, '6'],
                           text=True, capture_output=True)
        (out / 'R_fit.log').write_text(p.stdout + '\n' + p.stderr)
        if p.returncode:
            raise RuntimeError(v + ': ' + p.stderr[-2000:])
    dd.to_csv(out / 'analysis_subjects.csv', index=False)
    return v


def residuals(v):
    base = 'B1' if v == 'B6' else v
    s = pd.read_csv(OUT / base / 'gam' / 'analysis_subjects.csv', dtype={'PID': str})
    E = c.read_rows(OUT / base / 'gam' / 'organ_gam_residuals.csv', s.PID)
    if v == 'B6':
        Z, v1, val, scr = c.pca(E)
        E = Z - np.outer(scr, v1)
    return s, E


def infer(v, m):
    s, E = residuals(v)
    edges, R, _ = c.infer(E, s, m, N_PERM, N_BOOT, SEED)
    out = OUT / v / m
    out.mkdir(parents=True, exist_ok=True)
    edges.to_csv(out / 'coaging_edges.csv', index=False)
    pd.DataFrame(R, index=NAMES, columns=NAMES).to_csv(out / 'residual_correlation.csv', index_label='roi')
    pd.DataFrame(dict(median_r=c.median_boot(E, m, N_BOOT, 20260917))).to_csv(out / 'median_r_bootstrap.csv', index=False)
    return v, m


def metrics():
    rows = []
    e = {(v, m): pd.read_csv(OUT / v / m / 'coaging_edges.csv') for v in list(VERS) + ['B6'] for m in c.METHODS}
    for (v, m), ed in e.items():
        base = 'B0c' if v in ('B4', 'B5', 'B0c') else 'B0'
        r, r0 = ed.r.to_numpy(), e[base, m].r.to_numpy()
        mb = pd.read_csv(OUT / v / m / 'median_r_bootstrap.csv').median_r
        rho, p = c.qap(r, r0, 4999, 20260917) if v != base else (1.0, np.nan)
        _, E = residuals(v)
        _, _, val, _ = c.pca(E)
        part = {n: ed[(ed.roi_i == n) | (ed.roi_j == n)].r.mean() for n in NAMES}
        rows.append(dict(version=v, extra=VERS.get(v, ('B1 minus PC1',))[0], method=m, baseline=base, n=int(ed.n.iloc[0]),
                         median_r=np.median(r), median_r_lo=np.quantile(mb, .025), median_r_hi=np.quantile(mb, .975),
                         n_positive=int((r > 0).sum()), n_q05=int(ed.significant.sum()),
                         n_q05_pos=int((ed.significant & (ed.r > 0)).sum()), n_q05_neg=int((ed.significant & (ed.r < 0)).sum()),
                         retention=np.median(r) / np.median(r0), structure_rho=rho, structure_qap_p=p,
                         pc1_var=val[0] / val.sum(), top3=';'.join(pd.Series(part).sort_values(ascending=False).index[:3])))
    met = pd.DataFrame(rows).sort_values(['method', 'version'])
    met.to_csv(OUT / 'version_metrics.csv', index=False)
    return met


def bp_links(d):
    """How much of each organ's base residual, and of the base PC1, is tied to blood pool (descriptive Spearman)."""
    s, E = residuals('B0')
    dd = d.set_index('PID').loc[s.PID]
    Z, v1, val, scr = c.pca(E)
    rows = [dict(target='PC1 (B0)', **dict(zip(['rho', 'p'], stats.spearmanr(scr, dd.log_bp_aorta))))]
    for j, n in enumerate(NAMES):
        rows.append(dict(target=n, **dict(zip(['rho', 'p'], stats.spearmanr(E[:, j], dd.log_bp_aorta)))))
    t = pd.DataFrame(rows)
    t['q'] = c.oac.bh(t.p.to_numpy())
    t.to_csv(OUT / 'base_residual_vs_bloodpool.csv', index=False)
    # blood pool term per organ (B1)
    terms = pd.read_csv(OUT / 'B1' / 'gam' / 'organ_gam_terms.csv')
    terms[terms.term == 'log_bp_aorta'].to_csv(OUT / 'B1_bloodpool_terms.csv', index=False)
    ss = pd.concat([pd.read_csv(OUT / v / 'gam' / 'organ_gam_statistics.csv').assign(version=v) for v in VERS])
    ss.to_csv(OUT / 'gam_statistics_all_versions.csv', index=False)
    return t


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d, sc = load()
    with ProcessPoolExecutor(max_workers=7) as ex:
        for v in ex.map(fit, list(VERS), [d] * len(VERS), [sc] * len(VERS)):
            print('GAM', v, flush=True)
    jobs = [(v, m) for v in list(VERS) + ['B6'] for m in c.METHODS]
    with ProcessPoolExecutor(max_workers=12) as ex:
        for r in ex.map(infer, *zip(*jobs)):
            print('inference', r, flush=True)
    met = metrics()
    t = bp_links(d)
    json.dump(dict(n_perm=N_PERM, n_boot=N_BOOT, seed=SEED, versions={k: v[0] for k, v in VERS.items()},
                   inputs=dict(E7=str(E7), BP=str(BP), TECH=str(TECH))), open(OUT / 'config.json', 'w'), indent=1)
    pd.set_option('display.width', 250)
    print(met[['version', 'method', 'n', 'median_r', 'n_positive', 'n_q05', 'n_q05_pos', 'n_q05_neg', 'retention',
               'structure_rho', 'structure_qap_p', 'pc1_var', 'top3']].round(3).to_string(index=False))
    print(t.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
