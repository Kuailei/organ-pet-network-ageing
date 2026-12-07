"""Stage 01: input integrity + baseline reproduction (must pass before anything else).
- R3G output hashes (complete.json) for every file used here
- 105 Pearson r recomputed from R3G V0 residuals == R3G 05_coaging V0 and Stage 05 / PET/CT originals
- R GAM wrapper (b_gam.R, no extra terms) reproduces R3G V0 residuals
- Pearson inference wrapper reproduces R3G V0 coaging_edges (p, CI, q) exactly; Spearman baseline produced
"""
import sys
import subprocess
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from b_common import *  # noqa


def fit_gam(d, A, extra, out, k=6):
    """Calls b_gam.R; returns residual matrix (rows = d.PID order) and statistics table."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        d.to_csv(td / 'subjects.csv', index=False)
        pd.DataFrame(A, columns=NAMES).to_csv(td / 'outcomes.csv', index=False)
        p = subprocess.run([RSCRIPT, str(CODE / 'b_gam.R'), str(td / 'subjects.csv'), str(td / 'outcomes.csv'), str(out), extra, str(k)],
                           text=True, capture_output=True)
        (out / 'R_fit.log').write_text(p.stdout + '\n' + p.stderr)
        if p.returncode:
            raise RuntimeError('b_gam.R failed: ' + p.stderr[-3000:])
    E = read_rows(out / 'organ_gam_residuals.csv', d.PID)
    return E, pd.read_csv(out / 'organ_gam_statistics.csv')


def main():
    ensure_dirs()
    out = RUN / '01_reproduce'
    chk = {}
    comp = json.loads((R3G / 'complete.json').read_text())
    chk['r3g_config_hash'] = comp['config_hash'] == R3G_HASH and comp['status'] == 'complete'
    used = [f'02_global_level/global_level_{c}.csv' for c in COHORTS] + [f'03_organ_scores/organ_scores_{c}_V0.csv' for c in COHORTS] + \
           [f'04_gam_residuals/{c}/V0/nonref/organ_gam_residuals.csv' for c in COHORTS] + \
           [f'04_gam_residuals/{c}/V0/all/organ_gam_predictions.csv' for c in COHORTS] + \
           [f'05_coaging/{c}/V0/{f}' for c in COHORTS for f in ['residual_correlation.csv', 'coaging_edges.csv']]
    bad = [f for f in used if comp['output_sha256'].get(f) != sha(R3G / f)]
    chk['r3g_used_outputs_unchanged'] = not bad
    chk['r3g_changed_files'] = bad
    chk['stage05_named_identical'] = all(sha(S05 / f) == sha(S05_NAMED / f) for f in ['residual_correlation.csv', 'coaging_edges.csv', 'organ_gam_residuals.csv'])
    tol = CONFIG['tolerances']
    rows = []
    for co in COHORTS:
        d = cohort(co)
        E = v0_residuals(co, d.PID)
        R = coaging.correlation(E)
        R_r3g = pd.read_csv(R3G / '05_coaging' / co / 'V0' / 'residual_correlation.csv', index_col=0).loc[NAMES, NAMES].to_numpy()
        if co == 'PETMRI':
            R_orig = pd.read_csv(S05 / 'residual_correlation.csv', index_col=0).loc[NAMES, NAMES].to_numpy()
        else:
            ed = pd.read_csv(CT / '05_coaging' / 'validation_coaging_edges.csv')
            R_orig = np.eye(15); ix = {n: i for i, n in enumerate(NAMES)}
            for r in ed.itertuples():
                R_orig[ix[r.roi_i], ix[r.roi_j]] = R_orig[ix[r.roi_j], ix[r.roi_i]] = r.r
        row = dict(cohort=co, n=len(d), tolerance=tol['r_abs'])
        if not PILOT:
            row.update(max_abs_diff_vs_R3G=float(np.abs(R[IU] - R_r3g[IU]).max()), max_abs_diff_vs_original=float(np.abs(R[IU] - R_orig[IU]).max()))
            row['passed_r'] = row['max_abs_diff_vs_R3G'] <= tol['r_abs'] and row['max_abs_diff_vs_original'] <= tol['r_abs']
        # R GAM wrapper vs R3G V0 residuals
        A = organ_scores(co, d.PID)
        dd = d[['PID', 'age', 'gender', 'BMI']].copy()
        E2, _ = fit_gam(dd, A, 'none', out / f'gam_check_{co}')
        row['max_abs_diff_gam_wrapper_residuals'] = float(np.abs(E2 - E).max()) if not PILOT else np.nan
        row['passed_gam_wrapper'] = PILOT or row['max_abs_diff_gam_wrapper_residuals'] <= tol['residual_abs']
        # inference wrapper
        n_p, n_b = CONFIG['inference']['n_permutations'], CONFIG['inference']['n_bootstrap']
        for m in METHODS:
            edges, Rm, blocks = infer(E, d, m, n_p, n_b, SEEDS[co])
            edges.to_csv(out / f'V0_baseline_{co}_{m}.csv', index=False)
            row[f'median_{m}'] = float(np.median(edges.r))
            row[f'n_positive_{m}'] = int((edges.r > 0).sum())
            row[f'n_q05_{m}'] = int(edges.significant.sum())
            if m == 'pearson' and not PILOT:
                ref = pd.read_csv(R3G / '05_coaging' / co / 'V0' / 'coaging_edges.csv')
                for c_ in ['r', 'p_permutation', 'q_fdr', 'ci_low', 'ci_high', 'r_spearman']:
                    row[f'max_abs_diff_inference_{c_}'] = float((edges[c_] - ref[c_]).abs().max())
                row['passed_inference'] = all(row[f'max_abs_diff_inference_{c_}'] <= 1e-10 for c_ in ['r', 'p_permutation', 'q_fdr', 'ci_low', 'ci_high'])
            if m == 'spearman':
                row['spearman_point_matches_frozen_r_spearman'] = float(np.abs(edges.r.to_numpy() - pd.read_csv(out / f'V0_baseline_{co}_pearson.csv').r_spearman.to_numpy()).max())
        rows.append(row)
        print(co, row, flush=True)
    rep = pd.DataFrame(rows)
    rep.to_csv(out / 'baseline_reproduction.csv', index=False)
    js(chk, out / 'integrity_checks.json')
    print(json.dumps(chk, indent=1), flush=True)
    if not PILOT:
        ok = chk['r3g_config_hash'] and chk['r3g_used_outputs_unchanged'] and rep.passed_r.all() and rep.passed_gam_wrapper.all() and rep.passed_inference.all()
        if not ok:
            raise SystemExit('BASELINE REPRODUCTION FAILED - downstream stages stopped')


if __name__ == '__main__':
    main()
