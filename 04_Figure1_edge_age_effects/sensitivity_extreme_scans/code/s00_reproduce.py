"""Stage 00: reproduce the original Figure 1 edge GAM and Figure 2 co-ageing with the original samples (gate),
check the E7 list and that removing it leaves every other organ score bit-identical."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from se_lib import *  # noqa


def main():
    ensure_dirs()
    out = RUN / '00_reproduce'
    tol = CONFIG['tolerances']
    rep = {}
    # ---- E7 membership
    m = mri_table()
    e = m[m.PID.isin(E7)]
    rep['E7_all_in_PETMRI'] = len(e) == 7
    rep['E7_none_in_reference'] = not e.is_ref.any()
    rep['E7_ages'] = dict(zip(e.PID, e.age))
    rep['n_PETMRI_all'] = [len(m), len(m) - 7]
    rep['n_PETMRI_nonref'] = [int((~m.is_ref).sum()), int((~m.is_ref).sum()) - 7]
    ages = m.age[~m.PID.isin(E7)]
    rep['E7_sample_P10_P90'] = [float(np.quantile(ages, .1)), float(np.quantile(ages, .9))]
    # ---- Figure 1 reproduction (sample-quantile endpoints = original code path, and fixed 41/68)
    orig = pd.read_csv(R2 / 'edge_age_effects_gam.csv')
    for lab, ep in [('quantile_endpoints', None), ('fixed_41_68', (41.0, 68.0))]:
        t = fig1_run(set(), out / f'fig1_orig_{lab}', ep)
        if not PILOT:
            r = {c: float((t[c] - orig[c]).abs().max()) for c in ['delta_std', 'delta_ci_low', 'delta_ci_high', 'q_age', 'p_age', 'edf']}
            r['passed'] = r['delta_std'] <= tol['delta_abs'] and r['q_age'] <= tol['q_abs']
            rep[f'fig1_{lab}'] = r
    # ---- organ scores unchanged after removing E7 (reference unchanged -> recompute must be bit-identical)
    for co in ['PETMRI']:
        d = table(co)
        d = d[~d.PID.isin(E7)].reset_index(drop=True)
        if PILOT:
            d = d[d.is_ref | d.PID.isin(d.PID[~d.is_ref].iloc[:20])].reset_index(drop=True)   # pilot: reference + 20
        A = recompute_scores(co, d)
        F = frozen_scores(co).loc[A.index]
        rep['organ_scores_max_abs_diff_after_E7_removal'] = float(np.abs(A.to_numpy() - F.to_numpy()).max()) if not PILOT else None
        rep['organ_scores_bit_identical'] = bool(np.array_equal(A.to_numpy(), F.to_numpy())) if not PILOT else None
        rep['organ_scores_n_checked'] = len(A)
    # ---- Figure 2 reproduction
    for co, ref_res, ref_edges, ref_traj in [
            ('PETMRI', S05 / 'organ_gam_residuals.csv', S05 / 'coaging_edges.csv', S05 / 'trajectory_similarity_descriptive.csv'),
            ('PETCT', CT / '05_coaging' / 'GAM_nonreference' / 'organ_gam_residuals.csv', CT / '05_coaging' / 'validation_coaging_edges.csv', None)]:
        o = out / f'fig2_orig_{co}'
        coaging_run(co, set(), o)
        if PILOT:
            continue
        s = pd.read_csv(o / 'analysis_subjects.csv', dtype={'PID': str})
        r = dict(max_abs_diff_residuals=float(np.abs(read_res(o / 'organ_gam_residuals.csv', s.PID) - read_res(ref_res, s.PID)).max()))
        a, b = pd.read_csv(o / 'pearson' / 'coaging_edges.csv'), pd.read_csv(ref_edges)
        for c in ['r', 'p_permutation', 'q_fdr', 'ci_low', 'ci_high']:
            r[f'max_abs_diff_{c}'] = float((a[c] - b[c]).abs().max())
        if ref_traj is not None:
            t0 = pd.read_csv(ref_traj, index_col=0).loc[NAMES, NAMES].to_numpy()
            t1 = pd.read_csv(o / 'trajectory_similarity_descriptive.csv', index_col=0).loc[NAMES, NAMES].to_numpy()
            r['max_abs_diff_trajectory_similarity'] = float(np.nanmax(np.abs(t0 - t1)))
            p0 = pd.read_csv(S04 / 'organ_gam_predictions.csv'); p1 = pd.read_csv(o / 'gam_all' / 'organ_gam_predictions.csv')
            r['max_abs_diff_stage04_predictions'] = float((p0.predicted - p1.predicted).abs().max())
        r['passed'] = r['max_abs_diff_residuals'] <= tol['r_abs'] and r['max_abs_diff_r'] <= tol['r_abs'] and r['max_abs_diff_p_permutation'] <= 1e-10
        rep[f'fig2_{co}'] = r
    js(rep, out / 'reproduction.json')
    print((out / 'reproduction.json').read_text(), flush=True)
    if not PILOT:
        ok = rep['E7_all_in_PETMRI'] and rep['E7_none_in_reference'] and rep['organ_scores_bit_identical'] and \
            all(rep[k]['passed'] for k in ['fig1_quantile_endpoints', 'fig1_fixed_41_68', 'fig2_PETMRI', 'fig2_PETCT'])
        if not ok:
            raise SystemExit('REPRODUCTION FAILED - downstream stages stopped')


if __name__ == '__main__':
    main()
