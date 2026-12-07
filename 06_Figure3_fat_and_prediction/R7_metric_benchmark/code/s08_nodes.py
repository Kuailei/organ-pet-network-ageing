"""Stage 12 (section 7): node measures N0-N4 age effects; residual co-ageing (Spearman, coaging-style inference) for N0-N2."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r7_lib import *  # noqa
from scipy.stats import rankdata

D12 = RUN / '12_nodes'
NODE = {'N0': 'organ score (mean_reference_energy)', 'N1': 'within E|X-X\'|', 'N2': 'SUVmean', 'N3': 'entropy', 'N4': 'variance'}
KEY = {'N1': 'N1_within', 'N2': 'N2_mean', 'N3': 'N3_entropy', 'N4': 'N4_var'}


def n0(co):
    s = subjects(co)
    f = S04 / 'organ_deviation.npz' if co == 'PETMRI' else CT / '02_network_scores' / 'organ_deviation.npz'
    with np.load(f) as z:
        t = pd.DataFrame(z['A'], columns=NAMES, index=z['PID'].astype(str))
    return t.loc[s.PID].to_numpy(float)


def node(co, k):
    return n0(co) if k == 'N0' else matrix(co, KEY[k])


# ---- copy of sensitivity_extreme_scans se_common.infer (Spearman branch): coaging.residual_inference algorithm on ranks
def rank_cols(X):
    return np.column_stack([rankdata(X[:, j]) for j in range(X.shape[1])])


def infer_spearman(E, d, n_perm, n_boot, seed):
    names = np.array(NAMES)
    E = np.asarray(E, float); n, p = E.shape
    Rk = rank_cols(E); observed = coaging.correlation(Rk); iu = np.triu_indices(p, 1); valid = np.isfinite(observed[iu])
    Z = Rk - Rk.mean(0); Z /= np.sqrt((Z ** 2).sum(0))
    labels, blocks = coaging.permutation_blocks(d)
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
    edges = pd.DataFrame(dict(roi_i=names[iu[0]], roi_j=names[iu[1]], n=n, r=observed[iu], p_permutation=pv, q_fdr=oac.bh(pv), ci_low=lo, ci_high=hi))
    edges['significant'] = edges.q_fdr.lt(.05)
    return edges


def resid(co, k, s, A):
    nr = ~s.is_ref.to_numpy()
    d = s[nr].reset_index(drop=True).copy()
    d['scanner_GE'] = d.scanner.eq('Discovery MI').astype(int) if co == 'PETCT' else 0
    out = D12 / 'organ_gam' / f'{k}_{co}'; out.mkdir(parents=True, exist_ok=True)
    if not (out / 'organ_gam_residuals.csv').exists():
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            d[['PID', 'age', 'gender', 'BMI', 'scanner_GE']].to_csv(td / 's.csv', index=False)
            pd.DataFrame(A[nr], columns=NAMES).to_csv(td / 'y.csv', index=False)
            run_r(CODE / 'r7_organ_gam.R', td / 's.csv', td / 'y.csv', out.resolve(), 6, 'NA', 'NA', 20260917,
                  'scanner_GE' if co == 'PETCT' else 'none', log=out / 'R_fit.log')
    E = pd.read_csv(out / 'organ_gam_residuals.csv', dtype={'PID': str}).set_index('PID').loc[d.PID, NAMES].to_numpy(float)
    return E, d


def main():
    ensure_dirs()
    rows = []
    for co in ['PETMRI', 'PETCT']:
        s = subjects(co)
        for k in NODE:
            A = node(co, k)
            t = contrasts(co, s, A, NAMES, f'node_{k}_{co}')
            t['organ'] = NAMES; t['measure'] = k; t['cohort'] = co; t['q_age'] = bh(t.p_age); t['contrast_std'] = t.contrast_raw / A.std(0, ddof=1)
            rows.append(t)
    T = pd.concat(rows); T.to_csv(D12 / 'node_age_effects.csv', index=False)
    summ = T.groupby(['cohort', 'measure']).apply(lambda g: pd.Series(dict(n_sig=int((g.q_age < .05).sum()), n_organs=len(g)))).reset_index()
    summ.to_csv(D12 / 'node_age_effects_summary.csv', index=False)
    # residual co-ageing
    res, R = [], {}
    for k in ['N0', 'N1', 'N2']:
        for co in ['PETMRI', 'PETCT']:
            s = subjects(co)
            E, d = resid(co, k, s, node(co, k))
            f = D12 / 'coaging' / f'{k}_{co}_spearman_edges.csv'; f.parent.mkdir(parents=True, exist_ok=True)
            if not f.exists():
                infer_spearman(E, d, CONFIG['n_perm'], CONFIG['n_boot_custom'], CONFIG['seeds']['coaging'][co]).to_csv(f, index=False)
            e = pd.read_csv(f); R[k, co] = e.r.to_numpy()
            res.append(dict(measure=k, cohort=co, n=len(d), median_r=float(np.median(e.r)), n_sig_pos=int((e.significant & (e.r > 0)).sum()),
                            n_sig_neg=int((e.significant & (e.r < 0)).sum())))
        rho, p2, p1 = qap(R[k, 'PETMRI'], R[k, 'PETCT'], CONFIG['n_perm'], CONFIG['seeds']['qap'])
        for r in res[-2:]:
            r.update(crossplatform_spearman=rho, crossplatform_qap_p=p2)
    C = pd.DataFrame(res); C.to_csv(D12 / 'node_coaging_summary.csv', index=False)
    chk = {}
    if not PILOT:
        ref = pd.read_csv(SENS / '04_fig2_coaging' / 'PETMRI_E7' / 'spearman' / 'coaging_edges.csv')
        chk['N0_PETMRI_vs_SENS_fig2_max_abs_r'] = float(np.abs(ref.r.to_numpy() - R['N0', 'PETMRI']).max())
        chk['N0_PETMRI_vs_SENS_fig2_max_abs_p'] = float(np.abs(ref.p_permutation.to_numpy() -
                                                             pd.read_csv(D12 / 'coaging' / 'N0_PETMRI_spearman_edges.csv').p_permutation.to_numpy()).max())
        refc = pd.read_csv(SENS / '04_fig2_coaging' / 'PETCT_scanner' / 'spearman' / 'coaging_edges.csv')
        chk['N0_PETCT_scanner_vs_SENS_max_abs_r'] = float(np.abs(refc.r.to_numpy() - R['N0', 'PETCT']).max())
    js(chk, D12 / 'N0_reproduction.json')
    print(summ.to_string(), C.round(3).to_string(), chk, sep='\n', flush=True)
    mark('08_nodes', chk)


if __name__ == '__main__':
    main()
