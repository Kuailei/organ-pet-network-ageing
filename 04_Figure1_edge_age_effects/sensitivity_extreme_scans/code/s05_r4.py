"""Stage 05: R4 PET-GTEx correlation re-computed with the original R4 method (GTEx side reused, read only).
PET side as GTEx_v8/scripts/calculate_PET_GTEx_integration.py + PET_energy_age30_70.R: energy distance (not W) per edge,
gam(ED ~ s(age,cr,k=6) + male, REML), effect = [f(70) - f(30)] / SD(ED); 10 mapped organs -> 45 pairs.
H1 (calculate_within_donor_aging.py h1): Spearman with GTEx FDG_AXIS_17 rms within-donor age coefficients; QAP = 10,000
organ-label permutations of the PET matrix, default_rng([20261109, 999]), one-sided. H2: random gene-set nulls from the
cached GTEx random age-effect arrays (size-only and mu x D), P_random_geneset and competitive organ-permutation P."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from se_lib import *  # noqa
from scipy import stats

GR = GTEX / 'results'
WD = GR / 'within_donor_aging_FDG17_muD'
ORGANS = [('skeletal_muscle', 'skeletal_muscle'), ('SAT', 'subcutaneous_fat'), ('VAT', 'torso_fat'), ('liver', 'liver'), ('pancreas', 'pancreas'),
          ('spleen', 'spleen'), ('lung', 'lung'), ('thyroid', 'thyroid_gland'), ('adrenal', 'adrenal_glands'), ('heart', 'heart')]
U10 = np.triu_indices(10, 1)
N_PERM = 199 if PILOT else 10000


def std_ranks(x):
    r = stats.rankdata(x, axis=-1); r = r - r.mean(-1, keepdims=True)
    return r / np.sqrt((r * r).sum(-1, keepdims=True))


def pet_effects(excl, out):
    out = Path(out); (out / 'logs').mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(R2 / 'analysis_subjects.csv', dtype={'PID': str})
    d = d[~d.PID.isin(excl)]   # full sample also in pilot (the 30->70 contrast needs the full age range).reset_index(drop=True)
    with np.load(SRC / 'all_connectomes.npz', allow_pickle=False) as z:
        pids, rois, D = z['PID'].astype(str), z['roi_names'].astype(str), z['energy_distance']
    pos = pd.Index(pids).get_indexer(d.PID); assert (pos >= 0).all()
    D = D[pos]
    names = [rois[i] + '__' + rois[j] for i, j in zip(*IU)]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        d.to_csv(td / 'subjects.csv', index=False)
        pd.DataFrame(D[:, IU[0], IU[1]], columns=names).to_csv(td / 'outcomes.csv', index=False)
        run_r(CODE / 'R4_PET_energy_age30_70.R', td / 'subjects.csv', td / 'outcomes.csv', out, log=out / 'logs' / 'R_fit.log')
    ep = pd.read_csv(out / 'PET_edge_age30_70_predictions.csv')
    key = pd.DataFrame(dict(edge=names, roi_i=rois[IU[0]], roi_j=rois[IU[1]]))
    ep = ep.merge(key, on='edge', validate='one_to_one')
    inv = {p: o for o, p in ORGANS}
    M = pd.DataFrame(0.0, index=[o for o, _ in ORGANS], columns=[o for o, _ in ORGANS])
    for r in ep.itertuples():
        if r.roi_i in inv and r.roi_j in inv:
            M.loc[inv[r.roi_i], inv[r.roi_j]] = M.loc[inv[r.roi_j], inv[r.roi_i]] = r.effect
    M.to_csv(out / 'M_PET_matrix.csv')
    ep.to_csv(out / 'PET_edge_age30_70_predictions.csv', index=False)
    return M, len(d)


def h1h2(M):
    pairs = pd.read_csv(WD / 'pair_donor_counts.csv')
    inc = pairs.included.to_numpy(bool)
    pet = M.to_numpy()[U10][inc]
    obs = pd.read_csv(WD / 'age_effects_observed.csv').query("set == 'FDG_AXIS_17' and distance == 'rms'")
    coef = obs.coef_per_10y.to_numpy(); assert len(coef) == inc.sum()
    rng = np.random.default_rng([20261109, 999]); P = M.to_numpy()
    q = std_ranks(np.stack([P[np.ix_(o, o)][U10][inc] for o in (rng.permutation(10) for _ in range(N_PERM))]))
    rho = stats.spearmanr(coef, pet).statistic
    res = dict(n_pairs=int(inc.sum()), rho=rho, QAP_P=(1 + int((q @ std_ranks(coef) >= rho - 1e-12).sum())) / (N_PERM + 1),
               analytic_P=stats.spearmanr(coef, pet, alternative='greater').pvalue)
    q_obs = std_ranks(pet)
    for name in ['size', 'muD']:
        f = WD / f'random_age_effects_{name}.npy'
        if not f.exists():
            res[f'H2_{name}'] = 'random array not found'; continue
        a = np.load(f, mmap_mode='r'); rr = std_ranks(np.asarray(a)); rho_r = rr @ q_obs; rho_t = float(std_ranks(coef) @ q_obs)
        t_obs = rho_t - rho_r.mean(); t_perm = q @ (std_ranks(coef) - rr.mean(0))
        res[f'H2_{name}'] = dict(B=len(rho_r), random_median=float(np.median(rho_r)), random_q95=float(np.quantile(rho_r, .95)),
                                 P_random_geneset=(1 + int((rho_r >= rho_t).sum())) / (len(rho_r) + 1),
                                 P_organ_permutation_competitive=(1 + int((t_perm >= t_obs - 1e-12).sum())) / (N_PERM + 1))
    return res, pet


def main():
    ensure_dirs()
    out = RUN / '05_R4'
    allres = {}
    Mo, n0 = pet_effects(set(), out / 'orig_refit')
    ro, peto = h1h2(Mo)
    chk = dict(n=n0)
    if not PILOT:
        ref = pd.read_csv(GR / 'M_PET_matrix.csv', index_col=0).loc[Mo.index, Mo.columns]
        chk['max_abs_diff_M_PET'] = float(np.abs(ref.to_numpy() - Mo.to_numpy()).max())
        h1 = pd.read_csv(WD / 'h1_results.csv').query("set == 'FDG_AXIS_17' and distance == 'rms'").iloc[0]
        h2 = pd.read_csv(WD / 'h2_results.csv')
        chk.update(rho_orig_file=float(h1.rho_obs), rho_refit=ro['rho'], QAP_P_orig_file=float(h1.QAP_P), QAP_P_refit=ro['QAP_P'],
                   H2_size_P_file=float(h2.P_random_geneset.iloc[0]), H2_size_P_refit=ro['H2_size']['P_random_geneset'] if isinstance(ro['H2_size'], dict) else None,
                   H2_muD_P_file=float(h2.P_random_geneset.iloc[1]), H2_muD_P_refit=ro['H2_muD']['P_random_geneset'] if isinstance(ro['H2_muD'], dict) else None)
        chk['passed'] = chk['max_abs_diff_M_PET'] < 1e-8 and abs(chk['rho_refit'] - chk['rho_orig_file']) < 1e-12 and chk['QAP_P_refit'] == chk['QAP_P_orig_file']
    allres['reproduction'] = chk
    allres['orig'] = ro
    for S in ['E7', 'EX']:
        M, n = pet_effects(exclusion(S)['PETMRI'], out / S)
        r, pet = h1h2(M)
        r.update(n=n, rho_change=r['rho'] - ro['rho'], pet_spearman_vs_orig=stats.spearmanr(pet, peto).statistic,
                 decision_unchanged=bool(abs(r['rho'] - ro['rho']) < .05 and r['QAP_P'] < .05))
        allres[S] = r
        print('R4', S, {k: r[k] for k in ['n', 'rho', 'QAP_P', 'rho_change', 'decision_unchanged']}, flush=True)
    js(allres, out / 'r4_results.json')
    print('R4 reproduction', chk, flush=True)
    if not PILOT and not chk['passed']:
        raise SystemExit('R4 reproduction FAILED (E7/EX values written but must not be used)')


if __name__ == '__main__':
    main()
