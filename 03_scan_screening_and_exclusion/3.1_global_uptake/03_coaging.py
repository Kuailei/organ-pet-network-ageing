"""Stage 03: residual co-ageing inference per cohort x variant (frozen coaging.residual_inference),
PCA (V5), comparison metrics (§5), cross-platform concordance."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r3_common import *  # noqa
import numpy as np
import pandas as pd
from scipy import stats
from concurrent.futures import ProcessPoolExecutor

IU = np.triu_indices(15, 1)
NP = CONFIG['inference']['n_permutations']
NB = CONFIG['inference']['n_bootstrap']


def residuals(co, base):
    d, _, ref = load_cohort(co)
    cohort = d.loc[~ref].reset_index(drop=True)
    E = oac.read_wide(RUN / '04_gam_residuals' / co / base / 'nonref' / 'organ_gam_residuals.csv', cohort.PID, NAMES)
    return cohort, E


def pca(E):
    Z = (E - E.mean(0)) / E.std(0, ddof=1)
    C = np.corrcoef(Z, rowvar=False)
    val, vec = np.linalg.eigh(C)
    o = np.argsort(val)[::-1]
    val, vec = val[o], vec[:, o]
    v1 = vec[:, 0] * (1 if vec[:, 0].sum() >= 0 else -1)
    sc = Z @ v1
    return Z - np.outer(sc, v1), v1, val, sc


def run_job(co, v):
    out = RUN / '05_coaging' / co / v
    out.mkdir(parents=True, exist_ok=True)
    base = v.split('_')[1] if v.startswith('V5') else v
    cohort, E = residuals(co, base)
    fp = hashlib.sha256(np.ascontiguousarray(E).tobytes() + json.dumps([v, NP, NB, SEEDS[co]]).encode()).hexdigest()
    if (out / 'done.json').exists() and json.loads((out / 'done.json').read_text()).get('fp') == fp:
        return co, v, 'cached'
    if v.startswith('V5'):
        E, v1, val, sc = pca(E)
        pd.DataFrame(dict(organ=NAMES, loading=v1)).to_csv(out / 'pc1_loadings.csv', index=False)
        pd.DataFrame(dict(component=np.arange(1, 16), eigenvalue=val, var_fraction=val / val.sum())).to_csv(out / 'eigenvalues.csv', index=False)
        pd.DataFrame(dict(PID=cohort.PID, pc1_score=sc)).to_csv(out / 'pc1_scores.csv', index=False)
    edges, R, blocks = coaging.residual_inference(E, cohort, np.array(NAMES), NP, NB, SEEDS[co])
    edges.to_csv(out / 'coaging_edges.csv', index=False)
    pd.DataFrame(R, index=NAMES, columns=NAMES).to_csv(out / 'residual_correlation.csv', index_label='roi')
    blocks.to_csv(out / 'permutation_blocks.csv', index=False)
    # bootstrap CI of the median r (rows resampled jointly)
    rng = np.random.default_rng(CONFIG['median_boot']['seed'])
    med = [np.nanmedian(coaging.correlation(E[rng.integers(0, len(E), len(E))])[IU]) for _ in range(CONFIG['median_boot']['B'])]
    pd.DataFrame(dict(median_r=med)).to_csv(out / 'median_r_bootstrap.csv', index=False)
    js(dict(fp=fp, n=len(E)), out / 'done.json')
    return co, v, 'ok'


def qap(x, y, B, seed):
    """Spearman over 105 elements; synchronous organ-label permutation of matrix y; two-sided."""
    rng = np.random.default_rng(seed)
    M = np.zeros((15, 15)); M[IU] = y; M += M.T
    rho = stats.spearmanr(x, y).statistic
    null = np.array([stats.spearmanr(x, M[np.ix_(q, q)][IU]).statistic for q in (rng.permutation(15) for _ in range(B))])
    return rho, (1 + np.sum(np.abs(null) >= abs(rho) - 1e-14)) / (B + 1)


def concordance(x, y, seed, B=4999):
    """Verbatim logic of petct_statistics.concordance(matrix=True) with explicit seed (original SEED=20260920)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    rng = np.random.default_rng(seed); rho = stats.spearmanr(x, y).statistic; boot = []; perms = []
    mat = np.zeros((15, 15)); mat[IU] = y; mat += mat.T
    for _ in range(B):
        q = rng.permutation(15); perms.append(stats.spearmanr(x, mat[np.ix_(q, q)][IU]).statistic)
    for _ in range(2000):
        q = rng.integers(0, 15, 15); a, b = q[IU[0]], q[IU[1]]; good = a != b
        mx = np.zeros((15, 15)); mx[IU] = x; mx += mx.T
        boot.append(stats.spearmanr(mx[a[good], b[good]], mat[a[good], b[good]]).statistic)
    lo, hi = np.nanquantile(boot, [.025, .975]); same = np.sign(x) == np.sign(y)
    return dict(spearman_rho=rho, pearson_r=stats.pearsonr(x, y).statistic, CI_low=lo, CI_high=hi,
                permutation_p=(1 + np.sum(np.abs(perms) >= abs(rho))) / (B + 1), direction_concordance=same.mean(), direction_concordant_n=int(same.sum()))


def main():
    ensure_dirs()
    jobs = [(co, v) for co in COHORTS for v in COAGING_VARIANTS]
    with ProcessPoolExecutor(max_workers=min(WORKERS, len(jobs))) as ex:
        for r in ex.map(run_job, *zip(*jobs)):
            print('coaging', r, flush=True)
    B = CONFIG['qap']['n_perm']
    seed = CONFIG['qap']['seed']
    rows, nodes, edge_rows, pcrows = [], [], [], []
    e = {}
    for co in COHORTS:
        d, _, ref = load_cohort(co)
        lv = pd.read_csv(RUN / '02_global_level' / f'global_level_{co}.csv', dtype={'PID': str}).set_index('PID')
        for v in COAGING_VARIANTS:
            e[co, v] = pd.read_csv(RUN / '05_coaging' / co / v / 'coaging_edges.csv')
        r0 = e[co, 'V0'].r.to_numpy()
        for v in COAGING_VARIANTS:
            ed = e[co, v]
            r = ed.r.to_numpy()
            mb = pd.read_csv(RUN / '05_coaging' / co / v / 'median_r_bootstrap.csv').median_r
            rho, p = qap(r, r0, B, seed) if v != 'V0' else (1.0, np.nan)
            # trajectories: full-cohort GAM predictions of the score variant (V5 -> its base; V4 -> V4 full fit)
            tb = v.split('_')[1] if v.startswith('V5') else v
            tR, _ = coaging.trajectory_similarity(RUN / '04_gam_residuals' / co / tb / 'all', np.array(NAMES))
            kl = ed[((ed.roi_i == 'kidney') & (ed.roi_j == 'liver')) | ((ed.roi_i == 'liver') & (ed.roi_j == 'kidney'))].r.iloc[0]
            part = {n: ed[(ed.roi_i == n) | (ed.roi_j == n)].r.mean() for n in NAMES}
            rk = pd.Series(part).rank(ascending=False, method='min')
            rows.append(dict(cohort=co, variant=v, n=int(ed.n.iloc[0]), median_r=np.median(r), median_r_boot_low=np.quantile(mb, .025),
                             median_r_boot_high=np.quantile(mb, .975), q25=np.percentile(r, 25), q75=np.percentile(r, 75), min_r=r.min(), max_r=r.max(),
                             n_positive=int((r > 0).sum()), n_negative=int((r < 0).sum()), n_q05=int(ed.significant.sum()),
                             n_q05_positive=int((ed.significant & (ed.r > 0)).sum()), n_q05_negative=int((ed.significant & (ed.r < 0)).sum()),
                             relative_median_vs_V0=np.median(r) / np.median(r0), median_delta_r_vs_V0=np.median(r - r0),
                             delta_q25=np.percentile(r - r0, 25), delta_q75=np.percentile(r - r0, 75),
                             spearman_vs_V0=rho, qap_p_vs_V0=p, kidney_liver_r=kl,
                             rank_kidney=int(rk['kidney']), rank_liver=int(rk['liver']), rank_pancreas=int(rk['pancreas']),
                             top3=';'.join(rk.sort_values().index[:3]),
                             trajectory_vs_residual_spearman=coaging.descriptive_spearman(tR[IU], r)))
            for n in NAMES:
                nodes.append(dict(cohort=co, variant=v, organ=n, mean_r=part[n], rank=int(rk[n])))
            edge_rows.append(ed.assign(cohort=co, variant=v, r_V0=r0, delta_r=r - r0))
            if v.startswith('V5'):
                L = pd.read_csv(RUN / '05_coaging' / co / v / 'pc1_loadings.csv').loading.to_numpy()
                ev = pd.read_csv(RUN / '05_coaging' / co / v / 'eigenvalues.csv')
                sc = pd.read_csv(RUN / '05_coaging' / co / v / 'pc1_scores.csv', dtype={'PID': str})
                if co == 'PETMRI':
                    vp = pd.read_csv(S04 / 'organ_vulnerability.csv').set_index('roi').loc[NAMES, 'V_PET'].to_numpy()
                else:
                    vp = pd.read_csv(CT / 'tables' / '20_organ_vulnerability_replication.csv').set_index('roi').loc[NAMES, 'V_PET_validation'].to_numpy()
                m = lv.loc[sc.PID, 'm_median'].to_numpy(); age = lv.loc[sc.PID, 'age'].to_numpy()
                pcrows.append(dict(cohort=co, variant=v, pc1_var_fraction=ev.var_fraction.iloc[0], pc2_var_fraction=ev.var_fraction.iloc[1],
                                   n_positive_loadings=int((L > 0).sum()), all_same_sign=bool((L > 0).all() or (L < 0).all()),
                                   min_loading=L.min(), max_loading=L.max(),
                                   spearman_pc1_m_median=stats.spearmanr(sc.pc1_score, m).statistic, p_pc1_m=stats.spearmanr(sc.pc1_score, m).pvalue,
                                   spearman_pc1_age=stats.spearmanr(sc.pc1_score, age).statistic, p_pc1_age=stats.spearmanr(sc.pc1_score, age).pvalue,
                                   cosine_loading_vs_signed_V_PET=float(L @ vp / np.linalg.norm(L) / np.linalg.norm(vp))))
    met = pd.DataFrame(rows)
    # cross-platform replication per variant
    cp = []
    for v in COAGING_VARIANTS:
        c_ = concordance(e['PETMRI', v].r.to_numpy(), e['PETCT', v].r.to_numpy(), SEEDS['PETCT'], B=B)
        cp.append(dict(variant=v, **c_))
    cp = pd.DataFrame(cp)
    met = met.merge(cp[['variant', 'spearman_rho', 'permutation_p', 'direction_concordance']].rename(
        columns={'spearman_rho': 'crossplatform_rho', 'permutation_p': 'crossplatform_qap_p', 'direction_concordance': 'crossplatform_direction'}), on='variant')
    met.to_csv(RUN / '05_coaging' / 'variant_metrics.csv', index=False)
    cp.to_csv(RUN / '05_coaging' / 'crossplatform_concordance.csv', index=False)
    pd.DataFrame(nodes).to_csv(RUN / '05_coaging' / 'organ_participation.csv', index=False)
    pd.concat(edge_rows).to_csv(RUN / '05_coaging' / 'edges_all_variants.csv', index=False)
    pd.DataFrame(pcrows).to_csv(RUN / '06_pca' / 'pca_summary.csv', index=False)
    for co in COHORTS:
        for v in ['V5_V0', 'V5_V1']:
            for f in ['pc1_loadings.csv', 'eigenvalues.csv']:
                pd.read_csv(RUN / '05_coaging' / co / v / f).assign(cohort=co, variant=v).to_csv(RUN / '06_pca' / f'{co}_{v}_{f}', index=False)
    # V0 reproduction of inference outputs (p, CI) against the frozen tables
    rep = []
    for co, ref_path in [('PETMRI', S05 / 'coaging_edges.csv'), ('PETCT', CT / '05_coaging' / 'validation_coaging_edges.csv')]:
        if PILOT:
            continue
        a, b = e[co, 'V0'], pd.read_csv(ref_path)
        rep.append(dict(cohort=co, max_abs_diff_r=float((a.r - b.r).abs().max()), max_abs_diff_p=float((a.p_permutation - b.p_permutation).abs().max()),
                        max_abs_diff_ci_low=float((a.ci_low - b.ci_low).abs().max()), max_abs_diff_q=float((a.q_fdr - b.q_fdr).abs().max()),
                        same_significant=bool((a.significant == b.significant).all())))
    if rep:
        pd.DataFrame(rep).to_csv(RUN / '01_reproduce_V0' / 'inference_reproduction.csv', index=False)
    print(met[['cohort', 'variant', 'median_r', 'n_positive', 'n_q05', 'spearman_vs_V0', 'kidney_liver_r', 'top3', 'crossplatform_rho']].to_string(), flush=True)


if __name__ == '__main__':
    main()
