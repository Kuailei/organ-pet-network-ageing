"""Stage 04: size of the common component and its technical correlates (Figure 2 b1).
Both cohorts, V0 non-reference residuals, versions 'all' and 'no_extreme' (|z| > 10 removed)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from b_common import *  # noqa
from scipy import stats

COVS = [('m_median', 'm_median'), ('log_m_median', 'logm'), ('dose_MBq', 'dose_MBq'), ('dose_MBq_per_kg', 'dose_MBq_per_kg'),
        ('uptake_min', 'uptake_min'), ('glucose', 'glucose'), ('scan_date', 'scan_date_days'), ('age', 'age'), ('male', 'male'), ('BMI', 'BMI')]
TECH_FULL = ['logm', 'log_dose_kg', 'uptake_min', 'glucose', 'scan_date_days']
TECH_MEAS = ['log_dose_kg', 'uptake_min', 'glucose', 'scan_date_days']


def ols_r2(y, X):
    X1 = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    e = y - X1 @ b
    return 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean())), float(e @ e)


def regression(t, score, cols):
    s = t.dropna(subset=cols + [score])
    y = s[score].to_numpy(float)
    X = s[cols].to_numpy(float)
    r2, sse = ols_r2(y, X)
    rows = [dict(term='(model)', n=len(s), R2=r2, adj_R2=1 - (1 - r2) * (len(s) - 1) / (len(s) - len(cols) - 1), partial_R2=np.nan)]
    for j, c in enumerate(cols):
        _, sse_red = ols_r2(y, np.delete(X, j, axis=1)) if len(cols) > 1 else (0, float(((y - y.mean()) ** 2).sum()))
        rows.append(dict(term=c, n=len(s), R2=np.nan, adj_R2=np.nan, partial_R2=(sse_red - sse) / sse_red))
    return pd.DataFrame(rows)


def main():
    ensure_dirs()
    out = RUN / '04_common_component'
    B, seed = CONFIG['pca_boot']['B'], CONFIG['pca_boot']['seed']
    Bc, seedc = CONFIG['cov_boot']['B'], CONFIG['cov_boot']['seed']
    eig_rows, load_rows, cor_rows, reg_rows, score_rows = [], [], [], [], []
    for co in COHORTS:
        d = cohort(co)
        E_all = v0_residuals(co, d.PID)
        tech = pd.read_csv(RUN / '02_tech_covariates' / f'tech_covariates_{co}.csv', dtype={'PID': str}).set_index('PID').loc[d.PID].reset_index()
        ext = set(pd.read_csv(RUN / '03_extreme_scans' / f'extreme_primary_PIDs_{co}.csv', dtype={'PID': str}).PID)
        for ver in ['all', 'no_extreme']:
            keep = np.ones(len(d), bool) if ver == 'all' else ~d.PID.isin(ext).to_numpy()
            E = E_all[keep]; t = tech[keep].reset_index(drop=True)
            Z, v1, val, sc = pca(E)
            for k in range(15):
                eig_rows.append(dict(cohort=co, version=ver, component=k + 1, eigenvalue=val[k], var_fraction=val[k] / val.sum(), n=len(E)))
            rng = np.random.default_rng(seed)
            bl, bf = [], []
            for _ in range(B):
                ix = rng.integers(0, len(E), len(E))
                _, vb, valb, _ = pca(E[ix])
                bl.append(vb * np.sign(vb @ v1)); bf.append(valb[0] / valb.sum())
            bl = np.array(bl)
            lo, hi = np.quantile(bl, [.025, .975], axis=0)
            flo, fhi = np.quantile(bf, [.025, .975])
            for k, n in enumerate(NAMES):
                load_rows.append(dict(cohort=co, version=ver, organ=n, loading=v1[k], ci_low=lo[k], ci_high=hi[k], n=len(E)))
            eig_rows.append(dict(cohort=co, version=ver, component='PC1_var_fraction_bootCI', eigenvalue=np.nan, var_fraction=np.nan,
                                 ci_low=flo, ci_high=fhi, n=len(E), all_loadings_same_sign=bool((v1 > 0).all() or (v1 < 0).all())))
            t['pc1_score'] = sc
            t['whole_body_deviation'] = (E / E.std(0, ddof=1)).mean(1)
            score_rows.append(t[['PID', 'pc1_score', 'whole_body_deviation'] + [c for _, c in COVS if c not in ('age', 'male', 'BMI')] + ['age', 'male', 'BMI', 'log_dose_kg']]
                              .assign(cohort=co, version=ver, extreme=t.PID.isin(ext)))
            for score in ['pc1_score', 'whole_body_deviation']:
                rs = []
                for lab, c in COVS:
                    ok = t[c].notna() & t[score].notna()
                    x, y = t.loc[ok, c].to_numpy(float), t.loc[ok, score].to_numpy(float)
                    if ok.sum() < 5 or np.ptp(x) == 0:
                        rs.append(dict(cohort=co, version=ver, score=score, covariate=lab, rho=np.nan, ci_low=np.nan, ci_high=np.nan, p=np.nan, n=int(ok.sum())))
                        continue
                    r = stats.spearmanr(x, y)
                    rng = np.random.default_rng(seedc)
                    bs = []
                    for _ in range(Bc):
                        ix = rng.integers(0, len(x), len(x))
                        bs.append(stats.spearmanr(x[ix], y[ix]).statistic if np.ptp(x[ix]) > 0 else np.nan)
                    lo_, hi_ = np.nanquantile(bs, [.025, .975])
                    rs.append(dict(cohort=co, version=ver, score=score, covariate=lab, rho=r.statistic, ci_low=lo_, ci_high=hi_, p=r.pvalue, n=int(ok.sum())))
                rs = pd.DataFrame(rs)
                rs['q'] = np.nan
                okp = rs.p.notna()
                rs.loc[okp, 'q'] = oac.bh(rs.loc[okp, 'p'].to_numpy())
                cor_rows.append(rs)
                for model, cols in [('technical_with_logm', TECH_FULL), ('technical_measured_only', TECH_MEAS),
                                    ('technical_with_logm_no_glucose', [c for c in TECH_FULL if c != 'glucose']),
                                    ('technical_measured_no_glucose', [c for c in TECH_MEAS if c != 'glucose']), ('logm_only', ['logm'])]:
                    reg_rows.append(regression(t, score, cols).assign(cohort=co, version=ver, score=score, model=model))
            print(co, ver, 'PC1 var', round(val[0] / val.sum(), 3), flush=True)
    pd.DataFrame(eig_rows).to_csv(out / 'eigenvalues.csv', index=False)
    pd.DataFrame(load_rows).to_csv(out / 'pc1_loadings.csv', index=False)
    cor = pd.concat(cor_rows); cor.to_csv(out / 'covariate_correlations.csv', index=False)
    reg = pd.concat(reg_rows); reg.to_csv(out / 'technical_regression.csv', index=False)
    pd.concat(score_rows).to_csv(out / 'scores_with_covariates.csv', index=False)
    # fixed-format Figure 2 b1 exports (version 'all', PC1)
    sd = RUN / '08_source_data'
    eig = pd.DataFrame(eig_rows)
    ld = pd.DataFrame(load_rows)
    for co in COHORTS:
        e = eig[(eig.cohort == co) & (eig.version == 'all') & (eig.component != 'PC1_var_fraction_bootCI')]
        e[['component', 'var_fraction']].to_csv(sd / f'fig2_b1_eigen_{co}.csv', index=False)
        ld[(ld.cohort == co) & (ld.version == 'all')][['organ', 'loading', 'ci_low', 'ci_high']].to_csv(sd / f'fig2_b1_loadings_{co}.csv', index=False)
        cor[(cor.cohort == co) & (cor.version == 'all') & (cor.score == 'pc1_score')][['covariate', 'rho', 'ci_low', 'ci_high', 'p', 'q', 'n']] \
            .to_csv(sd / f'fig2_b1_covariate_cor_{co}.csv', index=False)


if __name__ == '__main__':
    main()
