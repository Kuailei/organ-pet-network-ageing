"""Stage 16 (post hoc): summary of the setting B (PET/MRI nested CV) age comparisons in the EX-removed sample (863 - 16 EX = 847; argument noEX) or the full sample (863; argument raw),
raw pipeline (no winsorisation, as locked), no multiplicity correction (user request). Refits the sets with out-of-fold predictions
so that r, R2 and calibration slope can be reported (pooled out-of-fold per repeat, averaged over the 5 repeats, as stage 03).
Sets: C0, P0 (ED network), P0s (ED node strengths), P1 (SUVmean difference network), P2 (organ SUVmean), P3 (P2 + P0),
P21 (P2 + P1), dKU / dSK (kurtosis / skewness difference networks, 105 edges; stages 13-14).
Output: RUN/16_noEX_summary (tables, figure)."""
import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r9_fit import *  # noqa
import s03_cv
from s10_p4_winsor import search
from scipy import stats

VARIANT = sys.argv[1] if len(sys.argv) > 1 else 'noEX'          # 'noEX' (EX removed) or 'raw' (all 863)
assert VARIANT in ('noEX', 'raw')
MODEL = os.environ.get('R16_MODEL', 'ridge')                      # 'ridge' (locked) or 'lasso' (stage 17 sensitivity)
assert MODEL in ('ridge', 'lasso')
LASSO_ALPHAS = np.logspace(-4, 1, 50)
LASSO_INNER = 5                                                   # inner CV folds for the lasso penalty (user request; ridge: 10)
OUTD = RUN / (f'16_{VARIANT}_summary' if MODEL == 'ridge' else f'17_lasso_{VARIANT}')
V10 = 'raw_noEX' if VARIANT == 'noEX' else 'raw'
SETS = ['C0', 'P0', 'P0s', 'P1', 'P2', 'P3', 'P21', 'dKU', 'dSK']
LAB_ZH = dict(C0='只用协变量', P0='ED 网络', P0s='ED 器官平均值（节点强度）', P1='SUVmean 差值网络', P2='器官 SUVmean', P3='SUVmean + ED 网络',
              P21='SUVmean + SUVmean 差值网络', dKU='峰度差值网络', dSK='偏度差值网络')
LAB_EN = dict(C0='Covariates only', P0='ED network', P0s='ED node strength', P1='SUVmean-difference network', P2='Organ SUVmean',
              P3='SUVmean + ED network', P21='SUVmean + SUVmean-difference network', dKU='Kurtosis-difference network',
              dSK='Skewness-difference network')
NCOL = dict(C0=0, P0=105, P0s=15, P1=105, P2=15, P3=120, P21=120, dKU=105, dSK=105)
COMP = [('P3', 'P2', 'SUVmean + ED 网络 vs SUVmean', 'SUVmean + ED network vs SUVmean'),
        ('P21', 'P2', 'SUVmean 网络加到 SUVmean 上（SUVmean + SUVmean 网络 vs SUVmean）', 'SUVmean + SUVmean-difference network vs SUVmean'),
        ('P3', 'P21', 'SUVmean + ED 网络 vs SUVmean + SUVmean 网络', 'SUVmean + ED vs SUVmean + SUVmean-difference network'),
        ('P0', 'P2', 'ED 网络 vs SUVmean', 'ED network vs organ SUVmean'),
        ('P0', 'P1', 'ED 网络 vs SUVmean 网络', 'ED network vs SUVmean-difference network'),
        ('P0', 'P0s', 'ED 网络 vs ED 器官平均值', 'ED network vs ED node strength'),
        ('P0', 'dKU', 'ED 网络 vs 峰度（差值网络）', 'ED network vs kurtosis-difference network'),
        ('P0', 'dSK', 'ED 网络 vs 偏度（差值网络）', 'ED network vs skewness-difference network')]


def X_of(fs, s, F):
    C = s[['male']].to_numpy(float)
    if fs == 'C0':
        return C
    if fs == 'P21':
        f = np.column_stack([F['P2'], F['P1']])
    elif fs == 'dKU':
        f = np.load(RUN / '14_more_radiomics' / 'features_PETMRI.npz')['dKU']
    elif fs in ('dSK', 'dTX'):
        f = np.load(RUN / '13_radiomic_networks' / 'networks_PETMRI.npz')[fs]
    else:
        f = F[fs]
    return np.column_stack([f, C])


def fit_one(t):
    s = subjects('PETMRI'); F = features('PETMRI')
    X = X_of(t['fset'], s, F); y = s['age'].to_numpy(float)
    ex = s.in_EX.to_numpy() if t['exclude'] else np.zeros(len(s), bool)
    itr = np.asarray(t['train_idx']); ite = np.asarray(t['test_idx'])
    itr = itr[~ex[itr]]; ite = ite[~ex[ite]]
    if MODEL == 'ridge':
        gs = search(t['seed'], None, 0)
        gs.fit(X[itr], y[itr])
        return dict(key=t['key'], test_idx=ite, pred=gs.predict(X[ite]), y=y[ite], n_train=len(itr), n_test=len(ite))
    a, coef, pred = lasso_select(X[itr], y[itr], X[ite], t['seed'])
    extra = dict(alpha=a, at_boundary=bool(np.isclose(a, LASSO_ALPHAS[0]) or np.isclose(a, LASSO_ALPHAS[-1])),
                 n_nonzero_features=int((coef[:X.shape[1] - 1] != 0).sum()) if t['fset'] != 'C0' else 0)
    return dict(key=t['key'], test_idx=ite, pred=pred, y=y[ite], n_train=len(itr), n_test=len(ite), **extra)


def _path(Xtr, ytr, Xev, alphas):
    """Standardise with training statistics (as StandardScaler in a pipeline), centre y, solve the lasso path with warm starts
    (same objective as sklearn Lasso with intercept); returns coefficients on the standardised scale and predictions."""
    from sklearn.linear_model import lasso_path
    mu, sd = Xtr.mean(0), Xtr.std(0); sd = np.where(sd > 0, sd, 1.0)
    Z = (Xtr - mu) / sd; ym = ytr.mean()
    _, C, _ = lasso_path(Z, ytr - ym, alphas=alphas, max_iter=100000, tol=1e-4)
    return C, ym + ((Xev - mu) / sd) @ C                       # C: p x n_alpha; predictions n_ev x n_alpha


def lasso_select(Xtr, ytr, Xte, seed):
    """Inner 5-fold CV (KFold, shuffle, same seed as the ridge search) on MAE over LASSO_ALPHAS; refit on all training rows."""
    from sklearn.model_selection import KFold
    al = np.sort(LASSO_ALPHAS)[::-1]                             # path from large to small penalty
    err = np.zeros(len(al))
    for a_, b_ in KFold(LASSO_INNER, shuffle=True, random_state=seed).split(Xtr):
        _, P = _path(Xtr[a_], ytr[a_], Xtr[b_], al)
        err += np.abs(P - ytr[b_, None]).mean(0)
    err /= LASSO_INNER
    asc = np.argsort(al)                                          # ties resolved towards the smaller alpha, as GridSearchCV on an ascending grid
    k = asc[np.argmin(err[asc])]
    C, P = _path(Xtr, ytr, Xte, al[:k + 1])
    return float(al[k]), C[:, -1], P[:, -1]


def main():
    from sklearn.model_selection import RepeatedStratifiedKFold
    from concurrent.futures import ProcessPoolExecutor
    assert_locked(); OUTD.mkdir(exist_ok=True)
    s = subjects('PETMRI'); lab, _ = s03_cv.strata('PETMRI', s)
    splits = list(RepeatedStratifiedKFold(n_splits=CONFIG['cv_folds'], n_repeats=CONFIG['cv_repeats'], random_state=SEED).split(np.zeros(len(s)), lab))
    J = len(splits); K = CONFIG['cv_folds']
    tasks = [dict(key=(fs, j), fset=fs, seed=SEED + j, train_idx=a, test_idx=b, exclude=VARIANT == 'noEX') for fs in SETS for j, (a, b) in enumerate(splits)]
    with ProcessPoolExecutor(int(os.environ.get('R16_WORKERS', '12'))) as ex:
        R = {r['key']: r for r in ex.map(fit_one, tasks, chunksize=4)}
    M = {fs: np.array([np.abs(R[(fs, j)]['pred'] - R[(fs, j)]['y']).mean() for j in range(J)]) for fs in SETS}
    ntr = np.mean([R[('C0', j)]['n_train'] for j in range(J)]); nte = np.mean([R[('C0', j)]['n_test'] for j in range(J)])
    q975 = stats.t.ppf(.975, J - 1)
    # cross-check against the fold MAEs of stages 10 / 13 / 14 / 15 (same fits)
    chk = {}
    for fs, f, col in [('P3', RUN / '15_mean_network' / 'fold_mae.csv', None), ('P21', RUN / '15_mean_network' / 'fold_mae.csv', None),
                       ('dKU', RUN / '14_more_radiomics' / 'fold_mae.csv', None), ('dSK', RUN / '13_radiomic_networks' / 'networks_fold_mae.csv', None),
                       ] + ([('P0s', RUN / '10_p4_winsor' / 'B_winsor_fold_mae.csv', None)] if VARIANT == 'noEX' else []):
        d = pd.read_csv(f); d = d[(d.variant == V10) & (d.target == 'age') & (d.feature_set == fs)].sort_values('split')
        chk[fs] = float(np.abs(d.mae.to_numpy() - M[fs]).max())
    if VARIANT == 'raw':   # also the locked stage-03 fold MAEs
        L = pd.read_csv(RUN / '03_cv_mri' / 'B_fold_mae.csv')
        for fs in ['C0', 'P0', 'P0s', 'P1', 'P2', 'P3']:
            d = L[(L.target == 'age') & (L.feature_set == fs)].sort_values('split')
            chk['locked_' + fs] = float(np.abs(d.mae.to_numpy() - M[fs]).max())
    if MODEL == 'ridge':
        assert max(chk.values()) < 1e-9, chk
    else:
        chk = {}
        pd.DataFrame([dict(feature_set=fs, split=j, alpha=R[(fs, j)]['alpha'], at_boundary=R[(fs, j)]['at_boundary'],
                           n_nonzero_features=R[(fs, j)]['n_nonzero_features']) for fs in SETS for j in range(J)]).to_csv(OUTD / f'{VARIANT}_lasso_params.csv', index=False)
    rows = []
    for fs in SETS:
        rep = []
        for rp in range(J // K):
            js_ = range(rp * K, (rp + 1) * K)
            y = np.concatenate([R[(fs, j)]['y'] for j in js_]); p = np.concatenate([R[(fs, j)]['pred'] for j in js_])
            rep.append(scores(y, p))
        rep = pd.DataFrame(rep).mean()
        se = np.sqrt(M[fs].var(ddof=1) * (1 / J + nte / ntr))
        rows.append(dict(feature_set=fs, label_zh=LAB_ZH[fs], label_en=LAB_EN[fs], n_features=NCOL[fs], mae=M[fs].mean(),
                         mae_ci_low=M[fs].mean() - q975 * se, mae_ci_high=M[fs].mean() + q975 * se, pearson_r=rep.pearson_r, r2=rep.r2,
                         calib_slope=rep.calib_slope, rmse=rep.rmse))
    T = pd.DataFrame(rows)
    G = []
    for x, r, zh, en in COMP:
        d = M[r] - M[x]; m, lo, hi, p = nb_ttest(d, ntr, nte)
        G.append(dict(set_x=x, set_ref=r, label_zh=zh, label_en=en, gain=m, gain_ci_low=lo, gain_ci_high=hi, p=p,
                      n_better_folds=int((d > 0).sum()), J=J))
    G = pd.DataFrame(G)
    T.to_csv(OUTD / f'{VARIANT}_metrics.csv', index=False); G.to_csv(OUTD / f'{VARIANT}_gains.csv', index=False)
    pd.DataFrame([dict(feature_set=fs, split=j, mae=M[fs][j]) for fs in SETS for j in range(J)]).to_csv(OUTD / f'{VARIANT}_fold_mae.csv', index=False)
    js(dict(note=__doc__, n_train_mean=ntr, n_test_mean=nte, variant=VARIANT, n_sample=int((~s.in_EX).sum()) if VARIANT == 'noEX' else len(s), crosscheck_max_abs_diff=chk,
            multiplicity='none (user request)', created=now(), config_hash=config_hash()), OUTD / 'summary_config.json')
    print(T.round(3).to_string(index=False)); print(G.round(4).to_string(index=False)); print(chk)


if __name__ == '__main__':
    main()
