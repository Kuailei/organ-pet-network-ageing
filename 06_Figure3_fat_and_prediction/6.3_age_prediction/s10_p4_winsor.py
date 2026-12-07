"""Stage 10 (post hoc, added after the locked analysis): setting B (PET/MRI nested CV) with winsorised features.
Motivation: 5 of 50 outer folds of P4 collapsed (fold MAE 40-50 y) because one EX-flagged scan with extreme first-order
features (brain kurtosis ~1080) received predictions of ~3000 y whenever it was in the test fold.
Winsorisation limits are fitted on the training rows only, inside the pipeline (so also re-fitted inside every inner fold),
and applied to feature columns only (covariates untouched). Identical outer splits, seeds, alpha grid and NB t test as stage 03.
Variants:
  P4only_w01  P4 winsorised at the training 1st/99th percentiles; all other sets raw (= original fold MAEs reused)
  all_w01     every feature set winsorised at 1/99 (fair comparison)
  all_w005    every feature set winsorised at 0.5/99.5
  all_w025    every feature set winsorised at 2.5/97.5
  raw_noEX    no winsorisation, EX-flagged scans removed from training and test rows
Output: RUN/10_p4_winsor (the locked outputs of stages 00-09 are not touched)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r9_fit import *  # noqa
from sklearn.base import BaseEstimator, TransformerMixin
import s03_cv

OUTD = RUN / '10_p4_winsor'
VARIANTS = dict(P4only_w01=dict(q=0.01, sets=['P4']), all_w01=dict(q=0.01, sets=SETS[1:]), all_w005=dict(q=0.005, sets=SETS[1:]),
                all_w025=dict(q=0.025, sets=SETS[1:]), raw_noEX=dict(q=None, sets=SETS, exclude_EX=True))


class Winsor(BaseEstimator, TransformerMixin):
    """Clip the first n_feat columns at training-set quantiles (q, 1-q); remaining (covariate) columns pass through."""

    def __init__(self, q=0.01, n_feat=0):
        self.q, self.n_feat = q, n_feat

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.lo_ = np.quantile(X[:, :self.n_feat], self.q, axis=0)
        self.hi_ = np.quantile(X[:, :self.n_feat], 1 - self.q, axis=0)
        return self

    def transform(self, X):
        X = np.array(X, float, copy=True)
        X[:, :self.n_feat] = np.clip(X[:, :self.n_feat], self.lo_, self.hi_)
        return X


def search(seed, q, n_feat):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, KFold
    steps = ([('winsor', Winsor(q, n_feat))] if q is not None and n_feat > 0 else []) + [('scaler', StandardScaler()), ('ridge', Ridge())]
    return GridSearchCV(Pipeline(steps), {'ridge__alpha': ALPHAS}, cv=KFold(CONFIG['inner_folds'], shuffle=True, random_state=seed),
                        scoring='neg_mean_absolute_error', n_jobs=1)


def fit_one(t):
    s = subjects('PETMRI'); F = features('PETMRI')
    X, y, _, ncov, ok = design('PETMRI', t['target'], t['fset'], s, F, False)
    itr, ite = np.asarray(t['train_idx']), np.asarray(t['test_idx'])
    if t['exclude_EX']:
        ex = s.in_EX.to_numpy(); itr = itr[~ex[itr]]; ite = ite[~ex[ite]]
    itr = itr[ok[itr]]; ite = ite[ok[ite]]
    gs = search(t['seed'], t['q'], X.shape[1] - ncov)
    gs.fit(X[itr], y[itr])
    p = gs.predict(X[ite])
    return dict(key=t['key'], test_idx=ite, pred=p, y=y[ite], n_train=len(itr), n_test=len(ite), alpha=float(gs.best_params_['ridge__alpha']))


def main():
    from sklearn.model_selection import RepeatedStratifiedKFold
    assert_locked()
    OUTD.mkdir(exist_ok=True)
    s = subjects('PETMRI')
    lab, _ = s03_cv.strata('PETMRI', s)
    splits = list(RepeatedStratifiedKFold(n_splits=CONFIG['cv_folds'], n_repeats=CONFIG['cv_repeats'], random_state=SEED).split(np.zeros(len(s)), lab))
    chk = pd.read_csv(RUN / '03_cv_mri' / 'B_splits.csv')
    assert chk.n_test.tolist() == [len(b) for _, b in splits], 'outer splits differ from stage 03'
    orig = pd.read_csv(RUN / '03_cv_mri' / 'B_fold_mae.csv')
    J = len(splits)
    fold, gains, mae = [], [], []
    for vn, v in VARIANTS.items():
        tasks = [dict(key=(tg, fs, j), target=tg, fset=fs, seed=SEED + j, train_idx=a, test_idx=b,
                      q=(v['q'] if fs in v['sets'] else None), exclude_EX=v.get('exclude_EX', False))
                 for tg in TARGETS for fs in v['sets'] for j, (a, b) in enumerate(splits)]
        R = {r['key']: r for r in pool(fit_one, tasks)}
        print(vn, 'fitted', len(R), flush=True)
        for tg in TARGETS:
            rows = []
            for fs in SETS:
                for j in range(J):
                    if (tg, fs, j) in R:
                        r = R[(tg, fs, j)]
                        rows.append(dict(variant=vn, target=tg, feature_set=fs, split=j, n_train=r['n_train'], n_test=r['n_test'],
                                         mae=float(np.abs(r['pred'] - r['y']).mean()), max_abs_err=float(np.abs(r['pred'] - r['y']).max()),
                                         ridge_alpha=r['alpha'], winsorised=fs in v['sets'] and v['q'] is not None, refit=True))
                    else:   # P4only variant: other sets identical to the locked stage-03 fits
                        o = orig[(orig.target == tg) & (orig.feature_set == fs) & (orig.split == j)].iloc[0]
                        rows.append(dict(variant=vn, target=tg, feature_set=fs, split=j, n_train=o.n_train, n_test=o.n_test, mae=o.mae,
                                         max_abs_err=np.nan, ridge_alpha=o['ridge__alpha'], winsorised=False, refit=False))
            Fv = pd.DataFrame(rows); fold += rows
            ntr, nte = Fv.n_train.mean(), Fv.n_test.mean()
            q975 = stats.t.ppf(.975, J - 1)
            for fs in SETS:
                f = Fv[Fv.feature_set == fs].sort_values('split')
                se = np.sqrt(f.mae.var(ddof=1) * (1 / J + nte / ntr))
                mae.append(dict(variant=vn, target=tg, feature_set=fs, mae=f.mae.mean(), mae_ci_low=f.mae.mean() - q975 * se,
                                mae_ci_high=f.mae.mean() + q975 * se, fold_mae_max=f.mae.max(), winsorised=bool(f.winsorised.any())))
            G = []
            for code, (x, ref, _) in {**COMPARISONS, **DESCRIPTIVE}.items():
                d = Fv[Fv.feature_set == ref].sort_values('split').mae.to_numpy() - Fv[Fv.feature_set == x].sort_values('split').mae.to_numpy()
                m, lo, hi, p = nb_ttest(d, ntr, nte)
                G.append(dict(variant=vn, target=tg, comparison=code, set_x=x, set_ref=ref, gain=m, gain_ci_low=lo, gain_ci_high=hi, p=p,
                              primary=code in COMPARISONS, n_positive_folds=int((d > 0).sum()), J=J))
            G = pd.DataFrame(G); G['q'] = np.nan; G.loc[G.primary, 'q'] = bh(G.loc[G.primary, 'p'].to_numpy())
            gains += G.to_dict('records')
    pd.DataFrame(fold).to_csv(OUTD / 'B_winsor_fold_mae.csv', index=False)
    pd.DataFrame(mae).to_csv(OUTD / 'B_winsor_mae.csv', index=False)
    pd.DataFrame(gains).to_csv(OUTD / 'B_winsor_gains.csv', index=False)
    js(dict(note=__doc__, variants={k: {kk: vv for kk, vv in v.items()} for k, v in VARIANTS.items()}, seed=SEED, created=now(),
            config_hash=config_hash()), OUTD / 'winsor_config.json')


if __name__ == '__main__':
    from scipy import stats
    main()
