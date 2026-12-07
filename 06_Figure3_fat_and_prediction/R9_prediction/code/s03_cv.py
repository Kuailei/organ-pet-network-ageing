"""Stages 03/04: settings B (PET/MRI) and C (PET/CT) - nested repeated CV, identical outer splits for all feature sets;
Nadeau-Bengio corrected repeated-CV t tests for the paired differences. Usage: s03_cv.py PETMRI | PETCT"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r9_fit import *  # noqa
from scipy import stats


def strata(co, s):
    """Locked strata; coarser age bins only if no stratum reaches the fold count (sklearn cannot split; happens in the pilot only)."""
    bins = [10, 5, 3, 1] if co == 'PETMRI' else [5, 3, 1]
    for nb in bins:
        lab = pd.qcut(s.age, nb, labels=False, duplicates='drop').astype(str) + '_' + s.male.astype(str)
        if co == 'PETCT':
            lab = lab + '_' + s.scanner_dmi.astype(str)
        if lab.value_counts().max() >= CONFIG['cv_folds']:
            return lab.to_numpy(), nb
    raise ValueError('cannot stratify')


def main():
    from sklearn.model_selection import RepeatedStratifiedKFold
    co = sys.argv[1]
    setting, out, stage = ('B', RUN / '03_cv_mri', '03_cv_mri') if co == 'PETMRI' else ('C', RUN / '04_cv_ct', '04_cv_ct')
    assert_locked()
    s = subjects(co)
    lab, nbins = strata(co, s)
    rskf = RepeatedStratifiedKFold(n_splits=CONFIG['cv_folds'], n_repeats=CONFIG['cv_repeats'], random_state=SEED)
    splits = list(rskf.split(np.zeros(len(s)), lab))
    vc = pd.Series(lab).value_counts()
    js(dict(age_bins=nbins, n_strata=len(vc), min_stratum=int(vc.min()), max_stratum=int(vc.max()),
            n_strata_below_folds=int((vc < CONFIG['cv_folds']).sum())), out / f'{setting}_strata.json')
    pd.DataFrame([dict(split=j, repeat=j // CONFIG['cv_folds'], fold=j % CONFIG['cv_folds'], n_train=len(a), n_test=len(b))
                  for j, (a, b) in enumerate(splits)]).to_csv(out / f'{setting}_splits.csv', index=False)
    tasks = [dict(key=(tg, fs, j), train=co, test=co, target=tg, fset=fs, model='ridge', seed=SEED + j, train_idx=a, test_idx=b,
                  scanner=(co == 'PETCT')) for tg in TARGETS for fs in SETS for j, (a, b) in enumerate(splits)]
    R = {r['key']: r for r in pool(fit_predict, tasks)}
    fold, mae, gains, prm = [], [], [], []
    J = len(splits)
    for tg in TARGETS:
        for fs in SETS:
            for j in range(J):
                r = R[(tg, fs, j)]
                fold.append(dict(target=tg, setting=setting, feature_set=fs, split=j, repeat=j // CONFIG['cv_folds'], n_train=r['n_train'],
                                 n_test=r['n_test'], mae=float(np.abs(r['pred'] - r['y']).mean()), **{k: v for k, v in r['params'].items()},
                                 alpha_at_grid_boundary=r['boundary']))
        F = pd.DataFrame([f for f in fold if f['target'] == tg])
        ntr, nte = F.n_train.mean(), F.n_test.mean()
        for fs in SETS:
            f = F[F.feature_set == fs].sort_values('split')
            # pooled out-of-fold metrics per repeat, averaged over repeats
            rep = []
            for rp in range(CONFIG['cv_repeats']):
                js_ = [j for j in range(J) if j // CONFIG['cv_folds'] == rp]
                y = np.concatenate([R[(tg, fs, j)]['y'] for j in js_]); p = np.concatenate([R[(tg, fs, j)]['pred'] for j in js_])
                rep.append(scores(y, p))
            rep = pd.DataFrame(rep).mean()
            v = f.mae.var(ddof=1) * (1 / J + nte / ntr); q = stats.t.ppf(.975, J - 1)
            mae.append(dict(target=tg, setting=setting, feature_set=fs, n_train=ntr, n_test=nte, mae=f.mae.mean(), mae_sd=f.mae.std(ddof=1),
                            mae_ci_low=f.mae.mean() - q * np.sqrt(v), mae_ci_high=f.mae.mean() + q * np.sqrt(v), rmse=rep.rmse, r2=rep.r2,
                            pearson_r=rep.pearson_r, calib_slope=rep.calib_slope))
        for code, (x, ref, _) in {**COMPARISONS, **DESCRIPTIVE}.items():
            d = F[F.feature_set == ref].sort_values('split').mae.to_numpy() - F[F.feature_set == x].sort_values('split').mae.to_numpy()
            m, lo, hi, p = nb_ttest(d, ntr, nte)
            gains.append(dict(target=tg, setting=setting, comparison=code, set_x=x, set_ref=ref, gain=m, gain_ci_low=lo, gain_ci_high=hi,
                              p=p, primary=code in COMPARISONS, n_positive_folds=int((d > 0).sum()), J=J))
    G = pd.DataFrame(gains); G['q'] = np.nan
    for tg in TARGETS:
        k = (G.target == tg) & G.primary
        G.loc[k, 'q'] = bh(G.loc[k, 'p'].to_numpy())
    pd.DataFrame(fold).to_csv(out / f'{setting}_fold_mae.csv', index=False)
    pd.DataFrame(mae).to_csv(out / f'{setting}_mae.csv', index=False); G.to_csv(out / f'{setting}_gains.csv', index=False)
    print(pd.DataFrame(mae).round(3).to_string(index=False)); print(G.round(4).to_string(index=False), flush=True)
    mark(stage)


if __name__ == '__main__':
    main()
