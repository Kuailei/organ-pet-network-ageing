"""Stage 06 (descriptive): P3 standardised ridge coefficients (all PET/MRI), permutation importance on PET/CT, learning curves (setting A)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r9_fit import *  # noqa


def pi_one(task):
    from sklearn.inspection import permutation_importance
    r = fit_predict(dict(task, return_model=True))
    pi = permutation_importance(r['model'], r['Xte'], r['y'], scoring='neg_mean_absolute_error', n_repeats=CONFIG['pi_repeats'],
                                random_state=SEED, n_jobs=1)
    ridge = r['model'].named_steps['ridge']
    return dict(target=task['target'], names=r['names'], coef=ridge.coef_, pi_mean=pi.importances_mean, pi_sd=pi.importances_std,
                alpha=r['params']['ridge__alpha'])


def lc_one(task):
    r = fit_predict(task)
    return dict(target=task['target'], feature_set=task['fset'], frac=task['frac'], draw=task['draw'], n_train=r['n_train'],
                mae=float(np.abs(r['pred'] - r['y']).mean()))


def main():
    assert_locked()
    out = RUN / '06_supplementary'
    # 1 coefficients + permutation importance (P3)
    rows = []
    for r in pool(pi_one, [dict(train='PETMRI', test='PETCT', target=tg, fset='P3', model='ridge', seed=SEED) for tg in TARGETS]):
        t = pd.DataFrame(dict(target=r['target'], feature=r['names'], std_coef=r['coef'], abs_coef=np.abs(r['coef']),
                              perm_importance_mae=r['pi_mean'], perm_importance_sd=r['pi_sd'], alpha=r['alpha']))
        t['rank_abs_coef'] = t.abs_coef.rank(ascending=False, method='first').astype(int)
        t['rank_perm_importance'] = t.perm_importance_mae.rank(ascending=False, method='first').astype(int)
        t['type'] = np.where(t.feature.str.endswith('__suvmean'), 'SUVmean', np.where(t.feature.str.contains('__'), 'ED edge', 'covariate'))
        rows.append(t)
    T = pd.concat(rows)
    T.to_csv(out / 'P3_coefficients_importance.csv', index=False)
    T[T.rank_abs_coef <= 15].sort_values(['target', 'rank_abs_coef']).to_csv(out / 'P3_top15_coefficients.csv', index=False)
    # 2 learning curves
    s = subjects('PETMRI')
    rng = np.random.default_rng(SEED + 7)
    tasks = []
    for frac in [.25, .5, .75, 1.0]:
        nd = 1 if frac == 1.0 else CONFIG['lc_draws']
        for d in range(nd):
            idx = np.sort(rng.choice(len(s), int(round(frac * len(s))), replace=False)) if frac < 1 else np.arange(len(s))
            for tg in TARGETS:
                for fs in ['P0', 'P2', 'P3']:
                    tasks.append(dict(train='PETMRI', test='PETCT', target=tg, fset=fs, model='ridge', seed=SEED, train_idx=idx,
                                      frac=frac, draw=d))
    L = pd.DataFrame(pool(lc_one, tasks))
    L.to_csv(out / 'learning_curve_draws.csv', index=False)
    L.groupby(['target', 'feature_set', 'frac']).agg(n_train=('n_train', 'mean'), mae_mean=('mae', 'mean'), mae_sd=('mae', 'std'),
                                                      n_draws=('mae', 'size')).reset_index().to_csv(out / 'learning_curve.csv', index=False)
    mark('06_supplementary')


if __name__ == '__main__':
    main()
