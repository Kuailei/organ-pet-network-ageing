"""Stage 11 (post hoc, follows stage 10): does the ED network add to first-order features? Setting B (PET/MRI nested CV).
New feature set P5 = P4 (15 x 8 first-order) + P0 (105 W edges) = 225 features. Comparisons (gain = MAE_ref - MAE_x):
  P5_vs_P4  ED added to first-order features (main question)
  P5_vs_P3  first-order shape added to SUVmean + ED
Run in the robust variants of stage 10 only (the raw P4 collapses): all_w01 (winsorised at training 1/99 percentiles) and
raw_noEX (EX-flagged scans removed); sensitivity all_w005 / all_w025. Same outer splits, seeds, alpha grid, NB t test; the P4 and
P3 fold MAEs are taken from stage 10 (identical fits). Output: RUN/11_p4p0."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r9_fit import *  # noqa
import s03_cv
from s10_p4_winsor import search, VARIANTS as V10
from scipy import stats

OUTD = RUN / '11_p4p0'
VARS = ['all_w01', 'raw_noEX', 'all_w005', 'all_w025']
COMP = {'P5_vs_P4': ('P5', 'P4'), 'P5_vs_P3': ('P5', 'P3')}


def fit_one(t):
    s = subjects('PETMRI'); F = features('PETMRI')
    cov = ['male'] if t['target'] == 'age' else ['age', 'male']
    X = np.column_stack([F['P4'], F['P0'], s[cov].to_numpy(float)])
    y = s['age' if t['target'] == 'age' else 'BMI'].to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    itr, ite = np.asarray(t['train_idx']), np.asarray(t['test_idx'])
    if t['exclude_EX']:
        ex = s.in_EX.to_numpy(); itr = itr[~ex[itr]]; ite = ite[~ex[ite]]
    itr = itr[ok[itr]]; ite = ite[ok[ite]]
    gs = search(t['seed'], t['q'], X.shape[1] - len(cov))
    gs.fit(X[itr], y[itr]); p = gs.predict(X[ite])
    return dict(key=t['key'], n_train=len(itr), n_test=len(ite), mae=float(np.abs(p - y[ite]).mean()), alpha=float(gs.best_params_['ridge__alpha']))


def main():
    from sklearn.model_selection import RepeatedStratifiedKFold
    assert_locked(); OUTD.mkdir(exist_ok=True)
    s = subjects('PETMRI'); lab, _ = s03_cv.strata('PETMRI', s)
    splits = list(RepeatedStratifiedKFold(n_splits=CONFIG['cv_folds'], n_repeats=CONFIG['cv_repeats'], random_state=SEED).split(np.zeros(len(s)), lab))
    f10 = pd.read_csv(RUN / '10_p4_winsor' / 'B_winsor_fold_mae.csv')
    J = len(splits); fold, gains, mae = [], [], []
    for vn in VARS:
        v = V10[vn]
        tasks = [dict(key=(tg, j), target=tg, seed=SEED + j, train_idx=a, test_idx=b, q=v['q'], exclude_EX=v.get('exclude_EX', False))
                 for tg in TARGETS for j, (a, b) in enumerate(splits)]
        R = {r['key']: r for r in pool(fit_one, tasks)}
        print(vn, 'fitted', len(R), flush=True)
        for tg in TARGETS:
            P5 = np.array([R[(tg, j)]['mae'] for j in range(J)])
            fold += [dict(variant=vn, target=tg, feature_set='P5', split=j, n_train=R[(tg, j)]['n_train'], n_test=R[(tg, j)]['n_test'],
                          mae=P5[j], ridge_alpha=R[(tg, j)]['alpha']) for j in range(J)]
            ref = f10[(f10.variant == vn) & (f10.target == tg)]
            M = {fs: ref[ref.feature_set == fs].sort_values('split').mae.to_numpy() for fs in ['P2', 'P3', 'P4']}; M['P5'] = P5
            ntr = np.mean([R[(tg, j)]['n_train'] for j in range(J)]); nte = np.mean([R[(tg, j)]['n_test'] for j in range(J)])
            se = np.sqrt(P5.var(ddof=1) * (1 / J + nte / ntr)); q975 = stats.t.ppf(.975, J - 1)
            mae.append(dict(variant=vn, target=tg, feature_set='P5', mae=P5.mean(), mae_ci_low=P5.mean() - q975 * se,
                            mae_ci_high=P5.mean() + q975 * se, fold_mae_max=P5.max(), P4_mae=M['P4'].mean(), P3_mae=M['P3'].mean()))
            for code, (x, r) in COMP.items():
                d = M[r] - M[x]; m, lo, hi, p = nb_ttest(d, ntr, nte)
                gains.append(dict(variant=vn, target=tg, comparison=code, set_x=x, set_ref=r, gain=m, gain_ci_low=lo, gain_ci_high=hi, p=p,
                                  n_positive_folds=int((d > 0).sum()), J=J))
    pd.DataFrame(fold).to_csv(OUTD / 'B_P5_fold_mae.csv', index=False)
    pd.DataFrame(mae).to_csv(OUTD / 'B_P5_mae.csv', index=False)
    pd.DataFrame(gains).to_csv(OUTD / 'B_P5_gains.csv', index=False)
    js(dict(note=__doc__, variants=VARS, seed=SEED, created=now(), config_hash=config_hash()), OUTD / 'p5_config.json')


if __name__ == '__main__':
    main()
