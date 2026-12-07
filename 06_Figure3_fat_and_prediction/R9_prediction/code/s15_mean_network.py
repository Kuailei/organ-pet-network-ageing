"""Stage 15 (post hoc): SUVmean + SUVmean network vs SUVmean + ED network, same size (120 = 15 + 105).
  P21 = P2 (15 organ SUVmean) + P1 (105 |SUVmean_i - SUVmean_j|)
  P3  = P2 (15 organ SUVmean) + P0 (105 W = exp(-ED))          [existing R9 set]
Comparisons (gain = MAE_ref - MAE_x): P3_vs_P21 (main), P3_vs_P2, P21_vs_P2, P0_vs_P1 (networks alone, reference).
PET/MRI only (setting B), no multiplicity correction. Variants raw (main; locked pipeline), raw_noEX, all_w01.
Same outer splits, seeds, alpha grid and NB t test as stage 03. Output: RUN/15_mean_network."""
import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r9_fit import *  # noqa
import s03_cv
from s10_p4_winsor import search
from scipy import stats

OUTD = RUN / '15_mean_network'
SETS15 = ['C0', 'P2', 'P0', 'P1', 'P3', 'P21']
VARS = dict(raw=dict(q=None), raw_noEX=dict(q=None, exclude_EX=True), all_w01=dict(q=0.01))
COMP = {'P3_vs_P21': ('P3', 'P21'), 'P3_vs_P2': ('P3', 'P2'), 'P21_vs_P2': ('P21', 'P2'), 'P0_vs_P1': ('P0', 'P1')}


def fit_one(t):
    s = subjects('PETMRI'); F = features('PETMRI')
    cov = ['male'] if t['target'] == 'age' else ['age', 'male']
    C = s[cov].to_numpy(float); fs = t['fset']
    if fs == 'C0':
        X = C
    else:
        feat = np.column_stack([F['P2'], F['P1']]) if fs == 'P21' else F[fs]
        X = np.column_stack([feat, C])
    y = s['age' if t['target'] == 'age' else 'BMI'].to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    itr, ite = np.asarray(t['train_idx']), np.asarray(t['test_idx'])
    if t['exclude_EX']:
        ex = s.in_EX.to_numpy(); itr = itr[~ex[itr]]; ite = ite[~ex[ite]]
    itr = itr[ok[itr]]; ite = ite[ok[ite]]
    gs = search(t['seed'], t['q'] if fs != 'C0' else None, X.shape[1] - len(cov)); gs.fit(X[itr], y[itr]); p = gs.predict(X[ite])
    e = np.abs(p - y[ite])
    return dict(key=t['key'], n_train=len(itr), n_test=len(ite), mae=float(e.mean()), max_abs_err=float(e.max()))


def main():
    from sklearn.model_selection import RepeatedStratifiedKFold
    from concurrent.futures import ProcessPoolExecutor
    assert_locked(); OUTD.mkdir(exist_ok=True)
    s = subjects('PETMRI'); lab, _ = s03_cv.strata('PETMRI', s)
    splits = list(RepeatedStratifiedKFold(n_splits=CONFIG['cv_folds'], n_repeats=CONFIG['cv_repeats'], random_state=SEED).split(np.zeros(len(s)), lab))
    assert pd.read_csv(RUN / '03_cv_mri' / 'B_splits.csv').n_test.tolist() == [len(b) for _, b in splits]
    locked = pd.read_csv(RUN / '03_cv_mri' / 'B_fold_mae.csv')
    J = len(splits); fold, mae, gains = [], [], []; q975 = stats.t.ppf(.975, J - 1); repro = {}
    for vn, v in VARS.items():
        tasks = [dict(key=(tg, fs, j), target=tg, fset=fs, seed=SEED + j, train_idx=a, test_idx=b, q=v['q'], exclude_EX=v.get('exclude_EX', False))
                 for tg in TARGETS for fs in SETS15 for j, (a, b) in enumerate(splits)]
        with ProcessPoolExecutor(int(os.environ.get('R15_WORKERS', '12'))) as ex:
            Rr = {r['key']: r for r in ex.map(fit_one, tasks, chunksize=4)}
        print(vn, 'fitted', len(Rr), flush=True)
        for tg in TARGETS:
            M = {fs: np.array([Rr[(tg, fs, j)]['mae'] for j in range(J)]) for fs in SETS15}
            if vn == 'raw':   # the raw fits must reproduce the locked stage-03 fold MAEs
                for fs in ['C0', 'P2', 'P0', 'P1', 'P3']:
                    L = locked[(locked.target == tg) & (locked.feature_set == fs)].sort_values('split').mae.to_numpy()
                    repro[f'{tg}_{fs}'] = float(np.abs(L - M[fs]).max())
            ntr = np.mean([Rr[(tg, 'C0', j)]['n_train'] for j in range(J)]); nte = np.mean([Rr[(tg, 'C0', j)]['n_test'] for j in range(J)])
            for fs in SETS15:
                fold += [dict(variant=vn, target=tg, feature_set=fs, split=j, mae=M[fs][j], max_abs_err=Rr[(tg, fs, j)]['max_abs_err']) for j in range(J)]
                se = np.sqrt(M[fs].var(ddof=1) * (1 / J + nte / ntr))
                mae.append(dict(variant=vn, target=tg, feature_set=fs, mae=M[fs].mean(), mae_ci_low=M[fs].mean() - q975 * se,
                                mae_ci_high=M[fs].mean() + q975 * se, fold_mae_max=M[fs].max()))
            for code, (x, r) in COMP.items():
                d = M[r] - M[x]; m, lo, hi, p = nb_ttest(d, ntr, nte)
                gains.append(dict(variant=vn, target=tg, comparison=code, set_x=x, set_ref=r, gain=m, gain_ci_low=lo, gain_ci_high=hi, p=p,
                                  n_positive_folds=int((d > 0).sum()), J=J))
    print('reproduction of locked fold MAEs (max abs diff):', repro, flush=True)
    pd.DataFrame(fold).to_csv(OUTD / 'fold_mae.csv', index=False)
    pd.DataFrame(mae).to_csv(OUTD / 'mae.csv', index=False)
    pd.DataFrame(gains).to_csv(OUTD / 'gains.csv', index=False)
    js(dict(note=__doc__, variants=VARS, comparisons=COMP, reproduction_locked_max_abs_diff=repro, multiplicity='none (user request)',
            created=now(), config_hash=config_hash()), OUTD / 'cv_config.json')


if __name__ == '__main__':
    main()
