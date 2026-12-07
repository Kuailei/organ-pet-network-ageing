"""Stage 13 (post hoc, follows stage 12): same-size comparison. Each single radiomic feature is turned into a 105-edge network
with the same graph as the ED network: edge(i, j) = |f_i - f_j| for the 105 organ pairs (same pair order as P0).
  dSK  |skewness_i - skewness_j|        dEN  |entropy_i - entropy_j|        dTX  |GLCM contrast_i - GLCM contrast_j|
  P1   |SUVmean_i - SUVmean_j| (existing R9 set, same construction, shown for reference)
Comparisons (gain = MAE_ref - MAE_ED; positive = ED network better): P0_vs_dSK, P0_vs_dEN, P0_vs_dTX (main), P0_vs_P1.
PET/MRI only (setting B), no multiplicity correction (user request). Variants: raw (primary: the locked R9 pipeline has no
winsorisation), raw_noEX (EX-flagged scans removed), all_w01 (every feature winsorised at training 1/99 percentiles).
Same outer splits, seeds, alpha grid and NB t test as stage 03. Output: RUN/13_radiomic_networks."""
import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r9_fit import *  # noqa
import s03_cv
from s10_p4_winsor import search
from scipy import stats

OUTD = RUN / '13_radiomic_networks'
NETS = {'dSK': 'SK', 'dEN': 'EN', 'dTX': 'TX'}
SETS13 = ['C0', 'P0', 'P1', 'dSK', 'dEN', 'dTX']
VARS = dict(raw=dict(q=None), raw_noEX=dict(q=None, exclude_EX=True), all_w01=dict(q=0.01))
COMP = {**{f'P0_vs_{k}': ('P0', k) for k in ['dSK', 'dEN', 'dTX', 'P1']}, **{f'{k}_vs_C0': (k, 'C0') for k in SETS13[1:]}}


def build():
    OUTD.mkdir(exist_ok=True)
    R = np.load(RUN / '12_radiomics' / 'features_PETMRI.npz')
    s = subjects('PETMRI')
    assert R['subject_hash'].tolist() == s.subject_hash.tolist()
    out = {}
    for k, f in NETS.items():
        X = R[f]; assert X.shape[1] == 15
        out[k] = np.abs(X[:, IU[0]] - X[:, IU[1]])
        out[k + '_names'] = np.array([f'{e}__abs_diff_{f}' for e in EDGE_ID])
    np.savez_compressed(OUTD / 'networks_PETMRI.npz', subject_hash=R['subject_hash'], **out)


def fit_one(t):
    s = subjects('PETMRI'); F = features('PETMRI'); N = np.load(OUTD / 'networks_PETMRI.npz')
    cov = ['male'] if t['target'] == 'age' else ['age', 'male']
    C = s[cov].to_numpy(float); fs = t['fset']
    X = C if fs == 'C0' else np.column_stack([(N[fs] if fs in NETS else F[fs]), C])
    y = s['age' if t['target'] == 'age' else 'BMI'].to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    itr, ite = np.asarray(t['train_idx']), np.asarray(t['test_idx'])
    if t['exclude_EX']:
        ex = s.in_EX.to_numpy(); itr = itr[~ex[itr]]; ite = ite[~ex[ite]]
    itr = itr[ok[itr]]; ite = ite[ok[ite]]
    gs = search(t['seed'], t['q'] if fs != 'C0' else None, X.shape[1] - len(cov)); gs.fit(X[itr], y[itr]); p = gs.predict(X[ite])
    e = np.abs(p - y[ite])
    return dict(key=t['key'], n_train=len(itr), n_test=len(ite), mae=float(e.mean()), max_abs_err=float(e.max()),
                alpha=float(gs.best_params_['ridge__alpha']))


def cv():
    from sklearn.model_selection import RepeatedStratifiedKFold
    from concurrent.futures import ProcessPoolExecutor
    assert_locked()
    s = subjects('PETMRI'); lab, _ = s03_cv.strata('PETMRI', s)
    splits = list(RepeatedStratifiedKFold(n_splits=CONFIG['cv_folds'], n_repeats=CONFIG['cv_repeats'], random_state=SEED).split(np.zeros(len(s)), lab))
    assert pd.read_csv(RUN / '03_cv_mri' / 'B_splits.csv').n_test.tolist() == [len(b) for _, b in splits]
    J = len(splits); fold, mae, gains = [], [], []
    q975 = stats.t.ppf(.975, J - 1)
    for vn, v in VARS.items():
        tasks = [dict(key=(tg, fs, j), target=tg, fset=fs, seed=SEED + j, train_idx=a, test_idx=b, q=v['q'], exclude_EX=v.get('exclude_EX', False))
                 for tg in TARGETS for fs in SETS13 for j, (a, b) in enumerate(splits)]
        with ProcessPoolExecutor(int(os.environ.get('R13_WORKERS', '12'))) as ex:
            Rr = {r['key']: r for r in ex.map(fit_one, tasks, chunksize=4)}
        print(vn, 'fitted', len(Rr), flush=True)
        for tg in TARGETS:
            M = {fs: np.array([Rr[(tg, fs, j)]['mae'] for j in range(J)]) for fs in SETS13}
            ntr = np.mean([Rr[(tg, 'C0', j)]['n_train'] for j in range(J)]); nte = np.mean([Rr[(tg, 'C0', j)]['n_test'] for j in range(J)])
            for fs in SETS13:
                fold += [dict(variant=vn, target=tg, feature_set=fs, split=j, mae=M[fs][j], max_abs_err=Rr[(tg, fs, j)]['max_abs_err'],
                              ridge_alpha=Rr[(tg, fs, j)]['alpha']) for j in range(J)]
                se = np.sqrt(M[fs].var(ddof=1) * (1 / J + nte / ntr))
                mae.append(dict(variant=vn, target=tg, feature_set=fs, mae=M[fs].mean(), mae_ci_low=M[fs].mean() - q975 * se,
                                mae_ci_high=M[fs].mean() + q975 * se, fold_mae_max=M[fs].max()))
            for code, (x, r) in COMP.items():
                d = M[r] - M[x]; m, lo, hi, p = nb_ttest(d, ntr, nte)
                gains.append(dict(variant=vn, target=tg, comparison=code, set_x=x, set_ref=r, gain=m, gain_ci_low=lo, gain_ci_high=hi, p=p,
                                  n_positive_folds=int((d > 0).sum()), J=J))
    pd.DataFrame(fold).to_csv(OUTD / 'networks_fold_mae.csv', index=False)
    pd.DataFrame(mae).to_csv(OUTD / 'networks_mae.csv', index=False)
    pd.DataFrame(gains).to_csv(OUTD / 'networks_gains.csv', index=False)
    js(dict(note=__doc__, variants=VARS, comparisons=COMP, multiplicity='none (user request)', created=now(), config_hash=config_hash()),
       OUTD / 'cv_config.json')


if __name__ == '__main__':
    build(); cv()
