"""Stage 17b (post hoc, user request): lasso, ED network (P0) vs GLCM-contrast difference network (dTX, 105 edges |contrast_i -
contrast_j|, stage 12-13 texture), PET/MRI setting B, same outer splits as stages 16/17, inner 5-fold CV, raw and EX-removed samples.
P0 fold MAEs are read from 17_lasso_<variant> (same fits). Output: 17_lasso_<variant>/<variant>_dTX_*.csv."""
import os
import sys
from pathlib import Path
os.environ['R16_MODEL'] = 'lasso'
sys.path.insert(0, str(Path(__file__).parent))
import s16_noEX_summary as s16  # noqa: E402
from s16_noEX_summary import *  # noqa: E402,F401


def main():
    from sklearn.model_selection import RepeatedStratifiedKFold
    from concurrent.futures import ProcessPoolExecutor
    from scipy import stats
    assert_locked()
    s = subjects('PETMRI'); lab, _ = s03_cv.strata('PETMRI', s)
    splits = list(RepeatedStratifiedKFold(n_splits=CONFIG['cv_folds'], n_repeats=CONFIG['cv_repeats'], random_state=SEED).split(np.zeros(len(s)), lab))
    J = len(splits); K = CONFIG['cv_folds']; q975 = stats.t.ppf(.975, J - 1)
    for v in ['noEX']:   # EX-removed only (user request)
        D = RUN / f'17_lasso_{v}'
        tasks = [dict(key=('dTX', j), fset='dTX', seed=SEED + j, train_idx=a, test_idx=b, exclude=v == 'noEX') for j, (a, b) in enumerate(splits)]
        with ProcessPoolExecutor(12) as ex:
            R = {r['key']: r for r in ex.map(s16.fit_one, tasks)}
        mae = np.array([np.abs(R[('dTX', j)]['pred'] - R[('dTX', j)]['y']).mean() for j in range(J)])
        F = pd.read_csv(D / f'{v}_fold_mae.csv'); p0 = F[F.feature_set == 'P0'].sort_values('split').mae.to_numpy()
        ntr = np.mean([R[('dTX', j)]['n_train'] for j in range(J)]); nte = np.mean([R[('dTX', j)]['n_test'] for j in range(J)])
        d = mae - p0; m, lo, hi, p = nb_ttest(d, ntr, nte)
        rep = []
        for rp in range(J // K):
            js_ = range(rp * K, (rp + 1) * K)
            rep.append(scores(np.concatenate([R[('dTX', j)]['y'] for j in js_]), np.concatenate([R[('dTX', j)]['pred'] for j in js_])))
        rep = pd.DataFrame(rep).mean(); se = np.sqrt(mae.var(ddof=1) * (1 / J + nte / ntr))
        nz = [R[('dTX', j)]['n_nonzero_features'] for j in range(J)]
        pd.DataFrame([dict(feature_set='dTX', label_zh='GLCM 对比度差值网络', n_features=105, mae=mae.mean(), mae_ci_low=mae.mean() - q975 * se,
                           mae_ci_high=mae.mean() + q975 * se, pearson_r=rep.pearson_r, r2=rep.r2, calib_slope=rep.calib_slope,
                           nonzero_median=float(np.median(nz)), nonzero_min=int(min(nz)), nonzero_max=int(max(nz)), fold_mae_max=mae.max())]
                     ).to_csv(D / f'{v}_dTX_metrics.csv', index=False)
        pd.DataFrame([dict(set_x='P0', set_ref='dTX', label_zh='ED 网络 vs GLCM 对比度（差值网络）', gain=m, gain_ci_low=lo, gain_ci_high=hi, p=p,
                           n_better_folds=int((d > 0).sum()), J=J)]).to_csv(D / f'{v}_dTX_gains.csv', index=False)
        pd.DataFrame([dict(feature_set='dTX', split=j, mae=mae[j], alpha=R[('dTX', j)]['alpha'], n_nonzero_features=nz[j]) for j in range(J)]
                     ).to_csv(D / f'{v}_dTX_fold.csv', index=False)
        print(v, f'dTX MAE {mae.mean():.3f} (max fold {mae.max():.2f}); P0 {p0.mean():.3f}; gain {m:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.3g} '
              f'{int((d > 0).sum())}/50; r {rep.pearson_r:.3f} R2 {rep.r2:.3f} slope {rep.calib_slope:.3f}; nonzero median {np.median(nz)}', flush=True)


if __name__ == '__main__':
    main()
