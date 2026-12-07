"""Stage 02: setting A (primary). Train on all PET/MRI (inner 10-fold alpha), predict PET/CT once; paired bootstrap + permutation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r9_fit import *  # noqa


def strata_ct(s):
    return (s.male.astype(str) + '_' + s.scanner.astype(str)).to_numpy()


def run_A(model='ridge', platform=False, exclude_EX=False, tag='main'):
    tasks = [dict(key=(tg, fs), train='PETMRI', test='PETCT', target=tg, fset=fs, model=model, seed=SEED, platform=platform,
                  exclude_EX=exclude_EX) for tg in TARGETS for fs in SETS]
    R = {r['key']: r for r in pool(fit_predict, tasks)}
    sc = subjects('PETCT')
    M, G, P, prm = [], [], [], []
    for tg in TARGETS:
        ref = R[(tg, 'C0')]
        for fs in SETS:
            assert np.array_equal(R[(tg, fs)]['test_idx'], ref['test_idx'])
            prm.append(dict(target=tg, feature_set=fs, model=model, variant=tag, n_train=R[(tg, fs)]['n_train'],
                            **{k: v for k, v in R[(tg, fs)]['params'].items()}, alpha_at_grid_boundary=R[(tg, fs)]['boundary']))
        ti = ref['test_idx']
        preds = {fs: R[(tg, fs)]['pred'] for fs in SETS}
        m, g = eval_external(preds, ref['y'], strata_ct(sc.iloc[ti]), CONFIG['n_boot'], CONFIG['n_perm'],
                             SEED + (0 if tg == 'age' else 50), COMPARISONS, DESCRIPTIVE)
        m.insert(0, 'target', tg); m.insert(1, 'n_train', R[(tg, 'C0')]['n_train']); g.insert(0, 'target', tg)
        M.append(m); G.append(g)
        P.append(pd.DataFrame(dict(target=tg, subject_hash=sc.subject_hash.to_numpy()[ti], cohort='PETCT', true_value=ref['y'],
                                   **{f'pred_{fs}': preds[fs] for fs in SETS})))
    return pd.concat(M), pd.concat(G), pd.concat(P), pd.DataFrame(prm)


def main():
    lk = assert_locked()
    out = RUN / '02_external'
    t0 = now()
    assert t0 > lk['lock_time']
    js(dict(first_test_set_computation=t0, lock_time=lk['lock_time'], config_hash=config_hash()), out / 'test_set_timing.json')
    M, G, P, prm = run_A()
    M.to_csv(out / 'A_mae.csv', index=False); G.to_csv(out / 'A_gains.csv', index=False)
    P.to_csv(out / 'A_predictions.csv', index=False); prm.to_csv(out / 'A_selected_params.csv', index=False)
    print(M.round(3).to_string(index=False)); print(G.round(4).to_string(index=False), flush=True)
    mark('02_external')


if __name__ == '__main__':
    main()
