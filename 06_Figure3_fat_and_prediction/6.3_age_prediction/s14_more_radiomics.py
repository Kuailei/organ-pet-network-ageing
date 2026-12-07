"""Stage 14 (post hoc, follows stages 12-13): the ED network against three further common radiomic features (user request to
replace entropy; entropy, skewness and GLCM contrast from stages 12-13 stay in the reported panel).
  KU   excess kurtosis (first order; K=4000 caches; = P4 column)
  GHO  GLCM homogeneity (inverse difference, sum p / (1 + |i - j|))
  GEN  GLCM energy (angular second moment, sum p^2)
GLCM as stage 12: 3D, 13 directions, distance 1, symmetric, normalised per direction, feature per direction then averaged,
fixed bin width 0.25 SUV from 0, native PET/MRI grid. Each feature enters as (a) 105-edge difference network |f_i - f_j|
(same size and graph as P0; main) and (b) 15 organ values (secondary). PET/MRI only (setting B), no multiplicity correction.
Variants raw (main; locked pipeline), raw_noEX, all_w01. Output: RUN/14_more_radiomics."""
import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r9_fit import *  # noqa
import s03_cv
from s10_p4_winsor import search
from s12_radiomics import manifest, DIRS13, BIN
from scipy import stats

OUTD = RUN / '14_more_radiomics'
sys.path.insert(0, str(DISC))
SINGLE = ['KU', 'GHO', 'GEN']   # user asked for three
NETS = ['d' + k for k in SINGLE]
SETS14 = ['C0', 'P0'] + NETS + SINGLE
VARS = dict(raw=dict(q=None), raw_noEX=dict(q=None, exclude_EX=True), all_w01=dict(q=0.01))
COMP = {**{f'P0_vs_{k}': ('P0', k) for k in NETS + SINGLE}, **{f'{k}_vs_C0': (k, 'C0') for k in SETS14[1:]}}


def glcm_feats(g, mask):
    ho, en, co = [], [], []
    for d in DIRS13:
        sl_a = tuple(slice(max(0, -k), g.shape[i] - max(0, k)) for i, k in enumerate(d))
        sl_b = tuple(slice(max(0, k), g.shape[i] - max(0, -k)) for i, k in enumerate(d))
        both = mask[sl_a] & mask[sl_b]
        if not both.any():
            continue
        a, b = g[sl_a][both], g[sl_b][both]
        i = np.r_[a, b]; j = np.r_[b, a]                      # symmetric
        lv, inv = np.unique(np.r_[i, j], return_inverse=True)
        ii, jj = inv[:len(i)], inv[len(i):]
        P = np.bincount(ii * len(lv) + jj, minlength=len(lv) ** 2).reshape(len(lv), len(lv)).astype(float)
        P /= P.sum()
        L = lv.astype(float); I, Jm = np.meshgrid(L, L, indexing='ij')
        ho.append(float((P / (1 + np.abs(I - Jm))).sum())); en.append(float((P ** 2).sum()))
        pi = P.sum(1); mu = (L * pi).sum(); var = ((L - mu) ** 2 * pi).sum()
        co.append(float(((I - mu) * (Jm - mu) * P).sum() / var) if var > 0 else 1.0)
    return [float(np.mean(x)) if x else np.nan for x in (ho, en, co)]


def extract_one(args):
    import nibabel as nib
    import spatial_k4000 as sk
    h, r = args
    try:
        img = nib.load(r['pet']); pet = img.get_fdata(dtype=np.float32) * r['ratio']
        segs = {}
        for src in ['organ', 'tissue']:
            im = nib.load(r[src])
            if im.shape != img.shape or not np.allclose(im.affine, img.affine, atol=1e-4, rtol=0):
                raise ValueError('grid')
            segs[src] = np.rint(np.asanyarray(im.dataobj)).astype(np.int16)
        fin = np.isfinite(pet)
        g = np.floor(np.where(fin, np.maximum(pet, 0), 0) / BIN).astype(np.int32) + 1
        out, mean = [], []
        for n in NAMES:
            src, labels = sk.ROI[n]
            mask = np.isin(segs[src], labels) & fin
            idx = np.argwhere(mask); lo, hi = idx.min(0), idx.max(0) + 1
            bb = tuple(slice(a, b) for a, b in zip(lo, hi))
            out.append(glcm_feats(g[bb], mask[bb])); mean.append(float(pet[mask].astype(float).mean()))
        return dict(h=h, f=out, mean=mean, err=None)
    except Exception as e:  # noqa: BLE001
        return dict(h=h, err=type(e).__name__)


def extract():
    from concurrent.futures import ProcessPoolExecutor
    OUTD.mkdir(exist_ok=True)
    hs, rows = manifest('PETMRI')
    with ProcessPoolExecutor(int(os.environ.get('R14_WORKERS', '12'))) as ex:
        res = list(ex.map(extract_one, list(zip(hs, rows)), chunksize=2))
    bad = [r['h'] for r in res if r['err']]
    assert not bad, f'extraction failed for {len(bad)} subjects'
    G = np.array([r['f'] for r in res])          # n x 15 x 3
    F = features('PETMRI'); rel = float((np.abs(np.array([r['mean'] for r in res]) - F['P2']) / np.abs(F['P2'])).max())
    assert rel < 1e-6, 'voxel means do not reproduce the cache means'
    P4n = [str(x) for x in F['P4_names']]
    col = lambda f: F['P4'][:, [P4n.index(f'{n}__{f}') for n in NAMES]]   # noqa: E731
    single = dict(KU=col('kurt'), GHO=G[:, :, 0], GEN=G[:, :, 1])
    out = {}
    for k, X in single.items():
        out[k] = X; out['d' + k] = np.abs(X[:, IU[0]] - X[:, IU[1]])
    np.savez_compressed(OUTD / 'features_PETMRI.npz', subject_hash=np.array(hs), **out)
    gate = dict(n=len(res), mean_vs_P2_max_rel=rel, nonfinite={k: int((~np.isfinite(v)).sum()) for k, v in out.items()})
    print(gate, flush=True)
    js(dict(note=__doc__, gate=gate, created=now(), config_hash=config_hash()), OUTD / 'extract_gate.json')


def fit_one(t):
    s = subjects('PETMRI'); F = features('PETMRI'); N = np.load(OUTD / 'features_PETMRI.npz')
    cov = ['male'] if t['target'] == 'age' else ['age', 'male']
    C = s[cov].to_numpy(float); fs = t['fset']
    X = C if fs == 'C0' else np.column_stack([(F[fs] if fs == 'P0' else N[fs]), C])
    y = s['age' if t['target'] == 'age' else 'BMI'].to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    itr, ite = np.asarray(t['train_idx']), np.asarray(t['test_idx'])
    if t['exclude_EX']:
        ex = s.in_EX.to_numpy(); itr = itr[~ex[itr]]; ite = ite[~ex[ite]]
    itr = itr[ok[itr]]; ite = ite[ok[ite]]
    gs = search(t['seed'], t['q'] if fs != 'C0' else None, X.shape[1] - len(cov)); gs.fit(X[itr], y[itr]); p = gs.predict(X[ite])
    e = np.abs(p - y[ite])
    return dict(key=t['key'], n_train=len(itr), n_test=len(ite), mae=float(e.mean()), max_abs_err=float(e.max()))


def cv():
    from sklearn.model_selection import RepeatedStratifiedKFold
    from concurrent.futures import ProcessPoolExecutor
    assert_locked()
    s = subjects('PETMRI'); lab, _ = s03_cv.strata('PETMRI', s)
    splits = list(RepeatedStratifiedKFold(n_splits=CONFIG['cv_folds'], n_repeats=CONFIG['cv_repeats'], random_state=SEED).split(np.zeros(len(s)), lab))
    assert pd.read_csv(RUN / '03_cv_mri' / 'B_splits.csv').n_test.tolist() == [len(b) for _, b in splits]
    J = len(splits); fold, mae, gains = [], [], []; q975 = stats.t.ppf(.975, J - 1)
    for vn, v in VARS.items():
        tasks = [dict(key=(tg, fs, j), target=tg, fset=fs, seed=SEED + j, train_idx=a, test_idx=b, q=v['q'], exclude_EX=v.get('exclude_EX', False))
                 for tg in TARGETS for fs in SETS14 for j, (a, b) in enumerate(splits)]
        with ProcessPoolExecutor(int(os.environ.get('R14_WORKERS', '12'))) as ex:
            Rr = {r['key']: r for r in ex.map(fit_one, tasks, chunksize=4)}
        print(vn, 'fitted', len(Rr), flush=True)
        for tg in TARGETS:
            M = {fs: np.array([Rr[(tg, fs, j)]['mae'] for j in range(J)]) for fs in SETS14}
            ntr = np.mean([Rr[(tg, 'C0', j)]['n_train'] for j in range(J)]); nte = np.mean([Rr[(tg, 'C0', j)]['n_test'] for j in range(J)])
            for fs in SETS14:
                fold += [dict(variant=vn, target=tg, feature_set=fs, split=j, mae=M[fs][j], max_abs_err=Rr[(tg, fs, j)]['max_abs_err']) for j in range(J)]
                se = np.sqrt(M[fs].var(ddof=1) * (1 / J + nte / ntr))
                mae.append(dict(variant=vn, target=tg, feature_set=fs, mae=M[fs].mean(), mae_ci_low=M[fs].mean() - q975 * se,
                                mae_ci_high=M[fs].mean() + q975 * se, fold_mae_max=M[fs].max()))
            for code, (x, r) in COMP.items():
                d = M[r] - M[x]; m, lo, hi, p = nb_ttest(d, ntr, nte)
                gains.append(dict(variant=vn, target=tg, comparison=code, set_x=x, set_ref=r, gain=m, gain_ci_low=lo, gain_ci_high=hi, p=p,
                                  n_positive_folds=int((d > 0).sum()), J=J))
    pd.DataFrame(fold).to_csv(OUTD / 'fold_mae.csv', index=False)
    pd.DataFrame(mae).to_csv(OUTD / 'mae.csv', index=False)
    pd.DataFrame(gains).to_csv(OUTD / 'gains.csv', index=False)
    js(dict(note=__doc__, variants=VARS, comparisons=COMP, multiplicity='none (user request)', created=now(), config_hash=config_hash()),
       OUTD / 'cv_config.json')


if __name__ == '__main__':
    {'extract': extract, 'cv': cv}[sys.argv[1]]()
