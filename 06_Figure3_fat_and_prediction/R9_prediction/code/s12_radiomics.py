"""Stage 12 (post hoc): the ED network against three common single radiomic features, one value per organ (15 columns each).
  SK  skewness of the organ SUV distribution (first order; from the same K=4000 compressed caches as ED; = P4 column)
  EN  entropy of the organ SUV histogram (first order; 0.1 SUV bins from 0, log2; same caches; = P4 column)
  TX  GLCM contrast (texture, needs voxel neighbourhoods): IBSI-style 3D, 13 directions, distance 1, symmetric, fixed bin width
      0.25 SUV from 0, contrast computed per direction then averaged ("3D averaged"), native PET voxel grid; ROI masks identical
      to the cache builders (PET/MRI: spatial_k4000.ROI on the PET grid; PET/CT: CT labels nearest-neighbour resampled to PET).
Each set is compared with the ED network P0 (105 edges; primary) and the ED node strengths P0s (15 columns; same count).
Settings B (PET/MRI) and C (PET/CT, scanner covariate) as in stage 03 (same outer splits, seeds, alpha grid, NB t test).
PET/MRI only (setting B); no multiplicity correction (both at the user's request; supersedes the lines above where they differ).
Variants: all_w01 (winsorise every feature at training 1/99 percentiles; primary, see stage 10), raw, raw_noEX.
Gate: per subject and ROI, voxel SUVmean recomputed here vs P2 (cache weighted mean = voxel mean) must agree (rel < 1e-6).
Usage: s12_radiomics.py extract | cv.  Output: RUN/12_radiomics (no PIDs, names or paths are written)."""
import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r9_fit import *  # noqa
import s03_cv
from s10_p4_winsor import search, Winsor  # noqa: F401
from scipy import stats

OUTD = RUN / '12_radiomics'
sys.path.insert(0, str(DISC))
BIN = 0.25
DIRS13 = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1),
          (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]
CT_ROI = {'brain': ('organ', [90]), 'spleen': ('organ', [1]), 'kidney': ('organ', [2, 3]), 'liver': ('organ', [5]), 'stomach': ('organ', [6]),
          'pancreas': ('organ', [7]), 'adrenal_glands': ('organ', [8, 9]), 'lung': ('organ', [10, 11, 12, 13, 14]),
          'thyroid_gland': ('organ', [17]), 'intestine': ('organ', [18, 19, 20]), 'heart': ('organ', [51]),
          'subcutaneous_fat': ('tissue', [1]), 'torso_fat': ('tissue', [2]), 'skeletal_muscle': ('tissue', [3]),
          'vertebrae': ('organ', list(range(26, 51)))}   # copied from 06_petct_external_validation.py (frozen)
CT_BASE = '/mnt/HDD_1/Screen/Shaoyifu_screen/data/Processed/'
NEW = ['SK', 'EN', 'TX']
VARS = dict(all_w01=dict(q=0.01), raw=dict(q=None), raw_noEX=dict(q=None, exclude_EX=True))
COMP = {**{f'P0_vs_{k}': ('P0', k) for k in NEW}, **{f'P0s_vs_{k}': ('P0s', k) for k in NEW},
        **{f'{k}_vs_C0': (k, 'C0') for k in NEW + ['P0', 'P0s', 'P2']}, **{f'{k}_vs_P2': (k, 'P2') for k in NEW}}
PRIMARY = [f'P0_vs_{k}' for k in NEW]


def ct_path(p):
    rel = p[len(CT_BASE):]
    hits = [CT_BASE + g + '/' + rel for g in ['AD', 'HC'] if os.path.exists(CT_BASE + g + '/' + rel)]
    if len(hits) != 1:
        raise FileNotFoundError('PET/CT file not found uniquely after AD/HC reorganisation')
    return hits[0]


def manifest(co):
    """Image paths for the R9 subjects in subjects() order (kept in memory only)."""
    s = subjects(co)
    pids = pd.read_csv(R7 / '00_QC' / f'subjects_{co}.csv', dtype={'PID': str}).PID.to_numpy()[s.r7_row.to_numpy()]
    assert [shash(p) for p in pids] == s.subject_hash.tolist()
    if co == 'PETMRI':
        m = pd.read_csv(SRC / 'selected_subjects.csv', dtype=str).drop_duplicates('PID').set_index('PID')
        rows = [dict(pet=m.at[p, 'pet'], organ=m.at[p, 'organ'], tissue=m.at[p, 'tissue'], ratio=float(m.at[p, 'SUV_ratio'])) for p in pids]
    else:
        m = pd.read_csv(CT / 'tables' / '02_subject_matching_report.csv', dtype=str).drop_duplicates('PID').set_index('PID')
        rows = [dict(pet=ct_path(m.at[p, 'pet']), organ=ct_path(m.at[p, 'organ']), tissue=ct_path(m.at[p, 'tissue']),
                     ratio=float(m.at[p, 'SUV_ratio'])) for p in pids]
    return s.subject_hash.tolist(), rows


def glcm_contrast(g, mask):
    """g: integer grey levels (>=1), mask: ROI. Mean (i-j)^2 over ROI-ROI neighbour pairs per direction, averaged over directions."""
    out = []
    for d in DIRS13:
        sl_a = tuple(slice(max(0, -k), g.shape[i] - max(0, k)) for i, k in enumerate(d))
        sl_b = tuple(slice(max(0, k), g.shape[i] - max(0, -k)) for i, k in enumerate(d))
        both = mask[sl_a] & mask[sl_b]
        if both.any():
            diff = g[sl_a][both] - g[sl_b][both]
            out.append(float(np.mean(diff.astype(float) ** 2)))
    return float(np.mean(out)) if out else np.nan


def extract_one(args):
    import nibabel as nib
    from nibabel.processing import resample_from_to
    import spatial_k4000 as sk
    co, h, r = args
    try:
        img = nib.load(r['pet']); pet = img.get_fdata(dtype=np.float32) * r['ratio']
        roi = sk.ROI if co == 'PETMRI' else CT_ROI
        segs = {}
        for src in ['organ', 'tissue']:
            im = nib.load(r[src]); arr = np.rint(np.asanyarray(im.dataobj)).astype(np.int16)
            if im.shape != img.shape or not np.allclose(im.affine, img.affine, atol=1e-4, rtol=0):
                if co == 'PETMRI':
                    raise ValueError('PET/MRI segmentation grid differs from PET')
                arr = np.asanyarray(resample_from_to(nib.Nifti1Image(arr.astype(np.uint8), im.affine), img, order=0).dataobj).astype(np.int16)
            segs[src] = arr
        fin = np.isfinite(pet)
        g = np.floor(np.where(fin, np.maximum(pet, 0), 0) / BIN).astype(np.int32) + 1
        tx, mean, nvox = [], [], []
        for n in NAMES:
            src, labels = roi[n]
            mask = np.isin(segs[src], labels) & fin
            idx = np.argwhere(mask); lo, hi = idx.min(0), idx.max(0) + 1
            bb = tuple(slice(a, b) for a, b in zip(lo, hi))
            tx.append(glcm_contrast(g[bb], mask[bb])); mean.append(float(pet[mask].astype(float).mean())); nvox.append(int(mask.sum()))
        return dict(h=h, tx=tx, mean=mean, nvox=nvox, zooms=[float(z) for z in img.header.get_zooms()[:3]], err=None)
    except Exception as e:   # noqa: BLE001  (message without paths)
        return dict(h=h, err=type(e).__name__)


def extract():
    from concurrent.futures import ProcessPoolExecutor
    OUTD.mkdir(exist_ok=True)
    gate = {}
    for co in ['PETMRI']:   # PET/MRI only (user request)
        hs, rows = manifest(co)
        with ProcessPoolExecutor(int(os.environ.get('R12_WORKERS', '12'))) as ex:
            res = list(ex.map(extract_one, [(co, h, r) for h, r in zip(hs, rows)], chunksize=2))
        bad = [r['h'] for r in res if r['err']]
        assert not bad, f'{co}: extraction failed for {len(bad)} subjects: {bad[:5]}'
        TX = np.array([r['tx'] for r in res]); MEAN = np.array([r['mean'] for r in res])
        F = features(co)
        rel = np.abs(MEAN - F['P2']) / np.abs(F['P2'])
        P4n = [str(x) for x in F['P4_names']]
        SK = F['P4'][:, [P4n.index(f'{n}__skew') for n in NAMES]]; EN = F['P4'][:, [P4n.index(f'{n}__entropy') for n in NAMES]]
        np.savez_compressed(OUTD / f'features_{co}.npz', subject_hash=np.array(hs), SK=SK, EN=EN, TX=TX,
                            SK_names=np.array([f'{n}__skew' for n in NAMES]), EN_names=np.array([f'{n}__entropy' for n in NAMES]),
                            TX_names=np.array([f'{n}__glcm_contrast' for n in NAMES]), voxel_mean=MEAN,
                            nvox=np.array([r['nvox'] for r in res]))
        z = pd.Series([tuple(round(v, 2) for v in r['zooms']) for r in res]).value_counts()
        gate[co] = dict(n=len(res), mean_vs_P2_max_rel=float(rel.max()), passed=bool(rel.max() < 1e-6), TX_nonfinite=int((~np.isfinite(TX)).sum()),
                        voxel_sizes_mm={str(k): int(v) for k, v in z.items()})
        print(co, gate[co], flush=True)
    js(dict(note=__doc__, bin_width_SUV=BIN, directions=DIRS13, gates=gate, created=now(), config_hash=config_hash()), OUTD / 'extract_gates.json')
    assert all(g['passed'] for g in gate.values()), 'voxel SUVmean does not reproduce the cache means'


def matrix(co, fset, target, s, F, R, scanner):
    cov = (['male'] if target == 'age' else ['age', 'male']) + (['scanner_dmi'] if scanner else [])
    C = s[cov].to_numpy(float)
    X = C if fset == 'C0' else np.column_stack([(R[fset] if fset in NEW else F[fset]), C])
    y = s['age' if target == 'age' else 'BMI'].to_numpy(float)
    return X, y, len(cov), np.isfinite(y) & np.isfinite(X).all(1)


def fit_one(t):
    co = t['co']; s = subjects(co); F = features(co); R = np.load(OUTD / f'features_{co}.npz')
    X, y, ncov, ok = matrix(co, t['fset'], t['target'], s, F, R, co == 'PETCT')
    itr, ite = np.asarray(t['train_idx']), np.asarray(t['test_idx'])
    if t['exclude_EX']:
        ex = s.in_EX.to_numpy(); itr = itr[~ex[itr]]; ite = ite[~ex[ite]]
    itr = itr[ok[itr]]; ite = ite[ok[ite]]
    q = t['q'] if t['fset'] != 'C0' else None
    gs = search(t['seed'], q, X.shape[1] - ncov); gs.fit(X[itr], y[itr]); p = gs.predict(X[ite])
    e = np.abs(p - y[ite])
    return dict(key=t['key'], n_train=len(itr), n_test=len(ite), mae=float(e.mean()), max_abs_err=float(e.max()),
                alpha=float(gs.best_params_['ridge__alpha']))


def pool12(fn, tasks):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(int(os.environ.get('R12_WORKERS', '12'))) as ex:
        return list(ex.map(fn, tasks, chunksize=4))


def cv():
    from sklearn.model_selection import RepeatedStratifiedKFold
    assert_locked()
    sets = ['C0', 'P0', 'P0s', 'P2'] + NEW
    fold, mae, gains = [], [], []
    for co, setting, sdir in [('PETMRI', 'B', '03_cv_mri')]:   # PET/MRI only (user request)
        s = subjects(co); lab, _ = s03_cv.strata(co, s)
        splits = list(RepeatedStratifiedKFold(n_splits=CONFIG['cv_folds'], n_repeats=CONFIG['cv_repeats'], random_state=SEED).split(np.zeros(len(s)), lab))
        assert pd.read_csv(RUN / sdir / f'{setting}_splits.csv').n_test.tolist() == [len(b) for _, b in splits]
        J = len(splits)
        for vn, v in VARS.items():
            if co == 'PETCT' and v.get('exclude_EX') and not s.in_EX.any():
                continue
            tasks = [dict(key=(tg, fs, j), co=co, target=tg, fset=fs, seed=SEED + j, train_idx=a, test_idx=b, q=v['q'],
                          exclude_EX=v.get('exclude_EX', False)) for tg in TARGETS for fs in sets for j, (a, b) in enumerate(splits)]
            Rr = {r['key']: r for r in pool12(fit_one, tasks)}
            print(setting, vn, 'fitted', len(Rr), flush=True)
            for tg in TARGETS:
                M = {fs: np.array([Rr[(tg, fs, j)]['mae'] for j in range(J)]) for fs in sets}
                ntr = np.mean([Rr[(tg, 'C0', j)]['n_train'] for j in range(J)]); nte = np.mean([Rr[(tg, 'C0', j)]['n_test'] for j in range(J)])
                q975 = stats.t.ppf(.975, J - 1)
                for fs in sets:
                    fold += [dict(setting=setting, variant=vn, target=tg, feature_set=fs, split=j, mae=M[fs][j],
                                  max_abs_err=Rr[(tg, fs, j)]['max_abs_err'], ridge_alpha=Rr[(tg, fs, j)]['alpha']) for j in range(J)]
                    se = np.sqrt(M[fs].var(ddof=1) * (1 / J + nte / ntr))
                    mae.append(dict(setting=setting, variant=vn, target=tg, feature_set=fs, mae=M[fs].mean(),
                                    mae_ci_low=M[fs].mean() - q975 * se, mae_ci_high=M[fs].mean() + q975 * se, fold_mae_max=M[fs].max()))
                G = []
                for code, (x, r) in COMP.items():
                    d = M[r] - M[x]; m, lo, hi, p = nb_ttest(d, ntr, nte)
                    G.append(dict(setting=setting, variant=vn, target=tg, comparison=code, set_x=x, set_ref=r, gain=m, gain_ci_low=lo,
                                  gain_ci_high=hi, p=p, primary=code in PRIMARY, n_positive_folds=int((d > 0).sum()), J=J))
                G = pd.DataFrame(G)   # no multiplicity correction (user request)
                gains += G.to_dict('records')
    pd.DataFrame(fold).to_csv(OUTD / 'radiomics_fold_mae.csv', index=False)
    pd.DataFrame(mae).to_csv(OUTD / 'radiomics_mae.csv', index=False)
    pd.DataFrame(gains).to_csv(OUTD / 'radiomics_gains.csv', index=False)
    js(dict(note=__doc__, variants=VARS, comparisons=COMP, primary=PRIMARY, multiplicity='none (user request); nominal P only',
            created=now(), config_hash=config_hash()), OUTD / 'cv_config.json')


if __name__ == '__main__':
    {'extract': extract, 'cv': cv}[sys.argv[1]]()
