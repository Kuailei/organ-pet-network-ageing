"""Figure 3 a, step 1: subject selection (locked rules), per-candidate checks and image preparation.
Writes identity-bearing material ONLY to ../private/. Everything else uses code names (young_1, old_1, ...).
Inputs are read only."""
import os
import sys
import json
import hashlib
import warnings
from pathlib import Path

for _v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_v] = '1'
sys.dont_write_bytecode = True
warnings.filterwarnings('ignore')
import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
import nibabel as nib         # noqa: E402
from scipy import ndimage     # noqa: E402

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
DISC = AGE / 'age_pet_connectomes'
SRC = DISC / 'individual_connectome_results' / 'all_1cd32a1d4672'
S04 = DISC / 'organ_vulnerability_results' / 'organ_vulnerability_6d4b0dce22d3'
SENS = AGE / 'sensitivity_extreme_scans' / 'runs' / '33be5720fd2d'
EXCL = AGE / 'sensitivity_extreme_scans' / 'exclusion_lists'
R8 = AGE / 'R8_fat_mediation' / 'runs' / 'cfedae007c14'
OUT = AGE / 'figure3_final' / 'panel_a'
PRIV = OUT / 'private'
sys.path.insert(0, str(DISC))
import organ_vulnerability as ov   # noqa: E402  frozen distribution() / energy()
import spatial_k4000 as sk          # noqa: E402  frozen ROI definitions (same source as compressed_K4000.npz)

NAMES = ['brain', 'spleen', 'kidney', 'liver', 'stomach', 'pancreas', 'adrenal_glands', 'lung', 'thyroid_gland',
         'intestine', 'heart', 'subcutaneous_fat', 'torso_fat', 'skeletal_muscle', 'vertebrae']
EDGE = ('pancreas', 'skeletal_muscle')
ROI = {n: sk.ROI[n] for n in EDGE}           # pancreas: organ [6]; skeletal_muscle: tissue [3]
THYROID, FEMUR = 11, 35                      # organ labels (QC_LABEL_MAPS) used only for display cropping

CONFIG = dict(
    panel='Figure 3 a: pancreas-skeletal muscle edge in a younger and an older participant',
    edge='pancreas__skeletal_muscle (E7 Figure 1 edge_index 67)', roi=ROI,
    sample='Stage 04 analysis_subjects (870) minus E7 list minus EX list (PET/MRI)',
    windows=dict(young=[35, 40], old=[70, 76], inclusive=True),
    sex='same sex for both; the more frequent sex in the older window (after exclusions and the BMI cap)',
    bmi_cap=dict(base=25.0, relaxed=27.0,
                 note='the prompt only states the relaxation to 27; base cap 25 (upper limit of normal weight) assumed'),
    relaxation='if a window has < 8 eligible people: 1) widen that window by 2 y on each side; 2) BMI cap 27; recorded',
    older_fattening=('older candidates restricted to pancreatic fat-like infiltration: R8 Dixon pancreas FF (QC-passed, 1-voxel erosion, '
                     'median) >= median FF of the older window pool; candidates without FF are not eligible'),
    representativeness='window median of W (whole window pool); rank by |W - median|; rank 1 = primary, ranks 2-4 = alternates',
    direction_check='W_old - W_young > 0 expected (report only, never reselect)',
    allowed_skip=['PET-mask misregistration: more than half of the pancreas contour outside the uptake',
                  'mask clearly wrong on the displayed slice (e.g. pancreas on stomach or bowel)',
                  'truncation: pancreas level outside the field of view'],
    checks=dict(grid='mask and SUV volumes same shape and affine', mean='voxel mean vs cache weighted mean, relative diff < 1%',
                ED='frozen energy() from the cache; |exp(-ED) - W(all_connectomes)| < 1e-10'),
    render=dict(coronal='10 mm AP slab centred on the pancreas centroid, exact partial-voxel weights, mean SUV (no MIP)',
                contour='slab-weighted mask fraction >= 0.5, skimage find_contours at 0.5 after 1 mm resampling',
                crop='top = superior edge of the thyroid mask + 20 mm (no head/face); bottom = mid-femur level; left-right body extent + 10 mm; '
                     'outside the body (union of all labels and smoothed PET > 0.03 SUV, holes filled per axial slice) set to white',
                window=[0, 5], display='inverted grey, 1 mm isotropic (linear), radiological orientation (patient right on viewer left)',
                axial='single axial slice through the pancreas centroid, same window and contours'),
    kde='weighted Gaussian KDE, weighted Silverman bandwidth 0.9 min(sd, IQR/1.34) n_eff^-1/5, n_eff = (sum w)^2 / sum w^2; '
        'x from 0 to max P99.5 of the four distributions rounded up to 0.5',
)
CONFIG_HASH = hashlib.sha256(json.dumps(CONFIG, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ------------------------------------------------------------------------------------------------ data
def subject_pool():
    s = pd.read_csv(S04 / 'analysis_subjects.csv', dtype={'PID': str})
    e7 = set(pd.read_csv(EXCL / 'E7.csv', dtype={'PID': str}).PID)
    ex = pd.read_csv(EXCL / 'EX.csv', dtype={'PID': str}); ex = set(ex.PID[ex.cohort == 'PETMRI'])
    s = s[~s.PID.isin(e7 | ex)].copy()
    with np.load(SRC / 'all_connectomes.npz') as z:
        assert list(z['roi_names'].astype(str)) == NAMES
        idx = {p: k for k, p in enumerate(z['PID'].astype(str))}
        A = z['adjacency'] if 'adjacency' in z.files else z['W']
        i, j = NAMES.index(EDGE[0]), NAMES.index(EDGE[1])
        s['W'] = [float(A[idx[p]][i, j]) for p in s.PID]
    ff = pd.read_csv(R8 / '03_qc' / 'mediator_PETMRI_dixon_ff_e1.csv', dtype={'PID': str}).set_index('PID')
    s['pancreas_ff'] = s.PID.map(ff.pancreas)
    man = pd.read_csv(SRC / 'manifest.csv', dtype={'PID': str}).drop_duplicates('PID').set_index('PID')
    for c in ['pet', 'organ', 'tissue', 'SUV_ratio']:
        s[c] = s.PID.map(man[c])
    gp = pd.read_csv(SENS / '02_fig1_edge_gam' / 'E7' / 'gam_predictions.csv')
    ge = pd.read_csv(SENS / '02_fig1_edge_gam' / 'E7' / 'edge_age_effects_gam.csv')
    ei = int(ge[(ge.roi_i == EDGE[0]) & (ge.roi_j == EDGE[1])].edge_index.iloc[0])
    g = gp[gp.edge_index == ei].sort_values('age')
    s['gam_fit'] = np.interp(s.age, g.age, g.predicted)
    return s


def window(s, lo, hi, sex, cap):
    return s[(s.age >= lo) & (s.age <= hi) & (s.gender == sex) & (s.BMI <= cap)]


def select(s):
    log = []
    W0 = CONFIG['windows']
    base = CONFIG['bmi_cap']['base']
    o = s[(s.age >= W0['old'][0]) & (s.age <= W0['old'][1]) & (s.BMI <= base)]
    vc = o.gender.value_counts()
    sex = vc.idxmax()
    log.append(f'older window {W0["old"]} after exclusions and BMI <= {base}: sex counts {vc.to_dict()} -> sex {sex}')
    out = {}
    for grp in ['young', 'old']:
        lo, hi = W0[grp]; cap = base
        pool = window(s, lo, hi, sex, cap)
        steps = []
        if len(pool) < 8:
            lo, hi = lo - 2, hi + 2; pool = window(s, lo, hi, sex, cap); steps.append(f'window widened to {lo}-{hi} (n = {len(pool)})')
        if len(pool) < 8:
            cap = CONFIG['bmi_cap']['relaxed']; pool = window(s, lo, hi, sex, cap); steps.append(f'BMI cap {cap} (n = {len(pool)})')
        med = float(pool.W.median())
        pool = pool.assign(window_median=med, window_pct=pool.W.rank(pct=True, method='average') * 100, dist=(pool.W - med).abs())
        cand = pool
        if grp == 'old':
            fmed = float(pool.pancreas_ff.median())
            cand = pool[pool.pancreas_ff.notna() & (pool.pancreas_ff >= fmed)]
            steps.append(f'pancreatic fattening filter: Dixon FF >= window median {fmed:.2f}% ({len(cand)} of {len(pool)}; '
                         f'{int(pool.pancreas_ff.isna().sum())} without FF)')
        cand = cand.sort_values(['dist', 'age']).head(4).copy()
        cand['code'] = [f'{grp}_{k + 1}' for k in range(len(cand))]
        cand['window'] = f'{lo}–{hi} y'; cand['bmi_cap'] = cap
        out[grp] = dict(pool=pool, cand=cand, lo=lo, hi=hi, cap=cap, n_pool=len(pool), steps=steps, median=med)
        log.append(f'{grp}: window {lo}-{hi}, BMI <= {cap}, n = {len(pool)}; median W {med:.4f}; ' + ('; '.join(steps) or 'no relaxation'))
    return sex, out, log


# ------------------------------------------------------------------------------------------------ checks and images
def load_volumes(r):
    img = nib.load(r.pet)
    org, tis = nib.load(r.organ), nib.load(r.tissue)
    grid_ok = all(im.shape == img.shape and np.allclose(im.affine, img.affine, atol=1e-4, rtol=0) for im in (org, tis))
    c = lambda im: nib.as_closest_canonical(im)   # noqa: E731  RAS+
    pet = c(img).get_fdata(dtype=np.float32) * float(r.SUV_ratio)
    O = np.rint(c(org).get_fdata(dtype=np.float32)).astype(np.int16)
    T = np.rint(c(tis).get_fdata(dtype=np.float32)).astype(np.int16)
    zooms = np.array(c(img).header.get_zooms()[:3], float)
    assert nib.aff2axcodes(c(img).affine) == ('R', 'A', 'S')
    return pet, O, T, zooms, grid_ok


def masks(O, T):
    seg = dict(organ=O, tissue=T)
    return {n: np.isin(seg[src], lab) for n, (src, lab) in ROI.items()}


def cache(pid):
    with np.load(SRC / 'subjects' / pid / 'compressed_K4000.npz') as z:
        return {n: (z[n + '__suv'].astype(float), z[n + '__weight'].astype(float)) for n in NAMES}


def checks(r, pet, M, grid_ok, C):
    out = dict(grid_consistent=bool(grid_ok))
    for n in EDGE:
        v = pet[M[n] & np.isfinite(pet)]
        x, w = C[n]
        cm = float(np.average(x, weights=w))
        out[f'{n}_voxel_mean'] = float(v.mean()); out[f'{n}_cache_mean'] = cm
        out[f'{n}_mean_rel_diff'] = abs(float(v.mean()) - cm) / cm
    a, b = ov.distribution(*C[EDGE[0]]), ov.distribution(*C[EDGE[1]])
    ed = float(ov.energy(a, b))
    out.update(ED=ed, W_from_cache=float(np.exp(-ed)), W_stored=float(r.W), W_abs_diff=abs(float(np.exp(-ed)) - float(r.W)))
    out['pass'] = bool(grid_ok and out['W_abs_diff'] < 1e-10 and all(out[f'{n}_mean_rel_diff'] < 0.01 for n in EDGE))
    return out


def body_mask(O, T, pet):
    """Union of all labels and smoothed PET > 0.03 SUV, closed, holes filled per axial slice, largest 3D components kept."""
    sm = ndimage.gaussian_filter(np.nan_to_num(pet), 1.0)
    b = (O > 0) | (T > 0) | (sm > 0.03)
    b = ndimage.binary_closing(b, iterations=2)
    for k in range(b.shape[2]):
        b[:, :, k] = ndimage.binary_fill_holes(b[:, :, k])
    lab, n = ndimage.label(b)
    if n > 1:
        sz = ndimage.sum(b, lab, range(1, n + 1))
        b = np.isin(lab, 1 + np.flatnonzero(sz >= 0.01 * sz.max()))
    return b


def slab_weights(n, centre_mm, dy, half=5.0):
    """Exact overlap of each voxel [y_k - dy/2, y_k + dy/2] (y_k = k*dy) with [c - half, c + half], divided by dy."""
    y = np.arange(n) * dy
    lo = np.maximum(y - dy / 2, centre_mm - half); hi = np.minimum(y + dy / 2, centre_mm + half)
    return np.clip(hi - lo, 0, None) / dy


def to_mm(a, sp, order):
    return ndimage.zoom(a, (sp[0], sp[1]), order=order, prefilter=False) if order > 1 else ndimage.zoom(a, (sp[0], sp[1]), order=order)


def prepare(r):
    pet, O, T, zm, grid_ok = load_volumes(r)
    M = masks(O, T)
    C = cache(r.PID)
    chk = checks(r, pet, M, grid_ok, C)
    B = body_mask(O, T, pet)
    pc = np.argwhere(M['pancreas']).mean(0)                     # voxel centroid (x, y, z)
    pet = np.where(np.isfinite(pet), pet, 0)
    # ---------------- coronal 10 mm slab (mean SUV)
    w = slab_weights(pet.shape[1], pc[1] * zm[1], zm[1]); sw = w.sum()
    S = np.tensordot(pet, w, axes=([1], [0])) / sw              # (x, z)
    fr = {n: np.tensordot(M[n].astype(float), w, axes=([1], [0])) / sw for n in EDGE}
    fb = np.tensordot(B.astype(float), w, axes=([1], [0])) / sw
    # crop limits (voxel indices on z)
    zt = np.flatnonzero((O == THYROID).any((0, 1))); zf = np.flatnonzero((O == FEMUR).any((0, 1)))
    ztop = min(pet.shape[2] - 1, int(np.floor(zt.max() + 20 / zm[2]))) if len(zt) else pet.shape[2] - 1
    zbot = int(round((zf.min() + zf.max()) / 2)) if len(zf) else 0
    xb = np.flatnonzero((fb >= .5)[:, zbot:ztop + 1].any(1))
    x0, x1 = max(0, xb.min() - int(np.ceil(10 / zm[0]))), min(pet.shape[0] - 1, xb.max() + int(np.ceil(10 / zm[0])))
    crop = lambda a: a[x0:x1 + 1, zbot:ztop + 1]                # noqa: E731
    # display orientation: rows superior->inferior, columns patient right->left (radiological)
    disp = lambda a: crop(a)[::-1, ::-1].T                       # noqa: E731  (x,z) -> (z_desc, x_desc)
    sp_c = (zm[2], zm[0])
    cor = dict(suv=to_mm(disp(S), sp_c, 1), body=to_mm(disp(fb), sp_c, 1), **{n: to_mm(disp(fr[n]), sp_c, 1) for n in EDGE})
    cor['suv'] = np.where(cor['body'] >= .5, cor['suv'], np.nan)
    # ---------------- axial single slice through the centroid
    kz = int(round(pc[2]))
    ax_s, ax_b = pet[:, :, kz], B[:, :, kz].astype(float)
    bx = np.flatnonzero(ax_b.any(1)); by = np.flatnonzero(ax_b.any(0))
    m = lambda n: int(np.ceil(10 / zm[n]))                       # noqa: E731
    ax0, ax1 = max(0, bx.min() - m(0)), min(pet.shape[0] - 1, bx.max() + m(0))
    ay0, ay1 = max(0, by.min() - m(1)), min(pet.shape[1] - 1, by.max() + m(1))
    adisp = lambda a: a[ax0:ax1 + 1, ay0:ay1 + 1][::-1, ::-1].T   # noqa: E731  rows anterior->posterior, cols right->left
    sp_a = (zm[1], zm[0])
    axl = dict(suv=to_mm(adisp(ax_s), sp_a, 1), body=to_mm(adisp(ax_b), sp_a, 1),
               **{n: to_mm(adisp(M[n][:, :, kz].astype(float)), sp_a, 1) for n in EDGE})
    axl['suv'] = np.where(axl['body'] >= .5, axl['suv'], np.nan)
    # QC numbers for the skip rules
    pz = M['pancreas']
    qc = dict(pancreas_in_fov=bool(0 < pc[2] < pet.shape[2] - 1),
              pancreas_voxels=int(pz.sum()), pancreas_suv_median=float(np.median(pet[pz])),
              pancreas_frac_below_half_liver=float((pet[pz] < 0.5 * np.median(pet[np.isin(O, [4])])).mean()),
              crop=dict(top_from='thyroid + 20 mm' if len(zt) else 'FOV top', bottom_from='mid femur' if len(zf) else 'FOV bottom'),
              voxel_mm=zm.tolist(), slab_voxel_weights=w[w > 0].round(3).tolist())
    return chk, qc, cor, axl, {n: C[n] for n in EDGE}


def main():
    PRIV.mkdir(exist_ok=True)
    s = subject_pool()
    sex, sel, log = select(s)
    rows, prep = [], {}
    for grp in ['young', 'old']:
        for r in sel[grp]['cand'].itertuples():
            chk, qc, cor, axl, dist = prepare(r)
            prep[r.code] = dict(cor=cor, axl=axl, dist=dist)
            rows.append(dict(code=r.code, PID=r.PID, group=grp, age=int(r.age), window=r.window, sex=r.gender, BMI=float(r.BMI),
                             W=float(r.W), window_median=float(r.window_median), window_pct=float(r.window_pct), gam_fit=float(r.gam_fit),
                             pancreas_ff=float(r.pancreas_ff) if pd.notna(r.pancreas_ff) else np.nan, bmi_cap=r.bmi_cap,
                             n_window=sel[grp]['n_pool'], **{k: v for k, v in chk.items()}, qc=json.dumps(qc)))
            print(r.code, 'checks pass' if chk['pass'] else 'CHECK FAILED', flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(PRIV / 'code_to_PID_and_checks.csv', index=False)     # identity: private only
    np.savez_compressed(PRIV / 'prepared_arrays.npz', **{f'{c}__{v}__{k}': a for c, d in prep.items() for v in ['cor', 'axl']
                                                         for k, a in d[v].items()},
                        **{f'{c}__dist__{n}__{q}': d['dist'][n][i] for c, d in prep.items() for n in EDGE for i, q in enumerate(['x', 'w'])})
    # window-level summaries without identity
    W = {g: dict(window=f"{sel[g]['lo']}–{sel[g]['hi']} y", n=sel[g]['n_pool'], bmi_cap=sel[g]['cap'], median_W=sel[g]['median'],
                 steps=sel[g]['steps'], ff_median=float(sel[g]['pool'].pancreas_ff.median()),
                 W_q25=float(sel[g]['pool'].W.quantile(.25)), W_q75=float(sel[g]['pool'].W.quantile(.75))) for g in sel}
    json.dump(dict(config=CONFIG, config_hash=CONFIG_HASH, sex=sex, windows=W, log=log), open(PRIV / 'selection_state.json', 'w'),
              indent=2, ensure_ascii=False, default=str)
    print('\n'.join(log)); print('config_hash', CONFIG_HASH)


if __name__ == '__main__':
    main()
