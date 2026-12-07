"""Stage 01: Dixon fat fraction per subject x organ in MR space (erosion 0 / 1 / 2), z-band fat-water swap check, QC images (20)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r8_common import *  # noqa
import nibabel as nib
from scipy import ndimage
from concurrent.futures import ProcessPoolExecutor

D1 = RUN / '01_dixon_ff'
STRUCT = ndimage.generate_binary_structure(3, 1)
CACHE_V = 'r8_ff_v1'
QC_ORGANS = ['pancreas', 'liver', 'skeletal_muscle', 'vertebrae']


def roi_mask(segs, n):
    src, lab = MR_ROI[n]
    return np.isin(segs[src], lab) if lab else None


def erode(mask, it):
    if it == 0 or not mask.any():
        return mask
    idx = np.argwhere(mask); lo = np.maximum(idx.min(0) - 2, 0); hi = idx.max(0) + 3
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    out = np.zeros_like(mask)
    out[sl] = ndimage.binary_erosion(mask[sl], structure=STRUCT, iterations=it)
    return out


def stats(v):
    v = v[np.isfinite(v)]
    if len(v) < CONFIG['dixon']['erosion']['min_voxels']:
        return dict(median=np.nan, mean=np.nan, p25=np.nan, p75=np.nan, n_valid=len(v))
    p25, med, p75 = np.percentile(v, [25, 50, 75])
    return dict(median=float(med), mean=float(v.mean()), p25=float(p25), p75=float(p75), n_valid=len(v))


def qc_png(pid, ff, segs, zooms, f):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8, 7))
    cols = dict(pancreas='#00FFFF', liver='#FFD700', skeletal_muscle='#FF4040', vertebrae='#7CFC00')
    for ax, center in zip(axes, ['pancreas', 'vertebrae']):
        m = roi_mask(segs, center)
        y = int(np.round(np.argwhere(m)[:, 1].mean())) if m.any() else ff.shape[1] // 2
        ax.imshow(np.nan_to_num(ff[:, y, :]).T, cmap='gray', vmin=0, vmax=100, origin='lower', aspect=zooms[2] / zooms[0])
        for n in QC_ORGANS:
            mm = roi_mask(segs, n)[:, y, :].T
            if mm.any():
                ax.contour(mm, levels=[.5], colors=cols[n], linewidths=.6)
        ax.set_title(f'coronal y={y} (through {center})', fontsize=8); ax.axis('off')
    fig.suptitle(f'{pid}  Dixon FF 0-100%  cyan pancreas, yellow liver, red muscle, green vertebrae', fontsize=8)
    fig.savefig(f, dpi=110, bbox_inches='tight'); plt.close(fig)


def one(args):
    pid, water, fat, organ, tissue, do_png = args
    out = D1 / 'cache' / f'{pid}.csv'
    if out.exists() and (not do_png or (RUN / '03_qc' / 'ff_png' / f'{pid}.png').exists()):
        return str(out)
    wi, fi = nib.load(water), nib.load(fat)
    w = np.asanyarray(wi.dataobj).astype(np.float32); f_ = np.asanyarray(fi.dataobj).astype(np.float32)
    den = w + f_
    ff = np.full(den.shape, np.nan, np.float32); ok = den > 0
    ff[ok] = np.clip(f_[ok] / den[ok], 0, 1) * 100
    del w, f_, den, ok
    segs = {'organ': np.rint(np.asanyarray(nib.load(organ).dataobj)).astype(np.uint8),
            'tissue': np.rint(np.asanyarray(nib.load(tissue).dataobj)).astype(np.uint8)}
    # z-band fat-water swap check on subcutaneous fat (erosion 1); voxels in swapped bands are removed from every organ (local swap)
    sat = erode(segs['tissue'] == 1, 1)
    zw = nib.affines.apply_affine(wi.affine, np.c_[np.zeros(wi.shape[2]), np.zeros(wi.shape[2]), np.arange(wi.shape[2])])[:, 2]
    k = np.argwhere(sat); zz = zw[k[:, 2]]; v = ff[sat]
    z0 = float(zz.min()) if len(zz) else 0.0
    band = np.floor((zz - z0) / 100).astype(int) if len(zz) else np.array([], int)
    bands = []
    for b in np.unique(band):
        s_ = (band == b) & np.isfinite(v)
        if s_.sum() >= 2000:
            bands.append(dict(band=int(b), z_from=z0 + 100 * b, n=int(s_.sum()), median=float(np.median(v[s_])), swapped=bool(np.median(v[s_]) < 50)))
    swapped_slices = np.zeros(wi.shape[2], bool)
    for b in bands:
        if b['swapped']:
            swapped_slices |= (zw >= b['z_from']) & (zw < b['z_from'] + 100)
    ff_raw_nan = np.isnan(ff)
    ff[:, :, swapped_slices] = np.nan
    del sat, k, zz, v
    rows = []
    for n in NAMES:
        m = roi_mask(segs, n)
        if m is None:
            for e in (0, 1, 2):
                rows.append(dict(PID=pid, organ=n, erosion=e, n_before=0, n_after=0, n_swap_removed=0, median=np.nan, mean=np.nan, p25=np.nan,
                                 p75=np.nan, n_valid=0, note='no MR label'))
            continue
        nb = int(m.sum())
        for e in (0, 1, 2):
            me = erode(m, e)
            rows.append(dict(PID=pid, organ=n, erosion=e, n_before=nb, n_after=int(me.sum()),
                             n_swap_removed=int((me[:, :, swapped_slices] & ~ff_raw_nan[:, :, swapped_slices]).sum()), **stats(ff[me]), note=''))
    t = pd.DataFrame(rows)
    t['bands_json'] = json.dumps(bands)
    if do_png:
        (RUN / '03_qc' / 'ff_png').mkdir(parents=True, exist_ok=True)
        qc_png(pid, ff, segs, wi.header.get_zooms()[:3], RUN / '03_qc' / 'ff_png' / f'{pid}.png')
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp'); t.to_csv(tmp, index=False); tmp.rename(out)
    return str(out)


def main():
    (D1 / 'cache').mkdir(parents=True, exist_ok=True)
    s = subjects('PETMRI'); s = s[s.status == 'ok']
    rng = np.random.default_rng(20261116)
    png = set(rng.choice(s.PID, min(20, len(s)), replace=False))
    jobs = [(r.PID, r.water, r.fat, r.organ_seg, r.tissue_seg, r.PID in png) for r in s.itertuples()]
    # memory: ~2.5 GB per worker
    with ProcessPoolExecutor(min(WORKERS, 12)) as ex:
        for k, _ in enumerate(ex.map(one, jobs, chunksize=1)):
            if k % 50 == 0:
                print('ff', k, '/', len(jobs), flush=True)
    t = pd.concat([pd.read_csv(D1 / 'cache' / f'{p}.csv') for p in s.PID])
    t.drop(columns='bands_json').to_csv(D1 / 'ff_long.csv', index=False)
    t[['PID', 'bands_json']].drop_duplicates('PID').to_csv(D1 / 'sat_zbands.csv', index=False)
    print(t[t.erosion == 1].groupby('organ')['median'].describe().round(1).to_string(), flush=True)
    mark('01_dixon_ff', dict(n=int(t.PID.nunique())))


if __name__ == '__main__':
    main()
