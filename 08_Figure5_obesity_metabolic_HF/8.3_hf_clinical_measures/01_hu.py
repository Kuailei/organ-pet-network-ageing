"""Step 1 (PLAN.md v2 §3 branch A): CT HU per subject x organ for HFrEF (122) and NICMS (62), identical to R8 s02_hu.py
(erosion 0/1/2 with 3D 6-connectivity; vertebrae erosion +1 and window -250..1000; other organs -250..250; >= 50 voxels).
Healthy PET/CT HU are taken unchanged from R8 02_ct_hu/hu_long.csv. Output results/hu_long.csv, results/hu_qc.csv."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa
import nibabel as nib
from scipy import ndimage
from concurrent.futures import ProcessPoolExecutor
STRUCT = ndimage.generate_binary_structure(3, 1)


def erode(mask, it):                     # R8 s01_ff.erode
    if it == 0 or not mask.any():
        return mask
    idx = np.argwhere(mask); lo = np.maximum(idx.min(0) - 2, 0); hi = idx.max(0) + 3
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    out = np.zeros_like(mask)
    out[sl] = ndimage.binary_erosion(mask[sl], structure=STRUCT, iterations=it)
    return out


def one(r):
    try:
        ct = nib.load(r['ct']); hu = np.asanyarray(ct.dataobj).astype(np.float32)
        segs = {}
        for k in ('organ', 'tissue'):
            im = nib.load(r[k]); segs[k] = np.rint(np.asanyarray(im.dataobj)).astype(np.uint8)
            assert segs[k].shape == hu.shape and np.allclose(im.affine, ct.affine, atol=1e-3), f'{k} grid differs from CT'
        rows = []
        for n in NAMES:
            src, lab = CT_ROI[n]; m = np.isin(segs[src], lab); nb = int(m.sum())
            lo, hi = CT_CFG['vert_window'] if n == 'vertebrae' else CT_CFG['window']
            for e in (0, 1, 2):
                ee = e + CT_CFG['vert_offset'] if n == 'vertebrae' else e
                me = erode(m, ee); v = hu[me]; n_all = len(v); v = v[(v >= lo) & (v <= hi)]
                d = dict(id=r['id'], cohort=r['cohort'], organ=n, erosion=e, erosion_voxels=ee, n_before=nb, n_after=int(me.sum()),
                         n_in_window=len(v), frac_in_window=len(v) / n_all if n_all else np.nan)
                if len(v) >= CT_CFG['min_voxels']:
                    p25, med, p75 = np.percentile(v, [25, 50, 75]); d.update(median=float(med), mean=float(v.mean()), p25=float(p25), p75=float(p75))
                else:
                    d.update(median=np.nan, mean=np.nan, p25=np.nan, p75=np.nan)
                rows.append(d)
        return rows
    except Exception as ex:
        return [dict(id=r['id'], cohort=r['cohort'], error=repr(ex))]


if __name__ == '__main__':
    RS.mkdir(parents=True, exist_ok=True)
    T = pd.concat([hf_table(), nicms_table()], ignore_index=True)
    with ProcessPoolExecutor(16) as ex:
        res = [x for rows in ex.map(one, T.to_dict('records')) for x in rows]
    H = pd.DataFrame(res)
    err = H[H.get('error', pd.Series(index=H.index, dtype=object)).notna()] if 'error' in H else H.iloc[:0]
    print('errors:', len(err)); print(err.to_string()) if len(err) else None
    hl = pd.read_csv(R8 / '02_ct_hu/hu_long.csv', dtype={'PID': str}).rename(columns={'PID': 'id'}); hl['cohort'] = 'healthy_PETCT'; hl['id'] = hl.id.map(healthy_map())
    H = pd.concat([H[H.organ.notna()] if 'organ' in H else H, hl], ignore_index=True)
    H.to_csv(RS / 'hu_long.csv', index=False)
    q = H[(H.erosion == 1) & (H.organ == 'liver')][['id', 'cohort', 'median']].rename(columns={'median': 'liver_HU'})
    q['qc_liver_HU_out_of_range'] = (q.liver_HU > 100) | (q.liver_HU < -100)
    q.to_csv(RS / 'hu_qc.csv', index=False)
    print(q.groupby('cohort').qc_liver_HU_out_of_range.sum())
    print(H[H.erosion == 1].groupby(['organ', 'cohort'])['median'].count().unstack().to_string())
