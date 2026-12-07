"""Step 2 (PLAN.md v2 §3 branch B): blood pool and organ PET distributions in raw image units (ratio organ / aorta is
independent of the SUV conversion). Organ masks as in the network build (CT segmentation -> PET grid, nearest neighbour,
CT_ROI label unions, no erosion). Blood pool as R10: aorta (52) / inferior vena cava (63) voxels >= 6 mm from the ROI surface
(Euclidean distance with the PET voxel spacing), median. Cohorts: HFrEF 122, NICMS 62, healthy PET/CT 220 (sensitivity 7).
Output results/bloodpool.csv (one row per subject; organ mean and P5..P95 / aorta core median)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa
import nibabel as nib
from nibabel.processing import resample_from_to
from scipy import ndimage
from concurrent.futures import ProcessPoolExecutor
CORE_MM = 6.0; PCT = list(range(5, 100, 5))


def to_pet(path, img):
    s = nib.load(path); a = np.rint(np.asanyarray(s.dataobj)).astype(np.uint8)
    c = nib.Nifti1Image(a, s.affine)
    if a.shape == img.shape and np.allclose(s.affine, img.affine, atol=1e-4, rtol=0):
        return a
    return np.asanyarray(resample_from_to(c, img, order=0).dataobj)


def one(r):
    try:
        img = nib.load(r['pet']); pet = img.get_fdata(dtype=np.float32); zoom = img.header.get_zooms()[:3]
        seg = {k: to_pet(r[k], img) for k in ('organ', 'tissue')}
        out = dict(id=r['id'], cohort=r['cohort'])
        for name, lab in VESSEL.items():
            m = seg['organ'] == lab; out[f'{name}_n_all'] = int(m.sum())
            if m.any():
                core = m & (ndimage.distance_transform_edt(m, sampling=zoom) >= CORE_MM)
                v = pet[core & np.isfinite(pet)]; out[f'{name}_n_core'] = int(v.size)
                if v.size:
                    out[f'{name}_median'] = float(np.median(v))
        for n in NAMES:
            src, lab = CT_ROI[n]; v = pet[np.isin(seg[src], lab) & np.isfinite(pet)]
            out[f'{n}_n'] = int(v.size)
            if v.size >= 20:
                out[f'{n}_mean'] = float(v.mean())
                for p, q in zip(PCT, np.percentile(v, PCT)):
                    out[f'{n}_P{p}'] = float(q)
        return out
    except Exception as ex:
        return dict(id=r['id'], cohort=r['cohort'], error=repr(ex))


if __name__ == '__main__':
    T = pd.concat([hf_table(), nicms_table(), healthy_table()], ignore_index=True)
    with ProcessPoolExecutor(24) as ex:
        res = list(ex.map(one, T.to_dict('records'), chunksize=2))
    B = pd.DataFrame(res)
    if 'error' in B:
        print('errors:'); print(B[B.error.notna()][['id', 'cohort', 'error']].to_string())
    B = public(T).merge(B, on=['id', 'cohort'])
    B.to_csv(RS / 'bloodpool.csv', index=False)
    print(B.groupby('cohort')[['aorta_n_core', 'vena_cava_n_core']].describe().round(0).T.to_string())
    print('aorta core < 100:', B[B.aorta_n_core.fillna(0) < 100][['id', 'cohort', 'aorta_n_core']].to_string())
