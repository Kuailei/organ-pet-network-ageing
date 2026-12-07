"""Amendment 2 (re-segmentation of the 11 geometry-corrected patients): copy of code/build_anzhen_connectomes.py.
Changes: segmentations from amendment2_reseg/seg/<AZ_ID>/ (TotalSegmentator 2.0.5 on the corrected CT, so they are already in the
corrected geometry and no further affine flip is applied: GEOM_FIX = empty); outputs to amendment2_reseg/subjects; only the 11 IDs.
Original doc follows.
Anzhen HFrEF individual connectomes with the frozen PET/CT external-validation pipeline.

Identical to age2_pet_connectomes/06_petct_external_validation.py::process_subject (CT_ROI label unions, SUV = PET x
SUV_ratio, CT segmentation authoritative with nearest-neighbour resampling to the PET grid, frozen spatial_k4000.compress
with K = 4000 and frozen ALGO, conservation asserts, ED via frozen ed_sorted, W = exp(-ED)), with two documented
differences (locked Addendum 1):
  * a node with < 20 voxels is recorded as missing instead of failing the subject (R1 01_images.py rule); the brain node is
    not built (outside the whole-body field in most patients; not used by the amended analysis);
  * 11 patients get the DICOM-verified CT affine (z step sign corrected, origin kept) before resampling.
Resumable: a subject is skipped when complete.json carries the identical fingerprint. Usage: build_anzhen_connectomes.py [--workers 3] [--ids AZ001,...]
"""
import os, sys, json, time, hashlib, argparse, traceback, warnings
from pathlib import Path
sys.dont_write_bytecode = True
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(v, '1')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, nibabel as nib
from nibabel.processing import resample_from_to
from concurrent.futures import ProcessPoolExecutor, as_completed

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
DISC = AGE / 'age_pet_connectomes'
AZ = AGE / 'anzhen_hf_122'
OUT = AGE / 'figure5_bmi_hf'
A2 = OUT / 'amendment2_reseg'; SUBJ = A2 / 'subjects'
sys.path.insert(0, str(DISC))
import spatial_k4000 as frozen  # noqa: E402  frozen ALGO / compress / distribution / ed_sorted

CT_ROI = {'brain': ('organ', [90]), 'spleen': ('organ', [1]), 'kidney': ('organ', [2, 3]), 'liver': ('organ', [5]),
          'stomach': ('organ', [6]), 'pancreas': ('organ', [7]), 'adrenal_glands': ('organ', [8, 9]),
          'lung': ('organ', [10, 11, 12, 13, 14]), 'thyroid_gland': ('organ', [17]), 'intestine': ('organ', [18, 19, 20]),
          'heart': ('organ', [51]), 'subcutaneous_fat': ('tissue', [1]), 'torso_fat': ('tissue', [2]),
          'skeletal_muscle': ('tissue', [3]), 'vertebrae': ('organ', list(range(26, 51)))}   # = 06 script CT_ROI
NAMES = list(CT_ROI)
SKIP = {'brain'}
K, MIN_VOX = 4000, 20
RESEG = ['AZ025', 'AZ030', 'AZ033', 'AZ034', 'AZ048', 'AZ064', 'AZ065', 'AZ086', 'AZ095', 'AZ098', 'AZ109']
GEOM_FIX = set()   # new segmentations were made on the corrected CT
SEGF = {'organ': 'organ/CT_WB_seg_seg.nii.gz', 'tissue': 'tissue/CT_WB_tissue_tissue.nii.gz'}
VERSION = 1


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def mip(pet, az):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    m = pet.max(axis=1).T[::-1]   # coronal MIP (x vs z), head up
    fig = plt.figure(figsize=(2.2, 4.4))
    ax = fig.add_axes([0, 0, 1, 0.95]); ax.imshow(m, cmap='gray_r', vmin=0, vmax=8, aspect='auto'); ax.axis('off')
    fig.text(0.5, 0.97, f'{az}  SUV 0–8', ha='center', fontsize=7)
    (A2 / 'qc').mkdir(exist_ok=True); fig.savefig(A2 / 'qc' / f'{az}_mip.png', dpi=120); plt.close(fig)


def process(r):
    az = r['AZ_ID']; dest = SUBJ / az; dest.mkdir(parents=True, exist_ok=True)
    files = {k: AZ / 'nifti' / r['folder'] / 'PET_WB.nii.gz' if k == 'pet' else A2 / 'seg' / az / SEGF[k] for k in ['pet', 'organ', 'tissue']}
    fp = hashlib.sha256(json.dumps(dict(files=[(str(v), v.stat().st_size, v.stat().st_mtime_ns) for v in files.values()],
                                        ratio=r['SUV_ratio'], roi=CT_ROI, skip=sorted(SKIP), algo=frozen.ALGO, K=K,
                                        geom_fix=az in GEOM_FIX, source_sha=sha(DISC / 'spatial_k4000.py'), version=VERSION),
                                   sort_keys=True).encode()).hexdigest()
    if (dest / 'complete.json').exists() and json.loads((dest / 'complete.json').read_text()).get('fingerprint') == fp \
            and (dest / 'connectome.npz').exists():
        return dict(AZ_ID=az, status='cached')
    t0 = time.time()
    try:
        img = nib.load(str(files['pet'])); ratio = float(r['SUV_ratio']); assert np.isfinite(ratio) and ratio > 0
        pet = img.get_fdata(dtype=np.float32) * ratio; assert pet.ndim == 3
        mip(pet, az)
        vv = abs(np.linalg.det(img.affine[:3, :3])) / 1000
        dists, saved, means, qc, grids = {}, {}, {}, [], []
        for source in ['organ', 'tissue']:
            segim = nib.load(str(files[source])); arr = np.asanyarray(segim.dataobj); aff = segim.affine.copy()
            assert np.isfinite(arr).all() and np.allclose(arr, np.rint(arr), atol=1e-4)
            assert set(np.unique(arr)).issubset(set(range(118)) if source == 'organ' else {0, 1, 2, 3})
            if az in GEOM_FIX:
                aff[2, 2] = -aff[2, 2]   # DICOM-verified: first slice at the cranial end, z step negative
            compact = nib.Nifti1Image(arr.astype(np.uint8), aff)
            resampled = segim.shape != img.shape or not np.allclose(aff, img.affine, atol=1e-4, rtol=0)
            seg = np.asanyarray(resample_from_to(compact, img, order=0).dataobj) if resampled else arr
            grids.append(dict(source=source, original_shape=list(segim.shape), PET_shape=list(img.shape), resampled=resampled,
                              interpolation='nearest neighbour', geometry_fix=az in GEOM_FIX, source_affine=aff.tolist(), PET_affine=img.affine.tolist()))
            del arr, compact
            for name, (src, labels) in CT_ROI.items():
                if src != source:
                    continue
                mask = np.isin(seg, labels); valid = mask & np.isfinite(pet); x = pet[valid].astype(float); n = len(x)
                row = dict(roi=name, n_mask=int(mask.sum()), n_raw=n, n_nonfinite=int(mask.sum() - n), volume_ml=int(mask.sum()) * vv)
                if name in SKIP:
                    row.update(status='not_built (amended analysis)'); qc.append(row); continue
                if n < MIN_VOX:
                    row.update(status=f'too_small(<{MIN_VOX})'); qc.append(row); continue
                pts = nib.affines.apply_affine(img.affine, np.argwhere(valid))
                p, a, w, hist = frozen.compress(pts, x, K, **frozen.ALGO)
                wsum_ok = bool(np.isclose(w.sum(), n, rtol=0, atol=1e-6))
                mean_ok = bool(np.isclose(np.average(a, weights=w), x.mean(), rtol=1e-10, atol=1e-10))
                assert wsum_ok and mean_ok and len(a) == min(K, n), f'{name}: conservation failed'
                dists[name] = frozen.distribution(a, w); saved[name + '__x'] = a; saved[name + '__w'] = w; saved[name + '__p'] = p
                means[name] = float(x.mean())
                row.update(n_compressed=len(a), weight_sum=float(w.sum()), SUVmean=x.mean(), compressed_weighted_mean=float(np.average(a, weights=w)),
                           mass_conserved=wsum_ok, mean_conserved=mean_ok, n_zero=int((x == 0).sum()), n_negative=int((x < 0).sum()), status='ok')
                qc.append(row)
            del seg
        D = np.full((15, 15), np.nan); np.fill_diagonal(D, 0.)
        for i in range(15):
            for j in range(i):
                if NAMES[i] in dists and NAMES[j] in dists:
                    D[i, j] = D[j, i] = frozen.ed_sorted(dists[NAMES[i]], dists[NAMES[j]])
        assert not (np.nanmin(D) < 0), 'negative energy distance'
        W = np.exp(-D); np.fill_diagonal(W, 0)
        np.savez_compressed(dest / 'compressed_K4000.npz', **saved)
        np.savez_compressed(dest / 'connectome.npz', AZ_ID=az, roi_names=NAMES, D=D, W=W, SUVmean=[means.get(n, np.nan) for n in NAMES])
        pd.DataFrame(qc).to_csv(dest / 'qc.csv', index=False)
        (dest / 'grid_QC.json').write_text(json.dumps(grids, indent=1))
        (dest / 'complete.json').write_text(json.dumps(dict(fingerprint=fp, AZ_ID=az, seconds=time.time() - t0,
                                                            nodes_built=sorted(dists), finished=time.strftime('%F %T'))))
        return dict(AZ_ID=az, status='ok', n_nodes=len(dists), seconds=round(time.time() - t0))
    except Exception as e:
        (dest / 'failure.log').write_text(traceback.format_exc())
        return dict(AZ_ID=az, status='failed', reason=str(e))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=3); ap.add_argument('--ids', default=None)
    a = ap.parse_args(); assert a.workers <= 8
    m = pd.read_csv(OUT / 'private' / 'step0_full.csv')[['AZ_ID', 'folder', 'SUV_ratio']]; m = m[m.AZ_ID.isin(RESEG)]
    if a.ids:
        m = m[m.AZ_ID.isin(a.ids.split(','))]
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(process, r) for r in m.to_dict('records')]
        for f in as_completed(futs):
            res.append(f.result()); print(time.strftime('%T'), len(res), '/', len(futs), res[-1], flush=True)
            pd.DataFrame(res).sort_values('AZ_ID').to_csv(A2 / 'results' / 'build_status.csv', index=False)


if __name__ == '__main__':
    main()
