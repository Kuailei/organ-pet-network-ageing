"""R1 stage 01: segmentation -> SUV -> frozen K=4000 compression -> 15x15 D/W, per subject x session.

Resumable: a (subject, session) is skipped when complete.json carries the identical input fingerprint.
Usage: 01_images.py [--pids P1,P2] [--workers 12]
       01_images.py --check [--workers 6]    (determinism + scale-linearity of the frozen compressor)
"""
import sys
import time
import argparse
import traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r1_common import *  # noqa
import numpy as np
import pandas as pd
import nibabel as nib
from nibabel.processing import resample_from_to
from concurrent.futures import ProcessPoolExecutor, as_completed

VERSION = 1


def out_dirs(pid, ses):
    return RUN / '02_compression' / pid / ses, RUN / '03_networks' / pid / ses


def fingerprint(pid, ses):
    p = session_paths(pid, ses)
    files = {k: dict(path=str(v), size=v.stat().st_size, sha256=sha(v)) for k, v in p.items()}
    return hashlib.sha256(json.dumps(dict(files=files, roi=ROI_MAP, algo=frozen.ALGO, K=K, min_voxels=MIN_VOXELS,
                                          suv_ratio=1.0, frozen_sha=sha(DISC / 'spatial_k4000.py'),
                                          version=VERSION), sort_keys=True).encode()).hexdigest(), files


def load_session(pid, ses):
    p = session_paths(pid, ses)
    img = nib.load(str(p['pet']))
    pet = img.get_fdata(dtype=np.float32)  # already SUVbw: SUV_ratio = 1, never re-multiplied
    if pet.ndim != 3:
        raise ValueError('PET must be 3-D')
    segs, grid = {}, []
    for src in ['organ', 'tissue']:
        im = nib.load(str(p['pet_' + src]))
        match = im.shape == img.shape and np.allclose(im.affine, img.affine, atol=GRID_ATOL, rtol=0)
        used = 'PET_' + src + '_seg'
        if not match:  # 06-script fallback: CT seg nearest-neighbour onto PET grid
            im = nib.load(str(p['ct_' + src]))
            arr = np.asanyarray(im.dataobj)
            arr = np.asanyarray(resample_from_to(nib.Nifti1Image(arr.astype(np.uint8), im.affine), img, order=0).dataobj)
            used = 'CT_' + src + '_seg resampled NN'
        else:
            arr = np.asanyarray(im.dataobj)
        if not np.allclose(arr, np.rint(arr)):
            raise ValueError(src + ' non-integer labels')
        arr = np.rint(arr).astype(np.int16)
        allowed = set(range(118)) if src == 'organ' else {0, 1, 2, 3}
        bad = set(np.unique(arr).tolist()) - allowed
        if bad:
            raise ValueError(f'{src}: undefined labels {sorted(bad)}')
        segs[src] = arr
        grid.append(dict(source=src, used=used, grid_match=bool(match)))
    return img, pet, segs, grid


def roi_points(img, pet, segs, name):
    src, labels = ROI_MAP[name]
    mask = np.isin(segs[src], labels)
    valid = mask & np.isfinite(pet)
    x = pet[valid].astype(float)
    pts = nib.affines.apply_affine(img.affine, np.argwhere(valid))
    return mask, valid, pts, x


def process(pid, ses, force=False):
    cdir, ndir = out_dirs(pid, ses)
    cdir.mkdir(parents=True, exist_ok=True)
    ndir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        fp, files = fingerprint(pid, ses)
        done = cdir / 'complete.json'
        if not force and done.exists() and json.loads(done.read_text()).get('fingerprint') == fp \
                and (ndir / 'connectome.npz').exists():
            return dict(PID=pid, session=ses, status='cached')
        img, pet, segs, grid = load_session(pid, ses)
        vv = abs(np.linalg.det(img.affine[:3, :3])) / 1000
        qc, saved, dists, means = [], {}, {}, {}
        union = np.zeros(pet.shape, bool)
        for name in NAMES:
            t1 = time.time()
            mask, valid, pts, x = roi_points(img, pet, segs, name)
            union |= valid
            n = len(x)
            row = dict(PID=pid, session=ses, roi=name, source=ROI_MAP[name][0], labels=str(ROI_MAP[name][1]),
                       n_mask=int(mask.sum()), n_raw=n, n_nonfinite=int(mask.sum() - n), volume_ml=int(mask.sum()) * vv,
                       n_zero=int((x == 0).sum()), n_negative=int((x < 0).sum()))
            if n < MIN_VOXELS:
                row.update(status=f'too_small(<{MIN_VOXELS})')
                qc.append(row)
                continue
            row.update(SUVmean=x.mean(), SUVsd=x.std(), SUVmedian=np.median(x), SUVp5=np.percentile(x, 5),
                       SUVp95=np.percentile(x, 95))
            p, a, w, hist = frozen.compress(pts, x, K, **frozen.ALGO)
            wsum_ok = bool(np.isclose(w.sum(), n, rtol=0, atol=1e-6))
            mean_ok = bool(np.isclose(np.average(a, weights=w), x.mean(), rtol=1e-10, atol=1e-10))
            if not (wsum_ok and mean_ok and len(a) == min(K, n)):
                raise AssertionError(f'{name}: conservation failed')
            row.update(n_compressed=len(a), weight_sum=float(w.sum()), compressed_weighted_mean=float(np.average(a, weights=w)),
                       mass_conserved=wsum_ok, mean_conserved=mean_ok, rounds=len(hist), seconds=time.time() - t1, status='ok')
            qc.append(row)
            saved[name + '__x'] = a
            saved[name + '__w'] = w
            saved[name + '__p'] = p
            dists[name] = frozen.distribution(a, w)
            means[name] = x.mean()
        gvals = pet[union].astype(float)
        gmed, gmean = float(np.median(gvals)), float(gvals.mean())
        del pet, segs, union, gvals
        D = np.full((15, 15), np.nan)
        np.fill_diagonal(D, 0.)
        for i, j in zip(*IU):
            if NAMES[i] in dists and NAMES[j] in dists:
                D[i, j] = D[j, i] = frozen.ed_sorted(dists[NAMES[i]], dists[NAMES[j]])
        if np.nanmin(D) < 0:
            raise ValueError('negative energy distance')
        W = np.exp(-D)
        np.fill_diagonal(W, 0.)
        complete = len(dists) == 15
        np.savez_compressed(cdir / 'compressed_K4000.npz', **saved)
        np.savez_compressed(ndir / 'connectome.npz', PID=pid, session=ses, roi_names=np.array(NAMES), D=D, W=W,
                            SUVmean=np.array([means.get(n, np.nan) for n in NAMES]), global_median=gmed, global_mean=gmean,
                            complete=complete)
        pd.DataFrame(qc).to_csv(cdir / 'qc.csv', index=False)
        js(dict(grid=grid, global_median_union15=gmed, global_mean_union15=gmean, voxel_ml=vv), cdir / 'grid_QC.json')
        js(dict(fingerprint=fp, files=files, PID=pid, session=ses, complete_network=complete,
                seconds=time.time() - t0, finished=time.strftime('%Y-%m-%d %H:%M:%S')), done)
        return dict(PID=pid, session=ses, status='ok' if complete else 'incomplete_network', seconds=time.time() - t0)
    except Exception as e:
        (cdir / 'failure.log').write_text(traceback.format_exc())
        return dict(PID=pid, session=ses, status='failed', reason=str(e))


def check(pid, ses, mode):
    """mode='determinism': recompress identical input; mode='linearity': recompress SUV/global_median."""
    cdir, ndir = out_dirs(pid, ses)
    img, pet, segs, _ = load_session(pid, ses)
    with np.load(ndir / 'connectome.npz') as z:
        m = float(z['global_median'])
    cached = np.load(cdir / 'compressed_K4000.npz')
    rows = []
    for name in NAMES:
        if name + '__x' not in cached.files:
            continue
        _, _, pts, x = roi_points(img, pet, segs, name)
        scale = 1.0 if mode == 'determinism' else 1.0 / m
        p, a, w, _ = frozen.compress(pts, x * scale, K, **frozen.ALGO)
        a0, w0, p0 = cached[name + '__x'] * scale, cached[name + '__w'], cached[name + '__p']
        same_shape = a.shape == a0.shape
        rows.append(dict(PID=pid, session=ses, mode=mode, roi=name, scale=scale, same_shape=same_shape,
                         identical_bitwise=bool(same_shape and np.array_equal(a, a0) and np.array_equal(w, w0) and np.array_equal(p, p0)),
                         max_abs_diff_x=float(np.max(np.abs(a - a0))) if same_shape else np.nan,
                         max_rel_diff_x=float(np.max(np.abs(a - a0) / np.maximum(np.abs(a0), 1e-12))) if same_shape else np.nan,
                         max_abs_diff_w=float(np.max(np.abs(w - w0))) if same_shape else np.nan,
                         max_abs_diff_p=float(np.max(np.abs(p - p0))) if same_shape else np.nan,
                         ed_between_versions=float(frozen.ed_sorted(frozen.distribution(a, w), frozen.distribution(a0, w0)))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pids', default=None)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    assert a.workers <= 12
    ensure_dirs()
    pids = a.pids.split(',') if a.pids else subjects()
    if a.check:
        both = [p for p in subjects() if all((RUN / '03_networks' / p / s / 'connectome.npz').exists()
                                              and (RUN / '02_compression' / p / s / 'complete.json').exists() for s in SESSIONS)][:2]
        jobs = [(p, s, 'determinism') for p in both for s in SESSIONS] + [(both[0], s, 'linearity') for s in SESSIONS]
        rows = []
        with ProcessPoolExecutor(max_workers=min(a.workers, len(jobs))) as ex:
            for f in as_completed([ex.submit(check, *j) for j in jobs]):
                rows += f.result()
        df = pd.DataFrame(rows)
        df.to_csv(RUN / '00_QC' / 'compression_determinism_linearity.csv', index=False)
        summ = df.groupby('mode').agg(n=('roi', 'size'), all_bitwise=('identical_bitwise', 'all'),
                                      max_rel_diff_x=('max_rel_diff_x', 'max'), max_ed=('ed_between_versions', 'max'))
        print(summ)
        summ.to_csv(RUN / '00_QC' / 'compression_determinism_linearity_summary.csv')
        return
    jobs = [(p, s) for p in pids for s in SESSIONS]
    results = []
    log = RUN / '00_QC' / ('imaging_completion.csv' if not a.pids else 'imaging_completion_pilot.csv')
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(process, p, s) for p, s in jobs]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            print(f'[{time.strftime("%H:%M:%S")}] image {len(results)}/{len(jobs)}: {r}', flush=True)
            pd.DataFrame(results).sort_values(['PID', 'session']).to_csv(log, index=False)
    bad = [r for r in results if r['status'] == 'failed']
    if bad:
        print('FAILED sessions:', bad, flush=True)


if __name__ == '__main__':
    main()
