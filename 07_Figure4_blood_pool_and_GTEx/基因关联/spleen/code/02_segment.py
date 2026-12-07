#!/usr/bin/env python3
"""Step 2: white pulp segmentation with ONE pooled classifier, then per-slide metrics.

Usage: python -I 02_segment.py [pilot|all]

Classifier (fixed across slides, so a slide with little white pulp is not forced into two classes):
  features = smoothed (25 um) H and E concentrations, each divided by the slide's 99th-percentile concentration and
  multiplied by the median of those percentiles over all slides (Macenko intensity normalisation);
  3-component Gaussian mixture fitted on 5,000 pixels per slide pooled over all slides; each pixel takes its most
  probable component. White pulp = component with the largest mean(H) - mean(E); "pale" = component with the lowest
  mean H (column fibrous_frac; full run QC: trabeculae and vessel walls, but in pale or autolysed slides also ordinary
  red pulp, and it does not track collagen RNA, so it is NOT a fibrosis measure); red pulp = the rest. (Pilot: with 2 components the broad
  white pulp Gaussian also captured the pink trabeculae.)
  Sensitivity: the same mixture fitted on raw (not intensity-normalised) features; only its WP fraction is kept.
Clean-up: opening r = 20 um, holes < 0.05 mm2 filled (pale germinal centres), objects < 0.01 mm2 removed.
Follicles: distance-transform watershed (peaks >= 160 um apart, peak radius >= 40 um); objects >= 0.01 mm2 counted.
Fields (PET-scale heterogeneity): non-overlapping square windows of 0.5, 1, 2, 4 mm with >= 80% tissue;
  per window WP fraction = WP px / tissue px. Per scale: n, mean, SD, logit SD (fractions clipped to 0.01-0.99),
  share of windows with WP < 5%. Variance-scale slope = slope of log var vs log window area (scales with >= 5 windows;
  about -1 if white pulp is lost at random, flatter if it is lost in patches). Moran's I on the 1 mm grid (rook).
Pseudo-PET: WP fraction on a 100 um grid, Gaussian blur FWHM 4 mm within tissue, sampled on a 2 mm grid where the
  blurred tissue weight >= 0.5; SD, skewness, excess kurtosis of the samples. Any two-compartment uptake map
  u = a + b * WP is a linear function of this map, so kurtosis is the same and skewness flips sign with sign(b).
Outputs: spleen/results/02_segment/{gmm.json, slide_metrics.csv, per_slide/<donor>.json, grids/<donor>.npz, qc/<donor>.jpg}
"""
import sys
sys.path.insert(0, '/mnt/HDD_1/HDD2_users/hanfei/基因关联/spleen/code')
import json
import time
import traceback
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from scipy import stats
from skimage import morphology, segmentation
from skimage.feature import peak_local_max
from sklearn.mixture import GaussianMixture

import common as C

SCALES_MM = (0.5, 1.0, 2.0, 4.0)
MIN_TISSUE = 0.8
EPS = 0.01
PET_FWHM_MM, PET_VOXEL_MM, BLOCK_MM = 4.0, 2.0, 0.1


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_gmm(donors):
    infos = {d: json.loads((C.EXTRACT / d / 'stain.json').read_text()) for d in donors}
    maxc = np.array([infos[d]['maxc'] for d in donors])
    ref = np.median(maxc, axis=0)
    rng = np.random.default_rng(0)
    norm, raw = [], []
    for d in donors:
        s = np.load(C.EXTRACT / d / 'sample.npz')
        i = rng.choice(len(s['h']), min(5000, len(s['h'])), replace=False)
        x = np.c_[s['h'][i], s['e'][i]]
        raw.append(x)
        norm.append(x * ref / np.array(infos[d]['maxc']))
    out = {}
    for name, x in (('norm', np.vstack(norm)), ('raw', np.vstack(raw))):
        g = GaussianMixture(3, covariance_type='full', random_state=0, n_init=3).fit(x)
        wp = int(np.argmax(g.means_[:, 0] - g.means_[:, 1]))
        fib = int(np.argmin(g.means_[:, 0]))
        assert wp != fib, g.means_
        lab = g.predict(x)
        out[name] = dict(weights=g.weights_.tolist(), means=g.means_.tolist(), covariances=g.covariances_.tolist(),
                         precisions_cholesky=g.precisions_cholesky_.tolist(), wp_component=wp, fib_component=fib,
                         pooled_wp_share=float((lab == wp).mean()), pooled_fib_share=float((lab == fib).mean()))
    out.update(ref_maxc=ref.tolist(), n_slides=len(donors), donors=list(donors))
    return out


def gmm_from(p):
    g = GaussianMixture(len(p['weights']), covariance_type='full')
    g.weights_, g.means_ = np.array(p['weights']), np.array(p['means'])
    g.covariances_, g.precisions_cholesky_ = np.array(p['covariances']), np.array(p['precisions_cholesky'])
    return g, p['wp_component'], p['fib_component']


def classify(g, h, e, tis):
    lab = np.full(h.shape, -1, np.int8)
    lab[tis] = g.predict(np.c_[h[tis], e[tis]])
    return lab


def clean(wp, tis):
    a = lambda mm2: int(mm2 / (C.UM / 1000) ** 2)
    wp = morphology.binary_opening(wp, morphology.disk(round(20 / C.UM)))
    wp = morphology.remove_small_holes(wp, a(0.05)) & tis
    return morphology.remove_small_objects(wp, a(0.01))


def follicles(wp):
    dist = ndi.distance_transform_edt(wp)
    pk = peak_local_max(dist, min_distance=round(160 / C.UM), threshold_abs=40 / C.UM, labels=ndi.label(wp)[0],
                        exclude_border=False)
    markers = np.zeros(wp.shape, np.int32)
    markers[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    lab = segmentation.watershed(-dist, markers, mask=wp)
    area = np.bincount(lab.ravel())[1:] * (C.UM / 1000) ** 2
    return area[area >= 0.01]


def window_grid(wp, tis, w_px):
    ny, nx = wp.shape[0] // w_px, wp.shape[1] // w_px
    cut = lambda m: m[:ny * w_px, :nx * w_px].reshape(ny, w_px, nx, w_px).sum((1, 3), dtype=np.int64)
    wc, tc = cut(wp), cut(tis)
    ok = tc >= MIN_TISSUE * w_px ** 2
    return np.where(ok, wc / np.maximum(tc, 1), np.nan)


def morans_i(g):
    v = ~np.isnan(g)
    if v.sum() < 5:
        return np.nan
    z = np.where(v, g - np.nanmean(g), 0.0)
    num = wsum = 0.0
    for dy, dx in ((0, 1), (1, 0)):
        a, b = z[:g.shape[0] - dy, :g.shape[1] - dx], z[dy:, dx:]
        m = v[:g.shape[0] - dy, :g.shape[1] - dx] & v[dy:, dx:]
        num += 2 * (a * b)[m].sum()
        wsum += 2 * m.sum()
    den = (z[v] ** 2).sum()
    return float(v.sum() / wsum * num / den) if wsum > 0 and den > 0 else np.nan


def pseudo_pet(wp, tis):
    b = round(BLOCK_MM * 1000 / C.UM)
    ny, nx = wp.shape[0] // b, wp.shape[1] // b
    blk = lambda m: m[:ny * b, :nx * b].reshape(ny, b, nx, b).mean((1, 3), dtype=np.float64)
    fw, ft = blk(wp), blk(tis)
    sig = PET_FWHM_MM / 2.3548 / BLOCK_MM
    num, den = ndi.gaussian_filter(fw, sig), ndi.gaussian_filter(ft, sig)
    f = np.where(den > 1e-3, num / np.maximum(den, 1e-3), np.nan)
    step = round(PET_VOXEL_MM / BLOCK_MM)
    best = None
    for oy in range(0, step, step // 2):                       # two grid offsets, keep the one with more voxels
        for ox in range(0, step, step // 2):
            s = (slice(oy, None, step), slice(ox, None, step))
            ok = (den[s] >= 0.5) & (ft[s] >= 0.5)
            if best is None or ok.sum() > best.size:
                best = f[s][ok]
    v = best
    if v.size < 8:
        return dict(pet_n=int(v.size), pet_sd=np.nan, pet_skew=np.nan, pet_kurt=np.nan, pet_mean=np.nan)
    return dict(pet_n=int(v.size), pet_mean=float(v.mean()), pet_sd=float(v.std(ddof=1)),
                pet_skew=float(stats.skew(v)), pet_kurt=float(stats.kurtosis(v)))


def overlay(rgb, tis, wp, path):
    k = 4
    small = rgb[::k, ::k].copy()
    w, t = wp[::k, ::k], tis[::k, ::k]
    small[w ^ morphology.binary_erosion(w, morphology.disk(1))] = (0, 200, 0)
    small[t ^ morphology.binary_erosion(t, morphology.disk(1))] = (30, 90, 255)
    Image.fromarray(small).save(path, quality=88)


def run(args):
    donor, params = args
    t0 = time.time()
    try:
        rgb, tis, info = C.load_extract(donor)
        h, e = C.stain_features(rgb, tis, info)
        scale = np.array(params['ref_maxc']) / np.array(info['maxc'])
        gn, wn, fn = gmm_from(params['norm'])
        gr, wr, _ = gmm_from(params['raw'])
        lab = classify(gn, h * scale[0], e * scale[1], tis)
        wp = clean(lab == wn, tis)
        fib_frac = float(((lab == fn) & ~wp).sum() / tis.sum())
        del lab
        wp_raw = clean(classify(gr, h, e, tis) == wr, tis)
        del h, e
        tis_px = tis.sum()
        r = dict(donor=donor, tissue_mm2=C.mm2(tis_px), wp_frac=wp.sum() / tis_px, wp_frac_rawfeat=wp_raw.sum() / tis_px,
                 fibrous_frac=fib_frac, source_um=info['source_um'])
        fa = follicles(wp)
        r.update(n_follicles=len(fa), follicle_density_mm2=len(fa) / C.mm2(tis_px),
                 follicle_area_median_mm2=float(np.median(fa)) if len(fa) else np.nan,
                 follicle_area_cv=float(fa.std(ddof=1) / fa.mean()) if len(fa) > 2 else np.nan)
        grids, scale_var = {}, []
        for s in SCALES_MM:
            g = window_grid(wp, tis, round(s * 1000 / C.UM))
            grids[f'w{s}'] = g.astype(np.float32)
            v = g[~np.isnan(g)]
            tag = f'{s:g}mm'
            r[f'n_win_{tag}'] = int(v.size)
            if v.size >= 3:
                r[f'mean_{tag}'] = float(v.mean())
                r[f'sd_{tag}'] = float(v.std(ddof=1))
                r[f'logit_sd_{tag}'] = float(logit(v).std(ddof=1))
                r[f'low_share_{tag}'] = float((v < 0.05).mean())
            if v.size >= 5 and v.var() > 0:
                scale_var.append((np.log(s ** 2), np.log(v.var(ddof=1))))
        r['var_scale_slope'] = float(np.polyfit(*np.array(scale_var).T, 1)[0]) if len(scale_var) >= 3 else np.nan
        r['n_scales_slope'] = len(scale_var)
        r['morans_i_1mm'] = morans_i(grids['w1.0'])
        r.update(pseudo_pet(wp, tis))
        r['seconds'] = time.time() - t0
        np.savez_compressed(C.SEGMENT / 'grids' / f'{donor}.npz', **grids)
        overlay(rgb, tis, wp, C.SEGMENT / 'qc' / f'{donor}.jpg')
        (C.SEGMENT / 'per_slide' / f'{donor}.json').write_text(json.dumps({k: (None if isinstance(v, float) and np.isnan(v) else v)
                                                                          for k, v in r.items()}, indent=1, default=float))
        return r
    except Exception:
        return dict(donor=donor, error=traceback.format_exc())


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'pilot'
    meta = pd.read_csv(C.META)
    donors = C.pilot_donors(meta) if mode == 'pilot' else sorted(meta.donor_id)
    done = [d for d in donors if (C.EXTRACT / d / 'stain.json').exists()]
    missing = sorted(set(donors) - set(done))
    if missing:
        print('WARNING not extracted, skipped:', missing, flush=True)
    for sub in ('per_slide', 'grids', 'qc'):
        (C.SEGMENT / sub).mkdir(parents=True, exist_ok=True)
    params = fit_gmm(done)
    (C.SEGMENT / f'gmm_{mode}.json').write_text(json.dumps(params, indent=1))
    print(f'{mode}: GMM on {len(done)} slides; pooled WP share norm {params["norm"]["pooled_wp_share"]:.3f} '
          f'raw {params["raw"]["pooled_wp_share"]:.3f}', flush=True)
    rows = []
    with Pool(C.N_WORKERS, maxtasksperchild=2) as pool:
        for i, r in enumerate(pool.imap_unordered(run, [(d, params) for d in done]), 1):
            rows.append(r)
            msg = 'ERROR' if 'error' in r else f'WP {r["wp_frac"]:.3f} foll {r["n_follicles"]} {r["seconds"]:.0f}s'
            print(f'[{i}/{len(done)}] {r["donor"]} {msg}', flush=True)
    df = pd.DataFrame(rows).sort_values('donor')
    df.to_csv(C.SEGMENT / f'slide_metrics_{mode}.csv', index=False)
    for r in rows:
        if 'error' in r:
            print(r['donor'], r['error'], flush=True)


if __name__ == '__main__':
    main()
