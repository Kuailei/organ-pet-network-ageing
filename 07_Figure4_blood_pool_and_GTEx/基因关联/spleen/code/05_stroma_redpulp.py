#!/usr/bin/env python3
"""Step 5: hypotheses 1 (stroma) and 2 (red pulp heterogeneity) for the flatter spleen PET distribution.

Usage: python -I 05_stroma_redpulp.py [pilot|all]
Uses step 1 extracts and the step 2 pooled mixture (gmm_all.json) for white pulp (WP), unchanged.
Compartments (4 um/px; stain concentrations from the slide's Macenko matrix, intensity-normalised as in step 2):
  fine maps: H and E smoothed at 12 um (within tissue); coarse maps: smoothed at 25 um (step 2 features)
  red pulp reference = median fine H and E over tissue outside WP
  stroma  = outside WP, fine H < 0.35 x reference H (few nuclei) and fine E > 0.35 x reference E (eosinophilic, not
            empty); opening r = 8 um, objects < 0.002 mm2 removed. Covers trabeculae, capsule, vessel walls, hyaline
            arterioles. Pilot map check: matches trabeculae and vessel walls on GTEX-111CU.
            Large stroma = objects >= 0.05 mm2 (trabeculae, large vessels); small = the rest (arteriolar walls etc.)
  lumen   = tissue with total optical density < 0.25 (vessel lumens, oedema, tears), outside WP and stroma
  red pulp (RP) = tissue minus WP, stroma, lumen
Red pulp indices (coarse 25 um maps, inside RP only): cellularity = normalised H; eosin share = E / (H + E)
  (blood / erythrocyte content).
Windows: 1 and 2 mm, >= 80% tissue. Per window: stroma fraction (of tissue), RP mean cellularity and eosin share
  (windows with >= 50% RP). Heterogeneity = SD across windows (stroma: logit SD).
Pseudo-PET (FWHM 4 mm, 2 mm voxels, as step 2) of
  (a) stroma fraction map, (b) RP cellularity map, (c) composite with stated assumptions:
      uptake = 1.25 in WP, (RP cellularity / slide median RP cellularity) in RP, 0.3 in stroma and lumen.
Outputs: spleen/results/05_stroma_rp/{slide_metrics_<mode>.csv, qc/<donor>.jpg}
"""
import sys
sys.path.insert(0, '/mnt/HDD_1/HDD2_users/hanfei/基因关联/spleen/code')
import importlib.util
import json
import time
import traceback
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from scipy import stats
from skimage import morphology

import common as C

_spec = importlib.util.spec_from_file_location('seg', '/mnt/HDD_1/HDD2_users/hanfei/基因关联/spleen/code/02_segment.py')
seg = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(seg)

OUT = C.RES / '05_stroma_rp'
FINE_UM = 12.0
MIN_TISSUE, MIN_RP = 0.8, 0.5
COLORS = dict(wp=(60, 60, 200), rp=(215, 120, 140), stroma=(40, 170, 80), lumen=(255, 255, 255))


def blocks(m, b):
    ny, nx = m.shape[0] // b, m.shape[1] // b
    return m[:ny * b, :nx * b].reshape(ny, b, nx, b).sum((1, 3), dtype=np.float64)


def window_means(val, wmask, tis, w_px, min_share):
    """Mean of val over wmask in each window; NaN where tissue < 80% or wmask share of tissue < min_share."""
    s = blocks(np.where(wmask, val, 0), w_px)
    n = blocks(wmask, w_px)
    t = blocks(tis, w_px)
    ok = (t >= MIN_TISSUE * w_px ** 2) & (n >= min_share * np.maximum(t, 1))
    return np.where(ok, s / np.maximum(n, 1), np.nan), np.where(t >= MIN_TISSUE * w_px ** 2, n / np.maximum(t, 1), np.nan)


def pet_stats(num, den, prefix):
    """Blur (num/den) at PET resolution within tissue and sample on the PET voxel grid. num, den on a 100 um grid."""
    sig = seg.PET_FWHM_MM / 2.3548 / seg.BLOCK_MM
    gn, gd = ndi.gaussian_filter(num, sig), ndi.gaussian_filter(den, sig)
    f = np.where(gd > 1e-3, gn / np.maximum(gd, 1e-3), np.nan)
    step = round(seg.PET_VOXEL_MM / seg.BLOCK_MM)
    best = np.array([])
    for oy in range(0, step, step // 2):
        for ox in range(0, step, step // 2):
            s = (slice(oy, None, step), slice(ox, None, step))
            ok = (gd[s] >= 0.5) & (den[s] >= 0.5) & np.isfinite(f[s])
            if ok.sum() > best.size:
                best = f[s][ok]
    if best.size < 8:
        return {f'{prefix}_n': int(best.size)}
    return {f'{prefix}_n': int(best.size), f'{prefix}_cv': float(best.std(ddof=1) / abs(best.mean())),
            f'{prefix}_sd': float(best.std(ddof=1)),
            f'{prefix}_skew': float(stats.skew(best)), f'{prefix}_kurt': float(stats.kurtosis(best))}


def run(args):
    donor, params = args
    t0 = time.time()
    try:
        rgb, tis, info = C.load_extract(donor)
        io_, he = np.array(info['io'], np.float32), np.array(info['he'], np.float32)
        scale = (np.array(params['ref_maxc']) / np.array(info['maxc'])).astype(np.float32)
        od = C.optical_density(rgb, io_)
        odsum = od.sum(2)
        h, e = C.concentrations(od, he)
        del od
        h *= scale[0]; e *= scale[1]
        hc, ec = C.smooth_within(h, tis, C.SMOOTH_UM / C.UM), C.smooth_within(e, tis, C.SMOOTH_UM / C.UM)
        hf, ef = C.smooth_within(h, tis, FINE_UM / C.UM), C.smooth_within(e, tis, FINE_UM / C.UM)
        odf = C.smooth_within(odsum, tis, FINE_UM / C.UM)
        del h, e, odsum
        g, wc, _ = seg.gmm_from(params['norm'])
        wp = seg.clean(seg.classify(g, hc, ec, tis) == wc, tis)
        out_wp = tis & ~wp
        ref_h, ref_e = float(np.median(hf[out_wp])), float(np.median(ef[out_wp]))
        st = out_wp & (hf < 0.35 * ref_h) & (ef > 0.35 * ref_e)
        st = morphology.binary_opening(st, morphology.disk(2))
        st = morphology.remove_small_objects(st, int(0.002 / (C.UM / 1000) ** 2))
        lumen = out_wp & ~st & (odf < 0.25)
        rp = out_wp & ~st & ~lumen
        lab, n = ndi.label(st)
        area = np.bincount(lab.ravel())[1:] * (C.UM / 1000) ** 2
        large_px = np.isin(lab, np.flatnonzero(area >= 0.05) + 1)
        del lab, hf, ef, odf
        tpx = tis.sum()
        cell = hc
        eos = ec / np.maximum(hc + ec, 1e-3)
        r = dict(donor=donor, tissue_mm2=C.mm2(tpx), wp_frac=wp.sum() / tpx, stroma_frac=st.sum() / tpx,
                 stroma_large_frac=large_px.sum() / tpx, stroma_small_frac=(st & ~large_px).sum() / tpx,
                 n_stroma_large=int((area >= 0.05).sum()), lumen_frac=lumen.sum() / tpx, rp_frac=rp.sum() / tpx,
                 ref_h_outside_wp=ref_h, ref_e_outside_wp=ref_e,
                 rp_cellularity=float(cell[rp].mean()), rp_eosin_share=float(eos[rp].mean()))
        for s in (1.0, 2.0):
            w = round(s * 1000 / C.UM)
            tag = f'{s:g}mm'
            sf = window_means(st.astype(np.float32), tis, tis, w, 0.0)[0]
            v = sf[np.isfinite(sf)]
            r[f'n_win_{tag}'] = int(v.size)
            if v.size >= 3:
                r[f'stroma_mean_{tag}'] = float(v.mean())
                r[f'stroma_logit_sd_{tag}'] = float(seg.logit(v).std(ddof=1))
            for name, val in (('rp_cell', cell), ('rp_eos', eos)):
                m = window_means(val, rp, tis, w, MIN_RP)[0]
                v = m[np.isfinite(m)]
                r[f'n_rpwin_{tag}'] = int(v.size)
                if v.size >= 3:
                    r[f'{name}_sd_{tag}'] = float(v.std(ddof=1))
                    r[f'{name}_cv_{tag}'] = float(v.std(ddof=1) / v.mean())
        b = round(seg.BLOCK_MM * 1000 / C.UM)
        tb = blocks(tis, b) / b ** 2
        r.update(pet_stats(blocks(st, b) / b ** 2, tb, 'pet_stroma'))
        rp_b = blocks(rp, b)
        cell_b = np.where(rp_b > 0, blocks(np.where(rp, cell, 0), b) / np.maximum(rp_b, 1), 0)
        rpw = rp_b / b ** 2
        r.update(pet_stats(cell_b * rpw, rpw, 'pet_rpcell'))
        med = float(np.median(cell[rp]))
        upt = 1.25 * wp + np.where(rp, cell / med, 0) + 0.3 * (st | lumen)
        r.update(pet_stats(blocks(np.where(tis, upt, 0), b) / b ** 2, tb, 'pet_comp'))
        k = 4
        small = rgb[::k, ::k]
        img = np.full(small.shape, 255, np.uint8)
        for name, m in (('rp', rp), ('stroma', st), ('wp', wp), ('lumen', lumen)):
            img[m[::k, ::k]] = COLORS[name]
        Image.fromarray(np.concatenate([small, img], 1)).save(
            OUT / 'qc' / f'{donor}.jpg', quality=85)
        r['seconds'] = time.time() - t0
        return r
    except Exception:
        return dict(donor=donor, error=traceback.format_exc())


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'pilot'
    meta = pd.read_csv(C.META)
    donors = C.pilot_donors(meta) if mode == 'pilot' else sorted(meta.donor_id)
    (OUT / 'qc').mkdir(parents=True, exist_ok=True)
    params = json.loads((C.SEGMENT / 'gmm_all.json').read_text())
    rows = []
    with Pool(C.N_WORKERS, maxtasksperchild=2) as pool:
        for i, r in enumerate(pool.imap_unordered(run, [(d, params) for d in donors]), 1):
            rows.append(r)
            msg = 'ERROR' if 'error' in r else (f'stroma {r["stroma_frac"]:.3f} lumen {r["lumen_frac"]:.3f} '
                                                f'rp_cell {r["rp_cellularity"]:.3f} {r["seconds"]:.0f}s')
            print(f'[{i}/{len(donors)}] {r["donor"]} {msg}', flush=True)
    df = pd.DataFrame(rows).sort_values('donor')
    df.to_csv(OUT / f'slide_metrics_{mode}.csv', index=False)
    for r in rows:
        if 'error' in r:
            print(r['donor'], r['error'], flush=True)


if __name__ == '__main__':
    main()
