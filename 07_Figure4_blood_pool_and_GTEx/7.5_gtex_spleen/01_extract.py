#!/usr/bin/env python3
"""Step 1: DICOM WSI -> 4 um/px RGB, tissue mask, per-slide stain matrix, and a pixel sample for the pooled classifier.

Usage: python -I 01_extract.py [pilot|all] [--force]
Outputs per donor in spleen/results/01_extract/<donor>/:
  rgb4.jpg (quality 95), tissue.png, stain.json (white level, Macenko H/E matrix, 99th pct concentrations, sizes),
  sample.npz (smoothed raw H and E concentrations of 20,000 random tissue pixels)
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

import common as C


def run(donor, force=False):
    out = C.EXTRACT / donor
    if (out / 'stain.json').exists() and not force:
        return donor, 'skip', 0.0
    t0 = time.time()
    try:
        out.mkdir(parents=True, exist_ok=True)
        rgb, src_um = C.read_slide(C.DICOM / donor)
        io_ = C.background_io(rgb)
        od = C.optical_density(rgb, io_)
        tis = C.tissue_mask(od)
        he, maxc = C.macenko(od, tis)
        del od
        info = dict(donor=donor, source_um=src_um, um=C.UM, shape=list(rgb.shape[:2]), io=io_.tolist(),
                    he=he.tolist(), maxc=maxc.tolist(), tissue_mm2=float(C.mm2(tis.sum())))
        hs, es = C.stain_features(rgb, tis, info)
        idx = np.flatnonzero(tis.ravel())
        idx = np.random.default_rng(0).choice(idx, min(20_000, len(idx)), replace=False)
        np.savez_compressed(out / 'sample.npz', h=hs.ravel()[idx], e=es.ravel()[idx])
        Image.fromarray(rgb).save(out / 'rgb4.jpg', quality=95)
        Image.fromarray((tis * 255).astype(np.uint8)).save(out / 'tissue.png', optimize=True)
        (out / 'stain.json').write_text(json.dumps(info, indent=1))      # written last = completion marker
        return donor, 'ok', time.time() - t0
    except Exception:
        return donor, 'ERROR ' + traceback.format_exc().replace('\n', ' | '), time.time() - t0


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'pilot'
    force = '--force' in sys.argv
    meta = pd.read_csv(C.META)
    donors = C.pilot_donors(meta) if mode == 'pilot' else sorted(meta.donor_id)
    print(f'{mode}: {len(donors)} donors, {C.N_WORKERS} workers', flush=True)
    with Pool(C.N_WORKERS, maxtasksperchild=1) as pool:
        for i, (d, st, dt) in enumerate(pool.imap_unordered(lambda_run, [(d, force) for d in donors]), 1):
            print(f'[{i}/{len(donors)}] {d} {st} {dt:.0f}s', flush=True)


def lambda_run(a):
    return run(*a)


if __name__ == '__main__':
    main()
