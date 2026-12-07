#!/usr/bin/env python3
"""R10 step 1: blood-pool SUV per PET/MRI participant (test of the 'systemic blood FDG rises with age' hypothesis).

Inputs (read only): manifest of the K4000 run (pet, organ segmentation, SUV_ratio), Figure 4 subject list (n = 862).
Blood-pool ROIs from the organ segmentation (labels as in age_pet_connectomes/spatial_k4000.py):
  aorta (21) and vena cavae (28). Only voxels >= CORE_MM from the ROI surface (physical distance with the PET voxel
  spacing) are used, so vessel wall and partial-volume voxels are excluded. Summary per ROI: median, mean, n voxels.
Spleen (1) mean SUV from the same image is recorded to cross-check against the K4000 cache.
Usage: python -I 01_extract_blood_pool.py [n_test]   (12 processes)
Output: R10_blood_pool/results/blood_pool_PETMRI.csv
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
MANIFEST = AGE / 'age_pet_connectomes/individual_connectome_results/all_1cd32a1d4672/manifest.csv'
SUBJ = AGE / 'age_pet_connectomes/age_effect_results_gam/age_effects_gam_4e059e9499d4/analysis_subjects.csv'
E7 = AGE / 'sensitivity_extreme_scans/exclusion_lists/E7.csv'
EXCLUDE = ['SCAN_08']       # same as Figure 4 (spleen SUV 11.4)
OUT = AGE / 'R10_blood_pool/results'
ROIS = {'aorta': 21, 'vena_cava': 28}
CORE_MM = 6.0
NPROC = 12


def one(row):
    try:
        img = nib.load(row['pet']); pet = img.get_fdata(dtype=np.float32) * float(row['SUV_ratio'])
        seg_im = nib.load(row['organ']); seg = np.rint(seg_im.get_fdata(dtype=np.float32)).astype(np.int16)
        if seg.shape != pet.shape or not np.allclose(seg_im.affine, img.affine, atol=1e-4, rtol=0):
            raise ValueError('segmentation grid differs from PET')
        zoom = img.header.get_zooms()[:3]
        out = dict(PID=row['PID'])
        for name, lab in ROIS.items():
            m = seg == lab
            out[f'{name}_n_all'] = int(m.sum())
            if m.sum() == 0:
                continue
            dist = ndimage.distance_transform_edt(m, sampling=zoom)
            core = m & (dist >= CORE_MM)
            v = pet[core & np.isfinite(pet)]
            out[f'{name}_n_core'] = int(v.size)
            if v.size:
                out[f'{name}_median'] = float(np.median(v)); out[f'{name}_mean'] = float(v.mean())
            va = pet[m & np.isfinite(pet)]
            out[f'{name}_median_all'] = float(np.median(va))
        sp = pet[(seg == 1) & np.isfinite(pet)]
        out['spleen_mean_raw'] = float(sp.mean()) if sp.size else np.nan
        return out
    except Exception as e:                      # recorded, never silently dropped
        return dict(PID=row['PID'], error=repr(e))


def main():
    s = pd.read_csv(SUBJ).query('included == True')
    s = s[~s.PID.isin(pd.read_csv(E7).PID) & ~s.PID.isin(EXCLUDE)]
    assert len(s) == 862, len(s)
    m = pd.read_csv(MANIFEST).drop_duplicates('PID').set_index('PID').loc[s.PID].reset_index()
    rows = m.to_dict('records')
    n_test = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if n_test:
        rows = rows[:n_test]
    with Pool(NPROC) as p:
        res = p.map(one, rows, chunksize=4)
    df = pd.DataFrame(res)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / ('blood_pool_PETMRI_test.csv' if n_test else 'blood_pool_PETMRI.csv')
    df.to_csv(f, index=False)
    print(f, len(df), 'errors:', int(df['error'].notna().sum()) if 'error' in df else 0)
    print(df.describe().T.round(3).to_string())


if __name__ == '__main__':
    main()
