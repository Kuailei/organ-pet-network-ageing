"""Amendment 2, step 7: image-derived check of the injected dose for all 122 HFrEF patients.
For each patient: activity (Bq, PET decay-corrected to scan start) inside a common anatomical window [lung apex - 380, + 40] mm
(robust lung apex from the CT segmentation, same rule as sensitivity_fov/code/01_landmarks.py, on the PET grid), divided by
the DICOM dose decayed from injection to scan start. Patients with a valid dose record should give similar fractions;
a fraction far below the cohort indicates that much less activity entered the circulation than recorded.
Correction factor k_i = cohort median fraction / own fraction (applied only to patients flagged by the locked QC2/QC3)."""
import os, sys, numpy as np, pandas as pd, nibabel as nib
from nibabel.processing import resample_from_to
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
OUT = Path('/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf'); A2 = OUT / 'amendment2_reseg'; AZ = Path('/mnt/HDD_1/HDD2_users/hanfei/age/anzhen_hf_122')
RESEG = {'AZ025', 'AZ030', 'AZ033', 'AZ034', 'AZ048', 'AZ064', 'AZ065', 'AZ086', 'AZ095', 'AZ098', 'AZ109'}
T_HALF = 6586.2

def one(r):
    try:
        im = nib.load(AZ / 'nifti' / r['folder'] / 'PET_WB.nii.gz'); p = im.get_fdata(dtype=np.float32); pa = im.affine
        segp = A2 / 'seg' / r['AZ_ID'] / 'organ/CT_WB_seg_seg.nii.gz' if r['AZ_ID'] in RESEG else AZ / 'seg' / r['folder'] / 'organ/CT_WB_seg_seg.nii.gz'
        s = nib.load(segp); seg = np.asanyarray(resample_from_to(nib.Nifti1Image(np.asanyarray(s.dataobj).astype(np.uint8), s.affine), im, order=0).dataobj)
        zk = pa[2, 2] * np.arange(p.shape[2]) + pa[2, 3]
        cnt = np.isin(seg, range(10, 15)).sum(axis=(0, 1)); o = np.argsort(zk); cz, zz = cnt[o], zk[o]
        k = int(np.argmax(cz)); thr = 0.01 * cz[k]
        while k + 1 < len(cz) and cz[k + 1] >= thr: k += 1
        apex = zz[k]; win = (zk >= apex - 380) & (zk <= apex + 40)
        vv = abs(np.linalg.det(pa[:3, :3])) / 1000
        act = np.nansum(p[:, :, win]) * vv; dose = r['dose_Bq'] * np.exp(-np.log(2) / T_HALF * r['uptake_min_acq'] * 60)
        full = bool(zk.min() <= apex - 380 + 3 and zk.max() >= apex + 40 - 3)
        return dict(AZ_ID=r['AZ_ID'], window_fraction=act / dose, full_window=full, uptake_min=r['uptake_min_acq'], weight_kg=r['weight_kg'])
    except Exception as e:
        return dict(AZ_ID=r['AZ_ID'], error=str(e))

if __name__ == '__main__':
    m = pd.read_csv(OUT / 'private/step0_full.csv')[['AZ_ID', 'folder', 'dose_Bq', 'uptake_min_acq', 'weight_kg']]
    with ProcessPoolExecutor(24) as ex:
        res = pd.DataFrame(list(ex.map(one, m.to_dict('records'))))
    med = res.loc[res.full_window, 'window_fraction'].median()
    res['robust_z'] = (res.window_fraction - med) / (1.4826 * (res.loc[res.full_window, 'window_fraction'] - med).abs().median())
    res['k_correction'] = med / res.window_fraction
    res.to_csv(A2 / 'results/dose_check/window_dose_fraction.csv', index=False)
    print('cohort median fraction (full window) %.3f' % med)
    print(res.window_fraction.describe().round(3).to_string())
    print(res.sort_values('window_fraction').head(6).round(3).to_string(index=False))
