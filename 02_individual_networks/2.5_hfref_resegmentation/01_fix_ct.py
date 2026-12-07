"""Amendment 2, step 1: write the DICOM-verified CT geometry for the 11 patients whose CT NIfTI had the z step sign reversed
(anzhen/qc/geometry_fix_check.csv; same correction as code/build_anzhen_connectomes.py: aff[2,2] = -aff[2,2], origin kept).
Voxel data are copied unchanged. Output: amendment2_reseg/ct/<AZ_ID>/CT_WB_fixed.nii.gz (input to TotalSegmentator)."""
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age'); OUT = AGE / 'figure5_bmi_hf'; A = OUT / 'amendment2_reseg'; AZ = AGE / 'anzhen_hf_122'
FIX = ['AZ025', 'AZ030', 'AZ033', 'AZ034', 'AZ048', 'AZ064', 'AZ065', 'AZ086', 'AZ095', 'AZ098', 'AZ109']
g = pd.read_csv(OUT / 'anzhen/qc/geometry_fix_check.csv').set_index('AZ_ID')
assert g.loc[FIX, 'dicom_matches_flip'].all() and not g.loc[FIX, 'dicom_matches_orig'].any()
m = pd.read_csv(OUT / 'private/step0_full.csv').set_index('AZ_ID')
for az in FIX:
    im = nib.load(AZ / 'nifti' / m.loc[az, 'folder'] / 'CT_WB.nii.gz'); aff = im.affine.copy(); aff[2, 2] = -aff[2, 2]
    hdr = im.header.copy(); hdr['descrip'] = b''
    new = nib.Nifti1Image(np.asanyarray(im.dataobj), aff, hdr); new.set_sform(aff, 1); new.set_qform(aff, 1)
    d = A / 'ct' / az; d.mkdir(parents=True, exist_ok=True); nib.save(new, d / 'CT_WB_fixed.nii.gz')
    z = aff[2, 2] * np.arange(im.shape[2]) + aff[2, 3]
    print(az, im.shape, 'z', round(z.min()), round(z.max()), 'dicom', g.loc[az, 'dicom_zmin'], g.loc[az, 'dicom_zmax'])
