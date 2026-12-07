"""Per patient: body-overlap of the CT tissue segmentation with the PET body under the original affine and under the
z-step-flipped affine (origin kept), plus the DICOM CT z-range. Decides the geometry fix (Addendum 1, item 6)."""
import os, glob, warnings, sys
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, nibabel as nib, pydicom
from nibabel.processing import resample_from_to
from concurrent.futures import ProcessPoolExecutor
AZ = '/mnt/HDD_1/HDD2_users/hanfei/age/anzhen_hf_122'
D = '/mnt/HDD_3/FDG/Anzhen_heart_failure/imaging/dicom/'
OUT = '/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf'

def overlap(seg_img, pet_img, pet):
    s = np.asanyarray(resample_from_to(nib.Nifti1Image(np.asanyarray(seg_img.dataobj).astype(np.uint8), seg_img.affine), pet_img, order=0).dataobj)
    body = s > 0
    thr = np.percentile(pet[pet > 0], 50) * 0.3 if (pet > 0).any() else 0
    return float((pet[body] > thr).mean()) if body.any() else 0.0, int(body.sum())

def one(args):
    az, folder, wb = args
    pet_img = nib.load(f'{AZ}/nifti/{folder}/PET_WB.nii.gz'); pet = pet_img.get_fdata(dtype=np.float32)
    seg = nib.load(f'{AZ}/seg/{folder}/tissue/CT_WB_tissue_tissue.nii.gz'); A = seg.affine.copy()
    o0, n0 = overlap(seg, pet_img, pet)
    A2 = A.copy(); A2[2, 2] = -A[2, 2]
    o1, n1 = overlap(nib.Nifti1Image(np.asanyarray(seg.dataobj), A2), pet_img, pet)
    # DICOM CT z-range from a series with the same number of slices
    study = os.path.dirname(D + wb.split(';')[0]); zr = (np.nan, np.nan); sname = ''
    for ser in sorted(os.listdir(study)):
        if 'CT' in ser and 'WB' in ser:
            fs = glob.glob(f'{study}/{ser}/*')
            if len(fs) == seg.shape[2]:
                z = [float(pydicom.dcmread(x, stop_before_pixels=True).ImagePositionPatient[2]) for x in fs]
                zr = (min(z), max(z)); sname = ser; break
    zn = sorted([A[2, 3], A[2, 3] + A[2, 2] * (seg.shape[2] - 1)]); zf = sorted([A2[2, 3], A2[2, 3] + A2[2, 2] * (seg.shape[2] - 1)])
    return dict(AZ_ID=az, overlap_orig=o0, nbody_orig=n0, overlap_flip=o1, nbody_flip=n1, dicom_series=sname,
                dicom_zmin=zr[0], dicom_zmax=zr[1], nifti_z=f'{zn[0]:.1f}..{zn[1]:.1f}', flipped_z=f'{zf[0]:.1f}..{zf[1]:.1f}')

m = pd.read_csv(f'{OUT}/private/name_to_id.csv').merge(pd.read_csv(f'{OUT}/private/step0_dicom_by_folder.csv'), on='folder')
bad = ['AZ025', 'AZ030', 'AZ033', 'AZ034', 'AZ048', 'AZ064', 'AZ065', 'AZ086', 'AZ095', 'AZ098', 'AZ109']
ctrl = ['AZ001', 'AZ002', 'AZ010', 'AZ050']
sel = m[m.AZ_ID.isin(bad + ctrl)]
with ProcessPoolExecutor(3) as ex:
    r = pd.DataFrame(list(ex.map(one, zip(sel.AZ_ID, sel.folder, sel.wb_series))))
r['group'] = np.where(r.AZ_ID.isin(bad), 'mismatch', 'control')
r['dicom_matches_flip'] = [ (abs(float(f.split('..')[0]) - a) < 3 and abs(float(f.split('..')[1]) - b) < 3) if np.isfinite(a) else np.nan
                            for f, a, b in zip(r.flipped_z, r.dicom_zmin, r.dicom_zmax)]
r['dicom_matches_orig'] = [ (abs(float(f.split('..')[0]) - a) < 3 and abs(float(f.split('..')[1]) - b) < 3) if np.isfinite(a) else np.nan
                            for f, a, b in zip(r.nifti_z, r.dicom_zmin, r.dicom_zmax)]
r.to_csv(f'{OUT}/anzhen/qc/geometry_fix_check.csv', index=False)
print(r.drop(columns=['dicom_series']).round(3).to_string())
