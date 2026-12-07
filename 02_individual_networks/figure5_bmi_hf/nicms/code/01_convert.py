"""NICMS reference, step 1: DICOM -> NIfTI for the 62 NICMS patients of the Anzhen NICMS delivery
(/mnt/HDD_3/FDG/Anzhen_heart_failure/imaging/dicom/S0002/NICMS, read only). Series = the same kind as the HFrEF NIfTI:
CT = AC_CT_WB (1.52 mm, 3 mm spacing), PET = PET_WB_AC (4.07 mm, 3 mm; 'AC-NEW' only if no other). dcm2niix (installed),
BIDS sidecar anonymised (dcm2niix default). Geometry check: NIfTI z range vs DICOM ImagePositionPatient; PET value check:
NIfTI voxel vs pydicom pixel*RescaleSlope+Intercept. SUV_ratio = weight*1000/(dose*exp(-ln2/110 min * uptake)), the rule of
code/step0_partB.py. Study IDs NC001.. in folder-name order; name<->ID map only in OUT/private/nicms_id_map.csv."""
import os, re, glob, json, subprocess, tempfile, datetime as dt
import numpy as np, pandas as pd, nibabel as nib, pydicom
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
SRC = Path('/mnt/HDD_3/FDG/Anzhen_heart_failure/imaging/dicom/S0002/NICMS')
OUT = Path('/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf'); N = OUT / 'nicms'


def tm(s):
    s = str(s).split('.')[0].zfill(6); return dt.datetime.strptime(s[:6], '%H%M%S')


def pick(folder, pat, avoid=('NEW',)):
    c = sorted(p for p in folder.iterdir() if p.is_dir() and re.match(pat, p.name, re.I))
    good = [p for p in c if not any(a in p.name.upper() for a in avoid)]
    return (good or c or [None])[0]


def zrange(series):
    # unique slice positions (7 CT series contain every slice twice; dcm2niix removes the duplicates)
    zs = sorted({round(float(pydicom.dcmread(str(f), stop_before_pixels=True).ImagePositionPatient[2]), 2) for f in series.iterdir() if f.is_file()})
    return zs[0], zs[-1], len(zs)


def conv(series, dest, name):
    with tempfile.TemporaryDirectory(dir=dest) as td:
        r = subprocess.run(['dcm2niix', '-z', 'y', '-b', 'y', '-ba', 'y', '-f', 'img', '-o', td, str(series)], capture_output=True, text=True)
        # dcm2niix may add Siemens ROI side images (img_ROI1...); the image volume is img.nii.gz
        assert os.path.exists(td + '/img.nii.gz'), f'no main volume: {sorted(os.listdir(td))} {r.stdout[-300:]}'
        os.replace(td + '/img.nii.gz', dest / f'{name}.nii.gz')
        if os.path.exists(td + '/img.json'): os.replace(td + '/img.json', dest / f'{name}.json')


def one(args):
    sid, folder = args; f = SRC / folder; dest = N / 'nifti' / sid; dest.mkdir(parents=True, exist_ok=True)
    row = dict(id=sid, folder=folder)
    try:
        ct, pet = pick(f, r'AC_CT_WB'), pick(f, r'PET_WB_AC')
        if ct is None or pet is None:   # 2 folders keep the series one level down (study sub-folder '*WB_BRAIN_LUNG*')
            sub = [p for p in f.iterdir() if p.is_dir() and 'WB' in p.name.upper() and 'MYOCARD' not in p.name.upper()]
            if len(sub) == 1:
                ct, pet = pick(sub[0], r'AC_CT_WB'), pick(sub[0], r'PET_WB_AC')
        assert ct is not None and pet is not None, 'series missing'
        row.update(ct_series=ct.name, pet_series=pet.name)
        for s, nm in [(ct, 'CT_WB'), (pet, 'PET_WB')]:
            if not (dest / f'{nm}.nii.gz').exists():
                conv(s, dest, nm)
            im = nib.load(dest / f'{nm}.nii.gz'); a = im.affine
            assert np.allclose(a[2, :2], 0, atol=1e-3) and np.allclose(a[:2, 2], 0, atol=1e-3), 'oblique'
            zk = a[2, 2] * np.arange(im.shape[2]) + a[2, 3]; z0, z1, nz = zrange(s)
            row[f'{nm}_shape'] = str(im.shape); row[f'{nm}_zoom'] = str(tuple(np.round(im.header.get_zooms()[:3], 3)))
            row[f'{nm}_geom_ok'] = bool(nz == im.shape[2] and abs(zk.min() - z0) < 0.6 and abs(zk.max() - z1) < 0.6)
        # PET value check on the slice with the highest activity (world-coordinate match)
        pim = nib.load(dest / 'PET_WB.nii.gz'); P = pim.get_fdata(dtype=np.float32); k = int(np.argmax(P.sum((0, 1))))
        zk = pim.affine[2, 2] * k + pim.affine[2, 3]
        files = [x for x in pet.iterdir() if x.is_file()]
        ds = min((pydicom.dcmread(str(x)) for x in files), key=lambda d: abs(float(d.ImagePositionPatient[2]) - zk))
        dv = ds.pixel_array.astype(np.float64) * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
        row['pet_value_check_rel'] = float(abs(np.sum(P[:, :, k]) - dv.sum()) / dv.sum())
        d = pydicom.dcmread(str(files[0]), stop_before_pixels=True); r = d.RadiopharmaceuticalInformationSequence[0]
        dose = float(r.RadionuclideTotalDose); up = (tm(d.AcquisitionTime) - tm(r.RadiopharmaceuticalStartTime)).total_seconds() / 60
        w = float(d.get('PatientWeight') or np.nan); h = float(d.get('PatientSize') or np.nan)
        age = d.get('PatientAge', ''); age = float(age[:3]) if age and age[:3].isdigit() else np.nan
        if not np.isfinite(age) and d.get('PatientBirthDate'):
            age = (dt.datetime.strptime(d.StudyDate, '%Y%m%d') - dt.datetime.strptime(d.PatientBirthDate, '%Y%m%d')).days / 365.25
        row.update(name_dicom=str(d.PatientName), study_date=str(d.StudyDate), age=age, sex=str(d.get('PatientSex', '')),
                   weight_kg=w, height_m=h, dose_Bq=dose, uptake_min=up, Units=str(d.get('Units', '')), DecayCorrection=str(d.get('DecayCorrection', '')),
                   Model=str(d.get('ManufacturerModelName', '')), Recon=str(d.get('ReconstructionMethod', '')), Kernel=str(d.get('ConvolutionKernel', '')),
                   SUV_ratio=w * 1000 / (dose * np.exp(-np.log(2) / 110 * up)), status='ok')
    except Exception as e:
        row.update(status='failed', reason=str(e)[:300])
    return row


if __name__ == '__main__':
    folders = sorted(p.name for p in SRC.iterdir() if p.is_dir())
    jobs = [(f'NC{k + 1:03d}', f) for k, f in enumerate(folders)]
    with ProcessPoolExecutor(8) as ex:
        res = pd.DataFrame(list(ex.map(one, jobs)))
    (OUT / 'private').mkdir(exist_ok=True)
    res.to_csv(OUT / 'private/nicms_id_map.csv', index=False)
    pub = res.drop(columns=['folder', 'name_dicom'], errors='ignore'); pub.to_csv(N / 'results/conversion.csv', index=False)
    print(pub.status.value_counts().to_dict())
    print(pub[['CT_WB_geom_ok', 'PET_WB_geom_ok']].apply(lambda c: c.value_counts().to_dict()).to_string())
    print(pub[['age', 'weight_kg', 'uptake_min', 'SUV_ratio', 'pet_value_check_rel']].describe().round(4).to_string())
    print(pub.sex.value_counts().to_dict(), pub.Model.value_counts().to_dict(), pub.Recon.value_counts().to_dict(), pub.Units.value_counts().to_dict())
    print(pub.PET_WB_zoom.value_counts().to_dict(), pub.CT_WB_zoom.value_counts().to_dict())
    print(pub[pub.status != 'ok'].to_string())
