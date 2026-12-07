"""Figure 5 Part B, step 0: inventory of AZ_RAW, DICOM headers (SUV units, scanner, weight/dose/time),
name+date matching (private), segmentation labels, liver SUVmean vs PET/CT healthy.

BLINDING: the clinical table is read with usecols = name, 检查日期, age, gender ONLY.
Outputs: OUT/anzhen/qc/step0_*.csv (AZ ids only), OUT/private/name_to_id.csv, unmatched.csv (chmod 700 dir).
Run with pet_seg python. AZ_RAW and HDD_3 DICOM are read only.
"""
import os, re, sys, glob, json, itertools, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.dont_write_bytecode = True
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(v, '1')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, nibabel as nib, pydicom
from nibabel.processing import resample_from_to
from datetime import datetime

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
AZ = AGE / 'anzhen_hf_122'
OUT = AGE / 'figure5_bmi_hf'
DICOM = Path('/mnt/HDD_3/FDG/Anzhen_heart_failure/imaging/dicom')
CT = AGE / 'age2_pet_connectomes' / 'PETCT_external_validation'
CT_ROI = {'brain': ('organ', [90]), 'spleen': ('organ', [1]), 'kidney': ('organ', [2, 3]), 'liver': ('organ', [5]),
          'stomach': ('organ', [6]), 'pancreas': ('organ', [7]), 'adrenal_glands': ('organ', [8, 9]),
          'lung': ('organ', [10, 11, 12, 13, 14]), 'thyroid_gland': ('organ', [17]), 'intestine': ('organ', [18, 19, 20]),
          'heart': ('organ', [51]), 'subcutaneous_fat': ('tissue', [1]), 'torso_fat': ('tissue', [2]),
          'skeletal_muscle': ('tissue', [3]), 'vertebrae': ('organ', list(range(26, 51)))}
NAMES = list(CT_ROI)
SEGF = {'organ': ('organ/CT_WB_seg_seg.nii.gz', 'organ/PET_WB_seg_seg.nii.gz'),
        'tissue': ('tissue/CT_WB_tissue_tissue.nii.gz', 'tissue/PET_WB_tissue_tissue.nii.gz')}


def tm(s):
    return datetime.strptime(str(s).split('.')[0][:6], '%H%M%S')


def find_wb_series(folder):
    cands = []
    for pat in [f'S000?/*/{folder}/*', f'S000?/*/*/{folder}/*', f'S000?/*/*/{folder}/*/*']:
        cands += [Path(p) for p in glob.glob(str(DICOM / pat)) if os.path.isdir(p)]
    wb = [c for c in cands if re.search(r'PET_WB', c.name, re.I) and 'UNCORR' not in c.name.upper() and 'MU_MAP' not in c.name.upper()]
    return wb, cands


def dicom_info(folder):
    wb, cands = find_wb_series(folder)
    row = dict(folder=folder, n_wb_series=len(wb), wb_series=';'.join(str(w.relative_to(DICOM)) for w in wb),
               brain_series=';'.join(c.name for c in cands if 'PET_BRAIN' in c.name.upper()))
    if not wb:
        return row
    w = wb[0]
    files = sorted(f for f in w.iterdir() if f.is_file())
    d = pydicom.dcmread(str(files[0]), stop_before_pixels=True)
    r = d.RadiopharmaceuticalInformationSequence[0]
    nuc = ''
    try:
        nuc = r.RadionuclideCodeSequence[0].CodeMeaning
    except Exception:
        pass
    dose = float(r.RadionuclideTotalDose)
    inj = tm(r.RadiopharmaceuticalStartTime)
    acq, ser = tm(d.AcquisitionTime), tm(d.SeriesTime)
    el_acq = (acq - inj).total_seconds() / 60
    el_ser = (ser - inj).total_seconds() / 60
    weight = float(d.get('PatientWeight') or np.nan)
    height = float(d.get('PatientSize') or np.nan)
    swapped = False
    if height < 1.0 and 130 <= weight <= 210 and 30 <= height * 100 <= 130:   # obvious weight/height entry swap
        weight, height, swapped = height * 100, weight / 100, True
    lam = np.log(2) / 110  # identical rule to the PET/CT healthy header table (organize_data.py: FDG half-life 110 min)
    acqs = sorted({str(pydicom.dcmread(str(f), stop_before_pixels=True).AcquisitionTime) for f in files[::max(1, len(files) // 6)]})
    row.update(n_files=len(files), Manufacturer=str(d.get('Manufacturer', '')), Model=str(d.get('ManufacturerModelName', '')),
               Software=str(d.get('SoftwareVersions', '')), Recon=str(d.get('ReconstructionMethod', '')),
               Kernel=str(d.get('ConvolutionKernel', '')), Units=str(d.get('Units', '')),
               DecayCorrection=str(d.get('DecayCorrection', '')), CorrectedImage=str(d.get('CorrectedImage', '')),
               SeriesDescription=str(d.get('SeriesDescription', '')), StudyDate=str(d.StudyDate), PatientSex=str(d.get('PatientSex', '')),
               PatientAge=str(d.get('PatientAge', '')), PatientBirthDate=str(d.get('PatientBirthDate', '')),
               DicomName=str(d.get('PatientName', '')), weight_kg=weight, height_m=height,
               BMI=weight / height ** 2 if height and height > 0 else np.nan,
               dose_Bq=dose, half_life_s=float(r.get('RadionuclideHalfLife') or np.nan), nuclide=nuc,
               inj_time=str(r.RadiopharmaceuticalStartTime), acq_time=str(d.AcquisitionTime), series_time=str(d.SeriesTime),
               n_distinct_acq_times_sampled=len(acqs), uptake_min_acq=el_acq, uptake_min_series=el_ser,
               SUV_ratio=weight * 1000 / (dose * np.exp(-lam * el_acq)),
               SUV_ratio_series=weight * 1000 / (dose * np.exp(-lam * el_ser)),
               weight_height_swapped_fixed=swapped, glucose=str(d.get('AdditionalPatientHistory', '') or d.get('PatientComments', '')))
    return row


def seg_check(folder, suv_ratio):
    p = AZ / 'nifti' / folder
    row = dict(folder=folder, files=';'.join(sorted(x.name for x in p.iterdir())),
               seg_files=';'.join(sorted(str(x.relative_to(AZ / 'seg' / folder)) for x in (AZ / 'seg' / folder).rglob('*.nii*'))),
               json_files=len(list(p.glob('*.json'))))
    img = nib.load(str(p / 'PET_WB.nii.gz'))
    h = img.header
    row.update(pet_shape=str(img.shape), pet_zooms=str(tuple(np.round(h.get_zooms(), 3))), descrip=h['descrip'].tobytes().decode(errors='ignore').strip('\x00'),
               scl_slope=str(h['scl_slope']), scl_inter=str(h['scl_inter']))
    pet = img.get_fdata(dtype=np.float32)
    row.update(pet_p99=float(np.percentile(pet, 99)), pet_max=float(pet.max()))
    sr = suv_ratio if np.isfinite(suv_ratio) else 1.0
    pet = pet * sr
    for src, (ctf, petf) in SEGF.items():
        segim = nib.load(str(AZ / 'seg' / folder / ctf))
        arr = np.asanyarray(segim.dataobj)
        labs = np.unique(arr)
        row[f'{src}_labels'] = ' '.join(str(int(x)) for x in labs)
        row[f'{src}_ct_grid_eq_ctimg'] = bool(segim.shape == nib.load(str(p / 'CT_WB.nii.gz')).shape)
        compact = nib.Nifti1Image(arr.astype(np.uint8), segim.affine)
        resampled = segim.shape != img.shape or not np.allclose(segim.affine, img.affine, atol=1e-4, rtol=0)
        seg = np.asanyarray(resample_from_to(compact, img, order=0).dataobj) if resampled else arr
        row[f'{src}_resampled_to_pet'] = resampled
        pseg = np.asanyarray(nib.load(str(AZ / 'seg' / folder / petf)).dataobj)
        row[f'{src}_petseg_agree_fg'] = float((pseg[(pseg > 0) | (seg > 0)] == seg[(pseg > 0) | (seg > 0)]).mean()) if pseg.shape == seg.shape else np.nan
        for name, (s, labels) in CT_ROI.items():
            if s != src:
                continue
            m = np.isin(seg, labels) & np.isfinite(pet)
            row[f'n_{name}'] = int(m.sum())
            row[f'SUVmean_{name}'] = float(pet[m].mean()) if m.any() else np.nan
            if name == 'brain':
                row['n_brain_ctgrid'] = int(np.isin(arr, labels).sum())
    return row


def pinyin_keys(name):
    from pypinyin import pinyin, Style
    return {''.join(c).upper() for c in itertools.product(*pinyin(name, style=Style.NORMAL, heteronym=True))}


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def fkey(f):
    return re.sub(r'[^A-Z]', '', re.split(r'_?(PET|ECT|\d)', f.upper(), maxsplit=1)[0])


def main():
    folders = sorted(x.name for x in (AZ / 'nifti').iterdir() if x.is_dir())
    with ProcessPoolExecutor(8) as ex:
        dic = pd.DataFrame(list(ex.map(dicom_info, folders)))
    dic.to_csv(OUT / 'private' / 'step0_dicom_by_folder.csv', index=False)
    # ---- matching (BLIND: only name, date, age, gender) ----
    clin = pd.read_excel(OUT / 'input' / 'anzhen_os.xlsx', sheet_name='anzhen_observation',
                         usecols=lambda c: str(c).strip() in ('name', '检查日期', 'age', 'gender'))
    clin.columns = [str(c).strip() for c in clin.columns]
    assert set(clin.columns) == {'name', '检查日期', 'age', 'gender'}, clin.columns
    clin['AZ_ID'] = [f'AZ{i + 1:03d}' for i in range(len(clin))]
    clin['exam'] = pd.to_datetime(clin['检查日期'])
    dic['key'] = dic.folder.map(fkey)
    dic['date'] = pd.to_datetime(dic.StudyDate, format='%Y%m%d', errors='coerce')
    rows, used = [], set()
    for r in clin.itertuples():
        name = str(r.name).strip()
        keys = pinyin_keys(name)
        best = []
        for d in dic.itertuples():
            k = d.key
            exact = k in keys or any(k == x * 2 for x in keys)
            dist = min(lev(k, x) for x in keys)
            dd = abs((d.date - r.exam).days) if pd.notna(d.date) else 9999
            if exact and dd <= 14:   # rule fixed before outcomes: exact pinyin, |date diff| <= 14 d (flag > 7)
                best.append((0, dd, d.folder, 'pinyin_exact'))
            elif dist <= 2 and dd == 0:
                best.append((1, dd, d.folder, f'pinyin_fuzzy(lev={dist}),date_exact'))
        best.sort()
        rec = dict(AZ_ID=r.AZ_ID, name=name, exam_date=r.exam.strftime('%Y%m%d'), age=r.age, gender=r.gender)
        if best and best[0][2] not in used:
            b = best[0]
            used.add(b[2])
            dd = dic.set_index('folder').loc[b[2]]
            rec.update(folder=b[2], method=b[3], date_diff_days=b[1], n_candidates=len(best),
                       dicom_sex=dd.PatientSex, dicom_age=dd.PatientAge,
                       sex_agree=(dd.PatientSex == ('M' if r.gender == 1 else 'F')))
        else:
            rec.update(folder=None, method='unmatched', n_candidates=len(best))
        rows.append(rec)
    m = pd.DataFrame(rows)
    m.to_csv(OUT / 'private' / 'name_to_id.csv', index=False, encoding='utf-8-sig')
    m[m.folder.isna()].to_csv(OUT / 'private' / 'unmatched.csv', index=False, encoding='utf-8-sig')
    unused = sorted(set(folders) - used)
    pd.Series(unused, name='folder').to_csv(OUT / 'private' / 'unused_folders.csv', index=False)
    print('matched', m.folder.notna().sum(), 'unmatched', m.folder.isna().sum(), 'unused folders', len(unused))
    print(m.method.value_counts().to_string())
    print('sex disagreement', int((m.sex_agree == False).sum()))
    # ---- seg / SUV check per matched folder ----
    mm = m[m.folder.notna()].merge(dic, on='folder', how='left')
    with ProcessPoolExecutor(8) as ex:
        seg = pd.DataFrame(list(ex.map(seg_check, mm.folder, mm.SUV_ratio.fillna(np.nan))))
    allm = mm.merge(seg, on='folder')
    allm.to_csv(OUT / 'private' / 'step0_full.csv', index=False, encoding='utf-8-sig')
    drop = ['name', 'folder', 'DicomName', 'PatientBirthDate', 'wb_series', 'brain_series', 'key', 'files', 'seg_files', 'exam_date',
            'inj_time', 'acq_time', 'series_time', 'StudyDate', 'date']
    pub = allm.drop(columns=[c for c in drop if c in allm.columns])
    pub.to_csv(OUT / 'anzhen' / 'qc' / 'step0_inventory.csv', index=False)
    print(pub.describe(include='all').T.to_string())


if __name__ == '__main__':
    main()
