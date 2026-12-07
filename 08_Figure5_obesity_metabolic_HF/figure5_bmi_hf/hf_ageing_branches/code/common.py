"""Shared paths and subject tables for the locked plan PLAN.md (v2). Read-only inputs; outputs under hf_ageing_branches/.
Subject tables carry study IDs only (AZxxx, NCxxx, healthy PET/CT PID numbers); folder paths live only in memory."""
import os
import sys
from pathlib import Path
sys.dont_write_bytecode = True
for _v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_v] = '1'
import numpy as np   # noqa: E402
import pandas as pd  # noqa: E402

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
OUT = AGE / 'figure5_bmi_hf'
HB = OUT / 'hf_ageing_branches'; RS = HB / 'results'
A2 = OUT / 'amendment2_reseg'; NI = OUT / 'nicms'; AZ = AGE / 'anzhen_hf_122'
R8 = AGE / 'R8_fat_mediation/runs/cfedae007c14'
SEED = 20261122
# identical to R8 r8_common.CT_ROI (TotalSegmentator total / tissue_types labels)
CT_ROI = {'brain': ('organ', [90]), 'spleen': ('organ', [1]), 'kidney': ('organ', [2, 3]), 'liver': ('organ', [5]), 'stomach': ('organ', [6]),
          'pancreas': ('organ', [7]), 'adrenal_glands': ('organ', [8, 9]), 'lung': ('organ', [10, 11, 12, 13, 14]), 'thyroid_gland': ('organ', [17]),
          'intestine': ('organ', [18, 19, 20]), 'heart': ('organ', [51]), 'subcutaneous_fat': ('tissue', [1]), 'torso_fat': ('tissue', [2]),
          'skeletal_muscle': ('tissue', [3]), 'vertebrae': ('organ', list(range(26, 51)))}
NAMES = list(CT_ROI)
N13 = [n for n in NAMES if n not in ('brain', 'heart')]
VESSEL = {'aorta': 52, 'vena_cava': 63}      # TotalSegmentator 2.0.5 class_map['total'] names verified (aorta, inferior_vena_cava)
CT_CFG = dict(window=(-250, 250), vert_window=(-250, 1000), vert_offset=1, min_voxels=50)   # R8 CONFIG['ct'], dixon min_voxels


def hf_table():
    """122 HFrEF of amendment 2 with CT / segmentation / PET paths and SUV ratio (dose-corrected for AZ002/AZ007)."""
    f = pd.read_csv(A2 / 'results/features_locked.csv'); ids = f.loc[~f.qc_exclude & f.s.notna(), 'AZ_ID']
    s = pd.read_csv(OUT / 'private/step0_full.csv').set_index('AZ_ID').loc[ids]
    k = pd.read_csv(A2 / 'results/dose_check/window_dose_fraction.csv').set_index('AZ_ID').k_correction
    dm = pd.read_csv(A2 / 'results/intermediate/az_demographics.csv').set_index('AZ_ID')
    fixed = set(os.listdir(A2 / 'ct'))
    rows = []
    for az, r in s.iterrows():
        if az in fixed:
            ct = A2 / 'ct' / az / 'CT_WB_fixed.nii.gz'; sd = A2 / 'seg' / az
        else:
            ct = AZ / 'nifti' / r.folder / 'CT_WB.nii.gz'; sd = AZ / 'seg' / r.folder
        rows.append(dict(id=az, cohort='HFrEF', age=float(dm.loc[az, 'age']), male=int(dm.loc[az, 'gender']), BMI=float(r.BMI),
                         ct=str(ct), organ=str(sd / 'organ/CT_WB_seg_seg.nii.gz'), tissue=str(sd / 'tissue/CT_WB_tissue_tissue.nii.gz'),
                         pet=str(AZ / 'nifti' / r.folder / 'PET_WB.nii.gz'),
                         suv_ratio=float(r.SUV_ratio * (k[az] if az in k.index and np.isfinite(k[az]) and az in ('AZ002', 'AZ007') else 1.0)),
                         scanner='Biograph128_mCT'))
    t = pd.DataFrame(rows); assert len(t) == 122
    return t


def nicms_table():
    c = pd.read_csv(NI / 'results/conversion.csv')
    bmi = np.where(c.height_m > 0, c.weight_kg / c.height_m.where(c.height_m > 0) ** 2, np.nan)
    return pd.DataFrame(dict(id=c.id, cohort='NICMS', age=c.age.astype(float), male=(c.sex == 'M').astype(int), BMI=bmi,
                             ct=[str(NI / 'nifti' / i / 'CT_WB.nii.gz') for i in c.id],
                             organ=[str(NI / 'seg' / i / 'organ/CT_WB_seg_seg.nii.gz') for i in c.id],
                             tissue=[str(NI / 'seg' / i / 'tissue/CT_WB_tissue_tissue.nii.gz') for i in c.id],
                             pet=[str(NI / 'nifti' / i / 'PET_WB.nii.gz') for i in c.id], suv_ratio=c.SUV_ratio, scanner='Biograph128_mCT'))


def healthy_map():
    """Healthy PET/CT PID -> study code HC001.. (order of R8 subjects_PETCT); mapping only in OUT/private."""
    s = pd.read_csv(R8 / '00_mapping/subjects_PETCT.csv', dtype={'PID': str}); s = s[s.status == 'ok'].reset_index(drop=True)
    m = dict(zip(s.PID, [f'HC{i + 1:03d}' for i in range(len(s))]))
    f = OUT / 'private/healthy_petct_id_map.csv'
    if not f.exists():
        pd.DataFrame(dict(PID=list(m), id=list(m.values()))).to_csv(f, index=False)
    return m


def healthy_table():
    s = pd.read_csv(R8 / '00_mapping/subjects_PETCT.csv', dtype={'PID': str}); s = s[s.status == 'ok']
    return pd.DataFrame(dict(id=s.PID.map(healthy_map()), cohort='healthy_PETCT', age=s.age.astype(float), male=s.male.astype(int), BMI=s.BMI.astype(float),
                             ct=s.ct, organ=s.organ_seg, tissue=s.tissue_seg, pet=[str(Path(p).parent / 'PET_WB.nii.gz') for p in s.ct],
                             suv_ratio=np.nan, scanner=s.scanner))


def public(t):
    """Drop path columns before writing anything to results/."""
    return t.drop(columns=[c for c in ['ct', 'organ', 'tissue', 'pet'] if c in t.columns])
