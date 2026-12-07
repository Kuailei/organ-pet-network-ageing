"""R1 test-retest: locked configuration and shared helpers.

All upstream directories are READ ONLY. Every output goes below
/mnt/HDD_1/HDD2_users/hanfei/age/R1_test_retest/runs/<config_hash>/.
"""
import os
import sys
import json
import hashlib
from pathlib import Path

sys.dont_write_bytecode = True  # never write __pycache__ into read-only upstream dirs
for _v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ.setdefault(_v, '1')

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
R1 = AGE / 'R1_test_retest'
CODE = R1 / 'code'
QUADRA = Path('/mnt/HDD_1/HDD2_users/hanfei/lung_cancer/QUADRA_HC')
SEG = QUADRA / 'QUADRA_HC_processed_total_tissue' / 'seg'
IMG = QUADRA / 'QUADRA_HC' / 'Imaging Data'
DEMO = QUADRA / 'QUADRA_HC' / 'Demographics (All).xlsx'
DISC = AGE / 'age_pet_connectomes'
ROOT = AGE / 'age2_pet_connectomes'
CT = ROOT / 'PETCT_external_validation'
R5_RUN = AGE / 'R5_obesity_direction' / 'runs' / '5cd2063a451c'
R3_DISC = DISC / 'coaging_results' / 'coaging_246be65e8a64'
RSCRIPT = '/home/hanfei/miniconda3/envs/R452/bin/Rscript'

sys.path.insert(0, str(DISC))
import spatial_k4000 as frozen  # noqa: E402  frozen ALGO / compress / distribution / ed_sorted

NAMES = ['brain', 'spleen', 'kidney', 'liver', 'stomach', 'pancreas', 'adrenal_glands', 'lung',
         'thyroid_gland', 'intestine', 'heart', 'subcutaneous_fat', 'torso_fat', 'skeletal_muscle',
         'vertebrae']
# Locked after label audit (00_audit.py): QUADRA segmentations are TotalSegmentator v2 'total'
# (117 labels) + 'tissue_types' -> identical scheme to PET/CT CT_ROI in 06_petct_external_validation.py
ROI_MAP = {'brain': ('organ', [90]), 'spleen': ('organ', [1]), 'kidney': ('organ', [2, 3]),
           'liver': ('organ', [5]), 'stomach': ('organ', [6]), 'pancreas': ('organ', [7]),
           'adrenal_glands': ('organ', [8, 9]), 'lung': ('organ', [10, 11, 12, 13, 14]),
           'thyroid_gland': ('organ', [17]), 'intestine': ('organ', [18, 19, 20]),
           'heart': ('organ', [51]), 'subcutaneous_fat': ('tissue', [1]),
           'torso_fat': ('tissue', [2]), 'skeletal_muscle': ('tissue', [3]),
           'vertebrae': ('organ', list(range(26, 51)))}
DISPLAY = {'brain': 'Brain', 'spleen': 'Spleen', 'kidney': 'Kidneys', 'liver': 'Liver',
           'stomach': 'Stomach', 'pancreas': 'Pancreas', 'adrenal_glands': 'Adrenal glands',
           'lung': 'Lungs', 'thyroid_gland': 'Thyroid', 'intestine': 'Intestine', 'heart': 'Heart',
           'subcutaneous_fat': 'Subcutaneous adipose tissue', 'torso_fat': 'Visceral adipose tissue',
           'skeletal_muscle': 'Skeletal muscle', 'vertebrae': 'Vertebrae'}
SESSIONS = ['Test', 'Retest']
K = 4000
MIN_VOXELS = 20  # individual_connectomes.MIN_VOXELS and 06 script (<20 -> fail)
GRID_ATOL = 1e-4  # 06 script affine tolerance

CONFIG = dict(
    analysis='R1 test-retest reliability of individualized metabolic connectomes',
    config_version=1,
    cohort='QUADRA_HC (48 healthy volunteers, Test/Retest)',
    seg_root=str(SEG), image_root=str(IMG), demographics=str(DEMO),
    pet_file_pattern='{PID}_{session}_PT-SUV.nii.gz',
    pet_units='SUVbw already applied by data provider (PT-SUV); SUV_ratio = 1, never re-multiplied',
    roi_map=ROI_MAP, nodes=NAMES, K=K, algo=frozen.ALGO, min_voxels=MIN_VOXELS, grid_atol=GRID_ATOL,
    seg_preference='PET_*_seg if grid matches PET (atol 1e-4), else CT_*_seg nearest-neighbour to PET grid',
    distance="D = 2E|X-Y| - E|X-X'| - E|Y-Y'| (spatial_k4000.ed_sorted, weighted, = scipy energy_distance**2)",
    similarity='W = exp(-D), diagonal 0',
    edge_order='upper triangle row-major (np.triu_indices(15,1))',
    icc=dict(primary='ICC(2,1) absolute agreement single', secondary='ICC(3,1) consistency',
             bootstrap_B=2000, seed=20261111, analytic_ci='McGraw-Wong F-based'),
    mdc='MDC95 = 1.96*sqrt(2)*wSD; wSD = sqrt(sum d^2 / 2n)',
    r5_axis=str(R5_RUN / '02_age_axis' / 'frozen_age_axis.csv'),
    r5_axis_sha256='dcc93d020b3717e535dede0cb04ba62a8e7bc8a3296a9d1903af97c8570a2ba7',
    r5_projection=str(R5_RUN / '04_projection' / 'projection_summary.csv'),
    r3_petmri=str(R3_DISC / 'residual_correlation.csv'),
    r3_petmri_edges=str(R3_DISC / 'coaging_edges.csv'),
    r3_petct_edges=str(CT / '05_coaging' / 'validation_coaging_edges.csv'),
    organ_score='organ_vulnerability.mean_reference_energy (exact mean individual ED)',
    reference_primary='PET/CT young reference age<45 (02_network_scores/young_reference_subjects.csv, n=88)',
    reference_secondary='leave-one-out within-session typicality among QUADRA subjects with the organ in both sessions',
    fingerprint=dict(n_perm=4999, seed=20261111),
    qap=dict(n_perm=4999, seed=20261111, statistic='Spearman over 105 off-diagonal elements, two-sided |rho|'),
    sample_size=dict(alpha=0.05, power=[0.8, 0.9], deltas=[0.25, 0.5, 1.0, 'R5 PETCT c']),
    glucose='descriptive only if available; not available in QUADRA_HC demographics',
    resources=dict(max_cpus=12, image_workers=12),
)


def config_hash():
    return hashlib.sha256(json.dumps(CONFIG, sort_keys=True, default=str).encode()).hexdigest()[:12]


RUN = R1 / 'runs' / config_hash()
DIRS = ['00_QC', '01_inputs', '02_compression', '03_networks', '04_reliability', '05_derived_scores',
        '06_noise_structure', '07_figures', '08_source_data', '09_report', 'logs']


def ensure_dirs():
    for d in DIRS:
        (RUN / d).mkdir(parents=True, exist_ok=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()


def _clean(o):
    import math
    import numpy as _np
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (_np.integer,)):
        return int(o)
    if isinstance(o, (_np.bool_,)):
        return bool(o)
    if isinstance(o, (float, _np.floating)):
        return None if not math.isfinite(float(o)) else float(o)
    return o


def js(obj, path):
    """JSON writer; NaN/Inf -> null so that R/jsonlite can parse it."""
    Path(path).write_text(json.dumps(_clean(obj), ensure_ascii=False, indent=2, default=str, allow_nan=False))


def subjects():
    return sorted(p.name for p in SEG.iterdir() if p.is_dir() and p.name.startswith('QUADRA_HC_'))


def session_paths(pid, ses):
    s = SEG / pid / ses
    return dict(pet=IMG / pid / ses / f'{pid}_{ses}_PT-SUV.nii.gz',
                pet_organ=s / 'PET_organ_seg.nii.gz', pet_tissue=s / 'PET_tissue_seg.nii.gz',
                ct_organ=s / 'CT_organ_seg.nii.gz', ct_tissue=s / 'CT_tissue_seg.nii.gz')


IU = __import__('numpy').triu_indices(15, 1)
EDGE_IDS = [f'{NAMES[i]}__{NAMES[j]}' for i, j in zip(*IU)]
