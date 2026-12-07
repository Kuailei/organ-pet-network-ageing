"""R8 Dixon fat fraction / CT fat index mediation (Figure 3 f): locked configuration and shared helpers.
Images, segmentations, PET and all earlier results are READ ONLY. Every output goes to R8_fat_mediation/runs/<config_hash>[_pilot]/."""
import os
import sys
import json
import hashlib
import subprocess
from pathlib import Path

sys.dont_write_bytecode = True
for _v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_v] = '1'
os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np   # noqa: E402
import pandas as pd  # noqa: E402

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
OUT = AGE / 'R8_fat_mediation'
CODE = OUT / 'code'
MRW = Path('/mnt/HDD_1/Screen/MR_WholeBody/data/Processed')            # BASE_DIR/Processed of the PET/MRI cohort (actual location)
CTP = Path('/mnt/HDD_1/Screen/Shaoyifu_screen/data/Processed/HC')        # PET/CT processed data (moved to HC/)
DISC = AGE / 'age_pet_connectomes'
SRC = DISC / 'individual_connectome_results' / 'all_1cd32a1d4672'
CTV = AGE / 'age2_pet_connectomes' / 'PETCT_external_validation'
SENS = AGE / 'sensitivity_extreme_scans' / 'runs' / '33be5720fd2d'
EXCL = AGE / 'sensitivity_extreme_scans' / 'exclusion_lists'
R7RUN = AGE / 'R7_metric_benchmark' / 'runs' / '937f8570af28'
RSCRIPT = '/home/hanfei/miniconda3/envs/R452/bin/Rscript'
PILOT = os.environ.get('R8_PILOT', '0') == '1'
WORKERS = min(12, int(os.environ.get('R8_WORKERS', '12')))

NAMES = ['brain', 'spleen', 'kidney', 'liver', 'stomach', 'pancreas', 'adrenal_glands', 'lung', 'thyroid_gland',
         'intestine', 'heart', 'subcutaneous_fat', 'torso_fat', 'skeletal_muscle', 'vertebrae']
IU = np.triu_indices(15, 1)
EDGE_ID = [f'{NAMES[i]}__{NAMES[j]}' for i, j in zip(*IU)]
KEY_EDGES = dict(convergent=['pancreas__skeletal_muscle', 'skeletal_muscle__vertebrae', 'pancreas__subcutaneous_fat', 'pancreas__torso_fat'],
                 divergent=['spleen__pancreas', 'spleen__vertebrae'])
KEY6 = KEY_EDGES['convergent'] + KEY_EDGES['divergent']
CURVE_ORGANS = ['pancreas', 'adrenal_glands', 'vertebrae', 'skeletal_muscle', 'liver', 'spleen']

# MR segmentation (TotalSegmentator total_mr + tissue_types_mr, seg_labels.py) -> 15 nodes; thyroid has no total_mr label
MR_ROI = {'brain': ('organ', [50]), 'spleen': ('organ', [1]), 'kidney': ('organ', [2, 3]), 'liver': ('organ', [5]), 'stomach': ('organ', [6]),
          'pancreas': ('organ', [7]), 'adrenal_glands': ('organ', [8, 9]), 'lung': ('organ', [10, 11]), 'thyroid_gland': ('organ', []),
          'intestine': ('organ', [13, 14, 15]), 'heart': ('organ', [22]), 'subcutaneous_fat': ('tissue', [1]), 'torso_fat': ('tissue', [2]),
          'skeletal_muscle': ('tissue', [3]), 'vertebrae': ('organ', [19])}
# CT segmentation (TotalSegmentator total, 117 labels) -> identical to the PET/CT age analysis (06_petct_external_validation.py CT_ROI)
CT_ROI = {'brain': ('organ', [90]), 'spleen': ('organ', [1]), 'kidney': ('organ', [2, 3]), 'liver': ('organ', [5]), 'stomach': ('organ', [6]),
          'pancreas': ('organ', [7]), 'adrenal_glands': ('organ', [8, 9]), 'lung': ('organ', [10, 11, 12, 13, 14]), 'thyroid_gland': ('organ', [17]),
          'intestine': ('organ', [18, 19, 20]), 'heart': ('organ', [51]), 'subcutaneous_fat': ('tissue', [1]), 'torso_fat': ('tissue', [2]),
          'skeletal_muscle': ('tissue', [3]), 'vertebrae': ('organ', list(range(26, 51)))}
# age-analysis PET/MRI masks (spatial_k4000.ROI: seg/<PID>/PET_organ_seg.nii.gz 45-label scheme + PET_tissue_seg_fromMR.nii.gz)
AGE_PETMRI_ROI = {'brain': [41], 'spleen': [1], 'kidney': [2], 'liver': [4], 'stomach': [5], 'pancreas': [6], 'adrenal_glands': [7], 'lung': [8],
                  'thyroid_gland': [11], 'intestine': [12, 13, 14], 'heart': [20], 'vertebrae': [19]}

CONFIG = dict(
    analysis='R8 Dixon fat fraction and CT fat index mediation (Figure 3 f)', config_version=1, pilot=PILOT,
    pilot_design='20 PET/MRI + 20 PET/CT; bootstrap 5' if PILOT else None,
    samples=dict(PETMRI='E7 (863); per analysis complete cases of the mediator', PETCT='all 220'),
    paths=dict(MR=str(MRW), CT=str(CTP), edges_PETMRI=str(SRC / 'all_connectomes.npz'), edges_PETCT=str(CTV / '02_network_scores' / 'all_connectomes.npz'),
               sigma=str(SENS / '03_R5' / 'E7' / '02_age_axis' / 'frozen_age_axis.csv'), R7=str(R7RUN)),
    MR_ROI=MR_ROI, CT_ROI=CT_ROI,
    dixon=dict(files='water: *wfi3d*_w.nii.gz or *mr_t1_water*; fat: *wfi3d*_f.nii.gz or *mr_t1_fat*; if several pairs, the pair whose water image equals '
                     'MR/<PID>/MR_T1_water.nii.gz (segmented image)',
               ff='fat / (fat + water) on magnitude images (signal fat fraction, no T2*/T1/noise correction; called Dixon FF), denominator <= 0 -> missing, '
                  'clipped to [0, 1], stored in percent; statistics in MR space with MR_T1_water_organ_seg / tissue_seg',
               erosion=dict(main=1, sensitivity=[0, 2], structure='3D 6-connectivity', min_voxels=50),
               stats=['median (main)', 'mean', 'P25', 'P75', 'n_valid', 'n_before', 'n_after'],
               qc=dict(flip='subcutaneous FF median < 50% or liver / skeletal-muscle median > 60% -> suspected fat-water swap (excluded); expected SAT > 70%',
                       bands=('subcutaneous FF median per 10 cm z-band (bands with >= 2000 SAT voxels) < 50% -> local swap: all voxels of that band '
                              'removed from every organ (pilot showed swaps at the body ends, 5/20 subjects); subject excluded if the global criterion '
                              'holds on the remaining voxels or if >= 50% of bands are swapped'),
                       noise_floor='brain FF median distribution', images='20 random subjects (seed 20261116), coronal FF + contours')),
    ct=dict(window=[-250, 250], vertebrae=dict(erosion_offset=1, window=[-250, 1000], note='main vertebrae erosion 2 (interior)'),
            erosion=dict(main=1, sensitivity=[0, 2]), fat_index='-HU median', liver_sensitivity='-(liver HU - spleen HU)',
            qc='liver HU median > 100 or < -100, any organ median outside window -> flagged'),
    descriptives=dict(model="index ~ s(age, bs='cr', k=6) + male + BMI5 (+ factor(scanner)), REML; contrast f(68)-f(41), raw and / SD; curves 45-88 step 0.5 "
                            '(observed range)', bmi='Spearman(index, BMI)', R7='Spearman(FF or CT index, R7 fat-like fraction ff_P90) per organ'),
    mediation=dict(edges='W = exp(-ED) from existing all_connectomes.npz (no recomputation)',
                   total="W ~ s(age, bs='cr', k=6) + male + BMI5 (+ factor(scanner)) on the complete-case subset",
                   adjusted="+ s(F_i, bs='cr', k=4) + s(F_j, bs='cr', k=4)", contrast='[f(68) - f(41)] / sigma_e (E7 PET/MRI SD of W)',
                   proportion='(a_total - a_adj) / a_total; reported only if the a_total bootstrap CI excludes 0',
                   bootstrap='subjects resampled with replacement, 2000 replicates (strata sex; PET/CT sex x scanner as R5), both models refitted',
                   paths='a: age contrast of F_i, F_j; b: sign/size of linear F coefficients in the age-adjusted edge model',
                   sensitivity='linear mediators; single organ i or j; erosion 0 / 2; PET/CT without vertebrae mediator; PET/CT liver = -(liver - spleen) HU '
                               '(point estimates; key 6 edges)',
                   missing_mediator='organ without mediator (PET/MRI thyroid: no MR label) -> edge adjusted only for the available organ in the 105-edge summary; '
                                    'flagged',
                   summary='Figure 1 significant convergent vs divergent edges (E7 PET/MRI q<0.05) with total CI excluding 0 in that cohort: median proportion, '
                           'difference, bootstrap CI (same eligible edge set in every replicate)', B=5 if PILOT else 2000, seed=20261118),
    decision_rules=dict(
        fattening='PET/MRI >= 3 convergent key edges with proportion CI excluding 0 AND convergent - divergent median proportion CI > 0 AND PET/CT same direction '
                  '(PET/CT difference > 0) -> convergence partly explained by tissue fattening',
        pancreas_only='only pancreas-containing convergent edges explained (CI excludes 0), skeletal_muscle__vertebrae not -> fattening mainly pancreas',
        technical='PET/MRI significant but PET/CT not significant or opposite -> possible Dixon attenuation-correction coupling; downgrade',
        nonspecific='convergent vs divergent difference CI includes 0 -> not specific'),
    resources=dict(max_cpus=12, threads=1, total_budget='<= 24 cores together with R7 (user, 2026-11-16); R8 runs in parallel with R7 at 12 workers'),
)


def config_hash():
    return hashlib.sha256(json.dumps(CONFIG, sort_keys=True, default=str, ensure_ascii=False).encode()).hexdigest()[:12]


RUN = OUT / 'runs' / (config_hash() + ('_pilot' if PILOT else ''))
DIRS = ['00_mapping', '01_dixon_ff', '02_ct_hu', '03_qc', '04_fat_descriptives', '05_mediation', '06_figures', '07_source_data', '08_report', 'logs']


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
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(float(o)) else float(o)
    return o


def js(obj, path):
    Path(path).write_text(json.dumps(_clean(obj), ensure_ascii=False, indent=2, default=str, allow_nan=False))


def rjs(path):
    return json.loads(Path(path).read_text())


def run_r(script, *args, log=None):
    p = subprocess.run([RSCRIPT, str(script), *map(str, args)], text=True, capture_output=True, env={**os.environ, 'R8_WORKERS': str(WORKERS)})
    if log:
        Path(log).write_text(p.stdout + '\n' + p.stderr)
    if p.returncode:
        raise RuntimeError(f'{script} failed: ' + p.stderr[-3000:])
    return p


def mark(stage, info=None):
    js(dict(stage=stage, info=info or {}), RUN / 'logs' / f'{stage}.done')


def subjects(co):
    return pd.read_csv(RUN / '00_mapping' / f'subjects_{co}.csv', dtype={'PID': str, 'clinical_pid': str})


def bh(p):
    from statsmodels.stats.multitest import multipletests
    p = np.asarray(p, float); q = np.full_like(p, np.nan); ok = np.isfinite(p)
    if ok.any():
        q[ok] = multipletests(p[ok], method='fdr_bh')[1]
    return q


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return (float(np.quantile(x, .025)), float(np.quantile(x, .975))) if len(x) else (np.nan, np.nan)
