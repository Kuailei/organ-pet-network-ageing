"""R3 global SUV-scale check: locked configuration and shared helpers.
Upstream directories are READ ONLY; all outputs go to R3_global_scale_check/runs/<config_hash>/."""
import os
import sys
import json
import hashlib
from pathlib import Path

sys.dont_write_bytecode = True
for _v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ.setdefault(_v, '1')
os.environ.setdefault('MPLBACKEND', 'Agg')

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
R3 = AGE / 'R3_global_scale_check'
CODE = R3 / 'code'
DISC = AGE / 'age_pet_connectomes'
ROOT = AGE / 'age2_pet_connectomes'
CT = ROOT / 'PETCT_external_validation'
R5_RUN = AGE / 'R5_obesity_direction' / 'runs' / '5cd2063a451c'
S04 = DISC / 'organ_vulnerability_results' / 'organ_vulnerability_6d4b0dce22d3'
S05 = DISC / 'coaging_results' / 'coaging_246be65e8a64'       # hash-verified (output_hashes.json)
S05_ALT = DISC / 'coaging_results' / 'coaging_38fff343b896'   # named in prompt; numerically identical, no output_hashes.json
DISC_SUBJ = DISC / 'individual_connectome_results' / 'all_1cd32a1d4672' / 'subjects'
RSCRIPT = '/home/hanfei/miniconda3/envs/R452/bin/Rscript'
os.environ.setdefault('GAM_RSCRIPT', RSCRIPT)

sys.path.insert(0, str(DISC))
import organ_vulnerability as ov   # noqa: E402  frozen mean_reference_energy
import organ_aging_common as oac   # noqa: E402  frozen fit_organs (mgcv backend)
import coaging                     # noqa: E402  frozen residual_inference / correlation

NAMES = ['brain', 'spleen', 'kidney', 'liver', 'stomach', 'pancreas', 'adrenal_glands', 'lung', 'thyroid_gland',
         'intestine', 'heart', 'subcutaneous_fat', 'torso_fat', 'skeletal_muscle', 'vertebrae']
DISPLAY = {'brain': 'Brain', 'spleen': 'Spleen', 'kidney': 'Kidneys', 'liver': 'Liver', 'stomach': 'Stomach',
           'pancreas': 'Pancreas', 'adrenal_glands': 'Adrenal glands', 'lung': 'Lungs', 'thyroid_gland': 'Thyroid',
           'intestine': 'Intestine', 'heart': 'Heart', 'subcutaneous_fat': 'Subcutaneous adipose tissue',
           'torso_fat': 'Visceral adipose tissue', 'skeletal_muscle': 'Skeletal muscle', 'vertebrae': 'Vertebrae'}
COHORTS = ['PETMRI', 'PETCT']
# Cache key mapping verified on the actual files (00_inputs.py)
KEYS = {'PETMRI': ('__suv', '__weight'), 'PETCT': ('__x', '__w')}
# Original seeds: PET/MRI stage 05 used 20260917; PET/CT replication used SEED=20260920 (06 script).
SEEDS = {'PETMRI': 20260917, 'PETCT': 20260920}
SCORE_VARIANTS = ['V0', 'V1', 'V2', 'V3']        # variants that change organ scores
COAGING_VARIANTS = ['V0', 'V1', 'V2', 'V3', 'V4', 'V5_V0', 'V5_V1']
PILOT = os.environ.get('R3_PILOT', '0') == '1'
WORKERS = min(12, int(os.environ.get('R3_WORKERS', '12')))

CONFIG = dict(
    analysis='R3 global SUV scale check', config_version=1, pilot=PILOT,
    pilot_design='PET/MRI and PET/CT: 15 young-reference + 65 non-reference subjects (random, seed 1); 99 permutations, 100 bootstrap' if PILOT else None,
    stage04=str(S04), stage05=str(S05), stage05_named_in_prompt=str(S05_ALT), petct=str(CT), r5_subjects=str(R5_RUN / '01_inputs'),
    organ_score='organ_vulnerability.mean_reference_energy (exact mean individual ED; LOO for reference members)',
    reference='age < 45 (stage04 analysis_subjects.is_young_reference; PET/CT young_reference_subjects.csv)',
    gam="A ~ s(age,bs='cr',k=6) + male + BMI_c (organ_aging_gam.R, REML); V4 adds log(m_median)",
    inference=dict(n_permutations=99 if PILOT else 4999, n_bootstrap=100 if PILOT else 1000, seeds=SEEDS,
                   function='coaging.residual_inference'),
    global_level=dict(primary='weighted median of pooled 15-organ compressed points (weights = voxel counts)',
                      secondary='weighted mean of pooled points'),
    variants=dict(V0='original SUV', V1='SUV / m_median (targets and references)', V2='SUV / m_mean',
                  V3='SUL = SUV * q_SUL (R5 Janmahasatian LBM/weight)', V4='original scores; GAM + log(m_median)',
                  V5='remove PC1 of standardized residuals (V0 and V1), recompute correlations'),
    qap=dict(n_perm=99 if PILOT else 4999, seed=20260917),
    median_boot=dict(B=100 if PILOT else 1000, seed=20260917),
    tolerances=dict(score_abs=1e-9, r_abs=1e-8),
    classification_rules=dict(  # operationalisation of prompt §6, locked before full-run results
        positive='V1 median r bootstrap 95% CI lower bound > 0',
        structure='V1 vs V0 Spearman > 0 with QAP P < 0.05',
        hub='kidney, liver and pancreas all within top 5 of V1 organ participation',
        replication='V1 PET/MRI vs PET/CT Spearman > 0 with QAP P < 0.05',
        retained_level='relative median r (V1/V0) >= 0.75',
        class_1='positive AND retained_level AND structure AND hub AND replication -> not caused by global scale',
        class_2='positive AND structure AND NOT retained_level -> partly global, organ-specific co-ageing persists (report both versions)',
        class_3='NOT positive OR NOT structure -> co-ageing mainly reflects global uptake level',
        other='any remaining combination reported as mixed with each criterion listed',
        primary_cohort='PETMRI; PETCT classified with the same rules and reported alongside'),
    resources=dict(max_cpus=12),
)


def config_hash():
    return hashlib.sha256(json.dumps(CONFIG, sort_keys=True, default=str).encode()).hexdigest()[:12]


RUN = R3 / 'runs' / (config_hash() + ('_pilot' if PILOT else ''))
DIRS = ['00_QC', '01_reproduce_V0', '02_global_level', '03_organ_scores', '04_gam_residuals', '05_coaging', '06_pca',
        '07_figures', '08_source_data', '09_report', 'logs']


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
    import numpy as np
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(float(o)) else float(o)
    return o


def js(obj, path):
    Path(path).write_text(json.dumps(_clean(obj), ensure_ascii=False, indent=2, default=str, allow_nan=False))


def cache_path(cohort, pid):
    return (DISC_SUBJ if cohort == 'PETMRI' else CT / 'subjects') / pid / 'compressed_K4000.npz'


def load_cohort(cohort):
    """Frozen cohort table, reference mask, original organ scores, R5 SUL factors."""
    import numpy as np
    import pandas as pd
    if cohort == 'PETMRI':
        d = pd.read_csv(S04 / 'analysis_subjects.csv', dtype={'PID': str, 'subject_key': str})
        with np.load(S04 / 'organ_deviation.npz') as z:
            assert np.array_equal(z['PID'].astype(str), d.PID.to_numpy(str)) and list(z['roi_names'].astype(str)) == NAMES
            A0, ref = z['A'].copy(), z['reference'].astype(bool)
        assert np.array_equal(ref, d.is_young_reference.to_numpy(bool))
    else:
        d = pd.read_csv(CT / '00_QC' / 'analysis_subjects.csv', dtype={'PID': str, 'clinical_pid': str, 'imaging_pid': str})
        with np.load(CT / '02_network_scores' / 'organ_deviation.npz') as z:
            assert np.array_equal(z['PID'].astype(str), d.PID.to_numpy(str)) and list(z['roi_names'].astype(str)) == NAMES
            A0, ref = z['A'].copy(), z['reference'].astype(bool)
        yr = pd.read_csv(CT / '02_network_scores' / 'young_reference_subjects.csv', dtype={'PID': str})
        assert set(yr.PID) == set(d.PID[ref]) and np.array_equal(ref, d.age.lt(45).to_numpy())
    sul = pd.read_csv(R5_RUN / '01_inputs' / f'subjects_{cohort}.csv', dtype={'PID': str})[['PID', 'q_SUL', 'LBM_kg', 'SUL_available']]
    d = d.merge(sul, on='PID', how='left', validate='one_to_one')
    d['male'] = (d.gender == 'M').astype(int)
    d['is_ref'] = ref
    if PILOT:
        rng = np.random.default_rng(1)
        keep = np.sort(np.r_[rng.choice(np.flatnonzero(ref), 15, replace=False), rng.choice(np.flatnonzero(~ref), 65, replace=False)])
        d, A0, ref = d.iloc[keep].reset_index(drop=True), A0[keep], ref[keep]
    return d, A0, ref
