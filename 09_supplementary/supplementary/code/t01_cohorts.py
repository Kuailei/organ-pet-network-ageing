"""Supplementary Table 1 (Table S1). Characteristics of the cohorts and acquisition parameters."""
from sstyle import *

rows = {}


def add(col, key, val):
    rows.setdefault(key, {})[col] = val


# ---------------- PET/MRI discovery (E7, n = 863)
mri = pd.read_csv(R7 / '00_QC/subjects_PETMRI.csv')
tc = pd.read_csv(R3B / 'tech_covariates_PETMRI.csv', dtype={'PID': str})[['PID', 'glucose_value']]
mri = mri.merge(tc, on='PID', how='left')
assert len(mri) == 863
mri['dose_kg'] = mri.dose_MBq / mri.weight_kg_dicom

# ---------------- PET/CT replication (n = 220)
ct = pd.read_csv(R7 / '00_QC/subjects_PETCT.csv')
lab = pd.read_csv(F5 / 'metabolic_upstream/results/inputs_HC.csv')
assert len(ct) == 220
ct['dose_kg'] = ct.dose_MBq / ct.weight_kg
lab['TG_HDL'] = lab.TG / lab.HDL_C

# ---------------- test-retest (n = 48)
rt = pd.read_csv(R1 / '08_source_data/FigS_scan_conditions.csv')
assert len(rt) == 48

# ---------------- HFrEF (n = 122) and NICMS (n = 62)
hf = pd.read_csv(F5 / 'anzhen/qc/step0_inventory.csv')
cl = pd.read_csv(F5 / 'two_burden_bnp/data/clinical_verified.csv').rename(columns={'id': 'AZ_ID'})
oc = pd.read_csv(F5 / 'anzhen/az_outcomes.csv')
hf = hf.merge(cl, on='AZ_ID', how='left').merge(oc, on='AZ_ID', how='left')
assert len(hf) == 122
hf['dose_MBq'] = hf.dose_Bq / 1e6
hf['dose_kg'] = hf.dose_MBq / hf.weight_kg
nc = pd.read_csv(F5 / 'nicms/results/conversion.csv')
assert len(nc) == 62
nc['dose_MBq'] = nc.dose_Bq / 1e6
nc['BMI'] = nc.weight_kg / nc.height_m ** 2
nc['dose_kg'] = nc.dose_MBq / nc.weight_kg

cols = {
    'PET/MRI discovery': mri, 'PET/CT replication, all': ct,
    'PET/CT, uMI 550': ct[ct.scanner == 'uMI 550'], 'PET/CT, Discovery MI': ct[ct.scanner == 'Discovery MI'],
    'Test–retest': rt, 'HFrEF': hf, 'NICMS reference': nc,
}
site = {'PET/MRI discovery': 'Shanghai East Hospital', 'PET/CT replication, all': 'Sir Run Run Shaw Hospital',
        'PET/CT, uMI 550': 'Sir Run Run Shaw Hospital', 'PET/CT, Discovery MI': 'Sir Run Run Shaw Hospital',
        'Test–retest': 'Medical University of Vienna (public data)', 'HFrEF': 'Beijing Anzhen Hospital',
        'NICMS reference': 'Beijing Anzhen Hospital'}
scanner = {'PET/MRI discovery': 'uPMR 790 (United Imaging)', 'PET/CT replication, all': 'uMI 550 / Discovery MI',
           'PET/CT, uMI 550': 'uMI 550 (United Imaging)', 'PET/CT, Discovery MI': 'Discovery MI (GE HealthCare)',
           'Test–retest': 'Biograph Vision Quadra (Siemens)', 'HFrEF': 'Biograph mCT (Siemens)',
           'NICMS reference': 'Biograph mCT (Siemens)'}
recon = {'PET/MRI discovery': 'OSEM-TOF-PSF, 4.0 × 4.0 × 2.8 mm, 4-mm Gaussian',
         'PET/CT replication, all': 'see scanner columns',
         'PET/CT, uMI 550': 'HYPER DPR (strength 3), 2.34 × 2.34 × 2.85 mm',
         'PET/CT, Discovery MI': 'Q.Clear, 1.95 × 1.95 × 2.79 mm',
         'Test–retest': 'provider SUV images (ref. 35)', 'HFrEF': 'PSF + TOF (2 i, 21 s), 2-mm Gaussian',
         'NICMS reference': 'PSF + TOF (2 i, 21 s), 2-mm Gaussian'}
segm = {'PET/MRI discovery': 'MR (registered to PET)', 'Test–retest': 'CT'}

for c, d in cols.items():
    add(c, 'Site', site[c])
    add(c, 'Scanner', scanner[c])
    add(c, 'Reconstruction / voxel size', recon[c])
    add(c, 'Segmentation image', segm.get(c, 'CT'))
    add(c, 'n', f'{len(d)}')
    add(c, 'Age, years, mean ± SD', mean_sd(d.age))
    add(c, 'Age, years, range', rng(d.age))
    if c == 'Test–retest':
        male = d.sex.eq('M')
    elif c == 'HFrEF':
        male = d.gender.eq(1)
    elif c == 'NICMS reference':
        male = d.sex.eq('M')
    else:
        male = d.male.eq(1)
    add(c, 'Men, n (%)', n_pct(male))
    bmi = d.Test_BMI if c == 'Test–retest' else d.BMI
    add(c, 'BMI, kg m⁻², mean ± SD', mean_sd(bmi))
    if c == 'Test–retest':
        add(c, 'Injected activity, MBq, median (IQR)', med_iqr(d.Test_dose_MBq, 0) + ' (session 1)')
        add(c, 'Injected activity, MBq kg⁻¹, median (IQR)', med_iqr(d.Test_dose_MBq / d.Test_weight_kg, 2))
        add(c, 'Uptake time, min, median (IQR)', med_iqr(d.Test_uptake_min, 0) + ' (session 1)')
        add(c, 'Interval between sessions, days, median (range)',
            f'{d.interval_scan_d.median():.0f} ({rng(d.interval_scan_d)})')
    else:
        add(c, 'Injected activity, MBq, median (IQR)', med_iqr(d.dose_MBq, 0))
        add(c, 'Injected activity, MBq kg⁻¹, median (IQR)', med_iqr(d.dose_kg, 2))
        up = d.uptake_min_acq if c == 'HFrEF' else d.uptake_min
        add(c, 'Uptake time, min, median (IQR)', med_iqr(up, 0))
    if c in ('PET/MRI discovery', 'PET/CT replication, all', 'PET/CT, uMI 550', 'PET/CT, Discovery MI'):
        add(c, 'Young reference (< 45 years), n', f'{int(d.is_ref.sum())}')

# fasting rules and glucose
add('PET/MRI discovery', 'Fasting before injection', '≥ 10 h')
add('PET/MRI discovery', 'Pre-injection glucose, mmol L⁻¹, median (IQR)',
    med_iqr(mri.glucose_value, 1) + f' (n = {mri.glucose_value.notna().sum()})')
for c, sub in [('PET/CT replication, all', ct), ('PET/CT, uMI 550', ct[ct.scanner == 'uMI 550']),
               ('PET/CT, Discovery MI', ct[ct.scanner == 'Discovery MI'])]:
    add(c, 'Fasting before injection', '≥ 8 h')
    l = lab[lab.scanner == sub.scanner.iloc[0]] if c != 'PET/CT replication, all' else lab
    add(c, 'Pre-injection glucose, mmol L⁻¹, median (IQR)', '< 11 (inclusion rule)')
    add(c, 'Fasting glucose (laboratory), mmol L⁻¹, median (IQR)',
        med_iqr(l.fasting_glucose, 1) + f' (n = {l.fasting_glucose.notna().sum()})')
    add(c, 'Triglycerides/HDL-C, median (IQR)', med_iqr(l.TG_HDL, 2) + f' (n = {l.TG_HDL.notna().sum()})')
    add(c, 'ALT, U L⁻¹, median (IQR)', med_iqr(l.ALT, 0) + f' (n = {l.ALT.notna().sum()})')
    add(c, 'CRP, mg L⁻¹, median (IQR)', med_iqr(l.CRP, 1) + f' (n = {l.CRP.notna().sum()})')
    add(c, 'Uric acid, µmol L⁻¹, median (IQR)', med_iqr(l.uric_acid, 0) + f' (n = {l.uric_acid.notna().sum()})')
    add(c, 'eGFR, mL min⁻¹ 1.73 m⁻², median (IQR)', med_iqr(l.eGFR, 0) + f' (n = {l.eGFR.notna().sum()})')
add('HFrEF', 'Fasting before injection', 'overnight')
add('NICMS reference', 'Fasting before injection', 'overnight')
add('Test–retest', 'Fasting before injection', 'see ref. 35')

# heart-failure clinical variables
add('HFrEF', 'LVEF ≤ 40%', 'all (inclusion criterion)')
add('HFrEF', 'BNP, pg mL⁻¹, median (IQR)', med_iqr(hf.BNP, 0) + f' (missing {hf.BNP.isna().sum()})')
ny = hf.NYHA.dropna().astype(int)
add('HFrEF', 'NYHA class I/II/III/IV, n',
    '/'.join(str(int((ny == k).sum())) for k in [1, 2, 3, 4]) + (f' (missing {hf.NYHA.isna().sum()})' if hf.NYHA.isna().any() else ''))
add('HFrEF', 'hsCRP, mg L⁻¹, median (IQR)', med_iqr(hf.hsCRP, 2) + f' (missing {hf.hsCRP.isna().sum()})')
add('HFrEF', 'eGFR, mL min⁻¹ 1.73 m⁻², median (IQR)', med_iqr(hf.eGFR, 0) + f' (missing {hf.eGFR.isna().sum()})')
add('HFrEF', 'Follow-up, days, median (IQR)', med_iqr(hf.time, 0))
add('HFrEF', 'MACE, n (%)', n_pct(hf.MACE.eq(1)))
add('HFrEF', 'Deaths (all cardiovascular), n', f'{int(hf.DEATH.sum())}')
add('NICMS reference', 'Clinical status',
    'negative stress MPI, ECG and cardiac enzymes; no stenosis ≥ 50% if angiography performed')

order = ['Site', 'Scanner', 'Reconstruction / voxel size', 'Segmentation image', 'n', 'Age, years, mean ± SD',
         'Age, years, range', 'Men, n (%)', 'BMI, kg m⁻², mean ± SD', 'Young reference (< 45 years), n',
         'Fasting before injection', 'Pre-injection glucose, mmol L⁻¹, median (IQR)',
         'Injected activity, MBq, median (IQR)', 'Injected activity, MBq kg⁻¹, median (IQR)',
         'Uptake time, min, median (IQR)', 'Interval between sessions, days, median (range)',
         'Fasting glucose (laboratory), mmol L⁻¹, median (IQR)', 'Triglycerides/HDL-C, median (IQR)',
         'ALT, U L⁻¹, median (IQR)', 'CRP, mg L⁻¹, median (IQR)', 'Uric acid, µmol L⁻¹, median (IQR)',
         'eGFR, mL min⁻¹ 1.73 m⁻², median (IQR)', 'LVEF ≤ 40%', 'BNP, pg mL⁻¹, median (IQR)',
         'NYHA class I/II/III/IV, n', 'hsCRP, mg L⁻¹, median (IQR)', 'Follow-up, days, median (IQR)', 'MACE, n (%)',
         'Deaths (all cardiovascular), n', 'Clinical status']
t = pd.DataFrame(rows).T.reindex(order)[list(cols)]
t = t.fillna('—')
t.index.name = 'Characteristic'
TAB.mkdir(parents=True, exist_ok=True)
t.to_csv(TAB / 'Table_S1.csv')
print(t.to_string())
