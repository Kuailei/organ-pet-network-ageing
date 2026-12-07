"""metabolic_upstream step 1 (PLAN.md v2, locked): merge E7 PET/CT subjects with the clinical table, derive exposures.
Output keyed by HC study code (map in OUT/private/healthy_petct_id_map.csv); row order = E7 subjects_PETCT.csv."""
import numpy as np, pandas as pd
from pathlib import Path
AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age'); OUT = AGE / 'figure5_bmi_hf'; MU = OUT / 'metabolic_upstream'
E7 = AGE / 'sensitivity_extreme_scans/runs/33be5720fd2d/03_R5/E7'
s = pd.read_csv(E7 / '01_inputs/subjects_PETCT.csv', dtype={'PID': str, 'clinical_pid': str})
c = pd.read_csv(AGE / 'age2_pet_connectomes/PETCT_external_validation/02_network_scores/clinical_network_merged.csv', dtype={'PID': str, 'clinical_pid': str})
hc = pd.read_csv(OUT / 'private/healthy_petct_id_map.csv', dtype={'PID': str})
assert c.PID.is_unique and len(c) == 220
d = s[['PID', 'age', 'male', 'sex', 'BMI', 'scanner', 'uptake_min', 'dose_MBq', 'date_gap_days']].merge(
    c[['PID', 'TG', 'HDL_C', 'creatinine', 'uric_acid', 'ALT', 'CRP', 'fasting_glucose', 'SUV_ratio']], on='PID', how='left', validate='1:1')
d = d.merge(hc, on='PID', how='left', validate='1:1'); assert d.id.notna().all() and list(d.PID) == list(s.PID)
# CKD-EPI 2021 creatinine (no race term); creatinine umol/L -> mg/dL
scr = d.creatinine / 88.4; fem = d.male == 0
kap = np.where(fem, 0.7, 0.9); alp = np.where(fem, -0.241, -0.302)
d['eGFR'] = 142 * np.minimum(scr / kap, 1) ** alp * np.maximum(scr / kap, 1) ** -1.200 * 0.9938 ** d.age * np.where(fem, 1.012, 1.0)
d['log_TG_HDL'] = np.log(d.TG / d.HDL_C); d['log_ALT'] = np.log(d.ALT); d['log_CRP'] = np.log(d.CRP.clip(lower=0.1)) if d.CRP.notna().any() else np.nan
d['log_glucose'] = np.log(d.fasting_glucose)
d['risk_count'] = ((d.TG >= 1.7).astype(int) + np.where(d.male == 1, d.HDL_C < 1.0, d.HDL_C < 1.3).astype(int)
                   + np.where(d.male == 1, d.uric_acid > 420, d.uric_acid > 360).astype(int) + (d.ALT > 40).astype(int))
d.loc[d[['TG', 'HDL_C', 'uric_acid', 'ALT']].isna().any(axis=1), 'risk_count'] = np.nan
# blood pool (sensitivity 6): aorta core median x clinical SUV_ratio; unit check median in 0.8-3.0
bp = pd.read_csv(OUT / 'hf_ageing_branches/results/bloodpool.csv')[['id', 'aorta_median']]
d = d.merge(bp, on='id', how='left', validate='1:1'); d['aorta_suv'] = d.aorta_median * d.SUV_ratio
med = d.aorta_suv.median(); d['bloodpool_ok'] = bool(0.8 <= med <= 3.0); d['log_aorta'] = np.log(d.aorta_suv)
print('n', len(d), '; complete 4 metabolic:', d[['log_TG_HDL', 'eGFR', 'uric_acid', 'log_ALT']].notna().all(axis=1).sum(),
      '; CRP', d.CRP.notna().sum(), '; glucose', d.fasting_glucose.notna().sum(), '; glucose>=7', (d.fasting_glucose >= 7).sum(),
      '; same-day', (d.date_gap_days == 0).sum(), '; aorta SUV median', round(med, 3), 'ok' if 0.8 <= med <= 3.0 else 'FAIL')
print('CRP min/median', d.CRP.min(), d.CRP.median(), '; CRP<0.1:', (d.CRP < 0.1).sum())
print(d[['eGFR', 'log_TG_HDL', 'uric_acid', 'log_ALT', 'log_CRP']].describe().round(2).T)
print('risk count', d.risk_count.value_counts(dropna=False).sort_index().to_dict())
d.drop(columns=['PID']).to_csv(MU / 'results/inputs_HC.csv', index=False)
d[['id', 'PID']].to_csv(OUT / 'private/metabolic_upstream_row_order.csv', index=False)
