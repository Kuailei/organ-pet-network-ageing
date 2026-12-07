"""Data revision 2026-11-24: the user verified anzhen_hf_122/心衰安贞.xlsx (file replaced 2026-11-24 15:17).
Same pairing rule as hf_ageing_branches/code/03_clinical.py (name without whitespace; lab date closest to PET within +-30 d).
Writes two_burden_bnp/data/clinical_verified.csv (AZ IDs only) and private/hf_clinical_pairing_verified.csv.
hf_ageing_branches/results is NOT overwritten."""
import sys
from pathlib import Path
sys.path.insert(0, '/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf/hf_ageing_branches/code')
from common import *  # noqa
import hashlib
VARS = {'BNP': 'BNP', 'NYHA': 'NYHA', 'hsCRP': 'hsCRP', '单核细胞': 'monocytes', 'eGFR': 'eGFR', '白蛋白': 'albumin'}
X = AZ / '心衰安贞.xlsx'
print('source sha256', hashlib.sha256(X.read_bytes()).hexdigest())
ids = hf_table().id
m = pd.read_csv(OUT / 'private/name_to_id.csv').set_index('AZ_ID').loc[ids].reset_index()
m['key'] = m.name.astype(str).str.replace(r'\s+', '', regex=True); m['pet_date'] = pd.to_datetime(m.exam_date.astype(str), format='%Y%m%d')
c = pd.read_excel(X)
c['key'] = c['姓名'].astype(str).str.replace(r'\s+', '', regex=True); c['lab_date'] = pd.to_datetime(c['检查日期'], errors='coerce')
rows, pair = [], []
for r in m.itertuples():
    cand = c[c.key == r.key].copy(); cand['gap'] = (cand.lab_date - r.pet_date).dt.days.abs()
    cand = cand[cand.gap <= 30].sort_values('gap'); d = dict(id=r.AZ_ID, matched=len(cand) > 0)
    if len(cand):
        b = cand.iloc[0]; d['date_gap_days'] = int(b.gap)
        for k, v in VARS.items(): d[v] = pd.to_numeric(b[k], errors='coerce')
        pair.append(dict(AZ_ID=r.AZ_ID, name=r.name, pet_date=r.exam_date, clinical_row=int(b.name), clinical_id=b['编号'], gap=int(b.gap), n_candidates=len(cand)))
    rows.append(d)
pd.DataFrame(pair).to_csv(OUT / 'private/hf_clinical_pairing_verified.csv', index=False)
t = pd.DataFrame(rows); t.to_csv(OUT / 'two_burden_bnp/data/clinical_verified.csv', index=False)
print('matched', int(t.matched.sum()), '/', len(t)); print(t.drop(columns='id').notna().sum().to_string())
# compare with the values used so far (hf_measures.csv)
old = pd.read_csv(OUT / 'hf_ageing_branches/results/hf_measures.csv').set_index('id'); new = t.set_index('id')
for v in ['BNP', 'NYHA', 'hsCRP', 'monocytes', 'eGFR', 'albumin']:
    o, n = old[v], new[v].reindex(old.index)
    diff = ~((o == n) | (o.isna() & n.isna()) | (np.isclose(o, n, equal_nan=False)))
    print(f'\n{v}: changed {int(diff.sum())}; NA old {int(o.isna().sum())} -> new {int(n.isna().sum())}')
    if diff.sum(): print(pd.DataFrame({'old': o[diff], 'new': n[diff]}).to_string())
