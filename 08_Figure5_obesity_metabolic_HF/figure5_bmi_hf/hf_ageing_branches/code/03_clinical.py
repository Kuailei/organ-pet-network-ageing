"""Step 3 (PLAN.md v2 §4.2): clinical variables for the 122 HFrEF. Pairing on the server only: name (whitespace removed) and
the examination date closest to the PET date within +-30 days. Pairing table -> OUT/private/hf_clinical_pairing.csv (700 dir);
results/clinical_vars.csv carries AZ IDs only."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

VARS = {'BNP': 'BNP', 'NYHA': 'NYHA', 'hsCRP': 'hsCRP', '单核细胞': 'monocytes', 'eGFR': 'eGFR', '白蛋白': 'albumin'}
if __name__ == '__main__':
    ids = hf_table().id
    m = pd.read_csv(OUT / 'private/name_to_id.csv').set_index('AZ_ID').loc[ids].reset_index()
    m['key'] = m.name.astype(str).str.replace(r'\s+', '', regex=True); m['pet_date'] = pd.to_datetime(m.exam_date.astype(str), format='%Y%m%d')
    c = pd.read_excel(AZ / '心衰安贞.xlsx')
    c['key'] = c['姓名'].astype(str).str.replace(r'\s+', '', regex=True); c['lab_date'] = pd.to_datetime(c['检查日期'], errors='coerce')
    rows, pair = [], []
    for r in m.itertuples():
        cand = c[c.key == r.key].copy()
        cand['gap'] = (cand.lab_date - r.pet_date).dt.days.abs()
        cand = cand[cand.gap <= 30].sort_values('gap')
        d = dict(AZ_ID=r.AZ_ID, matched=len(cand) > 0)
        if len(cand):
            b = cand.iloc[0]; d['date_gap_days'] = int(b.gap)
            for k, v in VARS.items():
                d[v] = pd.to_numeric(b[k], errors='coerce')
            pair.append(dict(AZ_ID=r.AZ_ID, name=r.name, pet_date=r.exam_date, clinical_row=int(b.name), clinical_id=b['编号'], gap=int(b.gap),
                             n_candidates=len(cand)))
        rows.append(d)
    pd.DataFrame(pair).to_csv(OUT / 'private/hf_clinical_pairing.csv', index=False)
    t = pd.DataFrame(rows); t.to_csv(RS / 'clinical_vars.csv', index=False)
    print('matched', int(t.matched.sum()), '/', len(t)); print(t.drop(columns='AZ_ID').notna().sum().to_string())
    print(t[['BNP', 'hsCRP', 'monocytes', 'eGFR', 'albumin']].describe().round(2).to_string()); print(t.NYHA.value_counts(dropna=False).to_string())
