"""Supplementary Tables 9–11 (formerly 4A–C; S8–S10 until 2026-12-09). Age, BNP and MACE in HFrEF (n = 122, 16 MACE). Reads figure5_bmi_hf/two_burden_bnp/results."""
from sstyle import *

R = F5 / 'two_burden_bnp/results'
hr = lambda r: f'{r.HR:.2f} ({r.lo:.2f}–{r.hi:.2f})'
term = {'age10': 'Age, per 10 years', 'b': 'log BNP, per SD', 'burden': 'Burden count (age ≥ 60 y; BNP ≥ median), per burden',
        'age10:b': 'Age × log BNP', 'NYHA34': 'NYHA class III–IV vs I–II', 'uptake_min': 'Uptake time, per min'}
rows = []


def add(analysis, n, ev, r):
    rows.append({'Analysis': analysis, 'n': n, 'Events': ev, 'Term': term[r.term], 'HR (95% CI)': hr(r), 'P': fmt_p(r.P)})


mi = pd.read_csv(R / 'mi_cox_pooled.csv')
for _, r in mi[mi.model == 'main'].iterrows():
    add('Main: multiple imputation of BNP (m = 100), MACE ~ age + log BNP', 122, 16, r)
cb = pd.read_csv(R / 'mi_combined_hr.csv').set_index('contrast').loc['both']
rows.append({'Analysis': 'Main: multiple imputation of BNP (m = 100), MACE ~ age + log BNP', 'n': 122, 'Events': 16,
             'Term': '10 years of age + 1 SD of log BNP (combined)', 'HR (95% CI)': f'{cb.HR:.2f} ({cb.lo:.2f}–{cb.hi:.2f})', 'P': fmt_p(cb.P)})
for _, r in mi[mi.model == 'burden'].iterrows():
    add('Main: multiple imputation, MACE ~ burden count', 122, 16, r)
for _, r in mi[mi.model == 'interaction'].iterrows():
    add('Multiple imputation, MACE ~ age × log BNP', 122, 16, r)

m2 = pd.read_csv(R / 'mi2_cox_pooled.csv')
for _, r in m2[m2.analysis.str.startswith('A: FCS')].iterrows():
    add('Chained-equation imputation (HF-related clinical variables)', 122, 16, r)
sd = pd.read_csv(R / 'mi2_seed_check.csv')
for (mod, t), g in sd.groupby(['model', 'term'], sort=False):
    rows.append({'Analysis': f'Ten imputation seeds (range of pooled estimates)', 'n': 122, 'Events': 16, 'Term': term[t],
                 'HR (95% CI)': f'HR {g.HR.min():.2f}–{g.HR.max():.2f}; lower limit {g.lo.min():.2f}–{g.lo.max():.2f}',
                 'P': f'{g.P.min():.3f}–{g.P.max():.3f}'})

cc = pd.read_csv(R / 'cox_main.csv')
for _, r in cc.iterrows():
    add('Complete cases, MACE ~ age + log BNP', int(r.n), int(r.events), r)
bc = pd.read_csv(R / 'burden_cox.csv').iloc[0]
add('Complete cases, MACE ~ burden count', int(bc.n), int(bc.events), bc)
se = pd.read_csv(R / 'sensitivity.csv')
selab = {'NYHA III-IV instead of BNP (n = 122)': 'NYHA class III–IV instead of BNP (all patients)',
         '30-day landmark': 'Complete cases, 30-day landmark', '+ uptake time': 'Complete cases, + uptake time',
         'death ~ age10 (univariable)': 'Complete cases, all-cause death ~ age (univariable)',
         'death ~ z(log BNP) (univariable)': 'Complete cases, all-cause death ~ log BNP (univariable)'}
for _, r in se.iterrows():
    add(selab[r.model], int(r.n), int(r.events), r)
tA = pd.DataFrame(rows)

# B. event rates
mr = pd.read_csv(R / 'mi_rates.csv')
br = pd.read_csv(R / 'burden_rates.csv')
lab = {0: 'Neither (age < 60 y and BNP < median)', 1: 'One of the two', 2: 'Both (age ≥ 60 y and BNP ≥ median)'}
rows = []
for b in [0, 1, 2]:
    m = mr[(mr.display == 'burden') & (mr.group.astype(str) == str(b))].iloc[0]
    c = br[(br.burden == b) & (br.endpoint == 'MACE')].iloc[0]
    d = br[(br.burden == b) & (br.endpoint == 'DEATH')].iloc[0]
    rows.append({'Burden': lab[b],
                 'MI: mean n': f'{m.n:.1f}', 'MI: mean events': f'{m.events:.1f}', 'MI: person-years': f'{m.person_years:.1f}',
                 'MI: MACE per 100 person-years': f'{m.rate_per100py:.1f}',
                 'Complete cases: n': int(c.n), 'Complete cases: MACE': int(c.events),
                 'Complete cases: MACE per 100 PY (95% CI)': f'{c.rate_per100py:.1f} ({c.lo:.1f}–{c.hi:.1f})',
                 'Complete cases: deaths per 100 PY (95% CI)': f'{d.rate_per100py:.1f} ({d.lo:.1f}–{d.hi:.1f})'})
tB = pd.DataFrame(rows)

# C. model diagnostics (complete cases)
zp = pd.read_csv(R / 'zph.csv')
ci = pd.read_csv(R / 'cindex.csv')
rows = [{'Item': f'Schoenfeld test (complete cases), {r.term}', 'Value': f'χ² = {r.chisq:.2f}, P = {r.P:.2f}'} for _, r in zp.iterrows()]
rows += [{'Item': f'Optimism-corrected C index (complete cases, 2,000 bootstraps), {r.model}', 'Value': f'{r.C_corrected:.3f}' + (f' (95% CI {r.lo:.3f} to {r.hi:.3f})' if pd.notna(r.lo) else '')}
         for _, r in ci.iterrows()]
apparent = mr[mr.display.str.startswith('C (main')].rate_per100py.iloc[0]
rows.append({'Item': 'Apparent C index, MI main model (mean over imputations)', 'Value': f'{apparent:.3f}'})
tC = pd.DataFrame(rows)

for k, t in zip([9, 10, 11], [tA, tB, tC]):        # Tables S9–S11 (formerly 4A–C)
    t.to_csv(TAB / f'Table_S{k}.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20); pd.set_option('display.max_colwidth', 70)
print(tA.to_string()); print(tB.to_string()); print(tC.to_string())
