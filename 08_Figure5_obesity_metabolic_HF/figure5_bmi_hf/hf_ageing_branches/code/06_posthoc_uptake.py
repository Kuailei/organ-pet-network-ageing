"""Step 6 (NOT prespecified; added after the primary results): uptake time differs between HFrEF (median 62 min) and NICMS
(76 min), and blood FDG falls with time, so blood-pool-normalised ratios may be confounded by uptake time. Checks:
(a) H8 models + uptake time; (b) aorta SUV + uptake time. Primary results are unchanged. Output results/posthoc_uptake.csv,
results/uptake.csv (study IDs only)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa
import statsmodels.formula.api as smf
s = pd.read_csv(OUT / 'private/step0_full.csv').set_index('AZ_ID'); n = pd.read_csv(NI / 'results/conversion.csv')
bp = pd.read_csv(RS / 'bloodpool.csv', dtype={'id': str}); bp = bp[bp.cohort.isin(['HFrEF', 'NICMS'])].copy()
up = pd.concat([pd.DataFrame(dict(id=s.index, uptake_min=s.uptake_min_acq.values)), pd.DataFrame(dict(id=n.id, uptake_min=n.uptake_min))])
bp = bp.merge(up, on='id'); bp[['id', 'cohort', 'uptake_min']].to_csv(RS / 'uptake.csv', index=False)
bp['HF'] = (bp.cohort == 'HFrEF').astype(int)
for o in ['skeletal_muscle', 'spleen']:
    bp[f'lr_{o}'] = np.log(bp[f'{o}_mean'] / bp.aorta_median)
bp['l_aorta_suv'] = np.log(bp.aorta_median * bp.suv_ratio)
rows = []
for y in ['lr_skeletal_muscle', 'lr_spleen', 'l_aorta_suv']:
    for lab, d in [('all', bp), ('uptake 40-120 min', bp[bp.uptake_min.between(40, 120)])]:
        for f in [f'{y} ~ HF + age + male + BMI', f'{y} ~ HF + age + male + BMI + uptake_min']:
            m = smf.ols(f, data=d.dropna(subset=['BMI'])).fit(cov_type='HC3'); lo, hi = m.conf_int().loc['HF']
            rows.append(dict(measure=y, sample=lab, model=f.split('~ ')[1], n=int(m.nobs), effect_pct=100 * (np.exp(m.params['HF']) - 1),
                             lo_pct=100 * (np.exp(lo) - 1), hi_pct=100 * (np.exp(hi) - 1), P=m.pvalues['HF'],
                             uptake_coef_pct_per_10min=100 * (np.exp(10 * m.params['uptake_min']) - 1) if 'uptake_min' in m.params else np.nan))
r = pd.DataFrame(rows); r.to_csv(RS / 'posthoc_uptake.csv', index=False); pd.set_option('display.width', 250); print(r.round(3).to_string(index=False))
print(bp.groupby('cohort').uptake_min.describe().round(1).to_string())
