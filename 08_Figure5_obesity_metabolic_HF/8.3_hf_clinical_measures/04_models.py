"""Step 4 (PLAN.md v2 §4.1, §4.2, §5, §6): primary tests, rule checks, sensitivity analyses, clinical correlations.
OLS with HC3 standard errors (statsmodels). Cox models in 05_cox.R. Seed 20261122.
Outputs results/primary.csv, h7_all_organs.csv, shift.csv, global_check.csv, sensitivity.csv, clinical_assoc.csv, hf_measures.csv."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

hu = pd.read_csv(RS / 'hu_long.csv', dtype={'id': str}); bp = pd.read_csv(RS / 'bloodpool.csv', dtype={'id': str})
demo = bp[['id', 'cohort', 'age', 'male', 'BMI', 'suv_ratio', 'scanner']]
H7_ORG = ['skeletal_muscle', 'pancreas', 'vertebrae']; H8_ORG = {'H8a': 'skeletal_muscle', 'H8b': 'spleen'}
PCT = list(range(5, 100, 5))


def fit(d, y, ref, bmi=True):
    """OLS y ~ HF + age + male (+ BMI), HC3; d holds two cohorts, ref = reference cohort."""
    d = d.assign(HF=(d.cohort != ref).astype(int))
    f = f'{y} ~ HF + age + male' + (' + BMI' if bmi else '')
    d = d.dropna(subset=[y, 'age', 'male'] + (['BMI'] if bmi else []))
    m = smf.ols(f, data=d).fit(cov_type='HC3'); b = m.params['HF']; lo, hi = m.conf_int().loc['HF']
    return dict(n_hf=int(d.HF.sum()), n_ref=int((1 - d.HF).sum()), beta=b, lo=lo, hi=hi, P=m.pvalues['HF'], age_coef=m.params['age'])


def hu_wide(erosion=1):
    w = hu[hu.erosion == erosion].pivot_table(index=['id', 'cohort'], columns='organ', values='median').reset_index()
    w = w.merge(demo, on=['id', 'cohort'], how='left')
    hl = pd.read_csv(R8 / '00_mapping/subjects_PETCT.csv', dtype={'PID': str}); hl['PID'] = hl.PID.map(healthy_map()); hl = hl.set_index('PID')   # healthy demographics (R8), study codes
    k = w.cohort == 'healthy_PETCT'
    for c in ['age', 'male', 'BMI']:
        w.loc[k, c] = hl.loc[w.loc[k, 'id'], c].values
    for o in NAMES:
        w[f'fi_{o}'] = -w[o]
    w['fi_liver_minus_spleen'] = -(w['liver'] - w['spleen'])
    return w


def ratios(denom='aorta_median'):
    r = bp.copy()
    for o in NAMES:
        r[f'lr_{o}'] = np.log(r[f'{o}_mean'] / r[denom])
        for p in PCT:
            r[f'lr_{o}_P{p}'] = np.log(r[f'{o}_P{p}'] / r[denom])
    r['l_aorta_suv'] = np.log(r.aorta_median * r.suv_ratio)
    return r


W1 = hu_wide(1); R = ratios()
two = lambda d, a, b: d[d.cohort.isin([a, b])]
rows = []
for o in H7_ORG:
    rows.append(dict(hypothesis='H7', measure=f'CT fat index (-HU), {o}', comparison='HFrEF vs healthy PET/CT', unit='HU', **fit(two(W1, 'HFrEF', 'healthy_PETCT'), f'fi_{o}', 'healthy_PETCT')))
for h, o in H8_ORG.items():
    rows.append(dict(hypothesis=h, measure=f'log({o} SUVmean / aorta)', comparison='HFrEF vs NICMS', unit='log ratio', **fit(two(R, 'HFrEF', 'NICMS'), f'lr_{o}', 'NICMS')))
P = pd.DataFrame(rows)
P['P_holm'] = multipletests(P.P, method='holm')[1]
P['effect_pct'] = np.where(P.unit == 'log ratio', 100 * (np.exp(P.beta) - 1), np.nan)
P['effect_pct_lo'] = np.where(P.unit == 'log ratio', 100 * (np.exp(P.lo) - 1), np.nan); P['effect_pct_hi'] = np.where(P.unit == 'log ratio', 100 * (np.exp(P.hi) - 1), np.nan)
# H7 descriptive: healthy SD and equivalent years (healthy-only age slope), reported only when Holm P < 0.05 (§3)
hh = W1[W1.cohort == 'healthy_PETCT']
for i, r in P[P.hypothesis == 'H7'].iterrows():
    y = 'fi_' + r.measure.split(', ')[1]; m = smf.ols(f'{y} ~ age + male + BMI', data=hh).fit()
    P.loc[i, 'healthy_SD'] = hh[y].std(); P.loc[i, 'effect_SD'] = r.beta / hh[y].std(); P.loc[i, 'healthy_age_slope_per_y'] = m.params['age']
    P.loc[i, 'equivalent_years'] = r.beta / m.params['age'] if r.P_holm < 0.05 else np.nan
P.to_csv(RS / 'primary.csv', index=False)

# H7 all organs (secondary / descriptive)
A = []
for o in NAMES + ['liver_minus_spleen']:
    for ref in ['healthy_PETCT', 'NICMS']:
        try:
            A.append(dict(organ=o, comparison=f'HFrEF vs {ref}', **fit(two(W1, 'HFrEF', ref), f'fi_{o}', ref)))
        except Exception:
            pass
pd.DataFrame(A).to_csv(RS / 'h7_all_organs.csv', index=False)

# H8 shift function (P5..P95 / aorta) and §5 rule for muscle
S = []
for o in ['skeletal_muscle', 'spleen']:
    for p in PCT:
        S.append(dict(organ=o, pct=p, **fit(two(R, 'HFrEF', 'NICMS'), f'lr_{o}_P{p}', 'NICMS')))
S = pd.DataFrame(S); S['effect_pct'] = 100 * (np.exp(S.beta) - 1); S['lo_pct'] = 100 * (np.exp(S.lo) - 1); S['hi_pct'] = 100 * (np.exp(S.hi) - 1)
S.to_csv(RS / 'shift.csv', index=False)

# global check (§5): 13 organs / aorta, HFrEF vs NICMS; bootstrap of target minus median organ effect
d2 = two(R, 'HFrEF', 'NICMS').dropna(subset=['BMI']).reset_index(drop=True)
G = pd.DataFrame([dict(organ=o, **fit(d2, f'lr_{o}', 'NICMS')) for o in N13])
G['effect_pct'] = 100 * (np.exp(G.beta) - 1)


def coefs(d):
    X = np.column_stack([np.ones(len(d)), (d.cohort == 'HFrEF').astype(float), d.age, d.male, d.BMI])
    Y = d[[f'lr_{o}' for o in N13]].values
    return np.linalg.lstsq(X, Y, rcond=None)[0][1]


b0 = coefs(d2); rng = np.random.default_rng(SEED); idx = {g: np.where(d2.cohort == g)[0] for g in ['HFrEF', 'NICMS']}
bb = np.array([coefs(d2.iloc[np.r_[rng.choice(idx['HFrEF'], len(idx['HFrEF'])), rng.choice(idx['NICMS'], len(idx['NICMS']))]]) for _ in range(2000)])
gc = []
for o in ['skeletal_muscle', 'spleen']:
    j = N13.index(o); diff = bb[:, j] - np.median(bb, axis=1)
    gc.append(dict(organ=o, beta=b0[j], median_beta_13=np.median(b0), diff=b0[j] - np.median(b0), diff_lo=np.percentile(diff, 2.5),
                   diff_hi=np.percentile(diff, 97.5), n_organs_same_sign=int((np.sign(b0) == np.sign(b0[j])).sum()), n_organs=13))
gc = pd.DataFrame(gc); gc.to_csv(RS / 'global_check.csv', index=False); G.to_csv(RS / 'organ_ratio_all.csv', index=False)

# sensitivity analyses (§6) + aorta SUV (secondary)
Sx = []
def add(label, hyp, res): Sx.append(dict(analysis=label, hypothesis=hyp, **res))
Rn = two(R, 'HFrEF', 'NICMS')
add('aorta SUV (secondary): log(aorta SUV)', 'H8', fit(Rn, 'l_aorta_suv', 'NICMS'))
add('vena cava SUV (secondary): log(vena cava SUV)', 'H8', fit(Rn.assign(l_vc=np.log(Rn.vena_cava_median * Rn.suv_ratio)), 'l_vc', 'NICMS'))
for h, o in H8_ORG.items():
    add('1 exclude HFrEF age > 73', h, fit(Rn[~((Rn.cohort == 'HFrEF') & (Rn.age > 73))], f'lr_{o}', 'NICMS'))
    Rv = ratios('vena_cava_median'); add('2 vena cava instead of aorta', h, fit(two(Rv, 'HFrEF', 'NICMS'), f'lr_{o}', 'NICMS'))
    add('5 without BMI', h, fit(Rn, f'lr_{o}', 'NICMS', bmi=False))
    add('6 NICMS without NC025, NC043', h, fit(Rn[~Rn.id.isin(['NC025', 'NC043'])], f'lr_{o}', 'NICMS'))
    add('7 HFrEF vs healthy PET/CT (cross-scanner, descriptive)', h, fit(two(R, 'HFrEF', 'healthy_PETCT'), f'lr_{o}', 'healthy_PETCT'))
    add('7b NICMS vs healthy PET/CT (cross-scanner, descriptive; not prespecified)', h, fit(two(R, 'NICMS', 'healthy_PETCT'), f'lr_{o}', 'healthy_PETCT'))
for o in H7_ORG:
    for e in (0, 2):
        add(f'3 erosion {e}', f'H7 {o}', fit(two(hu_wide(e), 'HFrEF', 'healthy_PETCT'), f'fi_{o}', 'healthy_PETCT'))
    add('4 HFrEF vs NICMS (same scanner)', f'H7 {o}', fit(two(W1, 'HFrEF', 'NICMS'), f'fi_{o}', 'NICMS'))
    add('4 + exclude HFrEF age > 73', f'H7 {o}', fit(two(W1, 'HFrEF', 'NICMS').pipe(lambda d: d[~((d.cohort == 'HFrEF') & (d.age > 73))]), f'fi_{o}', 'NICMS'))
    add('4 + NICMS without NC025, NC043', f'H7 {o}', fit(two(W1, 'HFrEF', 'NICMS').pipe(lambda d: d[~d.id.isin(['NC025', 'NC043'])]), f'fi_{o}', 'NICMS'))
    add('5 without BMI', f'H7 {o}', fit(two(W1, 'HFrEF', 'healthy_PETCT'), f'fi_{o}', 'healthy_PETCT', bmi=False))
    add('7b NICMS vs healthy PET/CT (cross-scanner, descriptive; not prespecified)', f'H7 {o}', fit(two(W1, 'NICMS', 'healthy_PETCT'), f'fi_{o}', 'healthy_PETCT'))
add('3 liver: -(liver - spleen) HU (secondary)', 'H7 liver', fit(two(W1, 'HFrEF', 'healthy_PETCT'), 'fi_liver_minus_spleen', 'healthy_PETCT'))
Sx = pd.DataFrame(Sx); lr = ~Sx.hypothesis.str.startswith('H7')
Sx.loc[lr, 'effect_pct'] = 100 * (np.exp(Sx.loc[lr, 'beta']) - 1); Sx.loc[lr, 'lo_pct'] = 100 * (np.exp(Sx.loc[lr, 'lo']) - 1); Sx.loc[lr, 'hi_pct'] = 100 * (np.exp(Sx.loc[lr, 'hi']) - 1)
Sx.to_csv(RS / 'sensitivity.csv', index=False)

# clinical correlations within HFrEF (§4.2): partial Spearman controlling age and sex, BH within measure
cl = pd.read_csv(RS / 'clinical_vars.csv').rename(columns={'AZ_ID': 'id'})
hf = W1[W1.cohort == 'HFrEF'][['id', 'age', 'male'] + [f'fi_{o}' for o in H7_ORG]].merge(
    R[R.cohort == 'HFrEF'][['id', 'lr_skeletal_muscle', 'lr_spleen', 'l_aorta_suv']], on='id').merge(cl, on='id')
hf['log_BNP'] = np.log(hf.BNP); hf['log_hsCRP'] = np.log(hf.hsCRP)
hf.drop(columns=['matched', 'date_gap_days']).to_csv(RS / 'hf_measures.csv', index=False)
MEAS = {f'fi_{o}': f'CT fat index, {o}' for o in H7_ORG} | {'lr_skeletal_muscle': 'muscle / aorta', 'lr_spleen': 'spleen / aorta', 'l_aorta_suv': 'aorta SUV'}
CLIN = {m: ['log_BNP', 'NYHA', 'log_hsCRP', 'albumin'] for m in MEAS if m != 'l_aorta_suv'}
CLIN['lr_spleen'] = CLIN['lr_spleen'] + ['monocytes']; CLIN['l_aorta_suv'] = ['eGFR']


def pspear(d, x, y):
    d = d.dropna(subset=[x, y, 'age', 'male']); Z = np.column_stack([np.ones(len(d)), stats.rankdata(d.age), d.male])
    rx = stats.rankdata(d[x]); ry = stats.rankdata(d[y])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]; ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    r, _ = stats.pearsonr(ex, ey); n = len(d); t = r * np.sqrt((n - 2 - 2) / (1 - r ** 2)); p = 2 * stats.t.sf(abs(t), n - 4)
    return r, p, n


C = []
for m, vs in CLIN.items():
    for v in vs:
        r, p, n = pspear(hf, m, v); C.append(dict(measure=MEAS[m], clinical=v, n=n, partial_rho=r, P=p))
C = pd.DataFrame(C); C['q_BH_within_measure'] = C.groupby('measure').P.transform(lambda p: multipletests(p, method='fdr_bh')[1])
C.to_csv(RS / 'clinical_assoc.csv', index=False)

pd.set_option('display.width', 250)
print('== PRIMARY'); print(P.round(4).to_string(index=False))
print('== SHIFT (effect %)'); print(S.pivot(index='pct', columns='organ', values='effect_pct').round(1).T.to_string())
print('== GLOBAL'); print(G[['organ', 'effect_pct', 'P']].round(3).to_string(index=False)); print(gc.round(4).to_string(index=False))
print('== SENSITIVITY'); print(Sx.round(4).to_string(index=False))
print('== H7 all organs'); print(pd.DataFrame(A).round(3).to_string(index=False))
print('== CLINICAL'); print(C.round(3).to_string(index=False))
