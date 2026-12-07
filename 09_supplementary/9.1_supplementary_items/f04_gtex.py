"""Supplementary Fig. 4. GTEx v8: robustness of the muscle and spleen age effects to post-mortem covariates,
and RNA checks of the spleen H&E compartments.

Muscle (n = 803): 15 endpoints of Fig. 4g (12 cell-type scores, pathology fat %, ECM and collagen programmes; each
SD = 1) refitted as y ~ age_decade + male (as in Fig. 4g) and y ~ age_decade + male + Hardy scale (categorical) +
ischaemic time (h) + RIN (complete cases). The four FDG-uptake genes of Fig. 4g (GLUT1, GLUT4, HK1, HK2) are not
part of this figure (removed 2026-12-07; old version in archive/removed_HK_GLUT_SFig4_2026-12-07/).
Spleen (n = 202, autolysis score < 2): logit stroma fraction, logit white-pulp fraction and red-pulp cellularity,
y ~ age_decade + male and + Hardy scale + ischaemic time + autolysis score (0 vs 1). Partial correlations with
RNA scores of the same donors (adjusted for age and sex) are read from the spleen run (validation.csv).
"""
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from sstyle import *

sa = pd.read_csv(GTEX / 'raw/metadata/GTEx_v8_SampleAttributes.txt', sep='\t',
                 usecols=['SAMPID', 'SMTSISCH', 'SMRIN', 'SMATSSCR'], low_memory=False)
ph = pd.read_csv(GTEX / 'raw/metadata/GTEx_v8_SubjectPhenotypes.txt', sep='\t')[['SUBJID', 'DTHHRDY']]


def fit(d, y, cov=''):
    x = d.dropna(subset=[y] + [c for c in ['DTHHRDY', 'isch_h', 'SMRIN', 'SMATSSCR'] if c in cov])
    m = smf.ols(f'Q("{y}") ~ age_decade + male' + cov, data=x).fit()
    lo, hi = m.conf_int().loc['age_decade']
    return dict(beta=m.params['age_decade'], lo=lo, hi=hi, p=m.pvalues['age_decade'], n=len(x), sd_y=x[y].std())


# ---------------- muscle
d = pd.read_csv(MUSCLE / 'results/10_scores/donor_scores.csv')
e = pd.read_csv(MUSCLE / 'results/12_inflam_fibrosis/donor_scores.csv')
assert (d.sample_id.values == e.sample_id.values).all()
d['ECM (EMT hallmark)'] = e['ECM (EMT hallmark)'].values; d['Interstitial collagens'] = e['Interstitial collagens'].values
d = d.merge(sa, left_on='sample_id', right_on='SAMPID', how='left').merge(ph, left_on='donor', right_on='SUBJID', how='left')
d['isch_h'] = d.SMTSISCH / 60
CELL = ['FAP', 'Tenocyte', 'SMC', 'MuSC', 'Endo', 'Lymphocyte', 'Myeloid cell', 'Pericyte', 'Schwann cell', 'Adipocyte',
        'Type I', 'Type II']
ROWS = CELL + ['Pathology fat %', 'ECM (EMT hallmark)', 'Interstitial collagens']
COVM = ' + C(DTHHRDY) + isch_h + SMRIN'
rows = []
for y in ROWS:
    b, a = fit(d, y), fit(d, y, COVM)
    rows.append(dict(endpoint=y, beta=b['beta'], lo=b['lo'], hi=b['hi'], p=b['p'], n=b['n'],
                     beta_adj=a['beta'], lo_adj=a['lo'], hi_adj=a['hi'], p_adj=a['p'], n_adj=a['n']))
mu = pd.DataFrame(rows)
# within death type: ventilator cases (Hardy 0) and other deaths (Hardy 1-4), each + ischaemic time + RIN
for lab, g in [('vent', d[d.DTHHRDY == 0]), ('nonvent', d[d.DTHHRDY.isin([1, 2, 3, 4])])]:
    st = [fit(g, y, ' + isch_h + SMRIN') for y in ROWS]
    for k in ['beta', 'lo', 'hi', 'p', 'n']:
        mu[f'{k}_{lab}'] = [r[k] for r in st]
hardy = d.assign(vent=d.DTHHRDY == 0).groupby('age_bin').vent.mean()
hardy.to_csv(CHK / 'sfig4_ventilator_share_by_age_bin.csv')
print(hardy.round(2).to_dict())
mu['q'] = multipletests(mu.p, method='fdr_bh')[1]; mu['q_adj'] = multipletests(mu.p_adj, method='fdr_bh')[1]  # BH over the 15 rows shown
ref = pd.read_csv(MUSCLE / 'results/10_scores/age_effects.csv').set_index('endpoint')
for y in CELL + ['Pathology fat %']:
    assert np.isclose(mu.set_index('endpoint').loc[y, 'beta'], ref.loc[y, 'beta_sd_per10y']), y
mu.to_csv(CHK / 'sfig4_muscle_covariates.csv', index=False)

# ---------------- spleen
s = pd.read_csv(SPLEEN / 'results/06_models_stroma_rp/all/donor_values.csv')
s = s.merge(sa[['SAMPID', 'SMTSISCH']], left_on='sample_id', right_on='SAMPID', how='left').merge(ph, left_on='donor', right_on='SUBJID', how='left')
s['isch_h'] = s.SMTSISCH / 60
SP = [('L_stroma_frac', 'Stroma fraction (logit)'), ('L_wp_frac', 'White-pulp fraction (logit)'), ('rp_cellularity', 'Red-pulp cellularity')]
COVS = ' + C(DTHHRDY) + isch_h + SMATSSCR'
rows = []
for y, lab in SP:
    b, a = fit(s, y), fit(s, y, COVS)
    rows.append(dict(endpoint=lab, beta=b['beta'], lo=b['lo'], hi=b['hi'], p=b['p'], n=b['n'], sd=b['sd_y'],
                     beta_adj=a['beta'], lo_adj=a['lo'], hi_adj=a['hi'], p_adj=a['p'], n_adj=a['n']))
spl = pd.DataFrame(rows)
assert np.isclose(spl.beta[0], 0.0741, atol=5e-5) and np.isclose(spl.beta[2], -0.0101, atol=5e-5)
spl.to_csv(CHK / 'sfig4_spleen_covariates.csv', index=False)
val = pd.read_csv(SPLEEN / 'results/06_models_stroma_rp/all/validation.csv')
pd.set_option('display.width', 220)
print(mu.round(4).to_string()); print(spl.round(4).to_string()); print(val.round(3).to_string())

# ---------------- figure
H_AB = 64            # height of panels a, b (mm); was 80 for 19 rows, same row spacing for 15 rows
SH = 80 - H_AB       # everything below a, b moves up by this much
F = Fig(183, 160 - SH)
LAB = {'FAP': 'FAPs', 'Tenocyte': 'Tenocytes', 'SMC': 'Smooth muscle cells', 'MuSC': 'Muscle stem cells', 'Endo': 'Endothelial cells',
       'Lymphocyte': 'Lymphocytes', 'Myeloid cell': 'Myeloid cells', 'Pericyte': 'Pericytes', 'Schwann cell': 'Schwann cells',
       'Adipocyte': 'Adipocytes', 'Type I': 'Type I fibres', 'Type II': 'Type II fibres', 'Pathology fat %': 'Pathology fat %',
       'ECM (EMT hallmark)': 'ECM genes', 'Interstitial collagens': 'Interstitial collagens'}
y = np.arange(len(ROWS))[::-1].astype(float)
y[len(CELL):] -= 0.6; y[len(CELL) + 1:] -= 0.6   # gaps: cell types | pathology fat % | matrix programmes


def forest(ax, sets, labels=True):
    for (k, col, mk, fc, lab), dy in zip(sets, [0.17, -0.17]):
        ax.hlines(y + dy, mu[f'lo{k}'], mu[f'hi{k}'], color=col, lw=0.8)
        ax.scatter(mu[f'beta{k}'], y + dy, s=9, marker=mk, c=fc if fc else col, edgecolors=col, lw=0.6, zorder=3, label=lab)
    ax.axvline(0, color=INK, lw=0.5)
    ax.set_yticks(y); ax.set_yticklabels([LAB.get(r, r) for r in ROWS] if labels else [], fontsize=5.3)
    if not labels:
        ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Age effect (SD per 10 years)'); ax.set_xlim(-0.35, 0.4)
    ax.set_ylim(y[-1] - 0.8, y[0] + 0.8)
    ax.legend(loc='lower left', fontsize=5.0, handletextpad=0.2, bbox_to_anchor=(-0.02, 1.0), borderaxespad=0.1)
    despine(ax)


a = F.ax(30, 17, 64, H_AB)
forest(a, [('', RED, 'o', None, f'Age + sex (as in Fig. 4g), n = {mu.n.max()}'),
           ('_adj', INK, 'o', 'white', f'+ Hardy scale, ischaemic time, RIN, n = {mu.n_adj.max()}')])
F.tag(2, 4, 'a'); F.txt(30, 4.5, 'Skeletal muscle, all donors', fontsize=5.8)
b = F.ax(108, 17, 64, H_AB)
forest(b, [('_vent', BLUE, 's', None, f'Ventilator cases (Hardy 0), n = {mu.n_vent.max()}'),
           ('_nonvent', RED, '^', None, f'Other deaths (Hardy 1–4), n = {mu.n_nonvent.max()}')], labels=False)
F.tag(100, 4, 'b'); F.txt(108, 4.5, 'Skeletal muscle, within death type (+ sex, ischaemic time, RIN)', fontsize=5.8)
vs = d.assign(vent=d.DTHHRDY == 0).groupby('age_bin').vent.mean()
F.txt(108, 106 - SH, 'Ventilator cases by age: ' + ', '.join(f'{k} {100 * v:.0f}%' for k, v in vs.items()), fontsize=4.8, color=MUTED)

c = F.ax(42, 124 - SH, 36, 24)
sy = np.arange(len(spl))[::-1].astype(float)
std = lambda k: spl[k] / spl.sd
c.hlines(sy + 0.14, std('lo'), std('hi'), color=RED, lw=0.8)
c.scatter(std('beta'), sy + 0.14, s=9, c=RED, lw=0, zorder=3, label='Age + sex (as in Fig. 4j)')
c.hlines(sy - 0.14, std('lo_adj'), std('hi_adj'), color=INK, lw=0.8)
c.scatter(std('beta_adj'), sy - 0.14, s=9, facecolors='white', edgecolors=INK, lw=0.6, zorder=3,
          label='+ Hardy scale, ischaemic time, autolysis score')
c.axvline(0, color=INK, lw=0.5)
c.set_yticks(sy); c.set_yticklabels(spl.endpoint, fontsize=5.3)
c.set_xlabel('Age effect (SD per 10 years)')
for yi, (_, r) in zip(sy, spl.iterrows()):
    c.text(1.03, yi, f'P = {r.p:.3f}; adj. {r.p_adj:.3f}', transform=c.get_yaxis_transform(), fontsize=4.7, va='center')
c.set_ylim(-0.6, 2.6)
c.legend(loc='lower left', fontsize=4.8, handletextpad=0.2, bbox_to_anchor=(-0.02, 1.0), borderaxespad=0.1)
despine(c)
F.tag(2, 112 - SH, 'c'); F.txt(42, 112.5 - SH, f'Spleen H&E (n = {spl.n.max()}; adjusted n = {spl.n_adj.max()})', fontsize=5.8)

e = F.ax(146, 122 - SH, 26, 26)
VL = {('wp_frac', 'score_B_cell'): 'White pulp ~ B-cell score', ('rp_cellularity', 'score_Red_pulp_macrophage'): 'RP cellularity ~ RPM score',
      ('rp_cellularity', 'log2CPM_PTPRC'): 'RP cellularity ~ PTPRC', ('rp_cellularity', 'score_Haemoglobin'): 'RP cellularity ~ haemoglobin',
      ('rp_cellularity', 'score_Neutrophil'): 'RP cellularity ~ neutrophil score', ('rp_eosin_share', 'score_Haemoglobin'): 'RP eosin share ~ haemoglobin',
      ('stroma_frac', 'score_Fibroblast___collagen'): 'Stroma ~ fibroblast/collagen', ('stroma_large_frac', 'score_Fibroblast___collagen'): 'Large stroma ~ fibroblast/collagen'}
val['label'] = [VL[(m, r)] + f" ({ex})" for m, r, ex in zip(val.measure, val.rna, val.expected)]
z = np.arctanh(val.partial_r); se = 1 / np.sqrt(val.n - 5)
val['lo'], val['hi'] = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
vy = np.arange(len(val))[::-1]
agree = np.sign(val.partial_r) == val.expected.map({'+': 1, '-': -1})
colv = np.where(val.p_partial < .05, np.where(agree, RED, BLUE), GREY)
e.hlines(vy, val.lo, val.hi, color=colv, lw=0.8); e.scatter(val.partial_r, vy, s=10, c=colv, lw=0, zorder=3)
e.axvline(0, color=INK, lw=0.5)
e.set_yticks(vy); e.set_yticklabels(val.label, fontsize=4.9)
e.set_xlim(-0.45, 0.55)
e.set_xlabel('Partial r with RNA, same donor\n(adjusted for age and sex)')
despine(e)
F.tag(100, 112 - SH, 'd'); F.txt(146, 112.5 - SH, 'Spleen H&E vs RNA (n = 202)', fontsize=5.8)
val[['measure', 'rna', 'expected', 'partial_r', 'lo', 'hi', 'p_partial', 'n']].to_csv(CHK / 'sfig4_spleen_validation.csv', index=False)
mu.to_csv(CHK / 'sfig4_muscle_covariates.csv', index=False)
F.save('Supplementary_Fig_4')
