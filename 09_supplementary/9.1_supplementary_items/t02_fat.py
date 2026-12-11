"""Supplementary Tables 3–5 (formerly 2A–C; S2–S4 until 2026-12-09). Organ-specific attribution of the fat-related age effects.

A: proportion of the edge age effect explained by organ fat (R8 run cfedae007c14; no refit here).
B/C: partial Spearman correlations adjusted for age, sex and BMI (PET/MRI, Dixon fat fraction, one-voxel erosion).
   Partial Spearman = Pearson correlation of the residuals of the ranks of x and y after linear regression on
   ranked age, sex and ranked BMI; two-sided t test with n - 2 - 3 df.
"""
import hashlib
from scipy import stats
from sstyle import *

# ---------------- A. decomposition
m = pd.read_csv(R8 / '05_mediation/mediation_key6.csv')
s = pd.read_csv(R8 / '05_mediation/mediation_sensitivity_key6.csv')
rows = []
for e in KEY6:
    a, b = e.split('__')
    mm = m[(m.cohort == 'PETMRI') & (m.edge == e)].iloc[0]
    ss = s[(s.cohort == 'PETMRI') & (s.edge == e)].set_index('variant')
    cc = m[(m.cohort == 'PETCT') & (m.edge == e)].iloc[0]
    pct = lambda v: f'{100 * v:.0f}%'
    rows.append({
        'Edge': edge_label(e), 'Direction': 'convergent' if mm.a_total > 0 else 'divergent',
        'Δ total, PET/MRI (SD)': f'{mm.a_total:+.2f}',
        'Δ adjusted for both organs (SD)': f'{mm.a_adj:+.2f}',
        'Explained, both organs (95% CI)': f'{pct(mm.proportion)} ({pct(mm.prop_ci_low)} to {pct(mm.prop_ci_high)})',
        f'Explained, fat of first organ only': f'{pct(ss.loc["only_i", "proportion"])} ({LABEL[a]})',
        f'Explained, fat of second organ only': f'{pct(ss.loc["only_j", "proportion"])} ({LABEL[b]})',
        'Linear fat terms': pct(ss.loc['linear', 'proportion']),
        'Mask erosion 0 voxels': pct(ss.loc['erosion0', 'proportion']),
        'Mask erosion 2 voxels': pct(ss.loc['erosion2', 'proportion']),
        'PET/CT, CT fat index, both organs (95% CI)':
            f'{pct(cc.proportion)} ({pct(cc.prop_ci_low)} to {pct(cc.prop_ci_high)})',
    })
tA = pd.DataFrame(rows)

# ---------------- B/C. partial Spearman correlations
z = np.load(R9 / '01_features/features_PETMRI.npz')
f = pd.DataFrame(z['P4'], columns=z['P4_names']); f['h'] = z['subject_hash']
w = pd.DataFrame(z['P0'], columns=z['P0_names']); w['h'] = z['subject_hash']
w = w.rename(columns={c: canon_edge(c) for c in w.columns if '__' in c})
subj = pd.read_csv(R9 / '00_QC/subjects_PETMRI.csv')
subj = subj.rename(columns={[c for c in subj.columns if 'hash' in c][0]: 'h'})
ff = pd.read_csv(R8 / '03_qc/mediator_PETMRI_dixon_ff_e1.csv')
ff = ff.rename(columns={c: 'FF_' + c for c in ff.columns if c != 'PID'})
ff['h'] = ff.PID.map(lambda p: hashlib.sha256(str(p).encode()).hexdigest()[:12])
d = f.merge(w, on='h').merge(subj[['h', 'age', 'male', 'BMI']], on='h').merge(ff.drop(columns='PID'), on='h', how='left')
assert len(d) == 863


def pspear(x, y):
    dd = d[[x, y, 'age', 'male', 'BMI']].dropna()
    rk = stats.rankdata
    X = np.column_stack([np.ones(len(dd)), rk(dd.age), dd.male, rk(dd.BMI)])
    res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
    r = np.corrcoef(res(rk(dd[x])), res(rk(dd[y])))[0, 1]
    n = len(dd); df = n - 2 - 3
    p = 2 * stats.t.sf(abs(r * np.sqrt(df / (1 - r ** 2))), df)
    return r, p, n


lab = {'FF_skeletal_muscle': 'Skeletal muscle Dixon FF', 'FF_pancreas': 'Pancreas Dixon FF',
       'FF_vertebrae': 'Vertebral Dixon FF', 'FF_spleen': 'Spleen Dixon FF',
       'skeletal_muscle__mean': 'Skeletal muscle mean SUV', 'skeletal_muscle__p50': 'Skeletal muscle median SUV',
       'skeletal_muscle__p10': 'Skeletal muscle SUV P10', 'skeletal_muscle__p90': 'Skeletal muscle SUV P90',
       'pancreas__p10': 'Pancreas SUV P10', 'pancreas__p50': 'Pancreas median SUV', 'pancreas__p90': 'Pancreas SUV P90',
       'vertebrae__p10': 'Vertebral SUV P10', 'vertebrae__p50': 'Vertebral median SUV', 'vertebrae__p90': 'Vertebral SUV P90',
       'spleen__p10': 'Spleen SUV P10', 'spleen__p50': 'Spleen median SUV', 'spleen__p90': 'Spleen SUV P90'}
pairs = [
    ('Fat and the organ\'s own uptake', 'FF_skeletal_muscle', 'skeletal_muscle__p10'),
    ('Fat and the organ\'s own uptake', 'FF_skeletal_muscle', 'skeletal_muscle__p50'),
    ('Fat and the organ\'s own uptake', 'FF_skeletal_muscle', 'skeletal_muscle__p90'),
    ('Fat and the organ\'s own uptake', 'FF_pancreas', 'pancreas__p10'),
    ('Fat and the organ\'s own uptake', 'FF_pancreas', 'pancreas__p50'),
    ('Fat and the organ\'s own uptake', 'FF_pancreas', 'pancreas__p90'),
    ('Fat and the organ\'s own uptake', 'FF_vertebrae', 'vertebrae__p10'),
    ('Fat and the organ\'s own uptake', 'FF_vertebrae', 'vertebrae__p50'),
    ('Fat and the organ\'s own uptake', 'FF_vertebrae', 'vertebrae__p90'),
    ('Fat and the organ\'s own uptake', 'FF_spleen', 'spleen__p10'),
    ('Fat and the organ\'s own uptake', 'FF_spleen', 'spleen__p50'),
    ('Fat and the organ\'s own uptake', 'FF_spleen', 'spleen__p90'),
    ('Fat in different organs', 'FF_skeletal_muscle', 'FF_pancreas'),
    ('Fat in different organs', 'FF_skeletal_muscle', 'FF_vertebrae'),
    ('Fat in different organs', 'FF_pancreas', 'FF_vertebrae'),
]
tB = []
for grp, x, y in pairs:
    r, p, n = pspear(x, y)
    tB.append({'Group': grp, 'Variable 1': lab[x], 'Variable 2': lab[y], 'n': n, 'Partial ρ': round(r, 3),
               'P': fmt_p(p), 'P_numeric': p})
tB = pd.DataFrame(tB)

pedges = [e for e in EDGES if 'pancreas' in e.split('__')] + ['skeletal_muscle__vertebrae', 'spleen__vertebrae']
tC = []
for e in pedges:
    r, p, n = pspear('FF_skeletal_muscle', e)
    tC.append({'Edge W': edge_label(e), 'Contains pancreas': 'pancreas' in e, 'Contains skeletal muscle': 'skeletal_muscle' in e,
               'n': n, 'Partial ρ with skeletal muscle Dixon FF': round(r, 3), 'P': fmt_p(p), 'P_numeric': p})
tC = pd.DataFrame(tC)

tA.to_csv(TAB / 'Table_S3.csv', index=False)
tB.drop(columns='P_numeric').to_csv(TAB / 'Table_S4.csv', index=False)
tC.drop(columns='P_numeric').to_csv(TAB / 'Table_S5.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
print(tA.to_string()); print(tB.drop(columns='P_numeric').to_string()); print(tC.drop(columns='P_numeric').to_string())
