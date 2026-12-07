"""Supplementary Fig. 5. Edge-level BMI and TG/HDL effects compared with the ageing direction, and organ enrichment.

Effects D (σ units; BMI per 5 kg m⁻², age/sex-adjusted, PET/CT + scanner; TG/HDL per SD of log TG/HDL-C, adjusted for
age, sex, scanner and BMI, n = 217) and the age effect a (68 vs 41 y, PET/MRI). Cosines are given on the 78 edges
without brain and heart (A78, as in Fig. 5d) and on all 105 edges. Enrichment E_j = C_j/(c·w_j) from Fig. 5c sources.
"""
from scipy import stats
from sstyle import *

E7 = SE / '03_R5/E7'
bm = pd.read_csv(E7 / '03_edge_effects/edge_effects_PETMRI.csv'); bm['edge'] = bm.edge_id.map(canon_edge)
bc = pd.read_csv(E7 / '03_edge_effects/edge_effects_PETCT.csv'); bc['edge'] = bc.edge_id.map(canon_edge)
mu = pd.read_csv(F5 / 'metabolic_upstream/results/edges_main.csv'); mu['edge'] = mu.edge_id.map(canon_edge)
ax = pd.read_csv(E7 / '02_age_axis/frozen_age_axis.csv'); ax['edge'] = ax.edge_id.map(canon_edge)
a78 = pd.read_csv(F5 / 'results/A78_axis.csv'); a78['edge'] = a78.edge_id.map(canon_edge)
t = ax[['edge', 'a', 'A']].merge(bm[['edge', 'D_std', 'q_BMI']].rename(columns={'D_std': 'bmi_mri', 'q_BMI': 'q_mri'}), on='edge')
t = t.merge(bc[['edge', 'D_std', 'q_BMI']].rename(columns={'D_std': 'bmi_ct', 'q_BMI': 'q_ct'}), on='edge')
t = t.merge(mu[['edge', 'D_log_TG_HDL']].rename(columns={'D_log_TG_HDL': 'tg'}), on='edge')
assert len(t) == 105
t['in78'] = t.edge.isin(a78.edge)
assert t.in78.sum() == 78 and np.allclose(t.set_index('edge').loc[a78.edge, 'a'], a78.a)
t['fat'] = t.edge.str.contains('torso_fat')
cos = lambda u, v: float(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v))
res = {}
for k in ['bmi_mri', 'bmi_ct', 'tg']:
    res[k] = dict(cos78=cos(t[t.in78][k], t[t.in78].a), cos105=cos(t[k], t.a), c78=float(np.dot(t[t.in78][k], t[t.in78].a) / np.linalg.norm(t[t.in78].a)))
cp = pd.read_csv(F5 / 'results/compass_points.csv').set_index(['state', 'edge_set'])
assert np.isclose(res['bmi_mri']['cos78'], cp.loc[('BMI_PETMRI', '78'), 'cosine']) and np.isclose(res['bmi_ct']['cos78'], cp.loc[('BMI_PETCT', '78'), 'cosine'])
r_rep = stats.pearsonr(t.bmi_mri, t.bmi_ct)[0]
res = pd.DataFrame(res).T
res.loc['bmi_mri', 'cos78_ci'] = f"{cp.loc[('BMI_PETMRI', '78'), 'cosine_ci_low']:.2f}–{cp.loc[('BMI_PETMRI', '78'), 'cosine_ci_high']:.2f}"
res.loc['bmi_ct', 'cos78_ci'] = f"{cp.loc[('BMI_PETCT', '78'), 'cosine_ci_low']:.2f}–{cp.loc[('BMI_PETCT', '78'), 'cosine_ci_high']:.2f}"
res['r_BMI_MRI_vs_CT_105'] = r_rep
res.to_csv(CHK / 'sfig5_numbers.csv'); print(res)

en = pd.read_csv(F5 / 'results/organ_enrichment.csv')
tg_oc = pd.read_csv(F5 / 'metabolic_upstream/results/organ_contrib.csv')
E = {'BMI, PET/MRI': en[en.cohort == 'BMI_PETMRI'].set_index('organ')[['E', 'E_ci_low', 'E_ci_high']],
     'BMI, PET/CT': en[en.cohort == 'BMI_PETCT'].set_index('organ')[['E', 'E_ci_low', 'E_ci_high']],
     'TG/HDL, PET/CT': tg_oc.set_index('organ')[['E', 'E_lo', 'E_hi']].set_axis(['E', 'E_ci_low', 'E_ci_high'], axis=1)}
pd.concat(E, names=['effect']).to_csv(CHK / 'sfig5_enrichment.csv')
allthree = [o for o in ORGANS if all(E[k].loc[o, 'E_ci_low'] > 1 for k in E)]
print('enriched in all three:', allthree, {k: [o for o in ORGANS if v.loc[o, 'E_ci_low'] > 1] for k, v in E.items()})

# ---------------- figure
F = Fig(183, 116)
COLS = {'bmi_mri': ('BMI, PET/MRI (n = 863)\nper 5 kg/m²', RED), 'bmi_ct': ('BMI, PET/CT (n = 220)\nper 5 kg/m²', RED),
        'tg': ('log TG/HDL-C, PET/CT (n = 217)\nper SD, BMI-adjusted', BLUE)}
for i, k in enumerate(['bmi_mri', 'bmi_ct', 'tg']):
    p = F.ax(14 + i * 44, 9, 32, 32)
    s = t[t.in78]
    p.scatter(s.a[~s.fat], s[k][~s.fat], s=6, c=COLS[k][1], alpha=0.75, lw=0)
    p.scatter(s.a[s.fat], s[k][s.fat], s=9, facecolors='none', edgecolors=INK, lw=0.6, label='edges with torso fat')
    p.scatter(t.a[~t.in78], t[k][~t.in78], s=5, marker='x', c=GREY, lw=0.5, label='brain/heart edges (not in A78)')
    p.axhline(0, color=GREY, lw=0.5); p.axvline(0, color=GREY, lw=0.5)
    p.set_xlabel('Age effect a, PET/MRI (σ)')
    p.set_ylabel('Effect D (σ)' if i == 0 else '')
    p.set_title(COLS[k][0], fontsize=5.6, pad=3)
    p.text(0.04, 0.97, f"cos (78 edges) = {res.loc[k, 'cos78']:.2f}\ncos (105 edges) = {res.loc[k, 'cos105']:.2f}",
           transform=p.transAxes, va='top', fontsize=4.9, bbox=dict(fc='white', ec='none', alpha=0.8, pad=0.5))
    if i == 0:
        p.legend(loc='upper left', bbox_to_anchor=(-0.05, -0.36), ncol=2, fontsize=5.0, handletextpad=0.1, columnspacing=1.2)
    despine(p)
    F.tag(2 + i * 44, 4, 'abc'[i])

d = F.ax(146, 9, 32, 32)
d.scatter(t.bmi_mri, t.bmi_ct, s=6, c=RED, alpha=0.75, lw=0)
lim = [min(t.bmi_mri.min(), t.bmi_ct.min()) * 1.1, max(t.bmi_mri.max(), t.bmi_ct.max()) * 1.1]
d.plot(lim, lim, ls='--', color=MUTED, lw=0.5); d.set_xlim(lim); d.set_ylim(lim)
d.axhline(0, color=GREY, lw=0.5); d.axvline(0, color=GREY, lw=0.5)
d.set_xlabel('BMI effect, PET/MRI (σ)'); d.set_ylabel('BMI effect, PET/CT (σ)')
d.set_title('BMI pattern across platforms', fontsize=5.6, pad=3)
d.text(0.04, 0.97, f'r = {r_rep:.2f} (105 edges)', transform=d.transAxes, va='top', fontsize=4.9)
despine(d)
F.tag(134, 4, 'd')

e = F.ax(26, 64, 150, 36)
x = np.arange(len(ORGANS))
off = {'BMI, PET/MRI': -0.24, 'BMI, PET/CT': 0, 'TG/HDL, PET/CT': 0.24}
sty = {'BMI, PET/MRI': (RED, 'o', RED), 'BMI, PET/CT': (RED, 'o', 'white'), 'TG/HDL, PET/CT': (BLUE, 's', BLUE)}
for k, v in E.items():
    col, mk, fc = sty[k]
    v = v.loc[ORGANS]
    e.vlines(x + off[k], v.E_ci_low, v.E_ci_high, color=col, lw=0.7)
    e.scatter(x + off[k], v.E, s=10, marker=mk, facecolors=fc, edgecolors=col, lw=0.7, zorder=3, label=k)
e.axhline(1, color=INK, lw=0.6, ls='--'); e.axhline(0, color=GREY, lw=0.4)
e.set_xticks(x); e.set_xticklabels([LABEL[o] for o in ORGANS], rotation=35, ha='right', fontsize=5.4)
e.set_ylabel('Enrichment E (contribution to c\nrelative to the organ\'s weight in A)')
e.set_ylim(-1.5, 4.5); e.set_xlim(-0.6, len(ORGANS) - 0.4)
for o in allthree:
    e.axvspan(ORGANS.index(o) - 0.45, ORGANS.index(o) + 0.45, color=LIGHT, zorder=0)
e.legend(loc='upper left', ncol=3, fontsize=5.0, handletextpad=0.2, columnspacing=1.0)
e.text(1.0, 1.0, 'E > 1: organ weighs more in the effect than in ageing', transform=e.transAxes, ha='right', va='bottom', fontsize=4.9, color=MUTED)
despine(e)
F.tag(2, 58, 'e')
F.save('Supplementary_Fig_5')
