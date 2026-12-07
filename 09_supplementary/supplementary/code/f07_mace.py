"""Supplementary Fig. 7. Age, BNP and MACE in HFrEF (n = 122, 16 events): Kaplan–Meier curves by burden count
(averaged over 100 imputations of BNP), event rates and hazard ratios across sensitivity analyses.
Reads figure5_bmi_hf/two_burden_bnp/results; nothing is refitted.
"""
from sstyle import *

R = F5 / 'two_burden_bnp/results'
km = pd.read_csv(R / 'mi_km_burden.csv'); kr = pd.read_csv(R / 'mi_km_burden_risk.csv')
mr = pd.read_csv(R / 'mi_rates.csv'); br = pd.read_csv(R / 'burden_rates.csv')
mi = pd.read_csv(R / 'mi_cox_pooled.csv'); m2 = pd.read_csv(R / 'mi2_cox_pooled.csv')
cc = pd.read_csv(R / 'cox_main.csv'); se = pd.read_csv(R / 'sensitivity.csv'); bc = pd.read_csv(R / 'burden_cox.csv')

F = Fig(183, 78)
BC = {0: ('Neither', SEQ3[0]), 1: ('One', SEQ3[1]), 2: ('Both', SEQ3[2])}
a = F.ax(14, 9, 44, 40)
for b in [0, 1, 2]:
    d = km[km.burden == b].sort_values('time')
    few = d.n_risk_mean < 3
    cut = d.time[few].min() if few.any() else d.time.max() + 1
    m1 = d.time <= cut
    a.step(d.time[m1], 100 * d.cum_mace[m1], where='post', color=BC[b][1], lw=1.0, label=BC[b][0])
    a.step(d.time[d.time >= cut], 100 * d.cum_mace[d.time >= cut], where='post', color=BC[b][1], lw=0.8, ls=':')
a.text(0.98, 0.02, 'dotted: < 3 at risk', transform=a.transAxes, ha='right', fontsize=4.6, color=MUTED)
a.set_xlim(0, 800); a.set_ylim(0, 56)
a.set_xlabel('Days since PET/CT'); a.set_ylabel('Cumulative MACE (%)')
a.legend(title='Age ≥ 60 y, BNP ≥ median', title_fontsize=5.0, loc='upper left', fontsize=5.0, handlelength=1.4)
despine(a)
ticks = sorted(kr.time.unique())
ticks = [t for t in ticks if t <= 800]
for i, b in enumerate([0, 1, 2]):
    d = kr[kr.burden == b].set_index('time')
    F.txt(4, 60.5 + i * 3.2, BC[b][0], fontsize=4.8, color=BC[b][1])
    for t in ticks:
        F.txt(14 + 44 * t / 800, 60.5 + i * 3.2, f'{d.loc[t, "n_risk"]:.0f}' if t in d.index else '', fontsize=4.8, ha='center')
F.txt(4, 57.3, 'At risk (mean over imputations)', fontsize=4.6, color=MUTED)
F.tag(2, 4, 'a')

b_ = F.ax(74, 9, 22, 40)
x = np.arange(3)
mrb = mr[mr.display == 'burden'].copy(); mrb['g'] = mrb.group.astype(str)
rate_mi = [mrb[mrb.g == str(k)].rate_per100py.iloc[0] for k in [0, 1, 2]]
cb = br[br.endpoint == 'MACE'].set_index('burden')
b_.bar(x - 0.18, rate_mi, width=0.34, color=[BC[k][1] for k in [0, 1, 2]], label='Multiple imputation')
b_.bar(x + 0.18, cb.loc[[0, 1, 2], 'rate_per100py'], width=0.34, color='white', edgecolor=[BC[k][1] for k in [0, 1, 2]], lw=0.8,
       label='Complete cases')
b_.vlines(x + 0.18, cb.loc[[0, 1, 2], 'lo'], cb.loc[[0, 1, 2], 'hi'], color=INK, lw=0.6)
for xi, v in zip(x, rate_mi):
    b_.text(xi - 0.18, v + 1.5, f'{v:.1f}', ha='center', fontsize=4.8)
b_.set_xticks(x); b_.set_xticklabels(['Neither', 'One', 'Both'])
b_.set_ylabel('MACE per 100 person-years')
b_.legend(loc='upper left', fontsize=4.8, handlelength=1.2)
despine(b_)
F.tag(63, 4, 'b')

c = F.ax(130, 9, 24, 58)
rows = []
f = lambda d, t: d[d.term == t].iloc[0]
rows += [('Age, per 10 y', None)]
rows += [('  MI (main)', f(mi[mi.model == 'main'], 'age10')), ('  Chained-equation MI', f(m2[(m2.model == 'main') & m2.analysis.str.startswith('A')], 'age10')),
         ('  Complete cases', f(cc, 'age10')), ('  + uptake time', f(se[se.model == '+ uptake time'], 'age10')),
         ('  NYHA III–IV instead of BNP', f(se[se.model.str.startswith('NYHA')], 'age10')), ('  30-day landmark', f(se[se.model == '30-day landmark'], 'age10'))]
rows += [('log BNP, per SD', None)]
rows += [('  MI (main)', f(mi[mi.model == 'main'], 'b')), ('  Chained-equation MI', f(m2[(m2.model == 'main') & m2.analysis.str.startswith('A')], 'b')),
         ('  Complete cases', f(cc, 'b')), ('  + uptake time', f(se[se.model == '+ uptake time'], 'b')), ('  30-day landmark', f(se[se.model == '30-day landmark'], 'b'))]
rows += [('Burden count, per burden', None)]
rows += [('  MI (main)', f(mi[mi.model == 'burden'], 'burden')), ('  Chained-equation MI', f(m2[(m2.model == 'burden') & m2.analysis.str.startswith('A')], 'burden')),
         ('  Complete cases', f(bc, 'burden'))]
y = np.arange(len(rows))[::-1]
for yi, (lab, r) in zip(y, rows):
    if r is None:
        c.text(-0.02, yi, lab, transform=c.get_yaxis_transform(), ha='right', va='center', fontsize=5.0, fontweight='bold')
        continue
    main = lab.strip() == 'MI (main)'
    col = RED if main else INK
    c.hlines(yi, r.lo, r.hi, color=col, lw=0.8)
    c.scatter(r.HR, yi, s=12 if main else 8, marker='D' if main else 'o', c=col, lw=0, zorder=3)
    c.text(-0.02, yi, lab.strip(), transform=c.get_yaxis_transform(), ha='right', va='center', fontsize=4.8)
    c.text(1.02, yi, f'{r.HR:.2f} ({r.lo:.2f}–{r.hi:.2f})', transform=c.get_yaxis_transform(), va='center', fontsize=4.4)
c.axvline(1, color=INK, lw=0.5)
c.set_xscale('log'); c.set_xticks([0.5, 1, 2, 4, 8]); c.set_xticklabels(['0.5', '1', '2', '4', '8'])
c.set_xlim(0.45, 9); c.set_yticks([]); c.set_ylim(-0.7, len(rows) - 0.3)
c.set_xlabel('Hazard ratio for MACE (95% CI)')
despine(c, left=False)
F.tag(100, 4, 'c')
F.save('Supplementary_Fig_7')
pd.DataFrame([dict(row=l.strip(), HR=r.HR, lo=r.lo, hi=r.hi, P=r.P) for l, r in rows if r is not None]).to_csv(CHK / 'sfig7_forest.csv', index=False)
