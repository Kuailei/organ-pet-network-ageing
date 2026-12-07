"""Supplementary Fig. 3. Shift functions and organ uptake relative to the blood pool (PET/MRI, n = 862).

Reads R10 (blood-pool) results: change per 10 years of each participant's own SUV percentile (or organ mean SUV),
in % of the cohort mean, OLS on age + sex + BMI with HC3 CIs; organ SUV unscaled or divided by each participant's
aortic or caval blood-pool SUV (central voxels >= 6 mm from the vessel surface). Nothing is refitted.
"""
from sstyle import *

sf = pd.read_csv(R10 / 'test2_shift_function.csv')
osl = pd.read_csv(R10 / 'test2_organ_slopes.csv')
bp = pd.read_csv(R10 / 'test1_blood_pool_age.csv')
NORM = {'raw': ('Organ SUV', GREY, '-'), 'aorta': ('÷ aortic blood pool', RED, '-'), 'vena_cava': ('÷ caval blood pool', BLUE, '--')}
ORG4 = [('skeletal_muscle', 'Skeletal muscle'), ('spleen', 'Spleen'), ('pancreas', 'Pancreas'), ('vertebrae', 'Vertebrae')]

# numbers quoted in the text
g = lambda o, n, p: sf[(sf.organ == o) & (sf.norm == n) & (sf.percentile == p)].iloc[0]
chk = pd.DataFrame([dict(organ=o, norm=n, percentile=p, pct=g(o, n, p).pct, lo=g(o, n, p).lo, hi=g(o, n, p).hi, P=g(o, n, p).p)
                    for o in ['spleen', 'skeletal_muscle', 'pancreas', 'vertebrae'] for n in ['raw', 'aorta', 'vena_cava', 'liver']
                    for p in [5, 25, 50, 90, 95]])
chk.to_csv(CHK / 'sfig3_numbers.csv', index=False)
print(chk[chk.organ == 'spleen'].round(3).to_string(index=False))
osl.to_csv(CHK / 'sfig3_organ_slopes_all_norms.csv', index=False)

F = Fig(183, 118)
W, H = 33, 34
for i, (o, lab) in enumerate(ORG4):
    a = F.ax(14 + i * (W + 12), 9, W, H)
    for n, (nl, col, ls) in NORM.items():
        d = sf[(sf.organ == o) & (sf.norm == n)].sort_values('percentile')
        a.fill_between(d.percentile, d.lo, d.hi, color=col, alpha=0.18 if n != 'raw' else 0.30, lw=0)
        a.plot(d.percentile, d.pct, color=col if n != 'raw' else MUTED, ls=ls, lw=0.9, label=nl)
    a.axhline(0, color=INK, lw=0.5)
    a.set_xlim(5, 95); a.set_xticks([5, 25, 50, 75, 95])
    a.set_ylim(-8, 7)
    a.set_title(lab, fontsize=6.2, pad=3)
    a.set_xlabel("Participant's own SUV percentile")
    if i == 0:
        a.set_ylabel('Change per 10 years (%)')
    if o == 'spleen':
        d5 = sf[(sf.organ == o) & (sf.percentile == 5)].set_index('norm')
        a.annotate(f"P5 ÷ aorta {d5.loc['aorta', 'pct']:+.1f}%, P = {d5.loc['aorta', 'p']:.3f}\nP5 ÷ cava {d5.loc['vena_cava', 'pct']:+.1f}%, P = {d5.loc['vena_cava', 'p']:.3f}".replace('-', '−'),
                   xy=(5.5, d5.loc['vena_cava', 'pct']), xytext=(22, -5.6), fontsize=4.7, color=INK,
                   arrowprops=dict(arrowstyle='-', lw=0.4, color=MUTED))
    despine(a)
    F.tag(2 + i * (W + 12), 4, 'abcd'[i])
    if i == 0:
        a.legend(loc='lower right', fontsize=4.9, handlelength=1.6, borderaxespad=0.2)

# e. organ mean SUV slopes, three versions
e = F.ax(26, 62, 132, 38)
o = osl.pivot(index='organ', columns='norm', values='pct')
lo = osl.pivot(index='organ', columns='norm', values='lo'); hi = osl.pivot(index='organ', columns='norm', values='hi')
pv = osl.pivot(index='organ', columns='norm', values='p')
order = o.raw.sort_values(ascending=False).index
x = np.arange(len(order))
off = {'raw': -0.24, 'aorta': 0.0, 'vena_cava': 0.24}
for n, (nl, col, ls) in NORM.items():
    xx = x + off[n]
    e.vlines(xx, lo.loc[order, n], hi.loc[order, n], color=col if n != 'raw' else MUTED, lw=0.7)
    fc = col if n != 'raw' else MUTED
    e.scatter(xx, o.loc[order, n], s=10, marker='o' if n != 'vena_cava' else 's', c=fc, lw=0, zorder=3, label=nl)
e.axhline(0, color=INK, lw=0.5)
e.set_xticks(x); e.set_xticklabels([LABEL[k] for k in order], rotation=40, ha='right', fontsize=5.4)
e.set_ylabel('Change of organ mean SUV\nper 10 years (%)')
e.set_xlim(-0.6, len(order) - 0.4)
e.legend(loc='upper right', ncol=3, fontsize=5.0, handletextpad=0.2, columnspacing=1.0)
despine(e)
F.tag(2, 58, 'e')
bpa = bp.set_index('measure')
F.txt(161, 66, (f"Blood pool per 10 years\naorta {bpa.loc['Aorta core median', 'pct']:+.1f}%\n"
                f"vena cava {bpa.loc['Vena cava core median', 'pct']:+.1f}%"), fontsize=5.0, color=MUTED)
F.save('Supplementary_Fig_3')
