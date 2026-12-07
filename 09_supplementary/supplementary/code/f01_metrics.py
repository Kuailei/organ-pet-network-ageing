"""Supplementary Fig. 1. Ageing directions with alternative inter-organ metrics (R7 metric benchmark).

PET/MRI n = 863 (primary sample), PET/CT n = 220. Direction = vector of 105 standardised age contrasts (68 vs 41 y)
of one metric; similarity with the ED direction is the cosine. Reads R7 results; nothing is refitted.
"""
from scipy import stats
from sstyle import *

r = pd.read_csv(R7 / '03_age_effects/age_effects_long.csv'); r['edge'] = r.edge_id.map(canon_edge)
ms = pd.read_csv(R7 / '05_replication/metric_summary.csv').set_index('metric')
cm = pd.read_csv(R7 / '14_source_data/check2_direction_cosine.csv')
ax0 = pd.read_csv(SE / '03_R5/E7/02_age_axis/frozen_age_axis.csv'); ax0['edge'] = ax0.edge_id.map(canon_edge)
m0 = r[r.metric == 'M0'].merge(ax0, on='edge')
assert np.isclose(np.dot(m0.A_MRI, m0.A), 1.0)  # R7 M0 = primary ageing direction A

NAME = {'M1': 'ED (linear)', 'M2': 'ED of log SUV', 'M3': 'Mean difference', 'M4': 'Median difference',
        'M6': 'Wasserstein-1', 'M7': 'Kolmogorov–Smirnov', 'M8': 'Jensen–Shannon', 'M5': 'ED, shape only',
        'M9': '|Δ entropy|', 'M10': '|Δ variance|', 'M11': 'Feature network (MSN-like)', 'M0': 'ED, W = exp(−ED)'}
G1 = ['M1', 'M2', 'M6', 'M7', 'M8', 'M3', 'M4']   # metrics that contain the location of the distributions
G2 = ['M5', 'M9', 'M10', 'M11']                   # shape, dispersion and feature metrics
cos = ms[['C4_cos_A_vs_M0_MRI', 'C4_cos_A_vs_M0_CT', 'C2_n_sig_MRI', 'C2_n_sig_CT']].loc[G1 + G2]
cos.columns = ['cos_MRI', 'cos_CT', 'n_sig_MRI', 'n_sig_CT']
rng_g1 = (cos.loc[G1, ['cos_MRI', 'cos_CT']].values.min(), cos.loc[G1, ['cos_MRI', 'cos_CT']].values.max())
out = cos.copy(); out.insert(0, 'metric_name', [NAME[k] for k in out.index])
out['group'] = ['location-containing' if k in G1 else 'shape/dispersion/feature' for k in out.index]
out.to_csv(CHK / 'sfig1_numbers.csv')
print(out.round(3).to_string()); print('range G1 (both cohorts): %.3f–%.3f' % rng_g1)

F = Fig(183, 127)
# ---------------- a. cosine with ED direction (top and bottom aligned with c)
TOP, SIDE = 12, 48                                   # a and c share top (mm) and height
a = F.ax(36, TOP, 64, SIDE)
order = G1 + G2
y = np.arange(len(order))[::-1].astype(float)
y[len(G1):] -= 0.8
GC = {k: (RED if k in G1 else BLUE) for k in order}
GL = {k: (RED_L if k in G1 else BLUE_L) for k in order}
a.axvspan(*rng_g1, color=RED, alpha=0.10, lw=0)
for yi, k in zip(y, order):
    a.plot([cos.cos_MRI[k], cos.cos_CT[k]], [yi, yi], color=GL[k], lw=1.0, alpha=0.7, zorder=1)
a.scatter(cos.cos_MRI[order], y, s=16, c=[GC[k] for k in order], lw=0, zorder=3)
a.scatter(cos.cos_CT[order], y, s=16, facecolors='white', edgecolors=[GC[k] for k in order], lw=0.9, zorder=3)
a.scatter([], [], s=16, c=MUTED, lw=0, label='PET/MRI (n = 863)')
a.scatter([], [], s=16, facecolors='white', edgecolors=MUTED, lw=0.9, label='PET/CT (n = 220)')
a.set_yticks(y); a.set_yticklabels([NAME[k] for k in order], fontsize=5.4)
for tl, k in zip(a.get_yticklabels(), order):
    tl.set_color(GC[k])
a.set_xlim(0, 1); a.set_xticks([0, .25, .5, .75, 1])
a.set_xlabel('Cosine with the ED ageing direction')
a.axhline((y[len(G1) - 1] + y[len(G1)]) / 2, color=LIGHT, lw=0.6, xmin=-0.6, clip_on=False)
a.text(0.98, y[0] + 0.9, 'Metrics that include location', ha='right', va='bottom', fontsize=5.2, color=RED)
a.text(0.98, y[len(G1)] + 0.35, 'Shape, dispersion, feature metrics', ha='right', va='bottom', fontsize=5.2, color=BLUE)
a.legend(loc='upper left', fontsize=5.2, handletextpad=0.2, bbox_to_anchor=(0, 0.93))
a.set_ylim(y[-1] - 0.7, y[0] + 1.8)
despine(a)
F.tag(2, 5, 'a')

# ---------------- b. cosine matrix (PET/MRI lower triangle, PET/CT upper triangle)
keys = ['M0'] + G1 + G2
M = np.full((len(keys), len(keys)), np.nan)
for i, ka in enumerate(keys):
    for j, kb in enumerate(keys):
        co = 'PETMRI' if i > j else 'PETCT'
        if i == j:
            M[i, j] = 1
            continue
        v = cm[(cm.cohort == co) & (cm.metric_a == ka) & (cm.metric_b == kb)].cosine
        M[i, j] = v.iloc[0]
c = F.ax(127, TOP, SIDE, SIDE)
im = c.imshow(M, cmap=CMAP, vmin=-1, vmax=1)
lab = ['ED (W)'] + [NAME[k].replace(' (MSN-like)', '') for k in G1 + G2]
c.set_xticks(range(len(keys))); c.set_xticklabels(lab, rotation=90, fontsize=4.8)
c.set_yticks(range(len(keys))); c.set_yticklabels(lab, fontsize=4.8)
for i in range(len(keys)):
    for j in range(len(keys)):
        if i != j:
            c.text(j, i, f'{M[i, j]:.2f}'.replace('0.', '.').replace('-.', '−.'), ha='center', va='center', fontsize=3.4,
                   color='white' if abs(M[i, j]) > 0.65 else INK)
c.plot([-0.5, len(keys) - 0.5], [-0.5, len(keys) - 0.5], color=INK, lw=0.5)
c.tick_params(length=0)
for s in c.spines.values():
    s.set_visible(False)
c.text(0.5, 1.03, 'Lower triangle, PET/MRI; upper triangle, PET/CT', transform=c.transAxes, fontsize=5, ha='center', va='bottom', color=MUTED)
cb = F.ax(177.2, TOP + 4, 1.4, 30)
F.fig.colorbar(im, cax=cb, ticks=[-1, 0, 1]); cb.tick_params(labelsize=4.8, length=1.5)
cb.set_title('cos', fontsize=5, pad=2)
F.tag(103, 5, 'b')

# ---------------- c. edge-level scatter, PET/MRI, 7 location-containing metrics
x0 = m0.set_index('edge').a_MRI
q0 = m0.set_index('edge').q_MRI
sig = q0 < .05
colr = np.where(~sig, GREY, np.where(x0 > 0, RED, BLUE))
W, H, gap = 19.5, 19.5, 5.0
for i, k in enumerate(G1):
    d = r[r.metric == k].set_index('edge').loc[x0.index]
    xx, yy = x0.values, d.a_MRI.values
    axk = F.ax(12 + i * (W + gap), 87, W, H)
    axk.scatter(xx, yy, c=colr, s=3.2, lw=0)
    lim = max(np.abs(xx).max(), np.abs(yy).max()) * 1.08
    axk.set_xlim(-lim, lim); axk.set_ylim(-lim, lim)
    axk.axhline(0, color=GREY, lw=0.4); axk.axvline(0, color=GREY, lw=0.4)
    axk.plot([-lim, lim], [-lim, lim], ls='--', color=MUTED, lw=0.5)
    axk.set_title(NAME[k], fontsize=5.4, pad=2)
    axk.text(0.04, 0.96, f'cos = {cos.cos_MRI[k]:.2f}', transform=axk.transAxes, fontsize=4.8, va='top')
    axk.tick_params(labelsize=4.6)
    if i == 0:
        axk.set_ylabel('Δ, alternative metric (SD)', fontsize=5.4)
    axk.set_xlabel('Δ, ED (SD)', fontsize=5.2)
    despine(axk)
F.tag(2, 80, 'c')
F.txt(12, 118, 'Each point is one of 105 organ pairs (PET/MRI, n = 863). Colour: ED edges converging (red) or diverging (blue) with age at q < 0.05; grey, not significant.',
      fontsize=5, color=MUTED)
F.save('Supplementary_Fig_1')
