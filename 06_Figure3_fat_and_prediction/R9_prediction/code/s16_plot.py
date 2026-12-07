"""Figure 3 b variant from stage 16: individual age prediction, PET/MRI nested CV (10 folds x 5), EX scans removed (n = 847).
Layout and style follow R9_prediction/make_figure3b_v2.py; all numbers and the fold dots are REAL (stage 16 fold MAEs)."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
import logging
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
VARIANT = sys.argv[1] if len(sys.argv) > 1 else 'noEX'   # 'noEX' or 'raw'
import os
MODEL = os.environ.get('R16_MODEL', 'ridge')
RUNP = Path('/mnt/HDD_1/HDD2_users/hanfei/age/R9_prediction/runs/023f3d1b967b')
D = RUNP / (f'16_{VARIANT}_summary' if MODEL == 'ridge' else f'17_lasso_{VARIANT}')
rng = np.random.default_rng(11)   # vertical jitter of the fold dots only

RED, BLUE, GREY, INK, MUTED = '#B2182B', '#2166AC', '#BDBDBD', '#222222', '#6B6B6B'
RAD = '#B87814'
mpl.rcParams.update({
    'font.family': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 6.5,
    'axes.labelsize': 6.2, 'xtick.labelsize': 5.8, 'ytick.labelsize': 5.8, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.2,
    'ytick.major.size': 2.2, 'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5,
    'axes.edgecolor': INK, 'text.color': INK, 'axes.labelcolor': INK, 'pdf.fonttype': 42,
})
W_MM, H_MM = 77, 98
fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))


def axmm(x, y, w, h):
    return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])


def note(x, y, s, **kw):
    kw.setdefault('fontsize', 5.0); kw.setdefault('color', MUTED); kw.setdefault('va', 'top')
    fig.text(x / W_MM, 1 - y / H_MM, s, linespacing=1.3, **kw)


def m(v, f):
    s = f'{v:{f}}'
    return (f'{v:.3f}' if s.startswith('-0') and float(s) == 0 else s).replace('-', '−')


FOLD = pd.read_csv(D / f'{VARIANT}_fold_mae.csv').pivot(index='split', columns='feature_set', values='mae')
G = pd.read_csv(D / f'{VARIANT}_gains.csv').set_index(['set_x', 'set_ref'])
T = pd.read_csv(D / f'{VARIANT}_metrics.csv').set_index('feature_set')

# label, x set, reference set, colour, bold
ROWS = [
    ('header', 'Compared with organ SUVmean'),
    ('Organ SUVmean + ED network', 'P3', 'P2', RED, True),
    ('Organ SUVmean + SUVmean network', 'P21', 'P2', MUTED, False),
    ('ED network alone', 'P0', 'P2', RED, False),
    ('header', 'ED network compared with'),
    ('SUVmean network', 'P0', 'P1', MUTED, False),
    ('Organ-averaged ED', 'P0', 'P0s', MUTED, False),
    ('Kurtosis network', 'P0', 'dKU', RAD, False),
    ('Skewness network', 'P0', 'dSK', RAD, False),
]

fig.text(1 / W_MM, 1 - 1 / H_MM, 'b', fontsize=8, fontweight='bold', va='top')
note(5, 1.6, 'Individual age prediction (PET/MRI, EX removed, n = 847)' if VARIANT == 'noEX' else
     'Individual age prediction (PET/MRI, all scans, n = 863)', color=INK, fontsize=6.2)

AX_X, AX_W, TOP, H = 38, 25, 10, 60
ax = axmm(AX_X, TOP, AX_W, H)
xl = (-1.9, 1.9)
n = len(ROWS)
ypos = np.arange(n)[::-1].astype(float)
ax.axvline(0, color=INK, lw=0.5)
ytick, ylab, ystyle, sep = [], [], [], []
for row, y in zip(ROWS, ypos):
    if row[0] == 'header':
        ax.text(-0.02, y - 0.05, row[1], transform=ax.get_yaxis_transform(), ha='right',
                va='center', fontsize=5.6, fontstyle='italic', color=MUTED)
        sep.append(y + 0.5)
        continue
    lab, x, r, col, bold = row
    g = G.loc[(x, r)]
    f = (FOLD[r] - FOLD[x]).to_numpy()
    assert int((f > 0).sum()) == g.n_better_folds and abs(f.mean() - g.gain) < 1e-12
    inside = (f >= xl[0]) & (f <= xl[1])
    ax.scatter(f[inside], y + rng.uniform(-0.22, 0.22, inside.sum()), s=2.2, color=col, alpha=0.3, lw=0, zorder=1)
    a, b = max(g.gain_ci_low, xl[0] + 0.08), min(g.gain_ci_high, xl[1] - 0.08)
    ax.plot([a, b], [y, y], color=col, lw=1.6 if bold else 1.1, solid_capstyle='butt', zorder=2)
    if g.gain_ci_low < xl[0]:
        ax.plot(xl[0] + 0.08, y, marker='<', ms=2.6, color=col, zorder=3)
    if g.gain_ci_high > xl[1]:
        ax.plot(xl[1] - 0.08, y, marker='>', ms=2.6, color=col, zorder=3)
    ax.scatter(g.gain, y, s=20 if bold else 14, color=col, zorder=4, lw=0.6, edgecolor='white')
    n_hi, n_lo = int((f > xl[1]).sum()), int((f < xl[0]).sum())
    if n_hi:
        ax.text(xl[1] - 0.05, y - 0.38, f"{n_hi} fold{'s' if n_hi > 1 else ''} > {m(xl[1], '.1f')} (max {m(f.max(), '.1f')})", fontsize=4.6, color=col,
                va='center', ha='right', bbox=dict(fc='white', ec='none', pad=0.3), zorder=5)
    if g.gain_ci_high > xl[1]:
        ax.text(xl[1] - 0.05, y + 0.38, f"CI {m(g.gain_ci_low, '.2f')} to {m(g.gain_ci_high, '.2f')}", fontsize=4.6, color=col,
                va='center', ha='right', bbox=dict(fc='white', ec='none', pad=0.3), zorder=5)
    if n_lo:
        ax.text(xl[0] + 0.05, y - 0.38, f"{n_lo} fold{'s' if n_lo > 1 else ''} < {m(xl[0], '.1f')}", fontsize=4.6, color=col,
                va='center', ha='left', bbox=dict(fc='white', ec='none', pad=0.3), zorder=5)
    plab = 'P < 0.001' if g.p < 0.001 else f'P = {g.p:.2f}' if g.p >= 0.01 else f'P = {g.p:.3f}'
    ax.text(xl[1] + 0.15, y + 0.13, f'{int(g.n_better_folds)}/50', fontsize=5.6, va='center',
            fontweight='bold' if bold else 'normal', clip_on=False)
    ax.text(xl[1] + 0.15, y - 0.2, plab, fontsize=4.8, color=MUTED, va='center', clip_on=False)
    ytick.append(y); ylab.append(lab); ystyle.append((col, bold))
for s in sep[1:]:
    ax.axhline(s, color=GREY, lw=0.5)
ax.set_xlim(*xl); ax.set_ylim(-0.6, n - 0.4)
ax.set_yticks(ytick); ax.set_yticklabels(ylab, fontsize=5.6)
for t, (col, bold) in zip(ax.get_yticklabels(), ystyle):
    t.set_color(INK if col == MUTED else col); t.set_fontweight('bold' if bold else 'normal')
ax.tick_params(axis='y', length=0, pad=3)
ax.spines[['top', 'right', 'left']].set_visible(False)
ax.set_xticks([-1, 0, 1]); ax.set_xticklabels(['−1', '0', '1'])
ax.set_xlabel('Reduction in age error, MAE (years)')
note(AX_X + AX_W + 1.5, TOP - 4.2, 'folds\nbetter', fontsize=4.8, ha='left')

note(2, 78,
     ('Ridge' if MODEL == 'ridge' else 'Lasso') + ' regression, penalty chosen by inner ' + ('10' if MODEL == 'ridge' else '5') + '-fold CV.\n'
     'Dot + bar: mean gain over 50 folds (10 × 5), 95% CI (Nadeau–Bengio);\n'
     '> 0 = smaller error; no multiplicity correction. Small dots: individual folds.\n'
     f"MAE: covariates only {T.at['C0', 'mae']:.2f}, organ SUVmean {T.at['P2', 'mae']:.2f}, "
     f"+ ED network {T.at['P3', 'mae']:.2f} years.\n"
     'SUVmean network: same 105 organ pairs, edge = |ΔSUVmean|.\n'
     'Organ-averaged ED: each organ\'s mean W to the other 14 (15 features).\n'
     'Kurtosis / skewness network: same 105 pairs, edge = |Δkurtosis| / |Δskewness|.\n'
     +
     ('EX: scans flagged by the pre-specified objective screening (16 of 863).' if VARIANT == 'noEX' else
      'All 863 scans, including 16 flagged by the objective screening (EX).'),
     fontsize=4.8)

STEM = f'Figure3b_{VARIANT}' + ('' if MODEL == 'ridge' else '_lasso')
fig.savefig(D / f'{STEM}.png', dpi=450)
fig.savefig(D / f'{STEM}.pdf')
print('saved', D / f'{STEM}.png')
