"""Shared paths, style and helpers for the Supplementary Information (manuscript v4).

Conventions follow the main figures (Arial 5.5-6.5 pt, pdf.fonttype 42, millimetre grid, RdBu palette).
Reads only finished result files; no participant names are written (IDs are replaced by running numbers).
"""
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

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
SUP = AGE / 'supplementary'
FIG, TAB, DAT, CHK = SUP / 'figures', SUP / 'tables', SUP / 'data', SUP / 'checks'
R1 = AGE / 'R1_test_retest/runs/ab939b59c2e0'
R7 = AGE / 'R7_metric_benchmark/runs/937f8570af28'
R8 = AGE / 'R8_fat_mediation/runs/cfedae007c14'
R9 = AGE / 'R9_prediction/runs/023f3d1b967b'
R10 = AGE / 'R10_blood_pool/results'
SE = AGE / 'sensitivity_extreme_scans/runs/33be5720fd2d'
SEF = AGE / 'sensitivity_extreme_scans/figures_final'
F5 = AGE / 'figure5_bmi_hf'
R3B = AGE / 'R3_global_scale_check/R3b_common_factor/runs/极端值/02_tech_covariates'
GTEX = Path('/mnt/HDD_1/HDD2_users/hanfei/GTEx_v8')
MUSCLE = Path('/mnt/HDD_1/HDD2_users/hanfei/基因关联/muscle')
SPLEEN = Path('/mnt/HDD_1/HDD2_users/hanfei/基因关联/spleen')

RED, RED_L, BLUE, BLUE_L = '#B2182B', '#D6604D', '#2166AC', '#6BAED6'
GREY, INK, MUTED, LIGHT = '#BDBDBD', '#222222', '#6B6B6B', '#ECECEC'
HF, HF_L, GREEN, ORANGE = '#5E3C99', '#B2ABD2', '#1B7837', '#E08214'
MUSC, SPL, PANC = '#8C2D04', '#54278F', '#B87814'
CMAP = mpl.colormaps['RdBu_r']
# Shared supplementary colour scheme (2026-12-07): red/blue/grey only.
#   RED = effect or group of interest, BLUE = comparison group, GREY/INK = reference or neutral;
#   filled marker = PET/MRI or unadjusted, open marker = PET/CT or adjusted;
#   ordered groups = one red ramp light -> dark (SEQ3); age = Blues ramp (S2).
#   HF, HF_L, GREEN, ORANGE, MUSC, SPL and PANC are main-figure colours and are not used in the supplement.
SEQ3 = ('#F4A582', '#D6604D', '#67001F')

ORGANS = ['brain', 'spleen', 'kidney', 'liver', 'stomach', 'pancreas', 'adrenal_glands', 'lung', 'thyroid_gland',
          'intestine', 'heart', 'subcutaneous_fat', 'torso_fat', 'skeletal_muscle', 'vertebrae']
LABEL = {'brain': 'Brain', 'spleen': 'Spleen', 'kidney': 'Kidney', 'liver': 'Liver', 'stomach': 'Stomach',
         'pancreas': 'Pancreas', 'adrenal_glands': 'Adrenal glands', 'lung': 'Lung', 'thyroid_gland': 'Thyroid',
         'intestine': 'Intestine', 'heart': 'Heart', 'subcutaneous_fat': 'Subcutaneous fat', 'torso_fat': 'Torso fat',
         'skeletal_muscle': 'Skeletal muscle', 'vertebrae': 'Vertebrae'}
EDGES = [f'{a}__{b}' for i, a in enumerate(ORGANS) for b in ORGANS[i + 1:]]
KEY6 = ['pancreas__skeletal_muscle', 'skeletal_muscle__vertebrae', 'pancreas__subcutaneous_fat', 'pancreas__torso_fat',
        'spleen__pancreas', 'spleen__vertebrae']

mpl.rcParams.update({
    'font.family': ['Arial'], 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold', 'mathtext.sf': 'Arial', 'mathtext.fallback': None,  # all text in Arial (2026-12-06)
     'font.size': 6.0,
    'axes.titlesize': 6.3, 'axes.labelsize': 6.0, 'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5,
    'legend.fontsize': 5.5, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5,
    'axes.edgecolor': INK, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'legend.frameon': False,
})


def edge_label(e, sep='–'):
    a, b = e.split('__')
    return f'{LABEL[a]}{sep}{LABEL[b]}'


def canon_edge(e):
    """Return the edge id in the ORGANS order used by EDGES (organ order inside the id may differ between runs)."""
    a, b = e.split('__')
    return f'{a}__{b}' if ORGANS.index(a) < ORGANS.index(b) else f'{b}__{a}'


class Fig:
    """Figure on a millimetre grid (main-figure conventions)."""

    def __init__(self, w_mm, h_mm):
        self.W, self.H = w_mm, h_mm
        self.fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4))

    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H], **kw)

    def tag(self, x, y, letter):
        self.fig.text(x / self.W, 1 - y / self.H, letter, fontsize=8, fontweight='bold', va='top', ha='left')

    def txt(self, x, y, s, **kw):
        kw.setdefault('fontsize', 5.5)
        kw.setdefault('va', 'top')
        return self.fig.text(x / self.W, 1 - y / self.H, s, **kw)

    def save(self, stem):
        FIG.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(FIG / f'{stem}.pdf')
        self.fig.savefig(FIG / f'{stem}.png', dpi=450)
        plt.close(self.fig)
        print('wrote', FIG / f'{stem}.pdf')


def despine(ax, left=True, bottom=True):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines['left'].set_visible(left)
    ax.spines['bottom'].set_visible(bottom)


def fmt_p(p, star=False):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return 'n.a.'
    if p <= 0:
        return '< 0.001'
    if p < 0.001:
        m, e = _mant(p)
        return f'{m} × 10^{e}' if not star else f'{m}e{e}'
    if p < 0.1:
        return f'{p:.3f}'
    return f'{p:.2f}'


def _mant(p):
    e = int(np.floor(np.log10(p)))
    m = int(round(p / 10 ** e))
    if m == 10:
        m, e = 1, e + 1
    return m, e


def fmt_p_mpl(p):
    """P value for matplotlib text (mathtext superscript)."""
    if p < 0.001:
        m, e = _mant(p)
        return f'{m}×10$^{{{e}}}$'
    if p < 0.01:
        return f'{p:.3f}'
    return f'{p:.2f}'


def mean_sd(x, d=1):
    x = pd.Series(x).dropna().astype(float)
    return f'{x.mean():.{d}f} ± {x.std():.{d}f}'


def med_iqr(x, d=1):
    x = pd.Series(x).dropna().astype(float)
    return f'{x.median():.{d}f} ({x.quantile(.25):.{d}f}–{x.quantile(.75):.{d}f})'


def rng(x, d=0):
    x = pd.Series(x).dropna().astype(float)
    return f'{x.min():.{d}f}–{x.max():.{d}f}'


def n_pct(mask):
    mask = pd.Series(mask).dropna().astype(bool)
    return f'{int(mask.sum())} ({100 * mask.mean():.1f}%)'
