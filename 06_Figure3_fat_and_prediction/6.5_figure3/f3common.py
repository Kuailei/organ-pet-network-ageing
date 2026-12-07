"""Figure 3 (and Extended Data) shared paths and style - identical conventions to Figure 1/2 (make_figure1.py)."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import matplotlib as mpl                # noqa: E402
mpl.use('Agg')
import logging                          # noqa: E402
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
import matplotlib.pyplot as plt         # noqa: E402

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
OUT = AGE / 'figure3_final'
PA = OUT / 'panel_a'
R7 = AGE / 'R7_metric_benchmark' / 'runs' / '937f8570af28'
R8 = AGE / 'R8_fat_mediation' / 'runs' / 'cfedae007c14'
R9_RUNS = AGE / 'R9_prediction' / 'runs'
SRC = OUT / 'source'


def r9_run():
    runs = [p for p in R9_RUNS.iterdir() if p.is_dir() and (p / 'complete.json').exists() and not p.name.endswith('_pilot')]
    assert len(runs) == 1, f'expected one completed R9 run, found {[p.name for p in runs]}'
    return runs[0]


R9 = r9_run()

RED, BLUE, GREY = '#B2182B', '#2166AC', '#BDBDBD'
INK, MUTED = '#222222', '#6B6B6B'
PANC, MUSC = '#B87814', '#5E81AC'
SET_COL = {'P0': RED, 'P1': MUTED, 'P2': INK, 'P3': RED, 'P4': '#B87814'}
BAND_COL = {'low': '#D8B365', 'mid': '#C7C7C7', 'high': '#6F6F6F'}
LABEL = {'brain': 'Brain', 'spleen': 'Spleen', 'kidney': 'Kidney', 'liver': 'Liver', 'stomach': 'Stomach', 'pancreas': 'Pancreas',
         'adrenal_glands': 'Adrenal glands', 'lung': 'Lung', 'thyroid_gland': 'Thyroid', 'intestine': 'Intestine', 'heart': 'Heart',
         'subcutaneous_fat': 'Subcutaneous fat', 'torso_fat': 'Torso fat', 'skeletal_muscle': 'Skeletal muscle', 'vertebrae': 'Vertebrae'}
KEY6 = ['pancreas__skeletal_muscle', 'skeletal_muscle__vertebrae', 'pancreas__subcutaneous_fat', 'pancreas__torso_fat',
        'spleen__pancreas', 'spleen__vertebrae']
CONV4, DIV2 = KEY6[:4], KEY6[4:]


def edge_label(e):
    a, b = e.split('__')
    return f'{LABEL[a]}–{LABEL[b]}'


mpl.rcParams.update({
    'font.family': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 6.0,
    'axes.titlesize': 6.5, 'axes.labelsize': 6.0, 'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5, 'legend.fontsize': 5.5,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2,
    'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5, 'axes.edgecolor': INK, 'text.color': INK, 'axes.labelcolor': INK,
    'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
})


class Fig:
    """Figure on a millimetre grid (Figure 1/2 conventions)."""

    def __init__(self, w_mm, h_mm):
        self.W, self.H = w_mm, h_mm
        self.fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4))

    def axmm(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H], **kw)

    def tag(self, x, y, letter):
        self.fig.text(x / self.W, 1 - y / self.H, letter, fontsize=8, fontweight='bold', va='top')

    def text(self, x, y, s, **kw):
        kw.setdefault('fontsize', 6); kw.setdefault('color', INK)
        return self.fig.text(x / self.W, 1 - y / self.H, s, **kw)

    def save(self, stem):
        self.fig.savefig(OUT / f'{stem}.pdf', dpi=600)
        self.fig.savefig(OUT / f'{stem}.png', dpi=450)
        plt.close(self.fig)


def despine(ax, left=True, bottom=True):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines['left'].set_visible(left)
    ax.spines['bottom'].set_visible(bottom)


def src(name):
    return pd.read_csv(SRC / name)
