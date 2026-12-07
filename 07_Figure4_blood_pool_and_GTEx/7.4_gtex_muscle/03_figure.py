#!/usr/bin/env python3
"""Figure 4 skeletal muscle panels (format as pancreas/code/05_figure.py):
a  UMAP of the Lai et al. 2024 human skeletal muscle atlas, published coordinates and annotation (02_export_umap.py)
b  myosin heavy chain composition of GTEx v8 skeletal muscle by age bin: MYH7 (type I) / MYH2 (IIa) / MYH1 (IIx) read shares
c  age effects per 10 y (sex-adjusted, 95 % CI, BH q) of cell-type marker scores, coloured as in a, and FDG-uptake genes
Inputs: results/02_umap/umap_coords.csv, results/01_fibre_type/{donor_values,secondary_age_effects}.csv
Output: results/03_figure/Fig4_muscle.{pdf,png}
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/mnt/HDD_1/HDD2_users/hanfei/基因关联/muscle/results')
OUT = ROOT / '03_figure'
INK, MUTED, GREY = '#222222', '#6B6B6B', '#BDBDBD'
mpl.rcParams.update({
    'font.family': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 6.5, 'axes.labelsize': 6.5,
    'xtick.labelsize': 6, 'ytick.labelsize': 6, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'axes.edgecolor': INK, 'text.color': INK, 'axes.labelcolor': INK,
    'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
COL = {'Type I': '#E15759', 'Type II': '#4E79A7', 'Specialized MF': '#A0CBE8', 'MuSC': '#F28E2B', 'FAP': '#59A14F',
       'Tenocyte': '#8CD17D', 'Endo': '#B07AA1', 'Pericyte': '#D4A6C8', 'SMC': '#9D7660', 'Myeloid cell': '#B6992D',
       'Lymphocyte': '#499894', 'Mast cell': '#86BCB6', 'Schwann cell': '#BAB0AC', 'Adipocyte': '#EDC948', 'Erythrocyte': '#79706E'}
SHORT = {'Endo': 'Endothelial', 'Myeloid cell': 'Myeloid', 'Mast cell': 'Mast', 'Schwann cell': 'Schwann'}
# panel c rows: (endpoint in secondary_age_effects.csv, label, colour key in COL or None for genes)
ROWS = [('Type I fibre score (z)', 'Type I fibre', 'Type I'), ('Type II fibre score (z)', 'Type II fibre', 'Type II'),
        ('MuSC score (z)', 'MuSC', 'MuSC'), ('FAP score (z)', 'FAP', 'FAP'), ('Adipocyte score (z)', 'Adipocyte', 'Adipocyte'),
        ('Endothelial score (z)', 'Endothelial', 'Endo'), ('Macrophage score (z)', 'Macrophage', 'Myeloid cell'),
        ('Lymphocyte score (z)', 'Lymphocyte', 'Lymphocyte'),
        ('SLC2A1 (log2CPM)', 'GLUT1 (SLC2A1)', None), ('SLC2A4 (log2CPM)', 'GLUT4 (SLC2A4)', None),
        ('HK1 (log2CPM)', 'HK1', None), ('HK2 (log2CPM)', 'HK2', None)]
MYH = [('MYH7_share', 'MYH7 (I)', COL['Type I']), ('MYH2_share', 'MYH2 (IIa)', COL['Type II']),
       ('MYH1_share', 'MYH1 (IIx)', COL['Specialized MF'])]
W_MM, H_MM = 183, 62


def panel_a(ax):
    u = pd.read_csv(ROOT / '02_umap/umap_coords.csv').sample(frac=1, random_state=1)
    big = u.cell_type.map(u.cell_type.value_counts()) >= 5000
    ax.scatter(u.UMAP1[big], u.UMAP2[big], s=0.08, c=u.cell_type[big].map(COL), lw=0, rasterized=True)
    ax.scatter(u.UMAP1[~big], u.UMAP2[~big], s=1.5, c=u.cell_type[~big].map(COL), lw=0, rasterized=True)   # rare types on top
    for ct, g in u.groupby('cell_type'):
        if len(g) < 500: continue                                   # erythrocytes (n = 220) not labelled
        h, xe, ye = np.histogram2d(g.UMAP1, g.UMAP2, bins=40)        # label at the densest spot of the type
        i, j = np.unravel_index(h.argmax(), h.shape)
        ax.text((xe[i] + xe[i + 1]) / 2, (ye[j] + ye[j + 1]) / 2, SHORT.get(ct, ct), fontsize=5, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.7))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('UMAP 1'); ax.set_ylabel('UMAP 2')
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.set_title(f'Lai et al. 2024: {len(u):,} cells/nuclei, {u["sample"].nunique()} donors', fontsize=5.5, color=MUTED, loc='left')


def panel_b(ax, d):
    m = d.groupby('age_bin')[[k for k, _, _ in MYH]].mean()
    n = d.age_bin.value_counts().reindex(m.index)
    m = m.div(m.sum(1), axis=0) * 100
    x = np.arange(len(m)); bottom = np.zeros(len(m))
    for k, lab, c in MYH:
        ax.bar(x, m[k], bottom=bottom, color=c, width=0.75, lw=0, label=lab)
        bottom += m[k].values
    ax.set_xticks(x, [f'{b}\n{k}' for b, k in zip(m.index, n)], fontsize=4.8)
    ax.set_ylabel('Mean share of MYH reads (%)'); ax.set_ylim(0, 100); ax.set_xlim(-0.6, len(m) - 0.4)
    ax.set_xlabel('Age (years) / n donors')
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.legend(*[a[::-1] for a in ax.get_legend_handles_labels()], loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=False,
              fontsize=5.5, handlelength=0.9, handletextpad=0.3, labelspacing=0.25, borderaxespad=0)


def panel_c(ax, r):
    r = r.set_index('endpoint')
    ys, gap = [], 0
    for i, (ep, lab, ck) in enumerate(ROWS):
        if ck is None and gap == 0: gap = 0.6                       # small gap between cell types and genes
        ys.append(-(i + gap))
    for y, (ep, lab, ck) in zip(ys, ROWS):
        a = r.loc[ep]; c = COL[ck] if ck else MUTED
        ax.plot([a.ci_low, a.ci_high], [y, y], color=INK if ck else MUTED, lw=0.7)
        ax.plot(a.beta_per10y, y, 'o', ms=3.4, mfc=c, mec=INK, mew=0.5)
        ax.text(1.02, y, f'q = {a.q_BH:.2g}', transform=ax.get_yaxis_transform(), va='center', fontsize=5.2,
                color=INK if a.q_BH < 0.05 else MUTED)
    ax.axvline(0, color=GREY, lw=0.5, zorder=0)
    ax.set_yticks(ys, [lab for _, lab, _ in ROWS])
    ax.set_xlabel('Age effect per 10 y (95% CI, adjusted for sex)\nmarker score (z) or log2 CPM')
    for s in ('top', 'right'): ax.spines[s].set_visible(False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT / '01_fibre_type/donor_values.csv')
    r = pd.read_csv(ROOT / '01_fibre_type/secondary_age_effects.csv')
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    axa = fig.add_axes([4 / W_MM, 9 / H_MM, 52 / W_MM, 46 / H_MM])
    axb = fig.add_axes([70 / W_MM, 12 / H_MM, 36 / W_MM, 44 / H_MM])
    axc = fig.add_axes([146 / W_MM, 17 / H_MM, 24 / W_MM, 39 / H_MM])
    panel_a(axa); panel_b(axb, d); panel_c(axc, r)
    for lab, x in (('a', 1), ('b', 60), ('c', 120)):
        fig.text(x / W_MM, 1 - 2 / H_MM, lab, fontsize=8, fontweight='bold', va='top')
    for ext in ('pdf', 'png'): fig.savefig(OUT / f'Fig4_muscle.{ext}', dpi=450)
    print('saved', OUT / 'Fig4_muscle.png')


if __name__ == '__main__':
    main()
