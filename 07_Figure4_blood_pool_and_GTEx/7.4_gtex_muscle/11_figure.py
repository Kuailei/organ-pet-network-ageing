#!/usr/bin/env python3
"""Figure 4 skeletal muscle panels (atlas markers; replaces the BayesPrism version 08_figure.py):
a  UMAP of the Lai et al. 2024 atlas (published coordinates/annotation)
b  dot plot of the two purest bulk-usable markers per cell type in the atlas (size = % nuclei detected, colour = scaled mean)
c  age effect of the GTEx v8 marker scores (SD per 10 y, sex-adjusted, 95 % CI, BH q) + pathologist fat % of the same samples
   + FDG-uptake genes SLC2A1, SLC2A4, HK1, HK2 (standardised log2 CPM); header = stromal marker read share per 10 y
   † = not measurable in bulk (no marker with bulk purity >= 0.5)
Inputs: results/02_umap, results/09_markers/{markers,marker_dot}.csv, results/10_scores/{age_effects,read_share}.csv
Output: results/11_figure/Fig4_muscle.{pdf,png}
"""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CODE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('fig03', CODE / '03_figure.py'); fig03 = importlib.util.module_from_spec(spec); spec.loader.exec_module(fig03)
ROOT, COL, SHORT, INK, MUTED, GREY = fig03.ROOT, fig03.COL, fig03.SHORT, fig03.INK, fig03.MUTED, fig03.GREY
OUT = ROOT / '11_figure'
ORDER = ['Type I', 'Type II', 'Specialized MF', 'MuSC', 'FAP', 'Tenocyte', 'Endo', 'Pericyte', 'SMC', 'Myeloid cell',
         'Lymphocyte', 'Mast cell', 'Schwann cell', 'Adipocyte']
FAT = 'Pathology fat %'
GENES = ['GLUT1 (SLC2A1)', 'GLUT4 (SLC2A4)', 'HK1', 'HK2']
NB = 2                                   # markers per type shown in b
W_MM, H_MM = 183, 86


def panel_b(ax, dot, mk):
    top = mk[mk['rank'] <= NB].set_index('cell_type').loc[ORDER].gene.tolist()
    src = mk.drop_duplicates('gene').set_index('gene').cell_type
    dot = dot[dot.gene.isin(top)]
    gx = {g: i for i, g in enumerate(top)}; ty = {t: i for i, t in enumerate(ORDER[::-1])}
    sc = ax.scatter(dot.gene.map(gx), dot.cell_type.map(ty), s=dot.pct.clip(0, 1) * 13, c=dot.scaled, cmap='Reds', vmin=-0.5, vmax=3,
                    lw=0.2, edgecolors=GREY)
    ax.set_xticks(range(len(top)), top, rotation=90, fontsize=4.3, fontstyle='italic')
    for lab in ax.get_xticklabels(): lab.set_color(COL[src[lab.get_text()]])
    ax.set_yticks(range(len(ORDER)), [SHORT.get(t, t) for t in ORDER[::-1]], fontsize=5)
    ax.set_xlim(-0.7, len(top) - 0.3); ax.set_ylim(-0.7, len(ORDER) - 0.3)
    for t, i in ty.items():                                       # diagonal guide: each type's own markers
        j = top.index(mk.query('cell_type == @t and rank == 1').gene.iloc[0])
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), NB, 1, fc=COL[t], alpha=0.12, lw=0, zorder=0))
    ax.tick_params(length=1.5, pad=1)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    return sc


def panel_c(ax, r):
    r = r.set_index('endpoint'); rows = ORDER + [FAT] + GENES
    y, k = [], 0.0
    for i, e in enumerate(rows):
        if e in (FAT, GENES[0]): k += 0.7                               # gaps: cell types | histology | genes
        y.append(-(i + k))
    for yi, e in zip(y, rows):
        a = r.loc[e]; flag = bool(a.low_purity)
        col = COL['Adipocyte'] if e == FAT else (MUTED if e in GENES else COL[e])
        ax.plot([a.ci_low, a.ci_high], [yi, yi], color=MUTED if (flag or e in GENES) else INK, lw=0.7)
        ax.plot(a.beta_sd_per10y, yi, 's' if e == FAT else 'o', ms=3.2, mfc=GREY if flag else col, mec=MUTED if flag else INK, mew=0.5)
        ax.text(1.02, yi, f'q = {a.q_BH:.1g}' if a.q_BH < 0.01 else f'q = {a.q_BH:.2f}', transform=ax.get_yaxis_transform(),
                va='center', fontsize=4.8, color=INK if (a.q_BH < 0.05 and not flag) else MUTED)
    for e in (FAT, GENES[0]):
        i = rows.index(e); ax.axhline((y[i - 1] + y[i]) / 2, color=GREY, lw=0.4, ls=':')
    ax.axvline(0, color=GREY, lw=0.5, zorder=0)
    labs = [SHORT.get(e, e) + (' †' if r.loc[e].low_purity else '') for e in ORDER] + ['Fat % (histology)'] + GENES
    ax.set_yticks(y, labs, fontsize=5)
    ax.set_ylim(y[-1] - 0.7, y[0] + 0.7)
    ax.set_xlabel('Age effect, SD per 10 y\n(95% CI, adjusted for sex)')
    ax.tick_params(axis='y', length=1.5, pad=1)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mk = pd.read_csv(ROOT / '09_markers/markers.csv'); dot = pd.read_csv(ROOT / '09_markers/marker_dot.csv')
    r = pd.read_csv(ROOT / '10_scores/age_effects.csv')
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    axa = fig.add_axes([6 / W_MM, 18 / H_MM, 42 / W_MM, 58 / H_MM])
    axb = fig.add_axes([66 / W_MM, 25 / H_MM, 54 / W_MM, 53 / H_MM])
    axc = fig.add_axes([144 / W_MM, 17 / H_MM, 25 / W_MM, 62 / H_MM])
    fig03.panel_a(axa); sc = panel_b(axb, dot, mk); panel_c(axc, r)
    axa.set_title(axa.get_title(), fontsize=5, color=MUTED, loc='left')
    # b legends: dot size and colour
    for p in (0.25, 0.5, 1.0):
        axb.scatter([], [], s=p * 13, c='white', edgecolors=GREY, lw=0.3, label=f'{int(p * 100)}%')
    axb.legend(title='Nuclei\ndetected', loc='upper left', bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=4.5, title_fontsize=4.5,
               handletextpad=0.2, labelspacing=0.5, borderaxespad=0)
    cax = fig.add_axes([121.5 / W_MM, 40 / H_MM, 1.6 / W_MM, 12 / H_MM])
    cb = fig.colorbar(sc, cax=cax); cb.ax.tick_params(labelsize=4.2, length=1, pad=1); cb.outline.set_linewidth(0.3)
    cb.set_label('Scaled\nmean', fontsize=4.5, labelpad=1)
    for lab, x in (('a', 1), ('b', 50), ('c', 126)):
        fig.text(x / W_MM, 1 - 2 / H_MM, lab, fontsize=8, fontweight='bold', va='top')
    fig.text(57 / W_MM, 1 - 2.6 / H_MM, 'Atlas markers for the GTEx scores (top 2 of up to 10 per type)', fontsize=5, color=MUTED, va='top')
    s = pd.read_csv(ROOT / '10_scores/read_share.csv').set_index('endpoint').loc['stroma_read_share_pct']
    fig.text(131 / W_MM, 1 - 2.6 / H_MM, f'Stromal read share {s.rel_change_per10y_pct:+.1f}% per 10 y '
             f'(95% CI {s.ci_low_pct:.1f}–{s.ci_high_pct:.1f})', fontsize=5, color=INK, va='top')
    fig.text(126 / W_MM, 1.0 / H_MM, '† not measurable in bulk RNA (no marker with bulk purity ≥ 0.5)', fontsize=4.6, color=MUTED)
    for ext in ('pdf', 'png'): fig.savefig(OUT / f'Fig4_muscle.{ext}', dpi=450)
    print('saved', OUT / 'Fig4_muscle.png')


if __name__ == '__main__':
    main()
