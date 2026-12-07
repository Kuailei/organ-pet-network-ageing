#!/usr/bin/env python3
"""Figure 4 assembly, three rows (2026-11-26; the previous four-block layout is in archive/before_3rows_2026-11-26/).
Panel content is unchanged; each panel is drawn by its source function:
  row 1  a-b  organ_distribution_age/code/make_distribution_figure_v5.py, draw() (its organ-mean panel is drawn off the
              page and removed)
         c    基因关联/spleen/code/10_fig_spleen_main.py draw(), panel e (blood-pool SUV by age)
         d    dumbbell of the 15 organ mean-SUV slopes before and after dividing by the aorta blood pool
              (R10_blood_pool/results/test2_organ_slopes.csv, norm raw and aorta; 2026-11-27, replaces the v5 organ-mean panel)
  row 2  e-g  基因关联/muscle/code/11_figure.py panels (fig03.panel_a, panel_b, panel_c; old Figure 4d-f);
              the † note of g sits on the letter line
  row 3  h-j  10_fig_spleen_main.py draw(), panels a, c, d (old Figure 4g, i, j); the H-E colour-space panel (old 4h) is
              drawn off the page and removed
Within each row all axes share top and bottom (row 3: the two images share them with the box-plot axes).
Positions are in mm, x from the left, y from the top of the figure (converted for each source function).
Each block is drawn with the rcParams its own script sets, so the panels look as in the source figures.
Inputs are read only. Output: figure4_final/Figure4.{pdf,png}, figure4_final/source/*.csv (copies of the panel data)
"""
import os
from pathlib import Path
os.environ.setdefault('MPLBACKEND', 'Agg')
import importlib.util
import shutil
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
MUSCLE = Path('/mnt/HDD_1/HDD2_users/hanfei/基因关联/muscle')
SPLEEN = Path('/mnt/HDD_1/HDD2_users/hanfei/基因关联/spleen')
OUT = AGE / 'figure4_final'
SLOPES = AGE / 'R10_blood_pool/results/test2_organ_slopes.csv'

W = 183
# rows: top y and height (mm)
T1, B1 = 0, 51
T2, B2 = T1 + B1, 66                                                  # row 2 taller for the 19 rows of g (2026-12-04)
T3, B3 = T2 + B2, 50
H = T3 + B3
# axes top / height per row (mm from the figure top)
R1_TOP, R1_H = T1 + 9, 30.5
R2_TOP, R2_H = T2 + 6.5, 45
R3_TOP, R3_H = T3 + 8, 32
LETTER_DY = 2.5                                                       # letter top below the row top
# row 1 (axes x, width) and letter x
A, B, Cbp, Ddb = (10, 34), (57, 32), (104, 32), (157, 25)              # c blood pool, d dumbbell
L1 = dict(a=1, b=48, c=93, d=140)
OFF = -500                                                            # x (mm) of panels drawn off the page
# row 2
E, Fd, G = (7, 40), (67, 40), (139, 32)
L2 = dict(e=1, f=50, g=121)
CBAR = (109.5, 1.6, 12)                                               # colour bar of f: x, width, height (mm)
# row 3
IMG = 32
Hh, Ii = (4, IMG), (43, IMG)
J = [(89, 25), (122, 25), (156, 25)]
L3 = dict(h=1, i=40, j=80)


ARIAL_RC = {'font.family': ['Arial'], 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
            'mathtext.bf': 'Arial:bold', 'mathtext.sf': 'Arial', 'mathtext.fallback': None}

G_DROP = ['Specialized MF', 'Mast cell']                               # g: no marker with bulk purity >= 0.5 -> not shown
G_GENES = ['GLUT1 (SLC2A1)', 'GLUT4 (SLC2A4)', 'HK1', 'HK2']             # g: FDG-uptake genes (shown again 2026-12-04)
G_ECM = ['ECM (EMT hallmark)', 'Interstitial collagens']                 # g: matrix programmes (added 2026-12-04)
ECM_FILE = MUSCLE / 'results/12_inflam_fibrosis/age_effects.csv'       # same donors and model (y ~ age_decade + male)
G_LABEL = {'ECM (EMT hallmark)': 'ECM genes (EMT hallmark)', 'Interstitial collagens': 'Interstitial collagens'}


def g_rows(r):
    """Rows of panel g: 12 cell types + pathology fat % + 4 FDG-uptake genes + 2 matrix gene sets (types not measurable
    in bulk RNA left out); BH q recomputed over these 19 rows."""
    from statsmodels.stats.multitest import multipletests
    r = r[~r.endpoint.isin(G_DROP)].copy(); r['q_BH_source'] = r.pop('q_BH')
    e = pd.read_csv(ECM_FILE); e = e[e.endpoint.isin(G_ECM)]
    e = e[['endpoint', 'gene_set', 'n_genes', 'beta_sd_per10y', 'ci_low', 'ci_high', 'p']].assign(kind='gene set', n=803, low_purity=False)
    r = pd.concat([r, e], ignore_index=True)
    r['q_BH'] = multipletests(r.p, method='fdr_bh')[1]; return r


def panel_g(ax, r, m11):
    """m11.panel_c (cell types | histology | genes) plus a block of two matrix gene sets; same marks and colours."""
    r = r.set_index('endpoint'); order = [o for o in m11.ORDER if o not in G_DROP]
    rows = order + [m11.FAT] + G_GENES + G_ECM
    starts = (m11.FAT, G_GENES[0], G_ECM[0])
    y, k = [], 0.0
    for i, e in enumerate(rows):
        if e in starts: k += 0.7                                        # gaps between the four blocks
        y.append(-(i + k))
    for yi, e in zip(y, rows):
        a = r.loc[e]
        if e == m11.FAT: col, mk = m11.COL['Adipocyte'], 's'
        elif e in G_GENES: col, mk = m11.MUTED, 'o'
        elif e in G_ECM: col, mk = '#8C6D46', 'D'
        else: col, mk = m11.COL[e], 'o'
        ax.plot([a.ci_low, a.ci_high], [yi, yi], color=m11.MUTED if e in G_GENES else m11.INK, lw=0.7)
        ax.plot(a.beta_sd_per10y, yi, mk, ms=2.9 if mk == 'D' else 3.2, mfc=col, mec=m11.INK, mew=0.5)
        ax.text(1.02, yi, f'q = {a.q_BH:.1g}' if a.q_BH < 0.01 else f'q = {a.q_BH:.2f}', transform=ax.get_yaxis_transform(),
                va='center', fontsize=4.8, color=m11.INK if a.q_BH < 0.05 else m11.MUTED)
    for e in starts:
        i = rows.index(e); ax.axhline((y[i - 1] + y[i]) / 2, color=m11.GREY, lw=0.4, ls=':')
    ax.axvline(0, color=m11.GREY, lw=0.5, zorder=0)
    labs = [m11.SHORT.get(e, e) for e in order] + ['Fat % (histology)'] + G_GENES + [G_LABEL[e] for e in G_ECM]
    ax.set_yticks(y, labs, fontsize=5)
    ax.set_ylim(y[-1] - 0.7, y[0] + 0.7)
    ax.set_xlabel('Age effect, SD per 10 y\n(95% CI, adjusted for sex)')
    ax.tick_params(axis='y', length=1.5, pad=1)
    for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m


def rc_set_by(name, path):
    """Import a script and return (module, the rcParams it changed)."""
    mpl.rcdefaults(); base = dict(mpl.rcParams)
    m = load_module(name, path)
    rc = {k: v for k, v in mpl.rcParams.items() if base[k] != v and k != 'backend'}
    rc.update(ARIAL_RC)                                                 # all text, incl. mathtext, in Arial (2026-12-06)
    return m, rc


def redraw_white_pulp(ax, m10):
    """j, middle box plot (2026-11-27): white pulp fraction by age instead of large stroma (trabeculae and large vessels).
    Same data (06_models_stroma_rp/all/donor_values.csv, autolysis < 2, n = 202), same model and drawing as the other
    two box plots of j (m10.box_age: logit fraction ~ age_decade + male, OLS)."""
    import pandas as _pd
    d = _pd.read_csv(m10.C.RES / '06_models_stroma_rp' / 'all' / 'donor_values.csv')
    d['bin'] = d.age_bin.replace({'60-69': '60-79', '70-79': '60-79'})
    ax.cla()
    b, pv = m10.box_age(ax, d, 'wp_frac', 'L_wp_frac', 100, True, None)       # log axis as for stroma (one donor at 53%)
    ax.set_ylabel('White pulp (% of tissue)', fontsize=5.5)
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((0.0, 1.135), 0.045, 0.045, transform=ax.transAxes, fc=m10.COL['wp'], ec='none', clip_on=False))
    ax.text(0.07, 1.157, 'White pulp', transform=ax.transAxes, ha='left', va='center', fontsize=6)
    txt = f'logit β = {b:+.3f} per 10 y, $\\mathit{{P}}$ = {m10.fmt_p(pv)}'
    ax.text(0.0, 1.03, txt.replace('-0', '\u22120'), transform=ax.transAxes, ha='left', va='bottom', fontsize=5)
    ax.set_xlabel('Age (years)', fontsize=5.5)
    WP_STATS.update(beta=b, p=pv, n=int(d.L_wp_frac.notna().sum()))


WP_STATS = {}


def draw_dumbbell(fig, v5):
    """d: change per 10 y of the 15 organ mean SUVs (% of the cohort mean; OLS on age + sex + BMI, HC3) before (filled)
    and after (open) dividing each participant's organ SUV by the aorta blood-pool SUV. Same organ colours and order
    (raw slope, largest at the top) as the former organ-mean panel."""
    t = pd.read_csv(SLOPES)
    w = t.pivot_table(index='organ', columns='norm', values='pct').sort_values('raw')
    ax = fig.add_axes([Ddb[0] / W, 1 - (R1_TOP + R1_H) / H, Ddb[1] / W, R1_H / H])
    ax.axvline(0, color=v5.INK, lw=0.4, zorder=0)
    for i, (o, r) in enumerate(w.iterrows()):
        c = v5.COL[o] if o in v5.IS_FOCUS else ('#5A5A5A' if o in v5.COL else '#9A9A9A')
        ms = 2.8 if o in v5.IS_FOCUS else 2.2
        ax.plot([r.raw, r.aorta], [i, i], color=c, lw=0.7, zorder=1)
        ax.plot(r.raw, i, 'o', ms=ms, mfc=c, mec=c, mew=0.5, zorder=2)
        ax.plot(r.aorta, i, 'o', ms=ms, mfc='white', mec=c, mew=0.6, zorder=2)
    ax.set_yticks(range(len(w)), [v5.NAMES[o] for o in w.index], fontsize=5)
    for tl, o in zip(ax.get_yticklabels(), w.index):
        if o in v5.IS_FOCUS: tl.set_color(v5.COL[o]); tl.set_fontweight('bold')
        elif o in v5.COL: tl.set_color('#5A5A5A')
        else: tl.set_color('#8A8A8A')
    ax.set_ylim(-0.6, len(w) - 0.4); ax.tick_params(axis='y', length=0)
    ax.set_xlim(-8, 7); ax.set_xticks([-5, 0, 5])
    ax.set_xlabel('Mean SUV,\nchange per 10 y (%)')
    for sp in ('top', 'right', 'left'): ax.spines[sp].set_visible(False)
    fig.text(L1['d'] / W, 1 - (T1 + LETTER_DY) / H, 'd', fontsize=8, fontweight='bold', va='top')
    # key on the letter line, right of the letter
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls='', marker='o', ms=2.6, mfc='#5A5A5A', mec='#5A5A5A', label='SUV'),
         Line2D([], [], ls='', marker='o', ms=2.6, mfc='white', mec='#5A5A5A', mew=0.6, label='SUV ÷ aorta blood pool')]
    fig.legend(handles=h, loc='upper left', bbox_to_anchor=((L1['d'] + 4) / W, 1 - (T1 + LETTER_DY - 0.4) / H),
               frameon=False, fontsize=5, ncol=1, handletextpad=0.1, borderaxespad=0, labelspacing=0.25, borderpad=0)
    return w


def main():
    (OUT / 'source').mkdir(parents=True, exist_ok=True)
    v5, rc_top = rc_set_by('v5', AGE / 'organ_distribution_age/code/make_distribution_figure_v5.py')
    m11, rc_bot = rc_set_by('m11', MUSCLE / 'code/11_figure.py')
    m10, rc_spl = rc_set_by('m10', SPLEEN / 'code/10_fig_spleen_main.py'); rc_spl.update(m10.RC)
    mpl.rcdefaults()

    # row 1, a-c: v5 works in mm from the bottom of its block (block bottom = H - (T1 + B1))
    y0 = H - (T1 + B1)
    yb = (T1 + B1) - (R1_TOP + R1_H)                                  # axes bottom above the block bottom
    top = dict(a=(A[0], yb, A[1], R1_H), b=(B[0], yb, B[1], R1_H), c=(OFF, yb, 18, R1_H),
               letters=(L1['a'], L1['b'], OFF), b_labels_inside=True, a_ref_legend=True, footnote=False,
               titles=False, block_h=B1 - LETTER_DY + 2.5)
    with mpl.rc_context(rc_top):
        fig = plt.figure(figsize=(W / 25.4, H / 25.4))
        sf, sl, med = v5.draw(fig, W, H, y0=y0, layout=top)
        for ax in [a for a in fig.axes if a.get_position().x0 < 0]:   # v5 organ-mean panel (replaced by d)
            ax.remove()
        for ax in fig.axes:                                           # a: age rows as window ± 5 y (2026-11-30)
            for tx in ax.texts:
                s = tx.get_text()
                if s.startswith(('41 y\n', '68 y\n')):
                    tx.set_text(('41 ± 5 y' if s.startswith('41') else '68 ± 5 y') + s[4:])
        draw_dumbbell(fig, v5)

    # row 2, e-g: muscle panels on explicit axes
    with mpl.rc_context(rc_bot):
        mm = lambda x, yt, w, h: [x / W, 1 - (yt + h) / H, w / W, h / H]
        root = m11.ROOT
        mk = pd.read_csv(root / '09_markers/markers.csv'); dot = pd.read_csv(root / '09_markers/marker_dot.csv')
        r = pd.read_csv(root / '10_scores/age_effects.csv')
        ae, af, ag = (fig.add_axes(mm(x, R2_TOP, w, R2_H)) for x, w in (E, Fd, G))
        m11.fig03.panel_a(ae); sc = m11.panel_b(af, dot, mk)            # f: all 14 types
        panel_g(ag, g_rows(r), m11)                                    # g: 12 types + fat % + 4 genes + 2 matrix sets
        ae.set_title(ae.get_title(), fontsize=5, color=m11.MUTED, loc='left')
        for p in (0.25, 0.5, 1.0):
            af.scatter([], [], s=p * 13, c='white', edgecolors=m11.GREY, lw=0.3, label=f'{int(p * 100)}%')
        af.legend(title='Nuclei\ndetected', loc='upper left', bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=4.5,
                  title_fontsize=4.5, handletextpad=0.2, labelspacing=0.5, borderaxespad=0)
        cx, cw, ch = CBAR
        cax = fig.add_axes(mm(cx, R2_TOP + R2_H - 4 - ch, cw, ch))
        cb = fig.colorbar(sc, cax=cax); cb.ax.tick_params(labelsize=4.2, length=1, pad=1); cb.outline.set_linewidth(0.3)
        cb.set_label('Scaled\nmean', fontsize=4.5, labelpad=1)
        for lab, x in L2.items():
            fig.text(x / W, 1 - (T2 + LETTER_DY) / H, lab, fontsize=8, fontweight='bold', va='top')

    # row 3 h-j and row 1 d: spleen draw, y in mm from its `top` (= T3); old h (H-E colour space) drawn off-page, removed
    rel = lambda y: y - T3
    spl = dict(a=(Hh[0], rel(R3_TOP), IMG, IMG), b=(0, -1000, 10, 10), c=(Ii[0], rel(R3_TOP), IMG, IMG),
               d=[(x, rel(R3_TOP), w, R3_H) for x, w in J], e=(Cbp[0], rel(R1_TOP), Cbp[1], R1_H),
               letters=dict(a=(L3['h'], rel(T3 + LETTER_DY)), b=(0, -1000), c=(L3['i'], rel(T3 + LETTER_DY)),
                            d=(L3['j'], rel(T3 + LETTER_DY)), e=(L1['c'], rel(T1 + LETTER_DY))),
               names=dict(a='h', b='', c='i', d='j', e='c'))
    with mpl.rc_context(rc_spl):
        n0 = len(fig.axes)
        m10.draw(fig, W, H, top=T3, layout=spl)
        fig.axes[n0 + 1].remove()                                     # old h, H-E colour space
        ai = fig.axes[n0 + 1]                                         # compartment map: legend in 3 columns under the image
        leg = ai.get_legend()
        ai.legend(handles=leg.legend_handles, labels=[t.get_text() for t in leg.get_texts()], loc='upper center',
                  bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=5, frameon=False, handlelength=0.9, handletextpad=0.3,
                  columnspacing=0.7)
        redraw_white_pulp(fig.axes[n0 + 3], m10)                       # j middle: white pulp instead of large stroma
        ad = fig.axes[n0 + 5]                                         # c: title and n line start right after the letter
        for t in ad.texts:
            if t.get_position()[0] == 0.0:
                t.set_x((L1['c'] + 4.5 - Cbp[0]) / Cbp[1])
        ad.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6])         # as in the source figure (the locator is rc dependent)

    # source data, file names follow the new panel letters
    for f in (OUT / 'source').glob('fig4*.csv'):
        f.unlink()
    sf.to_csv(OUT / 'source/fig4b_shift_function.csv', index=False)
    t = pd.read_csv(SLOPES); t[t.norm.isin(['raw', 'aorta'])].to_csv(OUT / 'source/fig4d_organ_slopes_raw_and_per_aorta.csv', index=False)
    med.to_csv(OUT / 'source/fig4a_window_medians.csv', index=False)
    g_rows(pd.read_csv(MUSCLE / 'results/10_scores/age_effects.csv')).to_csv(OUT / 'source/fig4g_age_effects.csv', index=False)
    (OUT / 'source/not_shown_fdg_uptake_genes_age_effects.csv').unlink(missing_ok=True)     # genes are in g again
    for src, dst in (('09_markers/marker_dot.csv', 'fig4f_marker_dot.csv'), ('09_markers/markers.csv', 'fig4f_markers.csv')):
        shutil.copy(MUSCLE / 'results' / src, OUT / 'source' / dst)
    for src, dst in (('06_models_stroma_rp/all/donor_values.csv', 'fig4j_donor_values.csv'),
                     ('/mnt/HDD_1/HDD2_users/hanfei/age/R10_blood_pool/results/blood_pool_PETMRI.csv', 'fig4c_blood_pool_PETMRI.csv'),
                     ('/mnt/HDD_1/HDD2_users/hanfei/age/R10_blood_pool/results/test1_blood_pool_age.csv', 'fig4c_blood_pool_age.csv')):
        shutil.copy(SPLEEN / 'results' / src, OUT / 'source' / dst)
    with mpl.rc_context(rc_top):
        for ext, dpi in (('pdf', 600), ('png', 450)):
            fig.savefig(OUT / f'Figure4.{ext}', dpi=dpi)
    print('saved', OUT / 'Figure4.png', f'{W} x {H} mm', '| white pulp', WP_STATS)


if __name__ == '__main__':
    main()
