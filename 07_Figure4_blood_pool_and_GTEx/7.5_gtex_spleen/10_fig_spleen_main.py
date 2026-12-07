#!/usr/bin/env python3
"""Spleen H&E figure for the paper (Nature double column, style matched to muscle/results/11_figure/Fig4_muscle).

Usage: python -I 10_fig_spleen_main.py [DONOR]   (default GTEX-12WSJ)
a  H&E field (2.5 mm)       b pooled H-E feature space, shared 3-class mixture       c compartments + follicles
d  age: stroma fraction, large stroma (>= 0.05 mm2: trabeculae, large vessels), red pulp cellularity by age bin
   (autolysis < 2, n = 202; 70-79 pooled into 60-79); y ~ age_decade + male, fractions on the logit scale
e  PET/MRI blood-pool SUV (aorta, vena cava cores) against age (age/R10_blood_pool results, n = 862)
   HK partial correlations are still written to Fig_spleen_HE_e_partial_r.csv but no longer drawn
Outputs: spleen/results/07_figures/Fig_spleen_HE.{pdf,png}, Fig_spleen_HE_legend.md
draw(fig, ...) draws a-e into any figure (used by age/figure4_final/code/make_figure4.py with its own LAYOUT); RC holds
the rcParams of this figure.
"""
import sys
sys.path.insert(0, '/mnt/HDD_1/HDD2_users/hanfei/基因关联/spleen/code')
import importlib.util
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch, Rectangle
from skimage import segmentation

import common as C

_s = importlib.util.spec_from_file_location('f7', '/mnt/HDD_1/HDD2_users/hanfei/基因关联/spleen/code/07_fig_schematic.py')
f7 = importlib.util.module_from_spec(_s); _s.loader.exec_module(f7)
OUT = C.RES / '07_figures'
INK, MUTED, GREY = '#222222', '#6B6B6B', '#BDBDBD'
COL = dict(f7.COL)
W_MM, H_MM = 183, 118
BINS = ['20-29', '30-39', '40-49', '50-59', '60-79']
GENES = [('log2CPM_HK1', 'HK1'), ('log2CPM_HK2', 'HK2'), ('log2CPM_HK3', 'HK3'),
         ('log2CPM_SLC2A1', 'GLUT1 (SLC2A1)'), ('log2CPM_SLC2A3', 'GLUT3 (SLC2A3)')]


RC = {'font.family': ['Arial', 'Liberation Sans'], 'font.size': 6, 'axes.labelsize': 6,
      'axes.linewidth': 0.5, 'xtick.labelsize': 5.2, 'ytick.labelsize': 5.2,
      'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'axes.edgecolor': INK,
      'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'text.color': INK,
      'pdf.fonttype': 42, 'axes.labelpad': 2, 'mathtext.fontset': 'custom',
      'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.default': 'regular'}
# Panel boxes (x, y, w, h) in mm, x from the left, y from the top of the block; letters (x, y) in mm.
LAYOUT = dict(a=(4, 5, 48, 48), b=(68, 5, 46, 48), c=(128, 5, 48, 48),
              d=[(12 + i * 38, 72, 26, 36) for i in range(3)], e=(135, 72, 41, 36),
              letters=dict(a=(0, 2), b=(58, 2), c=(123, 2), d=(0, 62), e=(123, 62)),
              names=dict(a='a', b='b', c='c', d='d', e='e'))


def off(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def open_axes(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=1.5, pad=1)


def fmt_p(p):
    return f'{p:.2f}' if p >= 0.1 else (f'{p:.2g}' if p >= 0.001 else f'{p:.1e}'.replace('e-0', 'e-'))


def age_model(d, y):
    x = d[[y, 'age_decade', 'male']].dropna()
    m = smf.ols(f'{y} ~ age_decade + male', data=x).fit()
    lo, hi = m.conf_int().loc['age_decade']
    return m.params['age_decade'], lo, hi, m.pvalues['age_decade']


AGE_COL = [matplotlib.colormaps['YlGnBu'](v) for v in (0.18, 0.34, 0.50, 0.66, 0.82)]


def box_age(ax, d, col, yv, scale, logy, ylim=None):
    """Box plot per age bin (filled by age; no caps, no fliers; whiskers 5th-95th percentile) with donors on top, plus the
    sex-adjusted model fit (line, 95% CI band) drawn on the bin axis (bin k = age 25 + 10k)."""
    rng = np.random.default_rng(1)
    for k, b in enumerate(BINS):
        v = d.loc[d.bin == b, col].dropna().values * scale
        ax.boxplot([v], positions=[k], widths=0.6, showfliers=False, whis=(5, 95), patch_artist=True,
                   boxprops=dict(facecolor=AGE_COL[k], edgecolor=INK, lw=0.5), medianprops=dict(color=INK, lw=1.0),
                   whiskerprops=dict(color=INK, lw=0.5), capprops=dict(lw=0), zorder=1)
        xj = k + rng.uniform(-0.2, 0.2, v.size)
        if ylim is not None:
            low = v < ylim[0]
            ax.scatter(xj[low], np.full(low.sum(), ylim[0] + 0.012 * (ylim[1] - ylim[0])), s=5, marker='v',
                       c=INK, edgecolors='none', zorder=2)
            xj, v = xj[~low], v[~low]
        ax.scatter(xj, v, s=1.2, c=INK, alpha=0.45, edgecolors='none', zorder=2)
    x = d[[yv, 'age_decade', 'male']].dropna()
    m = smf.ols(f'{yv} ~ age_decade + male', data=x).fit()
    ages = np.linspace(25, 65, 41)
    fr = m.get_prediction(pd.DataFrame({'age_decade': ages / 10, 'male': x.male.mean()})).summary_frame()
    tf = (lambda z: scale / (1 + np.exp(-z))) if yv.startswith('L_') else (lambda z: z * scale)
    xs = (ages - 25) / 10
    ax.fill_between(xs, tf(fr.mean_ci_lower), tf(fr.mean_ci_upper), color='#E15759', alpha=0.22, lw=0, zorder=3)
    ax.plot(xs, tf(fr['mean']), color='#C0392B', lw=1.1, zorder=4)
    if logy:
        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xticks(range(len(BINS)), ['20s', '30s', '40s', '50s', '≥60'], fontsize=5)
    ax.set_xlim(-0.6, len(BINS) - 0.4)
    open_axes(ax)
    return m.params['age_decade'], m.pvalues['age_decade']


def draw(fig, fig_w=W_MM, fig_h=H_MM, top=0.0, layout=None, donor='GTEX-12WSJ'):
    """Draw panels a-e into fig (fig_w x fig_h mm). The block starts `top` mm below the figure top; panel boxes come
    from layout (default LAYOUT).
    Returns what the legend needs."""
    LY = LAYOUT if layout is None else layout

    def axes_mm(fig, x, y, w, h):
        return fig.add_axes([x / fig_w, 1 - (top + y + h) / fig_h, w / fig_w, h / fig_h])

    def letter(fig, k):
        x, y = LY['letters'][k]
        fig.text(x / fig_w, 1 - (top + y) / fig_h, LY['names'][k], fontsize=8, fontweight='bold', va='top', color=INK)

    params = json.loads((C.SEGMENT / 'gmm_all.json').read_text())
    m = f7.compartments(donor, params)
    (cy, cx), w = f7.pick_crop(m['lab'], m['tis'])
    sl = (slice(cy, cy + w), slice(cx, cx + w))
    px_mm = 1000 / C.UM

    # a
    ax = axes_mm(fig, *LY['a'])
    ax.imshow(m['rgb'][sl], interpolation='none'); off(ax)
    L = 0.5 * px_mm
    ax.plot([0.06 * w, 0.06 * w + L], [0.93 * w, 0.93 * w], color='white', lw=1.5, solid_capstyle='butt')
    ax.text(0.06 * w + L / 2, 0.905 * w, '500 µm', color='white', ha='center', va='bottom', fontsize=5.2)
    letter(fig, 'a')

    # b
    ax = axes_mm(fig, *LY['b'])
    rng = np.random.default_rng(0)
    pts = []
    for dn in params['donors']:
        s = np.load(C.EXTRACT / dn / 'sample.npz')
        mc = np.array(json.loads((C.EXTRACT / dn / 'stain.json').read_text())['maxc'])
        i = rng.choice(len(s['h']), 1500, replace=False)
        pts.append(np.c_[s['h'][i], s['e'][i]] * np.array(params['ref_maxc']) / mc)
    pts = np.vstack(pts)
    lim = np.percentile(pts, 99.5, axis=0) * 1.05
    hb = ax.hexbin(pts[:, 0], pts[:, 1], gridsize=55, bins='log', cmap='Greys', mincnt=1,
                   extent=(0, lim[0], 0, lim[1]), linewidths=0)
    hb.set_rasterized(True)
    p = params['norm']
    names = {p['wp_component']: ('White pulp', COL['wp']), p['fib_component']: ('Pale', COL['pale'])}
    for k in range(3):
        nm, c = names.get(k, ('Red pulp', COL['rp']))
        mu, cov = np.array(p['means'][k]), np.array(p['covariances'][k])
        val, vec = np.linalg.eigh(cov)
        ax.add_patch(Ellipse(mu, 4 * np.sqrt(val[-1]), 4 * np.sqrt(val[0]),
                             angle=np.degrees(np.arctan2(vec[1, -1], vec[0, -1])), fill=False, ec=c, lw=0.9))
        ax.text(mu[0], mu[1], nm, fontsize=5, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec=c, lw=0.5))
    ax.set_xlim(0, lim[0]); ax.set_ylim(0, lim[1])
    ax.set_xlabel('Haematoxylin (normalized)'); ax.set_ylabel('Eosin (normalized)')
    open_axes(ax)
    letter(fig, 'b')

    # c
    ax = axes_mm(fig, *LY['c'])
    cmap = ListedColormap([COL['bg'], COL['rp'], COL['stroma'], COL['lumen'], COL['wp']])
    ax.imshow(m['lab'][sl], cmap=cmap, vmin=0, vmax=4, interpolation='none')
    fb = segmentation.find_boundaries(m['foll'][sl], mode='inner')
    ax.imshow(np.ma.masked_where(~fb, fb), cmap=ListedColormap([INK]), interpolation='none')
    off(ax)
    ax.legend(handles=[Patch(fc=COL[k], ec='none', label=l) for k, l in
                       (('wp', 'White pulp'), ('rp', 'Red pulp'), ('stroma', 'Stroma'), ('lumen', 'Lumen'))] +
              [Line2D([], [], color=INK, lw=0.6, label='Follicle')],
              loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=5, fontsize=5, frameon=False,
              handlelength=0.9, handletextpad=0.3, columnspacing=0.7)
    letter(fig, 'c')

    # d: age
    d = pd.read_csv(C.RES / '06_models_stroma_rp' / 'all' / 'donor_values.csv')
    d['bin'] = d.age_bin.replace({'60-69': '60-79', '70-79': '60-79'})
    spec = [('stroma_frac', 'L_stroma_frac', 100, COL['stroma'], True, None, 'Stroma (% of tissue)', 'Stroma'),
            ('stroma_large_frac', 'L_stroma_large_frac', 100, COL['stroma'], True, None, 'Stroma (% of tissue)',
             'Trabeculae and large vessels'),
            ('rp_cellularity', 'rp_cellularity', 1, COL['rp'], False, (0.45, 0.95), 'Cellularity (normalized H)',
             'Red pulp cellularity')]
    ctag = {'stroma_frac': COL['stroma'], 'stroma_large_frac': COL['stroma'], 'rp_cellularity': COL['rp']}
    for i, (col, yv, sc, c, logy, yl, ylab, title) in enumerate(spec):
        ax = axes_mm(fig, *LY['d'][i])
        b, pv = box_age(ax, d, col, yv, sc, logy, yl)
        ax.set_ylabel(ylab, fontsize=5.5)
        ax.add_patch(Rectangle((0.0, 1.135), 0.045, 0.045, transform=ax.transAxes, fc=ctag[col], ec='none',
                               clip_on=False))
        ax.text(0.07, 1.157, title, transform=ax.transAxes, ha='left', va='center', fontsize=6)
        txt = f'{"logit " if yv.startswith("L_") else ""}β = {b:+.3f} per 10 y, $\\mathit{{P}}$ = {fmt_p(pv)}'
        ax.text(0.0, 1.03, txt.replace('-0', '\u22120'), transform=ax.transAxes, ha='left', va='bottom',
                fontsize=5)
        if i == 1:
            ax.set_xlabel('Age (years)', fontsize=5.5)
    letter(fig, 'd')

    # e: PET/MRI blood-pool SUV vs age, aorta and vena cava (age/R10_blood_pool, n = 862, same subjects as Figure 4)
    from pathlib import Path
    r10 = Path('/mnt/HDD_1/HDD2_users/hanfei/age/R10_blood_pool/results')
    t1 = pd.read_csv(r10 / 'test1_blood_pool_age.csv').set_index('measure')
    bpd = pd.read_csv(r10 / 'blood_pool_PETMRI.csv').merge(
        pd.read_csv('/mnt/HDD_1/HDD2_users/hanfei/age/age_pet_connectomes/age_effect_results_gam/age_effects_gam_4e059e9499d4/'
                    'analysis_subjects.csv')[['PID', 'age', 'gender', 'BMI']], on='PID')
    bpd['male'] = (bpd.gender == 'M').astype(int)
    assert len(bpd) == 862, len(bpd)
    x, y, w, h = LY['e']
    lx = LY['letters']['e'][0]
    if w < 30:                                   # a narrow forest-plot slot (e.g. Figure 4 k): widen leftwards
        x_new = lx + 12; w = x + w - x_new; x = x_new
    ax = axes_mm(fig, x, y, w, h)
    grid = pd.DataFrame(dict(ad=np.linspace(2.0, 8.5, 60), male=bpd.male.mean(), BMI=bpd.BMI.mean()))
    bins = np.arange(20, 90, 10)
    handles, bp_stats = [], {}
    for col, lab, c, dx in (('aorta_median', 'Aorta', '#C0392B', -0.8), ('vena_cava_median', 'Vena cava', '#2166AC', 0.8)):
        ax.scatter(bpd.age + dx, bpd[col], s=0.8, color=c, alpha=0.28, lw=0, zorder=1, rasterized=True)
        f = smf.ols('yy ~ ad + male + BMI', data=bpd.assign(yy=bpd[col], ad=bpd.age / 10)).fit(cov_type='HC3')
        pr = f.get_prediction(grid).summary_frame()
        ax.fill_between(grid.ad * 10, pr.mean_ci_lower, pr.mean_ci_upper, color=c, alpha=0.2, lw=0, zorder=2)
        ax.plot(grid.ad * 10, pr['mean'], color=c, lw=1.0, zorder=3)
        med = [bpd[col][(bpd.age >= b) & (bpd.age < b + 10)].median() for b in bins]
        ax.plot(bins + 5 + dx, med, 'o', ms=2.6, mfc=c, mec='white', mew=0.4, zorder=4)
        r_ = t1.loc[f'{lab} core median']
        bp_stats[lab] = r_
        handles.append(Line2D([], [], color=c, marker='o', ms=2.6, mfc=c, mec='white', mew=0.4, lw=1.0,
                              label=f'{lab} {r_.pct:+.1f}% per 10 y, $\\mathit{{P}}$ = {fmt_p(r_.p)}'))
    ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.0, 0.0), frameon=False, fontsize=4.6,
              handlelength=1.4, handletextpad=0.4, borderaxespad=0.2, labelspacing=0.3)
    ax.set_ylim(0.2, 1.65); ax.set_xlim(17, 90)
    ax.set_xticks([20, 40, 60, 80])
    ax.set_xlabel('Age (years)', fontsize=5.5)
    ax.set_ylabel('Blood-pool SUV', fontsize=5.5)
    open_axes(ax)
    ax.text(0.0, 1.157, 'Blood pool, PET/MRI', transform=ax.transAxes, ha='left', va='center', fontsize=6)
    ax.text(0.0, 1.03, f'$\\mathit{{n}}$ = {len(bpd)}; spleen \u00f7 aorta {t1.loc["spleen / aorta_median"].pct:+.1f}% per 10 y, '
            f'$\\mathit{{P}}$ = {fmt_p(t1.loc["spleen / aorta_median"].p)}', transform=ax.transAxes, ha='left',
            va='bottom', fontsize=5)
    letter(fig, 'e')
    return dict(n_d=len(d), n_slides=len(params['donors']), bp=bp_stats, sp=t1.loc['spleen / aorta_median'])


def partial_r():
    """HK / GLUT partial correlations with the compartments (csv only, no longer drawn)."""
    # all 241 slides (no autolysis exclusion; user decision 2026-11-23), Pearson partial correlation adjusted for age and
    # sex; fractions on the logit scale of their primary analyses (white pulp: step 4, clip 0.01; stroma: step 6, clip
    # 0.001). Rank-based and other Pearson variants go to the csv as a sensitivity table.
    meta = pd.read_csv(C.META).rename(columns={'donor_id': 'donor'})
    s5 = pd.read_csv(C.RES / '05_stroma_rp' / 'slide_metrics_all.csv')
    if 'error' in s5:
        s5 = s5[s5.error.isna()]
    rna = pd.read_csv(C.RES / '03_rna' / 'donor_rna_scores.csv')
    de = meta.merge(s5[['donor', 'wp_frac', 'stroma_frac', 'rp_cellularity']], on='donor').merge(rna, on='donor')
    de['male'] = (de.sex == 1).astype(int)
    de['age_decade'] = de.age / 10
    comps = [('rp_cellularity', 'Red pulp cellularity', COL['rp']), ('wp_frac', 'White pulp', COL['wp']),
             ('stroma_frac', 'Stroma', COL['stroma'])]
    main_eps = {'wp_frac': 0.01, 'stroma_frac': 0.001}

    def _pr(z):
        m = smf.ols('yv ~ xv + age_decade + male', data=z).fit()
        t = m.tvalues['xv']
        return np.sign(t) * np.sqrt(t ** 2 / (t ** 2 + m.df_resid)), m.pvalues['xv']

    def _logit(p, eps):
        p = np.clip(p, eps, 1 - eps)
        return np.log(p / (1 - p))

    grow = []
    for mc_, _, _ in comps:
        for gc, _ in GENES:
            z = de[[mc_, gc, 'age_decade', 'male']].dropna().rename(columns={mc_: 'yv', gc: 'xv'})
            zm = z.assign(yv=_logit(z.yv, main_eps[mc_])) if mc_ in main_eps else z
            rr, rp_ = _pr(zm)
            row = dict(measure=mc_, gene=gc, partial_r=rr, p_partial=rp_, n=len(z))
            row['rank_r'], row['rank_p'] = _pr(z.assign(yv=z.yv.rank(), xv=z.xv.rank()))
            row['pearson_raw_r'], row['pearson_raw_p'] = _pr(z)
            if mc_ != 'rp_cellularity':
                for eps in (0.001, 0.01):
                    row[f'pearson_logit{eps}_r'], row[f'pearson_logit{eps}_p'] = _pr(z.assign(yv=_logit(z.yv, eps)))
            grow.append(row)
    g = pd.DataFrame(grow)
    g.to_csv(OUT / 'Fig_spleen_HE_e_partial_r.csv', index=False)
    print(g.round(4).to_string())


def main():
    donor = sys.argv[1] if len(sys.argv) > 1 else 'GTEX-12WSJ'
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
        info = draw(fig, donor=donor)
        partial_r()
        for ext in ('pdf', 'png'):
            fig.savefig(OUT / f'Fig_spleen_HE.{ext}', dpi=450)
    bpa, bpv, sp = info['bp']['Aorta'], info['bp']['Vena cava'], info['sp']
    (OUT / 'Fig_spleen_HE_legend.md').write_text(f"""**Fig. Z | Splenic compartments on GTEx H&E slides, their change with age, and the age-related rise of blood-pool FDG.**
**a**, H&E field (2.5 × 2.5 mm) of donor {donor} (autolysis score 0), 4 µm per pixel. Scale bar, 500 µm.
**b**, Haematoxylin and eosin concentrations (Macenko separation, per-slide intensity normalization, 25-µm local mean)
of pixels pooled from {info['n_slides']} slides (grey, log density) with the 2-s.d. contours of one three-class Gaussian
mixture shared by all slides; the class with the highest haematoxylin-minus-eosin mean is white pulp.
**c**, Compartments of the field in **a**: outside white pulp, stroma (low haematoxylin, eosin-positive) and lumen
(unstained) by fixed thresholds, the remainder red pulp; follicles separated by a distance-transform watershed.
**d**, Stroma fraction, large stroma (objects ≥ 0.05 mm²: trabeculae and large vessels) and red pulp cellularity by
donor age (slides with autolysis score ≥ 2 excluded, n = {info['n_d']}; the two donors aged 70–79 pooled with 60–69).
Dots, donors; boxes, median and interquartile range; whiskers, 5th–95th percentiles; triangle, one donor below the
axis range. Coloured line and band, fit and 95% confidence band of linear regression on age (per 10 years) adjusted for
sex, with fractions modelled on the logit scale and back-transformed; β and P refer to the age term. Box fill encodes age bin. **e**, Blood-pool SUV against age in PET/MRI (n = 862; same participants as Fig. 4a–c): median SUV of aorta (red) and
vena cava (blue) voxels ≥ 6 mm from the vessel surface. Dots, participants; circles, decade medians; lines and bands, linear
regression on age adjusted for sex and BMI (evaluated at their cohort means) with 95% confidence bands (HC3). Aorta
{bpa.pct:+.1f}% per 10 years (95% CI {bpa.lo:.1f}–{bpa.hi:.1f}), vena cava {bpv.pct:+.1f}% ({bpv.lo:.1f}–{bpv.hi:.1f}), in % of the cohort
mean; spleen SUV divided by the aorta blood pool, {sp.pct:+.1f}% per 10 years (P = {sp.p:.2f}). GTEx donors and PET
participants are different individuals.
""")
    print(OUT / 'Fig_spleen_HE.pdf')


if __name__ == '__main__':
    main()
