#!/usr/bin/env python3
"""Methods schematic for the spleen H&E pipeline, drawn from one real slide (not a cartoon).

Usage: python -I 07_fig_schematic.py [DONOR]   (default GTEX-12WSJ: autolysis 0, WP and stroma fractions near the median)
Row 1, image -> compartments (one 2.5 mm field): a H&E, b haematoxylin, c eosin, d pooled H-E feature space with the
  shared 3-class mixture, e compartment map with follicles.
Row 2, compartments -> PET scale -> validation: f whole-slide compartments with the 2 mm window grid, g composite
  uptake map (step 5 assumptions), h pseudo-PET (FWHM 4 mm) with the 2 mm voxel grid, i voxel histogram,
  j validation: WP fraction vs same-donor B-cell RNA score.
Same computations as steps 2 and 5 (gmm_all.json, same thresholds).
Outputs: spleen/results/07_figures/fig_segmentation_schematic.{png,pdf}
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
from scipy import ndimage as ndi
from skimage import morphology, segmentation
from skimage.feature import peak_local_max

import common as C


def load_module(name, fn):
    s = importlib.util.spec_from_file_location(name, f'/mnt/HDD_1/HDD2_users/hanfei/基因关联/spleen/code/{fn}')
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


seg = load_module('seg', '02_segment.py')
s5 = load_module('s5', '05_stroma_redpulp.py')

OUT = C.RES / '07_figures'
COL = dict(wp='#2a78d6', rp='#e87ba4', stroma='#008300', lumen='#d9d9d6', pale='#8a8985', bg='#ffffff')
INK, MUTED = '#262624', '#73726c'
CROP_MM = 2.5


def compartments(donor, params):
    """Same steps as 05_stroma_redpulp.run, returning the maps."""
    rgb, tis, info = C.load_extract(donor)
    io_, he = np.array(info['io'], np.float32), np.array(info['he'], np.float32)
    scale = (np.array(params['ref_maxc']) / np.array(info['maxc'])).astype(np.float32)
    od = C.optical_density(rgb, io_)
    odsum = od.sum(2)
    h, e = C.concentrations(od, he)
    h *= scale[0]; e *= scale[1]
    hc, ec = C.smooth_within(h, tis, C.SMOOTH_UM / C.UM), C.smooth_within(e, tis, C.SMOOTH_UM / C.UM)
    hf, ef = C.smooth_within(h, tis, s5.FINE_UM / C.UM), C.smooth_within(e, tis, s5.FINE_UM / C.UM)
    odf = C.smooth_within(odsum, tis, s5.FINE_UM / C.UM)
    g, wc, _ = seg.gmm_from(params['norm'])
    wp = seg.clean(seg.classify(g, hc, ec, tis) == wc, tis)
    out_wp = tis & ~wp
    ref_h, ref_e = float(np.median(hf[out_wp])), float(np.median(ef[out_wp]))
    st = out_wp & (hf < 0.35 * ref_h) & (ef > 0.35 * ref_e)
    st = morphology.binary_opening(st, morphology.disk(2))
    st = morphology.remove_small_objects(st, int(0.002 / (C.UM / 1000) ** 2))
    lumen = out_wp & ~st & (odf < 0.25)
    rp = out_wp & ~st & ~lumen
    # follicles (as seg.follicles, keeping the label image)
    dist = ndi.distance_transform_edt(wp)
    pk = peak_local_max(dist, min_distance=round(160 / C.UM), threshold_abs=40 / C.UM, labels=ndi.label(wp)[0],
                        exclude_border=False)
    mk = np.zeros(wp.shape, np.int32); mk[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    foll = segmentation.watershed(-dist, mk, mask=wp)
    lab = np.zeros(tis.shape, np.uint8)            # 0 background, 1 RP, 2 stroma, 3 lumen, 4 WP
    lab[rp], lab[st], lab[lumen], lab[wp] = 1, 2, 3, 4
    upt = 1.25 * wp + np.where(rp, hc / float(np.median(hc[rp])), 0) + 0.3 * (st | lumen)
    return dict(rgb=rgb, tis=tis, h=h, e=e, lab=lab, foll=foll, upt=upt)


def pick_crop(lab, tis):
    w = round(CROP_MM * 1000 / C.UM)
    best, score = None, np.inf
    for y in range(0, tis.shape[0] - w, w // 4):
        for x in range(0, tis.shape[1] - w, w // 4):
            t = tis[y:y + w, x:x + w].mean()
            if t < 0.97:
                continue
            f = (lab[y:y + w, x:x + w] == 4).mean()
            stv = (lab[y:y + w, x:x + w] == 2).mean()
            s = abs(f - 0.22) + abs(stv - 0.05)
            if s < score:
                best, score = (y, x), s
    return best, w


def pseudo_pet(upt, tis):
    b = round(seg.BLOCK_MM * 1000 / C.UM)
    num, den = s5.blocks(np.where(tis, upt, 0), b) / b ** 2, s5.blocks(tis, b) / b ** 2
    sig = seg.PET_FWHM_MM / 2.3548 / seg.BLOCK_MM
    gn, gd = ndi.gaussian_filter(num, sig), ndi.gaussian_filter(den, sig)
    f = np.where(gd > 1e-3, gn / np.maximum(gd, 1e-3), np.nan)
    step = round(seg.PET_VOXEL_MM / seg.BLOCK_MM)
    best = (None, np.array([]))
    for oy in range(0, step, step // 2):
        for ox in range(0, step, step // 2):
            yy, xx = np.mgrid[oy:f.shape[0]:step, ox:f.shape[1]:step]
            ok = (gd[yy, xx] >= 0.5) & (den[yy, xx] >= 0.5) & np.isfinite(f[yy, xx])
            if ok.sum() > best[1].size:
                best = ((yy[ok], xx[ok]), f[yy, xx][ok])
    raw = np.where(den > 0.5, num / np.maximum(den, 1e-3), np.nan)
    return raw, np.where(den > 0.05, f, np.nan), best[0], best[1]


def scalebar(ax, px_per_mm, mm, label, color=INK):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    L = mm * px_per_mm
    xs = x0 + 0.05 * (x1 - x0); ys = y0 + 0.06 * (y1 - y0) if y0 > y1 else y1 - 0.06 * (y1 - y0)
    ax.plot([xs, xs + L], [ys, ys], color=color, lw=2.5, solid_capstyle='butt')
    ax.text(xs + L / 2, ys - 0.03 * abs(y1 - y0), label, color=INK, ha='center', va='bottom', fontsize=8,
            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))


def panel(ax, letter, title):
    ax.set_title(title, loc='left', fontsize=9.5, color=INK, pad=4)
    ax.text(-0.02, 1.07, letter, transform=ax.transAxes, fontsize=12, fontweight='bold', color=INK, ha='right')


def clean_ax(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    donor = sys.argv[1] if len(sys.argv) > 1 else 'GTEX-12WSJ'
    OUT.mkdir(parents=True, exist_ok=True)
    params = json.loads((C.SEGMENT / 'gmm_all.json').read_text())
    m = compartments(donor, params)
    (cy, cx), w = pick_crop(m['lab'], m['tis'])
    sl = (slice(cy, cy + w), slice(cx, cx + w))
    cmap = ListedColormap([COL['bg'], COL['rp'], COL['stroma'], COL['lumen'], COL['wp']])

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': MUTED,
                         'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED})
    fig = plt.figure(figsize=(17, 7.6))
    gs = fig.add_gridspec(2, 5, hspace=0.38, wspace=0.18, left=0.03, right=0.99, top=0.9, bottom=0.07)
    fig.text(0.03, 0.965, 'Image → compartments  (one 2.5 mm field; shared classifier, no per-slide thresholds)',
             fontsize=11, color=INK, fontweight='bold')
    fig.text(0.03, 0.475, 'Compartments → PET scale → validation', fontsize=11, color=INK, fontweight='bold')
    px_mm = 1000 / C.UM

    ax = fig.add_subplot(gs[0, 0]); ax.imshow(m['rgb'][sl]); clean_ax(ax)
    panel(ax, 'a', 'H&E (4 µm/px)'); scalebar(ax, px_mm, 0.5, '0.5 mm')
    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(np.where(m['tis'][sl], m['h'][sl], np.nan), cmap='Blues', vmin=0, vmax=np.nanpercentile(m['h'][sl], 99))
    clean_ax(ax); panel(ax, 'b', 'Haematoxylin (nuclei)')
    ax = fig.add_subplot(gs[0, 2])
    ax.imshow(np.where(m['tis'][sl], m['e'][sl], np.nan), cmap='RdPu', vmin=0, vmax=np.nanpercentile(m['e'][sl], 99))
    clean_ax(ax); panel(ax, 'c', 'Eosin (cytoplasm, collagen, RBC)')

    # d: pooled feature space
    ax = fig.add_subplot(gs[0, 3])
    rng = np.random.default_rng(0)
    pts = []
    for d in params['donors']:
        s = np.load(C.EXTRACT / d / 'sample.npz')
        mc = np.array(json.loads((C.EXTRACT / d / 'stain.json').read_text())['maxc'])
        i = rng.choice(len(s['h']), 1500, replace=False)
        pts.append(np.c_[s['h'][i], s['e'][i]] * np.array(params['ref_maxc']) / mc)
    pts = np.vstack(pts)
    lim = np.percentile(pts, 99.5, axis=0) * 1.05
    ax.hexbin(pts[:, 0], pts[:, 1], gridsize=70, bins='log', cmap='Greys', mincnt=1, extent=(0, lim[0], 0, lim[1]),
              linewidths=0)
    p = params['norm']
    names = {p['wp_component']: ('White pulp', COL['wp']), p['fib_component']: ('Non-WP: pale', COL['pale'])}
    for k in range(3):
        nm, c = names.get(k, ('Non-WP: red pulp', COL['rp']))
        mu, cov = np.array(p['means'][k]), np.array(p['covariances'][k])
        val, vec = np.linalg.eigh(cov)
        ang = np.degrees(np.arctan2(vec[1, -1], vec[0, -1]))
        ax.add_patch(Ellipse(mu, 2 * 2 * np.sqrt(val[-1]), 2 * 2 * np.sqrt(val[0]), angle=ang, fill=False, ec=c, lw=2))
        ax.text(mu[0], mu[1], nm, color=INK, fontsize=8, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=c, lw=1))
    ax.set_xlim(0, lim[0]); ax.set_ylim(0, lim[1])
    ax.set_xlabel('Haematoxylin (25 µm mean, normalised)'); ax.set_ylabel('Eosin')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    panel(ax, 'd', f'3-class mixture, {len(params["donors"])} slides pooled')
    ax.text(0.98, 0.98, 'non-WP re-split by\nfixed H/E/OD thresholds', transform=ax.transAxes, ha='right', va='top',
            fontsize=7.5, color=MUTED)

    ax = fig.add_subplot(gs[0, 4])
    ax.imshow(m['lab'][sl], cmap=cmap, vmin=0, vmax=4, interpolation='nearest')
    fb = segmentation.find_boundaries(m['foll'][sl], mode='inner')
    ax.imshow(np.ma.masked_where(~fb, fb), cmap=ListedColormap([INK]), interpolation='nearest')
    clean_ax(ax); panel(ax, 'e', 'Compartments + follicles (watershed)')
    ax.legend(handles=[Patch(fc=COL[k], ec='none', label=l) for k, l in
                       (('wp', 'White pulp'), ('rp', 'Red pulp'), ('stroma', 'Stroma (few nuclei, eosin+)'),
                        ('lumen', 'Lumen (unstained)'))] + [Line2D([], [], color=INK, lw=1, label='Follicle border')],
              loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=7.5, frameon=False, handlelength=1.2,
              columnspacing=1.0)

    # row 2
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(m['lab'], cmap=cmap, vmin=0, vmax=4, interpolation='nearest')
    w2 = round(2 * px_mm)
    for y in range(0, m['lab'].shape[0], w2):
        ax.axhline(y, color=MUTED, lw=0.4)
    for x in range(0, m['lab'].shape[1], w2):
        ax.axvline(x, color=MUTED, lw=0.4)
    ax.add_patch(Rectangle((cx, cy), w, w, fill=False, ec=INK, lw=1.5))
    clean_ax(ax); panel(ax, 'f', 'Whole slide, 2 mm windows')
    scalebar(ax, px_mm, 2, '2 mm')
    raw, pet, (vy, vx), vals = pseudo_pet(m['upt'], m['tis'])
    vmin, vmax = np.nanpercentile(raw, 1), np.nanpercentile(raw, 99)
    ax = fig.add_subplot(gs[1, 1])
    ax.imshow(raw, cmap='magma', vmin=vmin, vmax=vmax, interpolation='nearest'); clean_ax(ax)
    panel(ax, 'g', 'Assumed uptake (100 µm blocks)')
    ax.text(0.5, 0.02, 'WP 1.25 · RP ∝ cellularity · stroma/lumen 0.3', transform=ax.transAxes, ha='center',
            va='bottom', fontsize=7.5, color=MUTED)
    ax = fig.add_subplot(gs[1, 2])
    pv = np.nanpercentile(pet, [1, 99])
    ax.imshow(pet, cmap='magma', vmin=pv[0], vmax=pv[1], interpolation='bilinear')
    ax.scatter(vx, vy, s=9, c='white', edgecolors=INK, linewidths=0.6)
    ax.set_xlim(-0.5, raw.shape[1] - 0.5); ax.set_ylim(raw.shape[0] - 0.5, -0.5)
    clean_ax(ax); panel(ax, 'h', f'Pseudo-PET: FWHM 4 mm, 2 mm voxels (n = {vals.size})')
    scalebar(ax, 10, 2, '2 mm')
    ax = fig.add_subplot(gs[1, 3])
    ax.hist(vals, bins=12, color=COL['wp'], ec='white', lw=2)
    from scipy import stats
    ax.text(0.97, 0.95, f'CV {vals.std(ddof=1) / vals.mean():.3f}\nskew {stats.skew(vals):.2f}\nkurt {stats.kurtosis(vals):.2f}',
            transform=ax.transAxes, ha='right', va='top', fontsize=8, color=INK)
    ax.set_xlabel('Pseudo-PET voxel value'); ax.set_ylabel('Voxels')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    panel(ax, 'i', 'Per-slide shape statistics → age model')

    ax = fig.add_subplot(gs[1, 4])
    dv = pd.read_csv(C.RES / '06_models_stroma_rp' / 'all' / 'donor_values.csv')
    z = dv[['L_wp_frac', 'score_B_cell', 'age_decade', 'male']].dropna()
    mm = smf.ols('L_wp_frac ~ score_B_cell + age_decade + male', z).fit()
    t = mm.tvalues['score_B_cell']; pr = np.sign(t) * np.sqrt(t ** 2 / (t ** 2 + mm.df_resid))
    ax.scatter(z.score_B_cell, z.L_wp_frac, s=12, c=COL['wp'], alpha=0.75, edgecolors='white', linewidths=0.4)
    b = np.polyfit(z.score_B_cell, z.L_wp_frac, 1); xx = np.linspace(z.score_B_cell.min(), z.score_B_cell.max(), 50)
    ax.plot(xx, np.polyval(b, xx), color=INK, lw=1.5)
    ax.text(0.03, 0.95, f'partial r = {pr:.2f} (age, sex)\nP = {mm.pvalues["score_B_cell"]:.1g}, n = {len(z)}',
            transform=ax.transAxes, va='top', fontsize=8, color=INK)
    ax.set_xlabel('B-cell RNA score (same donor, bulk)'); ax.set_ylabel('White pulp fraction (logit)')
    ax.grid(color='#e6e5e0', lw=0.5); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    panel(ax, 'j', 'Validation (after segmentation)')

    fig.text(0.99, 0.01, f'Example: {donor}, autolysis 0', ha='right', fontsize=7, color=MUTED)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'fig_segmentation_schematic.{ext}', dpi=220)
    print(OUT / 'fig_segmentation_schematic.png', 'crop', cy, cx, 'voxels', vals.size)


if __name__ == '__main__':
    main()
