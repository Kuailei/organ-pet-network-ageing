#!/usr/bin/env python3
"""Age-related change of the voxel SUV distribution in skeletal muscle, pancreas and spleen (PET/MRI analysis sample).

Data   : age_pet_connectomes/individual_connectome_results/all_1cd32a1d4672/subjects/<PID>/compressed_K4000.npz
         (K = 4,000 weighted representative points per organ; weights = voxel counts) - read only.
Sample : age_effects_gam_4e059e9499d4/analysis_subjects.csv (870) minus the 7 E7 scans
         (sensitivity_extreme_scans/exclusion_lists/E7.csv, read only) = n = 863, the Figure 3 PET/MRI sample.
Row 1  : pooled SUV density per age band (each participant equal mass; weighted histogram, bin 0.005 SUV, Gaussian
         smoothing SD 0.02 SUV); ticks on top = band mean of the participants' medians.
Row 2  : shift function - for each percentile P5 ... P95 of the participant's own distribution, OLS slope on age
         (per 10 y) adjusted for sex, 95 % CI. All percentiles > 0 = right shift; slope rising with the percentile =
         widening (upper part moves more than the lower part).
Text   : median slope and width (P90 - P10) slope per 10 y with p.
Output : organ_distribution_age/{Fig_organ_distribution_age.pdf,png, source_quantiles.csv, shift_function.csv, band_density.csv}
"""
import os
from pathlib import Path
os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.ndimage import gaussian_filter1d
import matplotlib as mpl
import matplotlib.pyplot as plt

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
SRC = AGE / 'age_pet_connectomes/individual_connectome_results/all_1cd32a1d4672'
SUBJ = AGE / 'age_pet_connectomes/age_effect_results_gam/age_effects_gam_4e059e9499d4/analysis_subjects.csv'
E7 = AGE / 'sensitivity_extreme_scans/exclusion_lists/E7.csv'
OUT = AGE / 'organ_distribution_age'
ORGANS = [('skeletal_muscle', 'Skeletal muscle'), ('pancreas', 'Pancreas'), ('spleen', 'Spleen')]
BANDS = [(20, 45, '20–44'), (45, 55, '45–54'), (55, 65, '55–64'), (65, 100, '≥65')]
BAND_COL = ['#FDD49E', '#FC8D59', '#D7301F', '#7F0000']
Q = np.arange(5, 96, 5)
DX, SMOOTH = 0.005, 0.02
INK, MUTED, GREY = '#222222', '#6B6B6B', '#BDBDBD'
mpl.rcParams.update({
    'font.family': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 6.0, 'axes.labelsize': 6.0, 'xtick.labelsize': 5.5,
    'ytick.labelsize': 5.5, 'legend.fontsize': 5.5, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5, 'axes.edgecolor': INK,
    'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})


def wquant(x, w, q):
    o = np.argsort(x); x, w = x[o], w[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(q / 100, c, x)


def load():
    s = pd.read_csv(SUBJ).query('included == True')
    s = s[~s.PID.isin(pd.read_csv(E7).PID)].copy()
    assert len(s) == 863, len(s)
    s['male'] = (s.gender == 'M').astype(int)
    s['band'] = pd.cut(s.age, [b[0] for b in BANDS] + [BANDS[-1][1]], right=False, labels=[b[2] for b in BANDS])
    pts, rows = {o: {} for o, _ in ORGANS}, []
    for r in s.itertuples():
        with np.load(SRC / 'subjects' / r.PID / 'compressed_K4000.npz') as z:
            for o, _ in ORGANS:
                x, w = z[o + '__suv'].astype(float), z[o + '__weight'].astype(float)
                pts[o][r.PID] = (x, w / w.sum())
                qs = wquant(x, w, Q)
                rows.append(dict(PID=r.PID, organ=o, age=r.age, male=r.male, band=r.band, mean=np.sum(x * w) / w.sum(),
                                 **{f'P{q}': v for q, v in zip(Q, qs)}))
    return s, pts, pd.DataFrame(rows)


def slope(d, y):
    f = smf.ols('y ~ ad + male', data=d.assign(y=d[y], ad=d.age / 10)).fit()
    lo, hi = f.conf_int().loc['ad']
    return f.params['ad'], lo, hi, f.pvalues['ad']


def fmt_p(p): return 'p < 0.001' if p < 0.001 else f'p = {p:.2f}' if p >= 0.01 else f'p = {p:.3f}'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s, pts, qd = load()
    qd.to_csv(OUT / 'source_quantiles.csv', index=False)
    print('n =', len(s), '| band n:', s.band.value_counts().reindex([b[2] for b in BANDS]).to_dict())
    W, H = 183, 106
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    shift_rows, dens_rows = [], []
    for k, (o, lab) in enumerate(ORGANS):
        d = qd.query('organ == @o')
        lo_x, hi_x = np.percentile(d.P5, 1), np.percentile(d.P95, 99)
        hi_x = np.ceil(hi_x * 1.08 * 4) / 4
        grid = np.arange(0, hi_x + DX, DX)
        x0 = (12 + k * 58) / W
        ax = fig.add_axes([x0, 1 - 45 / H, 44 / W, 35 / H])
        meds = []
        for (b0, b1, bl), col in zip(BANDS, BAND_COL):
            ids = s.PID[s.band == bl]
            h = np.zeros(len(grid))
            for pid in ids:
                x, w = pts[o][pid]
                h += np.histogram(x, bins=np.append(grid - DX / 2, grid[-1] + DX / 2), weights=w)[0]
            h = gaussian_filter1d(h / len(ids) / DX, SMOOTH / DX)
            ax.plot(grid, h, color=col, lw=1.0, label=f'{bl} y (n = {len(ids)})')
            dens_rows += [dict(organ=o, band=bl, suv=g, density=v) for g, v in zip(grid[::4], h[::4])]
            meds.append((d.query('band == @bl').P50.mean(), col))
        top = ax.get_ylim()[1]
        for m, col in meds: ax.plot([m, m], [top * 0.97, top * 1.04], color=col, lw=1.0, clip_on=False)
        ax.set_ylim(0, top * 1.04); ax.set_xlim(0, hi_x); ax.set_yticks([])
        ax.set_xlabel('SUV'); ax.set_ylabel('Density' if k == 0 else '')
        ax.set_title(lab, fontsize=6.5, fontweight='bold', loc='left', pad=6)
        for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
        if k == 2: ax.legend(frameon=False, loc='upper right', handlelength=1.2, borderaxespad=0, title='Age', title_fontsize=5.5)

        # shift function
        sf = pd.DataFrame([dict(organ=o, percentile=q, **dict(zip(['slope', 'ci_low', 'ci_high', 'p'], slope(d, f'P{q}')))) for q in Q])
        shift_rows.append(sf)
        d2 = d.assign(width=d.P90 - d.P10)
        bm, wm = slope(d, 'P50'), slope(d2, 'width'); mm = slope(d, 'mean')
        bx = fig.add_axes([x0, 1 - 98 / H, 44 / W, 31 / H])
        bx.fill_between(sf.percentile, sf.ci_low, sf.ci_high, color=BAND_COL[2], alpha=0.18, lw=0)
        bx.plot(sf.percentile, sf.slope, color=BAND_COL[3], lw=1.0, marker='o', ms=1.8)
        bx.axhline(0, color=GREY, lw=0.5, zorder=0)
        bx.set_xlim(0, 100); bx.set_xticks([10, 25, 50, 75, 90])
        bx.set_xlabel('Percentile of the participant’s SUV distribution')
        bx.set_ylabel('Age effect, SUV per 10 y\n(95% CI, adjusted for sex)' if k == 0 else '')
        ylo, yhi = min(sf.ci_low.min(), 0), max(sf.ci_high.max(), 0); pad = (yhi - ylo) * 0.1
        bx.set_ylim(ylo - pad, yhi + pad * 3.2)
        bx.text(0.03, 0.97, f'Median {bm[0]:+.3f}/10 y, {fmt_p(bm[3])}\nWidth P90–P10 {wm[0]:+.3f}/10 y, {fmt_p(wm[3])}',
                transform=bx.transAxes, va='top', fontsize=5.2)
        for sp in ('top', 'right'): bx.spines[sp].set_visible(False)
        print(f'{lab:16s} mean {mm[0]:+.4f} (p {mm[3]:.2g}) | median {bm[0]:+.4f} (p {bm[3]:.2g}) | width {wm[0]:+.4f} (p {wm[3]:.2g}) '
              f'| P10 {sf.slope.iloc[1]:+.4f} P90 {sf.slope.iloc[-2]:+.4f}')
    for lab, (x, y) in zip('ab', ((2, 3), (2, 57))):
        fig.text(x / W, 1 - y / H, lab, fontsize=8, fontweight='bold', va='top')
    fig.text(7 / W, 1 - 3 / H, 'Pooled SUV distribution by age band (each participant equal weight; ticks = mean of participants’ medians)',
             fontsize=6, va='top')
    fig.text(7 / W, 1 - 57 / H, 'Shift function: age effect on each percentile of the participant’s own distribution '
             f'(PET/MRI, n = {len(s)})', fontsize=6, va='top')
    pd.concat(shift_rows).to_csv(OUT / 'shift_function.csv', index=False)
    pd.DataFrame(dens_rows).to_csv(OUT / 'band_density.csv', index=False)
    for ext, dpi in (('pdf', 600), ('png', 450)): fig.savefig(OUT / f'Fig_organ_distribution_age.{ext}', dpi=dpi)
    print('saved', OUT / 'Fig_organ_distribution_age.png')


if __name__ == '__main__':
    main()
