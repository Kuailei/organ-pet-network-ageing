#!/usr/bin/env python3
"""Age-related change of the voxel SUV distribution - version 5 (Figure 4, part 1 draft).
Same data as versions 1-4 (K4000 points), PET/MRI n = 862 (870 - 7 E7 scans - 1 extreme outlier, see v3/v4).
Focus organs (colour): skeletal muscle and spleen, the organs that move. Reference organs (grey): pancreas and vertebrae,
the organs of the four largest Figure 1 edges whose fat replacement is shown in Figure 3. Colours:
rust = muscle, violet = spleen (chosen to stay distinct from the red/blue Type I/II fibres of the muscle panels).

a  The four organs on ONE shared SUV axis, in two age windows matching the Figure 1/3 contrast (41 +/- 5 y and
   68 +/- 5 y). Pooled density (each participant equal weight; bin 0.005 SUV, Gaussian SD 0.02 SUV); ticks = window mean
   of the participants' own P50; arrows = change of that median from 41 to 68 y (focus organs only).
b  Shift function: change per 10 y of each participant's own P5 ... P95, in % of the cohort mean of that percentile.
   OLS on continuous age adjusted for sex and BMI, HC3 95% CI (faint bands for the grey reference organs). The same
   analysis after dividing by the participant's liver mean SUV is written to v5_shift_function.csv (liver_norm_*) but
   not drawn.
c  Mean organ SUV, change per 10 y (% of cohort mean), all 15 organs, same model; grey band = interquartile range of the
   15 organ slopes.
Output: organ_distribution_age/Fig_organ_distribution_age_v5.{pdf,png}, v5_shift_function.csv, v5_organ_slopes.csv,
        v5_window_medians.csv
"""
import os
from pathlib import Path
os.environ.setdefault('MPLBACKEND', 'Agg')
import importlib.util
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('v1', HERE / 'make_distribution_figure.py'); v1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v1)
OUT, SRC, SUBJ, E7, DX, SMOOTH, INK, MUTED, GREY = v1.OUT, v1.SRC, v1.SUBJ, v1.E7, v1.DX, v1.SMOOTH, v1.INK, v1.MUTED, v1.GREY
EXCLUDE = ['SCAN_08']          # 24 y; spleen SUV mean 11.4 (robust z 54), pancreas 2.05
FOCUS = [('skeletal_muscle', 'Skeletal muscle', '#8C2D04'), ('spleen', 'Spleen', '#54278F')]
# panel geometry in mm inside the 64-mm block: axes (x, y, w, h), panel-letter x, reference labels in b inside the axes
LAYOUT = dict(a=(10, 12, 66, 44), b=(92, 12, 42, 44), c=(162, 12, 19, 44), letters=(2, 84, 139), b_labels_inside=False,
              a_ref_legend=False)
REF = [('pancreas', 'Pancreas', '#737373'), ('vertebrae', 'Vertebrae', '#AFAFAF')]
ALL4 = FOCUS + REF
COL = {o: c for o, _, c in ALL4}
IS_FOCUS = {o for o, _, _ in FOCUS}
WINDOWS = [(36, 46, '41 y'), (63, 73, '68 y')]       # 41 +/- 5 and 68 +/- 5 (inclusive)
Q = np.arange(5, 96, 5)
XMAX = 2.0
NAMES = {'adrenal_glands': 'Adrenal glands', 'brain': 'Brain', 'heart': 'Heart', 'intestine': 'Intestine', 'kidney': 'Kidney',
         'liver': 'Liver', 'lung': 'Lung', 'pancreas': 'Pancreas', 'skeletal_muscle': 'Skeletal muscle', 'spleen': 'Spleen',
         'stomach': 'Stomach', 'subcutaneous_fat': 'Subcutaneous fat', 'thyroid_gland': 'Thyroid', 'torso_fat': 'Torso fat',
         'vertebrae': 'Vertebrae'}
DASH = (0, (2.5, 1.2))


def load():
    s = pd.read_csv(SUBJ).query('included == True')
    s = s[~s.PID.isin(pd.read_csv(E7).PID) & ~s.PID.isin(EXCLUDE)].copy()
    assert len(s) == 862, len(s)
    s['male'] = (s.gender == 'M').astype(int)
    pts, qrows, mrows = {o: {} for o in COL}, [], []
    for r in s.itertuples():
        with np.load(SRC / 'subjects' / r.PID / 'compressed_K4000.npz') as z:
            m = {'PID': r.PID}
            for o in NAMES:
                x, w = z[o + '__suv'].astype(float), z[o + '__weight'].astype(float); w = w / w.sum()
                m[o] = np.sum(x * w)
                if o in COL:
                    pts[o][r.PID] = (x, w)
                    qrows.append(dict(PID=r.PID, organ=o, **{f'P{q}': v for q, v in zip(Q, v1.wquant(x, w, Q))}))
            mrows.append(m)
    base = s[['PID', 'age', 'male', 'BMI']]
    return s, pts, pd.DataFrame(qrows).merge(base, on='PID'), pd.DataFrame(mrows).merge(base, on='PID')


def fit(d, y):
    f = smf.ols('y ~ ad + male + BMI', data=d.assign(y=y, ad=d.age / 10)).fit(cov_type='HC3')
    lo, hi = f.conf_int().loc['ad']
    return f.params['ad'], lo, hi, f.pvalues['ad']


def draw(fig, W, H, y0=0.0, layout=None):
    """Draw panels a-c into fig (W x H mm) with the block (layout block_h, default 64 mm high) starting y0 mm above the
    figure bottom."""
    L = {**LAYOUT, **(layout or {})}
    R = lambda k: [L[k][0] / W, (y0 + L[k][1]) / H, L[k][2] / W, L[k][3] / H]
    s, pts, qd, md = load()
    liver = md.set_index('PID').liver

    # ---------------- a: shared axis, two age windows ----------------
    grid = np.arange(0, XMAX + DX, DX); edges = np.append(grid - DX / 2, grid[-1] + DX / 2)
    ax = fig.add_axes(R('a'))
    step, med_rows, dens = 1.0, [], {}
    for i, (lo_a, hi_a, lab) in enumerate(WINDOWS):
        ids = s.PID[(s.age >= lo_a) & (s.age <= hi_a)].tolist()
        for o, name, c in ALL4:
            h = np.zeros(len(grid))
            for pid in ids:
                x, w = pts[o][pid]; h += np.histogram(x, bins=edges, weights=w)[0]
            dens[(o, i)] = gaussian_filter1d(h / len(ids) / DX, SMOOTH / DX)
            p50 = qd[(qd.organ == o) & qd.PID.isin(ids)].P50.mean()
            med_rows.append(dict(window=lab, n=len(ids), organ=o, mean_P50=p50))
    top = max(v.max() for v in dens.values())
    med = pd.DataFrame(med_rows)
    for i, (lo_a, hi_a, lab) in enumerate(WINDOWS):
        b = (len(WINDOWS) - 1 - i) * step
        for o, name, c in REF + FOCUS:                       # references drawn first, underneath
            y = b + 0.92 * dens[(o, i)] / top
            ls = DASH if i == 0 else '-'
            if o in IS_FOCUS:
                ax.fill_between(grid, b, y, color=c, alpha=0.10 if i == 0 else 0.20, lw=0)
                ax.plot(grid, y, color=c, lw=0.95, ls=ls)
                xm = med.query('window == @lab and organ == @o').mean_P50.iloc[0]
                ax.plot([xm, xm], [b, b + 0.92 * np.interp(xm, grid, dens[(o, i)]) / top], color=c, lw=0.7)
            else:
                ax.plot(grid, y, color=c, lw=0.7, ls=ls)
        ax.plot([0, XMAX], [b, b], color=INK, lw=0.4)
        n_ = med.query('window == @lab').n.iloc[0]
        ax.text(-0.04, b + 0.08, f'{lab}\n(n = {n_})', ha='right', va='bottom', fontsize=5.2)
    for o, name, c in FOCUS:                                 # median arrows from 41 y to 68 y
        x0_ = med.query('window == "41 y" and organ == @o').mean_P50.iloc[0]
        x1_ = med.query('window == "68 y" and organ == @o').mean_P50.iloc[0]
        ax.annotate('', xy=(x1_, 0.03), xytext=(x0_, step - 0.03),
                    arrowprops=dict(arrowstyle='-|>', color=c, lw=0.7, mutation_scale=5, shrinkA=0, shrinkB=0))
    # direct labels on the 41 y row
    lab_pos = {'skeletal_muscle': ('peak', 0.00, 'center', 0.04), 'spleen': (1.38, 0, 'left', None),
               'pancreas': ('peak', -0.05, 'right', 0.03), 'vertebrae': (0.30, 0, 'right', None)}
    for o, name, c in (FOCUS if L['a_ref_legend'] else ALL4):
        xp, dx_, ha_, dy_ = lab_pos[o]
        d0 = dens[(o, 0)]
        if xp == 'peak':
            xp = grid[np.argmax(d0)] + dx_; yp = step + 0.92 * d0.max() / top + dy_
        else:
            yp = step + 0.92 * np.interp(xp, grid, d0) / top + 0.04
        ax.text(xp, yp, name, color=c if o in IS_FOCUS else '#5A5A5A', fontsize=5.5 if o in IS_FOCUS else 5,
                fontweight='bold' if o in IS_FOCUS else 'normal', ha=ha_, va='bottom')
    if L['a_ref_legend']:                                   # narrow panel: reference organs in a small legend
        ax.legend([plt.Line2D([], [], color=c, lw=0.8) for _, _, c in REF], [n for _, n, _ in REF], loc='upper right',
                  bbox_to_anchor=(1.0, 1.02), frameon=False, fontsize=5, handlelength=1.6, labelcolor='#5A5A5A')
    ax.set_xlim(0, XMAX); ax.set_ylim(-0.03, step + 1.12)
    ax.set_yticks([]); ax.set_xlabel('SUV')
    for sp in ('top', 'right', 'left'): ax.spines[sp].set_visible(False)

    # ---------------- b: shift function ----------------
    bx = fig.add_axes(R('b'))
    sf_rows = []
    for o, name, c in REF + FOCUS:
        d = qd[qd.organ == o].copy()
        r_raw, r_liv = [], []
        for q in Q:
            p = f'P{q}'
            b_, lo, hi, pv = fit(d, d[p]); m = d[p].mean()
            yl = d[p] / d.PID.map(liver).values
            bl, lol, hil, pvl = fit(d, yl); ml = yl.mean()
            r_raw.append((100 * b_ / m, 100 * lo / m, 100 * hi / m)); r_liv.append(100 * bl / ml)
            sf_rows.append(dict(organ=o, role='focus' if o in IS_FOCUS else 'reference', percentile=q, pct_per10y=100 * b_ / m,
                                ci_low=100 * lo / m, ci_high=100 * hi / m, p=pv, liver_norm_pct_per10y=100 * bl / ml,
                                liver_norm_ci_low=100 * lol / ml, liver_norm_ci_high=100 * hil / ml, liver_norm_p=pvl))
        r_raw = np.array(r_raw)
        if o in IS_FOCUS:
            bx.fill_between(Q, r_raw[:, 1], r_raw[:, 2], color=c, alpha=0.16, lw=0, zorder=2)
            bx.plot(Q, r_raw[:, 0], color=c, lw=1.1, zorder=4)
        else:                                                # reference organs: faint band, thin line, underneath
            bx.fill_between(Q, r_raw[:, 1], r_raw[:, 2], color=c, alpha=0.10, lw=0, zorder=1)
            bx.plot(Q, r_raw[:, 0], color=c, lw=0.7, zorder=3)
            if L['b_labels_inside']:
                bx.text(93, r_raw[-1, 0] + (0.35 if o == 'pancreas' else -0.35), name, color='#5A5A5A', fontsize=4.8,
                        va='bottom' if o == 'pancreas' else 'top', ha='right')
            else:
                bx.text(96, r_raw[-1, 0], name, color='#5A5A5A', fontsize=4.8, va='center', ha='left')
    bx.axhline(0, color=INK, lw=0.4, zorder=3)
    bx.set_xlim(5, 95); bx.set_xticks([5, 25, 50, 75, 95], ['P5', 'P25', 'P50', 'P75', 'P95'])
    bx.set_xlabel('Percentile of the participant’s own voxels')
    bx.set_ylabel('SUV change per 10 y (%)')
    for sp in ('top', 'right'): bx.spines[sp].set_visible(False)

    # ---------------- c: all 15 organs, mean SUV ----------------
    cx = fig.add_axes(R('c'))
    sl = []
    for o in NAMES:
        b_, lo, hi, pv = fit(md, md[o]); m = md[o].mean()
        sl.append(dict(organ=o, mean_suv=m, pct_per10y=100 * b_ / m, ci_low=100 * lo / m, ci_high=100 * hi / m, p=pv))
    sl = pd.DataFrame(sl).sort_values('pct_per10y').reset_index(drop=True)
    q1, q3 = np.percentile(sl.pct_per10y, [25, 75])
    cx.axvspan(q1, q3, color=GREY, alpha=0.30, lw=0)
    cx.axvline(0, color=INK, lw=0.4)
    for i, r in sl.iterrows():
        c = COL[r.organ] if r.organ in IS_FOCUS else ('#5A5A5A' if r.organ in COL else '#9A9A9A')
        cx.plot([r.ci_low, r.ci_high], [i, i], color=c, lw=0.7)
        cx.plot(r.pct_per10y, i, 'o', color=c, ms=2.8 if r.organ in IS_FOCUS else 2.0)
    cx.set_yticks(range(len(sl)), [NAMES[o] for o in sl.organ], fontsize=5)
    for t, o in zip(cx.get_yticklabels(), sl.organ):
        if o in IS_FOCUS: t.set_color(COL[o]); t.set_fontweight('bold')
        elif o in COL: t.set_color('#5A5A5A')
        else: t.set_color('#8A8A8A')
    cx.set_ylim(-0.6, len(sl) - 0.4); cx.tick_params(axis='y', length=0)
    cx.set_xlabel('Mean SUV,\nchange per 10 y (%)')
    for sp in ('top', 'right', 'left'): cx.spines[sp].set_visible(False)

    xa, xb, xc = L['letters']
    for x_, t_, lab_ in [(xa, 'a', 'Organs on one SUV axis, 41 vs 68 y'), (xb, 'b', 'Which part of the distribution moves'),
                         (xc, 'c', 'All organs, mean SUV')]:
        fig.text(x_ / W, (y0 + L.get('block_h', 64) - 2.5) / H, t_, fontsize=8, fontweight='bold', va='top')
        if L.get('titles', True):
            fig.text((x_ + 5) / W, (y0 + L.get('block_h', 64) - 3) / H, lab_, fontsize=6, va='top')
    if L.get('footnote', True):
        fig.text(2 / W, (y0 + 1.2) / H, f'PET/MRI, n = {len(s)} (one outlier excluded: 24 y, spleen SUV 11.4). Grey: reference organs '
                 '(fat replacement, Fig. 3). b, c: OLS adjusted for sex and BMI, HC3 95% CI, % of cohort mean; band in c: IQR of '
                 'the 15 organ slopes.', fontsize=4.3, color=MUTED)

    return pd.DataFrame(sf_rows), sl, med


def main():
    W, H = 183, 64
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    sf, sl, med = draw(fig, W, H)
    sf.to_csv(OUT / 'v5_shift_function.csv', index=False)
    sl.to_csv(OUT / 'v5_organ_slopes.csv', index=False)
    med.to_csv(OUT / 'v5_window_medians.csv', index=False)
    print(med.round(3).to_string(index=False))
    for ext, dpi in (('pdf', 600), ('png', 450)): fig.savefig(OUT / f'Fig_organ_distribution_age_v5.{ext}', dpi=dpi)
    print('saved', OUT / 'Fig_organ_distribution_age_v5.png')


if __name__ == '__main__':
    main()
