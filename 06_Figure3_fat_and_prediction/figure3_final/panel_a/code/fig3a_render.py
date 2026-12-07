"""Figure 3 a, step 2: rendering, panel assembly, candidate pages, deliverable tables and report.
Reads ../private/ (prepared arrays, code->PID table) but writes NO identity into any deliverable.
Usage: python fig3a_render.py [--skip CODE=reason ...]   (skips only for the reasons allowed in section 2.4)"""
import sys
import json
import argparse
import warnings
from pathlib import Path
sys.dont_write_bytecode = True
warnings.filterwarnings('ignore')
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import matplotlib as mpl                # noqa: E402
mpl.use('Agg')
import logging                          # noqa: E402
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
import matplotlib.pyplot as plt         # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages   # noqa: E402
from skimage.measure import find_contours             # noqa: E402

OUT = Path('/mnt/HDD_1/HDD2_users/hanfei/age/figure3_final/panel_a')
PRIV = OUT / 'private'
PANC, MUSC, INK, MUTED = '#B87814', '#4D4D4D', '#222222', '#6B6B6B'
EDGE = ('pancreas', 'skeletal_muscle')
VMIN, VMAX = 0.0, 5.0
PT = 25.4 / 72      # mm per point
mpl.rcParams.update({
    'font.family': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 6.0, 'axes.labelsize': 6.0, 'xtick.labelsize': 5.5,
    'ytick.labelsize': 5.5, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.0,
    'ytick.major.size': 2.0, 'xtick.major.pad': 1.2, 'ytick.major.pad': 1.2, 'axes.edgecolor': INK, 'text.color': INK,
    'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
CMAP = mpl.colormaps['gray_r'].copy(); CMAP.set_bad('white')


def axmm(fig, x, y, w, h, **kw):
    """Axes placed on a millimetre grid; (x, y) = top-left corner in mm from the top-left of the figure."""
    W, H = fig.get_size_inches() * 25.4
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)


# ------------------------------------------------------------------------------------------------ data
def load():
    A = np.load(PRIV / 'prepared_arrays.npz')
    T = pd.read_csv(PRIV / 'code_to_PID_and_checks.csv')
    st = json.load(open(PRIV / 'selection_state.json'))
    P = {}
    for c in T.code:
        P[c] = dict(cor={k: A[f'{c}__cor__{k}'] for k in ['suv', 'body', *EDGE]}, axl={k: A[f'{c}__axl__{k}'] for k in ['suv', 'body', *EDGE]},
                    dist={n: (A[f'{c}__dist__{n}__x'], A[f'{c}__dist__{n}__w']) for n in EDGE})
    return T, P, st


def wq(x, w, q):
    o = np.argsort(x); x, w = x[o], w[o]; c = np.cumsum(w) / w.sum()
    return float(x[min(np.searchsorted(c, q), len(x) - 1)])


def wkde(x, w, grid):
    w = w / w.sum()
    m = float(w @ x); sd = float(np.sqrt(w @ (x - m) ** 2)); iqr = wq(x, w, .75) - wq(x, w, .25)
    neff = 1 / float((w ** 2).sum())
    h = 0.9 * min(sd, iqr / 1.34 if iqr > 0 else sd) * neff ** (-0.2)
    d = np.zeros_like(grid)
    for k0 in range(0, len(x), 2000):
        xs, ws = x[k0:k0 + 2000], w[k0:k0 + 2000]
        d += (ws[:, None] * np.exp(-0.5 * ((grid[None, :] - xs[:, None]) / h) ** 2)).sum(0)
    return d / (h * np.sqrt(2 * np.pi)), h


def contours(frac):
    return [c for c in find_contours(np.nan_to_num(frac), 0.5) if len(c) >= 4]


# ------------------------------------------------------------------------------------------------ drawing
def draw_image(ax, D, scale=None, bar=True, lw=(0.8, 0.6), bar_pos='bl', vmax=None):
    """D: dict(suv, pancreas, skeletal_muscle) on a 1 mm grid. Draws inverted grey + outlines + 10 cm scale bar."""
    img = D['suv']
    ax.imshow(img, cmap=CMAP, vmin=VMIN, vmax=VMAX if vmax is None else vmax, interpolation='bilinear', origin='upper', extent=(0, img.shape[1], img.shape[0], 0))
    for n, col, ls, w in [('skeletal_muscle', MUSC, (0, (2.2, 1.4)), lw[1]), ('pancreas', PANC, '-', lw[0])]:
        for c in contours(D[n]):
            ax.plot(c[:, 1], c[:, 0], color=col, lw=w, ls=ls, solid_capstyle='round')
    if scale is not None:
        ax.set_xlim(scale[0]); ax.set_ylim(scale[1])
    if bar:
        x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
        bx = (x0 + 0.06 * (x1 - x0)) if bar_pos == 'bl' else (x1 - 0.06 * (x1 - x0) - 100); by = min(y0 - 0.03 * (y0 - y1), img.shape[0] + 75)
        ax.plot([bx, bx + 100], [by, by], color=INK, lw=1.0, solid_capstyle='butt')
        ax.text(bx + 50, by - 0.012 * (y0 - y1), '10 cm', ha='center', va='bottom', fontsize=5.5, color=INK)
    ax.set_axis_off()


def fit_limits(imgs, box_w, box_h):
    """Common mm-per-mm scale so that every image fits its box; returns per-image (xlim, ylim) anchored top-centre."""
    s = min(min(box_w / im.shape[1], box_h / im.shape[0]) for im in imgs)
    out = []
    for im in imgs:
        W, H = box_w / s, box_h / s
        cx = im.shape[1] / 2
        out.append(((cx - W / 2, cx + W / 2), (H, 0)))
    return out, s


def draw_dist(ax, dist, grid, xmax, ed, w, who, show_names, show_xlabel, ymax, muscle_label='side'):
    D = {}
    for n, col, ls in [('pancreas', PANC, '-'), ('skeletal_muscle', MUSC, '-')]:
        d, h = wkde(*dist[n], grid); D[n] = (d, h)
        ax.plot(grid, d, color=col, lw=0.9, ls=ls)
        ax.fill_between(grid, d, color=col, alpha=0.12, lw=0)
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_yticks([]); ax.set_ylabel('Density', labelpad=1.5)
    ax.set_xticks(np.arange(0, xmax + 1e-9, 0.5 if xmax <= 3 else (1.0 if xmax <= 6 else 2.0)))
    if not show_xlabel:
        ax.set_xticklabels([])
    else:
        ax.set_xlabel('SUV', labelpad=1.0)
    ax.text(0.98, 0.97, who, transform=ax.transAxes, ha='right', va='top', fontsize=6.5, fontweight='bold', color=INK)
    ax.text(0.98, 0.70, f'ED = {ed:.2f}\nW = {w:.2f}', transform=ax.transAxes, ha='right', va='top', fontsize=6.0, color=INK, linespacing=1.2)
    if show_names:
        for n, col, lab in [('pancreas', PANC, 'Pancreas'), ('skeletal_muscle', MUSC, 'Muscle')]:
            d = D[n][0]; k = int(np.argmax(d))
            if n == 'skeletal_muscle':   # left of the muscle peak
                if muscle_label == 'top':   # centred just above the muscle peak (needs head room in ylim)
                    ax.text(grid[k], d[k] * 1.03, lab, color=col, fontsize=6.0, ha='center', va='bottom')
                else:
                    ax.text(grid[k] + 0.04 * xmax, d[k] * 0.93, lab, color=col, fontsize=6.0, ha='left', va='center')
            else:                        # on the right flank of the pancreas curve, below the ED / W block
                kk = k + int(np.argmax(d[k:] < 0.35 * d[k]))
                ax.text(grid[kk] + 0.02 * xmax, d[k] * 0.35, lab, color=col, fontsize=6.0, ha='left', va='center')
    return D


def xrange_of(P, codes):
    return float(np.ceil(max(wq(*P[c]['dist'][n], .995) for c in codes for n in EDGE) * 2) / 2)


def panel(P, T, y, o, view, f, vmax=None):
    """Assemble the 78 x 60 mm panel for view 'cor' (main) or 'axl' (alternative)."""
    fig = plt.figure(figsize=(78 / 25.4, 60 / 25.4))
    ry, ro = T.set_index('code').loc[y], T.set_index('code').loc[o]
    fig.text(1.0 / 78, 1 - 1.2 / 60, 'Pancreas–skeletal muscle edge in a younger and an older participant', ha='left', va='top',
             fontsize=6.5, fontweight='bold', color=INK)
    if view == 'cor':
        lims, s = fit_limits([P[y]['cor']['suv'], P[o]['cor']['suv']], 19, 50)
        for k, (c, r, x0) in enumerate([(y, ry, 1.0), (o, ro, 21.0)]):
            ax = axmm(fig, x0, 8.0, 19, 50)
            draw_image(ax, P[c]['cor'], scale=lims[k], bar=(k == 1), bar_pos='br', vmax=vmax)
            fig.text((x0 + 9.5) / 78, 1 - 7.4 / 60, f"{'Younger' if k == 0 else 'Older'} ({r.window})", ha='center', va='bottom',
                     fontsize=6.0, color=INK)
    else:
        lims, s = fit_limits([P[y]['axl']['suv'], P[o]['axl']['suv']], 39, 23)
        for k, (c, r, y0) in enumerate([(y, ry, 9.5), (o, ro, 35.0)]):
            ax = axmm(fig, 1.0, y0, 39, 23)
            draw_image(ax, P[c]['axl'], scale=lims[k], bar=(k == 1), bar_pos='br', vmax=vmax)
            fig.text(20.5 / 78, 1 - (y0 - 0.4) / 60, f"{'Younger' if k == 0 else 'Older'} ({r.window})", ha='center', va='bottom',
                     fontsize=6.0, color=INK)
    xmax = xrange_of(P, [y, o]); grid = np.linspace(0, xmax, 600)
    ymax = 1.08 * max(wkde(*P[c]['dist'][n], grid)[0].max() for c in [y, o] for n in EDGE)
    a1 = axmm(fig, 48.0, 8.5, 27, 17); a2 = axmm(fig, 48.0, 29.0, 27, 17)
    draw_dist(a1, P[y]['dist'], grid, xmax, ry.ED, ry.W_from_cache, 'Younger', True, False, ymax)
    draw_dist(a2, P[o]['dist'], grid, xmax, ro.ED, ro.W_from_cache, 'Older', False, True, ymax)
    fig.text(76.5 / 78, 1 - 59.2 / 60, 'Older: distributions closer,\nW higher (convergence)', ha='right', va='bottom', fontsize=5.5,
             color=MUTED, linespacing=1.15)
    if vmax is not None:
        fig.text(1.0 / 78, 1 - 59.2 / 60, f'COMPARISON ONLY: SUV window 0–{vmax:g} (spec: 0–5)', fontsize=5, color='#B2182B', va='bottom')
    fig.savefig(f, dpi=600)
    if view == 'cor':
        fig.savefig(str(f)[:-4] + '.png', dpi=600)
    plt.close(fig)
    return xmax, grid, s


def candidate_pages(P, T, f, xmax_all):
    grid = np.linspace(0, xmax_all, 600)
    with PdfPages(f) as pdf:
        for r in T.itertuples():
            fig = plt.figure(figsize=(183 / 25.4, 110 / 25.4))
            fig.text(0.01, 0.97, f'{r.code}   window {r.window}   sex {r.sex}   BMI band {bmi_band(r.BMI)}   W = {r.W_from_cache:.3f} '
                     f'(window median {r.window_median:.3f}, {r.window_pct:.0f}th pct)   ED = {r.ED:.3f}   GAM fit {r.gam_fit:.3f}   '
                     f'pancreas Dixon FF {r.pancreas_ff:.1f}%', fontsize=6.5, va='top')
            a = axmm(fig, 5, 10, 45, 95); draw_image(a, P[r.code]['cor'], lw=(0.8, 0.6))
            b = axmm(fig, 55, 10, 70, 50); draw_image(b, P[r.code]['axl'], lw=(0.8, 0.6))
            c = axmm(fig, 135, 15, 42, 30)
            ymax = 1.08 * max(wkde(*P[r.code]['dist'][n], grid)[0].max() for n in EDGE)
            draw_dist(c, P[r.code]['dist'], grid, xmax_all, r.ED, r.W_from_cache, r.code, True, True, ymax)
            q = json.loads(r.qc)
            fig.text(0.74, 0.40, 'QC\n' + '\n'.join(f'{k}: {v}' for k, v in q.items() if k != 'crop' and k != 'slab_voxel_weights')
                     + f"\ncrop: {q['crop']}", fontsize=5, va='top', color=MUTED)
            pdf.savefig(fig); plt.close(fig)


def bmi_band(b):
    edges = [0, 18.5, 20, 22.5, 25, 27.5, 30, 99]
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= b < hi:
            return f'<{hi}' if lo == 0 else (f'>={lo}' if hi == 99 else f'{lo}–{hi}')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--skip', nargs='*', default=[])
    a = ap.parse_args()
    skips = dict(s.split('=', 1) for s in a.skip)
    T, P, st = load()
    T['skipped'] = T.code.isin(skips); T['skip_reason'] = T.code.map(skips).fillna('')
    pick = {g: T[(T.group == g) & ~T.skipped].sort_values('code').code.iloc[0] for g in ['young', 'old']}
    y, o = pick['young'], pick['old']
    xm, grid, s_cor = panel(P, T, y, o, 'cor', OUT / 'Figure3a.pdf')
    _, _, s_ax = panel(P, T, y, o, 'axl', OUT / 'Figure3a_axial.pdf')
    panel(P, T, y, o, 'cor', OUT / 'Figure3a_window0-2.5_comparison.pdf', vmax=2.5)
    candidate_pages(P, T, OUT / 'fig3a_candidates.pdf', xrange_of(P, list(T.code)))
    # slices for local re-layout (no identity)
    npz = {}
    for tag, c in [(y, y), (o, o)]:
        for v in ['cor', 'axl']:
            npz[f'{tag}_{v}_suv'] = P[c][v]['suv'].astype(np.float32)
            for n in EDGE:
                for k, cc in enumerate(contours(P[c][v][n])):
                    npz[f'{tag}_{v}_contour_{n}_{k}'] = cc.astype(np.float32)
    np.savez_compressed(OUT / 'fig3a_slices.npz', pixel_spacing_mm=np.array([1.0, 1.0]), suv_window=np.array([VMIN, VMAX]),
                        orientation=np.array('rows superior->inferior (coronal) / anterior->posterior (axial); columns patient right->left'),
                        **npz)
    rows = []
    for tag, c in [(y, y), (o, o)]:
        for n in EDGE:
            d, h = wkde(*P[c]['dist'][n], grid)
            rows.append(pd.DataFrame(dict(subject=tag, organ=n, suv=grid, density=d, bandwidth=h)))
    pd.concat(rows).to_csv(OUT / 'fig3a_distributions.csv', index=False)
    sel = T.assign(age_band=T.window, bmi_band=T.BMI.map(bmi_band), primary=T.code.isin([y, o]))[
        ['code', 'group', 'age_band', 'sex', 'bmi_band', 'W_from_cache', 'window_median', 'window_pct', 'gam_fit', 'ED', 'pancreas_ff',
         'primary', 'skipped', 'skip_reason']].rename(columns={'W_from_cache': 'W', 'pancreas_ff': 'pancreas_dixon_ff_pct'})
    sel.to_csv(OUT / 'fig3a_selection.csv', index=False)
    json.dump(dict(primary=dict(young=y, old=o), skips=skips, scale_mm_per_mm=dict(coronal=s_cor, axial=s_ax), xmax=xm),
              open(PRIV / 'render_state.json', 'w'), indent=2)
    print('primary', y, o, 'xmax', xm, 'scale', s_cor, s_ax)


if __name__ == '__main__':
    main()
