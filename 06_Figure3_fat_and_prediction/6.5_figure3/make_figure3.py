"""Figure 3 (183 x ~175 mm). Reads only OUT/source/ (built by build_sources.py). No new analysis.
a  example subjects (axial PET, same slice / window / contours as panel_a Figure3a_axial) + SUV distributions
b  R8 fat-index age contrasts (Dixon FF PET/MRI, CT fat index PET/CT)               [top right]
c  R7 PET fat-like fraction curves (3 x 2)                                            [bottom left]
d  R8 dumbbell: edge age effect before / after adjusting for organ Dixon FF, PET/MRI  [bottom middle]
e  R9 setting B, lasso, EX-removed PET/MRI (n = 847): age MAE gains                   [bottom right]
Order changed on 2026-11-26 (old b -> e, c -> b, d -> c, e -> d; old e proportions replaced by the PET/MRI dumbbell)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from f3common import *  # noqa
from matplotlib.lines import Line2D  # noqa: E402

W_MM, H_MM = 183, 158
ROW2_T, ROW2_B = 97, 148                 # common plot top / bottom of panels c, d, e (mm)
LEG_Y = 89.5                             # common legend line of panels c, d, e
HOT = mpl.colormaps['hot']
ORG_COL = {'pancreas': RED, 'adrenal_glands': RED, 'vertebrae': RED, 'skeletal_muscle': RED, 'liver': BLUE, 'spleen': BLUE}   # b, c
import matplotlib.patheffects as pe  # noqa: E402


def sg(v, plus=1, nd=0):
    """Number with a typographic minus (and + when plus)."""
    t = f'{abs(v):.{nd}f}'
    return ('−' if v < 0 else ('+' if plus else '')) + t


# ------------------------------------------------------------------------------------------------ a
def panel_a(F):
    z = np.load(SRC / 'fig3a_slices.npz')
    pnl = src('fig3a_panel.csv').set_index('subject'); dist = src('fig3a_distributions.csv')
    vmin, vmax = map(float, z['suv_window']); px = float(z['pixel_spacing_mm'][0])
    F.tag(1, 2, 'a')
    F.text(5, 2.6, 'Pancreas–skeletal muscle edge in a younger and an older participant', fontsize=6, va='top')
    imgs = {c: z[f'{c}_axl_fusion_suv'] for c in ['young_1', 'old_1']}
    s = min(min(54 / (im.shape[1] * px), 34 / (im.shape[0] * px)) for im in imgs.values())    # same mm-per-mm for both
    grid = np.sort(dist.suv.unique()); xmax = float(grid.max())
    ymax = 1.08 * dist.density.max()
    for k, (c, y0, dy) in enumerate([('young_1', 12, 14), ('old_1', 50, 51)]):
        im = imgs[c]; h, w = im.shape[0] * px, im.shape[1] * px
        ax = F.axmm(4, y0, 54, 34)
        W_, H_ = 54 / s, 34 / s
        # PET/MR fusion exactly as panel_a Figure3a_axial: Dixon in-phase MR (own window) + PET 'hot' (SUV window), opacity rising with SUV
        mr = z[f'{c}_axl_fusion_mr']; mw = z[f'{c}_axl_fusion_mr_window']
        g = np.clip(np.nan_to_num((mr - mw[0]) / (mw[1] - mw[0]), nan=1.0), 0, 1)
        rgb = np.dstack([g] * 3); rgb[np.isnan(mr)] = 1.0
        sv = np.clip(np.nan_to_num(im) / vmax, 0, 1)
        al = np.where(np.isnan(im), 0, 0.75 * np.clip((sv - 0.06) / 0.30, 0, 1))[..., None]
        ax.imshow(rgb * (1 - al) + HOT(sv)[..., :3] * al, interpolation='bilinear', origin='upper', extent=(0, w, h, 0))
        for n, col, ls, lw, hw in [('skeletal_muscle', MUSC, '-', 0.8, 1.5), ('pancreas', PANC, '-', 0.8, 1.5)]:
            halo = [pe.Stroke(linewidth=hw, foreground='white', alpha=0.75), pe.Normal()]
            for key in sorted(k_ for k_ in z.files if k_.startswith(f'{c}_axl_fusion_contour_{n}_')):
                cc = z[key] * px
                ax.plot(cc[:, 1], cc[:, 0], color=col, lw=lw, ls=ls, solid_capstyle='round', path_effects=halo)
        ax.set_xlim(w / 2 - W_ / 2, w / 2 + W_ / 2); ax.set_ylim(h / 2 + H_ / 2, h / 2 - H_ / 2); ax.set_axis_off()
        F.text(4, y0 - 0.6, f"{'Younger' if k == 0 else 'Older'} {pnl.loc[c, 'age_display']}", fontsize=6, va='bottom')
        if k == 1:
            x1 = w / 2 + W_ / 2; y1 = h / 2 + H_ / 2
            bx = x1 - 0.03 * W_ - 50; by = y1 - 0.06 * H_
            ax.plot([bx, bx + 50], [by, by], color=INK, lw=1.0, solid_capstyle='butt')
            ax.text(bx + 25, by - 0.03 * H_, '5 cm', ha='center', va='bottom', fontsize=5.5)
        # distributions
        a = F.axmm(66, dy, 40, 26)
        for n, col, lab in [('pancreas', PANC, 'Pancreas'), ('skeletal_muscle', MUSC, 'Muscle')]:
            d = dist[(dist.subject == c) & (dist.organ == n)].sort_values('suv')
            a.plot(d.suv, d.density, color=col, lw=0.9); a.fill_between(d.suv, d.density, color=col, alpha=0.12, lw=0)
            if k == 0:
                i = int(np.argmax(d.density.to_numpy())); xp, yp = d.suv.iloc[i], d.density.iloc[i]
                if n == 'skeletal_muscle':
                    a.text(xp + 0.04 * xmax, yp * 0.93, lab, color=col, fontsize=6, ha='left', va='center')
                else:
                    dd = d.density.to_numpy(); j = i + int(np.argmax(dd[i:] < 0.35 * yp))
                    a.text(d.suv.iloc[j] + 0.02 * xmax, yp * 0.35, lab, color=col, fontsize=6, ha='left', va='center')
        a.set_xlim(0, xmax); a.set_ylim(0, ymax); despine(a); a.set_yticks([]); a.set_ylabel('Density', labelpad=1.5)
        a.set_xticks(np.arange(0, xmax + 1e-9, 0.5))
        if k == 0:
            a.set_xticklabels([])
        else:
            a.set_xlabel('SUV', labelpad=1)
        a.text(0.98, 0.97, f"ED = {pnl.loc[c, 'ED']:.2f}\nW = {pnl.loc[c, 'W']:.2f}", transform=a.transAxes, ha='right', va='top',
               fontsize=6, linespacing=1.2)
    cax = F.axmm(45.5, 50.4, 11, 0.9)                                   # SUV colour bar (top right of the older image box)
    cb = mpl.colorbar.ColorbarBase(cax, cmap=HOT, norm=mpl.colors.Normalize(vmin, vmax), orientation='horizontal')
    cb.set_ticks([vmin, vmax]); cb.ax.tick_params(labelsize=5, length=1.2, pad=0.6); cb.outline.set_linewidth(0.4)
    F.text(44.8, 50.85, 'SUV', fontsize=5, ha='right', va='center')
    conv = pnl.loc['old_1', 'W'] > pnl.loc['young_1', 'W']            # direction caption removed at the user's request
    return dict(direction_text_written=False, direction_convergent=bool(conv), W_young=pnl.loc['young_1', 'W'], W_old=pnl.loc['old_1', 'W'], scale=s)


# ------------------------------------------------------------------------------------------------ b
# Layout follows R9_prediction/make_figure3b_v2.py (user's panel); data: R9 stage 17 lasso, setting B, EX-removed (source fig3b_lasso_noEX_*)
ROWS_B = [('header', 'Compared with organ SUVmean'),
          ('Organ SUVmean + ED network', 'P3', 'P2', RED, True),
          ('Organ SUVmean + SUVmean network', 'P21', 'P2', MUTED, False),
          ('ED network alone', 'P0', 'P2', RED, False),
          ('header', 'ED network compared with'),
          ('SUVmean network', 'P0', 'P1', MUTED, False),
          ('Organ-averaged ED', 'P0', 'P0s', MUTED, False),
          ('Kurtosis network', 'P0', 'dKU', PANC, False),
          ('Skewness network', 'P0', 'dSK', PANC, False)]


def panel_b(F):
    fold = src('fig3b_lasso_noEX_fold_mae.csv').pivot(index='split', columns='feature_set', values='mae')
    G = src('fig3b_lasso_noEX_gains.csv').set_index(['set_x', 'set_ref']); T = src('fig3b_lasso_noEX_metrics.csv').set_index('feature_set')
    rng = np.random.default_rng(11)                                       # vertical jitter of the fold dots only
    X0, TOP = 110, 88
    F.tag(X0, TOP, 'e')
    F.text(X0 + 4.5, TOP + 0.6, 'Individual age prediction (PET/MRI, EX removed, n = 847)', fontsize=6, va='top')
    AX_X, AX_W, AX_T, AX_H = 147, 22, ROW2_T, ROW2_B - ROW2_T   # bottom row, same top/bottom as panels c and d
    ax = F.axmm(AX_X, AX_T, AX_W, AX_H)
    xl = (-1.9, 1.9); n = len(ROWS_B); ypos = np.arange(n)[::-1].astype(float)
    ax.axvline(0, color=INK, lw=0.5)
    ytick, ylab, ysty, sep, info = [], [], [], [], {}
    for row, y in zip(ROWS_B, ypos):
        if row[0] == 'header':
            ax.text(-0.03, y - 0.05, row[1], transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=5.5,
                    fontstyle='italic', color=MUTED)
            sep.append(y + 0.5); continue
        lab, x, r, col, bold = row
        g = G.loc[(x, r)]; f = (fold[r] - fold[x]).to_numpy()
        assert int((f > 0).sum()) == g.n_better_folds and abs(f.mean() - g.gain) < 1e-12 and ((f >= xl[0]) & (f <= xl[1])).all()
        ax.scatter(f, y + rng.uniform(-0.22, 0.22, len(f)), s=1.6, color=col, alpha=0.3, lw=0, zorder=1)
        ax.plot([g.gain_ci_low, g.gain_ci_high], [y, y], color=col, lw=1.4 if bold else 1.0, solid_capstyle='butt', zorder=2)
        ax.scatter(g.gain, y, s=14 if bold else 10, color=col, zorder=4, lw=0.5, edgecolor='white')
        plab = 'P < 0.001' if g.p < 0.001 else (f'P = {g.p:.2f}' if g.p >= 0.01 else f'P = {g.p:.3f}')
        ax.text(xl[1] + 0.15, y + 0.15, f'{int(g.n_better_folds)}/50', fontsize=5.5, va='center', fontweight='bold' if bold else 'normal',
                clip_on=False)
        ax.text(xl[1] + 0.15, y - 0.22, plab, fontsize=4.8, color=MUTED, va='center', clip_on=False)
        ytick.append(y); ylab.append(lab); ysty.append((col, bold))
        info[f'{x}_vs_{r}'] = dict(gain=g.gain, ci_low=g.gain_ci_low, ci_high=g.gain_ci_high, p=g.p, n_better=int(g.n_better_folds))
    for y_ in sep[1:]:
        ax.axhline(y_, color=GREY, lw=0.5)
    ax.set_xlim(*xl); ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(ytick); ax.set_yticklabels(ylab, fontsize=5.5)
    for t_, (col, bold) in zip(ax.get_yticklabels(), ysty):
        t_.set_color(INK if col == MUTED else col); t_.set_fontweight('bold' if bold else 'normal')
    ax.tick_params(axis='y', length=0, pad=2.5)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.set_xticks([-1, 0, 1]); ax.set_xticklabels(['−1', '0', '1'])
    ax.set_xlabel('Reduction in age error, MAE (years)', labelpad=1)
    F.text(AX_X + AX_W + 1.3, AX_T - 1.0, 'folds\nbetter', fontsize=4.8, color=MUTED, va='bottom', linespacing=1.1)
    info['mae'] = {k: float(T.at[k, 'mae']) for k in ['C0', 'P2', 'P3']}
    return info


# ------------------------------------------------------------------------------------------------ c
def sym_legend(F, x, labels, y=LEG_Y):
    """Filled / open symbol key (dark ink), same style as the panel c line key."""
    h = [Line2D([], [], ls='none', marker='o', ms=2.8, mfc=INK, mec=INK, mew=0.7, label=labels[0]),
         Line2D([], [], ls='none', marker='o', ms=2.8, mfc='white', mec=INK, mew=0.7, label=labels[1])]
    F.fig.legend(handles=h, loc='upper left', bbox_to_anchor=(x / W_MM, 1 - y / H_MM), ncol=2, frameon=False, fontsize=5,
                 handlelength=0.8, handletextpad=0.4, columnspacing=1.2, borderaxespad=0)


def panel_c(F):
    t = src('fig3c_fat_index_contrasts.csv')
    F.tag(110, 2, 'b')
    mri = t[t.cohort == 'PETMRI'].set_index('organ'); ct = t[t.cohort == 'PETCT'].set_index('organ')
    fat = ['subcutaneous_fat', 'torso_fat']
    org = [o for o in mri.contrast_std.dropna().sort_values(ascending=False).index if o not in fat]
    org += [o for o in ct.index if o not in org and o not in fat]          # thyroid (PET/CT only)
    org += fat
    ax = F.axmm(141, 12, 36, 63)                       # top right, beside panel a
    n = len(org)
    for i, o in enumerate(org):
        base = GREY if o in fat else ORG_COL.get(o, INK)
        for co, tab, dy, filled in [('PETMRI', mri, -0.15, True), ('PETCT', ct, 0.15, False)]:
            if o not in tab.index or pd.isna(tab.loc[o, 'contrast_std']):
                continue
            r = tab.loc[o]; al = 1.0 if (pd.notna(r.q_age) and r.q_age < 0.05) else 0.35
            ax.plot([r.std_ci_low, r.std_ci_high], [i + dy] * 2, color=base, lw=0.7, alpha=al)
            ax.plot(r.contrast_std, i + dy, 'o', ms=2.6, mfc=base if filled else 'white', mec=base, mew=0.7, alpha=al)
    ax.axvline(0, color=INK, lw=0.6)
    ax.axhline(n - 2.5, color=GREY, lw=0.4)
    ax.set_ylim(n - 0.4, -0.6); ax.set_yticks(range(n))
    ax.set_yticklabels([LABEL[o] for o in org])
    for lab, o in zip(ax.get_yticklabels(), org):
        if o in ('pancreas', 'skeletal_muscle', 'vertebrae'):
            lab.set_fontweight('bold')
        lab.set_color(MUTED if o in fat else ORG_COL.get(o, INK))
    ax.tick_params(axis='y', length=0, labelsize=5.5)
    despine(ax, left=False)
    ax.set_xlabel('Fat-index change, 68 vs 41 y (SD)', labelpad=1)
    sym_legend(F, 115, ['Dixon fat fraction (PET/MRI)', 'CT fat index (PET/CT)'], y=3.2)
    return dict(order=org, mri=mri.contrast_std.to_dict(), ct=ct.contrast_std.to_dict())


# ------------------------------------------------------------------------------------------------ d
D_H = (ROW2_B - ROW2_T - 10.5) / 2; D_GAP = 10.5     # two rows of d fill ROW2_T..ROW2_B
D_ORG = [['pancreas', 'adrenal_glands', 'vertebrae'], ['skeletal_muscle', 'liver', 'spleen']]


def panel_d(F):
    cu = src('fig3e_fat_fraction_curves.csv'); ctab = src('fig3e_fat_fraction_contrasts.csv').set_index(['cohort', 'organ'])
    te = src('fig3d_fatlike_test.csv').set_index('cohort')
    F.tag(1, 88, 'c')
    F.fig.legend(handles=[Line2D([], [], color=INK, lw=0.9, label='PET/MRI ± 95% CI'), Line2D([], [], color=INK, lw=0.9, ls='--', label='PET/CT')],
                 loc='upper left', bbox_to_anchor=(7 / W_MM, 1 - LEG_Y / H_MM), ncol=2, frameon=False, fontsize=5, handlelength=2,
                 columnspacing=1.2, borderaxespad=0)
    for row, orgs in enumerate(D_ORG):
        sub = cu[cu.organ.isin(orgs)]
        lo, hi = 100 * sub.ci_low.min(), 100 * sub.ci_high.max(); pad = 0.05 * (hi - lo)
        for col, o in enumerate(orgs):
            ax = F.axmm(8 + col * 19.5, ROW2_T + row * (D_H + D_GAP), 16, D_H)
            c = ORG_COL[o]
            for co, ls, al in [('PETMRI', '-', 0.15), ('PETCT', '--', 0.08)]:
                d = cu[(cu.cohort == co) & (cu.organ == o)].sort_values('age')
                ax.fill_between(d.age, 100 * d.ci_low, 100 * d.ci_high, color=c, alpha=al, lw=0)
                ax.plot(d.age, 100 * d.fit, color=c, lw=0.9, ls=ls)
            ax.set_ylim(lo - pad, hi + 0.45 * (hi - lo)); ax.set_xlim(cu.age.min(), cu.age.max())   # head room for the PET/MRI numbers
            despine(ax); ax.set_xticks([50, 70])
            if col > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel('Fat-like fraction (%)', labelpad=1)       # both rows labelled
            if row == 1:
                ax.set_xlabel('Age (y)', labelpad=1)
            ax.set_title(LABEL[o], fontsize=6, color=c, pad=2)
            r = ctab.loc[('PETMRI', o)]                       # numbers: PET/MRI (main cohort); PET/CT values in the legend
            qv = te.loc['PETMRI', f'q_{o}'] if row == 0 else None
            stat = (('q < 0.001' if qv < 0.001 else f'q = {qv:.3f}') if row == 0 else f'p = {r.p:.2f}')
            ax.text(0.97, 0.97, f'PET/MRI {sg(100 * r.contrast, 1, 1)} pp\n{stat}', transform=ax.transAxes, ha='right', va='top', fontsize=5,
                    linespacing=1.1)
    t, tm = te.loc['PETCT'], te.loc['PETMRI']
    return dict(PETMRI={o: (ctab.loc[('PETMRI', o), 'contrast'], ctab.loc[('PETMRI', o), 'q'], ctab.loc[('PETMRI', o), 'p']) for o in sum(D_ORG, [])},
                PETCT={o: (ctab.loc[('PETCT', o), 'contrast'], ctab.loc[('PETCT', o), 'q']) for o in sum(D_ORG, [])},
                top3=(t.top3_minus_spleen, t.ci_low, t.ci_high), top3_mri=(tm.top3_minus_spleen, tm.ci_low, tm.ci_high))


# ------------------------------------------------------------------------------------------------ d (dumbbell)
def panel_e(F):
    """Dumbbell, PET/MRI only: edge age effect (68 vs 41 y, edge SD) before (filled) and after (open) adding s(FF_i) + s(FF_j)."""
    m = src('fig3f_mediation.csv'); m = m[m.cohort == 'PETMRI'].set_index('edge_id')
    F.tag(64, 88, 'd')
    ax = F.axmm(93, ROW2_T, 17, ROW2_B - ROW2_T)
    sym_legend(F, 69, ['Total', 'Adjusted for organ fat'])
    ys = {e: i for i, e in enumerate(CONV4)}; ys.update({e: 4.6 + i for i, e in enumerate(DIV2)})
    XL = (-0.9, 0.9)
    for e, y in ys.items():
        c = RED if e in CONV4 else BLUE; r = m.loc[e]
        assert XL[0] < min(r.a_total, r.a_adj) and max(r.a_total, r.a_adj) < XL[1]
        ax.plot([r.a_total, r.a_adj], [y, y], color=c, lw=1.6, alpha=0.35, solid_capstyle='round', zorder=1)
        ax.plot(r.a_total, y, 'o', ms=3.2, mfc=c, mec=c, mew=0.8, zorder=3)
        ax.plot(r.a_adj, y, 'o', ms=3.2, mfc='white', mec=c, mew=0.8, zorder=3)
        F.text(91.5, ROW2_T + (ROW2_B - ROW2_T) * (y + 0.6) / 6.8, edge_label(e), ha='right', va='center', fontsize=5.5, color=c)
    ax.set_xlim(*XL); ax.set_ylim(5.6 + 0.6, -0.6)
    ax.axvline(0, color=INK, lw=0.6)
    ax.axhline(4.0 - 0.2, color=GREY, lw=0.5, ls=(0, (2, 1.5)))
    ax.set_yticks([]); despine(ax, left=False); ax.set_xticks([-0.5, 0, 0.5]); ax.set_xticklabels(['−0.5', '0', '0.5'])
    ax.set_xlabel('Edge age effect (SD)', labelpad=1)
    return {e: dict(total=float(m.loc[e, 'a_total']), adj=float(m.loc[e, 'a_adj']), proportion=float(m.loc[e, 'proportion']),
                    n=int(m.loc[e, 'n'])) for e in KEY6}


def main():
    F = Fig(W_MM, H_MM)
    res = dict(a=panel_a(F), b=panel_c(F), c=panel_d(F), d=panel_e(F), e=panel_b(F))   # function names = old letters
    F.save('Figure3')
    import json
    (OUT / 'checks' / 'figure3_values_used.json').write_text(json.dumps(res, indent=1, default=float))
    print('Figure 3 done')


if __name__ == '__main__':
    main()
