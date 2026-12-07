"""Figure 5 v2 (183 x 146 mm, 3 x 2): obesity and heart failure relative to the healthy-ageing direction.
Row 1  a s_i by BMI (unchanged from v1 panel b) | b what carries the ageing-like part of BMI (PET/CT) | c organ contributions
Row 2  d ageing compass on A78 (HF vs same-scanner NICMS) | e age effect along A within each cohort | f two burdens (MACE):
       age >= 60 y and log BNP >= median; n = 122 with BNP multiply imputed in 6 (two_burden_bnp amendment 1; KM averaged over
       imputations, 04_mi_km_display.R); complete-case Cox as sensitivity. Verified clinical data (upload 2026-11-24 15:32).
All numbers are read from locked result files; nothing is re-estimated here except the TG/HDL point projection on A78
(sum over the 78 edges of edges_main.csv, a descriptive restatement of PLAN sensitivity 3, no CI).
Writes Figure5.pdf/.png (450 dpi), qc/Figure5_50pct.png, Figure5_source_data.xlsx, results/figure5_bbox.csv.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, FancyArrowPatch, Patch, Rectangle
from matplotlib.legend_handler import HandlerBase
from scipy.stats import gaussian_kde
sys.path.insert(0, str(Path(__file__).parent))
from fig5_style import *  # noqa

OUT = Path('/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf')
RES, MU, WA, TB, NI = OUT / 'results', OUT / 'metabolic_upstream/results', OUT / 'within_age_direction/results', OUT / 'two_burden_bnp/results', OUT / 'nicms/results'
ORANGE, TEAL = '#E08214', '#1B7837'
W_MM, H_MM = 183, 146

# ---------------------------------------------------------------- data
si = pd.read_csv(RES / 'partA_si.csv')
share = pd.read_csv(MU / 'share_explained.csv').set_index('stat')
proj = pd.read_csv(MU / 'projection.csv'); proj = proj[proj.stat == 'c'].set_index('exposure')
enr = pd.read_csv(RES / 'organ_enrichment.csv')
tg_oc = pd.read_csv(MU / 'organ_contrib.csv').set_index('organ')
hf_oc = pd.read_csv(NI / 'organ_contrib.csv'); hf_oc = hf_oc[(hf_oc.comparison == 'HFrEF vs NICMS') & (hf_oc.version == 'raw')].set_index('organ')
comp = pd.read_csv(RES / 'compass_points.csv'); comp = comp[comp.edge_set.astype(str) == '78'].set_index('state')
cs = pd.read_csv(NI / 'cross_sectional.csv'); cs = cs[(cs.comparison == 'HFrEF vs NICMS') & (cs.sigma == 'frozen sigma')].set_index('version')
e = pd.read_csv(OUT / 'metabolic_upstream/results/edges_main.csv'); a78 = pd.read_csv(RES / 'A78_axis.csv')
m = a78.merge(e[['edge_id', 'D_log_TG_HDL']], on='edge_id', validate='1:1'); assert len(m) == 78 and abs(np.linalg.norm(a78.A) - 1) < 1e-9
tg_c78 = float((m.A * m.D_log_TG_HDL).sum()); tg_n78 = float(np.linalg.norm(m.D_log_TG_HDL))
assert abs(tg_c78 - pd.read_csv(MU / 'projection.csv').query("exposure == 'log_TG_HDL' and stat == 'c (A78)'").est.iloc[0]) < 1e-6
wd = pd.read_csv(WA / 'direction.csv').set_index('cohort'); wc = pd.read_csv(WA / 'contrast.csv')
wc = wc[(wc.version == 'primary') & (wc.contrast == 'HFrEF - NICMS')].iloc[0]
fz = pd.read_csv('/mnt/HDD_1/HDD2_users/hanfei/age/sensitivity_extreme_scans/runs/33be5720fd2d/03_R5/E7/02_age_axis/frozen_age_axis.csv')
disc_c78 = float(np.linalg.norm(fz.set_index('edge_id').loc[a78.edge_id, 'a']))   # discovery age vector projected on A78 = ||a78||
coxc = pd.read_csv(TB / 'mi_cox_curves_burden.csv')   # pooled Cox-predicted curves (05_mi_cox_curves.R)
F_MODE = os.environ.get('FIG5_F', 'bar')   # 'bar' (main figure: HR bars, age + BNP Cox), or alternates 'profile' / 'cox' (burden Cox) / 'km', written to qc/ only
chr_ = pd.read_csv(TB / 'mi_combined_hr.csv').set_index('contrast')   # 07_mi_combined_hr.R
prof = pd.read_csv(TB / 'mi_cox_profiles.csv'); crk = pd.read_csv(TB / 'cohort_risk.csv')   # 06_mi_cox_profiles.R
km = pd.read_csv(TB / 'mi_km_burden.csv'); rk = pd.read_csv(TB / 'mi_km_burden_risk.csv')   # MI-mean KM, source data + numbers at risk (04_mi_km_display.R)
rates = pd.read_csv(TB / 'mi_rates.csv').query("display == 'burden'").assign(burden=lambda d: d.group.astype(int)).set_index('burden')
cox = pd.read_csv(TB / 'cox_main.csv').set_index('term'); bcox = pd.read_csv(TB / 'burden_cox.csv').iloc[0]
mi = pd.read_csv(TB / 'mi_cox_pooled.csv').query("model in ['main', 'burden']").set_index('term')

COMPASS = [  # key, label, colour, face, cos, |D|, cos_lo, cos_hi
    ('BMI_PETMRI', 'BMI · PET/MRI', RED, RED, *comp.loc['BMI_PETMRI', ['cosine', 'norm_D', 'cosine_ci_low', 'cosine_ci_high']]),
    ('BMI_PETCT', 'BMI · PET/CT', RED_L, 'white', *comp.loc['BMI_PETCT', ['cosine', 'norm_D', 'cosine_ci_low', 'cosine_ci_high']]),
    ('TGHDL', 'TG/HDL · PET/CT', ORANGE, ORANGE, tg_c78 / tg_n78, tg_n78, np.nan, np.nan),
    ('HF_raw', 'HFrEF', HF, HF, *cs.loc['raw', ['cosine', 'norm_D', 'cosine_ci_low', 'cosine_ci_high']]),
    ('HF_scaled', 'HFrEF scale-normalised', HF_L, 'white', *cs.loc['scaled', ['cosine', 'norm_D', 'cosine_ci_low', 'cosine_ci_high']]),
]
SRC = {}


def build():
    mf = MMFig(W_MM, H_MM); fig = mf.fig
    COL = [0, 62, 123]; R1_TOP, R1_BOT = 18, 60; R2_TOP, R2_BOT = 90, 132; TAG_Y = {1: 2, 2: 76}; LEG_TOP = 84; E_TOP = 86.8   # row-2 legends (d, f) and the top label of e start at LEG_TOP
    axmm, ftxt = mf.axmm, mf.txt
    AX = {}

    def tag(col, row, letter):
        mf.tag(COL[col] + 1, TAG_Y[row], letter)

    # ============================================================ a  s_i by BMI (v1 panel b)
    tag(0, 1, 'a')
    bx, bw = COL[0] + 9, 49
    ax = axmm(bx, R1_TOP, bw, R1_BOT - R1_TOP); AX['a'] = ax
    groups = ['<18.5', '18.5-23.9', '24.0-27.9', '>=28.0']; cats = ['<18.5', '18.5–24', '24–28', '≥28']
    ccol = [CMAP(0.18), CMAP(0.36), CMAP(0.66), CMAP(0.86)]
    med_m, lo_all, hi_all = [], [], []
    for k, gname in enumerate(groups):
        for co, side in [('PETMRI', -1), ('PETCT', 1)]:
            v = si[(si.cohort == co) & (si.BMI_group == gname)].s_i.values
            if len(v) < 3:
                if side < 0:
                    med_m.append(np.nan)
                continue
            lo_, hi_ = np.percentile(v, [2, 98]); lo_all.append(lo_); hi_all.append(hi_)
            yv = np.linspace(lo_, hi_, 120); d = gaussian_kde(v)(yv); d = d / d.max() * 0.4
            poly = np.vstack([[k, yv[0]], np.column_stack([k + side * d, yv]), [k, yv[-1]]])
            if side < 0:
                ax.add_patch(Polygon(poly, closed=True, fc=ccol[k], ec='none', alpha=0.92))
            else:
                ax.add_patch(Polygon(poly, closed=True, fc=(*ccol[k][:3], 0.22), ec=ccol[k], lw=0.7))
            q1, md, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([k + side * 0.06] * 2, [q1, q3], color=INK, lw=1.0, solid_capstyle='butt')
            ax.scatter(k + side * 0.06, md, s=6, color='white', edgecolor=INK, lw=0.5, zorder=4)
            if side < 0:
                med_m.append(md)
    ax.plot(np.arange(4) - 0.06, med_m, color=INK, lw=0.6, ls=(0, (2, 1.5)), zorder=1)
    ax.axhline(0, color=GREY, lw=0.5, zorder=0)
    lim = np.ceil(max(abs(min(lo_all)), abs(max(hi_all))) / 2) * 2
    ax.set_xlim(-0.6, 3.6); ax.set_ylim(-lim, lim); ax.set_xticks(range(4)); ax.set_xticklabels(cats)
    ax.set_xlabel('BMI (kg/m²)', labelpad=1); ax.set_ylabel('Ageing-axis score s$_i$ (SD)', labelpad=1); despine(ax)
    class Swatches(HandlerBase):                       # one legend key = the four BMI colours, filled as in the violins
        def create_artists(self, legend, orig, x0, y0, w, h, fontsize, trans):
            n, gap = len(ccol), 0.3 * w / len(ccol); sw = (w - gap * (n - 1)) / n
            return [Rectangle((x0 + i * (sw + gap), y0), sw, h, transform=trans, lw=orig.get_linewidth(),
                              fc=(*c[:3], orig.get_alpha()), ec=c if orig.get_linewidth() > 0 else 'none')
                    for i, c in enumerate(ccol)]
    k_m = Patch(lw=0, alpha=0.92, label='PET/MRI (n = 863)'); k_c = Patch(lw=0.7, alpha=0.22, label='PET/CT (n = 220)')
    leg_a = fig.legend(handles=[k_m, k_c], handler_map={Patch: Swatches()},
               loc='upper left', bbox_to_anchor=(bx / W_MM, 1 - 10.5 / H_MM), ncol=2, frameon=False, fontsize=5.0,
               handlelength=2.6, handleheight=0.8, borderaxespad=0, columnspacing=1.0)
    # P of the BMI slope (2,000 stratified bootstraps, two-sided; results/partA_si_bmi.csv), under each legend label
    slp = pd.read_csv(RES / 'partA_si_bmi.csv').query("kind == 'linear'").set_index('cohort')
    fig.canvas.draw(); rend = fig.canvas.get_renderer()
    for t, co in zip(leg_a.get_texts(), ['PETMRI', 'PETCT']):
        r = slp.loc[co]; bb = t.get_window_extent(rend).transformed(fig.transFigure.inverted())
        p = 'P < 0.001' if r.P_boot < 0.001 else f'P = {r.P_boot:.3f}'   # no bootstrap slope <= 0 in 2,000 -> < 0.001
        fig.text(bb.x0, bb.y0 - 0.8 / H_MM, p, fontsize=4.8, color=MUTED, va='top', ha='left')
    SRC['a_si'] = si

    # ============================================================ b  what carries BMI's ageing-like part (PET/CT)
    tag(1, 1, 'b')
    dx, dw = COL[1] + 21, 22
    # b1: c_BMI before (filled) -> after (open)
    top1, h1 = R1_TOP, 19
    ax = axmm(dx, top1, dw, h1); AX['b1'] = ax
    c0 = share.loc['fat set: c_BMI M0', 'est']
    rows = [('+ CT fat index', 'fat set: c_BMI M_fat', 'fat set: share M_fat', RED_L),
            ('+ metabolic indices', 'fat set: c_BMI M_met', 'fat set: share M_met', ORANGE),
            ('+ both', 'fat set: c_BMI M_both', 'fat set: share M_both', MUTED)]
    ypos = [2, 1, 0]
    ax.axvline(0, color=INK, lw=0.5)
    for (lab, kc, ks, col), y in zip(rows, ypos):
        c1 = share.loc[kc, 'est']; sr = share.loc[ks]
        ax.add_patch(FancyArrowPatch((c0, y), (c1, y), arrowstyle='-|>', mutation_scale=5.5, lw=1.0, color=col, shrinkA=2.3, shrinkB=2.3))
        ax.scatter(c0, y, s=15, color=RED_L, lw=0, zorder=3)
        ax.scatter(c1, y, s=15, facecolor='white', edgecolor=col, lw=0.9, zorder=3)
        ymm = top1 + h1 * (2.5 - y) / 3.0
        ftxt(dx - 0.8, ymm, lab, ha='right', va='center', color=INK, fontsize=5.2)
        ftxt(dx + dw + 1.0, ymm, f'{sr.est * 100:.0f}% ({sr.lo * 100:.0f} to {sr.hi * 100:.0f})', ha='left', va='center', color=col, fontsize=4.9)
    ax.set_ylim(-0.5, 2.5); ax.set_yticks([]); ax.set_xlim(-0.75, 1.25); ax.set_xticks([-0.5, 0, 0.5, 1.0])
    ax.set_xlabel('BMI projection c (SD per 5 kg/m²)', labelpad=1); despine(ax, left=False)
    ftxt(dx + dw + 1.0, top1 - 0.6, 'share\nexplained', fontsize=4.8, linespacing=1.05, va='bottom')
    ftxt(dx - 0.8, top1 - 0.6, 'PET/CT, n = 217', ha='right', va='bottom', color=RED_L, fontsize=5.3, fontweight='bold')
    # b2: per-SD projection of each metabolic index (BMI-adjusted)
    top2, h2 = R1_TOP + 29, 13
    ax = axmm(dx, top2, dw, h2); AX['b2'] = ax
    ex = [('log_TG_HDL', 'TG/HDL', ORANGE), ('log_ALT', 'ALT', INK), ('log_CRP', 'CRP', INK), ('uric_acid', 'Uric acid', INK)]
    ax.axvline(0, color=INK, lw=0.5)
    for k, (key, lab, col) in enumerate(ex):
        r = proj.loc[key]; y = len(ex) - 1 - k
        ax.plot([r.lo, r.hi], [y, y], color=col, lw=0.9)
        ax.scatter(r.est, y, s=14 if k else 20, color=col, zorder=3, lw=0)
        ymm = top2 + h2 * (k + 0.5) / len(ex)
        ftxt(dx - 0.8, ymm, lab, ha='right', va='center', color=col, fontsize=5.2, fontweight='bold' if k == 0 else 'normal')
        q = '' if key == 'log_TG_HDL' else (f'q = {r.q_BH:.3f}' if r.q_BH >= 0.001 else 'q < 0.001')
        ftxt(dx + dw + 1.0, ymm, f'{r.est:.2f}' + (f' · {q}' if q else ''), ha='left', va='center', color=col, fontsize=4.9)
    ax.set_ylim(-0.6, len(ex) - 0.4); ax.set_yticks([]); ax.set_xlim(-0.3, 1.25); ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel('Projection c per 1 SD (BMI-adjusted)', labelpad=1); despine(ax, left=False)
    SRC['b_share'] = share.reset_index(); SRC['b_projection'] = proj.reset_index()

    # ============================================================ c  organ contributions
    tag(2, 1, 'c')
    cm = enr[enr.cohort == 'BMI_PETMRI'].set_index('organ'); cc = enr[enr.cohort == 'BMI_PETCT'].set_index('organ')
    order = list(((cm.C + cc.C) / 2).sort_values(ascending=False).index)
    cx, cw = COL[2] + 25, 30
    ax = axmm(cx, R1_TOP, cw, R1_BOT - R1_TOP); AX['c'] = ax
    nrc = mpl.colors.Normalize(-0.25, 0.25); nr = len(order)
    cols = [(cm, 'C', 'star', '*'), (cc, 'C', 'star', '*'), (tg_oc, 'C', 'star', '*'), (hf_oc, 'C', None, '†')]
    for col, (t, kc, kst, mark) in enumerate(cols):
        for r, o in enumerate(order):
            y = nr - 1 - r
            if o not in t.index:
                ax.scatter(col, y, marker='x', s=8, color=GREY, lw=0.6); continue
            v = t.loc[o, kc]
            ax.scatter(col, y, s=5 + 240 * min(abs(v), 0.3), color=CMAP(nrc(np.clip(v, -0.25, 0.25))),
                       ec=INK if abs(v) > 0.14 else 'none', lw=0.3, zorder=3)
            flag = bool(t.loc[o, kst]) if kst else (t.loc[o, 'C_ci_low'] > 0 or t.loc[o, 'C_ci_high'] < 0)
            if flag:
                ax.text(col + 0.30, y + 0.05, mark, fontsize=7 if mark == '*' else 5.5, color=INK, va='center', fontweight='bold')
    for col in range(4):
        ax.axvline(col, color='#F0F0F0', lw=0.5, zorder=0)
    ax.axvline(1.55, color=GREY, lw=0.5, ls=(0, (2, 1.5))); ax.axvline(2.55, color=GREY, lw=0.5, ls=(0, (2, 1.5)))
    ax.set_xlim(-0.55, 3.55); ax.set_ylim(-0.6, nr - 0.4); ax.axis('off')
    for r, o in enumerate(order):
        ftxt(cx - 0.8, R1_TOP + (R1_BOT - R1_TOP) * (r + 0.5) / nr, DISPLAY[o], ha='right', va='center', color=INK, fontsize=5.3)
    for col, (lab, c_) in enumerate([('BMI · PET/MRI', RED), ('BMI · PET/CT', RED_L), ('TG/HDL', ORANGE), ('HF vs NICMS', HF)]):
        fig.text((cx + cw * (col + 0.55) / 4.1) / W_MM, 1 - (R1_TOP - 0.8) / H_MM, lab, rotation=50, ha='left',
                 va='bottom', fontsize=5.3, color=c_, rotation_mode='anchor')
    cax = axmm(cx, R1_BOT + 4.5, cw, 1.5)
    cb = fig.colorbar(mpl.cm.ScalarMappable(nrc, CMAP), cax=cax, orientation='horizontal', ticks=[-0.2, 0, 0.2])
    cb.outline.set_linewidth(0.4); cax.tick_params(labelsize=5.0, length=1.5, pad=1)
    ftxt(cx - 0.8, R1_BOT + 5.25, 'C$_j$', fontsize=5.3, color=INK, ha='right', va='center')
    SRC['c_organs'] = pd.concat([cm.reset_index().assign(column='BMI_PETMRI'), cc.reset_index().assign(column='BMI_PETCT'),
                                 tg_oc.reset_index().assign(column='TG_HDL'), hf_oc.reset_index().assign(column='HFrEF_vs_NICMS_raw')])

    # ============================================================ d  ageing compass (78 edges)
    tag(0, 2, 'd')
    ex_, ew = COL[0] + 9, 49   # same left and width as panel a
    wh = ew / 1.5   # the 0-120 deg wedge is 1.5:1 and is centred vertically in the square polar box
    axp = axmm(ex_, R2_BOT - wh - (ew - wh) / 2, ew, ew, projection='polar'); AX['d'] = axp   # wedge as wide as panel a, baseline on the row bottom
    rmax = np.ceil(max(s[5] for s in COMPASS) * 1.12)
    axp.set_ylim(0, rmax); axp.set_thetamin(0); axp.set_thetamax(120)
    axp.plot([np.pi / 2] * 2, [0, rmax], color=MUTED, lw=0.6, zorder=0)
    axp.text(np.pi / 2, rmax * 1.08, '0', fontsize=5.0, color=MUTED, ha='center', va='center')
    for c_ in (-0.3, 0.3, 0.6, 0.9):
        th = np.arccos(c_)
        axp.plot([th, th], [0, rmax], color=GREY, lw=0.5, ls=(0, (2, 1.5)), zorder=0)
        axp.text(th, rmax * 1.07, f'{c_:.1f}', fontsize=5.0, color=MUTED, ha='center', va='center')
    axp.annotate('', xy=(0, rmax * 0.98), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.6, mutation_scale=8))
    axp.text(0.11, rmax * 0.62, 'Healthy ageing A', fontsize=5.4, color=INK, fontweight='bold', va='bottom', ha='center')
    for key, lab, c_, fc, cs_, L, lo, hi in COMPASS:
        th = np.arccos(cs_)
        if np.isfinite(lo):
            arc = np.linspace(np.arccos(min(hi, 1)), np.arccos(max(lo, -1)), 30)
            axp.plot(arc, [L] * 30, color=c_, lw=2.4, alpha=0.35, solid_capstyle='butt')
        axp.annotate('', xy=(th, L), xytext=(0, 0), arrowprops=dict(arrowstyle='-', color=c_, lw=1.1))
        axp.scatter(th, L, s=20, facecolor=fc, edgecolor=c_, lw=1.0, zorder=4)
        if cs_ > 0.05:
            axp.plot([th, 0], [L, L * cs_], color=c_, lw=0.5, ls=(0, (1, 1.2)))
    tk = list(range(1, int(rmax) + 1))
    axp.set_xticks([]); axp.set_yticks(tk); axp.set_yticklabels([str(t) for t in tk], fontsize=5.0); axp.tick_params(axis='y', pad=1)
    axp.grid(True, axis='y', color='#E6E6E6', lw=0.5); axp.grid(False, axis='x')
    for s_ in ('polar', 'start', 'end'):
        axp.spines[s_].set_linewidth(0.6)
    fig.legend(handles=[Line2D([], [], marker='o', ls='-', lw=0.9, color=s[2], mfc=s[3], mec=s[2], ms=3.0, label=s[1]) for s in COMPASS],
               loc='upper left', bbox_to_anchor=(ex_ / W_MM, 1 - LEG_TOP / H_MM), ncol=2, frameon=False, fontsize=4.8,
               handlelength=1.2, handletextpad=0.4, borderaxespad=0, labelspacing=0.3, columnspacing=1.0)   # top aligned with legend f
    SRC['d_compass'] = pd.DataFrame([dict(state=s[0], label=s[1], cosine=s[4], norm_D=s[5], cosine_ci_low=s[6], cosine_ci_high=s[7]) for s in COMPASS])

    # ============================================================ e  age effect along A within each cohort
    tag(1, 2, 'e')
    fx, fw = COL[1] + 21, 22
    ax = axmm(fx, E_TOP, fw, R2_BOT - E_TOP); AX['e'] = ax
    rows = [('healthy', 'Healthy PET/CT', TEAL), ('NICMS', 'NICMS', MUTED), ('HFrEF', 'HFrEF', HF)]
    ys = [4.0, 3.0, 2.0]
    ax.axvline(0, color=INK, lw=0.5)
    ax.axvline(disc_c78, color=GREY, lw=0.6, ls=(0, (2, 1.5)), zorder=0)
    ax.axhline(1.25, color=GREY, lw=0.5, ls=(0, (2, 2)))

    def ymm(y):
        return E_TOP + (R2_BOT - E_TOP) * (4.6 - y) / 5.2
    for (k, lab, col), y in zip(rows, ys):
        r = wd.loc[k]
        ax.plot([r.c_lo, r.c_hi], [y, y], color=col, lw=1.0); ax.scatter(r.c, y, s=20, color=col, zorder=3, lw=0)
        ftxt(fx - 0.8, ymm(y), f'{lab}\n(n = {int(r.n)})', ha='right', va='center', color=col, fontsize=5.1, linespacing=1.05)
        ftxt(fx + fw + 1.0, ymm(y), f'{r.c:.2f}\n({r.c_lo:.2f} to {r.c_hi:.2f})', ha='left', va='center', color=col, fontsize=4.8, linespacing=1.05)
    y = 0.4
    ax.plot([wc.dc_lo, wc.dc_hi], [y, y], color=INK, lw=1.0); ax.scatter(wc.dc, y, s=20, marker='D', facecolor='white', edgecolor=INK, lw=0.8, zorder=3)
    ftxt(fx - 0.8, ymm(y), 'Δ HFrEF − NICMS', ha='right', va='center', color=INK, fontsize=5.1)
    ftxt(fx + fw + 1.0, ymm(y), f'{wc.dc:.2f}\n({wc.dc_lo:.2f} to {wc.dc_hi:.2f})'.replace('-', '−'), ha='left', va='center', color=INK, fontsize=4.8, linespacing=1.05)
    ax.top_label = ax.text(disc_c78, 4.55, 'PET/MRI\ndiscovery', fontsize=4.6, color=MUTED, ha='center', va='bottom', linespacing=1.0)
    ax.set_ylim(-0.6, 4.6); ax.set_yticks([]); ax.set_xlim(-2.6, 4.2); ax.set_xticks([-2, 0, 2, 4])
    ax.set_xlabel('Age effect along A, 41 → 68 y (c, SD)', labelpad=1); despine(ax, left=False)
    SRC['e_within_age'] = pd.concat([wd.reset_index(), pd.DataFrame([wc]), pd.DataFrame([dict(cohort='PET/MRI discovery', c=disc_c78)])])

    # ============================================================ f  two burdens: cumulative MACE by burden count
    tag(2, 2, 'f')
    gx, gw = COL[2] + 9, 46
    if F_MODE == 'bar':   # main: HR bars from the main Cox model (age + log BNP), MI pooled (07_mi_combined_hr.R)
        ax = axmm(gx, R2_TOP + 8, gw, R2_BOT - R2_TOP - 8); AX['f'] = ax
        star = lambda p: '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        fl = lambda v: (f'{v:.4f}' if round(v, 3) == 1.0 else f'{v:.3f}') if round(v, 2) == 1.0 else f'{v:.2f}'
        rows_ = [('age', 'Age +10 y', BLUE), ('bnp', 'log BNP +1 SD', ORANGE), ('both', 'Both', RED)]
        for y, (key, lab, col) in zip((2, 1, 0), rows_):
            r = chr_.loc[key]
            ax.barh(y, r.HR - 1, left=1, height=0.62, color=col, alpha=0.35, edgecolor=col, lw=0.8,
                    label=f'{lab}: {r.HR:.2f} ({fl(r.lo)}–{r.hi:.2f})')
            ax.errorbar(r.HR, y, xerr=[[r.HR - r.lo], [r.hi - r.HR]], fmt='none', ecolor=col, elinewidth=0.8, capsize=1.6, capthick=0.8)
            ax.text(r.hi * 1.06, y, star(r.P), va='center', ha='left', fontsize=6, color=INK, fontweight='bold')
        ax.axvline(1, color=INK, lw=0.8); ax.set_xscale('log'); ax.set_xlim(0.85, 12)
        ax.set_xticks([1, 2, 4, 8]); ax.set_xticklabels(['1', '2', '4', '8']); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_ylim(-0.6, 2.6); ax.set_yticks([]); despine(ax, left=False)
        ax.set_xlabel('Hazard ratio for MACE (95% CI)', labelpad=1)
        ax.legend(loc='upper left', bbox_to_anchor=(gx / W_MM, 1 - LEG_TOP / H_MM), bbox_transform=fig.transFigure, frameon=False, fontsize=4.8, handlelength=1.4, handleheight=0.9,
                  borderaxespad=0, labelspacing=0.3, title='HFrEF, Cox, MI (n = 122, 16 MACE)', title_fontsize=5)._legend_box.align = 'left'
    else:
        ry = R2_BOT - (3.9 if F_MODE == 'profile' else 9.6)   # y of the first numbers-at-risk row
        ax = axmm(gx, R2_TOP, gw, R2_BOT - R2_TOP - (6.3 if F_MODE == 'profile' else 11)); AX['f'] = ax
        bcol = {0: '#92A8C0', 1: ORANGE, 2: RED}
        tmax = 600
        blab = {0: '0 burdens', 1: '1 burden', 2: '2 burdens'}
        fl = lambda v: (f'{v:.4f}' if round(v, 3) == 1.0 else f'{v:.3f}') if round(v, 2) == 1.0 else f'{v:.2f}'   # bounds near 1 must not print as 1.00
        hr = lambda d, t: f'{d.loc[t, "HR"]:.2f} ({fl(d.loc[t, "lo"])}–{d.loc[t, "hi"]:.2f})'
        pv = lambda d, t: f'P = {d.loc[t, "P"]:.3f}'
        if F_MODE == 'profile':   # main: main Cox model (age + log BNP), pooled over 100 imputations, 4 profiles one model unit apart (06_mi_cox_profiles.R)
            rel = {(55, -0.5): 'ref.', (55, 0.5): f'×{mi.loc["b", "HR"]:.2f}', (65, -0.5): f'×{mi.loc["age10", "HR"]:.2f}',
                   (65, 0.5): f'×{mi.loc["age10", "HR"] * mi.loc["b", "HR"]:.2f}'}
            for (ag, bs) in ((65, 0.5), (65, -0.5), (55, 0.5), (55, -0.5)):
                k = prof[(prof.age == ag) & (prof.bnp_sd == bs) & (prof.time <= tmax)].sort_values('time')
                ax.step(k.time, k.cum_mace, where='post', color=RED if bs > 0 else BLUE, ls='-' if ag == 65 else (0, (2.5, 1.5)), lw=1.1,
                        label=f'{ag} y, BNP {k.BNP_pgml.iloc[0]:.0f} pg/mL ({rel[(ag, bs)]})')
            ax.set_ylim(-0.005, 0.45); ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
            ax.text(0.02, 0.70, f'Cox, MI (n = 122, 16 events)\nage /10 y {hr(mi, "age10")}, {pv(mi, "age10")}\nlog BNP /SD {hr(mi, "b")}, {pv(mi, "b")}'
                    f'\nper burden {hr(mi, "burden")}, {pv(mi, "burden")}', transform=ax.transAxes, fontsize=4.7, ha='left', va='top', linespacing=1.2)
            for t in (0, 200, 400, 600):
                ftxt(gx + gw * t / tmax, ry, str(int(crk.set_index('time').loc[t, 'n_risk'])), ha='center', color=MUTED, fontsize=4.8)
        else:
            for b in (0, 1, 2):
                if F_MODE == 'cox':   # alternate: Cox-predicted cumulative MACE (burden model, pooled over 100 imputations); CI in source data, not drawn
                    k = coxc[(coxc.burden == b) & (coxc.time <= tmax)].sort_values('time')
                else:                 # alternate: KM cumulative MACE averaged over 100 imputations; stop when mean number at risk < 5
                    k = km[(km.burden == b) & (km.n_risk_mean >= 5) & (km.time <= tmax)].sort_values('time')
                ax.step(k.time, k.cum_mace, where='post', color=bcol[b], lw=1.2, label=f'{blab[b]} (n ≈ {rates.loc[b, "n"]:.0f})')
            ax.set_ylim(-0.01, 0.62); ax.set_yticks([0, 0.2, 0.4, 0.6])
            ax.text(1.0, 1.0, f'Cox, MI (n = 122)\nage /10 y {hr(mi, "age10")}\nlog BNP /SD {hr(mi, "b")}\nper burden {hr(mi, "burden")}',
                    transform=ax.transAxes, fontsize=4.7, ha='right', va='top', linespacing=1.2)
            for k_, b in enumerate((0, 1, 2)):
                for t in (0, 200, 400, 600):
                    nn = rk[(rk.burden == b) & (rk.time == t)].n_risk
                    ftxt(gx + gw * t / tmax, ry + k_ * 2.7, str(int(nn.iloc[0])) if len(nn) else '0', ha='center', color=bcol[b], fontsize=4.8)
        ax.set_xlim(0, tmax); ax.set_xticks([0, 200, 400, 600]); ax.set_xticklabels([])
        ax.set_ylabel('Cumulative MACE (Cox)' if F_MODE != 'km' else 'Cumulative MACE', labelpad=1); despine(ax)
        ax.legend(loc='upper left', frameon=False, fontsize=4.8, handlelength=1.8, borderaxespad=0.1, labelspacing=0.25)
        ftxt(gx - 3.0, ry, 'at risk', ha='right', fontsize=4.7)
        axx = axmm(gx, R2_BOT, gw, 0.01); axx.set_xlim(0, tmax); axx.set_yticks([]); axx.set_xticks([0, 200, 400, 600])
        despine(axx, left=False); axx.set_xlabel('Days since PET (HFrEF, n = 122)', labelpad=1)
    SRC['f_hr_bars_mi'] = chr_.reset_index(); SRC['f_cox_profiles_mi'] = prof; SRC['f_cohort_risk'] = crk; SRC['f_cox_curves_mi'] = coxc; SRC['f_km_mi_mean'] = km; SRC['f_risk_mi_mean'] = rk; SRC['f_rates_mi'] = rates.reset_index(); SRC['f_cox'] = pd.concat([mi.reset_index().assign(model='MI, m = 100 (main)'), cox.reset_index(), pd.DataFrame([bcox])])

    return mf, AX


mf, AX = build()
if F_MODE != 'bar':
    for ext in ('pdf', 'png'):
        mf.fig.savefig(OUT / 'qc' / f'Figure5_f_{F_MODE}_alternate.{ext}', dpi=450)
    raise SystemExit
for ext in ('pdf', 'png'):
    mf.fig.savefig(OUT / f'Figure5.{ext}', dpi=450)
mf.fig.savefig(OUT / 'qc' / 'Figure5_50pct.png', dpi=225)
rows = []
for k, a in AX.items():
    bb = a.get_position()
    rows.append(dict(figure='Figure5_v2', axes=k, x_mm=bb.x0 * W_MM, top_mm=(1 - bb.y1) * H_MM, bottom_mm=(1 - bb.y0) * H_MM, w_mm=bb.width * W_MM))
pd.DataFrame(rows).to_csv(RES / 'figure5_bbox.csv', index=False)
with pd.ExcelWriter(OUT / 'Figure5_source_data.xlsx') as xw:
    for k, d in SRC.items():
        d.to_excel(xw, sheet_name=k[:31], index=False)
print('TG/HDL on A78: c', round(tg_c78, 3), '|D|', round(tg_n78, 3), 'cos', round(tg_c78 / tg_n78, 3), '; discovery c on A78', round(disc_c78, 3))
