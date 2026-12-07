"""
Figure 1  Inter-organ metabolic convergence and divergence with age (PET/MRI discovery,
PET/CT replication).  Layout 183 mm wide, Nature style, two rows:

    a  edge matrix (upper triangle, PET/MRI)   b  top-8 convergent / divergent edges   c  chord diagrams
    d  organ-level net direction               e  4 edge trajectories (2 x 2)          f  PET/MRI vs PET/CT

Edge effect = GAM age contrast  Δ_e = [f(P90 age) - f(P10 age)] / SD(W_e)  (41 vs 68 y in PET/MRI),
W_e = exp(-ED) of the organ pair, model W ~ s(age, cr, k=6) + sex + BMI (mgcv, REML).
Significance = BH-FDR q < 0.05 of the overall age smooth (105 tests).

Two modes, same drawing code:
  local   python make_figure1.py --mode local
          a_MRI / a_CT from R5 source data; q < 0.05 read from the vector dots of
          edge_figures_gam/A_gam_contrast_corrplot.pdf; panel e is a labelled SCHEMATIC.
  server  python make_figure1.py --mode server --gam-run /path/age_effects_gam_<runid> \
                                 --age-axis /path/Supp_S3_age_axis.csv [--chord-rule q|q_ci]
          a_MRI and q from edge_age_effects_gam.csv; panel e from gam_predictions.csv and
          gam_adjusted_points.csv; a_CT from the R5 age-axis table.
Outputs (next to this script): Figure1.pdf/.png, Fig1_source_*.csv, Fig1_stats.csv
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.patches import Rectangle, PathPatch, Circle
from matplotlib.path import Path as MPath
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
OUT = HERE          # set by --out
N_MRI, N_CT = 870, 220
MOCKUP = False
LOCAL_ROOT = Path(r"E:/A博士课题/13.器官代谢衰老/age")

ORGANS = ["brain", "spleen", "kidney", "liver", "stomach", "pancreas", "adrenal_glands",
          "lung", "thyroid_gland", "intestine", "heart", "subcutaneous_fat", "torso_fat",
          "skeletal_muscle", "vertebrae"]
LABEL = {"brain": "Brain", "spleen": "Spleen", "kidney": "Kidney", "liver": "Liver",
         "stomach": "Stomach", "pancreas": "Pancreas", "adrenal_glands": "Adrenal glands",
         "lung": "Lung", "thyroid_gland": "Thyroid", "intestine": "Intestine",
         "heart": "Heart", "subcutaneous_fat": "Subcutaneous fat", "torso_fat": "Torso fat",
         "skeletal_muscle": "Skeletal muscle", "vertebrae": "Vertebrae"}
SHORT = dict(LABEL, adrenal_glands="Adrenal", subcutaneous_fat="SC fat",
             skeletal_muscle="Muscle", torso_fat="Torso fat")
ALIAS = {"adrenal_gland": "adrenal_glands", "adrenals": "adrenal_glands",
         "kidneys": "kidney", "thyroid": "thyroid_gland", "muscle": "skeletal_muscle",
         "visceral_fat": "torso_fat", "subcutaneous_adipose": "subcutaneous_fat"}
E_EDGES = [("pancreas", "skeletal_muscle"), ("skeletal_muscle", "vertebrae"),
           ("spleen", "pancreas"), ("spleen", "vertebrae")]

RED, BLUE, GREY = "#B2182B", "#2166AC", "#BDBDBD"
INK, MUTED = "#222222", "#6B6B6B"

mpl.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 6.5,
    "axes.titlesize": 6.8, "axes.labelsize": 6.5, "xtick.labelsize": 6,
    "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.2,
    "ytick.major.size": 2.2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42, "svg.fonttype": "none",
})


def norm_name(s):
    s = str(s).strip().lower().replace(" ", "_").replace("-", "_")
    return ALIAS.get(s, s)


def key(a, b):
    return frozenset((norm_name(a), norm_name(b)))


def pretty(a, b):
    return f"{LABEL[a]}–{LABEL[b]}"


# ======================================================================= data
def read_q_dots(pdf_path):
    """q < 0.05 dots of the GAM corrplot (vector PDF) -> set of organ-pair keys."""
    import fitz
    order = ["vertebrae", "pancreas", "adrenal_glands", "stomach", "intestine", "torso_fat",
             "skeletal_muscle", "lung", "subcutaneous_fat", "brain", "thyroid_gland",
             "heart", "kidney", "spleen", "liver"]
    page = fitz.open(pdf_path)[0]
    x0, y0, step = 94.8, 145.1, 31.18
    sig = set()
    for d in page.get_drawings():
        r, fill = d["rect"], d.get("fill")
        if (fill is None or max(fill) > 0.05 or not (1 < r.width < 6)
                or abs(r.width - r.height) > 0.5):
            continue
        j = ((r.x0 + r.x1) / 2 - x0) / step
        i = ((r.y0 + r.y1) / 2 - y0) / step
        if (abs(j - round(j)) < 0.08 and abs(i - round(i)) < 0.08
                and 0 <= round(i) < round(j) < 15):
            sig.add(key(order[round(i)], order[round(j)]))
    return sig


def load(args):
    axis = pd.read_csv(args.age_axis)
    axis["key"] = [key(*e.split("__")) for e in axis.edge_id]
    traj = None
    if args.mode == "local":
        sig = read_q_dots(args.corrplot)
        axis["q_sig"] = axis.key.isin(sig)
        axis["chord_sig"] = axis.q_sig
        axis["q_age"] = np.nan
    else:
        run = Path(args.gam_run)
        tab = pd.read_csv(run / "edge_age_effects_gam.csv")
        tab["key"] = [key(a, b) for a, b in zip(tab.roi_i, tab.roi_j)]
        unknown = {o for k in tab.key for o in k} - set(ORGANS)
        if unknown:
            raise KeyError(f"organ names not recognised: {unknown}; extend ALIAS")
        m = axis.merge(tab[["key", "edge_index", "delta_std", "delta_ci_low",
                            "delta_ci_high", "q_age", "edf", "status"]],
                       on="key", how="left", validate="one_to_one")
        if m.delta_std.isna().any():
            raise ValueError("edges missing in GAM table: " + ", ".join(m.edge_id[m.delta_std.isna()]))
        dev = (m.a_MRI - m.delta_std).abs().max()
        print(f"[check] max |a_MRI(R5 axis) - delta_std(GAM run)| = {dev:.2e}")
        if dev > 1e-3:
            print("[warn] R5 axis and GAM run differ; panels use the GAM run (delta_std)")
        m["a_MRI"] = m.delta_std
        m["q_sig"] = m.status.eq("ok") & m.q_age.lt(0.05)
        ci_ex0 = (m.delta_ci_low > 0) | (m.delta_ci_high < 0)
        m["chord_sig"] = m.q_sig & (ci_ex0 if args.chord_rule == "q_ci" else True)
        axis = m
        cur = pd.read_csv(run / "gam_predictions.csv")
        pts = pd.read_csv(run / "gam_adjusted_points.csv", dtype={"PID": str})
        traj = (cur, pts)
    axis[["o1", "o2"]] = [sorted(k, key=ORGANS.index) for k in axis.key]
    return axis.reset_index(drop=True), traj


# ======================================================================= helpers
W_MM, H_MM = 183, 159


def axmm(fig, x, y, w, h, **kw):
    return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM], **kw)


def tag(fig, x, y, letter):
    fig.text(x / W_MM, 1 - y / H_MM, letter, fontsize=8, fontweight="bold", va="top")


def despine(ax, left=True, bottom=True):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)


def lollipop(ax, values, labels, colors):
    y = np.arange(len(values))
    ax.hlines(y, 0, values, color=colors, lw=1.2, alpha=0.5)
    ax.scatter(values, y, s=13, color=colors, lw=0, zorder=3)
    ax.axvline(0, color=INK, lw=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    despine(ax, left=False)
    return y


# ======================================================================= figure
def draw(edges, traj, mode, chord_rule):
    long = pd.concat([edges.rename(columns={"o1": "organ"}), edges.rename(columns={"o2": "organ"})])
    organ = long.groupby("organ").agg(a_MRI=("a_MRI", "mean"), a_CT=("a_CT", "mean"),
                                      n_sig=("q_sig", "sum")).sort_values("a_MRI", ascending=False)
    ORDER = list(organ.index)
    n_conv = int((edges.q_sig & (edges.a_MRI > 0)).sum())
    n_div = int((edges.q_sig & (edges.a_MRI < 0)).sum())

    # replication statistics
    idx = {o: i for i, o in enumerate(ORDER)}
    M_ct = np.zeros((15, 15)); M_mri = np.zeros((15, 15))
    for r in edges.itertuples():
        i, j = idx[r.o1], idx[r.o2]
        M_ct[i, j] = M_ct[j, i] = r.a_CT
        M_mri[i, j] = M_mri[j, i] = r.a_MRI
    iu = np.triu_indices(15, 1)
    rho = spearmanr(M_mri[iu], M_ct[iu]).statistic
    rng = np.random.default_rng(20261116)
    null = np.array([spearmanr(M_mri[iu], M_ct[np.ix_(p, p)][iu]).statistic
                     for p in (rng.permutation(15) for _ in range(10000))])
    p_qap = (1 + np.sum(null >= rho)) / (1 + null.size)
    ss = edges[edges.q_sig]
    n_same = int((np.sign(ss.a_MRI) == np.sign(ss.a_CT)).sum())
    rho_org = spearmanr(organ.a_MRI, organ.a_CT).statistic
    top4 = edges.reindex(edges.a_MRI.abs().sort_values(ascending=False).index).head(4)
    stats = dict(n_sig=len(ss), n_convergent=n_conv, n_divergent=n_div,
                 n_chord_convergent=int((edges.chord_sig & (edges.a_MRI > 0)).sum()),
                 n_chord_divergent=int((edges.chord_sig & (edges.a_MRI < 0)).sum()),
                 chord_rule=chord_rule, spearman_rho=rho, qap_p=p_qap,
                 same_sign=f"{n_same}/{len(ss)}", organ_rho=rho_org,
                 top4_by_abs=";".join(top4.edge_id))

    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))

    # ------------------------------------------------------------ a  matrix
    tag(fig, 1, 2, "a")
    ax = axmm(fig, 21, 20, 52, 52)
    vmax = 0.75
    nrm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
    cmap = mpl.colormaps["RdBu_r"]
    for r in edges.itertuples():
        i, j = sorted((idx[r.o1], idx[r.o2]))       # row i, column j (j > i)
        ax.add_patch(Rectangle((j - 1, i), 1, 1, fc=cmap(nrm(r.a_MRI)), ec="white", lw=0.45))
        if r.q_sig:
            ax.plot(j - 0.5, i + 0.5, "o", ms=1.5, color="black", mew=0)
    ax.set_xlim(0, 14); ax.set_ylim(14, 0); ax.set_aspect("equal")
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(14) + 0.5)
    ax.set_xticklabels([LABEL[o] for o in ORDER[1:]], rotation=55, ha="left",
                       rotation_mode="anchor", fontsize=5.6)
    ax.set_yticks(np.arange(14) + 0.5)
    ax.set_yticklabels([LABEL[o] for o in ORDER[:-1]], fontsize=5.6)
    ax.tick_params(length=0, pad=1)
    for sp in ax.spines.values():
        sp.set_visible(False)
    tr = ax.transAxes
    ax.text(0.04, 0.47, f"PET/MRI, n = {N_MRI}", fontsize=5.8, fontweight="bold", transform=tr)
    ax.plot([0.055], [0.40], "o", ms=1.8, color="black", transform=tr)
    ax.text(0.085, 0.40, "q < 0.05 (age smooth, BH)", fontsize=5.4, va="center", transform=tr)
    ax.text(0.04, 0.335, "Δ (SD), age 68 vs 41 y", fontsize=5.4, transform=tr)
    ax.text(0.04, 0.29, "(P90 vs P10 of PET/MRI age)", fontsize=5.0, color=MUTED, transform=tr)
    cax = ax.inset_axes([0.04, 0.24, 0.42, 0.032])
    cb = fig.colorbar(mpl.cm.ScalarMappable(nrm, cmap), cax=cax, orientation="horizontal",
                      ticks=[-0.6, 0, 0.6])
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=5.3, length=1.8, pad=1)
    ax.text(0.04, 0.135, "less similar", color=BLUE, fontsize=5.2, transform=tr)
    ax.text(0.46, 0.135, "more similar", color=RED, fontsize=5.2, ha="right", transform=tr)

    # ------------------------------------------------------------ b  top edges
    tag(fig, 77, 2, "b")
    ax = axmm(fig, 108, 10, 26, 62)
    k = 8
    top = pd.concat([edges[edges.q_sig].nsmallest(k, "a_MRI"),
                     edges[edges.q_sig].nlargest(k, "a_MRI")]).sort_values("a_MRI")
    cols = np.where(top.a_MRI > 0, RED, BLUE)
    y = lollipop(ax, top.a_MRI.to_numpy(), [pretty(a, b) for a, b in zip(top.o1, top.o2)], cols)
    ax.axhline(k - 0.5, color=GREY, lw=0.5, ls=(0, (2, 2)))
    ax.set_ylim(-0.7, 2 * k - 0.3)
    ax.set_xlim(-0.8, 0.8); ax.set_xticks([-0.5, 0, 0.5])
    ax.set_xlabel("Age contrast Δ (SD)")
    ax.text(-0.78, 2 * k - 1, "Convergent", color=RED, fontsize=6, ha="left", va="center",
            fontweight="bold")
    ax.text(0.78, 0, "Divergent", color=BLUE, fontsize=6, ha="right", va="center",
            fontweight="bold")

    # ------------------------------------------------------------ c  chords
    tag(fig, 135, 2, "c")
    for row, (sign, col, cmapname, title) in enumerate(
            [(1, RED, "Reds", "Convergent"), (-1, BLUE, "Blues", "Divergent")]):
        sub = edges[edges.chord_sig & (np.sign(edges.a_MRI) == sign)]
        ax = axmm(fig, 138, 6 + row * 39, 44, 37)
        chord(ax, sub, ORDER, mpl.colormaps[cmapname], col)
        ax.set_title(f"{title} ({len(sub)} edges)", color=col, fontsize=6.3,
                     fontweight="bold", pad=0)

    # ------------------------------------------------------------ d  organ direction
    tag(fig, 1, 88, "d")
    ax = axmm(fig, 21, 96, 26, 52)
    o = organ.iloc[::-1]
    lollipop(ax, o.a_MRI.to_numpy(), [LABEL[x] for x in o.index],
             np.where(o.a_MRI > 0, RED, BLUE))
    ax.set_ylim(-0.7, 15.4)
    lim = np.ceil(o.a_MRI.abs().max() / 0.05) * 0.05 + 0.02
    ax.set_xlim(-lim, lim); ax.set_xticks([-0.1, 0, 0.1])
    ax.set_xlabel("Mean Δ of the organ's 14 edges (SD)")
    ax.text(lim, 14.95, "converges →", color=RED, fontsize=5.6, ha="right", va="center")
    ax.text(-lim, 14.95, "← diverges", color=BLUE, fontsize=5.6, ha="left", va="center")

    # ------------------------------------------------------------ e  trajectories
    tag(fig, 52, 88, "e")
    e_src = []
    for n, (a, b) in enumerate(E_EDGES):
        r = edges[edges.key == key(a, b)].iloc[0]
        col = RED if r.a_MRI > 0 else BLUE
        ax = axmm(fig, 62 + (n % 2) * 30, 96 + (n // 2) * 31, 24, 21)
        e_src.append(trajectory(ax, r, col, traj, mode))
        ax.set_title(pretty(a, b), fontsize=6.2, pad=1.5, color=col)
        if n // 2 == 1:
            ax.set_xlabel("Age (years)")
        else:
            ax.set_xticklabels([])
        if n % 2 == 0:
            ax.set_ylabel("Adjusted W" if mode == "server" else "W (SD, schematic)",
                          labelpad=1)
    if mode == "local":
        fig.text(89 / W_MM, 1 - 92.5 / H_MM, "SCHEMATIC — server run draws the real points & GAM fit",
                 fontsize=5.4, color="#C0392B", ha="center", va="bottom")

    # ------------------------------------------------------------ f  replication
    tag(fig, 118, 88, "f")
    ax = axmm(fig, 130, 96, 51, 52)                  # same top and bottom (96-148 mm) as d and e; ~square
    lim = (-0.85, 0.95)
    ax.axhline(0, color=GREY, lw=0.5, zorder=0); ax.axvline(0, color=GREY, lw=0.5, zorder=0)
    ax.plot(lim, lim, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ns = edges[~edges.q_sig]
    ax.scatter(ns.a_MRI, ns.a_CT, s=7, color=GREY, lw=0)
    ax.scatter(ss.a_MRI, ss.a_CT, s=10, lw=0.3, edgecolor="white",
               color=np.where(ss.a_MRI > 0, RED, BLUE), zorder=3)
    for a, b in E_EDGES:
        r = edges[edges.key == key(a, b)].iloc[0]
        ax.scatter(r.a_MRI, r.a_CT, s=22, facecolor="none", edgecolor=INK, lw=0.6, zorder=4)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xticks([-0.5, 0, 0.5]); ax.set_yticks([-0.5, 0, 0.5])
    ax.set_xlabel(f"PET/MRI Δ (SD), n = {N_MRI}")
    ax.set_ylabel(f"PET/CT Δ (SD), n = {N_CT}", labelpad=1)
    despine(ax)
    ax.text(-0.82, 0.92,
            f"ρ = {rho:.2f}\nQAP P {'< 0.001' if p_qap < 0.001 else '= %.3f' % p_qap}\n"
            f"same sign {n_same}/{len(ss)}", fontsize=5.8, va="top", linespacing=1.3)
    # no footnote under f (colour key, open circles, identity line and organ-level rho go in the legend)

    if MOCKUP:
        fig.text(0.01, 0.003, "SCHEMATIC — layout/style preview; final numbers come from the server E7 run",
                 ha="left", va="bottom", fontsize=6, color="#C0392B")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"Figure1.{ext}", dpi=450)
    edges.drop(columns=["key", "o1", "o2"]).to_csv(OUT / "Fig1_source_edges.csv", index=False)
    organ.to_csv(OUT / "Fig1_source_organs.csv")
    pd.DataFrame(e_src).to_csv(OUT / "Fig1_source_panel_e.csv", index=False)
    pd.Series(stats).to_csv(OUT / "Fig1_stats.csv", header=["value"])
    print(pd.Series(stats).to_string())


def chord(ax, sub, order, cmap, col):
    n = len(order)
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    R = 1.0
    pos = {o: np.array([R * np.cos(t), R * np.sin(t)]) for o, t in zip(order, ang)}
    ax.add_patch(Circle((0, 0), R, fill=False, lw=1.6, color=col, alpha=0.18))
    nrm = Normalize(0, 0.75)
    for r in sub.reindex(sub.a_MRI.abs().sort_values().index).itertuples():
        p1, p2 = pos[r.o1], pos[r.o2]
        ctrl = (p1 + p2) / 2 * 0.15
        path = MPath([p1, ctrl, p2], [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3])
        v = abs(r.a_MRI)
        ax.add_patch(PathPatch(path, fc="none", ec=cmap(0.25 + 0.75 * nrm(v)),
                               lw=0.35 + 2.4 * nrm(v), capstyle="round", alpha=0.9))
    deg = pd.concat([sub.o1, sub.o2]).value_counts()
    for o, t in zip(order, ang):
        d = int(deg.get(o, 0))
        ax.add_patch(Circle(pos[o], 0.075, fc=col if d else "white", ec=col, lw=0.6,
                            zorder=5))
        lx, ly = 1.17 * np.cos(t), 1.17 * np.sin(t)
        ha = "left" if np.cos(t) > 0.2 else "right" if np.cos(t) < -0.2 else "center"
        va = "bottom" if np.sin(t) > 0.8 else "top" if np.sin(t) < -0.8 else "center"
        ax.text(lx, ly, SHORT[o], fontsize=5.1, ha=ha, va=va, color=INK if d else MUTED)
    ax.set_xlim(-1.75, 1.75); ax.set_ylim(-1.32, 1.45)
    ax.set_aspect("equal"); ax.axis("off")


def trajectory(ax, r, col, traj, mode):
    lo_age, hi_age = 41, 68
    if mode == "server":
        cur, pts = traj
        p = cur[cur.edge_index == r.edge_index]
        s = pts[pts.edge_index == r.edge_index]
        ax.scatter(s.age, s.adjusted, s=1.6, color=col, alpha=0.2, lw=0, rasterized=True)
        ax.fill_between(p.age, p.ci_low, p.ci_high, color=col, alpha=0.2, lw=0)
        ax.plot(p.age, p.predicted, color=col, lw=1.3)
        lo, hi = np.nanpercentile(s.adjusted, [1, 99])
        pad = 0.12 * (hi - lo)
        ax.set_ylim(lo - pad, hi + 3.2 * pad)
        q_txt = "q < 0.0001" if r.q_age < 1e-4 else f"q = {r.q_age:.2g}"
        n_out = int(((s.adjusted < lo - pad) | (s.adjusted > hi + 3.2 * pad)).sum())
    else:  # schematic: smooth curve whose 41->68 y change equals the observed Δ (SD units)
        ages = np.linspace(20, 88, 200)
        f = r.a_MRI * (1 / (1 + np.exp(-(ages - 55) / 9)))
        f = f - f[np.argmin(abs(ages - lo_age))]
        f = f / (f[np.argmin(abs(ages - hi_age))] or 1) * r.a_MRI
        ax.fill_between(ages, f - 0.12, f + 0.12, color=col, alpha=0.15, lw=0)
        ax.plot(ages, f, color=col, lw=1.3)
        ax.set_ylim(min(f.min(), 0) - 0.35, max(f.max(), 0) + 0.55)
        q_txt, n_out = "q < 0.05", 0
    for x, q in ((lo_age, "P10"), (hi_age, "P90")):
        ax.axvline(x, color=MUTED, lw=0.4, ls=(0, (2, 2)), zorder=0)
        ax.text(x, 0.015, q, transform=ax.get_xaxis_transform(), fontsize=4.6, color=MUTED,
                ha="center", va="bottom", zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.9))
    ax.set_xlim(20, 88); ax.set_xticks([20, 40, 60, 80])
    ax.text(0.04, 0.96, f"Δ = {r.a_MRI:+.2f} SD, {q_txt}", transform=ax.transAxes,
            fontsize=5.4, va="top")
    despine(ax)
    return dict(edge=f"{r.o1}__{r.o2}", delta=r.a_MRI, q_age=r.q_age, mode=mode,
                n_points_outside_axis=n_out)


# ======================================================================= main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["local", "server"], default="local")
    ap.add_argument("--gam-run", help="server: age_effects_gam_<runid> directory")
    ap.add_argument("--age-axis", default=str(LOCAL_ROOT / "R5_BMI/08_source_data/Supp_S3_age_axis.csv"))
    ap.add_argument("--corrplot", default=str(LOCAL_ROOT / "edge_figures_gam/A_gam_contrast_corrplot.pdf"))
    ap.add_argument("--chord-rule", choices=["q", "q_ci"], default="q",
                    help="q: q<0.05 (same edges as dots in a); q_ci: also contrast 95%% CI excludes 0")
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--n-ct", type=int, default=220)
    ap.add_argument("--mockup", action="store_true")
    args = ap.parse_args()
    OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
    N_CT, MOCKUP = args.n_ct, args.mockup
    if args.mode == "server" and not args.gam_run:
        ap.error("--gam-run is required in server mode")
    edges, traj = load(args)
    if traj is not None:
        N_MRI = traj[1].PID.nunique()
    draw(edges, traj, args.mode, args.chord_rule)
