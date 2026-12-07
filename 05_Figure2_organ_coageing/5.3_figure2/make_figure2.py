"""
Figure 2  Organs age asynchronously, but within a person their deviations are coupled
(residual co-ageing).  Same visual system as Figure 1 (183 mm, Nature style).

    a  individual residual profiles: 740 people x 15 organs, ordered by mean residual
    b  residual co-ageing matrix (upper triangle), dots = permutation BH q < 0.05
    c  organ participation: mean co-ageing r with the other 14 organs
    d  mean organ trajectories (GAM, z-scored within organ): organs age on different schedules
    e  co-ageing vs trajectory-shape similarity of each organ pair: coupling is not shared timing
    f  PET/MRI vs PET/CT replication of the 105 co-ageing r

Organ score = mean energy distance to the frozen young reference (< 45 y); residual = score minus
GAM fit  score ~ s(age, cr, k=6) + sex + BMI  in the non-reference cohort (PET/MRI n = 740).
Co-ageing r = correlation of two organs' residuals across people (--corr pearson | spearman).
Null: each organ's residuals permuted within sex x age-decade x BMI-half blocks
(permutation_blocks.csv), 4999 permutations, two-sided, BH over 105 pairs.

Inputs (a co-ageing run directory, e.g. coaging_<hash>/):
    organ_gam_residuals.csv, organ_gam_predictions.csv, permutation_blocks.csv,
    trajectory_similarity_descriptive.csv
PET/CT (panel f):
    --ct-run DIR      PET/CT co-ageing run dir with the same files (preferred; works for both
                      correlation types)
    otherwise, for --corr pearson only, PET/CT r are read from the vector PDF
    PETCT/figures_mas_one_side/Supplement_coaging_replication.pdf (points matched to pairs
    by their PET/MRI x-coordinate); for spearman without --ct-run panel f is a placeholder.

Usage
    python make_figure2.py                    # Spearman (primary)  -> Figure2.pdf
    python make_figure2.py --corr pearson     # supplement          -> Figure2_pearson.pdf
    python make_figure2.py --mri-run <E7 PETMRI dir> --ct-run <PETCT_scanner dir>
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
OUT = HERE          # set by --out
MOCKUP = False
EXCL_Z = None       # --exclude-extreme: drop subjects with any organ |z| above this (local approximation of E7)
LOCAL = Path(r"E:/A博士课题/13.器官代谢衰老/age")
ORGANS = ["brain", "spleen", "kidney", "liver", "stomach", "pancreas", "adrenal_glands",
          "lung", "thyroid_gland", "intestine", "heart", "subcutaneous_fat", "torso_fat",
          "skeletal_muscle", "vertebrae"]
LABEL = {"brain": "Brain", "spleen": "Spleen", "kidney": "Kidney", "liver": "Liver",
         "stomach": "Stomach", "pancreas": "Pancreas", "adrenal_glands": "Adrenal glands",
         "lung": "Lung", "thyroid_gland": "Thyroid", "intestine": "Intestine",
         "heart": "Heart", "subcutaneous_fat": "Subcutaneous fat", "torso_fat": "Torso fat",
         "skeletal_muscle": "Skeletal muscle", "vertebrae": "Vertebrae"}

RED, BLUE, GREY = "#B2182B", "#2166AC", "#BDBDBD"
ORANGE, PURPLE = RED, BLUE
INK, MUTED = "#222222", "#6B6B6B"
CMAP = mpl.colormaps["RdBu_r"]

mpl.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 6.5,
    "axes.titlesize": 6.8, "axes.labelsize": 6.5, "xtick.labelsize": 6,
    "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.2,
    "ytick.major.size": 2.2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42, "svg.fonttype": "none",
})
IU = np.triu_indices(15, 1)
AGE_MAX = 80        # panel d: trajectories shown up to 80 y (12 participants are older)


# ======================================================================= statistics
def coaging(run, corr, n_perm=4999, seed=20260917):
    """Residual correlation matrix and stratified-permutation BH q for one cohort."""
    run = Path(run)
    R = pd.read_csv(run / "organ_gam_residuals.csv", dtype={"PID": str}).set_index("PID")[ORGANS]
    if EXCL_Z is not None:
        z = (R - R.mean()) / R.std()
        keep = z.abs().max(axis=1) <= EXCL_Z
        print(f"[exclude-extreme] {run.name}: dropped {int((~keep).sum())} subjects with |z| > {EXCL_Z}")
        R = R[keep]
    blocks = pd.read_csv(run / "permutation_blocks.csv", dtype={"PID": str}).set_index("PID").block
    blocks = blocks.reindex(R.index)
    if blocks.isna().any():
        raise ValueError("PIDs without permutation block")
    X = R.rank().to_numpy() if corr == "spearman" else R.to_numpy(float)
    X = (X - X.mean(0)) / X.std(0, ddof=1)
    n = len(X)
    C = X.T @ X / (n - 1)
    obs = C[IU]
    groups = [np.flatnonzero(blocks.to_numpy() == b) for b in pd.unique(blocks)]
    rng = np.random.default_rng(seed)
    exceed = np.zeros(len(obs))
    Xp = X.copy()
    for _ in range(n_perm):
        for j in range(15):
            col = X[:, j].copy()
            for g in groups:
                col[g] = col[g][rng.permutation(len(g))]
            Xp[:, j] = col
        exceed += np.abs((Xp.T @ Xp / (n - 1))[IU]) >= np.abs(obs) - 1e-12
    p = (1 + exceed) / (1 + n_perm)
    order = np.argsort(p)
    q = np.empty_like(p)
    q[order] = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    q = np.minimum(q, 1)
    pairs = pd.DataFrame({"o1": [ORGANS[i] for i in IU[0]], "o2": [ORGANS[j] for j in IU[1]],
                          "r": obs, "p_perm": p, "q": q})
    return R, pd.DataFrame(C, index=ORGANS, columns=ORGANS), pairs


def petct_from_pdf(pdf, mri_pairs):
    """Pearson PET/CT r per pair from the vector replication scatter (x matched to PET/MRI r)."""
    import fitz
    from scipy.optimize import linear_sum_assignment
    page = fitz.open(pdf)[0]
    words = page.get_text("words")
    pts = []
    for d in page.get_drawings():
        f, r = d.get("fill"), d["rect"]
        if f and 0.2 < f[0] < 0.6 and f[2] > f[0] + 0.15 and 2 < r.width < 20 and abs(r.width - r.height) < 0.6:
            pts.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    pts = np.array(pts)

    def ticks(axis):
        out = []
        for w in words:
            try:
                v = float(w[4].replace("−", "-"))
            except ValueError:
                continue
            cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
            out.append((v, cx, cy))
        t = pd.DataFrame(out, columns=["v", "x", "y"])
        if axis == "x":   # bottom row of numbers
            t = t[abs(t.y - t.y.max()) < 2]
            return np.polyfit(t.x, t.v, 1)
        t = t[abs(t.x - t.x.min()) < 6]
        return np.polyfit(t.y, t.v, 1)
    fx, fy = ticks("x"), ticks("y")
    px, py = np.polyval(fx, pts[:, 0]), np.polyval(fy, pts[:, 1])
    if len(px) != 105:
        raise ValueError(f"expected 105 points in PET/CT PDF, found {len(px)}")
    cost = np.abs(mri_pairs.r.to_numpy()[:, None] - px[None, :])
    ri, ci = linear_sum_assignment(cost)
    out = mri_pairs[["o1", "o2"]].copy()
    out["r_ct"] = np.nan
    out.loc[out.index[ri], "r_ct"] = py[ci]
    print(f"[pdf] PET/CT points matched; max |x - PET/MRI r| = {cost[ri, ci].max():.4f}")
    return out


# ======================================================================= helpers
W_MM, H_MM = 183, 158


def axmm(fig, x, y, w, h):
    return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])


def tag(fig, x, y, letter):
    fig.text(x / W_MM, 1 - y / H_MM, letter, fontsize=8, fontweight="bold", va="top")


def despine(ax, left=True):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_visible(left)


def place_labels(ax, items, pts, avoid=(), fontsize=5.1):
    """Place annotation labels where they cover the fewest data points.
    items: [(text, x, y)] in data units; pts: (n, 2) data coords of all plotted points;
    avoid: matplotlib artists whose boxes must not be covered (e.g. statistics text)."""
    fig = ax.figure
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    P = ax.transData.transform(np.asarray(pts, float))
    abox = ax.get_window_extent(rnd)
    taken = [a.get_window_extent(rnd).expanded(1.05, 1.15) for a in avoid]
    segs = []                                  # leader lines already drawn (display coords)
    def hits(seg, box):                        # does a leader segment pass through a box?
        (ax_, ay_), (bx_, by_) = seg
        tt = np.linspace(0.08, 0.92, 40)
        return bool(np.any((ax_ + tt * (bx_ - ax_) > box.x0) & (ax_ + tt * (bx_ - ax_) < box.x1)
                           & (ay_ + tt * (by_ - ay_) > box.y0) & (ay_ + tt * (by_ - ay_) < box.y1)))
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    sx, sy = x1 - x0, y1 - y0
    cands = [(dx * sx, dy * sy) for dy in (0.0, 0.05, -0.05, 0.10, -0.10, 0.15, -0.15, 0.20, -0.20, 0.25, -0.25, 0.30, 0.35)
             for dx in (0.04, -0.04, 0.08, -0.08, 0.12, -0.12, 0.18, -0.18, 0.26, -0.26, 0.34, -0.34)]
    pt_r = 4.0 * fig.dpi / 72                  # ~marker radius + margin, in display px
    for text, x, y in items:
        best = None
        for dx, dy in cands:
            t = ax.text(x + dx, y + dy, text, fontsize=fontsize, va="center",
                        ha="left" if dx > 0 else "right")
            bb = t.get_window_extent(rnd).expanded(1.10, 1.45)    # margin so labels do not touch markers
            t.remove()
            inside = abox.x0 <= bb.x0 and bb.x1 <= abox.x1 and abox.y0 <= bb.y0 and bb.y1 <= abox.y1
            n_pts = int(((P[:, 0] > bb.x0 - pt_r) & (P[:, 0] < bb.x1 + pt_r)       # marker disc touches the box
                         & (P[:, 1] > bb.y0 - pt_r) & (P[:, 1] < bb.y1 + pt_r)).sum())
            seg = (tuple(ax.transData.transform((x, y))), tuple(ax.transData.transform((x + dx, y + dy))))
            cross = sum(hits(seg, o) for o in taken) + sum(hits(g, bb) for g in segs)
            (sx0, sy0), (sx1, sy1) = seg       # leader must not graze other points (else it looks like it points at them)
            vx, vy = sx1 - sx0, sy1 - sy0
            tproj = np.clip(((P[:, 0] - sx0) * vx + (P[:, 1] - sy0) * vy) / max(vx * vx + vy * vy, 1e-9), 0, 1)
            dseg = np.hypot(P[:, 0] - (sx0 + tproj * vx), P[:, 1] - (sy0 + tproj * vy))
            near = int(((dseg < pt_r) & (np.hypot(P[:, 0] - sx0, P[:, 1] - sy0) > 1.0)).sum())  # all points but the labelled one
            score = (0 if inside else 1000) + 100 * sum(bb.overlaps(o) for o in taken) + 100 * cross + 10 * n_pts + 10 * near
            key = (score, abs(dx) / sx + abs(dy) / sy)
            if best is None or key < best[0]:
                best = (key, dx, dy, bb, seg)
        _, dx, dy, bb, seg = best
        ax.annotate(text, (x, y), xytext=(x + dx, y + dy), fontsize=fontsize, va="center",
                    ha="left" if dx > 0 else "right", zorder=6,
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.75),
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=MUTED, shrinkB=1.5))
        taken.append(bb); segs.append(seg)


def hcbar(fig, ax, rect, norm, ticks, label):
    cax = ax.inset_axes(rect)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm, CMAP), cax=cax, orientation="horizontal",
                      ticks=ticks)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5.3, length=1.8, pad=1)
    cb.set_label(label, fontsize=5.6, labelpad=1.5)


# ======================================================================= figure
def main(a):
    mri = Path(a.mri_run)
    R, C, pairs = coaging(mri, a.corr)
    sym = "ρ" if a.corr == "spearman" else "r"
    part = pd.Series({o: C.loc[o].drop(o).mean() for o in ORGANS}).sort_values(ascending=False)
    ORDER = list(part.index)
    traj = pd.read_csv(mri / "trajectory_similarity_descriptive.csv").set_index("roi")
    pairs["traj"] = [traj.loc[x, y] for x, y in zip(pairs.o1, pairs.o2)]
    pred = pd.read_csv(mri / "organ_gam_predictions.csv")
    Dsrc = pd.read_csv(OUT / "Fig2_source_panel_d.csv").pivot(index="organ", columns="age", values="change_sd")
    Dsrc = Dsrc.loc[:, Dsrc.columns <= AGE_MAX]
    terms_d = pd.read_csv(OUT / "Fig2_source_organ_age_terms.csv").set_index("organ")
    AGED = [o for o in ORGANS if terms_d.at[o, "p_age_gam_nonref"] < 0.05]

    # PET/CT
    ct_note = ""
    n_ct = 132
    if a.ct_run:
        Rct, Cct, _ = coaging(a.ct_run, a.corr, seed=20260920)
        n_ct = len(Rct)
        pairs["r_ct"] = [Cct.loc[x, y] for x, y in zip(pairs.o1, pairs.o2)]
    elif a.corr == "pearson" and Path(a.ct_pdf).is_file():
        pairs = pairs.merge(petct_from_pdf(a.ct_pdf, pairs), on=["o1", "o2"])
        ct_note = "PET/CT r read from the existing\nreplication figure (vector PDF)"
    else:
        pairs["r_ct"] = np.nan
        ct_note = "needs PET/CT residuals\n(--ct-run, server)"

    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))

    # ---------------------------------------------------------------- a  individual profiles
    tag(fig, 1, 2, "a")
    ax = axmm(fig, 22, 18, 84, 50)           # aligned with b (top 18, bottom 68 mm)
    Z = (R - R.mean()) / R.std()
    score = (Z.rank() if a.corr == "spearman" else Z).mean(axis=1)
    Zs = Z.loc[score.sort_values().index, ORDER].T.to_numpy()
    nrm_a = TwoSlopeNorm(vcenter=0, vmin=-2, vmax=2)
    ax.imshow(np.clip(Zs, -2, 2), aspect="auto", cmap=CMAP, norm=nrm_a,
              interpolation="nearest", rasterized=True)
    ax.set_yticks(range(15)); ax.set_yticklabels([LABEL[o] for o in ORDER], fontsize=5.8)
    ax.set_xticks([]); ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel(f"{len(Z)} people, ordered by mean residual across organs →", labelpad=2)
    ax.set_title("Each person's organ residuals (red = older than age peers)", fontsize=6.3,
                 loc="left", pad=2)
    hcbar(fig, ax, [0.68, -0.14, 0.3, 0.04], nrm_a, [-2, 0, 2], "Residual (SD), clipped at ±2")

    # ---------------------------------------------------------------- b  matrix (Figure 1a style)
    tag(fig, 112, 2, "b")
    # organs in clustered order (average linkage on 1 - r): keeps the co-ageing block visible
    from scipy.cluster.hierarchy import linkage, leaves_list, optimal_leaf_ordering
    from scipy.spatial.distance import squareform
    Dm = 1 - C.to_numpy(); np.fill_diagonal(Dm, 0)
    cv = squareform(Dm, checks=False)
    CORDER = [ORGANS[k] for k in leaves_list(optimal_leaf_ordering(linkage(cv, "average"), cv))]
    ax = axmm(fig, 128, 18, 50, 50)          # aligned with a
    vmax = 0.6
    nrm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
    cmap = mpl.colormaps["RdBu_r"]
    idx = {o: i for i, o in enumerate(CORDER)}
    for r in pairs.itertuples():
        i, j = sorted((idx[r.o1], idx[r.o2]))       # row i, column j (j > i)
        ax.add_patch(Rectangle((j - 1, i), 1, 1, fc=cmap(nrm(np.clip(r.r, -vmax, vmax))),
                               ec="white", lw=0.45))
        if r.q < 0.05:
            ax.plot(j - 0.5, i + 0.5, "o", ms=1.5, color="black", mew=0)
    ax.set_xlim(0, 14); ax.set_ylim(14, 0); ax.set_aspect("equal")
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(14) + 0.5)
    ax.set_xticklabels([LABEL[o] for o in CORDER[1:]], rotation=55, ha="left",
                       rotation_mode="anchor", fontsize=5.6)
    ax.set_yticks(np.arange(14) + 0.5)
    ax.set_yticklabels([LABEL[o] for o in CORDER[:-1]], fontsize=5.6)
    ax.tick_params(length=0, pad=1)
    for sp in ax.spines.values():
        sp.set_visible(False)
    n_sig = int((pairs.q < 0.05).sum()); n_pos = int(((pairs.q < 0.05) & (pairs.r > 0)).sum())
    tr = ax.transAxes
    ax.text(0.04, 0.47, f"PET/MRI, n = {len(Z)}", fontsize=5.8, fontweight="bold", transform=tr)
    ax.plot([0.055], [0.40], "o", ms=1.8, color="black", transform=tr)
    ax.text(0.085, 0.40, f"q < 0.05 ({n_sig}/105)", fontsize=5.4, va="center", transform=tr)
    ax.text(0.04, 0.31, f"Co-ageing {sym}, median {np.median(pairs.r):.2f}", fontsize=5.4,
            transform=tr)
    cax = ax.inset_axes([0.04, 0.24, 0.42, 0.032])
    cb = fig.colorbar(mpl.cm.ScalarMappable(nrm, cmap), cax=cax, orientation="horizontal",
                      ticks=[-0.6, 0, 0.6])
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=5.3, length=1.8, pad=1)
    ax.text(0.04, 0.135, "opposite", color=BLUE, fontsize=5.2, transform=tr)
    ax.text(0.46, 0.135, "together", color=RED, fontsize=5.2, ha="right", transform=tr)

    # ---------------------------------------------------------------- c  participation
    tag(fig, 1, 86, "c")
    ax = axmm(fig, 22, 94, 18, 52)          # bottom row: all axes span 94-146 mm
    y = np.arange(15)
    vals = part.to_numpy()
    cols = np.where(vals >= 0, ORANGE, PURPLE)
    ax.hlines(y, 0, vals, color=cols, lw=1.2, alpha=0.5)
    ax.scatter(vals, y, s=12, color=cols, lw=0, zorder=3)
    ax.axvline(0, color=INK, lw=0.5)
    ax.set_yticks(y); ax.set_yticklabels([LABEL[o] for o in ORDER], fontsize=5.8)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(14.5, -0.5)                  # rows aligned with the cells of d
    ax.set_xlim(min(0, vals.min()) - 0.02, vals.max() * 1.15)
    ax.set_xlabel(f"Mean {sym} with\nother 14 organs", linespacing=1.15)
    despine(ax, left=False)

    # ---------------------------------------------------------------- d  trajectories
    tag(fig, 42, 86, "d")
    ax = axmm(fig, 44, 94, 26, 52)
    # change of each organ's mean trajectory from the young reference (< 45 y), in SD of the organ's
    # residuals (same unit as a); source table from make_fig2d_reference_change.py
    # shown up to AGE_MAX: above 80 y there are 12 participants and the GAM tail is extrapolation
    D = Dsrc.loc[ORDER]
    ages = D.columns.to_numpy()
    nrm_d = TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1)
    ax.imshow(np.clip(D.to_numpy(), -1, 1), aspect="auto", cmap=CMAP, norm=nrm_d, interpolation="nearest",
              extent=(ages.min(), ages.max(), 14.5, -0.5))
    ax.set_yticks([]); ax.set_xlabel("Age (years)")
    ax.set_xlim(45, AGE_MAX); ax.set_xticks([50, 60, 70, 80])
    # organs without an age term (P >= 0.05 in the 45-88 y fit): small open circle at the right edge
    for k, o in enumerate(ORDER):
        if o not in AGED:
            ax.plot(1.04, k, "o", ms=2.0, mfc="white", mec=MUTED, mew=0.5, transform=ax.get_yaxis_transform(),
                    clip_on=False)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    fig.text(45.8 / W_MM, 1 - 86.3 / H_MM, "Change vs young (< 45 y)", fontsize=5.8,
             ha="left", va="top")
    cax = axmm(fig, 47, 89.4, 20, 1.3)
    cb = fig.colorbar(mpl.cm.ScalarMappable(nrm_d, CMAP), cax=cax, orientation="horizontal", ticks=[-1, 0, 1])
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=5.0, length=1.5, pad=0.8)
    cax.text(1.06, 0.5, "SD", transform=cax.transAxes, fontsize=5.0, va="center", ha="left")

    # ---------------------------------------------------------------- e  coupling vs timing
    tag(fig, 72, 86, "e")
    ax = axmm(fig, 82, 102, 39, 44)          # main scatter 102-146 + top density strip 94-101.5; same width as f
    axt = axmm(fig, 82, 94, 39, 7.5)
    axr = axmm(fig, 122, 102, 6, 44)
    sig = pairs.q < 0.05
    opp = pairs.traj < 0
    col_e = np.where(opp, BLUE, RED)
    ax.axvspan(-1.05, 0, color=BLUE, alpha=0.05, lw=0, zorder=0)
    ax.axvspan(0, 1.05, color=RED, alpha=0.05, lw=0, zorder=0)
    ax.axvline(0, color=GREY, lw=0.5, ls=(0, (3, 2)), zorder=0)
    if (pairs.r < 0).any():
        ax.axhline(0, color=GREY, lw=0.5, zorder=0)
    ax.scatter(pairs.traj[~sig], pairs.r[~sig], s=9, color=col_e[~sig], alpha=0.35, lw=0)
    ax.scatter(pairs.traj[sig], pairs.r[sig], s=11, color=col_e[sig], lw=0.35, edgecolor=INK,
               alpha=0.9, zorder=3)
    sp_e = spearmanr(pairs.traj, pairs.r)
    rho_e, p_e = sp_e.statistic, sp_e.pvalue
    p_e_txt = "P < 0.001" if p_e < 0.001 else f"P = {p_e:.2f}"
    ylo = min(0.0, pairs.r.min()) - 0.05
    yhi = pairs.r.max() + 0.12
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(ylo, yhi)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1]); ax.set_xticklabels(["−1", "", "0", "", "1"])
    ax.set_xlabel("Shared ageing-trajectory similarity, r")
    ax.set_ylabel(f"Residual co-ageing, {sym}", labelpad=1)
    despine(ax)
    rho_txt = ax.text(0.97, 0.03, f"Spearman {p_e_txt}", transform=ax.transAxes, fontsize=5.8,
                      va="bottom", ha="right",
                      bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8))
    # labelled pairs, chosen by rule among significant pairs (q < 0.05):
    #   1) strongest co-ageing among opposing trajectories (r < 0)
    #   2) strongest co-ageing among clearly opposing trajectories (r < -0.5)
    #   3) strongest co-ageing among concordant trajectories (r > 0)
    # labels: the two strongest significant opposing pairs and the strongest concordant pair, among
    # pairs whose two organs both have an age term with P < 0.05 in the 20-88 y fit that gives the
    # x axis (an organ with a flat trajectory makes the shape correlation meaningless, e.g. r = -1
    # between two non-significant straight lines)
    terms = pd.read_csv(OUT / "Fig2_source_organ_age_terms.csv").set_index("organ")
    aged = set(terms.index[terms.p_age_gam_all < 0.05])
    sp_ = pairs[sig & pairs.o1.isin(aged) & pairs.o2.isin(aged)]
    opp_ = sp_[sp_.traj < 0].nlargest(2, "r")
    picks = [opp_.iloc[[k]] for k in range(len(opp_))] + [sp_[sp_.traj > 0]]
    lab_idx = list(dict.fromkeys(g.r.idxmax() for g in picks if len(g)))
    lab_idx.sort(key=lambda i: -pairs.at[i, "r"])   # place top points first (most crowded edge of the plot)
    lab_e = [(f"{LABEL[pairs.at[i, 'o1']].lower()}–{LABEL[pairs.at[i, 'o2']].lower()}",
              pairs.at[i, "traj"], pairs.at[i, "r"]) for i in lab_idx]
    print("[panel e labels]", "; ".join(t for t, _, _ in lab_e))
    place_labels(ax, lab_e, np.c_[pairs.traj, pairs.r], avoid=[rho_txt])
    # top marginal: distribution of trajectory similarity, split at 0
    from scipy.stats import gaussian_kde
    xs = np.linspace(-1.05, 1.05, 300)
    kx = gaussian_kde(pairs.traj, bw_method=0.25)(xs)
    axt.fill_between(xs[xs <= 0], kx[xs <= 0], color=BLUE, alpha=0.2, lw=0)
    axt.plot(xs[xs <= 0], kx[xs <= 0], color=BLUE, lw=0.7)
    axt.fill_between(xs[xs >= 0], kx[xs >= 0], color=RED, alpha=0.2, lw=0)
    axt.plot(xs[xs >= 0], kx[xs >= 0], color=RED, lw=0.7)
    axt.set_xlim(-1.05, 1.05); axt.set_ylim(0, kx.max() * 1.35); axt.axis("off")
    axt.text(-0.52, kx.max() * 1.33, f"Opposing ({int(opp.sum())})", color=BLUE, fontsize=5.5,
             ha="center", va="top")
    axt.text(0.52, kx.max() * 1.33, f"Concordant ({int((~opp).sum())})", color=RED,
             fontsize=5.5, ha="center", va="top")
    # right marginal: co-ageing distribution per group
    ys = np.linspace(ylo, yhi, 300)
    for grp, c in ((opp, BLUE), (~opp, RED)):
        ky = gaussian_kde(pairs.r[grp], bw_method=0.35)(ys)
        axr.fill_betweenx(ys, ky, color=c, alpha=0.2, lw=0)
        axr.plot(ky, ys, color=c, lw=0.7)
    axr.set_ylim(ylo, yhi); axr.set_xlim(0, None); axr.axis("off")

    # ---------------------------------------------------------------- f  replication
    tag(fig, 129, 86, "f")
    ax = axmm(fig, 139, 94, 39, 52)          # same top/bottom as c-e (94-146 mm); right edge = b (178 mm); width = e
    has_ct = pairs.r_ct.notna().all()
    ax.axhline(0, color=GREY, lw=0.5, zorder=0); ax.axvline(0, color=GREY, lw=0.5, zorder=0)
    ax.set_xlabel(f"PET/MRI residual co-ageing, {sym}")
    ax.set_ylabel(f"PET/CT residual co-ageing, {sym}", labelpad=1)
    despine(ax)
    stats = dict(corr=a.corr, n=len(Z), median_r=float(np.median(pairs.r)), n_sig=n_sig,
                 n_sig_pos=n_pos, participation_top3=";".join(ORDER[:3]),
                 traj_vs_coupling_rho=rho_e, traj_vs_coupling_p=p_e)
    if has_ct:
        x, yct = pairs.r.to_numpy(), pairs.r_ct.to_numpy()
        both = np.clip((x + yct) / 2, 0, None)
        size = 6 + 34 * both / max(both.max(), 1e-9)
        fcol = np.where(~sig, GREY, np.where(x > 0, RED, BLUE))
        ax.scatter(x, yct, s=size, color=fcol, alpha=0.8, lw=0.4, edgecolor=INK, zorder=3)
        b1, b0 = np.polyfit(x, yct, 1)
        xx = np.array([x.min(), x.max()])
        ax.plot(xx, b0 + b1 * xx, color=INK, lw=0.9, zorder=4)
        lo_, hi_ = min(-0.15, x.min(), yct.min()) - 0.05, max(x.max(), yct.max()) + 0.12
        ax.set_xlim(lo_, hi_); ax.set_ylim(lo_, hi_)
        Mm = np.zeros((15, 15)); Mc = np.zeros((15, 15))
        for r in pairs.itertuples():
            i, j = ORGANS.index(r.o1), ORGANS.index(r.o2)
            Mm[i, j] = Mm[j, i] = r.r
            Mc[i, j] = Mc[j, i] = r.r_ct
        rho_f = spearmanr(Mm[IU], Mc[IU]).statistic
        rng = np.random.default_rng(20261116)
        null = np.array([spearmanr(Mm[IU], Mc[np.ix_(p, p)][IU]).statistic
                         for p in (rng.permutation(15) for _ in range(4999))])
        p_qap = (1 + np.sum(null >= rho_f)) / 5000
        conc = np.mean(np.sign(pairs.r) == np.sign(pairs.r_ct))
        ax.text(0.97, 0.03, f"ρ = {rho_f:.2f}\nQAP P {'< 0.001' if p_qap < 0.001 else '= %.3f' % p_qap}"
                f"\nsame direction {conc:.1%}", transform=ax.transAxes, fontsize=5.3,
                va="bottom", ha="right", linespacing=1.3, zorder=6,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8))
        top = pairs.assign(s=x + yct).nlargest(3, "s").sort_values("r_ct", ascending=False)  # label order = point order, leaders do not cross
        span = hi_ - lo_
        for k, r in enumerate(top.itertuples()):        # labels in the empty upper-left wedge
            ax.annotate(f"{LABEL[r.o1].lower()}–{LABEL[r.o2].lower()}", (r.r, r.r_ct),
                        xytext=(lo_ + 0.06 * span, lo_ + (0.97 - 0.08 * k) * span),
                        fontsize=5.0, ha="left", va="center", zorder=6,
                        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.75),
                        arrowprops=dict(arrowstyle="-", lw=0.4, color=MUTED, shrinkB=2))
        stats.update(replication_rho=rho_f, replication_qap_p=p_qap, same_sign=conc)
    else:
        ax.set_xlim(-0.25, 0.9); ax.set_ylim(-0.25, 0.9)
        ax.text(0.33, 0.33, "PET/CT\nplaceholder", ha="center", va="center", fontsize=6,
                color=RED)
    # no footnote under f (point size, fit line and PET/CT n go in the legend)
    if ct_note:
        print("[note]", ct_note.replace("\n", " "))

    suffix = "" if a.corr == "spearman" else "_pearson"   # Spearman = primary figure
    if MOCKUP:
        fig.text(0.01, 0.003, "SCHEMATIC — layout/style preview; final numbers come from the server E7 run",
                 ha="left", va="bottom", fontsize=6, color="#C0392B")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"Figure2{suffix}.{ext}", dpi=450)
    pairs.to_csv(OUT / f"Fig2_source_pairs{suffix}.csv", index=False)
    part.rename("participation").to_csv(OUT / f"Fig2_source_participation{suffix}.csv")
    pd.Series(stats).to_csv(OUT / f"Fig2_stats{suffix}.csv", header=["value"])
    print(pd.Series(stats).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corr", choices=["pearson", "spearman"], default="spearman")
    ap.add_argument("--mri-run", default=str(LOCAL / "coaging_results/coaging_38fff343b896"))
    ap.add_argument("--ct-run", default=None)
    ap.add_argument("--ct-pdf", default=str(LOCAL / "PETCT/figures_mas_one_side/Supplement_coaging_replication.pdf"))
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--exclude-extreme", type=float, default=None,
                    help="local preview only: drop subjects with any organ |z| above this value")
    ap.add_argument("--mockup", action="store_true")
    args = ap.parse_args()
    OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
    EXCL_Z, MOCKUP = args.exclude_extreme, args.mockup
    main(args)
