"""Continuous age associations of PET connectomes; no work runs on import."""
from pathlib import Path
import hashlib
import json
import platform
import numpy as np
import pandas as pd
import scipy
import statsmodels
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle, PathPatch
from matplotlib.path import Path as MplPath
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, leaves_list
from matplotlib.cm import ScalarMappable


def configure_plot_fonts():
    """Use Arial for labels and math; embed TrueType fonts in PDFs."""
    plt.rcParams.update({
        'font.family': 'Arial', 'font.sans-serif': ['Arial'],
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
        'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
    })


configure_plot_fonts()


def load_data(source):
    source = Path(source)
    with np.load(source/'all_connectomes.npz', allow_pickle=False) as z:
        pid, age, groups, names, A = [z[k].copy() for k in ['PID','age','age_group','roi_names','adjacency']]
    names = names.astype(str)
    n, r = len(pid), len(names)
    if r != 15 or len(set(names)) != r or len(set(pid)) != n:
        raise ValueError('Expected 15 unique ROI names and unique PIDs')
    if A.shape != (n,r,r) or not np.isfinite(A).all():
        raise ValueError('Invalid adjacency shape or nonfinite values')
    if not np.allclose(A,A.transpose(0,2,1),atol=1e-12,rtol=0) or not np.allclose(np.diagonal(A,axis1=1,axis2=2),0):
        raise ValueError('Adjacency must be symmetric with zero diagonal')
    if A.min() < 0 or A.max() > 1:
        raise ValueError('Connectivity outside [0,1]')
    meta = pd.read_csv(source/'selected_subjects.csv',dtype={'PID':str,'subject_key':str})
    if meta.PID.duplicated().any():
        raise ValueError('Duplicated metadata PID')
    meta = meta.set_index('PID').reindex(pid).reset_index()
    if meta.subject_key.isna().any() or meta.subject_key.duplicated().any():
        raise ValueError('Missing metadata or duplicated subject_key')
    meta['age'] = pd.to_numeric(meta.age,errors='coerce')
    meta['BMI'] = pd.to_numeric(meta.BMI,errors='coerce')
    meta['gender'] = meta.gender.astype(str).str.strip().str.upper()
    if not np.allclose(meta.age.to_numpy(),age,equal_nan=False):
        raise ValueError('Age mismatch between NPZ and metadata')
    if not np.array_equal(meta.age_group.astype(str),groups.astype(str)):
        raise ValueError('Age-group mismatch')
    reasons = []
    for row in meta.itertuples():
        issues = []
        if not np.isfinite(row.age) or row.age < 0: issues.append('invalid_age')
        if not np.isfinite(row.BMI) or row.BMI <= 0: issues.append('invalid_BMI')
        if row.gender not in ['M','F']: issues.append('invalid_sex')
        reasons.append(';'.join(issues))
    audit = meta[['PID','subject_key','age','age_group','gender','BMI']].copy()
    audit['exclusion_reason'] = reasons
    audit['included'] = audit.exclusion_reason.eq('')
    keep = audit.included.to_numpy()
    d = audit.loc[keep].reset_index(drop=True)
    iu = np.triu_indices(r,1)
    return d, A[keep][:,iu[0],iu[1]], names, audit


def fit_edges(d, Y, names):
    """Common complete-case cohort; raw outcome OLS, HC3 t inference."""
    age = d.age.to_numpy(float)
    X = np.c_[np.ones(len(d)), age-age.mean(), d.gender.eq('M').astype(float), d.BMI-d.BMI.mean()]
    if len(d) <= X.shape[1]+2 or np.linalg.matrix_rank(X) != X.shape[1]:
        raise ValueError('Insufficient sample size or rank-deficient Age + Sex + BMI design')
    if Y.shape != (len(d),len(names)*(len(names)-1)//2) or not np.isfinite(Y).all():
        raise ValueError('Invalid edge array')
    age_sd = age.std(ddof=1)
    pairs = list(zip(*np.triu_indices(len(names),1)))
    rows, fits = [], []
    for e,(i,j) in enumerate(pairs):
        y = Y[:,e]; sd = y.std(ddof=1)
        row = dict(edge_index=e,roi_i=names[i],roi_j=names[j],n=len(d),age_sd=age_sd,connectivity_sd=sd)
        if sd <= 1e-12:
            row.update(status='constant_edge',beta_year=np.nan,ci_low_year=np.nan,ci_high_year=np.nan,
                       beta_std=np.nan,ci_low_std=np.nan,ci_high_std=np.nan,p_age=np.nan,r_squared=np.nan)
            fits.append(None)
        else:
            f = sm.OLS(y,X).fit(cov_type='HC3',use_t=True)
            lo,hi = f.conf_int()[1]; scale = age_sd/sd
            row.update(status='ok',beta_year=f.params[1],ci_low_year=lo,ci_high_year=hi,
                       beta_std=f.params[1]*scale,ci_low_std=lo*scale,ci_high_std=hi*scale,
                       p_age=f.pvalues[1],r_squared=f.rsquared)
            fits.append(f)
        rows.append(row)
    edges = pd.DataFrame(rows)
    valid = edges.status.eq('ok') & np.isfinite(edges.p_age)
    if (edges.status.eq('ok') & ~valid).any():
        raise ValueError('Nonfinite regression p values')
    # Keep the prespecified family of 105, even if an edge is untestable.
    edges['q_fdr'] = multipletests(edges.p_age.fillna(1).to_numpy(),method='fdr_bh')[1]
    edges.loc[~valid,'q_fdr'] = np.nan
    edges['significant'] = valid & edges.q_fdr.lt(.05)
    return edges,fits,X


def organ_scores(edges,names):
    rows=[]
    for roi in names:
        e=edges[(edges.roi_i==roi)|(edges.roi_j==roi)]
        valid=e.beta_std.notna().sum()
        # Do not silently change the 14-edge denominator.
        complete=valid==len(names)-1
        rows.append(dict(roi=roi,n_edges_valid=valid,
            vulnerability=e.beta_std.abs().mean() if complete else np.nan,
            net_coordination_change=e.beta_std.mean() if complete else np.nan,
            significant_loss_edges=int((e.significant & e.beta_std.lt(0)).sum()),
            significant_gain_edges=int((e.significant & e.beta_std.gt(0)).sum())))
    return pd.DataFrame(rows)


def matrix(values,names):
    out=np.full((len(names),len(names)),np.nan)
    iu=np.triu_indices(len(names),1);out[iu]=values;out[(iu[1],iu[0])]=values
    return out


def beta_corrplot_upper_hclust(beta_df, q_df=None, q_cut=0.05,
                               figsize=(9, 9), filename=None, ax=None):
    """Upper triangle: circle area proportional to |beta|; average/correlation clustering.

    Optional ax embeds the same plot in a composite. Constant profiles have
    undefined correlation distance: retain original order if that occurs.
    """
    configure_plot_fonts()
    if beta_df.shape[0] != beta_df.shape[1] or not beta_df.index.equals(beta_df.columns):
        raise ValueError('beta_df must be square with matching row/column labels')
    if not beta_df.index.is_unique or len(beta_df) < 2:
        raise ValueError('At least two unique organ labels required')
    B = beta_df.to_numpy(dtype=float)
    if not np.allclose(B, B.T, equal_nan=True):
        raise ValueError('beta_df must be symmetric')
    labels = beta_df.columns.astype(str).tolist()
    n = len(labels)
    X = B.copy()
    np.fill_diagonal(X, 0)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    if np.any(np.std(X, axis=1) == 0):
        import warnings
        warnings.warn('Constant aging profile: correlation clustering undefined; retaining input order.')
        idx = np.arange(n)
    else:
        dist = pdist(X, metric='correlation')
        idx = leaves_list(linkage(np.clip(dist, 0, 2), method='average'))
    B = B[np.ix_(idx, idx)]
    labels = [labels[i].replace('_', ' ') for i in idx]
    if q_df is not None:
        if (not q_df.index.is_unique or not q_df.columns.is_unique or
            set(q_df.index) != set(beta_df.index) or set(q_df.columns) != set(beta_df.columns)):
            raise ValueError('q_df labels must match beta_df')
        Q = q_df.loc[beta_df.index, beta_df.columns].to_numpy(dtype=float)[np.ix_(idx, idx)]
    else:
        Q = None
    finite = np.abs(B[np.isfinite(B)])
    vmax = float(finite.max()) if finite.size else 0.0
    vmax = vmax if vmax > 0 else 1.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    cmap = plt.colormaps['RdBu_r']
    own_figure = ax is None
    if own_figure:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    # Decorative diagonal: it is not an estimated self-edge age effect.
    for i in range(n):
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1,
                               facecolor='#053061', edgecolor='none', zorder=2))
    for i in range(n):
        for j in range(i + 1, n):
            beta = B[i, j]
            if not np.isfinite(beta):
                continue
            radius = 0.42 * np.sqrt(abs(beta) / vmax)
            ax.add_patch(Circle((j, i), radius=radius,
                                facecolor=cmap(norm(beta)), edgecolor='none'))
            if Q is not None and np.isfinite(Q[i, j]) and Q[i, j] < q_cut:
                ax.scatter(j, i, s=8, color='black', zorder=10)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect('equal')
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha='left', rotation_mode='anchor', fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.xaxis.tick_top()
    ax.tick_params(axis='both', length=0)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_axisbelow(True)
    ax.grid(which='minor', color='0.93', linewidth=0.6)
    ax.tick_params(which='minor', bottom=False, left=False, top=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    scalar = ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    cbar = fig.colorbar(scalar, ax=ax, fraction=0.035, pad=0.05)
    cbar.set_label(r'Standardized age effect, $\beta$', fontsize=9)
    cbar.outline.set_visible(False)
    if Q is not None:
        ax.text(0.63, 0.12, f'●  BH–FDR q < {q_cut:g}', transform=ax.transAxes, fontsize=8)
    if own_figure:
        fig.tight_layout()
    if filename is not None:
        fig.savefig(filename, bbox_inches='tight', dpi=600)
    return fig, ax, idx


def plot_organ_net_coordination_change(
        organs, ordering, outfile, figsize=(4.2, 8.5),
        pos_color='#440154FF', neg_color='#00A075'):
    """Net age association; positive=strengthening, negative=weakening.

    Use the A-panel clustering order, top to bottom. The historical PDF
    filename is retained. Bar length = abs(mean(beta)); color retains sign.
    This is not vulnerability = mean(abs(beta)).
    """
    configure_plot_fonts()
    ordering = list(ordering)
    if (len(set(ordering)) != len(ordering) or organs.roi.duplicated().any()
            or set(ordering) != set(organs.roi)):
        raise ValueError('Ordering must contain every organ exactly once')
    dt_bar = organs.set_index('roi').loc[ordering, ['net_coordination_change']].reset_index()
    dt_bar['order'] = np.arange(len(dt_bar))
    dt_bar['roi_label'] = dt_bar.roi.str.replace('_', ' ', regex=False)
    dt_bar['color'] = np.where(dt_bar.net_coordination_change >= 0, pos_color, neg_color)
    dt_bar['bar_magnitude'] = dt_bar.net_coordination_change.abs()
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(dt_bar))
    ax.barh(y, dt_bar.bar_magnitude, color=dt_bar.color,
            edgecolor='none', height=0.72)
    ax.axvline(0, color='black', linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(dt_bar.roi_label, fontsize=10, color='black')
    ax.invert_yaxis()
    ax.tick_params(axis='y', length=0, pad=5)
    finite = np.abs(dt_bar.net_coordination_change.to_numpy(float))
    finite = finite[np.isfinite(finite)]
    max_abs = float(finite.max()) if len(finite) else 0.
    step = 0.02 if max_abs > 0.04 else 0.01
    lim = max(step, np.ceil(max_abs / step) * step)
    ax.set_xlim(0, lim * 1.05)
    ticks = np.arange(0, lim + step / 2, step)
    ticks[np.isclose(ticks, 0)] = 0
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{v:.2f}" for v in ticks], rotation=45, ha="right")
    ax.tick_params(axis='x', labelsize=10, colors='black', length=4, width=0.8)
    ax.set_xlabel(''); ax.set_ylabel('')
    for spine in ['top', 'right', 'left']:
        ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_linewidth(0.8)
    ax.grid(False)
    ax.set_facecolor('none'); fig.patch.set_alpha(0)
    ax.margins(x=0, y=0.02)
    # Invalid organ scores remain visible as missing, never silently as zero.
    for i, value in enumerate(dt_bar.net_coordination_change):
        if not np.isfinite(value):
            ax.text(0, i, 'NA', ha='center', va='center', fontsize=8)
    fig.tight_layout()
    if outfile is not None:
        fig.savefig(outfile, bbox_inches='tight', transparent=True)
    return fig, ax, dt_bar


def plot_signed_age_chord(
    ax,
    edges,
    names,
    ordering=None,
    sign="positive",
    radius_x=1.20,
    radius_y=1.20,
    label_offset=1.13,
    node_scale=1.35,
    show_all_nodes=True
):
    """
    Chord-style visualization of significant age-sensitive edges.

    Parameters
    ----------
    ax : matplotlib axis

    edges : pd.DataFrame
        Output from fit_edges().
        Requires:
        roi_i, roi_j, beta_std, q_fdr, significant

    names : array-like
        Full organ list.

    ordering : list or None
        Organ display order.
        Recommend using the same hclust ordering as the beta heatmap.

    sign : {"positive", "negative"}
        positive: beta_std > 0
        negative: beta_std < 0

    show_all_nodes : bool
        True  -> show all organs, recommended for comparison
        False -> only show organs involved in significant edges
    """

    # ========================================================
    # 1. Select significant positive / negative edges
    # ========================================================

    configure_plot_fonts()
    names = list(names)
    if ordering is not None and (len(ordering) != len(names) or set(ordering) != set(names)):
        raise ValueError("ordering must contain every organ exactly once")
    if sign == "positive":

        e = edges[
            edges["significant"] & edges["q_fdr"].lt(0.05) &
            (edges["beta_std"] > 0)
        ].copy()

        edge_low = "#FCBBA1"
        edge_high = "#67000D"

        title = f"Age-related strengthening ({len(e)} edges)"
        cbar_label = r"Positive standardized age effect, $\beta$"

    elif sign == "negative":

        e = edges[
            edges["significant"] & edges["q_fdr"].lt(0.05) &
            (edges["beta_std"] < 0)
        ].copy()

        edge_low = "#C6DBEF"
        edge_high = "#013B7B"

        title = f"Age-related weakening ({len(e)} edges)"
        cbar_label = r"Absolute standardized age effect, $|\beta|$"

    else:
        raise ValueError("sign must be 'positive' or 'negative'")

    # use absolute beta for visual intensity
    e["abs_beta"] = e["beta_std"].abs()

    # ========================================================
    # 2. Node order
    # ========================================================

    if ordering is None:
        ordering = list(names)
    else:
        ordering = list(ordering)

    involved = set(e["roi_i"]).union(set(e["roi_j"]))

    if show_all_nodes:
        node_order = [
            x for x in ordering
            if x in set(names)
        ]
    else:
        node_order = [
            x for x in ordering
            if x in involved
        ]

    n_nodes = len(node_order)

    # ========================================================
    # 3. Circular layout (equal radii and equal axis aspect)
    # ========================================================

    # clockwise from top
    theta = np.linspace(
        np.pi / 2,
        np.pi / 2 - 2 * np.pi,
        n_nodes,
        endpoint=False
    )

    xy = {}

    for organ, t in zip(node_order, theta):

        x = radius_x * np.cos(t)
        y = radius_y * np.sin(t)

        xy[organ] = (x, y, t)

    # ========================================================
    # 4. Color scale
    # ========================================================

    cmap_edge = LinearSegmentedColormap.from_list(
        f"{sign}_age_edges",
        [edge_low, edge_high]
    )

    vmin = float(e["abs_beta"].min()) if len(e) else 0.0
    vmax = float(e["abs_beta"].max()) if len(e) else 1.0

    if np.isclose(vmin, vmax):
        vmin = 0

    norm_edge = Normalize(
        vmin=vmin,
        vmax=vmax
    )

    max_beta = float(e["abs_beta"].max()) if len(e) else 1.0

    # ========================================================
    # 5. Backbone ring
    # ========================================================

    ring_theta = np.linspace(
        0,
        2 * np.pi,
        600
    )

    ring_x = radius_x * np.cos(ring_theta)
    ring_y = radius_y * np.sin(ring_theta)

    ax.plot(
        ring_x,
        ring_y,
        color="#9ECAE1" if sign == "negative" else "#DFABB4",
        linewidth=5,
        solid_capstyle="round",
        zorder=1
    )

    # ========================================================
    # 6. Curved chord edges
    # ========================================================

    for row in e.itertuples():

        if (
            row.roi_i not in xy or
            row.roi_j not in xy
        ):
            continue

        x1, y1, _ = xy[row.roi_i]
        x2, y2, _ = xy[row.roi_j]

        metric = abs(row.beta_std)
        intensity = metric / max_beta

        # ----------------------------------------------------
        # Quadratic Bézier:
        # node1 -> center -> node2
        #
        # Equivalent idea to:
        # ggforce::geom_bezier(
        #   x = c(x_from, 0, x_to)
        # )
        # ----------------------------------------------------

        verts = [
            (x1, y1),
            (0, 0),
            (x2, y2)
        ]

        codes = [
            MplPath.MOVETO,
            MplPath.CURVE3,
            MplPath.CURVE3
        ]

        path = MplPath(
            verts,
            codes
        )

        # R equivalent:
        # scale_linewidth(range=c(1.2, 6.0))
        linewidth = (
            1.2 +
            intensity * (6.0 - 1.2)
        )

        # R equivalent:
        # scale_alpha(range=c(0.20, 0.95))
        alpha = (
            0.20 +
            intensity * (0.95 - 0.20)
        )

        patch = PathPatch(
            path,
            facecolor="none",
            edgecolor=cmap_edge(norm_edge(metric)),
            linewidth=linewidth,
            alpha=alpha,
            capstyle="round",
            zorder=2
        )

        ax.add_patch(patch)

    # ========================================================
    # 7. Nodes
    # ========================================================

    node_radius = 0.045 * node_scale

    for organ in node_order:

        x, y, _ = xy[organ]

        node = Circle(
            (x, y),
            radius=node_radius,
            facecolor="white",
            edgecolor="#2B6CA3" if sign == "negative" else "#CC7D82",
            linewidth=0.7,
            zorder=5
        )

        ax.add_patch(node)

    # ========================================================
    # 8. Labels
    # ========================================================

    def pretty_name(x):
        x = x.replace("_", " ")

        replacements = {
            "subcutaneous fat": "Subcutaneous fat",
            "torso fat": "Torso fat",
            "skeletal muscle": "Skeletal muscle",
            "thyroid gland": "Thyroid gland",
            "adrenal glands": "Adrenal glands"
        }

        if x in replacements:
            return replacements[x]

        return x.capitalize()

    for organ in node_order:

        x, y, t = xy[organ]

        label_x = x * label_offset
        label_y = y * label_offset

        cos_t = np.cos(t)

        if cos_t > 0.15:
            ha = "left"
        elif cos_t < -0.15:
            ha = "right"
        else:
            ha = "center"

        ax.text(
            label_x,
            label_y,
            pretty_name(organ),
            ha=ha,
            va="center",
            fontsize=8.5,
            color="black",
            zorder=6
        )

    # ========================================================
    # 9. Colorbar
    # ========================================================

    sm = ScalarMappable(
        norm=norm_edge,
        cmap=cmap_edge
    )

    sm.set_array([])

    cbar = ax.figure.colorbar(
        sm,
        ax=ax,
        fraction=0.035,
        pad=0.03,
        shrink=0.62
    )

    cbar.set_label(
        cbar_label,
        fontsize=8.5
    )

    cbar.ax.tick_params(
        labelsize=8,
        length=2
    )

    cbar.outline.set_visible(False)

    # ========================================================
    # 10. Final layout
    # ========================================================

    ax.set_title(
        title,
        fontsize=11,
        fontweight="bold",
        pad=12
    )

    ax.set_aspect("equal")

    ax.set_xlim(
        -radius_x * 1.48,
        radius_x * 1.48
    )

    ax.set_ylim(
        -radius_y * 1.47,
        radius_y * 1.47
    )

    ax.axis("off")
    if len(e) == 0:
        ax.text(0, 0, "No significant edges", ha="center", va="center")
    return e, node_order


def save_signed_chord_figures(edges, names, ordering, figdir):
    figdir = Path(figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    for sign, filename in [("positive", "B1_positive_age_sensitive_chord.pdf"),
                           ("negative", "B2_negative_age_sensitive_chord.pdf")]:
        fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
        plot_signed_age_chord(ax, edges, names, ordering=ordering, sign=sign)
        fig.savefig(figdir/filename, bbox_inches="tight", transparent=True)
        plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(15, 7), layout="constrained")
    for ax, sign in zip(axs, ["positive", "negative"]):
        plot_signed_age_chord(ax, edges, names, ordering=ordering, sign=sign)
    fig.savefig(figdir/"B_age_sensitive_network.pdf", bbox_inches="tight", transparent=True)
    plt.close(fig)


def pretty_name(x):
    return x.replace("_", " ").title()


def sig_label_from_q(q):
    if not np.isfinite(q):
        return "ns"
    if q < 0.001:
        return "***"
    elif q < 0.01:
        return "**"
    elif q < 0.05:
        return "*"
    else:
        return "ns"


def trajectory_facet(ax, row, color, fits, d, Y):
    """
    Draw one facet-style scatter + regression panel
    similar to the example figure.
    """

    configure_plot_fonts()
    f = fits[int(row.edge_index)]

    ages = np.linspace(d.age.min(), d.age.max(), 150)
    male_mean = float(d.gender.eq('M').mean())

    xp = np.c_[
        np.ones(len(ages)),
        ages - d.age.mean(),
        np.full(len(ages), male_mean),
        np.zeros(len(ages))
    ]

    pred = f.get_prediction(xp).summary_frame(alpha=.05)

    # covariate-adjusted observations
    adjusted = (
        Y[:, int(row.edge_index)]
        - f.params[2] * (d.gender.eq('M').to_numpy(float) - male_mean)
        - f.params[3] * (d.BMI.to_numpy() - d.BMI.mean())
    )

    # -------------------------------
    # scatter
    # -------------------------------
    ax.scatter(
        d.age,
        adjusted,
        s=8,
        alpha=0.28,
        color=color,
        edgecolors="none",
        rasterized=True
    )

    # -------------------------------
    # regression line
    # -------------------------------
    ax.plot(
        ages,
        pred['mean'].to_numpy(),
        color=color,
        linewidth=2.2
    )

    # -------------------------------
    # confidence interval
    # -------------------------------
    ax.fill_between(
        ages,
        pred['mean_ci_lower'].to_numpy(),
        pred['mean_ci_upper'].to_numpy(),
        color=color,
        alpha=0.16
    )

    # -------------------------------
    # title strip (facet style)
    # -------------------------------
    label_sig = sig_label_from_q(row.q_fdr)
    strip_title = f"{pretty_name(row.roi_i)} / {pretty_name(row.roi_j)}  {label_sig}"

    ax.add_patch(
        Rectangle(
            (0, 1.02), 1, 0.16,
            transform=ax.transAxes,
            facecolor="#F2F2F2",
            edgecolor="none",
            clip_on=False,
            zorder=0
        )
    )

    ax.text(
        0.5, 1.10,
        strip_title,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color="black"
    )

    # -------------------------------
    # top-left statistics
    # -------------------------------
    p_text = "<0.001" if row.p_age < 0.001 else f"{row.p_age:.3f}"
    q_text = "<0.001" if row.q_fdr < 0.001 else f"{row.q_fdr:.3f}"

    stats_text = (
        f"\N{GREEK SMALL LETTER BETA}std={row.beta_std:+.2f}    R\u00b2={row.r_squared:.3f}\n"
        f"P{p_text if p_text.startswith('<') else '='+p_text}    q{q_text if q_text.startswith('<') else '='+q_text} {label_sig}\n"
        f"n={int(row.n)}"
    )

    ax.text(
        0.02, 0.98,
        stats_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10.5,
        color="black"
    )

    # -------------------------------
    # styling
    # -------------------------------
    ax.set_xlabel("Age (years)", fontsize=11)
    ax.set_ylabel("Adjusted connectivity", fontsize=11)

    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E6E6E6", linewidth=1.0)
    ax.grid(axis="x", visible=False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(1.1)
    ax.spines["bottom"].set_linewidth(1.1)

    ax.tick_params(axis="both", labelsize=10, width=1, length=4)

    # optional: make x range consistent
    ax.set_xlim(d.age.min() - 1, d.age.max() + 1)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + 0.20 * (ymax - ymin))  # reserve space for statistics

    return pd.DataFrame(dict(roi_i=row.roi_i, roi_j=row.roi_j, age=ages,
        predicted=pred["mean"], ci_low=pred["mean_ci_lower"], ci_high=pred["mean_ci_upper"]))


def save_representative_facets(out, d, Y, edges, fits):
    """Exploratory four smallest-q edges; same adjusted HC3 model as inference."""
    out = Path(out)
    (out/'figures').mkdir(parents=True, exist_ok=True)
    selected = edges[edges.status.eq('ok')].sort_values(['q_fdr', 'edge_index']).head(4)
    selected.to_csv(out/'representative_edges.csv', index=False)
    selected.to_csv(out/'representative_edges_top4.csv', index=False)
    colors = ['#4C78A8', '#72B7B2', '#E45756', '#54A24B']
    fig, axs = plt.subplots(2, 2, figsize=(12, 9), layout='constrained')
    predictions = []
    for ax in axs.flat:
        ax.axis('off')
    for ax, row, color in zip(axs.flat, selected.itertuples(), colors):
        ax.axis('on')
        predictions.append(trajectory_facet(ax, row, color, fits, d, Y))
    fig.suptitle('D | Representative age-associated edges', fontsize=14, fontweight='bold')
    fig.savefig(out/'figures/D_representative_trajectories.pdf', bbox_inches='tight')
    plt.close(fig)
    columns = ['roi_i', 'roi_j', 'age', 'predicted', 'ci_low', 'ci_high']
    (pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(columns=columns)).to_csv(
        out/'representative_predictions.csv', index=False)
    return selected


def plot_all(out,d,Y,names,edges,fits,organs):
    configure_plot_fonts()
    figdir=out/'figures';figdir.mkdir(exist_ok=True)
    beta=matrix(edges.beta_std.to_numpy(),names)
    sig=matrix(edges.significant.to_numpy(float),names)
    finite=edges.beta_std.dropna()
    limit=max(float(finite.abs().max()),.01) if len(finite) else .01
    norm=Normalize(-limit,limit); cmap=plt.get_cmap('coolwarm')
    labels=[s.replace('_',' ') for s in names]
    def save(fig,name):
        fig.savefig(figdir/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    def hist(ax):
        ax.hist(finite,bins=18,color='slategray',edgecolor='white');ax.axvline(0,color='black',ls='--')
        ax.set(xlabel='Standardized age beta',ylabel='Number of edges',title='C | Edge effect distribution (descriptive)')
    fig, _, idx = beta_corrplot_upper_hclust(
        pd.DataFrame(beta, index=names, columns=names),
        pd.DataFrame(matrix(edges.q_fdr.to_numpy(), names), index=names, columns=names))
    save(fig, 'A_beta_heatmap')
    pd.DataFrame({'display_order': np.arange(len(names)), 'original_index': idx,
                  'roi': names[idx]}).to_csv(out/'heatmap_cluster_order.csv', index=False)
    save_signed_chord_figures(edges, names, names[idx], figdir)
    for name,draw,size in [('C_beta_distribution',hist,(7,5))]:
        fig,ax=plt.subplots(figsize=size,layout='constrained');draw(ax);save(fig,name)
    fig, _, organ_plot_data = plot_organ_net_coordination_change(
        organs, names[idx], figdir/'E_organ_coordination_loss.pdf')
    plt.close(fig)
    organ_plot_data.to_csv(out/'organ_net_coordination_plot_data.csv', index=False)
    save_representative_facets(out, d, Y, edges, fits)
    fig,ax=plt.subplots(figsize=(9,7),layout='constrained')
    q=organs.sort_values('vulnerability');ax.barh(q.roi.str.replace('_',' '),q.vulnerability,color='slategray')
    ax.set(xlabel='Vulnerability = mean(abs(standardized beta))',title='Organ aging sensitivity (descriptive)')
    save(fig,'E_organ_vulnerability')


def run_analysis(source,out_root):
    source=Path(source);out_root=Path(out_root)
    settings=dict(model='connectivity ~ age_centered + male + BMI_centered',covariance='HC3',use_t=True,
        standardization='beta_year * SD(age, ddof=1) / SD(connectivity, ddof=1)',
        fdr='BH across 105 age tests; untestable edges count as p=1',alpha=.05,
        primary_organ_metric='net_coordination_change = mean(all 14 standardized edge betas)',
        secondary_organ_metric='vulnerability = mean(abs(all 14 standardized edge betas))',
        representatives='four smallest BH q, ties by fixed edge order; exploratory',
        trajectory='mean BMI and cohort male proportion; pointwise 95% HC3 mean CI; covariate-adjusted points',
        missingness='common complete cases; no imputation',nonlinear_sensitivity='not performed')
    hashes={name:hashlib.sha256((source/name).read_bytes()).hexdigest() for name in ['all_connectomes.npz','selected_subjects.csv']}
    hashes['age_effects.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    run_id=hashlib.sha256(json.dumps(dict(settings=settings,hashes=hashes),sort_keys=True).encode()).hexdigest()[:12]
    out=out_root/('age_effects_'+run_id);out.mkdir(parents=True,exist_ok=True)
    marker=out/'complete.json'
    if marker.exists(): marker.unlink()
    d,Y,names,audit=load_data(source)
    audit.to_csv(out/'analysis_cohort_audit.csv',index=False);d.to_csv(out/'analysis_subjects.csv',index=False)
    edges,fits,X=fit_edges(d,Y,names);organs=organ_scores(edges,names)
    edges.to_csv(out/'edge_age_effects.csv',index=False);organs.to_csv(out/'organ_aging_scores.csv',index=False)
    for field in ['beta_std','beta_year','q_fdr']:
        pd.DataFrame(matrix(edges[field].to_numpy(),names),index=names,columns=names).to_csv(out/(field+'_matrix.csv'),index_label='roi')
    np.savez_compressed(out/'age_effect_vector.npz',roi_names=names,roi_i=edges.roi_i.to_numpy(str),roi_j=edges.roi_j.to_numpy(str),beta_std=edges.beta_std.to_numpy(),beta_year=edges.beta_year.to_numpy(),q_fdr=edges.q_fdr.to_numpy())
    d.groupby('age_group').agg(n=('PID','size'),age_mean=('age','mean'),age_sd=('age','std'),BMI_mean=('BMI','mean'),BMI_sd=('BMI','std'),male_n=('gender',lambda s:int(s.eq('M').sum()))).to_csv(out/'cohort_summary.csv')
    config=dict(settings=settings,hashes=hashes,source=str(source),n_input=len(audit),n_analysis=len(d),age_range=[float(d.age.min()),float(d.age.max())],age_mean=float(d.age.mean()),age_sd=float(d.age.std()),BMI_mean=float(d.BMI.mean()),male_proportion=float(d.gender.eq('M').mean()),design_condition_number=float(np.linalg.cond(X)),versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,statsmodels=statsmodels.__version__))
    (out/'config.json').write_text(json.dumps(config,indent=2))
    plot_all(out,d,Y,names,edges,fits,organs)
    summary=dict(n_input=len(audit),n_analysis=len(d),n_excluded=len(audit)-len(d),n_edges=len(edges),n_significant=int(edges.significant.sum()),n_significant_negative=int((edges.significant & edges.beta_std.lt(0)).sum()),n_significant_positive=int((edges.significant & edges.beta_std.gt(0)).sum()))
    marker.write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2));print('Output:',out)
    return out,edges,organs
