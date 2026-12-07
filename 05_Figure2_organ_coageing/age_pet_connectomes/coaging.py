"""Stage 05: organ trajectory similarity and covariate-adjusted residual co-aging."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata
import organ_aging_common as c


def correlation(X):
    """Common-cohort correlation; constant/unavailable organ stays NaN, never imputed."""
    X=np.asarray(X,float)
    if X.ndim!=2 or len(X)<4:raise ValueError('Need >=4 common subjects and 2D outcomes')
    good=np.isfinite(X).all(axis=0)&(np.nanstd(X,axis=0,ddof=1)>1e-12)
    result=np.full((X.shape[1],X.shape[1]),np.nan)
    if good.any():
        Z=X[:,good]-X[:,good].mean(axis=0)
        Z/=np.sqrt((Z*Z).sum(axis=0))
        result[np.ix_(good,good)]=np.clip(Z.T@Z,-1,1)
    return result


def permutation_blocks(d):
    # Predefined nuisance bins for approximate exchangeability; not selected by results.
    age_bin=np.floor(d.age.to_numpy(float)/10).astype(int)
    bmi_bin=(d.BMI.to_numpy(float)>d.BMI.median()).astype(int)
    labels=d.gender.astype(str)+'_age'+pd.Series(age_bin,index=d.index).astype(str)+'_bmi'+pd.Series(bmi_bin,index=d.index).astype(str)
    groups=[np.flatnonzero(labels.to_numpy()==v) for v in sorted(labels.unique())]
    return labels,groups


def residual_inference(E,d,names,n_permutations=4999,n_bootstrap=1000,seed=20260917):
    """Approximate, conditional on fixed reference and fitted nuisance models.

    Permutations shuffle each organ separately within sex/age-decade/BMI-half blocks.
    Bootstrap resamples complete subject rows jointly, holding GAM fits fixed.
    Neither step propagates reference or nuisance-fitting uncertainty.
    """
    if n_permutations<99 or n_bootstrap<100:raise ValueError('Use >=99 permutations and >=100 bootstrap draws')
    E=np.asarray(E,float);names=np.asarray(names,str);n,p=E.shape
    if n!=len(d) or p!=len(names):raise ValueError('Residual/cohort dimensions differ')
    observed=correlation(E);iu=np.triu_indices(p,1);valid=np.isfinite(observed[iu])
    columns=np.flatnonzero(np.isfinite(E).all(axis=0)&(np.nanstd(E,axis=0,ddof=1)>1e-12))
    Z=np.zeros_like(E)
    Z[:,columns]=E[:,columns]-E[:,columns].mean(axis=0)
    Z[:,columns]/=np.sqrt((Z[:,columns]**2).sum(axis=0))
    labels,blocks=permutation_blocks(d)
    if sum(len(b) for b in blocks if len(b)>1)<max(20,n//2):
        raise ValueError('Too few subjects exchangeable within permutation blocks')
    rng=np.random.default_rng(seed);exceed=np.zeros(len(iu[0]),int)
    for b in range(n_permutations):
        shuffled=Z.copy()
        for ix in blocks:
            if len(ix)>1:
                for j in columns:shuffled[ix,j]=Z[rng.permutation(ix),j]
        null=(shuffled.T@shuffled)[iu]
        exceed+=valid&(np.abs(null)>=np.abs(observed[iu])-1e-14)
        if (b+1)%1000==0:print(f'Residual permutations {b+1}/{n_permutations}',flush=True)
    pvalues=(1+exceed)/(n_permutations+1);pvalues[~valid]=np.nan
    boot=np.full((n_bootstrap,len(iu[0])),np.nan)
    for b in range(n_bootstrap):
        draw=rng.integers(0,n,n);boot[b]=correlation(E[draw])[iu]
    lower=np.full(len(iu[0]),np.nan);upper=lower.copy()
    if valid.any():lower[valid],upper[valid]=np.nanquantile(boot[:,valid],[.025,.975],axis=0)
    ranked=np.full_like(E,np.nan)
    for j in columns:ranked[:,j]=rankdata(E[:,j])
    spearman=correlation(ranked)[iu]
    edges=pd.DataFrame(dict(roi_i=names[iu[0]],roi_j=names[iu[1]],n=n,r=observed[iu],
        p_permutation=pvalues,q_fdr=c.bh(pvalues),ci_low=lower,ci_high=upper,r_spearman=spearman,
        status=np.where(valid,'ok','constant_or_unavailable_organ')))
    edges['significant']=edges.q_fdr.lt(.05)&edges.status.eq('ok')
    blocks_table=pd.DataFrame(dict(PID=d.PID,block=labels))
    return edges,observed,blocks_table


def load_stage04(source):
    source=Path(source)
    if not (source/'complete.json').is_file():raise ValueError('Stage 04 is not complete')
    hashes=json.loads((source/'output_hashes.json').read_text())
    for name,expected in hashes.items():
        if c.sha(source/name)!=expected:raise ValueError('Stage 04 output changed since completion: '+name)
    d=pd.read_csv(source/'analysis_subjects.csv',dtype={'PID':str,'subject_key':str})
    if d.PID.duplicated().any() or d.subject_key.duplicated().any():raise ValueError('Duplicated subjects')
    with np.load(source/'organ_deviation.npz',allow_pickle=False) as z:
        if not np.array_equal(z['PID'],d.PID.to_numpy(str)):raise ValueError('NPZ/metadata PID mismatch')
        A=z['A'].copy();names=z['roi_names'].astype(str);mask=z['reference'].astype(bool)
    if A.shape!=(len(d),len(names)) or not np.isfinite(A).all() or (A<0).any():raise ValueError('Invalid A matrix')
    if not np.array_equal(d.is_young_reference.to_numpy(bool),mask):raise ValueError('Reference membership mismatch')
    return d,A,names,mask,hashes


def trajectory_similarity(source,names):
    curves=pd.read_csv(Path(source)/'organ_gam_predictions.csv')
    if curves.duplicated(['age','roi']).any():raise ValueError('Duplicated trajectory grid')
    grid=curves.pivot(index='age',columns='roi',values='predicted').reindex(columns=names)
    # Grid points are deterministic model predictions; descriptive r only, no P values.
    return correlation(grid.to_numpy()),grid


MAIN_PDFS = (
    'A_trajectory_vs_residual_coaging.pdf',
    'B_individual_systemic_residual_heatmap.pdf',
    'C_residual_coaging_matrix.pdf',
    'D_organ_coaging_strength.pdf',
    'E_residual_coaging_effect_distribution.pdf',
    'F_representative_residual_pairs.pdf',
)
SUPPLEMENTARY_PDFS = (
    'S1_shared_trajectory_similarity.pdf',
    'S2_positive_coaging_network.pdf',
    'S3_reference_membership_sensitivity.pdf',
)


def validate_plot_inputs(out, d, E, names, edges, R, trajectory_R, all_R):
    """Fail before drawing if cohort, saved residuals, matrices or inference disagree."""
    names = np.asarray(names, str)
    E = np.asarray(E, float)
    p = len(names)
    iu = np.triu_indices(p, 1)
    if len(set(names)) != p or p < 2 or d.PID.duplicated().any():
        raise ValueError('Duplicate organ/PID or fewer than two organs')
    if E.shape != (len(d), p) or not np.isfinite(E).all():
        raise ValueError('Plots require complete finite residuals; no subject removal or imputation')
    if np.any(E.std(axis=0, ddof=1) <= 1e-12):
        raise ValueError('Constant residual organ cannot be displayed as a valid co-aging edge')
    if not np.isfinite(d[['age', 'BMI']].to_numpy(float)).all() or not d.gender.isin(['M', 'F']).all():
        raise ValueError('Invalid analysis covariates')
    saved = pd.read_csv(Path(out) / 'organ_gam_residuals.csv', dtype={'PID': str})
    cohort = pd.read_csv(Path(out) / 'analysis_subjects.csv', dtype={'PID': str})
    if list(saved.columns) != ['PID', *names] or not np.array_equal(saved.PID, d.PID.astype(str)):
        raise ValueError('Residual CSV PID/organ order must exactly match the analysis cohort')
    if not np.array_equal(cohort.PID, d.PID.astype(str)):
        raise ValueError('analysis_subjects.csv PID order differs from plotted cohort')
    for field in ['age', 'BMI']:
        np.testing.assert_allclose(cohort[field], d[field], rtol=1e-12, atol=1e-12)
    if not np.array_equal(cohort.gender, d.gender):
        raise ValueError('Analysis gender metadata mismatch')
    np.testing.assert_allclose(saved[names].to_numpy(), E, rtol=1e-10, atol=1e-12)
    for label, matrix in [('residual', R), ('trajectory', trajectory_R), ('all-cohort', all_R)]:
        matrix = np.asarray(matrix, float)
        if matrix.shape != (p, p):
            raise ValueError(label + ' matrix shape mismatch')
        np.testing.assert_allclose(matrix, matrix.T, equal_nan=True, atol=1e-10)
        valid = np.isfinite(np.diag(matrix))
        np.testing.assert_allclose(np.diag(matrix)[valid], 1, atol=1e-10)
    np.testing.assert_allclose(R, correlation(E), atol=1e-10)
    if len(edges) != p * (p - 1) // 2:
        raise ValueError('Edge count differs from expected upper triangle')
    if not np.array_equal(edges.roi_i, names[iu[0]]) or not np.array_equal(edges.roi_j, names[iu[1]]):
        raise ValueError('Edge order differs from roi_names upper triangle')
    np.testing.assert_allclose(edges.r, R[iu], equal_nan=True, atol=1e-10)
    np.testing.assert_allclose(edges.q_fdr, c.bh(edges.p_permutation), equal_nan=True, atol=1e-12)
    expected_significant = edges.status.eq('ok') & edges.q_fdr.lt(.05)
    if not np.array_equal(edges.significant, expected_significant) or not edges.n.eq(len(d)).all():
        raise ValueError('Edge significance/cohort counts inconsistent')
    if not edges.status.eq('ok').all():
        raise ValueError('Invalid edges require resolution before complete-cohort visualization')


def descriptive_spearman(x, y):
    """Rank correlation only; organ-pair edges are not independent test observations."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 2 or np.ptp(x) <= 1e-12 or np.ptp(y) <= 1e-12:
        return np.nan
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def summarize_coaging_effects(edges):
    """Descriptive visualization-derived summary; not a new inferential endpoint."""
    valid = edges[edges.status.eq('ok') & np.isfinite(edges.r)]
    r = valid.r.to_numpy(float)
    if not len(r):
        raise ValueError('No valid co-aging effects to summarize')
    q25, median, q75 = np.percentile(r, [25, 50, 75])
    sig = valid.q_fdr.lt(.05)
    return pd.DataFrame([dict(
        n_edges=len(r), median_r=median, q25=q25, q75=q75,
        min_r=r.min(), max_r=r.max(), n_positive=int((r > 0).sum()),
        n_negative=int((r < 0).sum()), n_significant=int(sig.sum()),
        n_significant_positive=int((sig & valid.r.gt(0)).sum()),
        n_significant_negative=int((sig & valid.r.lt(0)).sum()),
    )])


def compute_extended_node_scores(edges, names):
    """Descriptive mean/median r, retaining the legacy strength and degree definitions."""
    rows = []
    for name in names:
        es = edges[edges.roi_i.eq(name) | edges.roi_j.eq(name)]
        complete = len(es) == len(names) - 1 and np.isfinite(es.r).all()
        rows.append(dict(
            roi=name, mean_coaging_r=es.r.mean() if complete else np.nan,
            median_coaging_r=es.r.median() if complete else np.nan,
            absolute_strength=es.r.abs().sum() if complete else np.nan,
            significant_degree=int(es.significant.sum()),
            significant_positive_degree=int((es.significant & es.r.gt(0)).sum()),
            significant_negative_degree=int((es.significant & es.r.lt(0)).sum()),
        ))
    return pd.DataFrame(rows)


def compute_systemic_residual_scores(d, E, names):
    """Organ-wise residual SD scaling, never young-reference standardization.

    Descriptive visualization-derived summary; not a new inferential endpoint.
    Retain residual means: Z=E/SD(E), with no second centering operation.
    """
    E = np.asarray(E, float)
    if E.shape != (len(d), len(names)) or not np.isfinite(E).all() or d.PID.duplicated().any():
        raise ValueError('Invalid complete-cohort residual matrix or duplicated PID')
    sd = E.std(axis=0, ddof=1)
    if np.any(sd <= 1e-12):
        raise ValueError('Systemic residual score is undefined for constant organs')
    Z = E / sd
    table = d[['PID', 'age', 'gender', 'BMI']].reset_index(drop=True).copy()
    table['global_residual_score'] = Z.mean(axis=1)
    for j, name in enumerate(names):
        table[f'{name}_residual_z'] = Z[:, j]
    return table, Z


def _pair_label(row, short=False):
    return '–'.join(c.format_organ_name(name, short=short) for name in [row.roi_i, row.roi_j])


def _select_joint_annotations(table):
    """Four distinct edges, deterministic effect-based selection with tie breakers."""
    chosen, used = [], set()
    negative = table[table.trajectory_shape_r_descriptive.lt(0)]
    specifications = [
        ('most_negative_trajectory', table, 'trajectory_shape_r_descriptive', True),
        ('most_positive_trajectory', table, 'trajectory_shape_r_descriptive', False),
        ('strongest_negative_trajectory', negative, 'r_analysis', False),
        ('strongest_residual', table, 'r_analysis', False),
    ]
    for category, candidates, value, ascending in specifications:
        ranked = candidates.sort_values([value, 'roi_i', 'roi_j'], ascending=[ascending, True, True])
        ranked = ranked.loc[~ranked.index.isin(used)]
        if len(ranked):
            row = ranked.iloc[0].copy()
            used.add(ranked.index[0])
            row['selection_category'] = category
            row['label'] = _pair_label(row, short=True)
            chosen.append(row)
    return pd.DataFrame(chosen)


def plot_trajectory_vs_residual_coaging(out, comparison, edges):
    """Two-group residual co-aging scatter with descriptive marginal densities."""
    out = Path(out)
    valid = np.isfinite(comparison[['trajectory_shape_r_descriptive', 'r_analysis']]).all(axis=1)
    table = comparison.loc[valid].reset_index(drop=True)
    if table.empty:
        raise ValueError('No pairs with defined trajectory similarity and residual correlation')
    x = table.trajectory_shape_r_descriptive.to_numpy()
    y = table.r_analysis.to_numpy()
    summary = summarize_coaging_effects(edges).iloc[0]
    rho = descriptive_spearman(x, y)
    pd.DataFrame([dict(n_pairs_total=len(comparison), n_pairs_displayed=len(table),
                       n_pairs_undefined_trajectory=int((~valid).sum()),
                       n_positive=int(summary.n_positive), n_significant=int(summary.n_significant),
                       descriptive_spearman_rho=rho)]).to_csv(out/'trajectory_vs_residual_summary.csv', index=False)
    selected = _select_joint_annotations(table)
    selected.to_csv(out/'trajectory_vs_residual_labeled_pairs.csv', index=False)
    from matplotlib.lines import Line2D
    from scipy.stats import gaussian_kde

    # Match existing inference by pair identity, without altering exported tables.
    pair_index = pd.MultiIndex.from_frame(table[['roi_i', 'roi_j']])
    significance = edges.set_index(['roi_i', 'roi_j'])['significant'].reindex(pair_index)
    if significance.isna().any():
        raise ValueError('Missing significance for a displayed organ pair')
    significant = significance.to_numpy(dtype=bool)
    groups = [('Opposing', x < 0, '#4C72B0'),
              ('Concordant', x >= 0, '#C44E52')]
    margin = max(float(np.ptp(y)) * .09, .02)
    ylim = (float(y.min())-margin, float(y.max())+margin)

    with plt.rc_context({'font.family': 'sans-serif', 'font.size': 10,
                         'axes.labelsize': 11, 'xtick.labelsize': 9,
                         'ytick.labelsize': 9, 'text.color': 'black',
                         'axes.labelcolor': 'black', 'pdf.fonttype': 42,
                         'savefig.transparent': False}):
        fig = plt.figure(figsize=(7.8, 7.0), facecolor='white')
        grid = fig.add_gridspec(2, 2, width_ratios=(5, 1), height_ratios=(1, 5),
                               left=.13, right=.97, bottom=.12, top=.93,
                               hspace=.10, wspace=.06)
        ax = fig.add_subplot(grid[1, 0])
        top = fig.add_subplot(grid[0, 0], sharex=ax)
        right = fig.add_subplot(grid[1, 1], sharey=ax)
        key = fig.add_subplot(grid[0, 1])
        key.set_axis_off()
        for panel in (ax, top, right):
            panel.set_facecolor('white')
            panel.grid(False)
        ax.axvspan(-1.02, 0, color='#4C72B0', alpha=.045, zorder=0)
        ax.axvspan(0, 1.02, color='#C44E52', alpha=.045, zorder=0)
        ax.axvline(0, color='#BBBBBB', linestyle='--', linewidth=.7, zorder=1)
        ax.axhline(0, color='#BBBBBB', linestyle='--', linewidth=.7, zorder=1)
        for is_significant in (False, True):
            for _, group, color in groups:
                mask = group & (significant == is_significant)
                ax.scatter(x[mask], y[mask], s=52 if is_significant else 38,
                           color=color, alpha=.9 if is_significant else .45,
                           edgecolors='#333333' if is_significant else 'none',
                           linewidths=.5 if is_significant else 0,
                           zorder=4 if is_significant else 3, rasterized=False)

        # KDEs are display summaries only; degenerate groups use a simple rug.
        for _, group, color in groups:
            for panel, values, limits, vertical in (
                    (top, x[group], (-1.02, 1.02), False),
                    (right, y[group], ylim, True)):
                if not len(values):
                    continue
                if len(values) < 2 or float(np.ptp(values)) < 1e-10:
                    if vertical:
                        panel.plot(np.zeros(len(values)), values, '_', color=color,
                                   markersize=5, clip_on=False)
                    else:
                        panel.plot(values, np.zeros(len(values)), '|', color=color,
                                   markersize=5, clip_on=False)
                    continue
                positions = np.linspace(*limits, 400)
                density = gaussian_kde(values)(positions)
                if not vertical:
                    density[(positions < 0) if values[0] >= 0 else (positions >= 0)] = 0
                    panel.fill_between(positions, density, color=color, alpha=.22, linewidth=0)
                    panel.plot(positions, density, color=color, linewidth=.8)
                else:
                    panel.fill_betweenx(positions, 0, density, color=color, alpha=.22, linewidth=0)
                    panel.plot(density, positions, color=color, linewidth=.8)
        top.set_ylim(bottom=0)
        right.set_xlim(left=0)
        top.set_axis_off()
        right.set_axis_off()
        ax.set(xlim=(-1.02, 1.02), ylim=ylim,
               xlabel='Shared aging-trajectory similarity, r', ylabel='Residual co-aging, r')
        ax.set_xticks([-1, -.5, 0, .5, 1])
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
        for spine in ('left', 'bottom'):
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_color('black')
            ax.spines[spine].set_linewidth(.8)
        ax.tick_params(axis='both', colors='black', width=.8, direction='out',
                       top=False, right=False)
        rho_text = ax.text(.03, .97, f'Spearman ρ = {rho:.2f}', transform=ax.transAxes,
                           ha='left', va='top', fontsize=10)
        for xpos, label in ((.25, 'Opposing trajectories'), (.75, 'Concordant trajectories')):
            top.text(xpos, 1.06, label, transform=top.transAxes,
                     ha='center', va='bottom', fontsize=10)
        fig.text(.035, .975, 'A', fontsize=15, fontweight='bold', va='top')
        handles = [Line2D([], [], marker='o', linestyle='none', markersize=7,
                          markerfacecolor='#999999', markeredgecolor='#333333',
                          markeredgewidth=.5, alpha=.9, label='BH q < 0.05'),
                   Line2D([], [], marker='o', linestyle='none', markersize=6,
                          markerfacecolor='#999999', markeredgecolor='none',
                          alpha=.45, label='Not significant')]
        key.legend(handles=handles, loc='center', frameon=False, fontsize=8,
                   handletextpad=.4, borderaxespad=0)

        # Select deterministic offsets that avoid prior labels and crowded points.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        occupied = [rho_text.get_window_extent(renderer).expanded(1.08, 1.15)]
        point_pixels = ax.transData.transform(np.column_stack((x, y)))
        offsets = [(dx, dy) for dy in (12, -12, 26, -26, 40, -40)
                   for dx in (8, -8, 30, -30)]
        for row in selected.itertuples():
            px, py = row.trajectory_shape_r_descriptive, row.r_analysis
            candidates = []
            for dx, dy in offsets:
                label = ax.annotate(_pair_label(row, short=True), xy=(px, py),
                                    xytext=(dx, dy), textcoords='offset points',
                                    ha='left' if dx > 0 else 'right',
                                    va='bottom' if dy > 0 else 'top', fontsize=7, color='black')
                box = label.get_window_extent(renderer).expanded(1.08, 1.2)
                collisions = sum(box.overlaps(other) for other in occupied)
                outside = not (ax.bbox.contains(box.x0, box.y0) and
                               ax.bbox.contains(box.x1, box.y1))
                crowded = sum(box.contains(*point) for point in point_pixels)
                candidates.append((1000*outside + 100*collisions + crowded,
                                   abs(dx)+abs(dy), dx, dy, box))
                label.remove()
            _, _, dx, dy, box = min(candidates, key=lambda item: item[:2])
            occupied.append(box)
            ax.annotate(_pair_label(row, short=True), xy=(px, py), xytext=(dx, dy),
                        textcoords='offset points', ha='left' if dx > 0 else 'right',
                        va='bottom' if dy > 0 else 'top', fontsize=7, color='black',
                        arrowprops=dict(arrowstyle='-', color='#999999', linewidth=.5),
                        zorder=5)
        # save_pdf uses transparent=True; an explicit figure patch keeps the page white.
        from matplotlib.patches import Rectangle
        fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure,
                                 facecolor='white', edgecolor='none', zorder=-10))
        c.save_pdf(fig, out/'figures'/MAIN_PDFS[0])


def plot_individual_residual_heatmap(out, scores, Z, names, order):
    from matplotlib.colors import TwoSlopeNorm
    subject_order = np.argsort(scores.global_residual_score.to_numpy(), kind='stable')
    limit = c.robust_symmetric_limit(Z)
    fig, ax = plt.subplots(figsize=(12, 6), layout='constrained')
    # Vector cells keep the heatmap editable in the PDF.
    im = ax.pcolormesh(Z[subject_order][:, order].T, shading='flat',
                       cmap=c.diverging_cmap(),
                       norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), rasterized=False)
    ax.invert_yaxis()
    ax.set_yticks(np.arange(len(names))+.5, [c.format_organ_name(names[i]) for i in order])
    ax.set_xticks([])
    ax.set_xlabel('Subjects ordered by systemic residual aging score')
    ax.set_title('B. Individual residual aging profiles reveal coordinated multisystem deviations', fontsize=12)
    fig.colorbar(im, ax=ax, fraction=.03, pad=.02, extend='both',
                 label='Age-, sex-, and BMI-adjusted organ residual (SD)')
    c.save_pdf(fig, Path(out)/'figures'/MAIN_PDFS[1])


def plot_residual_coaging_matrix(out, R, names, order, summary, ax=None):
    from matplotlib.colors import LinearSegmentedColormap

    base_cmap = c.diverging_cmap()
    positive_cmap = LinearSegmentedColormap.from_list(
        'positive_original', base_cmap(np.linspace(0.5, 1.0, 256)))
    standalone = ax is None
    matrix = R[np.ix_(order, order)].copy()
    matrix[np.tril_indices(len(matrix))] = np.nan
    if standalone:
        fig, ax = plt.subplots(figsize=(9, 8.5), layout='constrained')
    else:
        fig = ax.figure
    # Integer row centers match the lollipop positions exactly.
    boundaries = np.arange(len(names)+1)-.5
    im = ax.pcolormesh(boundaries, boundaries, np.ma.masked_invalid(matrix),
                       vmin=0, vmax=1, cmap=positive_cmap, shading='flat', rasterized=False)
    ax.set_ylim(len(names)-.5, -.5)
    ax.set_aspect('equal' if standalone else 'auto')
    labels = [c.format_organ_name(names[i]) for i in order]
    ax.set_xticks(np.arange(len(names)), labels, rotation=45, ha='left', fontsize=9)
    ax.set_yticks(np.arange(len(names)), labels, fontsize=9)
    ax.tick_params(length=0)
    ax.tick_params(axis='x', top=True, labeltop=True, bottom=False, labelbottom=False)
    ax.set_title('C. Residual co-aging architecture across organs', fontsize=12, pad=12)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if standalone:
        fig.colorbar(im, ax=ax, fraction=.035, pad=.03,
                     label='Residual co-aging Pearson r', ticks=np.linspace(0, 1, 6))
        fig.supxlabel(f'Positive edges: {int(summary.n_positive)}/{int(summary.n_edges)}   |   '
                      f'BH q < 0.05: {int(summary.n_significant)}/{int(summary.n_edges)}   |   '
                      f'Negative significant edges: {int(summary.n_significant_negative)}', fontsize=9)
        c.save_pdf(fig, Path(out)/'figures'/MAIN_PDFS[2])
    return im


def plot_organ_coaging_strength(out, nodes, ax=None):
    table = nodes.sort_values(['mean_coaging_r', 'roi'], ascending=[False, True], kind='stable')
    x = table.mean_coaging_r.to_numpy()
    y = np.arange(len(table))
    span = max(float(np.ptp(np.r_[0, x])), .1)
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')
    else:
        fig = ax.figure
    ax.hlines(y, 0, x, color='#BBBBBB', linewidth=1.4)
    ax.scatter(x, y, s=40, color='#B2182B', zorder=3)
    for yi, xi in zip(y, x):
        ax.text(xi+span*.025, yi, f'{xi:.2f}', va='center', fontsize=9)
    ax.set_yticks(y, [c.format_organ_name(n) for n in table.roi])
    if standalone:
        ax.invert_yaxis()
    else:
        ax.set_ylim(len(table)-.5, -.5)
        ax.tick_params(axis='y', left=False, labelleft=False)
    ax.set_xlim(min(0, float(x.min()))-span*.04, max(0, float(x.max()))+span*.16)
    ax.set(xlabel='Mean residual co-aging with other organs, r',
           title='D. Organ involvement in systemic co-aging')
    if standalone:
        c.save_pdf(fig, Path(out)/'figures'/MAIN_PDFS[3])


def plot_residual_coaging_combined(out, R, names, order, summary, nodes):
    fig, (ax_c, ax_d) = plt.subplots(1, 2, figsize=(14, 7), sharey=True,
                                    gridspec_kw={'width_ratios': [1.05, 1]})
    # Fixed common bounds and shared row centers preserve exact vertical alignment.
    fig.subplots_adjust(left=.12, right=.97, bottom=.29, top=.91, wspace=.16)
    im = plot_residual_coaging_matrix(out, R, names, order, summary, ax=ax_c)
    plot_organ_coaging_strength(out, nodes, ax=ax_d)
    ax_d.set_title('D. Organ involvement in systemic co-aging', fontsize=12, pad=12)
    # A separate colorbar axis leaves both panel heights and row positions intact.
    position = ax_c.get_position()
    colorbar_ax = fig.add_axes([position.x0, .065, position.width, .018])
    fig.colorbar(im, cax=colorbar_ax, orientation='horizontal',
                 label='Residual co-aging Pearson r', ticks=np.linspace(0, 1, 6))
    c.save_pdf(fig, Path(out)/'figures'/'C_D_residual_coaging_combined.pdf')


def plot_coaging_effect_distribution(out, edges, summary, seed=20260917):
    r = edges.loc[edges.status.eq('ok') & np.isfinite(edges.r), 'r'].to_numpy()
    rng = np.random.default_rng(seed)
    color = '#B2182B'
    fig, ax = plt.subplots(figsize=(5, 6), layout='constrained')
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.yaxis.grid(True, color='#DDDDDD', linestyle='--', linewidth=.6)

    ax.scatter(-.24+rng.uniform(-.075, .075, len(r)), r, s=30, alpha=.7,
               color=color, edgecolors='white', linewidths=.4, zorder=3)
    ax.boxplot(r, vert=True, positions=[0], widths=.12, whis=(0, 100),
               showfliers=False, notch=True, patch_artist=True, manage_ticks=False,
               boxprops=dict(facecolor=color, edgecolor=color, alpha=.7),
               medianprops=dict(color='black', linewidth=1.5),
               whiskerprops=dict(color=color, linewidth=1),
               capprops=dict(color=color, linewidth=1), zorder=4)
    violin_center = .12
    violin = ax.violinplot(r, positions=[violin_center], widths=.65,
                           showmeans=False, showmedians=False, showextrema=False)
    for body in violin['bodies']:
        for path in body.get_paths():
            path.vertices[:, 0] = np.maximum(path.vertices[:, 0], violin_center)
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_linewidth(.8)
        body.set_alpha(.33)
        body.set_zorder(2)

    note = (f'Median r = {summary.median_r:.2f}\nIQR = {summary.q25:.2f}–{summary.q75:.2f}'
            f'\nRange = {summary.min_r:.2f}–{summary.max_r:.2f}'
            f'\nPositive edges: {int(summary.n_positive)}/{int(summary.n_edges)}'
            f'\nBH q < 0.05: {int(summary.n_significant)}/{int(summary.n_edges)}')
    # Reserve headroom above the observed values for the five-line summary.
    span = max(float(np.ptp(r)), .1)
    ax.set(xlim=(-.43, .53), ylim=(float(r.min())-.08*span, float(r.max())+.55*span),
           ylabel='Residual co-aging, r',
           title='E. Distribution of residual co-aging effects')
    ax.set_xticks([0], ['All edges'])
    ax.text(.04, .97, note, transform=ax.transAxes, va='top', ha='left',
            fontsize=9, color='black', linespacing=1.3,
            bbox=dict(facecolor='white', edgecolor='none', pad=2))
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(1.1)
    ax.tick_params(axis='both', colors='black', width=1, labelsize=9)
    ax.title.set_fontsize(11)
    ax.yaxis.label.set_fontsize(11)
    c.save_pdf(fig, Path(out)/'figures'/MAIN_PDFS[4])


def select_representative_pairs(edges):
    """Four significant effects spanning the spectrum, never ordered primarily by q.

    Distance to the target is primary. Among equally close edges (1e-12), favor
    organ diversity, then alphabetical order. Report unavoidable repeated organs.
    """
    valid = edges[edges.status.eq('ok') & edges.significant & np.isfinite(edges.r)].copy()
    selected, usage, used = [], {}, set()
    for category, quantile in [('strongest', 1.), ('upper_quartile', .75), ('median', .5), ('lower_quartile', .25)]:
        if len(valid) == len(used):
            break
        target = float(valid.r.quantile(quantile))
        available = valid.loc[~valid.index.isin(used)].copy()
        distances = (available.r-target).abs()
        available = available[np.isclose(distances, distances.min(), rtol=0, atol=1e-12)]
        available['_overuse'] = [sum(usage.get(n, 0) >= 2 for n in (r.roi_i, r.roi_j)) for r in available.itertuples()]
        available['_usage'] = [sum(usage.get(n, 0) for n in (r.roi_i, r.roi_j)) for r in available.itertuples()]
        winner = available.sort_values(['_overuse', '_usage', 'roi_i', 'roi_j']).iloc[0]
        used.add(winner.name)
        row = valid.loc[winner.name].copy()
        row['selection_category'] = category
        row['target_r'] = target
        row['distance_to_target'] = abs(row.r-target)
        selected.append(row)
        for name in [row.roi_i, row.roi_j]:
            usage[name] = usage.get(name, 0)+1
    result = pd.DataFrame(selected, columns=[*edges.columns, 'selection_category', 'target_r', 'distance_to_target'])
    result['max_selected_organ_appearances'] = max(usage.values(), default=0)
    return result.reset_index(drop=True)


def plot_representative_residual_pairs(out, d, Z, names, selected):
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.8), layout='constrained')
    norm = Normalize(float(d.age.min()), float(d.age.max()))
    for ax in axs.flat:
        ax.set_axis_off()
    for ax, row in zip(axs.flat, selected.itertuples()):
        ax.set_axis_on()
        i, j = list(names).index(row.roi_i), list(names).index(row.roi_j)
        x, y = Z[:, i], Z[:, j]
        ax.scatter(x, y, c=d.age, norm=norm, cmap='viridis', s=9, alpha=.45,
                   edgecolors='none', rasterized=True)
        xx = np.array([x.min(), x.max()])
        ax.plot(xx, np.polyval(np.polyfit(x, y, 1), xx), color='#333333', linewidth=1.3)
        ax.set(xlabel=c.format_organ_name(row.roi_i)+' residual (SD)',
               ylabel=c.format_organ_name(row.roi_j)+' residual (SD)',
               title=_pair_label(row))
        ax.text(.03, .97, f'r = {row.r:.2f}\n95% CI: {row.ci_low:.2f} to {row.ci_high:.2f}'
                f'\nBH q = {row.q_fdr:.3g}\nn = {int(row.n)}', transform=ax.transAxes,
                va='top', fontsize=9, bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=2))
    if len(selected) < 4:
        ax = axs.flat[len(selected)]
        ax.text(.5, .5, f'Only {len(selected)} distinct significant pair(s) available',
                transform=ax.transAxes, ha='center', va='center')
    fig.colorbar(ScalarMappable(norm=norm, cmap='viridis'), ax=list(axs.flat), fraction=.025,
                 pad=.02, label='Age (years)')
    fig.suptitle('F. Representative individual-level residual co-aging associations', fontsize=13)
    c.save_pdf(fig, Path(out)/'figures'/MAIN_PDFS[5])


def plot_supplementary_trajectory_similarity(out, trajectory_R, names, order):
    c.corrplot(trajectory_R, names, Path(out)/'figures'/SUPPLEMENTARY_PDFS[0],
               'Trajectory shape r (descriptive only)', order=order)


def plot_supplementary_positive_network(out, edges, names, order):
    c.chord(edges, names, order, Path(out)/'figures'/SUPPLEMENTARY_PDFS[1], 'positive')


def plot_reference_membership_sensitivity(out, comparison):
    """Reference-cohort / nuisance-refit sensitivity, descriptive architecture only."""
    valid = np.isfinite(comparison[['r_all_descriptive', 'r_analysis']]).all(axis=1)
    table = comparison.loc[valid]
    x, y = table.r_all_descriptive.to_numpy(), table.r_analysis.to_numpy()
    if not len(x):
        raise ValueError('No valid paired sensitivity edges')
    delta = y-x
    q25, median, q75 = np.percentile(delta, [25, 50, 75])
    rho = descriptive_spearman(x, y)
    summary = pd.DataFrame([dict(n_edges=len(x), descriptive_spearman_rho=rho,
                                 median_delta_r=median, q25_delta_r=q25, q75_delta_r=q75,
                                 delta_definition='r_analysis - r_all_descriptive')])
    summary.to_csv(Path(out)/'reference_membership_sensitivity_summary.csv', index=False)
    fig, ax = plt.subplots(figsize=(6.8, 6.2), layout='constrained')
    ax.scatter(x, y, s=25, color='#2B6CA3', alpha=.7, edgecolors='none')
    ax.plot([-1, 1], [-1, 1], '--', color='#AAAAAA', linewidth=1)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect='equal',
           xlabel='All subjects: residual r (descriptive)', ylabel='Analysis cohort: residual r',
           title='S3. Reference-cohort / nuisance-refit sensitivity')
    ax.text(.04, .96, f'Descriptive Spearman rho = {rho:.2f}\nMedian Δr = {median:.3f}'
            f'\nIQR Δr = {q25:.3f}–{q75:.3f}', transform=ax.transAxes, va='top', fontsize=10)
    c.save_pdf(fig, Path(out)/'figures'/SUPPLEMENTARY_PDFS[2])
    return summary


def plot_results(out, d, E, names, edges, R, trajectory_R, grid, all_R, seed=20260917):
    """Validate once, export descriptive tables, and orchestrate independent panels."""
    c.fonts()
    out = Path(out)
    names = np.asarray(names, str)
    validate_plot_inputs(out, d, E, names, edges, R, trajectory_R, all_R)
    (out/'figures').mkdir(exist_ok=True)
    order = c.correlation_cluster_order(R)
    pd.DataFrame({'order': np.arange(len(names)), 'roi': names[order]}).to_csv(out/'heatmap_cluster_order.csv', index=False)
    iu = np.triu_indices(len(names), 1)
    comparison = pd.DataFrame(dict(roi_i=names[iu[0]], roi_j=names[iu[1]],
                                  r_all_descriptive=all_R[iu], r_analysis=R[iu],
                                  trajectory_shape_r_descriptive=trajectory_R[iu]))
    nodes = compute_extended_node_scores(edges, names)
    nodes.to_csv(out/'coaging_node_scores_extended.csv', index=False)
    distribution = summarize_coaging_effects(edges)
    distribution.to_csv(out/'coaging_effect_distribution_summary.csv', index=False)
    scores, Z = compute_systemic_residual_scores(d, E, names)
    scores.to_csv(out/'individual_systemic_residual_score.csv', index=False)
    pd.DataFrame([dict(n_subjects=len(d), n_organs=len(names),
                       symmetric_color_limit=c.robust_symmetric_limit(Z), sd_ddof=1,
                       standardization='E / SD(E); no additional centering')]).to_csv(
                           out/'residual_heatmap_display_summary.csv', index=False)
    selected = select_representative_pairs(edges)
    selected.to_csv(out/'representative_pairs.csv', index=False)
    plot_trajectory_vs_residual_coaging(out, comparison, edges)
    plot_individual_residual_heatmap(out, scores, Z, names, order)
    cd_rois = nodes.sort_values(['mean_coaging_r', 'roi'],
                                ascending=[False, True], kind='stable').roi
    cd_order = pd.Index(names).get_indexer(cd_rois)
    plot_residual_coaging_matrix(out, R, names, cd_order, distribution.iloc[0])
    plot_organ_coaging_strength(out, nodes)
    plot_residual_coaging_combined(out, R, names, cd_order, distribution.iloc[0], nodes)
    plot_coaging_effect_distribution(out, edges, distribution.iloc[0], seed)
    plot_representative_residual_pairs(out, d, Z, names, selected)
    plot_supplementary_trajectory_similarity(out, trajectory_R, names, order)
    plot_supplementary_positive_network(out, edges, names, order)
    plot_reference_membership_sensitivity(out, comparison)
    for filename in MAIN_PDFS + SUPPLEMENTARY_PDFS:
        if not (out/'figures'/filename).is_file():
            raise RuntimeError('Missing figure: '+filename)
    return distribution.iloc[0].to_dict()


def run_analysis(source04,out_root,exclude_reference=True,k=6,n_permutations=4999,n_bootstrap=1000,rscript=None,seed=20260917):
    source04=Path(source04);d,A,names,mask,source_hashes=load_stage04(source04)
    keep=~mask if exclude_reference else np.ones(len(d),bool)
    if keep.sum()<=k+4:raise ValueError('Insufficient non-reference analysis cohort')
    cohort=d.loc[keep].reset_index(drop=True)
    settings=dict(stage='05',exclude_reference=exclude_reference,k=k,n_permutations=n_permutations,n_bootstrap=n_bootstrap,seed=seed,
        model='Refit Gaussian REML organ GAMs in analysis cohort: A ~ s(age,bs=cr,k=k)+male+BMI',
        inference='approximate within-sex/age-decade/BMI-half residual permutations; BH over 105 edges',
        ci='paired-row percentile bootstrap of fixed residuals; no nuisance refit or reference resampling',
        interpretation='conditional on frozen young reference and nuisance fits; exploratory approximate inference',
        trajectories='full stage04 cohort age grid; Pearson shape similarity, no P values',versions=c.versions(rscript))
    hashes=dict(source04=source_hashes,code=c.code_hashes())
    runid=hashlib.sha256(json.dumps([settings,hashes],sort_keys=True).encode()).hexdigest()[:12]
    out=Path(out_root)/('coaging_'+runid);out.mkdir(parents=True,exist_ok=True);(out/'complete.json').unlink(missing_ok=True)
    c.write_json(out/'config.json',dict(settings=settings,hashes=hashes,source04=str(source04.resolve()),
        n_stage04=len(d),n_reference=int(mask.sum()),n_analysis=len(cohort)))
    cohort.to_csv(out/'analysis_subjects.csv',index=False)
    d.assign(in_coaging_analysis=keep).to_csv(out/'coaging_cohort_audit.csv',index=False)
    # Refit on the selected cohort; contrast is not needed and may be out of its age range.
    c.fit_organs(cohort,A[keep],names,out,k,contrast=None,rscript=rscript,seed=seed)
    E=c.read_wide(out/'organ_gam_residuals.csv',cohort.PID,names)
    edges,R,blocks=residual_inference(E,cohort,names,n_permutations,n_bootstrap,seed)
    edges.to_csv(out/'coaging_edges.csv',index=False);blocks.to_csv(out/'permutation_blocks.csv',index=False)
    blocks.groupby('block').size().rename('n').to_csv(out/'permutation_block_counts.csv')
    all_E=c.read_wide(source04/'organ_gam_residuals.csv',d.PID,names);all_R=correlation(all_E)
    trajectory_R,grid=trajectory_similarity(source04,names)
    for filename,M in [('residual_correlation',R),('all_subject_residual_correlation_descriptive',all_R),('trajectory_similarity_descriptive',trajectory_R)]:
        pd.DataFrame(M,index=names,columns=names).to_csv(out/(filename+'.csv'),index_label='roi')
    iu=np.triu_indices(len(names),1)
    pd.DataFrame(dict(roi_i=names[iu[0]],roi_j=names[iu[1]],r_all_descriptive=all_R[iu],r_analysis=R[iu],
        trajectory_shape_r_descriptive=trajectory_R[iu])).to_csv(out/'coaging_sensitivity_comparison.csv',index=False)
    nodes=[]
    for roi in names:
        es=edges[(edges.roi_i==roi)|(edges.roi_j==roi)]
        nodes.append(dict(roi=roi,significant_degree=int(es.significant.sum()),
            significant_positive_degree=int((es.significant & es.r.gt(0)).sum()),
            significant_negative_degree=int((es.significant & es.r.lt(0)).sum()),
            absolute_strength=es.r.abs().sum() if es.r.notna().sum()==len(names)-1 else np.nan))
    pd.DataFrame(nodes).to_csv(out/'coaging_node_scores.csv',index=False)
    descriptive = plot_results(out,cohort,E,names,edges,R,trajectory_R,grid,all_R,seed=seed)
    summary=dict(n_stage04=len(d),n_analysis=len(cohort),n_reference_excluded=int(mask.sum()) if exclude_reference else 0,
        n_edges=len(edges),significant_edges=int(edges.significant.sum()),
        positive_significant=int((edges.significant & edges.r.gt(0)).sum()),negative_significant=int((edges.significant & edges.r.lt(0)).sum()),
        n_permutations=n_permutations,n_bootstrap=n_bootstrap)
    summary.update(n_organs=len(names), n_positive_edges=int(descriptive['n_positive']),
        n_negative_edges=int(descriptive['n_negative']), median_residual_r=float(descriptive['median_r']),
        q25_residual_r=float(descriptive['q25']), q75_residual_r=float(descriptive['q75']),
        min_residual_r=float(descriptive['min_r']), max_residual_r=float(descriptive['max_r']))
    c.write_json(out/'complete.json',summary)
    # Include new descriptive outputs without replacing the existing provenance logic.
    outputs = sorted([*out.glob('*.csv'), *out.glob('*.json'), *(out/'figures').glob('*.pdf')])
    c.write_json(out/'output_hashes.json', {str(path.relative_to(out)):c.sha(path)
                 for path in outputs if path.name != 'output_hashes.json'})
    print(json.dumps(summary,indent=2));print('Stage 05:',out,flush=True)
    return out,edges


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('source04');p.add_argument('out_root');p.add_argument('--permutations',type=int,default=4999);p.add_argument('--bootstrap',type=int,default=1000);p.add_argument('--include-reference',action='store_true')
    args=p.parse_args();run_analysis(args.source04,args.out_root,not args.include_reference,n_permutations=args.permutations,n_bootstrap=args.bootstrap)
