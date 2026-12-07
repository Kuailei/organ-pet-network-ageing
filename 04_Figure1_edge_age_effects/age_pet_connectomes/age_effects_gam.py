"""Gaussian GAM age sensitivity analysis; Python interface to R mgcv (REML)."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import age_effects as linear

DEFAULT_RSCRIPT = '/home/hanfei/miniconda3/envs/R452/bin/Rscript'


def resolve_rscript(rscript=None):
    candidate = rscript or os.environ.get('GAM_RSCRIPT') or shutil.which('Rscript') or DEFAULT_RSCRIPT
    if not Path(candidate).is_file():
        raise FileNotFoundError('Set GAM_RSCRIPT or rscript to Rscript with mgcv installed')
    return str(candidate)


def fit_edges_gam(d, Y, names, out, k=6, rscript=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    if not isinstance(k, int) or k < 4:
        raise ValueError('k must be an integer >= 4 (spline basis dimension, unrelated to K=4000)')
    if Y.shape != (len(d), len(names)*(len(names)-1)//2) or not np.isfinite(Y).all():
        raise ValueError('Invalid edge array')
    if not np.isfinite(d[['age','BMI']].to_numpy(float)).all() or not d.gender.isin(['M','F']).all():
        raise ValueError('Invalid covariates')
    backend = Path(__file__).with_name('age_effects_gam_backend.R')
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        d.to_csv(td/'subjects.csv', index=False)
        pd.DataFrame(Y).to_csv(td/'edges.csv', index=False)
        subprocess.run([resolve_rscript(rscript), str(backend), str(td/'subjects.csv'),
                        str(td/'edges.csv'), str(out.resolve()), str(k)], check=True)
    edges = pd.read_csv(out/'gam_statistics.csv')
    i,j = np.triu_indices(len(names),1)
    edges.insert(1,'roi_i',np.asarray(names)[i]); edges.insert(2,'roi_j',np.asarray(names)[j])
    edges['n'] = len(d)
    valid = edges.status.eq('ok')
    if not np.isfinite(edges.loc[valid,['p_age','q_age','delta_std','edf']].to_numpy()).all():
        raise ValueError('Nonfinite GAM statistics')
    edges['significant_age'] = valid & edges.q_age.lt(.05)
    edges['basis_check_flag'] = valid & edges.k_p.lt(.05) & edges.k_index.lt(1)
    edges.to_csv(out/'edge_age_effects_gam.csv', index=False)
    return edges


def organ_scores(edges,names):
    rows=[]
    for roi in names:
        e=edges[(edges.roi_i==roi)|(edges.roi_j==roi)]
        complete=e.delta_std.notna().sum()==len(names)-1
        rows.append(dict(roi=roi,n_edges_valid=int(e.delta_std.notna().sum()),
            net_contrast=e.delta_std.mean() if complete else np.nan,
            mean_absolute_contrast=e.delta_std.abs().mean() if complete else np.nan,
            significant_age_edges=int(e.significant_age.sum())))
    return pd.DataFrame(rows)


def plot_results(out,d,names,edges,organs):
    linear.configure_plot_fonts()
    out=Path(out); fd=out/'figures';fd.mkdir(exist_ok=True)
    B=pd.DataFrame(linear.matrix(edges.delta_std.to_numpy(),names),index=names,columns=names)
    Q=pd.DataFrame(linear.matrix(edges.q_age.to_numpy(),names),index=names,columns=names)
    fig,ax,idx=linear.beta_corrplot_upper_hclust(B,Q)
    fig.axes[-1].set_ylabel('Standardized contrast: age P90 minus P10')
    ax.set_title('GAM age contrast; dots: overall age q < 0.05',y=1.23)
    fig.savefig(fd/'A_gam_contrast_corrplot.pdf',bbox_inches='tight',transparent=True);plt.close(fig)
    pd.DataFrame({'roi':np.asarray(names)[idx]}).to_csv(out/'heatmap_cluster_order.csv',index=False)
    # Overall smooth significance does not test this endpoint contrast.
    fig,ax=plt.subplots(figsize=(7,5))
    ax.hist(edges.edf.dropna(),bins=15,color='#4C78A8',edgecolor='white')
    ax.set(xlabel='Age smooth effective degrees of freedom',ylabel='Number of edges',
           title='EDF describes complexity; it is not a nonlinearity test')
    fig.savefig(fd/'C_gam_edf_distribution.pdf',bbox_inches='tight',transparent=True);plt.close(fig)
    curves=pd.read_csv(out/'gam_predictions.csv');points=pd.read_csv(out/'gam_adjusted_points.csv',dtype={'PID':str})
    selected=edges[edges.status.eq('ok')].sort_values(['q_age','edge_index']).head(4)
    selected.to_csv(out/'representative_edges_top4.csv',index=False)
    fig,axs=plt.subplots(2,2,figsize=(12,9),layout='constrained')
    for ax in axs.flat:ax.axis('off')
    for ax,row,color in zip(axs.flat,selected.itertuples(),['#4C78A8','#72B7B2','#E45756','#54A24B']):
        ax.axis('on');p=curves[curves.edge_index.eq(row.edge_index)];s=points[points.edge_index.eq(row.edge_index)]
        ax.scatter(s.age,s.adjusted,s=8,alpha=.28,color=color,edgecolors='none',rasterized=True)
        ax.plot(p.age,p.predicted,color=color,lw=2.2)
        ax.fill_between(p.age.to_numpy(),p.ci_low.to_numpy(),p.ci_high.to_numpy(),color=color,alpha=.16)
        ax.set_title(f'{linear.pretty_name(row.roi_i)} / {linear.pretty_name(row.roi_j)}',backgroundcolor='#F2F2F2')
        ax.text(.02,.98,f'EDF={row.edf:.2f}   R²={row.r_squared:.3f}\nP={row.p_age:.3g}   q={row.q_age:.3g}   n={row.n}',transform=ax.transAxes,va='top')
        lo,hi=ax.get_ylim();ax.set_ylim(lo,hi+.25*(hi-lo))
        ax.set(xlabel='Age (years)',ylabel='Adjusted connectivity');ax.spines[['top','right']].set_visible(False)
    fig.savefig(fd/'D_gam_representative_trajectories.pdf',bbox_inches='tight',transparent=True);plt.close(fig)
    for field,label,filename in [('net_contrast','Absolute mean signed P90–P10 contrast (SD units)','E_gam_net_contrast'),
        ('mean_absolute_contrast','Mean absolute P90–P10 contrast (SD units)','E_gam_absolute_contrast')]:
        q=organs.set_index('roi').loc[np.asarray(names)[idx]]
        fig,ax=plt.subplots(figsize=(6,8))
        colors=np.where(q[field]>=0,'#440154','#00A075') if field=='net_contrast' else '#708090'
        ax.barh(q.index.str.replace('_',' '),q[field].abs(),color=colors);ax.invert_yaxis()
        ax.set(xlabel=label,title='Descriptive organ contrast' + ('; purple + / green −' if field=='net_contrast' else ''))
        fig.savefig(fd/(filename+'.pdf'),bbox_inches='tight',transparent=True);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    axs[0].scatter(points.fitted,points.residual,s=1,alpha=.03,rasterized=True)
    axs[0].axhline(0,color='black',lw=1);axs[0].set(xlabel='Fitted connectivity',ylabel='Residual',title='Pooled descriptive residuals')
    axs[1].scatter(edges.edf,edges.k_index,s=14);axs[1].axhline(1,color='black',ls='--')
    axs[1].set(xlabel='EDF',ylabel='k-index',title='Check basis dimension flags in edge table')
    fig.savefig(fd/'F_gam_diagnostics.pdf',bbox_inches='tight',transparent=True);plt.close(fig)


def run_analysis(source,out_root,k=6,rscript=None):
    source=Path(source); rscript=resolve_rscript(rscript)
    versions=subprocess.check_output([rscript,'-e','cat(R.version.string,"; mgcv",as.character(packageVersion("mgcv")))'],text=True).strip()
    settings=dict(model='connectivity ~ s(age, bs="cr", k=k) + male + BMI_centered',k=k,
        family='Gaussian identity',smoothing='REML',fdr='BH over 105 overall age smooth tests; constant edges p=1',
        contrast='(prediction at age P90 - prediction at age P10) / sample SD(connectivity)',
        ci='pointwise approximate 95% Bayesian mean CI; smoothing uncertainty correction when available',
        caveat='Overall smooth p is NOT a test of nonlinearity or of endpoint contrast; EDF > 1 is descriptive',
        missingness='same complete-case cohort as linear analysis',R=versions)
    inputs=[source/'all_connectomes.npz',source/'selected_subjects.csv',Path(__file__),
            Path(__file__).with_name('age_effects_gam_backend.R'),Path(linear.__file__)]
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    runid=hashlib.sha256(json.dumps([settings,hashes],sort_keys=True).encode()).hexdigest()[:12]
    out=Path(out_root)/('age_effects_gam_'+runid);out.mkdir(parents=True,exist_ok=True)
    marker=out/'complete.json';marker.unlink(missing_ok=True)
    d,Y,names,audit=linear.load_data(source)
    d.to_csv(out/'analysis_subjects.csv',index=False);audit.to_csv(out/'analysis_cohort_audit.csv',index=False)
    edges=fit_edges_gam(d,Y,names,out,k,rscript);organs=organ_scores(edges,names)
    organs.to_csv(out/'organ_gam_scores.csv',index=False)
    le,_,_=linear.fit_edges(d,Y,names)
    comparison=edges.merge(le[['edge_index','beta_std','p_age','q_fdr','r_squared']],on='edge_index',suffixes=('_gam','_linear'),validate='one_to_one')
    comparison['delta_aic_gam_minus_linear']=comparison.aic_gam-comparison.aic_linear
    comparison.to_csv(out/'linear_gam_comparison.csv',index=False)
    for field in ['delta_std','q_age','edf']:
        pd.DataFrame(linear.matrix(edges[field].to_numpy(),names),index=names,columns=names).to_csv(out/(field+'_matrix.csv'))
    (out/'config.json').write_text(json.dumps(dict(settings=settings,hashes=hashes,source=str(source.resolve()),rscript=rscript),indent=2))
    plot_results(out,d,names,edges,organs)
    summary=dict(n_input=len(audit),n_analysis=len(d),n_excluded=len(audit)-len(d),n_edges=len(edges),
                 significant_overall_age=int(edges.significant_age.sum()),basis_check_flags=int(edges.basis_check_flag.sum()))
    marker.write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print(out)
    return out,edges,organs


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('out_root');p.add_argument('--k',type=int,default=6);p.add_argument('--rscript')
    a=p.parse_args();run_analysis(a.source,a.out_root,a.k,a.rscript)
