"""Shared provenance, GAM fitting and PDF plotting for stages 04 and 05."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import platform
import numpy as np
import pandas as pd
import scipy
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle, PathPatch
from matplotlib.path import Path as MplPath
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist
from statsmodels.stats.multitest import multipletests


def fonts():
    plt.rcParams.update({'font.family':'Arial','font.sans-serif':['Arial'], 'pdf.fonttype':42,
                        'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False));tmp.replace(path)


def bh(p):
    p=np.asarray(p,float);valid=np.isfinite(p)
    if np.any((p[valid]<0)|(p[valid]>1)):raise ValueError('Invalid P values')
    q=multipletests(np.where(valid,p,1),method='fdr_bh')[1];q[~valid]=np.nan
    return q


def r_executable(rscript=None):
    candidate=rscript or os.environ.get('GAM_RSCRIPT') or shutil.which('Rscript') or '/home/hanfei/miniconda3/envs/R452/bin/Rscript'
    path=shutil.which(str(candidate)) or candidate
    if not Path(path).is_file():raise FileNotFoundError('Provide Rscript with mgcv via rscript= or GAM_RSCRIPT')
    return str(Path(path).resolve())


def versions(rscript=None):
    r=subprocess.check_output([r_executable(rscript),'-e','cat(R.version.string,"; mgcv",as.character(packageVersion("mgcv")))'],text=True)
    return dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,R=r.strip())


def code_hashes():
    root=Path(__file__).parent
    return {name:sha(root/name) for name in ['organ_aging_common.py','organ_aging_gam.R','organ_vulnerability.py','coaging.py']}


def fit_organs(d,A,names,out,k=6,contrast=(30.,70.),rscript=None,seed=20260917):
    """REML Gaussian GAM per organ. Never silently extrapolate an age contrast."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    A=np.asarray(A,float);names=np.asarray(names,str)
    if A.shape!=(len(d),len(names)) or not np.isfinite(A).all():raise ValueError('Invalid organ outcomes')
    if len(set(names))!=len(names) or d.PID.duplicated().any():raise ValueError('Duplicate ROI/PID')
    if not isinstance(k,int) or k<4 or d.age.nunique()<k or len(d)<=k+4:raise ValueError('Insufficient sample/age support or invalid k')
    if not d.gender.isin(['M','F']).all() or not np.isfinite(d[['age','BMI']].to_numpy(float)).all():raise ValueError('Invalid covariates')
    if contrast is not None and not (d.age.min()<=contrast[0]<contrast[1]<=d.age.max()):
        raise ValueError('Contrast ages outside observed range; change explicit contrast, no extrapolation')
    low,high=contrast if contrast is not None else (np.nan,np.nan)
    with tempfile.TemporaryDirectory() as td:
        td=Path(td);d.to_csv(td/'subjects.csv',index=False)
        pd.DataFrame(A,columns=names).to_csv(td/'outcomes.csv',index=False)
        command=[r_executable(rscript),str(Path(__file__).with_name('organ_aging_gam.R')),
                 str(td/'subjects.csv'),str(td/'outcomes.csv'),str(out.resolve()),str(k),str(low),str(high),str(seed)]
        proc=subprocess.run(command,text=True,capture_output=True)
        (out/'R_fit.log').write_text(proc.stdout+'\n'+proc.stderr)
        if proc.returncode:raise RuntimeError('Organ GAM failed: '+proc.stderr[-3000:])
    tab=pd.read_csv(out/'organ_gam_statistics.csv')
    if list(tab.roi)!=list(names):raise ValueError('Backend ROI order mismatch')
    for field in ['p_age','p_contrast']:
        tab[field.replace('p_','q_')]=bh(tab[field])
    tab['significant_age']=tab.q_age.lt(.05)
    tab['basis_check_flag']=tab.k_index.lt(1)&tab.k_p.lt(.05)
    valid=tab.status.eq('ok')
    if not np.isfinite(tab.loc[valid,['p_age','edf']].to_numpy()).all():raise ValueError('Invalid GAM statistics')
    if contrast is not None and not np.isfinite(tab.loc[valid,'V_PET']).all():raise ValueError('Invalid contrast')
    tab.to_csv(out/'organ_gam_statistics.csv',index=False)
    return tab


def read_wide(path,pids,names):
    table=pd.read_csv(path,dtype={'PID':str})
    if table.PID.duplicated().any() or set(table.PID)!=set(pids):raise ValueError('PID mismatch: '+str(path))
    if set(table.columns)-{'PID'}!=set(names):raise ValueError('ROI mismatch: '+str(path))
    return table.set_index('PID').loc[list(pids),list(names)].to_numpy(float)


def save_pdf(fig,path):
    fig.savefig(path,bbox_inches='tight',transparent=True);plt.close(fig)


def corrplot(M,names,path,label,q=None,order=None):
    """Correlation-profile/average clustering; upper circle area = |r|, fixed [-1,1]."""
    fonts();M=np.asarray(M,float);names=np.asarray(names,str);n=len(names)
    if order is None:
        X=np.nan_to_num(M,nan=0.);np.fill_diagonal(X,0)
        dist=pdist(X,'correlation')
        order=leaves_list(linkage(np.clip(dist,0,2),'average')) if np.isfinite(dist).all() else np.arange(n)
    order=np.asarray(order);B=M[np.ix_(order,order)]
    Q=None if q is None else np.asarray(q)[np.ix_(order,order)]
    fig,ax=plt.subplots(figsize=(9,9));norm=Normalize(-1,1);cmap=plt.colormaps['RdBu_r']
    for i in range(n):
        ax.add_patch(Rectangle((i-.5,i-.5),1,1,color='#053061',lw=0))
        for j in range(i+1,n):
            if np.isfinite(B[i,j]):
                ax.add_patch(Circle((j,i),.42*np.sqrt(abs(B[i,j])),color=cmap(norm(B[i,j])),lw=0))
                if Q is not None and np.isfinite(Q[i,j]) and Q[i,j]<.05:ax.scatter(j,i,s=8,c='black',zorder=5)
    ax.set(xlim=(-.5,n-.5),ylim=(n-.5,-.5),aspect='equal',xticks=range(n),yticks=range(n))
    labels=[x.replace('_',' ') for x in names[order]]
    ax.set_xticklabels(labels,rotation=45,ha='left',rotation_mode='anchor',fontsize=9)
    ax.set_yticklabels(labels,fontsize=9);ax.xaxis.tick_top();ax.tick_params(length=0)
    for s in ax.spines.values():s.set_visible(False)
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=ax,fraction=.035,pad=.05);cb.set_label(label)
    if Q is not None:ax.text(.48,.08,'Black dot: approximate permutation BH q < 0.05',transform=ax.transAxes,fontsize=8)
    save_pdf(fig,path);return order


def chord(edges,names,order,path,sign):
    fonts();names=np.asarray(names)[order];n=len(names)
    chosen=edges[edges.significant & ((edges.r>0) if sign=='positive' else (edges.r<0))]
    theta=np.pi/2-np.arange(n)*2*np.pi/n;xy=np.c_[np.cos(theta),np.sin(theta)]
    positions=dict(zip(names,xy));fig,ax=plt.subplots(figsize=(10,10))
    cmap=LinearSegmentedColormap.from_list('coaging_sign',['#FCBBA1','#67000D'] if sign=='positive' else ['#C6DBEF','#013B7B']);norm=Normalize(0,1)
    for row in chosen.sort_values('r',key=abs).itertuples():
        p0=positions[row.roi_i];p1=positions[row.roi_j]
        curve=MplPath([p0,[0,0],p1],[MplPath.MOVETO,MplPath.CURVE3,MplPath.CURVE3])
        ax.add_patch(PathPatch(curve,facecolor='none',edgecolor=cmap(abs(row.r)),lw=1.2+4.8*abs(row.r),alpha=.35+.6*abs(row.r)))
    border='#9E1B1B' if sign=='positive' else '#2B6CA3'
    ax.add_patch(Circle((0,0),1,fill=False,edgecolor='#FCBBA1' if sign=='positive' else '#9ECAE1',lw=2))
    ax.scatter(xy[:,0],xy[:,1],s=110,facecolors='white',edgecolors=border,lw=1.6,zorder=5)
    for name,(x,y) in positions.items():
        ax.text(1.12*x,1.12*y,name.replace('_',' '),ha='left' if x>.05 else 'right' if x<-.05 else 'center',va='center',fontsize=10)
    ax.set(xlim=(-1.65,1.65),ylim=(-1.35,1.35),aspect='equal',title=f'{sign.capitalize()} residual co-aging ({len(chosen)} edges)');ax.axis('off')
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=ax,fraction=.035,pad=.02);cb.set_label('|Residual correlation r|')
    save_pdf(fig,path)


def diverging_cmap():
    """Shared zero-centered display palette; undefined cells are gray."""
    cmap = LinearSegmentedColormap.from_list(
        'organ_deviation_diverging',
        ['#2C5A92', '#92B4D6', '#F7F7F7', '#E29AA0', '#B2182B'], N=256)
    cmap.set_bad('#E8E8E8')
    return cmap


def robust_symmetric_limit(values, percentile=97.5):
    """Finite absolute percentile, with a defined scale for a degenerate display."""
    values = np.asarray(values, float)
    finite = np.abs(values[np.isfinite(values)])
    limit = float(np.percentile(finite, percentile)) if finite.size else 0.0
    return limit if limit > 0 else 1.0


def correlation_cluster_order(matrix):
    """Deterministic average linkage on complete correlation profiles.

    Use the legacy zero diagonal convention. Invalid profiles remain at the end;
    they are never filled with invented correlations for clustering.
    """
    matrix = np.asarray(matrix, float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError('Clustering requires a square correlation matrix')
    valid = np.flatnonzero(np.isfinite(np.diag(matrix)))
    invalid = np.flatnonzero(~np.isfinite(np.diag(matrix)))
    X = matrix[np.ix_(valid, valid)].copy()
    if not np.isfinite(X).all():
        raise ValueError('Missing correlations among valid organs')
    np.fill_diagonal(X, 0)
    if len(valid) > 1:
        distances = pdist(X, 'correlation')
        if np.isfinite(distances).all():
            valid = valid[leaves_list(linkage(np.clip(distances, 0, 2), 'average'))]
    return np.r_[valid, invalid]


def format_organ_name(name, short=False):
    """Use consistent display names; short aliases are limited to pair annotations."""
    aliases = {'skeletal_muscle': 'muscle', 'adrenal_glands': 'adrenal',
               'thyroid_gland': 'thyroid', 'subcutaneous_fat': 'SC fat',
               'torso_fat': 'torso fat'}
    return aliases.get(str(name), str(name).replace('_', ' ')) if short else str(name).replace('_', ' ')


def marginal_kde(ax, values, limits, orientation='x', color='#667788'):
    """Descriptive marginal KDE; no inference from density grid points."""
    from scipy.stats import gaussian_kde
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    grid = np.linspace(*limits, 256)
    if len(values) > 1 and np.std(values) > 1e-12:
        density = gaussian_kde(values)(grid)
        if orientation == 'x':
            ax.fill_between(grid, 0, density, color=color, alpha=0.25)
            ax.plot(grid, density, color=color, linewidth=1.5)
            ax.set_ylim(bottom=0)
        else:
            ax.fill_betweenx(grid, 0, density, color=color, alpha=0.25)
            ax.plot(density, grid, color=color, linewidth=1.5)
            ax.set_xlim(left=0)
    elif len(values):
        # A point mass has no nonsingular KDE; show its location without jitter.
        (ax.axvline if orientation == 'x' else ax.axhline)(values[0], color=color)
    (ax.set_xlim if orientation == 'x' else ax.set_ylim)(limits)
    ax.grid(False)
    ax.tick_params(axis='both', which='both', left=False, bottom=False,
                   labelleft=False, labelbottom=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
