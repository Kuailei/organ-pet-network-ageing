"""Frozen numerical and ROI helpers from 01_spatial_compression_plateau.ipynb.
No notebook cells or batch jobs are executed when importing this module.
"""
import json
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.spatial import cKDTree

ALGO = dict(k=8, activation_weight=0.25, threshold=0.8,
            threshold_step=0.05, activation_step=0.02, max_rounds=400)

ROI = {
 'brain': ('organ', [41]), 'spleen': ('organ', [1]),
 'kidney': ('organ', [2]), 'liver': ('organ', [4]),
 'stomach': ('organ', [5]), 'pancreas': ('organ', [6]),
 'adrenal_glands': ('organ', [7]), 'lung': ('organ', [8]),
 'thyroid_gland': ('organ', [11]), 'intestine': ('organ', [12,13,14]),
 'heart': ('organ', [20]), 'subcutaneous_fat': ('tissue', [1]),
 'torso_fat': ('tissue', [2]), 'skeletal_muscle': ('tissue', [3]),
}

ROI['vertebrae'] = ('organ', [19])

QC_LABEL_MAPS = {'organ': {0: 'background',
           1: 'Spleen',
           2: 'Kidneys',
           3: 'Gallbladder',
           4: 'Liver',
           5: 'Stomach',
           6: 'Pancreas',
           7: 'Adrenal Glands',
           8: 'Lungs',
           9: 'Esophagus',
           10: 'Trachea',
           11: 'Thyroid Gland',
           12: 'Small Bowel',
           13: 'Duodenum',
           14: 'Colon',
           15: 'Urinary Bladder',
           16: 'Prostate',
           17: 'Kidney Cysts',
           18: 'Sacrum',
           19: 'Vertebraes',
           20: 'Heart',
           21: 'Aorta',
           22: 'Pulmonary Vein',
           23: 'Brachiocephalic Trunk',
           24: 'Subclavian Arteries',
           25: 'Common Carotid Arteries',
           26: 'Brachiocephalic Veins',
           27: 'Atrial Appendage Left',
           28: 'Vena Cavas',
           29: 'Portal Vein and Splenic Vein',
           30: 'Iliac Arteries',
           31: 'Iliac Venas',
           32: 'Humeruses',
           33: 'Scapulas',
           34: 'Claviculas',
           35: 'Femurs',
           36: 'Hips',
           37: 'Spinal Cord',
           38: 'Gluteus',
           39: 'Autochthons',
           40: 'Iliopsoas',
           41: 'Brain',
           42: 'Skull',
           43: 'Ribs',
           44: 'Sternum',
           45: 'Costal Cartilages'},
 'tissue': {1: 'subcutaneous_fat', 2: 'torso_fat', 3: 'skeletal_muscle'}}

ROI_NAMES = list(ROI)
PET_ALREADY_SUV = False
ALLOWED_LABELS = {source:set(mapping)|{0} for source,mapping in QC_LABEL_MAPS.items()}

def distribution(x,w=None):
    x=np.asarray(x,dtype=float).ravel()
    w=np.ones(len(x),dtype=float) if w is None else np.asarray(w,dtype=float).ravel()
    if not len(x) or len(x)!=len(w) or not np.isfinite(x).all() or not np.isfinite(w).all() or (w<=0).any():
        raise ValueError('无效分布/权重')
    ix=np.argsort(x,kind='stable'); x=x[ix]; w=w[ix]/w.sum()
    c=np.cumsum(w);c[-1]=1.
    return x,w,c

def ed_sorted(a,b):
    # ED = 2 integral (F-G)^2 dx；精确一维经验分布算法，非直方图近似。
    x,_,cx=a; y,_,cy=b
    z=np.sort(np.concatenate([x,y])); dx=np.diff(z)
    ix=np.searchsorted(x,z[:-1],side='right'); iy=np.searchsorted(y,z[:-1],side='right')
    fx=np.r_[0.,cx][ix]; fy=np.r_[0.,cy][iy]
    return float(2*np.dot(dx,(fx-fy)**2))

def summary(d):
    x,w,c=d; mean=float(x@w);sd=float(np.sqrt(((x-mean)**2)@w))
    qs=x[np.minimum(np.searchsorted(c,[.05,.5,.95]),len(x)-1)]
    return np.r_[mean,sd,qs]

def compress(points, suv, target, k=8, activation_weight=.25, threshold=.8,
             threshold_step=.05, activation_step=.02, max_rounds=400):
    p=np.asarray(points,dtype=float).copy();a=np.asarray(suv,dtype=float).copy();w=np.ones(len(a))
    if p.shape!=(len(a),3) or not np.isfinite(p).all() or not np.isfinite(a).all(): raise ValueError('无效点云')
    if int(target)!=target or target<1: raise ValueError('target 必须是正整数')
    goal=min(int(target),len(a)); thr=threshold; aw=activation_weight
    sigma_act=max(float(np.std(a)),1e-8)
    history=[]
    for iteration in range(max_rounds):
        n=len(a)
        if n<=goal: break
        kk=min(int(k),n-1)
        dist,nb=cKDTree(p).query(p,k=kk+1,workers=1)
        # 去掉自连接；重复位置时不能简单假定第一列就是自身。
        ii=np.repeat(np.arange(n),kk+1); jj=nb.ravel(); dd=dist.ravel()
        keep=ii!=jj;ii,jj,dd=ii[keep],jj[keep],dd[keep]
        positive=dd[dd>0];sigma_pos=float(np.median(positive)) if len(positive) else 1.
        sim=(1-aw)*np.exp(-.5*(dd/sigma_pos)**2)+aw*np.exp(-.5*((a[ii]-a[jj])/sigma_act)**2)
        cand=np.flatnonzero(sim>=thr)
        used=np.zeros(n,dtype=bool);left=[];right=[]
        for e in cand[np.argsort(-sim[cand],kind='stable')]:
            u,v=ii[e],jj[e]
            if not used[u] and not used[v]:
                used[u]=used[v]=True;left.append(u);right.append(v)
                if len(left)==n-goal: break
        if not left:
            thr=max(0.,thr-threshold_step);aw=min(.8,aw+activation_step)
            continue
        u=np.array(left);v=np.array(right); ww=w[u]+w[v]
        pn=(p[u]*w[u,None]+p[v]*w[v,None])/ww[:,None]
        an=(a[u]*w[u]+a[v]*w[v])/ww
        p=np.concatenate([p[~used],pn]);a=np.r_[a[~used],an];w=np.r_[w[~used],ww]
        history.append((iteration,n,len(a),thr,aw))
    if len(a)!=goal: raise RuntimeError(f'压缩未达到目标: {len(a)} > {goal}，请增加 max_rounds')
    if not np.isclose(w.sum(),len(suv)): raise AssertionError('质量不守恒')
    if not np.isclose(np.average(a,weights=w),np.mean(suv),rtol=1e-10,atol=1e-10): raise AssertionError('均值不守恒')
    return p,a,w,np.asarray(history).reshape(-1,5)

def load_subject(row):
    img=nib.load(row.pet); pet=img.get_fdata(dtype=np.float32)
    if pet.ndim!=3: raise ValueError('PET 必须是三维')
    if not PET_ALREADY_SUV: pet=pet*float(row.SUV_ratio)
    segs={}
    for source,allowed in ALLOWED_LABELS.items():
        im=nib.load(row[source]);arr=im.get_fdata(dtype=np.float32)
        if im.shape!=img.shape or not np.allclose(im.affine,img.affine,atol=1e-4,rtol=0):
            raise ValueError(source+' 与 PET 网格不匹配')
        if not np.isfinite(arr).all() or not np.allclose(arr,np.rint(arr),atol=1e-4,rtol=0):
            raise ValueError(source+' 非有限值/非整数分割')
        observed=set(np.unique(np.rint(arr)).astype(np.int64).tolist())
        unexpected=observed-allowed
        if unexpected:
            raise ValueError(f'{source} 出现未定义标签: {sorted(unexpected)}；文件: {row[source]}')
        segs[source]=np.rint(arr).astype(np.int16)
    data={};qc=[]
    for name,(source,labels) in ROI.items():
        mask=np.isin(segs[source],labels);total=int(mask.sum());valid=mask&np.isfinite(pet)
        ijk=np.argwhere(valid);values=pet[valid].astype(float)
        qc.append(dict(roi=name,source=source,labels=json.dumps(labels),n_raw=len(values),n_nonfinite=total-len(values),
                       n_zero=int((values==0).sum()),n_negative=int((values<0).sum()),
                       volume_ml=total*abs(np.linalg.det(img.affine[:3,:3]))/1000))
        data[name]=(nib.affines.apply_affine(img.affine,ijk),values)
    return data,pd.DataFrame(qc)
