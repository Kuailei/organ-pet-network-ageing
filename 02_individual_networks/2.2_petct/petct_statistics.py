"""Audited statistical analysis; frozen mgcv backend and original KDE formula."""
from pathlib import Path
import os,sys,json,ast,importlib.util,platform
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
spec=importlib.util.spec_from_file_location('prep',Path(__file__).with_name('06_petct_external_validation.py'));p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
import numpy as np,pandas as pd
from scipy import stats
from scipy.special import ndtr
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrix,build_design_matrices
from sklearn.model_selection import RepeatedKFold
from sklearn.metrics import r2_score,mean_absolute_error
import organ_aging_common as common
import organ_vulnerability as ov
OUT=p.OUT;DISC=p.DISC;NAMES=p.NAMES;SEED=p.SEED
EDGE_DISC=DISC/'age_effect_results_gam/age_effects_gam_4e059e9499d4/edge_age_effects_gam.csv'
ORGAN_DISC=Path(json.loads((DISC/'organ_vulnerability_run_for_05.json').read_text())['source04'])
COAGING_DISC=DISC/'coaging_results/coaging_246be65e8a64'
IU=np.triu_indices(len(NAMES),1);EDGE_NAMES=[NAMES[i]+'__'+NAMES[j] for i,j in zip(*IU)]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
def save(d,name,folder='tables'):p.save(d,name,folder)
def figsave(f,name):
 for ext in (['pdf'] if name in {'Figure5A_edge_replication','Figure5B_organ_vulnerability_replication','Supplement_organ_signed_vulnerability','Supplement_coaging_replication'} else ['pdf','tiff']):f.savefig(OUT/'figures'/(name+'.'+ext),bbox_inches='tight',dpi=350)
 plt.close(f)
def load_data():
 d=pd.read_csv(OUT/'tables/06_derived_biomarkers.csv',dtype={'PID':str,'clinical_pid':str,'imaging_pid':str})
 valid=d.PID.map(lambda x:(OUT/'subjects'/x/'complete.json').exists());d=d[valid].dropna(subset=['age','sex','BMI_final']).reset_index(drop=True)
 assert not d.PID.duplicated().any();d['BMI']=d.BMI_final
 audit=pd.read_csv(OUT/'00_QC/DICOM_units_audit.csv',dtype={'PID':str,'DICOM_PatientID':str,'DICOM_StudyDate':str})
 d=d.merge(audit[['PID','DICOM_PatientID','DICOM_StudyDate','Units','ReconstructionMethod']],on='PID',validate='one_to_one')
 assert d.Units.eq('BQML').all()
 assert ((d.DICOM_PatientID==d.PID)|(d.DICOM_PatientID==d.clinical_pid)).all()
 assert d.DICOM_StudyDate.astype(str).eq(d.study_date.astype(str)).all()
 W=[];SUV=[]
 for pid in d.PID:
  z=np.load(OUT/'subjects'/pid/'connectome.npz');assert str(z['PID'])==pid and z['roi_names'].tolist()==NAMES
  assert np.allclose(z['W'],z['W'].T) and np.all(np.diag(z['W'])==0)
  W.append(z['W']);SUV.append(z['SUVmean'])
 W=np.array(W)
 roi_qc=pd.concat([pd.read_csv(OUT/'subjects'/pid/'qc.csv').assign(PID=pid) for pid in d.PID],ignore_index=True)
 for field in ['SUVmean','volume_ml']:
  q1=roi_qc.groupby('roi')[field].transform(lambda x:x.quantile(.25));q3=roi_qc.groupby('roi')[field].transform(lambda x:x.quantile(.75));roi_qc[field+'_outlier_flag']=(roi_qc[field]<q1-3*(q3-q1))|(roi_qc[field]>q3+3*(q3-q1))
 save(roi_qc,'regional_imaging_QC.csv','00_QC')
 for j,n in enumerate(NAMES):d[n+'_SUVmean']=np.array(SUV)[:,j]
 save(pd.DataFrame([dict(target_age=a,within_5_years=int(d.age.between(a-5,a+5).sum()),minimum_age=d.age.min(),maximum_age=d.age.max()) for a in [30,41,68,70]]),'age_contrast_support.csv','00_QC');save(d,'analysis_subjects.csv','00_QC');np.savez_compressed(OUT/'02_network_scores/all_connectomes.npz',PID=d.PID.to_numpy(str),roi_names=NAMES,W=W)
 return d,W

def concordance(x,y,matrix=False,B=4999):
 x=np.asarray(x,float);y=np.asarray(y,float);valid=np.isfinite(x)&np.isfinite(y);x=x[valid];y=y[valid];rng=np.random.default_rng(SEED);rho=stats.spearmanr(x,y).statistic;boot=[];perms=[]
 if matrix and len(x)==105:
  mat=np.zeros((15,15));mat[IU]=y;mat+=mat.T
  for _ in range(B):
   q=rng.permutation(15);perms.append(stats.spearmanr(x,mat[np.ix_(q,q)][IU]).statistic)
  for _ in range(2000):
   q=rng.integers(0,15,15);a,b=q[IU[0]],q[IU[1]];good=a!=b
   mx=np.zeros((15,15));mx[IU]=x;mx+=mx.T
   boot.append(stats.spearmanr(mx[a[good],b[good]],mat[a[good],b[good]]).statistic)
 else:
  for _ in range(B):perms.append(stats.spearmanr(x,rng.permutation(y)).statistic)
  for _ in range(2000):
   q=rng.integers(0,len(x),len(x));boot.append(stats.spearmanr(x[q],y[q]).statistic)
 lo,hi=np.nanquantile(boot,[.025,.975]);same=np.sign(x)==np.sign(y);ci=stats.binomtest(int(same.sum()),len(same)).proportion_ci()
 return dict(n=len(x),spearman_rho=rho,pearson_r=stats.pearsonr(x,y).statistic,CI_low=lo,CI_high=hi,permutation_p=(1+np.sum(np.abs(perms)>=abs(rho)))/(B+1),direction_concordance=same.mean(),direction_concordant_n=int(same.sum()),direction_CI_low=ci.low,direction_CI_high=ci.high,CI_method='node bootstrap conditional on fitted effects' if matrix else 'paired organ/edge bootstrap conditional on fitted effects',permutation_method='QAP node-label' if matrix else 'label permutation',direction_CI_caveat='binomial CI assumes independent edges; descriptive only' if matrix else 'conditional binomial CI')
def scatter_rep(x,y,summary,name,xlab,ylab,labels=None,highlight=None):
 from replication_plot_style import legacy_figure
 f=legacy_figure(x,y,summary,name,xlab,ylab,labels,highlight,OUT)
 figsave(f,name)
def replicate_edges(d,W):
 disc=pd.read_csv(EDGE_DISC);E=W[:,IU[0],IU[1]]
 # Primary fixed discovery ages, not validation quantiles: common biological contrast.
 contrast=(float(disc.age_low.iloc[0]),float(disc.age_high.iloc[0]))
 tab=common.fit_organs(d,E,EDGE_NAMES,OUT/'01_replication/edge_GAM',contrast=contrast,seed=SEED)
 disc['edge']=disc.roi_i+'__'+disc.roi_j
 z=disc.merge(tab,left_on='edge',right_on='roi',validate='one_to_one',suffixes=('_discovery','_validation'))
 t=pd.DataFrame(dict(edge=z.edge,organ_1=z.roi_i,organ_2=z.roi_j,discovery_effect=z.delta_std,validation_effect=z.V_PET,discovery_p=z.p_age_discovery,discovery_q=z.q_age_discovery,validation_p=z.p_age_validation,validation_q=z.q_age_validation,validation_CI_low=z.ci_low,validation_CI_high=z.ci_high))
 t['direction_discovery']=np.sign(t.discovery_effect);t['direction_validation']=np.sign(t.validation_effect);t['direction_concordant']=t.direction_discovery==t.direction_validation
 t['nominal_directional_replication']=t.direction_concordant&t.validation_p.lt(.05);t['FDR_directional_replication']=t.direction_concordant&t.validation_q.lt(.05)
 save(t,'10_edge_replication_all.csv');sig=t[t.discovery_q<.05];save(sig,'11_edge_replication_discovery_significant.csv')
 summary=concordance(t.discovery_effect,t.validation_effect,True);summary.update(family='all',age_low=contrast[0],age_high=contrast[1],discovery_significant=len(sig),discovery_significant_same_direction=int(sig.direction_concordant.sum()),discovery_significant_nominal_replicated=int(sig.nominal_directional_replication.sum()),discovery_significant_FDR_replicated=int(sig.FDR_directional_replication.sum()))
 rows=[summary]
 if len(sig)>3:rows.append(dict(concordance(sig.discovery_effect,sig.validation_effect),family='discovery_FDR_significant',permutation_caveat='subset edge permutation does not preserve node dependence; descriptive'))
 overlaps=[]
 for n in [10,20,int(np.ceil(.2*len(t)))]:
  a=set(t.discovery_effect.abs().nlargest(n).index);b=set(t.validation_effect.abs().nlargest(n).index);overlaps.append(dict(top_n=n,overlap=len(a&b),Jaccard=len(a&b)/len(a|b)))
 save(pd.DataFrame(rows),'12_edge_replication_summary.csv');save(pd.DataFrame(overlaps),'top_edge_overlap.csv','01_replication')
 labels=['']*len(t)
 for i in t[t.direction_concordant&t.discovery_q.lt(.05)].discovery_effect.abs().nlargest(4).index:labels[i]=t.edge[i].replace('__',' – ')
 scatter_rep(t.discovery_effect,t.validation_effect,summary,'Figure5A_edge_replication',f'PET/MRI standardized age effect ({contrast[0]:g}–{contrast[1]:g} y)',f'PET/CT standardized age effect ({contrast[0]:g}–{contrast[1]:g} y)',labels,t.discovery_q.lt(.05))
 # Exact cohort-relative P10/P90 algorithm saved separately, never mixed with primary endpoints.
 q=tuple(d.age.quantile([.1,.9]));st=common.fit_organs(d,E,EDGE_NAMES,OUT/'01_replication/edge_GAM_cohort_quantile_sensitivity',contrast=q,seed=SEED)
 save(st,'edge_validation_P10_P90_sensitivity.csv','01_replication')
 sq=concordance(t.discovery_effect,st.V_PET,True);sq.update(validation_P10=q[0],validation_P90=q[1],definition='same within-cohort P90-P10 algorithm as discovery; different absolute ages');save(pd.DataFrame([sq]),'edge_P10_P90_concordance_sensitivity.csv','01_replication')
 save(ov.linear_sensitivity(d,E,EDGE_NAMES),'edge_linear_HC3.csv','01_replication')
 return summary

def organ_replication(d):
 ref=d.age.lt(45).to_numpy();A=np.empty((len(d),15))
 for j,n in enumerate(NAMES):
  vec=[]
  for pid in d.PID:
   with np.load(OUT/'subjects'/pid/'compressed_K4000.npz') as z:vec.append(ov.distribution(z[n+'__x'],z[n+'__w']))
  A[:,j]=ov.mean_reference_energy(vec,np.flatnonzero(ref));print('Organ deviation',n,flush=True)
 np.savez_compressed(OUT/'02_network_scores/organ_deviation.npz',PID=d.PID.to_numpy(str),A=A,reference=ref,roi_names=NAMES)
 save(pd.DataFrame(A,columns=NAMES).assign(PID=d.PID),'organ_deviation.csv','02_network_scores');save(d.loc[ref,['PID','age']],'young_reference_subjects.csv','02_network_scores')
 tab=common.fit_organs(d,A,NAMES,OUT/'01_replication/organ_GAM',seed=SEED)
 _,_,tv,_=ov.compute_integral_vulnerability(OUT/'01_replication/organ_GAM',tab)
 disc=pd.read_csv(ORGAN_DISC/'organ_vulnerability.csv');dtv=pd.read_csv(ORGAN_DISC/'organ_integral_vulnerability.csv')
 t=disc[['roi','V_PET','p_age','q_age']].merge(tab[['roi','V_PET','p_age','q_age','ci_low','ci_high']],on='roi',suffixes=('_discovery','_validation'),validate='one_to_one')
 t=t.merge(dtv[['roi','V_TV']],on='roi').rename(columns={'V_TV':'V_TV_discovery'}).merge(tv[['roi','V_TV']],on='roi').rename(columns={'V_TV':'V_TV_validation'});save(t,'20_organ_vulnerability_replication.csv')
 summaries=[];loo=[]
 for effect in ['V_TV','V_PET']:
  s=concordance(t[effect+'_discovery'],t[effect+'_validation']);s['effect']=effect;summaries.append(s)
  for i,n in enumerate(t.roi):
   a=t.drop(index=i);loo.append(dict(effect=effect,omitted_organ=n,rho=stats.spearmanr(a[effect+'_discovery'],a[effect+'_validation']).statistic))
  scatter_rep(t[effect+'_discovery'],t[effect+'_validation'],s,'Figure5B_organ_vulnerability_replication' if effect=='V_TV' else 'Supplement_organ_signed_vulnerability','PET/MRI '+effect,'PET/CT '+effect,t.roi)
 save(pd.DataFrame(summaries),'organ_vulnerability_concordance.csv','01_replication');save(pd.DataFrame(loo),'leave_one_organ_out.csv','01_replication');save(ov.linear_sensitivity(d,A,NAMES),'organ_linear_HC3.csv','01_replication')
 return A,ref,summaries

# Exact vectorized Gaussian-CDF evaluation of original compute_probability_matrix_kde.
# bw_method=.2, exponent=.25; this is a ONE-SIDED score, not symmetric tail abnormality.
def residual_scores(test,reference,exclude=None,exponent=.25):
 R=np.empty_like(test)
 for i,x in enumerate(test):
  r=reference if exclude is None or exclude[i]<0 else np.delete(reference,exclude[i],axis=0)
  mu=r.mean(axis=0);sd=r.std(axis=0,ddof=1);stable=sd>=1e-6;cdf=np.empty(len(x))
  cdf[stable]=ndtr((np.abs(x[stable])[None,:]-r[:,stable])/(.2*sd[stable])).mean(axis=0)
  cdf[~stable]=(np.abs(x[~stable]-mu[~stable])<1e-6).astype(float)
  R[i]=(1-cdf**exponent)*np.sign(mu-x)
 return R

def network_scores(d,W,ref):
 E=W[:,IU[0],IU[1]];refs=np.flatnonzero(ref);exclude=np.full(len(d),-1);exclude[refs]=np.arange(len(refs));R=residual_scores(E,E[ref],exclude)
 # Independently verify against the existing function extracted unchanged, without executing notebook code.
 path=DISC.parent/'Personalized_PET_Connectomes/connectomes_lib/utilsBenchmark.py';tree=ast.parse(path.read_text());fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='compute_probability_matrix_kde');env={'np':np,'gaussian_kde':stats.gaussian_kde};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),env)
 for i in [0,len(d)-1,int(refs[0])]:
  ri=refs[refs!=i];original=env['compute_probability_matrix_kde'](W[ri],W[i],exponent=.25)
  assert np.allclose(original[IU],R[i],atol=1e-12)
 d=d.copy();d['MAS']=np.abs(R).mean(axis=1)
 RM=np.zeros_like(W);RM[:,IU[0],IU[1]]=R;RM+=RM.transpose(0,2,1)
 for j,n in enumerate(NAMES):d['NAB_'+n]=np.abs(RM[:,j,:]).sum(axis=1)/14
 np.savez_compressed(OUT/'02_network_scores/residual_networks.npz',PID=d.PID.to_numpy(str),residual=RM,reference=ref,roi_names=NAMES)
 save(d[['PID','age','MAS']],'30_petct_MAS.csv');wide=d[['PID']+['NAB_'+n for n in NAMES]];save(wide,'32_petct_NAB_wide.csv');save(wide.melt(id_vars='PID',var_name='organ',value_name='NAB').assign(organ=lambda x:x.organ.str.removeprefix('NAB_')),'31_petct_NAB_long.csv')
 save(d,'clinical_network_merged.csv','02_network_scores')
 stability=[];rng=np.random.default_rng(SEED);target=~ref
 base_abs=np.abs(R[target]);base_mas=base_abs.mean(axis=1)
 for fraction in [.5,.75]:
  for repeat in range(20):
   chosen=rng.choice(refs,max(3,int(len(refs)*fraction)),replace=False);small=np.abs(residual_scores(E[target],E[chosen]))
   for j,n in [(-1,'MAS')]+list(enumerate(NAMES)):
    edge_mask=np.ones(105,dtype=bool) if j<0 else (IU[0]==j)|(IU[1]==j)
    x=base_abs[:,edge_mask].mean(axis=1);y=small[:,edge_mask].mean(axis=1)
    stability.append(dict(reference_fraction=fraction,n_reference=len(chosen),repeat=repeat,score=n,n_target=int(target.sum()),rho=stats.spearmanr(x,y).statistic,RMSE=np.sqrt(np.mean((x-y)**2))))
 save(pd.DataFrame(stability),'young_reference_resampling_stability.csv','02_network_scores')
 tab=common.fit_organs(d,d[['MAS']].to_numpy(),['MAS'],OUT/'02_network_scores/MAS_GAM',seed=SEED)
 pred=pd.read_csv(OUT/'02_network_scores/MAS_GAM/organ_gam_predictions.csv');f,ax=plt.subplots(figsize=(5.3,4.2));ax.scatter(d.age,d.MAS,s=12,alpha=.35,color='#527C9C');ax.plot(pred.age,pred.predicted,c='#B24A54');ax.fill_between(pred.age,pred.ci_low,pred.ci_high,color='#B24A54',alpha=.18);ax.set(xlabel='Chronological age (years)',ylabel='MAS (one-sided KDE network burden)');ax.text(.04,.96,f"Age GAM P = {tab.p_age.iloc[0]:.3g}; N = {len(d)}\nAdjusted for sex and BMI",transform=ax.transAxes,va='top');figsave(f,'Figure5C_MAS_age_trajectory')
 save(ov.linear_sensitivity(d,d[['MAS']].to_numpy(),['MAS']),'MAS_linear_HC3.csv','02_network_scores')
 import subprocess
 subprocess.run([common.r_executable(),str(Path(__file__).with_name('mas_technical_sensitivity.R')),str(OUT/'02_network_scores/clinical_network_merged.csv'),str(OUT/'02_network_scores')],check=True)
 return d,E
TIER1=['fasting_glucose','TG_HDL_ratio','CRP','GGT','creatinine','uric_acid']
TIER2=['TG','HDL_C','LDL_C','TC','non_HDL_C','ALT','AST','ALP','total_bilirubin','direct_bilirubin','indirect_bilirubin','albumin','total_protein','WBC','neutrophil_abs','lymphocyte_abs','monocyte_abs','NLR','PLR','SII','PNI_final','homocysteine']
THYROID=['TSH','TT3','TT4','FT3','FT4']
SUV={'fasting_glucose':['liver','skeletal_muscle'],'TG_HDL_ratio':['liver','skeletal_muscle'],'CRP':['spleen'],'GGT':['liver'],'creatinine':['kidney'],'uric_acid':['kidney']}
HYP={'liver':['GGT','ALT','AST','ALP','total_bilirubin','direct_bilirubin','indirect_bilirubin'],'skeletal_muscle':['fasting_glucose','TG_HDL_ratio','TG','HDL_C','uric_acid'],'spleen':['CRP','WBC','neutrophil_abs','NLR','SII','PNI_final'],'kidney':['creatinine','uric_acid']}
COV="cr(age, df=4, constraints='center') + C(sex) + BMI_final + C(scanner)"
SAMPLE_ROWS=[];SAMPLE_IDS=[];TRANS={};INFLUENCE=[];CV_SCORE_CACHE={}
def transform_rule(x):
 x=pd.Series(x).dropna()
 return 'log' if x.skew()>1 and x.min()>0 else 'log1p' if x.skew()>1 and x.min()>=0 else 'identity'
def transform(x,rule):return np.log(x) if rule=='log' else np.log1p(x) if rule=='log1p' else np.asarray(x)
def get_data(d,y,pred,suv,extra=()):
 cols=list(dict.fromkeys(['PID','age','sex','BMI_final','scanner',y,pred]+suv+list(extra)));a=d[cols].dropna().copy();a['outcome']=transform(a[y],TRANS[y]);return a

def model_result(a,formula,pred,y,label,covtype='nonrobust'):
 f=smf.ols(formula,a).fit(cov_type=covtype)
 X=f.model.exog
 if np.linalg.matrix_rank(X)!=X.shape[1]:raise ValueError('Rank-deficient design: '+formula)
 b=f.params[pred];lo,hi=f.conf_int().loc[pred];scale=a[pred].std()/a.outcome.std()
 row=dict(outcome=y,predictor=pred,model=label,N=int(f.nobs),transformation=TRANS[y],beta=b,CI_low=lo,CI_high=hi,beta_standardized=b*scale,CI_low_standardized=lo*scale,CI_high_standardized=hi*scale,p=f.pvalues[pred],adjusted_R2=f.rsquared_adj,R2=f.rsquared,AIC=f.aic,BIC=f.bic,formula=formula,covariance=covtype)
 SAMPLE_ROWS.append(dict(outcome=y,predictor=pred,model=label,N=len(a),subjects_sha256=__import__('hashlib').sha256('|'.join(a.PID).encode()).hexdigest()))
 SAMPLE_IDS.extend(dict(outcome=y,predictor=pred,model=label,PID=pid) for pid in a.PID)
 return row,f

def association_models(d,E=None):
 global TRANS
 outcomes=TIER1+TIER2+THYROID+['TyG_assumed_mmol_sensitivity'];TRANS={y:transform_rule(d[y]) for y in outcomes}
 save(pd.DataFrame([dict(variable=y,transformation=TRANS[y],skewness=d[y].skew(),minimum=d[y].min(),rule='positive right skew >1; log if strictly positive else log1p when nonnegative; left-skew retained',units_verified=False if y in ['PNI_final','TyG_assumed_mmol_sensitivity'] else None) for y in outcomes]),'53_biomarker_transformations.csv')
 # Original-scale histograms used for visual QC, including flagged observations.
 from matplotlib.backends.backend_pdf import PdfPages
 with PdfPages(OUT/'00_QC/clinical_distribution_review.pdf') as pdf:
  for start in range(0,len(outcomes),12):
   f,axes=plt.subplots(3,4,figsize=(11,7.5))
   for ax,y in zip(axes.flat,outcomes[start:start+12]):ax.hist(d[y].dropna(),bins=20,color='#527C9C');ax.set_title(y,fontsize=8)
   f.tight_layout();pdf.savefig(f);plt.close(f)
 families=[]
 for family,ys,filename in [('A',TIER1,'40_MAS_clinical_associations_primary.csv'),('B',TIER2,'41_MAS_clinical_associations_secondary.csv'),('D',THYROID,'43_thyroid_exploratory_associations.csv')]:
  rows=[]
  for y in ys:
   a=get_data(d,y,'MAS',[]);row,f=model_result(a,'outcome ~ MAS + '+COV,'MAS',y,'MAS_adjusted');row['family']=family;rows.append(row)
  if family=='D':
   for y in ys:
    pred='NAB_thyroid_gland';sv=['thyroid_gland_SUVmean'];a=get_data(d,y,pred,sv);r,f=model_result(a,'outcome ~ '+pred+' + '+COV+' + '+sv[0],pred,y,'thyroid_NAB_plus_SUV');r['family']=family;rows.append(r)
  tab=pd.DataFrame(rows);tab['q_FDR']=common.bh(tab.p);save(tab,filename);families.append(tab)
 rows=[];nab_cv=[]
 for n,ys in HYP.items():
  for y in ys:
   pred='NAB_'+n;sv=[n+'_SUVmean'];a=get_data(d,y,pred,sv);formula='outcome ~ '+pred+' + '+COV+' + '+sv[0];r,f=model_result(a,formula,pred,y,'NAB_plus_matched_SUV');f1=smf.ols('outcome ~ '+COV+' + '+sv[0],a).fit();f0=smf.ols('outcome ~ '+COV,a).fit();r.update(family='C',partial_R2=(f1.ssr-f.ssr)/f1.ssr,delta_adjusted_R2=f.rsquared_adj-f1.rsquared_adj,partial_F_p=f.compare_f_test(f1)[1],M0_adjusted_R2=f0.rsquared_adj,M1_adjusted_R2=f1.rsquared_adj,M0_AIC=f0.aic,M1_AIC=f1.aic,M0_BIC=f0.bic,M1_BIC=f1.bic);rows.append(r)
   for label in ['NAB_M0','NAB_M1','NAB_M3']:
    SAMPLE_ROWS.append(dict(outcome=y,predictor=pred,model=label,N=len(a),subjects_sha256=__import__('hashlib').sha256('|'.join(a.PID).encode()).hexdigest()))
    SAMPLE_IDS.extend(dict(outcome=y,predictor=pred,model=label,PID=pid) for pid in a.PID)
   if E is not None:
    print('Organ CV',n,y,flush=True);nab_cv.extend(cv_compare(d,E,y,predictor=pred,suv_organs=[n]))
 tab=pd.DataFrame(rows);tab['q_FDR']=common.bh(tab.p);save(tab,'42_NAB_organ_specific_associations.csv');families.append(tab)
 alltab=pd.concat(families,ignore_index=True)
 if nab_cv:
  nc=pd.DataFrame(nab_cv);save(nc,'NAB_CV_folds.csv','04_incremental_value');nr=[]
  for (predictor,y,model),a in nc.groupby(['predictor','outcome','model']):
   rep=a.groupby('repeat')[['R2','MAE']].mean();lo,hi=rep.R2.quantile([.025,.975]);nr.append(dict(predictor=predictor,outcome=y,model=model,mean_CV_R2=rep.R2.mean(),empirical_low=lo,empirical_high=hi,mean_MAE=rep.MAE.mean()))
  save(pd.DataFrame(nr),'NAB_cross_validation_results.csv','04_incremental_value')
 # Heatmap includes only prespecified tests. Empty cells were not screened.
 cols=['fasting_glucose','TG_HDL_ratio','TG','HDL_C','uric_acid','CRP','WBC','NLR','SII','PNI_final','GGT','ALT','AST','ALP','creatinine'];rows=['MAS','NAB_liver','NAB_skeletal_muscle','NAB_spleen','NAB_kidney'];mat=np.full((len(rows),len(cols)),np.nan);q=mat.copy()
 for i,pred in enumerate(rows):
  for j,y in enumerate(cols):
   v=alltab[(alltab.predictor==pred)&(alltab.outcome==y)]
   if len(v):mat[i,j]=v.iloc[0].beta_standardized;q[i,j]=v.iloc[0].q_FDR
 f,ax=plt.subplots(figsize=(11,4.4));f.subplots_adjust(bottom=.32);v=np.nanmax(abs(mat));cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#EEEEEE');im=ax.imshow(mat,cmap=cmap,vmin=-v,vmax=v,aspect='auto')
 ax.set_xticks(range(len(cols)),cols,rotation=45,ha='right');ax.set_yticks(range(len(rows)),[x.replace('_',' ') for x in rows])
 for i,j in zip(*np.where(np.isfinite(mat))):ax.text(j,i,f'{mat[i,j]:.2f}'+('•' if q[i,j]<.05 else ''),ha='center',va='center',fontsize=7,color='white' if abs(mat[i,j])>.65*v else 'black')
 f.colorbar(im,ax=ax,label='Adjusted standardized β',shrink=.75);f.text(.12,.01,'Gray = not prespecified; • family BH q < 0.05. NAB models additionally adjust for matched regional SUV.',fontsize=8);figsave(f,'Figure5D_clinical_association_heatmap')
 return alltab

def cv_compare(d,E,y,predictor='MAS',suv_organs=None):
 sv=[n+'_SUVmean' for n in (SUV[y] if suv_organs is None else suv_organs)];a=get_data(d,y,predictor,sv);indices=a.index.to_numpy();edges=E[indices];raw=a[y].to_numpy();rk=RepeatedKFold(n_splits=5,n_repeats=20,random_state=SEED);results=[]
 for k,(tr,te) in enumerate(rk.split(a)):
  train=a.iloc[tr].copy();test=a.iloc[te].copy();ref=np.flatnonzero(train.age.to_numpy()<45)
  if len(ref)<3:raise ValueError('Insufficient training-only young reference')
  key=(tuple(indices[tr]),tuple(indices[te]))
  if key not in CV_SCORE_CACHE:
   exclude=np.full(len(tr),-1);exclude[ref]=np.arange(len(ref));CV_SCORE_CACHE[key]=(np.abs(residual_scores(edges[tr],edges[tr][ref],exclude)),np.abs(residual_scores(edges[te],edges[tr][ref])))
  train_res,test_res=CV_SCORE_CACHE[key];mask=np.ones(105,dtype=bool)
  if predictor!='MAS':
   node=NAMES.index(predictor.removeprefix('NAB_'));mask=(IU[0]==node)|(IU[1]==node)
  train[predictor]=train_res[:,mask].mean(axis=1);test[predictor]=test_res[:,mask].mean(axis=1)
  rule=transform_rule(train[y]);yt=transform(train[y],rule)
  # Patsy learns all age knots/centering exclusively in training data. No scaling is needed for OLS.
  for label,terms in [('M0',COV),('M1',COV+' + '+' + '.join(sv)),('M2' if predictor=='MAS' else 'M3',COV+' + '+' + '.join(sv)+' + '+predictor)]:
   X=dmatrix(terms,train,return_type='dataframe');Z=build_design_matrices([X.design_info],test)[0];b=np.linalg.lstsq(X,yt,rcond=None)[0];pred=np.asarray(Z@b);pred=np.exp(pred) if rule=='log' else np.expm1(pred) if rule=='log1p' else pred
   results.append(dict(predictor=predictor,outcome=y,repeat=k//5,fold=k%5,model=label,n_train=len(tr),n_test=len(te),n_reference=len(ref),training_transformation=rule,R2=r2_score(raw[te],pred),MAE=mean_absolute_error(raw[te],pred)))
 return results

def incremental_models(d,E):
 rows=[];cv=[];sens=[];influence=[];bootrows=[]
 rng=np.random.default_rng(SEED)
 for y in TIER1:
  sv=[n+'_SUVmean' for n in SUV[y]];a=get_data(d,y,'MAS',sv);form0='outcome ~ '+COV;form1=form0+' + '+' + '.join(sv);form2=form1+' + MAS';f0=smf.ols(form0,a).fit();f1=smf.ols(form1,a).fit();r,f2=model_result(a,form2,'MAS',y,'M2_incremental');assert f0.nobs==f1.nobs==f2.nobs
  assert list(f0.model.data.row_labels)==list(f1.model.data.row_labels)==list(f2.model.data.row_labels)
  r.update(partial_R2=(f1.ssr-f2.ssr)/f1.ssr,delta_adjusted_R2=f2.rsquared_adj-f1.rsquared_adj,partial_F=f2.compare_f_test(f1)[0],partial_F_p=f2.compare_f_test(f1)[1],SUV_comparators=';'.join(sv),unavailable_comparators='VAT unavailable' if y in ['fasting_glucose','TG_HDL_ratio'] else 'marrow unavailable' if y=='CRP' else '')
  for label,f in [('M0',f0),('M1',f1),('M2',f2)]:
   row=r.copy();row.update(model=label,adjusted_R2=f.rsquared_adj,R2=f.rsquared,AIC=f.aic,BIC=f.bic)
   if label!='M2':
    for key in ['beta','CI_low','CI_high','beta_standardized','CI_low_standardized','CI_high_standardized','p','partial_R2','delta_adjusted_R2','partial_F','partial_F_p']:row[key]=np.nan
   rows.append(row)
   SAMPLE_ROWS.append(dict(outcome=y,predictor='MAS',model=label,N=len(a),subjects_sha256=__import__('hashlib').sha256('|'.join(a.PID).encode()).hexdigest()))
   SAMPLE_IDS.extend(dict(outcome=y,predictor='MAS',model=label,PID=pid) for pid in a.PID)
  # Subject bootstrap conditional on frozen network scores; does not propagate reference estimation.
  vals=[]
  for _ in range(1000):
   ix=rng.integers(0,len(a),len(a));fits=[sm.OLS(f.model.endog[ix],f.model.exog[ix]).fit() for f in [f1,f2]];vals.append(fits[1].rsquared_adj-fits[0].rsquared_adj)
  lo,hi=np.quantile(vals,[.025,.975]);bootrows.append(dict(outcome=y,delta_adjusted_R2=r['delta_adjusted_R2'],CI_low=lo,CI_high=hi,method='subject bootstrap conditional on computed MAS and fixed spline knots'))
  inf=f2.get_influence();cook=inf.cooks_distance[0];db=inf.dfbetas[:,list(f2.params.index).index('MAS')];student=inf.resid_studentized_external
  flagged=(cook>4/len(a))|(abs(db)>2/np.sqrt(len(a)))|(abs(student)>3)
  influence.extend(dict(outcome=y,PID=pid,Cooks_D=cook[i],DFBETA_MAS=db[i],studentized_residual=student[i],flagged=bool(flagged[i])) for i,pid in enumerate(a.PID))
  for label,sub,formula,covtype in [('linear_age',a,form2.replace("cr(age, df=4, constraints='center')",'age'),'nonrobust'),('HC3',a,form2,'HC3'),('same_date',a.loc[d.loc[a.index,'date_gap_days'].eq(0)],form2,'HC3')]:
   sr,_=model_result(sub,formula,'MAS',y,label,covtype);sens.append(sr)
  if flagged.any():
   rr=sm.RLM(f2.model.endog,f2.model.exog,M=sm.robust.norms.HuberT()).fit();j=list(f2.params.index).index('MAS');sens.append(dict(outcome=y,predictor='MAS',model='Huber_RLM',N=len(a),beta=rr.params[j],p=rr.pvalues[j],beta_standardized=rr.params[j]*a.MAS.std()/a.outcome.std()))
   for idx in np.flatnonzero(flagged):
    sr,_=model_result(a.drop(a.index[idx]),form2,'MAS',y,'leave_influential_one_out');sr['excluded_PID']=a.PID.iloc[idx];sens.append(sr)
  if y!='fasting_glucose':
   ag=get_data(d,y,'MAS',sv,['fasting_glucose']);sr,_=model_result(ag,form2+' + fasting_glucose','MAS',y,'glucose_adjusted','HC3');sens.append(sr)
  at=get_data(d,y,'MAS',sv,['uptake_time','dose']);sr,_=model_result(at,form2+' + uptake_time + dose','MAS',y,'uptake_dose_adjusted','HC3');sens.append(sr)
  aa=get_data(d,y,'MAS',sv,['imaging_age']);aa['age']=aa.imaging_age;sr,_=model_result(aa,form2,'MAS',y,'DICOM_age_sensitivity','HC3');sens.append(sr)
  ar=get_data(d,y,'MAS',sv,['ReconstructionMethod']);sr,_=model_result(ar,form2.replace('C(scanner)','C(ReconstructionMethod)'),'MAS',y,'reconstruction_protocol_adjusted','HC3');sens.append(sr)
  print('Cross-validation',y,flush=True);cv.extend(cv_compare(d,E,y))
 tab=pd.DataFrame(rows);tab['q_FDR']=np.nan;mask=tab.model=='M2';tab.loc[mask,'q_FDR']=common.bh(tab.loc[mask,'partial_F_p']);save(tab,'50_incremental_value_models.csv')
 c=pd.DataFrame(cv);save(c,'cross_validation_folds.csv','04_incremental_value');cr=[]
 for (y,m),a in c.groupby(['outcome','model']):
  # Intervals describe fold/repeat variability, not population confidence intervals.
  rep=a.groupby('repeat')[['R2','MAE']].mean();lo,hi=rep.R2.quantile([.025,.975]);cr.append(dict(outcome=y,model=m,mean_CV_R2=rep.R2.mean(),empirical_low=lo,empirical_high=hi,mean_MAE=rep.MAE.mean(),n_repeats=20,interval='2.5–97.5 percentiles of repeat mean fold R2; not CI'))
 summary=pd.DataFrame(cr);save(summary,'51_cross_validation_results.csv')
 pivot=c.pivot(index=['outcome','repeat','fold'],columns='model',values='R2');pivot['delta_CV_R2']=pivot.M2-pivot.M1;save(pivot.reset_index(),'CV_paired_differences.csv','04_incremental_value')
 save(pd.DataFrame(sens),'70_sensitivity_analysis_summary.csv');save(pd.DataFrame(influence),'influence_diagnostics.csv','04_incremental_value');save(pd.DataFrame(bootrows),'incremental_bootstrap_CI.csv','04_incremental_value')
 f,axes=plt.subplots(1,2,figsize=(10,4.2))
 b=pd.DataFrame(bootrows).set_index('outcome').loc[TIER1]
 axes[0].hlines(range(6),b.CI_low,b.CI_high,color='#527C9C');axes[0].scatter(b.delta_adjusted_R2,range(6),color='#527C9C',s=25);axes[0].set_yticks(range(6),TIER1);axes[0].set_xlabel('M2 − M1 adjusted R² (bootstrap 95% CI)');axes[0].axvline(0,c='.7',lw=.7)
 for j,label in enumerate(['M0','M1','M2']):
  a=summary[summary.model==label].set_index('outcome').loc[TIER1];axes[1].errorbar(a.mean_CV_R2,np.arange(6)+(j-1)*.17,xerr=np.maximum(0,np.array([a.mean_CV_R2-a.empirical_low,a.empirical_high-a.mean_CV_R2])),fmt='o',ms=4,label=label,c=['#AAAAAA','#527C9C','#B24A54'][j],capsize=2)
 axes[1].set_yticks(range(6),TIER1);axes[1].set_xlabel('Cross-validated R² (95% empirical interval)');axes[1].axvline(0,c='.7',lw=.7);axes[1].legend(frameon=False);f.tight_layout();figsave(f,'Figure5E_incremental_value')
 return tab,summary

def coaging_replication(d,A,ref):
 import coaging
 subset=d.loc[~ref].reset_index(drop=True);vals=A[~ref]
 common.fit_organs(subset,vals,NAMES,OUT/'05_coaging/GAM_nonreference',contrast=None,seed=SEED)
 residual=pd.read_csv(OUT/'05_coaging/GAM_nonreference/organ_gam_residuals.csv',dtype={'PID':str});assert residual.PID.tolist()==subset.PID.tolist();E=residual[NAMES].to_numpy()
 edges,R,blocks=coaging.residual_inference(E,subset,np.array(NAMES),seed=SEED)
 save(edges,'validation_coaging_edges.csv','05_coaging');save(blocks,'permutation_blocks.csv','05_coaging')
 disc=pd.read_csv(COAGING_DISC/'coaging_edges.csv');t=disc.merge(edges,on=['roi_i','roi_j'],suffixes=('_discovery','_validation'),validate='one_to_one');t['direction_concordant']=np.sign(t.r_discovery)==np.sign(t.r_validation)
 save(t,'60_coaging_replication.csv');save(t,'coaging_replication_edges.csv','05_coaging')
 s=concordance(t.r_discovery,t.r_validation,True);save(pd.DataFrame([s]),'coaging_matrix_concordance.csv','05_coaging')
 locked=pd.read_csv(COAGING_DISC/'representative_pairs.csv');save(locked.merge(t,on=['roi_i','roi_j'],suffixes=('_locked','')),'locked_discovery_axes_replication.csv','05_coaging')
 scatter_rep(t.r_discovery,t.r_validation,s,'Supplement_coaging_replication','PET/MRI residual co-aging (Pearson r)','PET/CT residual co-aging (Pearson r)')
 return s

def partial_plots(d):
 for pred,y,sv in [('MAS','CRP',['spleen_SUVmean']),('MAS','fasting_glucose',['liver_SUVmean','skeletal_muscle_SUVmean']),('NAB_liver','GGT',['liver_SUVmean']),('NAB_spleen','CRP',['spleen_SUVmean'])]:
  a=get_data(d,y,pred,sv);cov=COV+' + '+' + '.join(sv);fy=smf.ols('outcome ~ '+cov,a).fit();fx=smf.ols(pred+' ~ '+cov,a).fit();x=fx.resid;yres=fy.resid;f=sm.OLS(yres,sm.add_constant(x)).fit();grid=np.linspace(x.min(),x.max(),100);pr=f.get_prediction(sm.add_constant(grid)).summary_frame()
  fig,ax=plt.subplots(figsize=(4.8,4));ax.scatter(x,yres,s=15,alpha=.5,color='#527C9C');ax.plot(grid,pr['mean'],color='#B24A54');ax.fill_between(grid,pr.mean_ci_lower,pr.mean_ci_upper,color='#B24A54',alpha=.15);ax.axhline(0,c='.8',lw=.7);ax.set(xlabel=pred+' residual after covariate/SUV adjustment',ylabel=y+' residual ('+TRANS[y]+' scale)');figsave(fig,'Supplement_partial_'+pred+'_'+y)

def report(d,edge,organ,coaging,assoc,incremental,cv):
 from importlib.metadata import version
 qc=json.loads((OUT/'00_QC/QC_summary.json').read_text());primary=assoc[assoc.family=='A'];m2=incremental[incremental.model=='M2'];mas=pd.read_csv(OUT/'02_network_scores/MAS_GAM/organ_gam_statistics.csv');loo=pd.read_csv(OUT/'01_replication/leave_one_organ_out.csv');sens=pd.read_csv(OUT/'tables/70_sensitivity_analysis_summary.csv')
 files=list(OUT.rglob('*'));sources=[EDGE_DISC,ORGAN_DISC/'organ_vulnerability.csv',ORGAN_DISC/'organ_integral_vulnerability.csv',COAGING_DISC/'coaging_edges.csv',p.BASE/'Info/临床信息.xlsx',p.BASE/'data/Dicom_header/Dicom_organized.csv',DISC/'spatial_k4000.py',DISC/'organ_vulnerability.py',DISC/'organ_aging_gam.R',DISC.parent/'Personalized_PET_Connectomes/connectomes_lib/utilsBenchmark.py']
 manifest=dict(datetime=pd.Timestamp.now(tz='UTC').isoformat(),source_files={str(s):p.sha(s) for s in sources},software_versions={**common.versions(),**{x:version(x) for x in ['statsmodels','patsy','scikit-learn','matplotlib','nibabel','openpyxl','pydicom','Pillow']}},random_seed=SEED,organs=NAMES,n_clinical=220,n_analysis=len(d),n_reference=int(d.age.lt(45).sum()),young_reference='cohort-internal age<45; equal subjects; leave-one-out for reference donors',distance='weighted 2E|X-Y|-E|X-Xprime|-E|Y-Yprime| = scipy energy_distance squared',connectivity='exp(-D), no MI; adjacency diagonal zero',compression=dict(K=4000,**p.frozen.ALGO),GAM='mgcv Gaussian identity REML s(age,bs=cr,k=6)+male+BMI_centered; same R backend',edge_contrast='fixed discovery 41 to 68 years primary; PETCT P10/P90 sensitivity separately',organ_contrast='V_TV integral absolute derivative 30–70 primary per final discovery; signed V_PET 70–30 secondary',KDE=dict(function='compute_probability_matrix_kde',bandwidth=.2,exponent=.25,definition='(1-F_KDE(abs(W))**.25)*sign(mean(W_reference)-W)',scope='legacy method transported to frozen K4000 network; not a locked validated MAS from the current discovery cohort',leave_one_out=True),clinical_covariates=COV,technical_covariates_available=['scanner','SeriesDescription','DICOM ReconstructionMethod (three protocols)','dose','uptake_time','study_date'],technical_unavailable=['verified acquisition blood glucose','detailed reconstruction iterations/filter settings','acquisition site variation'],clinical_transformations=TRANS,standardized_effect='beta*sampleSD(predictor)/sampleSD(transformed outcome); algebraically identical to z-standardized OLS on the same complete cases',FDR_families={'A':'MAS Tier1 6 outcomes','B':'MAS Tier2 22 outcomes','C':'prespecified organ NAB tests','D':'thyroid MAS and thyroid NAB','incremental':'six M2 vs M1 F tests','edges':'105 GAM overall age tests','organs':'15 age tests and separate 15 contrasts'},CV='5 folds x20 repeats; training-only young reference including LOO for training donors; training-only spline knots and outcome transformation; R2/MAE on raw outcome scale',limitations=['Conditional correlation bootstrap intervals do not propagate subject-level effect estimation','Shared-young-reference uncertainty not propagated in regression CIs','PNI clinical component units assumed, not independently documented','TyG mmol/L assumption sensitivity only; no verified TyG endpoint','Whole vertebrae are not marrow-specific','Torso fat is not verified visceral adipose tissue','Cross-sectional study, no disease prediction or causal claim'])
 p.js(manifest,OUT/'analysis_manifest.json')
 missing=[dict(item='IR',status='unavailable',reason='IR unavailable in the current PET/CT clinical dataset; excluded from every model'),dict(item='verified TG/glucose units',status='unavailable',reason='TyG only computed as labeled sensitivity variable, not confirmatory'),dict(item='verified PNI component units',status='unavailable',reason='recalculated PNI is secondary conditional on expected units'),dict(item='VAT and marrow-specific ROI',status='unavailable',reason='do not substitute torso_fat/whole vertebrae for different anatomy; use available prespecified SUV comparators'),dict(item='frozen K4000 discovery MAS/NAB result',status='unavailable',reason='legacy KDE method exists but current discovery 01–05 did not lock/validate MAS; transported clinical score analyses are method-conditioned extensions')]
 save(pd.DataFrame(missing),'missing_input_report.csv','00_QC')
 # Format without optional tabulate dependency.
 def table(t,cols):return '```text\n'+t[cols].to_string(index=False,float_format=lambda x:f'{x:.5g}')+'\n```\n'
 text=['# PETCT external validation report\n',f'Computed from real data at {manifest["datetime"]}. This is a cross-sectional analysis.\n',
 '## Cohort description and clinical QC\n','The locked PET/MRI outputs use 870 complete cases (young reference 130), and the primary discovery co-aging analysis uses 740 nonreference subjects; the approximate raw discovery size of 903 is not the modeled N.\n',f'Clinical workbook: 220 × 49. Final analyzable images: {len(d)}. Age range {d.age.min():g}–{d.age.max():g}; young references <45: {int(d.age.lt(45).sum())}. Clinical age retained; two clinical/DICOM age discrepancies audited. Sex coding verified against DICOM gender across all 220: 0=F, 1=M.\n',f'BMI missing {qc["BMI_missing"]}, recovered {qc["BMI_recovered"]}; maximum recorded/recalculated difference {qc["BMI_max_absolute_difference"]:.3g}. Original values retained. PNI discrepancies >1: {qc["PNI_discrepant"]}; recalculated albumin+5×lymphocytes retained as conditional secondary outcome. Units are not independently documented. IR entirely absent and never modeled.\n',f'Clinical/scan dates differ for {qc["date_discordant"]} subjects by 1–11 days; same-date sensitivity included. Distribution histograms, missingness, and 3-IQR flags exported. Plausible outliers retained. TyG uses explicit mmol/L assumption only and is not a primary endpoint.\n',
 '## Imaging–clinical matching and common organs\n','SUV_DICOM_PID exactly matches one whole-body DICOM record per subject. PID fallback was not needed. Five case-only patient-folder differences resolved only with unique case-insensitive match and recorded. No fuzzy matching. Exact DICOM study date selects the session. CT segmentation resampled by nearest neighbour onto the original PET grid; PET values were not resampled. All 220 original DICOM headers confirm BQML and DecayCorrection START. Original PET multiplied by the study/series-specific SUV_ratio using the source processing convention. Actual DICOM PatientID matches imaging or clinical PID for every subject; actual StudyDate matches every selected session. Regional SUVmean computed directly from ROI voxels, with numerical equality to weighted compressed mean verified for every organ.\n',f'Common nodes ({len(NAMES)}): '+', '.join(NAMES)+'. 105 edges. Bilateral/part-specific CT labels combined to match PET45 definitions. Whole vertebrae are not marrow; torso fat is not established VAT. These cannot be renamed to justify marrow/VAT clinical hypotheses.\n',
 '## Q1: Edge-aging replication\n',f'Identical mgcv model and weighted squared-ED networks. Main common contrast is discovery P10/P90 ages 41 and 68; a separate cohort-quantile sensitivity retains the original quantile algorithm. Spearman rho {edge["spearman_rho"]:.4f}, node-bootstrap 95% interval [{edge["CI_low"]:.4f}, {edge["CI_high"]:.4f}], QAP P {edge["permutation_p"]:.5f}, direction concordance {edge["direction_concordance"]:.1%}. Discovery FDR-significant edges: {edge["discovery_significant"]}; same direction {edge["discovery_significant_same_direction"]}; same direction with PETCT nominal P<.05 {edge["discovery_significant_nominal_replicated"]}; with PETCT q<.05 {edge["discovery_significant_FDR_replicated"]}. These are different replication criteria. Do not require binary significance on every edge. Conditional bootstrap does not propagate model-estimation uncertainty. Binomial edge-direction intervals are descriptive because edges share nodes.\n',
 '## Q2: Organ-vulnerability replication\n','Exact frozen mean individual-reference ED reused, equal donor weighting and leave-one-out. Final discovery primary ranking V_TV (30–70 cumulative absolute trajectory variation), with signed V_PET secondary.\n',table(pd.DataFrame(organ),['effect','spearman_rho','CI_low','CI_high','permutation_p']),table(loo.groupby('effect').rho.agg(['min','max']).reset_index(),['effect','min','max']),
 '## MAS/NAB derivation and Q3: MAS-age relationship\n','Original legacy KDE function was extracted unchanged for numerical verification; vectorized CDF implementation matches to 1e-12. Bandwidth .2 and exponent .25 follow existing notebook, MI=0. MAS averages absolute upper-triangle residuals; NAB averages incident edges (excludes diagonal). Young donors use leave-one-out. This is a ONE-SIDED KDE score, preferentially detecting low similarity, not a symmetric abnormality score or a calibrated biological age. The current K4000 discovery stages did not provide a frozen MAS validation result; clinical MAS/NAB tests are explicitly transported-method extensions rather than strict score replication.\n',table(mas,['n','edf','p_age','V_PET','ci_low','ci_high']),
 '## Q4: MAS clinical metabolic associations\n','Natural cubic age spline with 4 centered degrees of freedom, categorical sex and scanner, BMI. Biomarker transformation based on prespecified positive right-skew rule. All tests use endpoint-complete cases; standardized coefficients and model-scale coefficients exported.\n',table(primary,['outcome','N','beta_standardized','CI_low_standardized','CI_high_standardized','p','q_FDR']),
 '## Q5: Incremental information beyond regional SUV\n','M0 clinical covariates; M1 adds biologically matched available regional SUVs; M2 adds MAS on identical subjects. Missing VAT/marrow comparators are explicitly unavailable; no unrelated substitutions. Primary inference is M2 versus M1 partial F test and partial R², not a comparison of separate univariate P values. Cross-validation recalculates young-reference scores on training subjects only; repeat empirical intervals are variability summaries, not population CIs.\n',table(m2,['outcome','N','beta_standardized','partial_R2','delta_adjusted_R2','partial_F_p','q_FDR']),table(cv,['outcome','model','mean_CV_R2','empirical_low','empirical_high','mean_MAE']),
 '## Q6: Organ-specific NAB associations\n','Liver, skeletal muscle, spleen, kidney: only specified hypothesis pairs, always with the same organ SUV. Thyroid tests are separate exploratory family. VAT/marrow analyses are unavailable because corresponding anatomy is not established.\n',table(assoc[(assoc.family=='C')&(assoc.q_FDR<.05)],['predictor','outcome','N','beta_standardized','q_FDR']),
 '## Q7: Co-aging replication\n',f'Exact discovery procedure: refit organ GAM in nonreference (age≥45) participants, Pearson response-residual correlation; QAP matrix comparison. rho {coaging["spearman_rho"]:.4f}, interval [{coaging["CI_low"]:.4f}, {coaging["CI_high"]:.4f}], QAP P {coaging["permutation_p"]:.5f}; direction {coaging["direction_concordance"]:.1%}. Individual-edge inference uses the reused sex/age-decade/BMI-block permutations and paired-row bootstrap. Locked discovery representative axes separately exported.\n',
 '## Sensitivity analyses\n','Linear age, HC3, Huber regression when influence thresholds triggered, one-at-a-time removal of influential observations, fasting-glucose adjustment for nonglucose outcomes, uptake-time/dose adjustment, reconstruction-protocol adjustment, DICOM age sensitivity and same-day clinical/scan subset. Young-reference half/three-quarter resampling (20 repeats each) evaluates score stability in fixed nonreference targets. Original values retained. Sensitivity tests are diagnostic, not independent confirmatory discoveries.\n',table(sens[sens.model.isin(['linear_age','HC3','glucose_adjusted','same_date','uptake_dose_adjusted','reconstruction_protocol_adjusted','DICOM_age_sensitivity'])],['outcome','model','N','beta_standardized','p']),
 '## Limitations and key conclusions\n','Interpret directions, magnitude, uncertainty, FDR and supportive CV together. A small P value alone does not establish superiority to SUV. Negative CV R² means no useful out-of-sample explanatory performance against the held-out mean baseline; report it without truncation. Shared cohort-internal reference induces dependence; main CIs do not propagate reference selection. Scanner is available (two models) and included clinically, whereas strict replication preserves discovery sex/BMI specification. DICOM reconstruction method is available and used in sensitivity; detailed reconstruction iterations/filter settings, site and acquisition glucose are not verified. Cross-platform segmentation differences and internal references remain limitations.\n',f'Tier1 MAS FDR findings: {int(primary.q_FDR.lt(.05).sum())}/6; incremental M2-versus-M1 FDR findings: {int(m2.q_FDR.lt(.05).sum())}/6. Findings are cross-sectional and conditional on the legacy KDE definition. Do not claim disease prediction, causality, or that MAS is superior to SUV.\n','## Exact output paths\n','All output files are indexed in `output_inventory.csv`, including absolute paths, byte counts and SHA256 hashes. Main figures: Figure5A–E in PDF and 350-dpi TIFF.\n']
 (OUT/'PETCT_external_validation_report.md').write_text('\n'.join(text))
 save(pd.DataFrame(SAMPLE_ROWS),'52_model_sample_sizes.csv');save(pd.DataFrame(SAMPLE_IDS),'model_subject_membership.csv','00_QC')
 p.js(dict(edge=edge,organ=organ,coaging=coaging,n=len(d),tier1_FDR=int(primary.q_FDR.lt(.05).sum()),incremental_FDR=int(m2.q_FDR.lt(.05).sum())),OUT/'logs/execution_summary.json')
 inventory=[]
 for x in sorted(OUT.rglob('*')):
  if x.is_file() and x.name!='output_inventory.csv':inventory.append(dict(path=str(x.resolve()),relative_path=str(x.relative_to(OUT)),bytes=x.stat().st_size,sha256=p.sha(x)))
 save(pd.DataFrame(inventory),'output_inventory.csv',folder='.')

if __name__=='__main__':
 d,W=load_data();print('Analyzable cohort',len(d),flush=True)
 edge=replicate_edges(d,W);print('Edge replication complete',flush=True)
 A,ref,organ=organ_replication(d);print('Organ replication complete',flush=True)
 d,E=network_scores(d,W,ref);print('MAS/NAB complete',flush=True)
 assoc=association_models(d,E);inc,cv=incremental_models(d,E);partial_plots(d);coa=coaging_replication(d,A,ref)
 report(d,edge,organ,coa,assoc,inc,cv);print('STATISTICAL ANALYSIS COMPLETE',flush=True)
