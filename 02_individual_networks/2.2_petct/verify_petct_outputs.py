"""Independent numeric and file-integrity checks on actual validation outputs."""
from pathlib import Path
import json,re,hashlib,sys
import numpy as np,pandas as pd
from scipy.stats import energy_distance
from statsmodels.stats.multitest import multipletests
from PIL import Image
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('output',nargs='?',type=Path,default=Path(__file__).parent/'PETCT_external_validation')
parser.add_argument('--reuse-verified-energy',action='store_true')
parser.add_argument('--verification-output',type=Path)
args=parser.parse_args()
OUT=args.output
checks=[]
def check(name,test):
 if not test:raise AssertionError(name)
 checks.append(name)
def csv(name,folder='tables',**kwargs):return pd.read_csv(OUT/folder/name,**kwargs)
d=csv('analysis_subjects.csv','00_QC',dtype={'PID':str});N=len(d);match=csv('02_subject_matching_report.csv',dtype=str);nodes=csv('03_common_organs.csv');names=nodes.canonical_name.tolist();iu=np.triu_indices(len(names),1)
check('220 clinical rows and unique IDs',len(match)==220 and match.clinical_pid.nunique()==220 and match.imaging_pid.nunique()==220)
check('all imaging IDs have unambiguous mapping',match.match_status.eq('matched').all() and match.matched_imaging_subject.nunique()==220)
check('15 organs and 105 edges',len(names)==15 and len(iu[0])==105)
check('unique analysis subjects',d.PID.nunique()==N)
for pid in d.PID:
 f=OUT/'subjects'/pid;z=np.load(f/'connectome.npz');q=pd.read_csv(f/'qc.csv')
 check('identity, geometry and adjacency '+pid,str(z['PID'])==pid and z['roi_names'].tolist()==names and np.allclose(z['D'],z['D'].T) and np.all(z['D']>=0) and np.all(np.diag(z['W'])==0) and np.allclose(z['W'][iu],np.exp(-z['D'][iu])))
 check('compression weights preserve original SUVmean '+pid,np.allclose(q.SUVmean,q.compressed_weighted_mean,rtol=1e-10,atol=1e-10) and q.n_raw.ge(20).all() and np.array_equal(q.n_compressed,np.minimum(q.n_raw,4000)))
 if pid==d.PID.iloc[0]:
  if args.reuse_verified_energy:
   previous=json.loads((OUT/'logs/verification.json').read_text())
   check('prior independent energy verification passed',previous['status']=='PASS' and 'all105 edges match independent SciPy squared weighted energy' in previous['checks'])
   inventory=pd.read_csv(OUT/'output_inventory.csv').set_index('relative_path')
   for filename in ['compressed_K4000.npz','connectome.npz']:
    path=f/filename
    check('unchanged independently verified energy input '+filename,hashlib.sha256(path.read_bytes()).hexdigest()==inventory.loc[str(path.relative_to(OUT)),'sha256'])
  else:
   v=np.load(f/'compressed_K4000.npz')
   errors=[abs(z['D'][i,j]-energy_distance(v[names[i]+'__x'],v[names[j]+'__x'],v[names[i]+'__w'],v[names[j]+'__w'])**2) for i,j in zip(*iu)]
   check('all105 edges match independent SciPy squared weighted energy',max(errors)<1e-10)
complete={p.parent.name for p in (OUT/'subjects').glob('*/complete.json')}
check('no silent image omission',set(d.PID)==complete)
r=np.load(OUT/'02_network_scores/residual_networks.npz');mas=csv('30_petct_MAS.csv',dtype={'PID':str});nab=csv('32_petct_NAB_wide.csv',dtype={'PID':str})
check('MAS IDs and off-diagonal aggregation',r['PID'].tolist()==mas.PID.tolist()==d.PID.tolist() and np.allclose(mas.MAS,abs(r['residual'][:,iu[0],iu[1]]).mean(axis=1)))
check('NAB IDs and 14-edge aggregation',nab.PID.tolist()==d.PID.tolist() and np.allclose(nab[['NAB_'+n for n in names]],abs(r['residual']).sum(axis=2)/14))
for name in ['40_MAS_clinical_associations_primary.csv','41_MAS_clinical_associations_secondary.csv','42_NAB_organ_specific_associations.csv','43_thyroid_exploratory_associations.csv']:
 t=csv(name);check('finite coefficients '+name,np.isfinite(t[['beta','p','beta_standardized','q_FDR']]).all().all());check('BH family '+name,np.allclose(t.q_FDR,multipletests(t.p,method='fdr_bh')[1]));check('IR excluded '+name,not t.formula.str.contains(r'\bIR\b',regex=True).any())
m=csv('50_incremental_value_models.csv');member=csv('model_subject_membership.csv','00_QC',dtype={'PID':str})
for y,a in m.groupby('outcome'):
 sets=[set(member.loc[(member.outcome==y)&(member.model==label),'PID']) for label in ['M0','M1','M2']]
 check('identical subjects across nested models '+y,sets[0]==sets[1]==sets[2] and len(sets[0])==a.N.iloc[0] and a.N.nunique()==1)
 f=a.set_index('model');check('partial R2 identity '+y,np.isclose(f.loc['M2','partial_R2'],(f.loc['M2','R2']-f.loc['M1','R2'])/(1-f.loc['M1','R2'])))
check('incremental FDR family',np.allclose(m.loc[m.model=='M2','q_FDR'],multipletests(m.loc[m.model=='M2','partial_F_p'],method='fdr_bh')[1]))
cv=csv('cross_validation_folds.csv','04_incremental_value');check('CV 6 outcomes x20 repeats x5 folds x3 models',len(cv)==1800 and cv[['outcome','repeat','fold','model']].duplicated().sum()==0 and np.isfinite(cv[['R2','MAE']]).all().all())
for name in ['Figure5A_edge_replication','Figure5B_organ_vulnerability_replication','Figure5C_MAS_age_trajectory','Figure5D_clinical_association_heatmap','Figure5E_incremental_value']:
 pdf=OUT/'figures'/(name+'.pdf');tif=OUT/'figures'/(name+'.tiff');check('PDF nonempty '+name,pdf.stat().st_size>3000 and pdf.read_bytes().startswith(b'%PDF'))
 im=Image.open(tif);check('TIFF resolution and content '+name,min(im.size)>800 and np.asarray(im.resize((100,100))).std()>5 and min(im.info.get('dpi',(0,0)))>=300)
check('reports and manifest exist',(OUT/'PETCT_external_validation_report.md').stat().st_size>2000 and (OUT/'analysis_manifest.json').exists())
verification_output=args.verification_output or OUT/'logs/verification.json'
json.dump(dict(status='PASS',n_checks=len(checks),n_subjects=N,n_organs=15,n_edges=105,checks=checks),open(verification_output,'x' if args.verification_output else 'w'),indent=2)
print('PASS',len(checks),'checks;',N,'subjects; 15 organs; 105 edges')
