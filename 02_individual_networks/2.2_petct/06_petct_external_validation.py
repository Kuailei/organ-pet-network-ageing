"""PET/CT validation: audited clinical QC and frozen K4000 image processing.
Run with pet_seg Python; upstream data are strictly read only.
"""
from pathlib import Path
import os,sys,json,hashlib,argparse,traceback,time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import pandas as pd
import nibabel as nib
from nibabel.processing import resample_from_to
from concurrent.futures import ProcessPoolExecutor,as_completed
DISC=Path('/mnt/HDD_1/HDD2_users/hanfei/age/age_pet_connectomes')
BASE=Path('/mnt/HDD_1/Screen/Shaoyifu_screen')
sys.path.insert(0,str(DISC));sys.dont_write_bytecode=True
import spatial_k4000 as frozen
OUT=Path(__file__).parent/'PETCT_external_validation'
SEED=20260920
CT_ROI={'brain':('organ',[90]),'spleen':('organ',[1]),'kidney':('organ',[2,3]),'liver':('organ',[5]),'stomach':('organ',[6]),'pancreas':('organ',[7]),'adrenal_glands':('organ',[8,9]),'lung':('organ',[10,11,12,13,14]),'thyroid_gland':('organ',[17]),'intestine':('organ',[18,19,20]),'heart':('organ',[51]),'subcutaneous_fat':('tissue',[1]),'torso_fat':('tissue',[2]),'skeletal_muscle':('tissue',[3]),'vertebrae':('organ',list(range(26,51)))}
NAMES=list(CT_ROI)
MAP=dict(zip(['PID','SUV_DICOM_PID','检查日期','性别','年龄','身高','体重','BMI','IR','PNI','肌酐','空腹血糖','ALT','AST','ALP','γ_谷氨酰基转移酶','总蛋白','白蛋白','球蛋白','A_G','总胆红素','直接胆红素','间接胆红素','TG','TC','HDL_C','LDL_C','尿酸','同型半胱氨酸','CRP','白细胞','红细胞计数','血红蛋白','血小板','中性粒百分比','淋巴百分比','单核百分比','嗜酸百分比','嗜碱百分比','中性粒细胞','总淋巴细胞','单核细胞','嗜酸','嗜碱','TSH','TT3','TT4','FT3','FT4'],['clinical_pid','imaging_pid','exam_date','sex','age','height_cm','weight_kg','bmi_raw','IR','pni_raw','creatinine','fasting_glucose','ALT','AST','ALP','GGT','total_protein','albumin','globulin','albumin_globulin_ratio','total_bilirubin','direct_bilirubin','indirect_bilirubin','TG','TC','HDL_C','LDL_C','uric_acid','homocysteine','CRP','WBC','RBC','hemoglobin','platelets','neutrophil_pct','lymphocyte_pct','monocyte_pct','eosinophil_pct','basophil_pct','neutrophil_abs','lymphocyte_abs','monocyte_abs','eosinophil_abs','basophil_abs','TSH','TT3','TT4','FT3','FT4']))
def save(d,name,folder='tables'):
 p=OUT/folder/name;p.parent.mkdir(parents=True,exist_ok=True);d.to_csv(p,index=False)
def js(obj,path):
 Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def norm(s):return s.astype('string').str.strip().str.replace(r'\.0$','',regex=True)
def qc_clinical_data():
 for f in ['00_QC','01_replication','02_network_scores','03_clinical_associations','04_incremental_value','05_coaging','figures','tables','logs','subjects']: (OUT/f).mkdir(parents=True,exist_ok=True)
 raw=pd.read_excel(BASE/'Info/临床信息.xlsx',dtype={'PID':str,'SUV_DICOM_PID':str})
 assert raw.shape==(220,49)
 save(raw,'clinical_original.csv','00_QC');save(pd.DataFrame(MAP.items(),columns=['source_column','standardized_column']),'column_mapping.csv','00_QC')
 d=raw.rename(columns=MAP).copy()
 for c in ['clinical_pid','imaging_pid']:d[c]=norm(d[c])
 for c in set(d)-{'clinical_pid','imaging_pid','exam_date'}:d[c]=pd.to_numeric(d[c],errors='coerce')
 d['BMI_calculated']=(d.weight_kg/(d.height_cm/100)**2).where((d.height_cm>0)&(d.weight_kg>0))
 d['BMI_final']=d.bmi_raw.where(d.bmi_raw.gt(0)).fillna(d.BMI_calculated)
 d['BMI_difference']=d.bmi_raw-d.BMI_calculated
 save(d[['clinical_pid','bmi_raw','height_cm','weight_kg','BMI_calculated','BMI_final','BMI_difference']],'04_BMI_QC.csv')
 d['pni_recalculated']=(d.albumin+5*d.lymphocyte_abs).where((d.albumin>0)&(d.lymphocyte_abs>=0))
 d['pni_difference']=d.pni_raw-d.pni_recalculated;d['pni_qc_flag']=d.pni_difference.abs()>1
 d['PNI_final']=d.pni_recalculated
 save(d[['clinical_pid','pni_raw','pni_recalculated','pni_difference','pni_qc_flag','PNI_final']],'05_PNI_QC.csv')
 for name,num,den in [('TG_HDL_ratio',d.TG,d.HDL_C),('NLR',d.neutrophil_abs,d.lymphocyte_abs),('PLR',d.platelets,d.lymphocyte_abs),('SII',d.platelets*d.neutrophil_abs,d.lymphocyte_abs)]:d[name]=(num/den).where((den>0)&(num>=0))
 d['non_HDL_C']=d.TC-d.HDL_C
 d['TyG_assumed_mmol_sensitivity']=np.log((d.TG*88.57*d.fasting_glucose*18.0182/2).where((d.TG>0)&(d.fasting_glucose>0)))
 rows=[];flags=[]
 for c in d.select_dtypes('number'):
  if c=='sex':continue
  x=d[c];q1,q3=x.quantile([.25,.75]);iqr=q3-q1
  rows.append(dict(variable=c,N=int(x.count()),missing_count=int(x.isna().sum()),missing_percentage=100*x.isna().mean(),median=x.median(),q25=q1,q75=q3,IQR=iqr,mean=x.mean(),SD=x.std(),minimum=x.min(),maximum=x.max(),skewness=x.skew()))
  for i in d.index[(x<q1-3*iqr)|(x>q3+3*iqr)]:flags.append(dict(clinical_pid=d.loc[i,'clinical_pid'],variable=c,value=x[i],reason='outside 3 IQR; retained'))
 save(pd.DataFrame(rows),'00_clinical_QC_summary.csv');save(pd.DataFrame(rows)[['variable','missing_count','missing_percentage']],'01_missingness_summary.csv');save(pd.DataFrame(flags),'outlier_flags.csv','00_QC')
 save(d.groupby('sex',dropna=False).size().rename('N').reset_index().assign(percentage=lambda x:100*x.N/len(d)),'categorical_QC.csv','00_QC')
 h=pd.read_csv(BASE/'data/Dicom_header/Dicom_organized.csv',dtype={'PID':str,'Study_date':str});h.PID=norm(h.PID)
 wb=h[h.SeriesDescription.str.contains('WB',case=False,na=False)].copy()
 matches=[]
 for r in d.to_dict('records'):
  t=wb[wb.PID==r['imaging_pid']];method='exact_SUV_DICOM_PID'
  if t.empty:t=wb[wb.PID==r['clinical_pid']];method='exact_PID'
  row=dict(clinical_pid=r['clinical_pid'],imaging_pid=r['imaging_pid'],matching_method=method,match_status='unmatched',matched_imaging_subject=None)
  if len(t)==1:
   a=t.iloc[0];row.update(match_status='matched',matched_imaging_subject=a.Patient_name,PID=a.PID,gender=a.gender,scanner=a.ManufacturerModelName,uptake_time=a.post_inj_time,dose=a.Dose,SUV_ratio=a.SUV_ratio,study_date=a.Study_date,imaging_age=a.age,series=a.SeriesDescription)
   subject=BASE/'data/Processed'/a.Patient_name
   if not subject.exists():
    candidates=[x for x in (BASE/'data/Processed').iterdir() if x.is_dir() and x.name.casefold()==a.Patient_name.casefold()]
    if len(candidates)==1:
     subject=candidates[0];row['matching_method']+=';unique_case_insensitive_folder';row['matched_imaging_subject']=subject.name
   sessions=sorted((subject/'Nifti').glob(str(a.Study_date)+'*FDG*'))
   if len(sessions)!=1:row['match_status']='missing_or_ambiguous_session'
   else:
    ses=sessions[0];row.update(pet=str(ses/'PET_WB.nii.gz'),organ=str(subject/'seg'/ses.name/'CT_organ_seg.nii.gz'),tissue=str(subject/'seg'/ses.name/'CT_tissue_seg.nii.gz'))
    if not all(Path(row[k]).exists() for k in ['pet','organ','tissue']):row['match_status']='missing_image'
  elif len(t)>1:row['match_status']='ambiguous_WB_metadata'
  matches.append(row)
 m=pd.DataFrame(matches);assert not m.clinical_pid.duplicated().any();assert not m.loc[m.match_status=='matched','matched_imaging_subject'].duplicated().any()
 save(m,'02_subject_matching_report.csv');save(wb[~wb.PID.isin(m.PID)],'unmatched_imaging_subjects.csv','00_QC')
 d=d.merge(m,on=['clinical_pid','imaging_pid'],validate='one_to_one');d['date_gap_days']=(pd.to_datetime(d.exam_date)-pd.to_datetime(d.study_date,format='%Y%m%d')).dt.days
 assert pd.crosstab(d.sex,d.gender).loc[0,'M']==0 and pd.crosstab(d.sex,d.gender).loc[1,'F']==0
 save(d,'06_derived_biomarkers.csv');save(d[['clinical_pid','exam_date','study_date','date_gap_days','age','imaging_age']],'date_age_QC.csv','00_QC')
 save(pd.DataFrame([dict(discovery_name=n,validation_name=n,canonical_name=n,included=True,discovery_labels=str(frozen.ROI[n]),validation_labels=str(CT_ROI[n]),reason='union of corresponding CT labels; vertebrae is whole vertebrae, not marrow; torso_fat is not established VAT' if n in ['vertebrae','torso_fat'] else 'same anatomical union; cross-modality segmentation limitation') for n in NAMES]),'03_common_organs.csv')
 summary=dict(clinical_n=len(d),imaging_subjects=len(wb),exact_metadata_matches=int(m.PID.notna().sum()),unmatched_clinical=int(m.PID.isna().sum()),unmatched_imaging=int((~wb.PID.isin(m.PID)).sum()),duplicate_WB_identifiers=int(wb.PID.duplicated().sum()),matched=int(d.match_status.eq('matched').sum()),BMI_missing=int(d.bmi_raw.isna().sum()),BMI_recovered=int((d.bmi_raw.isna()&d.BMI_final.notna()).sum()),BMI_max_absolute_difference=float(d.BMI_difference.abs().max()),PNI_discrepant=int(d.pni_qc_flag.sum()),IR_missing=int(d.IR.isna().sum()),date_discordant=int(d.date_gap_days.ne(0).sum()),date_gap_range=[float(d.date_gap_days.min()),float(d.date_gap_days.max())])
 js(summary,OUT/'00_QC/QC_summary.json');print(summary,flush=True)
 return d

def process_subject(r):
 pid=str(r['PID']);dest=OUT/'subjects'/pid;dest.mkdir(exist_ok=True)
 fingerprint=hashlib.sha256(json.dumps(dict(files=[(r[k],Path(r[k]).stat().st_size,Path(r[k]).stat().st_mtime_ns) for k in ['pet','organ','tissue']],ratio=r['SUV_ratio'],roi=CT_ROI,algo=frozen.ALGO,K=4000,source_sha=sha(DISC/'spatial_k4000.py'),version=2),sort_keys=True).encode()).hexdigest()
 if (dest/'complete.json').exists() and json.loads((dest/'complete.json').read_text()).get('fingerprint')==fingerprint:return dict(PID=pid,status='cached')
 try:
  img=nib.load(r['pet']);ratio=float(r['SUV_ratio']);assert np.isfinite(ratio) and ratio>0
  pet=img.get_fdata(dtype=np.float32)*ratio;assert pet.ndim==3
  vectors={};qc=[];saved={};means={};grids=[]
  for source in ['organ','tissue']:
   segim=nib.load(r[source]);arr=np.asanyarray(segim.dataobj)
   assert np.isfinite(arr).all() and np.allclose(arr,np.rint(arr),atol=1e-4)
   assert set(np.unique(arr)).issubset(set(range(118)) if source=='organ' else {0,1,2,3})
   # CT segmentation is authoritative. Nearest-neighbour resampling only, never PET interpolation.
   compact=nib.Nifti1Image(arr.astype(np.uint8),segim.affine)
   resampled=segim.shape!=img.shape or not np.allclose(segim.affine,img.affine,atol=1e-4,rtol=0)
   seg=np.asanyarray(resample_from_to(compact,img,order=0).dataobj) if resampled else arr
   grids.append(dict(source=source,original_shape=list(segim.shape),PET_shape=list(img.shape),resampled=resampled,interpolation='nearest neighbour',source_affine=segim.affine.tolist(),PET_affine=img.affine.tolist()))
   del arr,compact
   for name,(src,labels) in CT_ROI.items():
    if src!=source:continue
    mask=np.isin(seg,labels);valid=mask&np.isfinite(pet);x=pet[valid].astype(float);n=len(x)
    if n<20:raise ValueError(f'{name}: only {n} finite ROI voxels (<20)')
    pts=nib.affines.apply_affine(img.affine,np.argwhere(valid));p,a,w,hist=frozen.compress(pts,x,4000,**frozen.ALGO)
    assert np.isclose(np.average(a,weights=w),x.mean(),rtol=1e-10,atol=1e-10)
    vectors[name]=frozen.distribution(a,w);saved[name+'__x']=a;saved[name+'__w']=w;saved[name+'__p']=p
    means[name]=float(x.mean());qc.append(dict(roi=name,n_raw=n,n_compressed=len(a),n_nonfinite=int(mask.sum()-n),n_zero=int((x==0).sum()),n_negative=int((x<0).sum()),SUVmean=x.mean(),compressed_weighted_mean=np.average(a,weights=w),volume_ml=int(mask.sum())*abs(np.linalg.det(img.affine[:3,:3]))/1000))
   del seg
  D=np.zeros((15,15))
  for i in range(15):
   for j in range(i):D[i,j]=D[j,i]=frozen.ed_sorted(vectors[NAMES[i]],vectors[NAMES[j]])
  W=np.exp(-D);np.fill_diagonal(W,0)
  np.savez_compressed(dest/'compressed_K4000.npz',**saved)
  np.savez_compressed(dest/'connectome.npz',PID=pid,roi_names=NAMES,D=D,W=W,SUVmean=[means[n] for n in NAMES])
  pd.DataFrame(qc).to_csv(dest/'qc.csv',index=False);js(grids,dest/'grid_QC.json');js(dict(fingerprint=fingerprint,PID=pid),dest/'complete.json')
  return dict(PID=pid,status='ok')
 except Exception as e:
  (dest/'failure.log').write_text(traceback.format_exc());return dict(PID=pid,status='failed',reason=str(e))

def run_images(d,workers):
 jobs=d[d.match_status.eq('matched')].to_dict('records');results=[]
 with ProcessPoolExecutor(max_workers=workers) as pool:
  futures=[pool.submit(process_subject,r) for r in jobs]
  for f in as_completed(futures):
   r=f.result();results.append(r);print(f'Image processing {len(results)}/{len(jobs)}: {r}',flush=True);save(pd.DataFrame(results),'imaging_completion.csv','00_QC')
 return results
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['qc','images','all'],default='all');p.add_argument('--workers',type=int,default=6);a=p.parse_args()
 d=qc_clinical_data()
 if a.stage!='qc':run_images(d,a.workers)
 if a.stage=='all':
  import subprocess
  for name in ['audit_dicom_units.py','petct_statistics.py','verify_petct_outputs.py']:
   subprocess.run([sys.executable,str(Path(__file__).with_name(name))],check=True)
