from pathlib import Path
import pandas as pd,pydicom,json
root=Path('/mnt/HDD_1/Screen/Shaoyifu_screen/data/Dicom/Dicom_healthy')
out=Path(__file__).parent/'PETCT_external_validation/00_QC'
d=pd.read_csv(out.parent/'tables/06_derived_biomarkers.csv',dtype={'PID':str})
rows=[]
for r in d.to_dict('records'):
 folder=root/r['matched_imaging_subject']/r['series'];files=sorted(x for x in folder.glob('*') if x.is_file() and not x.name.startswith('.'))
 row=dict(PID=r['PID'],series=r['series'],folder=str(folder))
 try:
  ds=pydicom.dcmread(files[0],stop_before_pixels=True)
  row.update(DICOM_PatientID=str(ds.PatientID),DICOM_StudyDate=str(ds.StudyDate),Units=str(ds.get('Units','')),CorrectedImage=str(ds.get('CorrectedImage','')),DecayCorrection=str(ds.get('DecayCorrection','')),RescaleSlope=float(ds.get('RescaleSlope',1)),RescaleIntercept=float(ds.get('RescaleIntercept',0)),ReconstructionMethod=str(ds.get('ReconstructionMethod','')),ManufacturerModelName=str(ds.get('ManufacturerModelName','')),status='read')
 except Exception as e:row.update(status='unavailable',reason=str(e))
 rows.append(row)
a=pd.DataFrame(rows);a.to_csv(out/'DICOM_units_audit.csv',index=False);print(a.groupby(['status','Units'],dropna=False).size().to_string())
print('non-BQML records',a.loc[a.Units.ne('BQML'),['PID','Units','status']].to_string(index=False))
