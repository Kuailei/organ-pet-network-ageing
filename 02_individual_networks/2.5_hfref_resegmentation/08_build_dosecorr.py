"""Amendment 2, step 8: AZ002 and AZ007 (locked exclusion: SUV quantification failure) are entered with an image-derived dose
correction. Their in-window activity is 9.5% / 11.6% of the decayed DICOM dose versus a cohort median of 36.7% (robust z -4.7 /
-4.4; next lowest 19.7%), i.e. much less activity entered the circulation than recorded. SUV_ratio is multiplied by
k = cohort median fraction / own fraction (results/dose_check/window_dose_fraction.csv). Network build = frozen pipeline via
code/build_anzhen_connectomes.process (existing segmentations, no geometry change); outputs to amendment2_reseg/subjects."""
import sys, pandas as pd
from pathlib import Path
OUT = Path('/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf'); A2 = OUT / 'amendment2_reseg'
sys.path.insert(0, str(OUT / 'code')); sys.dont_write_bytecode = True
import build_anzhen_connectomes as B  # noqa: E402
B.SUBJ = A2 / 'subjects'
B.mip = lambda pet, az: None   # do not overwrite the locked MIP images
k = pd.read_csv(A2 / 'results/dose_check/window_dose_fraction.csv').set_index('AZ_ID').k_correction
m = pd.read_csv(OUT / 'private/step0_full.csv')[['AZ_ID', 'folder', 'SUV_ratio']].set_index('AZ_ID')
for az in ['AZ002', 'AZ007']:
    r = dict(AZ_ID=az, folder=m.loc[az, 'folder'], SUV_ratio=float(m.loc[az, 'SUV_ratio'] * k[az]))
    print(az, 'k = %.3f' % k[az], B.process(r))
