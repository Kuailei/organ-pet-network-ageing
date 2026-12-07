"""Summarise Part A R outputs into results/partA_si.csv, partA_si_bmi.csv, partA_fat_adjusted.csv.
Subject identifiers are replaced by pseudonymous study IDs (MRI0001.., CT0001..); mapping kept in private/."""
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path('/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf')
I, RES = OUT / 'results/intermediate', OUT / 'results'
R5C = {'PETMRI': 1.0566510602205594, 'PETCT': 0.953907752754285}
CUTS = [-np.inf, 18.5, 24.0, 28.0, np.inf]
LABS = ['<18.5', '18.5-23.9', '24.0-27.9', '>=28.0']


def pct(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return np.percentile(x, [2.5, 97.5]) if len(x) else (np.nan, np.nan)


si_rows, slope_rows, fat_rows, maps = [], [], [], []
for co, pre in [('PETMRI', 'MRI'), ('PETCT', 'CT')]:
    s = pd.read_csv(OUT / 'private/intermediate' / f'si_{co}.csv', dtype={'PID': str})
    s['study_id'] = [f'{pre}{k + 1:04d}' for k in range(len(s))]
    maps.append(s[['study_id', 'PID', 'cohort']])
    s['BMI_group'] = pd.cut(s.BMI, CUTS, right=False, labels=LABS)
    si_rows.append(s[['study_id', 'cohort', 'age', 'male', 'BMI', 'BMI5', 'BMI_group', 's_i']])
    sl = pd.read_csv(I / f'si_slope_{co}.csv').iloc[0]
    bt = pd.read_csv(I / f'si_boot_{co}.csv')
    slope_rows.append(dict(cohort=co, kind='linear', n=int(sl.n), slope_BMI5=sl.slope_BMI5, ci_low=sl.ci_low, ci_high=sl.ci_high,
                           P_lm=sl.P_lm, P_boot=sl.P_boot_two_sided, B_valid=int(sl.B_valid), seed=int(sl.seed),
                           R5_c=R5C[co], slope_minus_c=sl.slope_BMI5 - R5C[co], curve_edf=sl.curve_edf, curve_P=sl.curve_p))
    for g, d in s.groupby('BMI_group', observed=False):
        q1, md, q3 = np.percentile(d.s_i, [25, 50, 75]) if len(d) else (np.nan,) * 3
        slope_rows.append(dict(cohort=co, kind='group', BMI_group=g, n=len(d), median=md, q25=q1, q75=q3))
    # ---- fat adjusted
    p = pd.read_csv(I / f'fat_point_{co}.csv').iloc[0]
    b = pd.read_csv(I / f'fat_boot_{co}.csv')
    for m, lab in [(0, 'M0 (R5 model, subsample)'), (1, 'M1 + Dixon FF' if co == 'PETMRI' else 'M1 + CT fat index'), (2, 'M2 + PET fat-like fraction')]:
        r = dict(cohort=co, model=lab, n_subsample=int(p.n_subsample), n_edge_min=int(p.n_edge_min), n_edge_max=int(p.n_edge_max),
                 c=p[f'c{m}'], c_ci_low=pct(b[f'c{m}'])[0], c_ci_high=pct(b[f'c{m}'])[1],
                 cosine=p[f'cos{m}'], cosine_ci_low=pct(b[f'cos{m}'])[0], cosine_ci_high=pct(b[f'cos{m}'])[1],
                 norm_D=p[f'nD{m}'], B_valid=int(p.B_valid), seed=int(p.seed))
        if m == 0:
            r.update(full_sample_c=R5C[co], subsample_minus_full=p.c0 - R5C[co])
        else:
            ex = b[f'expl{m}']; lo, hi = pct(ex)
            r.update(share_explained=p[f'expl{m}'], share_ci_low=lo, share_ci_high=hi)
            c_lo, c_hi = r['c_ci_low'], r['c_ci_high']
            if lo <= 0 <= hi:
                v = 'not explained by organ fat indices (share CI includes 0)'
            elif c_lo <= 0 <= c_hi:
                v = 'mainly explained by shared fat infiltration'
            else:
                v = 'partly explained by fat infiltration; ageing-like component beyond fat remains'
            r['classification_locked'] = v
        if m == 2:
            r['M2_forms'] = p.M2_forms
        fat_rows.append(r)

pd.concat(si_rows).to_csv(RES / 'partA_si.csv', index=False)
pd.DataFrame(slope_rows).to_csv(RES / 'partA_si_bmi.csv', index=False)
pd.DataFrame(fat_rows).to_csv(RES / 'partA_fat_adjusted.csv', index=False)
pd.concat(maps).to_csv(OUT / 'private/partA_study_id_map.csv', index=False)
print(pd.DataFrame(slope_rows).to_string()); print(pd.DataFrame(fat_rows).T.to_string())
