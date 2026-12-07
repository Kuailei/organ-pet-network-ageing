#!/usr/bin/env python3
"""Step 6: validation and age models for hypotheses 1 (stroma) and 2 (red pulp heterogeneity).

Usage: python -I 06_models_stroma_rp.py [pilot|all]
QC (measurement quality, decided by the user 2026-11-19): slides whose spleen sample has GTEx autolysis score
  SMATSSCR >= 2 are excluded from all models below. Step 2 white pulp results are re-reported under the same QC.
Model as Figure 4: y ~ age_decade + male (age = bin midpoint); heterogeneity endpoints add the window mean.
Validation first (expected signs):
  stroma fraction  + collagen score (COL1A1, COL1A2, COL3A1, DCN)
  RP cellularity   + red pulp macrophage, neutrophil, PTPRC;  - haemoglobin
  RP eosin share   + haemoglobin
Endpoints (BH within each hypothesis):
  H1 stroma: stroma fraction (logit), large / small stroma fraction (logit), stroma logit SD at 1 and 2 mm (+ mean),
     pseudo-PET of the stroma map (CV, skewness, kurtosis)
  H2 red pulp: RP cellularity, RP eosin share, SD of window RP cellularity and eosin share at 1 and 2 mm (+ mean),
     pseudo-PET of the RP cellularity map (CV, skewness, kurtosis)
  Composite pseudo-PET (stated uptake assumptions, see step 5): CV, skewness, kurtosis - compared in sign with PET/MRI
     (PET/MRI per 10 y: CV +, skewness -, kurtosis -).
Outputs: spleen/results/06_models_stroma_rp/<mode>/
"""
import sys
sys.path.insert(0, '/mnt/HDD_1/HDD2_users/hanfei/基因关联/spleen/code')

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

import common as C

EPS = 0.001


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit(d, y, extra=''):
    x = d[[y, 'age_decade', 'male'] + ([extra] if extra else [])].dropna()
    if len(x) < 10:
        return dict(n=len(x))
    m = smf.ols(f'{y} ~ age_decade + male' + (f' + {extra}' if extra else ''), data=x).fit()
    lo, hi = m.conf_int().loc['age_decade']
    return dict(beta_per10y=m.params['age_decade'], ci_low=lo, ci_high=hi, p=m.pvalues['age_decade'],
                std_beta=m.params['age_decade'] / x[y].std(), n=len(x))


def partial(d, y, x):
    z = d[[y, x, 'age_decade', 'male']].dropna().rename(columns={y: 'yv', x: 'xv'})
    m = smf.ols('yv ~ xv + age_decade + male', data=z).fit()
    t = m.tvalues['xv']
    return dict(spearman=stats.spearmanr(z.yv, z.xv)[0], partial_r=np.sign(t) * np.sqrt(t ** 2 / (t ** 2 + m.df_resid)),
                p_partial=m.pvalues['xv'], n=len(z))


def table(d, spec):
    t = pd.DataFrame([dict(endpoint=n, **fit(d, y, x)) for n, y, x in spec])
    t['q_BH'] = np.nan
    ok = t.p.notna() if 'p' in t else []
    if len(t) and ok.any():
        t.loc[ok, 'q_BH'] = multipletests(t.loc[ok, 'p'], method='fdr_bh')[1]
    return t


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'pilot'
    out = C.RES / '06_models_stroma_rp' / mode
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(C.META).rename(columns={'donor_id': 'donor'})
    s5 = pd.read_csv(C.RES / '05_stroma_rp' / f'slide_metrics_{mode}.csv')
    if 'error' in s5:
        print('step 5 errors excluded:', s5[s5.error.notna()].donor.tolist())
        s5 = s5[s5.error.isna()].drop(columns='error')
    s2 = pd.read_csv(C.SEGMENT / f'slide_metrics_{mode}.csv')
    s2 = s2[[c for c in s2.columns if c in ('donor', 'follicle_density_mm2', 'follicle_area_median_mm2') or
             c.startswith(('logit_sd_', 'mean_', 'pet_'))]]
    rna = pd.read_csv(C.RES / '03_rna' / 'donor_rna_scores.csv')
    sa = pd.read_csv(C.SAMPLE_ATTR, sep='\t', usecols=['SAMPID', 'SMATSSCR'], low_memory=False)
    d = (meta.merge(s5, on='donor').merge(s2, on='donor', how='left', suffixes=('', '_s2'))
         .merge(rna, on='donor', how='left').merge(sa.rename(columns={'SAMPID': 'sample_id'}), on='sample_id', how='left'))
    n_all = len(d)
    excl = d[d.SMATSSCR >= 2]
    d = d[d.SMATSSCR < 2].copy()
    d['male'] = (d.sex == 1).astype(int)
    d['age_decade'] = d.age / 10
    for c in ('wp_frac', 'stroma_frac', 'stroma_large_frac', 'stroma_small_frac', 'stroma_mean_1mm', 'stroma_mean_2mm', 'lumen_frac'):
        d[f'L_{c}'] = logit(d[c])
    d.columns = [c.replace('.', 'p').replace(' ', '_').replace('/', '_').replace('(', '').replace(')', '').replace('+', 'plus')
                 for c in d.columns]
    d.to_csv(out / 'donor_values.csv', index=False)

    val = pd.DataFrame([dict(measure=m, rna=r, expected=e, **partial(d, m, r)) for m, r, e in [
        ('stroma_frac', 'score_Fibroblast___collagen', '+'), ('stroma_large_frac', 'score_Fibroblast___collagen', '+'),
        ('rp_cellularity', 'score_Red_pulp_macrophage', '+'), ('rp_cellularity', 'score_Neutrophil', '+'),
        ('rp_cellularity', 'log2CPM_PTPRC', '+'), ('rp_cellularity', 'score_Haemoglobin', '-'),
        ('rp_eosin_share', 'score_Haemoglobin', '+'), ('wp_frac', 'score_B_cell', '+')]])
    fdg = pd.DataFrame([dict(measure=m, gene=g, **partial(d, m, g)) for m in ('stroma_frac', 'rp_cellularity', 'rp_eosin_share', 'wp_frac')
                        for g in ('log2CPM_SLC2A1', 'log2CPM_SLC2A3', 'log2CPM_HK1', 'log2CPM_HK2', 'log2CPM_HK3')])
    wp = table(d, [('WP fraction (logit)', 'L_wp_frac', ''), ('WP logit SD 2 mm (+ mean)', 'logit_sd_2mm', 'mean_2mm'),
                   ('WP logit SD 1 mm (+ mean)', 'logit_sd_1mm', 'mean_1mm'), ('WP pseudo-PET kurtosis', 'pet_kurt', '')])
    h1 = table(d, [('Stroma fraction (logit)', 'L_stroma_frac', ''), ('Large stroma (>=0.05 mm2) fraction (logit)', 'L_stroma_large_frac', ''),
                   ('Small stroma fraction (logit)', 'L_stroma_small_frac', ''),
                   ('Stroma logit SD 1 mm (+ mean)', 'stroma_logit_sd_1mm', 'L_stroma_mean_1mm'),
                   ('Stroma logit SD 2 mm (+ mean)', 'stroma_logit_sd_2mm', 'L_stroma_mean_2mm'),
                   ('Pseudo-PET stroma CV', 'pet_stroma_cv', ''), ('Pseudo-PET stroma skewness', 'pet_stroma_skew', ''),
                   ('Pseudo-PET stroma kurtosis', 'pet_stroma_kurt', '')])
    h2 = table(d, [('RP cellularity (normalised H)', 'rp_cellularity', ''), ('RP eosin share', 'rp_eosin_share', ''),
                   ('SD RP cellularity 1 mm (+ mean)', 'rp_cell_sd_1mm', 'rp_cellularity'),
                   ('SD RP cellularity 2 mm (+ mean)', 'rp_cell_sd_2mm', 'rp_cellularity'),
                   ('SD RP eosin share 1 mm (+ mean)', 'rp_eos_sd_1mm', 'rp_eosin_share'),
                   ('SD RP eosin share 2 mm (+ mean)', 'rp_eos_sd_2mm', 'rp_eosin_share'),
                   ('Pseudo-PET RP cellularity CV', 'pet_rpcell_cv', ''), ('Pseudo-PET RP cellularity skewness', 'pet_rpcell_skew', ''),
                   ('Pseudo-PET RP cellularity kurtosis', 'pet_rpcell_kurt', '')])
    comp = table(d, [('Composite pseudo-PET CV (PET/MRI: +)', 'pet_comp_cv', ''),
                     ('Composite pseudo-PET skewness (PET/MRI: -)', 'pet_comp_skew', ''),
                     ('Composite pseudo-PET kurtosis (PET/MRI: -)', 'pet_comp_kurt', ''),
                     ('Lumen fraction (logit)', 'L_lumen_frac', '')])
    bins = d.assign(b=d.age_bin.replace({'70-79': '60-69'})).groupby('b').agg(
        n=('donor', 'size'), stroma_median=('stroma_frac', 'median'), stroma_large_median=('stroma_large_frac', 'median'),
        rp_cell_mean=('rp_cellularity', 'mean'), rp_eos_mean=('rp_eosin_share', 'mean'), rp_cell_sd2_mean=('rp_cell_sd_2mm', 'mean'),
        comp_kurt_mean=('pet_comp_kurt', 'mean'), comp_cv_mean=('pet_comp_cv', 'mean'))
    for n, t in (('validation', val), ('fdg_genes', fdg), ('white_pulp_qc', wp), ('H1_stroma', h1), ('H2_red_pulp', h2),
                 ('composite', comp)):
        t.to_csv(out / f'{n}.csv', index=False)
    bins.to_csv(out / 'by_age_bin.csv')
    f = lambda t: '```\n' + t.round(4).to_string(index=False) + '\n```'
    with pd.option_context('display.width', 220, 'display.max_columns', 30):
        txt = [f'# 脾 H&E：间质（推测 1）与红髓异质性（推测 2）（{mode}）', '',
               f'质控：排除自溶分级 ≥ 2 的切片 {len(excl)} 张（共 {n_all}），保留 {len(d)}；年龄段 ' +
               ', '.join(f'{b} {k}' for b, k in d.age_bin.value_counts().sort_index().items()), '',
               '## 1. 验证（偏相关校正年龄、性别；先看这里）', f(val), '',
               '## 2. 各成分与 FDG 摄取基因', f(fdg), '',
               '## 3. 白髓（第 2 步结果，同一质控）', f(wp), '',
               '## 4. 推测 1：间质', f(h1), '',
               '## 5. 推测 2：红髓', f(h2), '',
               '## 6. 合成伪 PET（WP 1.25、RP 按细胞密度、间质和腔隙 0.3）', f(comp), '',
               '## 7. 按年龄段', '```\n' + bins.round(4).to_string() + '\n```']
    (out / 'summary.md').write_text('\n'.join(txt))
    print('\n'.join(txt))


if __name__ == '__main__':
    main()
