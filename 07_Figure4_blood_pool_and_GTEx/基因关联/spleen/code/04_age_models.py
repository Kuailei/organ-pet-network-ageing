#!/usr/bin/env python3
"""Step 4: validation against bulk RNA, then age models (as Figure 4: y ~ age_decade + male; age = bin midpoint).

Usage: python -I 04_age_models.py [pilot|all]
Endpoints fixed before the full run:
  Primary 1  white pulp fraction (logit)
  Primary 2  within-slide heterogeneity at PET scale: logit SD of WP fraction over 2 mm windows,
             model adds logit(mean WP of those windows) so a lower mean does not count as more heterogeneity
  Secondary  (BH): follicle density (log), median follicle area (log), follicle area CV, logit SD at 0.5 / 1 / 4 mm
             (+ mean), share of 1 mm windows with WP < 5%, variance-scale slope, Moran's I (1 mm),
             pseudo-PET SD / skewness / excess kurtosis, low-hematoxylin pale area fraction (logit)
  Between-donor spread: Brown-Forsythe test of logit WP fraction across age bins (70-79 pooled into 60-69)
Validation (must hold before any age result is used): WP fraction vs RNA B-cell, T-cell and white pulp scores
  (Spearman, and partial r adjusted for age and sex); expected positive. Red pulp macrophage score expected negative.
Descriptive only (no technical-covariate models, Figure 4 decision 2026-11-18): congestion words in the GTEx
  pathology note of the spleen RNA sample, and its association with WP fraction.
Outputs: spleen/results/04_models/
"""
import sys
sys.path.insert(0, '/mnt/HDD_1/HDD2_users/hanfei/基因关联/spleen/code')
import re

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

import common as C

EPS = 0.01


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def congestion(note):
    n = str(note).lower()
    if not re.search(r'congest', n):
        return 'none noted'
    if re.search(r'(marked|severe|moderate|extensive|prominent|heav)\w*\s+(\w+\s+)?congest', n):
        return 'moderate/marked'
    return 'mild/unspecified'


def load(mode):
    meta = pd.read_csv(C.META)
    m = pd.read_csv(C.SEGMENT / f'slide_metrics_{mode}.csv')
    if 'error' in m:
        bad = m[m.error.notna()]
        if len(bad):
            print('slides with errors excluded:', bad.donor.tolist())
        m = m[m.error.isna()].drop(columns='error')
    rna = pd.read_csv(C.RES / '03_rna' / 'donor_rna_scores.csv')
    sa = pd.read_csv(C.SAMPLE_ATTR, sep='\t', usecols=['SAMPID', 'SMPTHNTS'], low_memory=False)
    d = (meta.rename(columns={'donor_id': 'donor'})
         .merge(m, on='donor', how='inner').merge(rna, on='donor', how='left')
         .merge(sa.rename(columns={'SAMPID': 'sample_id'}), on='sample_id', how='left'))
    d['male'] = (d.sex == 1).astype(int)
    d['age_decade'] = d.age / 10
    d['age_bin_pooled'] = d.age_bin.replace({'70-79': '60-69'})
    d['congestion'] = d.SMPTHNTS.map(congestion)
    d['y_wp'] = logit(d.wp_frac)
    d['y_wp_raw'] = logit(d.wp_frac_rawfeat)
    d['y_fib'] = logit(d.fibrous_frac)
    for s in ('0.5', '1', '2', '4'):
        if f'mean_{s}mm' in d:
            d[f'lmean_{s}mm'] = logit(d[f'mean_{s}mm'])
    d['log_foll_density'] = np.log(d.follicle_density_mm2.clip(lower=1e-3))
    d['log_foll_area'] = np.log(d.follicle_area_median_mm2)
    return d


def fit(d, y, extra=''):
    x = d[[c for c in [y, 'age_decade', 'male'] + ([extra] if extra else [])]].dropna()
    if len(x) < 10:
        return dict(n=len(x))
    m = smf.ols(f'{y} ~ age_decade + male' + (f' + {extra}' if extra else ''), data=x).fit()
    lo, hi = m.conf_int().loc['age_decade']
    rho, pr = stats.spearmanr(x.age_decade, x[y])
    return dict(beta_per10y=m.params['age_decade'], ci_low=lo, ci_high=hi, p=m.pvalues['age_decade'],
                sd_y=x[y].std(), std_beta=m.params['age_decade'] / x[y].std(), spearman_age=rho, n=len(x))


def partial_r(d, y, x):
    z = d[[y, x, 'age_decade', 'male']].dropna().rename(columns={x: 'xv'})
    m = smf.ols(f'{y} ~ xv + age_decade + male', data=z).fit()
    t = m.tvalues['xv']
    return np.sign(t) * np.sqrt(t ** 2 / (t ** 2 + m.df_resid)), m.pvalues['xv'], len(z)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'pilot'
    out = C.RES / '04_models' / mode
    out.mkdir(parents=True, exist_ok=True)
    d = load(mode)
    d.drop(columns=['SMPTHNTS']).to_csv(out / 'donor_values.csv', index=False)

    # validation
    val = []
    rna_cols = [c for c in d.columns if c.startswith('score_') or c.startswith('log2CPM_')]
    for c in rna_cols:
        z = d[['y_wp', c]].dropna()
        rho, p = stats.spearmanr(z.y_wp, z[c])
        pr, pp, n = partial_r(d, 'y_wp', c)
        val.append(dict(rna=c, spearman_rho=rho, p_spearman=p, partial_r_age_sex=pr, p_partial=pp, n=n))
    val = pd.DataFrame(val)
    sens = dict(spearman_wp_norm_vs_raw=stats.spearmanr(d.wp_frac, d.wp_frac_rawfeat)[0])

    # age models
    prim = pd.DataFrame([dict(endpoint='WP fraction (logit)', **fit(d, 'y_wp')),
                         dict(endpoint='logit SD of WP, 2 mm windows (+ mean)', **fit(d, 'logit_sd_2mm', 'lmean_2mm'))])
    sec_spec = [('Follicle density (log /mm2)', 'log_foll_density', ''), ('Median follicle area (log mm2)', 'log_foll_area', ''),
                ('Follicle area CV', 'follicle_area_cv', ''),
                ('logit SD, 0.5 mm (+ mean)', 'logit_sd_0.5mm', 'lmean_0.5mm'), ('logit SD, 1 mm (+ mean)', 'logit_sd_1mm', 'lmean_1mm'),
                ('logit SD, 4 mm (+ mean)', 'logit_sd_4mm', 'lmean_4mm'), ('Share of 1 mm windows WP < 5%', 'low_share_1mm', ''),
                ('Variance-scale slope', 'var_scale_slope', ''), ("Moran's I, 1 mm", 'morans_i_1mm', ''),
                ('Pseudo-PET SD', 'pet_sd', ''), ('Pseudo-PET skewness', 'pet_skew', ''), ('Pseudo-PET excess kurtosis', 'pet_kurt', ''),
                ('Low-hematoxylin pale area fraction (logit; NOT fibrosis, see README)', 'y_fib', ''),
                ('Sensitivity: WP fraction, raw features (logit)', 'y_wp_raw', '')]
    d = d.rename(columns=lambda c: c.replace('.', 'p'))
    sec = pd.DataFrame([dict(endpoint=n, **fit(d, y.replace('.', 'p'), x.replace('.', 'p'))) for n, y, x in sec_spec])
    ok = sec.p.notna() & ~sec.endpoint.str.startswith('Sensitivity')
    sec['q_BH'] = np.nan
    sec.loc[ok, 'q_BH'] = multipletests(sec.loc[ok, 'p'], method='fdr_bh')[1]
    groups = [g.y_wp.values for _, g in d.groupby('age_bin_pooled')]
    bf = stats.levene(*groups, center='median')
    bins = d.groupby('age_bin_pooled').agg(n=('donor', 'size'), wp_median=('wp_frac', 'median'), wp_mean=('wp_frac', 'mean'),
                                           logit_wp_sd=('y_wp', 'std'), logit_sd_2mm_mean=('logit_sd_2mm', 'mean'),
                                           foll_density_median=('follicle_density_mm2', 'median'),
                                           pet_kurt_mean=('pet_kurt', 'mean'), tissue_mm2_median=('tissue_mm2', 'median'))
    cong = d.groupby('congestion').agg(n=('donor', 'size'), wp_median=('wp_frac', 'median'), age_mean=('age', 'mean'))
    prim.to_csv(out / 'primary.csv', index=False); sec.to_csv(out / 'secondary.csv', index=False)
    val.to_csv(out / 'validation_rna.csv', index=False); bins.to_csv(out / 'by_age_bin.csv'); cong.to_csv(out / 'congestion.csv')
    with pd.option_context('display.width', 220, 'display.max_columns', 30):
        txt = [f'# 脾 H&E：白髓定量与年龄（{mode}）', '',
               f'供体 {len(d)}；年龄段 ' + ', '.join(f'{b} {n}' for b, n in d.age_bin.value_counts().sort_index().items()), '',
               '## 1. 验证：白髓比例（logit）与同一供体脾 bulk RNA（先看这里，不成立则年龄结果不用）',
               '```\n' + val.round(4).to_string(index=False) + '\n```',
               f'WP 比例：标准化特征 vs 原始特征 Spearman = {sens["spearman_wp_norm_vs_raw"]:.3f}', '',
               '## 2. 主要终点（每 10 年，校正性别）', '```\n' + prim.round(4).to_string(index=False) + '\n```', '',
               '## 3. 次要终点（BH，不含敏感性行）', '```\n' + sec.round(4).to_string(index=False) + '\n```', '',
               f'## 4. 供体间差异：Brown-Forsythe（logit WP，按年龄段）W = {bf.statistic:.3f}, P = {bf.pvalue:.3g}', '',
               '## 5. 按年龄段', '```\n' + bins.round(4).to_string() + '\n```', '',
               '## 6. 病理备注中的淤血（仅描述，RNA 样本的备注）', '```\n' + cong.round(3).to_string() + '\n```']
    (out / 'summary.md').write_text('\n'.join(txt))
    print('\n'.join(txt))


if __name__ == '__main__':
    main()
