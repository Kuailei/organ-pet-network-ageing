#!/usr/bin/env python3
"""Skeletal muscle: GTEx v8 cell-type scores from the atlas markers (09), FDG-uptake genes, pathologist fat % and
stromal read share; age models for Figure 4c.
Score  : log2(CPM + 1) of each marker (library = nuclear genes, MT- excluded), z across the 803 donors, mean over the
         type's markers, then standardised (SD = 1) so the age effect is in SD per 10 y.
Genes  : SLC2A1 (GLUT1), SLC2A4 (GLUT4), HK1, HK2: log2(CPM + 1) standardised (SD = 1); beta in log2 CPM also reported.
Fat %  : GTEx pathology note (SMPTHNTS) of the same muscle sample; largest percentage in notes that mention fat/adipose/
         lipo; 'trace/minimal/scant/rare/small' without a number = 1 %; notes mentioning fat without any amount = missing.
         Endpoint z(log(1 + fat %)).
Stromal read share: sum of reads on the markers of the 10 non-myofibre types measurable in bulk (MuSC, FAP, Tenocyte,
         Endo, Pericyte, SMC, Myeloid, Lymphocyte, Schwann, Adipocyte; 71 genes) / nuclear reads. Same for the myofibre
         markers (Type I + II). Model log(share) ~ age_decade + male; exp(beta) - 1 = relative change per 10 y.
         A read-share proxy, not a cell or volume fraction.
Model  : endpoint ~ age_decade + male (age = GTEx bin midpoint; 70-79 kept), OLS; BH over the 19 rows of Figure 4c
         (14 scores, fat %, 4 genes).
External check: Spearman of each score with pathologist fat % (only real tissue measurement available).
Output : results/10_scores/{donor_scores.csv, age_effects.csv, read_share.csv, fat_check.csv, summary.md}
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path('/mnt/HDD_1/HDD2_users/hanfei/基因关联/muscle/results')
OUT = ROOT / '10_scores'
ATTR = Path('/mnt/HDD_1/HDD2_users/hanfei/GTEx_v8/raw/metadata/GTEx_v8_SampleAttributes.txt')
FAT = 'Pathology fat %'
GENES = {'SLC2A1': 'GLUT1 (SLC2A1)', 'SLC2A4': 'GLUT4 (SLC2A4)', 'HK1': 'HK1', 'HK2': 'HK2'}
MYO = ['Type I', 'Type II']
NOT_STROMA = MYO + ['Specialized MF', 'Mast cell']          # Specialized MF / Mast: not measurable in bulk


def fat_pct(s):
    s = str(s).lower()
    if not re.search(r'fat|adipo|lipo', s): return np.nan
    v = [float(m.group(2) or m.group(1)) for m in re.finditer(r'(\d+)\s*(?:-|to)?\s*(\d+)?\s*%', s)]
    if v: return max(v)
    return 1.0 if re.search(r'trace|minimal|scant|rare|small', s) else np.nan


def zs(x): return (x - x.mean()) / x.std()


def ols(d, y):
    g = d.dropna(subset=[y])
    fit = smf.ols('y ~ age_decade + male', data=g.assign(y=g[y])).fit()
    lo, hi = fit.conf_int().loc['age_decade']
    return dict(beta=fit.params['age_decade'], ci_low=lo, ci_high=hi, p=fit.pvalues['age_decade'], beta_male=fit.params['male'], n=len(g))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mk = pd.read_csv(ROOT / '09_markers/markers.csv')
    d = pd.read_csv(ROOT / '04_reference/donors.csv').set_index('donor')
    d['age_decade'] = d.age / 10
    bulk = pd.read_csv(ROOT / '04_reference/bulk_counts.tsv.gz', sep='\t', index_col=0)[d.index]
    lib = bulk.loc[~bulk.index.str.startswith('MT-')].sum()
    cpm = bulk / lib * 1e6
    lg = np.log2(cpm.loc[list(dict.fromkeys(list(mk.gene) + list(GENES)))] + 1)
    z = lg.sub(lg.mean(1), axis=0).div(lg.std(1), axis=0)
    types = list(dict.fromkeys(mk.cell_type))
    for t in types: d[t] = zs(z.loc[mk.query('cell_type == @t').gene].mean())
    for g in GENES: d[f'log2CPM_{g}'] = lg.loc[g]; d[GENES[g]] = zs(lg.loc[g])
    sa = pd.read_csv(ATTR, sep='\t', usecols=['SAMPID', 'SMPTHNTS'], dtype=str).set_index('SAMPID')
    d['fat_pct'] = d.sample_id.map(sa.SMPTHNTS).map(fat_pct); d[FAT] = zs(np.log1p(d.fat_pct))
    stroma_genes = mk[~mk.cell_type.isin(NOT_STROMA)].gene.unique(); myo_genes = mk[mk.cell_type.isin(MYO)].gene.unique()
    d['stroma_read_share_pct'] = cpm.loc[stroma_genes].sum() / 1e4; d['myofibre_read_share_pct'] = cpm.loc[myo_genes].sum() / 1e4
    d.to_csv(OUT / 'donor_scores.csv')

    # Figure 4c rows
    low = mk.groupby('cell_type').low_purity.first()
    rows = []
    for t in types + [FAT] + list(GENES.values()):
        kind = 'cell type' if t in types else ('histology' if t == FAT else 'gene')
        o = ols(d, t); o = {('beta_sd_per10y' if k == 'beta' else k): v for k, v in o.items()}
        sym = next((g for g, lab in GENES.items() if lab == t), None)
        rows.append(dict(endpoint=t, kind=kind, **o, n_genes=int((mk.cell_type == t).sum()) if kind == 'cell type' else np.nan,
                         low_purity=bool(low.get(t, False)), beta_log2cpm_per10y=ols(d, f'log2CPM_{sym}')['beta'] if sym else np.nan))
    r = pd.DataFrame(rows); r['q_BH'] = multipletests(r.p, method='fdr_bh')[1]
    r.to_csv(OUT / 'age_effects.csv', index=False)

    # stromal / myofibre read share
    rs = []
    for c, ng in (('stroma_read_share_pct', len(stroma_genes)), ('myofibre_read_share_pct', len(myo_genes))):
        o = ols(d.assign(lny=np.log(d[c])), 'lny')
        rs.append(dict(endpoint=c, n_genes=ng, mean_pct=d[c].mean(), rel_change_per10y_pct=(np.exp(o['beta']) - 1) * 100,
                       ci_low_pct=(np.exp(o['ci_low']) - 1) * 100, ci_high_pct=(np.exp(o['ci_high']) - 1) * 100, p=o['p'], n=o['n'],
                       **{f'mean_{b}': v for b, v in d.groupby('age_bin')[c].mean().items()}))
    rs = pd.DataFrame(rs); rs.to_csv(OUT / 'read_share.csv', index=False)

    g = d.dropna(subset=['fat_pct'])
    fc = pd.DataFrame([dict(score=t, rho_fat=stats.spearmanr(g[t], g.fat_pct)[0], p=stats.spearmanr(g[t], g.fat_pct)[1], n=len(g)) for t in types])
    fc.to_csv(OUT / 'fat_check.csv', index=False)
    bins = d.groupby('age_bin').fat_pct.agg(['count', 'median', 'mean'])
    md = ['# 骨骼肌：图谱标志基因评分、FDG 摄取基因、病理脂肪 %、基质读数占比（GTEx v8，803 名供体）', '',
          '## 年龄效应（SD / 10 年，校正性别；基因另列 log2 CPM / 10 年）', '```\n' + r.round(4).to_string(index=False) + '\n```', '',
          '## 基质 / 肌纤维标志基因读数占比（相对变化 % / 10 年；读数占比代理指标，不是细胞或体积比例）',
          '```\n' + rs.round(4).T.to_string(header=False) + '\n```', '',
          '## 外部检验：评分与病理脂肪 % 的 Spearman 相关', '```\n' + fc.round(3).to_string(index=False) + '\n```', '',
          '## 病理脂肪 % 按年龄段', '```\n' + bins.round(1).to_string() + '\n```']
    (OUT / 'summary.md').write_text('\n'.join(md)); print('\n'.join(md))


if __name__ == '__main__':
    main()
