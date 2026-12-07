#!/usr/bin/env python3
"""Skeletal muscle (GTEx v8, 803 donors): do inflammation and fibrosis/ECM programmes rise with age?
Gene sets: MSigDB Hallmark v2026.1 (GTEx_v8/gene_sets/raw/h.all.v2026.1.Hs.symbols.gmt)
  inflammation - INFLAMMATORY_RESPONSE, TNFA_SIGNALING_VIA_NFKB, IL6_JAK_STAT3_SIGNALING, INTERFERON_GAMMA_RESPONSE
  fibrosis/ECM - EPITHELIAL_MESENCHYMAL_TRANSITION (ECM programme), TGF_BETA_SIGNALING, plus core interstitial collagens
                 (COL1A1, COL1A2, COL3A1, COL5A1, COL5A2, COL6A1, COL6A2, COL6A3)
Score  : genes with GTEx median CPM >= 1; log2(CPM + 1) (library = nuclear genes), z per gene, mean, standardised (SD = 1).
Models : score ~ age_decade + male (SD per 10 y); second model adds the stromal index (mean of the 10 bulk-measurable
         non-myofibre atlas scores from 10_marker_scores) = effect beyond the general stromal expansion. BH per model.
Notes  : GTEx pathology notes (SMPTHNTS) of the same samples: mention of fibrosis/scar and of inflammation, logistic
         regression on age_decade + male.
Caveat : TNFA/NFKB and IL6/STAT3 sets contain immediate-early/stress genes that respond to death and ischaemia; technical
         covariates are not modelled (project rule), so these two sets are read with caution.
Output : results/12_inflam_fibrosis/{age_effects.csv, notes.csv, donor_scores.csv, summary.md}
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

ROOT = Path('/mnt/HDD_1/HDD2_users/hanfei/基因关联/muscle/results')
OUT = ROOT / '12_inflam_fibrosis'
GMT = Path('/mnt/HDD_1/HDD2_users/hanfei/GTEx_v8/gene_sets/raw/h.all.v2026.1.Hs.symbols.gmt')
ATTR = Path('/mnt/HDD_1/HDD2_users/hanfei/GTEx_v8/raw/metadata/GTEx_v8_SampleAttributes.txt')
SETS = [('Inflammation', 'Inflammatory response', 'HALLMARK_INFLAMMATORY_RESPONSE'),
        ('Inflammation', 'TNFα–NF-κB', 'HALLMARK_TNFA_SIGNALING_VIA_NFKB'),
        ('Inflammation', 'IL6–JAK–STAT3', 'HALLMARK_IL6_JAK_STAT3_SIGNALING'),
        ('Inflammation', 'Interferon-γ response', 'HALLMARK_INTERFERON_GAMMA_RESPONSE'),
        ('Fibrosis/ECM', 'ECM (EMT hallmark)', 'HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION'),
        ('Fibrosis/ECM', 'TGF-β signalling', 'HALLMARK_TGF_BETA_SIGNALING'),
        ('Fibrosis/ECM', 'Interstitial collagens', None)]
COLLAGENS = ['COL1A1', 'COL1A2', 'COL3A1', 'COL5A1', 'COL5A2', 'COL6A1', 'COL6A2', 'COL6A3']
STROMA = ['MuSC', 'FAP', 'Tenocyte', 'Endo', 'Pericyte', 'SMC', 'Myeloid cell', 'Lymphocyte', 'Schwann cell', 'Adipocyte']
NOTES = [('Fibrosis / scar', r'fibros|fibrotic|scar'), ('Inflammation', r'inflam|myositis|lymphocytic|(?<!fatty )infiltrat')]


def gmt():
    return {l.split('\t')[0]: l.rstrip('\n').split('\t')[2:] for l in GMT.read_text().splitlines()}


def fit(d, y, extra=''):
    f = smf.ols(f'y ~ age_decade + male{extra}', data=d.assign(y=d[y])).fit()
    lo, hi = f.conf_int().loc['age_decade']
    return f.params['age_decade'], lo, hi, f.pvalues['age_decade']


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hs = gmt()
    d = pd.read_csv(ROOT / '10_scores/donor_scores.csv', index_col=0)
    bulk = pd.read_csv(ROOT / '04_reference/bulk_counts.tsv.gz', sep='\t', index_col=0)[d.index]
    cpm = bulk / bulk.loc[~bulk.index.str.startswith('MT-')].sum() * 1e6
    expressed = cpm.index[cpm.median(1) >= 1]
    lg = np.log2(cpm.loc[expressed] + 1); z = lg.sub(lg.mean(1), axis=0).div(lg.std(1), axis=0)
    si = d[STROMA].mean(1); d['stroma_index'] = (si - si.mean()) / si.std()
    rows = []
    for grp, lab, key in SETS:
        genes = [g for g in (COLLAGENS if key is None else hs[key]) if g in expressed]
        s = z.loc[genes].mean(); d[lab] = (s - s.mean()) / s.std()
        b0, l0, h0, p0 = fit(d, lab); b1, l1, h1, p1 = fit(d, lab, ' + stroma_index')
        rows.append(dict(group=grp, endpoint=lab, gene_set=key or 'curated', n_genes=len(genes),
                         beta_sd_per10y=b0, ci_low=l0, ci_high=h0, p=p0,
                         beyond_stroma_beta=b1, beyond_ci_low=l1, beyond_ci_high=h1, beyond_p=p1,
                         r_with_stroma_index=np.corrcoef(d[lab], d.stroma_index)[0, 1]))
    r = pd.DataFrame(rows)
    r['q_BH'] = multipletests(r.p, method='fdr_bh')[1]; r['beyond_q_BH'] = multipletests(r.beyond_p, method='fdr_bh')[1]
    r.to_csv(OUT / 'age_effects.csv', index=False)

    sa = pd.read_csv(ATTR, sep='\t', usecols=['SAMPID', 'SMPTHNTS'], dtype=str).set_index('SAMPID')
    note = d.sample_id.map(sa.SMPTHNTS).fillna('').str.lower()
    nrows = []
    for lab, pat in NOTES:
        d[f'note_{lab}'] = note.str.contains(pat).astype(int)
        f = smf.logit('y ~ age_decade + male', data=d.assign(y=d[f'note_{lab}'])).fit(disp=0)
        lo, hi = np.exp(f.conf_int().loc['age_decade'])
        nrows.append(dict(note=lab, pattern=pat, n_mention=int(d[f'note_{lab}'].sum()), OR_per10y=np.exp(f.params['age_decade']),
                          ci_low=lo, ci_high=hi, p=f.pvalues['age_decade'],
                          **{f'pct_{b}': 100 * v for b, v in d.groupby('age_bin')[f'note_{lab}'].mean().items()}))
        ex = note[d[f'note_{lab}'] == 1].head(6).str[:120].tolist()
        print(f'{lab}: examples', *ex, sep='\n  ')
    nt = pd.DataFrame(nrows); nt.to_csv(OUT / 'notes.csv', index=False)
    d.to_csv(OUT / 'donor_scores.csv')
    md = ['# 骨骼肌：炎症与纤维化 / ECM 评分随年龄的变化（GTEx v8，803 名供体）', '',
          '## Hallmark 评分（SD / 10 年，校正性别；beyond_stroma = 再校正基质指数）',
          '```\n' + r.round(4).to_string(index=False) + '\n```', '', '## 病理备注提及（logistic，OR / 10 年）',
          '```\n' + nt.round(3).to_string(index=False) + '\n```', '',
          '注：TNFα–NF-κB 和 IL6–JAK–STAT3 含即刻早期 / 应激基因，受死亡方式和缺血时间影响；本项目不校正技术协变量，这两项需谨慎解读。']
    (OUT / 'summary.md').write_text('\n'.join(md)); print('\n'.join(md))


if __name__ == '__main__':
    main()
