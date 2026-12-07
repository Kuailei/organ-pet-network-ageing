#!/usr/bin/env python3
"""Step 3: spleen bulk RNA marker scores for the same 241 donors (validation of the H&E segmentation; no deconvolution).

Normalisation as muscle/code/01_fibre_type_markers.py: log2(CPM + 1) on nuclear genes (MT- excluded), score = mean of
per-gene z-scores. Missing genes are recorded, never substituted. The slide and the RNA aliquot are different pieces of
the same donor's spleen (matched by donor).
Outputs: spleen/results/03_rna/{donor_rna_scores.csv, missing_genes.csv}
"""
import sys
sys.path.insert(0, '/mnt/HDD_1/HDD2_users/hanfei/基因关联/spleen/code')
import gzip

import numpy as np
import pandas as pd

import common as C

OUT = C.RES / '03_rna'
SETS = {
    'B cell':             ['MS4A1', 'CD19', 'CD79A', 'CD79B', 'CD22', 'FCER2', 'CR2'],
    'T cell':             ['CD3D', 'CD3E', 'CD3G', 'CD2', 'CD5', 'LCK'],
    'FDC / CXCL13':       ['CXCL13', 'FDCSP'],
    'Germinal centre':    ['AICDA', 'RGS13', 'MEF2B'],
    'Plasma cell':        ['JCHAIN', 'MZB1', 'TNFRSF17'],
    'Red pulp macrophage': ['CD163', 'SPIC', 'VCAM1', 'HMOX1', 'SLC40A1', 'CD5L'],
    'Neutrophil':         ['S100A8', 'S100A9', 'FCGR3B', 'CSF3R'],
    'Haemoglobin':        ['HBB', 'HBA1', 'HBA2'],
    'Fibroblast / collagen': ['COL1A1', 'COL1A2', 'COL3A1', 'DCN'],
}
SINGLE = ['SLC2A1', 'SLC2A3', 'HK1', 'HK2', 'HK3', 'PTPRC']      # FDG transport / phosphorylation + pan-leukocyte


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(C.META)
    with gzip.open(C.GCT, 'rt') as f:
        f.readline(); f.readline()
        cnt = pd.read_csv(f, sep='\t', index_col=0)
    sym = cnt.pop('Description'); cnt = cnt.drop(columns='Name')
    cnt = cnt[meta.sample_id].groupby(sym.values).sum()
    nuc = cnt.loc[~cnt.index.str.startswith('MT-')]
    logcpm = np.log2(nuc / nuc.sum(0) * 1e6 + 1)
    z = logcpm.sub(logcpm.mean(1), axis=0).div(logcpm.std(1).replace(0, np.nan), axis=0)
    missing = {k: [g for g in v if g not in z.index] for k, v in list(SETS.items()) + [('single', SINGLE)]}
    sc = pd.DataFrame({f'score_{k}': z.loc[[g for g in v if g in z.index]].mean(0) for k, v in SETS.items()})
    sc['score_White pulp (B+T)'] = (sc['score_B cell'] + sc['score_T cell']) / 2
    for g in SINGLE:
        if g in logcpm.index:
            sc[f'log2CPM_{g}'] = logcpm.loc[g]
    sc.index = meta.set_index('sample_id').loc[sc.index, 'donor_id']
    sc.index.name = 'donor'
    sc.to_csv(OUT / 'donor_rna_scores.csv')
    pd.Series({k: ';'.join(v) for k, v in missing.items()}).to_csv(OUT / 'missing_genes.csv', header=['missing'])
    print(sc.shape, {k: v for k, v in missing.items() if v})


if __name__ == '__main__':
    main()
