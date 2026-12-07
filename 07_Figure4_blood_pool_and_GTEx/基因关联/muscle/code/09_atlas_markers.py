#!/usr/bin/env python3
"""Skeletal muscle: data-driven marker genes for the 14 Lai et al. 2024 cell types, chosen for use in bulk RNA.
Replaces the BayesPrism deconvolution for Figure 4 (user decision 2026-11-19: deconvolution failed the pathology fat check).

Input : results/04_reference/ref_{i,j,x}.bin, ref_genes.txt, ref_cells.csv  (61,916 snRNA nuclei, counts back-transformed
        from the published log1p matrix: expm1(X) * nCount_RNA / 1e4; genes already restricted to GTEx symbols)
        results/02_umap/umap_coords.csv (atlas nucleus composition, snRNA only)
        results/04_reference/bulk_counts.tsv.gz (GTEx v8 skeletal muscle, 803 donors; for the bulk detectability filter)
Method: for gene g and type t, m[g,t] = mean count per nucleus; a[t] = share of type t among snRNA nuclei in the atlas.
        bulk purity[g,t] = a[t] m[g,t] / sum_k a[k] m[g,k]  = expected share of the bulk reads of g that come from type t.
        Keep: purity >= 0.5, detected in >= 20 % of type-t nuclei, mean CPM in target >= 2x the next type's,
        GTEx median CPM >= 1. Excluded: MT-, ribosomal, MALAT1/NEAT1, sex-chromosome-specific genes.
        For Type I / II the fold filter ignores Specialized MF (mixed NMJ/MTJ myonuclei of both fibre types).
        Rank by purity, then target mean; up to 10 genes per type. Types with < 3 genes passing take the 3 purest
        genes that are detectable in bulk; low_purity = no gene passed or median purity < 0.5 (not measurable in bulk).
Output: results/09_markers/markers.csv (all selected genes with statistics), marker_dot.csv (dot plot data)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path('/mnt/HDD_1/HDD2_users/hanfei/基因关联/muscle/results')
REF, OUT = ROOT / '04_reference', ROOT / '09_markers'
TYPES = ['Type I', 'Type II', 'Specialized MF', 'MuSC', 'FAP', 'Tenocyte', 'Endo', 'Pericyte', 'SMC', 'Myeloid cell',
         'Lymphocyte', 'Mast cell', 'Schwann cell', 'Adipocyte']
SEX = {'XIST', 'TSIX', 'RPS4Y1', 'DDX3Y', 'UTY', 'KDM5D', 'EIF1AY', 'USP9Y', 'ZFY', 'NLGN4Y', 'TXLNGY', 'PRKY', 'TTTY14', 'TTTY15'}
NMAX, PURITY, PCT, FOLD, BULK_CPM = 10, 0.5, 0.2, 2.0, 1.0


def load_ref():
    n, g, nnz = map(int, (REF / 'ref_dims.txt').read_text().split())
    i = np.fromfile(REF / 'ref_i.bin', np.int32); j = np.fromfile(REF / 'ref_j.bin', np.int32); x = np.fromfile(REF / 'ref_x.bin', np.float32)
    X = sp.csr_matrix((x, (i, j)), shape=(n, g)); assert X.nnz == nnz
    genes = (REF / 'ref_genes.txt').read_text().split()
    cells = pd.read_csv(REF / 'ref_cells.csv')
    return X, np.array(genes), cells


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X, genes, cells = load_ref()
    keep = ~(pd.Series(genes).str.match(r'^(MT-|MTRNR|RPL|RPS|MRPL|MRPS)') | pd.Series(genes).isin(SEX | {'MALAT1', 'NEAT1'})).values
    lib = np.asarray(X[:, keep].sum(1)).ravel()
    cpm = sp.diags(1e6 / lib) @ X
    m, cp, pct = {}, {}, {}
    for t in TYPES:
        idx = np.where(cells.cell_type.values == t)[0]
        m[t] = np.asarray(X[idx].mean(0)).ravel()
        cp[t] = np.asarray(cpm[idx].mean(0)).ravel()
        pct[t] = np.asarray((X[idx] > 0).mean(0)).ravel()
    m, cp, pct = (pd.DataFrame(v, index=genes)[TYPES] for v in (m, cp, pct))
    u = pd.read_csv(ROOT / '02_umap/umap_coords.csv', usecols=['cell_type', 'tech'])
    a = u.query('tech == "snRNA"').cell_type.value_counts().reindex(TYPES); a = a / a.sum()
    contrib = m * a.values
    purity = contrib.div(contrib.sum(1).replace(0, np.nan), axis=0)

    bulk = pd.read_csv(REF / 'bulk_counts.tsv.gz', sep='\t', index_col=0)
    blib = bulk.loc[~bulk.index.str.startswith('MT-')].sum()
    bulk_med = (bulk / blib * 1e6).median(1).reindex(genes)

    rows = []
    for t in TYPES:
        # Type I / II: Specialized MF (NMJ/MTJ myonuclei of both fibre types) is not a comparator for the fold filter
        other = cp.drop(columns=[t] + (['Specialized MF'] if t in ('Type I', 'Type II') else [])).max(1)
        st = pd.DataFrame({'gene': genes, 'cell_type': t, 'purity': purity[t].values, 'pct_in': pct[t].values,
                           'pct_out_max': pct.drop(columns=t).max(1).values, 'cpm_in': cp[t].values,
                           'fold_vs_next': (cp[t] / other.replace(0, np.nan)).values, 'bulk_median_cpm': bulk_med.values,
                           'atlas_share': a[t]})[keep]
        ok = st.query('purity >= @PURITY and pct_in >= @PCT and fold_vs_next >= @FOLD and bulk_median_cpm >= @BULK_CPM')
        sel = ok.sort_values(['purity', 'cpm_in'], ascending=False).head(NMAX)
        if len(sel) < 3:
            sel = st.query('bulk_median_cpm >= @BULK_CPM and pct_in >= 0.05').sort_values('purity', ascending=False).head(3)
        sel = sel.assign(low_purity=bool(len(ok) == 0 or sel.purity.median() < PURITY))
        sel['rank'] = np.arange(1, len(sel) + 1); rows.append(sel)
        print(f'{t:15s} share {a[t]:.3f} | pass {len(ok):3d} | {"LOW " if sel.low_purity.iloc[0] else ""}'
              + ', '.join(f'{g}({p:.2f})' for g, p in zip(sel.gene, sel.purity)))
    mk = pd.concat(rows); mk.to_csv(OUT / 'markers.csv', index=False)

    top = mk[mk['rank'] <= 3]
    dot = []
    for g, src in zip(top.gene, top.cell_type):
        z = np.log1p(cp.loc[g]); z = (z - z.mean()) / (z.std() or 1)
        for t in TYPES: dot.append(dict(gene=g, marker_of=src, cell_type=t, pct=pct.loc[g, t], scaled=z[t]))
    pd.DataFrame(dot).to_csv(OUT / 'marker_dot.csv', index=False)
    print('saved', OUT)


if __name__ == '__main__':
    main()
