#!/usr/bin/env python3
"""Skeletal muscle deconvolution, step 1: BayesPrism reference from Lai et al. 2024 (OMIX004308-03) + GTEx bulk.

Counts: the h5ad X is log1p(count / nCount_RNA * 1e4) (checked: expm1(X) * nCount / 1e4 sums exactly to nCount_RNA), so the
authors' counts (ambient-corrected, partly non-integer) are recovered as expm1(X) * nCount_RNA / 1e4. No other download needed.
Reference: snRNA nuclei only (myonuclei exist only in snRNA); Erythrocyte (219 nuclei, no nucleus biologically) excluded;
14 cell types = published annotation (the clusters of Fig. 4 muscle panel a); at most CAP nuclei per type, balanced over donors.
Validation pools: for 5 held-out donors (young and old), up to POOL_CAP nuclei per type per donor (also from snRNA).
Genes: intersection of Lai and GTEx symbols (BayesPrism cleanup / protein-coding filters are applied in R).
Outputs (results/04_reference/): ref_{i,j,x}.bin (0-based cell, gene, value; int32/int32/float32), ref_dims.txt, ref_genes.txt,
         ref_cells.csv, bulk_counts.tsv.gz (genes x 803 donors), donors.csv
"""
from pathlib import Path
import gzip
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

BASE = Path('/mnt/HDD_1/HDD2_users/hanfei/基因关联')
H5 = BASE / 'Data/Lai2024_muscle/OMIX004308-03_All_CellType_scsn_RNA.h5ad'
GCT = BASE / 'Data/GTEx_v8_counts/gene_reads_2017-06-05_v8_muscle_skeletal.gct.gz'
META = Path('/mnt/HDD_1/HDD2_users/hanfei/GTEx_v8/results/GTEx_glucose_expression_preprocessed/skeletal_muscle/sample_metadata.csv')
OUT = BASE / 'muscle/results/04_reference'
CAP, POOL_CAP, SEED = 3000, 1500, 20261119
HELD_OUT = ['YM1', 'YM3', 'P5', 'OM9', 'OM5']        # 15, 34, 45, 80, 82 y; most nuclei among young / old donors
CHUNK = 20000


def balanced(idx_by_donor, cap, rng):
    """Sample up to cap cells spread as evenly as possible over donors."""
    donors = {d: rng.permutation(v) for d, v in idx_by_donor.items()}
    take = {d: 0 for d in donors}
    left = cap
    while left > 0:
        open_d = [d for d in donors if take[d] < len(donors[d])]
        if not open_d: break
        q = max(1, left // len(open_d))
        for d in open_d:
            k = min(q, len(donors[d]) - take[d], left)
            take[d] += k; left -= k
            if left == 0: break
    return np.concatenate([donors[d][:take[d]] for d in donors]) if donors else np.array([], int)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    f = h5py.File(H5, 'r'); obs = f['obs']
    col = lambda k: obs[k]['categories'][:].astype(str)[obs[k]['codes'][:]] if isinstance(obs[k], h5py.Group) else obs[k][:]
    o = pd.DataFrame({k: col(k) for k in ['Annotation', 'tech', 'sample', 'age', 'Sex', 'Country', 'nCount_RNA']})
    o['cell'] = obs['_index'][:].astype(str)
    sn = o[(o.tech == 'snRNA') & (o.Annotation != 'Erythrocyte')]
    ref_idx, pool_idx = [], []
    for ct, g in sn.groupby('Annotation'):
        ref_idx.append(balanced({d: gg.index.values for d, gg in g.groupby('sample')}, CAP, rng))
        for d in HELD_OUT:
            v = g.index.values[g['sample'].values == d]
            pool_idx.append(rng.permutation(v)[:POOL_CAP])
    ref_idx = np.concatenate(ref_idx); pool_idx = np.concatenate(pool_idx)
    keep = np.union1d(ref_idx, pool_idx)
    cells = o.loc[keep].copy()
    cells['in_reference'] = np.isin(keep, ref_idx); cells['in_pool'] = np.isin(keep, pool_idx)

    # genes shared with GTEx
    lai_genes = f['var/_index'][:].astype(str)
    with gzip.open(GCT, 'rt') as fh:
        fh.readline(); fh.readline()
        cnt = pd.read_csv(fh, sep='\t', index_col=0)
    meta = pd.read_csv(META)
    sym = cnt.pop('Description'); cnt = cnt.drop(columns='Name')[meta.sample_id].groupby(sym.values).sum()
    genes = np.array(sorted(set(lai_genes) & set(cnt.index)))
    gcol = pd.Series(np.arange(len(lai_genes)), index=lai_genes)
    gcol = gcol[~gcol.index.duplicated()].loc[genes].values
    newcol = np.full(len(lai_genes), -1); newcol[gcol] = np.arange(len(genes))

    # read X in row chunks, keep selected rows, back-transform to counts
    X = f['X']; ip = X['indptr']; n = len(o)
    rows_out = {r: k for k, r in enumerate(keep)}
    I, J, V = [], [], []
    for s in range(0, n, CHUNK):
        e = min(n, s + CHUNK)
        want = keep[(keep >= s) & (keep < e)]
        if len(want) == 0: continue
        p = ip[s:e + 1]
        m = sp.csr_matrix((X['data'][p[0]:p[-1]], X['indices'][p[0]:p[-1]], p - p[0]), shape=(e - s, len(lai_genes)))[want - s].tocoo()
        jj = newcol[m.col]; ok = jj >= 0
        val = np.expm1(m.data[ok].astype(np.float64)) * o.nCount_RNA.values[want[m.row[ok]]] / 1e4
        I.append(np.array([rows_out[r] for r in want])[m.row[ok]]); J.append(jj[ok]); V.append(val)
        print(f'rows {s}-{e}: kept {len(want)}', flush=True)
    I, J, V = (np.concatenate(a) for a in (I, J, V))
    I.astype(np.int32).tofile(OUT / 'ref_i.bin'); J.astype(np.int32).tofile(OUT / 'ref_j.bin'); V.astype(np.float32).tofile(OUT / 'ref_x.bin')
    (OUT / 'ref_dims.txt').write_text(f'{len(keep)} {len(genes)} {len(V)}\n')
    (OUT / 'ref_genes.txt').write_text('\n'.join(genes) + '\n')
    cells = cells.rename(columns={'Annotation': 'cell_type', 'sample': 'donor'}).assign(cell_state=lambda d: d.cell_type)
    cells[['cell', 'donor', 'age', 'Sex', 'Country', 'cell_type', 'cell_state', 'nCount_RNA', 'in_reference', 'in_pool']].to_csv(OUT / 'ref_cells.csv', index=False)
    # check: recovered counts sum to nCount on the shared genes at most
    tot = np.bincount(I, weights=V, minlength=len(keep))
    print('recovered / nCount (shared genes): median', np.median(tot / o.nCount_RNA.values[keep]).round(3))
    # bulk: one column per donor
    bulk = cnt.loc[genes]; bulk.columns = meta.set_index('sample_id').loc[bulk.columns, 'donor_id'].values
    bulk.to_csv(OUT / 'bulk_counts.tsv.gz', sep='\t', compression='gzip')
    meta.assign(male=(meta.sex == 1).astype(int)).rename(columns={'donor_id': 'donor'})[['donor', 'sample_id', 'age_bin', 'age', 'male']].to_csv(OUT / 'donors.csv', index=False)
    summ = cells.groupby('cell_type').agg(reference=('in_reference', 'sum'), pool=('in_pool', 'sum'),
                                          donors_ref=('donor', lambda s: s[cells.loc[s.index, 'in_reference']].nunique()))
    summ.to_csv(OUT / 'ref_cell_summary.csv'); print(summ); print('genes', len(genes), '| nonzeros', len(V), '| bulk', bulk.shape)


if __name__ == '__main__':
    main()
