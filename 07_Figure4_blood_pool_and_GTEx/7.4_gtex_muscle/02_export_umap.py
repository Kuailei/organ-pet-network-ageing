#!/usr/bin/env python3
"""Export the published UMAP (obsm X_umap, Harmony-integrated sc + snRNA) and cell annotation from Lai et al. 2024
(OMIX004308-03). No re-analysis: coordinates and labels are the authors'. Output: muscle/results/02_umap/umap_coords.csv"""
from pathlib import Path
import h5py, numpy as np, pandas as pd
BASE = Path('/mnt/HDD_1/HDD2_users/hanfei/基因关联')
f = h5py.File(BASE / 'Data/Lai2024_muscle/OMIX004308-03_All_CellType_scsn_RNA.h5ad', 'r')
obs = f['obs']
def col(k):
    g = obs[k]
    return g['categories'][:].astype(str)[g['codes'][:]] if isinstance(g, h5py.Group) else g[:]
u = f['obsm/X_umap'][:]
d = pd.DataFrame({'cell': obs['_index'][:].astype(str), 'UMAP1': u[:, 0], 'UMAP2': u[:, 1],
                  'cell_type': col('Annotation'), 'tech': col('tech'), 'sample': col('sample'), 'age': col('age'), 'country': col('Country')})
d.to_csv(BASE / 'muscle/results/02_umap/umap_coords.csv', index=False)
print(d.shape); print(d.groupby('cell_type')[['UMAP1', 'UMAP2']].median().round(1))
