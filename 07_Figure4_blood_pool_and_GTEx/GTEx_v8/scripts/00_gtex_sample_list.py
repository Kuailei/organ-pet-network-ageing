#!/usr/bin/env python3
"""GTEx v8 sample lists for skeletal muscle and spleen (Fig. 4g-j; Supplementary Fig. 4).

Rule: every sample of the tissue (SMTSD) that is a column of the public GTEx v8 gene TPM matrix
(GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz); in v8 this is one sample per donor.
Age bin and sex come from the public SubjectPhenotypes file; age = midpoint of the 10-year bin;
young_reference = age bin 20-29 or 30-39.

Writes <out>/<tissue>/sample_metadata.csv with columns
sample_id, donor_id, source_sample_ids, tissue, age_bin, age, sex, young_reference
(the file read by muscle/code/04_prepare_reference.py and spleen/code/common.py).
This reconstructs results/GTEx_glucose_expression_preprocessed/<tissue>/sample_metadata.csv, which was written
by an earlier pipeline; with --check the result is compared with that file.

Usage: python 00_gtex_sample_list.py --gtex <GTEx_v8 dir> --out <dir> [--check <existing results dir>]
"""
import argparse, gzip
from pathlib import Path

import pandas as pd

TISSUES = {'skeletal_muscle': 'Muscle - Skeletal', 'spleen': 'Spleen'}
MID = {'20-29': 24.5, '30-39': 34.5, '40-49': 44.5, '50-59': 54.5, '60-69': 64.5, '70-79': 74.5}


def tpm_samples(path):
    with gzip.open(path, 'rt') as f:
        for i, line in enumerate(f):
            if i == 2:
                return line.rstrip('\n').split('\t')[2:]


def build(gtex):
    cols = tpm_samples(gtex / 'raw/expression/GTEx_v8_gene_TPM.gct.gz')
    sa = pd.read_csv(gtex / 'raw/metadata/GTEx_v8_SampleAttributes.txt', sep='\t', usecols=['SAMPID', 'SMTSD'],
                     low_memory=False)
    sp = pd.read_csv(gtex / 'raw/metadata/GTEx_v8_SubjectPhenotypes.txt', sep='\t')
    order = {s: i for i, s in enumerate(cols)}
    out = {}
    for key, tissue in TISSUES.items():
        s = sa[(sa.SMTSD == tissue) & sa.SAMPID.isin(order)].copy()
        s['donor_id'] = s.SAMPID.str.split('-').str[:2].str.join('-')
        assert s.donor_id.is_unique, f'{tissue}: more than one sample per donor'
        s = s.merge(sp, left_on='donor_id', right_on='SUBJID', how='left', validate='1:1')
        s = s.sort_values('SAMPID', key=lambda c: c.map(order))
        out[key] = pd.DataFrame(dict(sample_id=s.SAMPID, donor_id=s.donor_id, source_sample_ids=s.SAMPID,
                                     tissue=tissue, age_bin=s.AGE, age=s.AGE.map(MID), sex=s.SEX,
                                     young_reference=s.AGE.isin(['20-29', '30-39']))).reset_index(drop=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gtex', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--check', type=Path)
    a = ap.parse_args()
    for key, df in build(a.gtex).items():
        (a.out / key).mkdir(parents=True, exist_ok=True)
        df.to_csv(a.out / key / 'sample_metadata.csv', index=False)
        msg = f'{key}: {len(df)} samples'
        if a.check:
            old = pd.read_csv(a.check / key / 'sample_metadata.csv')
            new = pd.read_csv(a.out / key / 'sample_metadata.csv')
            same_rows = old.sort_values('sample_id').reset_index(drop=True).equals(
                new.sort_values('sample_id').reset_index(drop=True))
            same_file = (a.check / key / 'sample_metadata.csv').read_bytes() == (a.out / key / 'sample_metadata.csv').read_bytes()
            msg += f'; identical rows: {same_rows}; identical file: {same_file}'
        print(msg)


if __name__ == '__main__':
    main()
