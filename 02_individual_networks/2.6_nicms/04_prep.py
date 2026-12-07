"""NICMS reference, step 4: QC of the NICMS networks and edge tables for the same-scanner comparison.
- HFrEF: the 122 networks of amendment2_reseg/subjects_all (amendment 2 primary set), age/sex as in amendment 2.
- NICMS: nicms/subjects. QC = the locked HFrEF rules (QC1 every node >= 20 voxels; QC2 liver SUVmean outside healthy P0.5-P99.5
  -> MIP review; QC3 m_i < half healthy P1) plus the amendment-2 dose check (activity in the common anatomical window as a
  fraction of the decayed dose; robust z < -4 -> image-derived dose correction, as for AZ002/AZ007).
- W = exp(-D) on the 78 primary edges (13 nodes); scale-normalised W' = exp(-(m_ref/m_i) D) with m_ref = NICMS median m_i
  (same-scanner frame) and, for the decomposition against the healthy norm, with the locked healthy m_ref.
Outputs: nicms/results/{nicms,hf}_W[scaled].csv, nicms_W_healthyframe_scaled.csv, nicms_qc.csv, prep.json."""
import json, numpy as np, pandas as pd, nibabel as nib
from nibabel.processing import resample_from_to
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
OUT = Path('/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf'); NI = OUT / 'nicms'; RS = NI / 'results'; A2 = OUT / 'amendment2_reseg'
NAMES = ['brain', 'spleen', 'kidney', 'liver', 'stomach', 'pancreas', 'adrenal_glands', 'lung', 'thyroid_gland',
         'intestine', 'heart', 'subcutaneous_fat', 'torso_fat', 'skeletal_muscle', 'vertebrae']
N13 = [n for n in NAMES if n not in ('brain', 'heart')]
I13 = [NAMES.index(n) for n in N13]
IU = np.triu_indices(13, 1); EDGE = [f'{N13[i]}__{N13[j]}' for i, j in zip(*IU)]
assert EDGE == list(pd.read_csv(OUT / 'results/A78_axis.csv').edge_id)
REF = json.load(open(A2 / 'results/intermediate/partB_reference.json'))


def wmedian(x, w):
    o = np.argsort(x, kind='mergesort'); x, w = x[o], w[o]; cw = np.cumsum(w) / w.sum()
    return float(x[np.searchsorted(cw, 0.5)])


def load(d):
    z = np.load(d / 'connectome.npz'); assert list(z['roi_names']) == NAMES
    D = z['D'][np.ix_(I13, I13)][IU]
    c = np.load(d / 'compressed_K4000.npz')
    m = wmedian(np.concatenate([c[n + '__x'] for n in N13 if n + '__x' in c.files]), np.concatenate([c[n + '__w'] for n in N13 if n + '__w' in c.files]))
    q = pd.read_csv(d / 'qc.csv').set_index('roi')
    return D, m, q


def window_fraction(r):
    im = nib.load(NI / 'nifti' / r['id'] / 'PET_WB.nii.gz'); p = im.get_fdata(dtype=np.float32); pa = im.affine
    s = nib.load(NI / 'seg' / r['id'] / 'organ/CT_WB_seg_seg.nii.gz')
    seg = np.asanyarray(resample_from_to(nib.Nifti1Image(np.asanyarray(s.dataobj).astype(np.uint8), s.affine), im, order=0).dataobj)
    zk = pa[2, 2] * np.arange(p.shape[2]) + pa[2, 3]
    cnt = np.isin(seg, range(10, 15)).sum(axis=(0, 1)); o = np.argsort(zk); cz, zz = cnt[o], zk[o]
    k = int(np.argmax(cz)); thr = 0.01 * cz[k]
    while k + 1 < len(cz) and cz[k + 1] >= thr: k += 1
    apex = zz[k]; win = (zk >= apex - 380) & (zk <= apex + 40)
    act = np.nansum(p[:, :, win]) * abs(np.linalg.det(pa[:3, :3])) / 1000
    dose = r['dose_Bq'] * np.exp(-np.log(2) / 6586.2 * r['uptake_min'] * 60)
    return act / dose


if __name__ == '__main__':
    conv = pd.read_csv(RS / 'conversion.csv')
    st = pd.read_csv(RS / 'build_status.csv'); assert st.status.isin(['ok', 'cached']).all(), st[~st.status.isin(['ok', 'cached'])]
    rows, Dn = [], {}
    for r in conv.itertuples():
        D, m, q = load(NI / 'subjects' / r.id); Dn[r.id] = D
        rows.append(dict(id=r.id, age=r.age, male=int(r.sex == 'M'), m=m, uptake_min=r.uptake_min, weight_kg=r.weight_kg,
                         n_min=int(q.loc[N13, 'n_raw'].min()),
                         **{f'SUVmean_{n}': q.loc[n, 'SUVmean'] for n in N13}, **{f'vol_{n}': q.loc[n, 'volume_ml'] for n in N13}))
    Q = pd.DataFrame(rows)
    with ProcessPoolExecutor(16) as ex:
        Q['window_fraction'] = list(ex.map(window_fraction, conv.to_dict('records')))
    med = Q.window_fraction.median(); mad = 1.4826 * (Q.window_fraction - med).abs().median()
    Q['dose_robust_z'] = (Q.window_fraction - med) / mad
    Q['qc1_small_or_missing'] = Q.n_min < 20
    Q['qc2_liver_outside_P0.5_P99.5'] = (Q.SUVmean_liver < REF['healthy_liver_P0_5']) | (Q.SUVmean_liver > REF['healthy_liver_P99_5'])
    Q['qc3_m_below_half_P1'] = Q.m < 0.5 * REF['healthy_m_P1']
    Q['dose_outlier'] = Q.dose_robust_z < -4
    Q.to_csv(RS / 'nicms_qc.csv', index=False)
    flag = Q[Q[['qc1_small_or_missing', 'qc2_liver_outside_P0.5_P99.5', 'qc3_m_below_half_P1', 'dose_outlier']].any(axis=1)]
    print('NICMS QC flags:'); print(flag[['id', 'n_min', 'SUVmean_liver', 'm', 'window_fraction', 'dose_robust_z', 'uptake_min']].round(3).to_string(index=False))
    excl = json.load(open(RS / 'nicms_exclusions.json')) if (RS / 'nicms_exclusions.json').exists() else {}
    keep = Q[~Q.id.isin(excl)].reset_index(drop=True)
    # HFrEF (amendment 2 primary set, n = 122)
    demo = pd.read_csv(A2 / 'results/intermediate/az_demographics.csv')
    feats = pd.read_csv(A2 / 'results/features_locked.csv'); ids = feats.loc[~feats.qc_exclude & feats.s.notna(), 'AZ_ID']
    H = []
    Dh = {}
    for az in ids:
        D, m, q = load(A2 / 'subjects_all' / az); Dh[az] = D; H.append(dict(id=az, m=m, **{f'SUVmean_{n}': q.loc[n, 'SUVmean'] for n in N13}))
    H = pd.DataFrame(H).merge(demo.rename(columns={'AZ_ID': 'id', 'gender': 'male'}), on='id')
    m_ref = float(keep.m.median())
    for X, Dd, tag in [(keep, Dn, 'nicms'), (H, Dh, 'hf')]:
        Dm = np.array([Dd[i] for i in X.id]); base = X[['id', 'age', 'male', 'm']].reset_index(drop=True)
        pd.concat([base, pd.DataFrame(np.exp(-Dm), columns=EDGE)], axis=1).to_csv(RS / f'{tag}_W.csv', index=False)
        pd.concat([base, pd.DataFrame(np.exp(-(m_ref / X.m.values)[:, None] * Dm), columns=EDGE)], axis=1).to_csv(RS / f'{tag}_Wscaled.csv', index=False)
        if tag == 'nicms':   # healthy frame (locked healthy m_ref) for the decomposition against the healthy norm
            pd.concat([base, pd.DataFrame(np.exp(-(REF['m_ref'] / X.m.values)[:, None] * Dm), columns=EDGE)], axis=1).to_csv(RS / 'nicms_W_healthyframe_scaled.csv', index=False)
    suv = pd.DataFrame({'NICMS_median': keep[[f'SUVmean_{n}' for n in N13]].median().values, 'HFrEF_median': H[[f'SUVmean_{n}' for n in N13]].median().values}, index=N13)
    suv['ratio'] = suv.HFrEF_median / suv.NICMS_median; suv.to_csv(RS / 'organ_suv_hf_vs_nicms.csv')
    info = dict(n_nicms=len(Q), n_nicms_kept=len(keep), excluded=excl, n_hf=len(H), m_ref_nicms=m_ref, nicms_age_min=float(keep.age.min()), nicms_age_max=float(keep.age.max()),
                hf_age_above_nicms_max=int((H.age > keep.age.max()).sum()), hf_age_below_nicms_min=int((H.age < keep.age.min()).sum()),
                nicms_male=int(keep.male.sum()), hf_male=int(H.male.sum()), dose_fraction_median=med)
    json.dump(info, open(RS / 'prep.json', 'w'), indent=1); print(json.dumps(info, indent=1)); print(suv.round(2).to_string())
