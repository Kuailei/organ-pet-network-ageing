"""Amendment 2: copy of code/run_partB_blind.py on n = 122 networks where the 11 geometry-corrected patients use the new
TotalSegmentator segmentations (amendment2_reseg/subjects_all = symlinks). Outputs to amendment2_reseg/results. Same healthy
reference, axis, QC rules, norm, bootstrap and QAP. Original doc follows.
Part B blind phase (§3.2-§3.5, locked Addendum 1). Reads ONLY age and gender of the clinical table (via the private
matching file produced in step 0 with usecols = name, 检查日期, age, gender). No outcome column is read here.

Stages:  prep   -> QC table, m_i, W and scale-normalised W' for healthy PET/CT (220) and Anzhen; inputs for the R norm fit
         scores -> z, s_i, r_i, cos theta, ||z|| (78-edge primary, 91-edge brain-free secondary, scale-normalised),
                   organ contributions; writes results/features_locked.csv + .sha256 + blinding log
         cross  -> D_HF, c, cosine, ||R|| (patient bootstrap 2,000; QAP 4,999 over 13 organ labels), organ contributions and
                   enrichment, compass rows (all on 78 edges)
"""
import sys, json, hashlib, time
from pathlib import Path
import numpy as np, pandas as pd

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
R5 = AGE / 'sensitivity_extreme_scans/runs/33be5720fd2d/03_R5/E7'
CT = AGE / 'age2_pet_connectomes/PETCT_external_validation'
OUT = AGE / 'figure5_bmi_hf'; RES = OUT / 'amendment2_reseg/results'; INT = RES / 'intermediate'; AZS = OUT / 'amendment2_reseg/subjects_all'
NAMES = ['brain', 'spleen', 'kidney', 'liver', 'stomach', 'pancreas', 'adrenal_glands', 'lung', 'thyroid_gland',
         'intestine', 'heart', 'subcutaneous_fat', 'torso_fat', 'skeletal_muscle', 'vertebrae']
NODES13 = [n for n in NAMES if n not in ('brain', 'heart')]
IU = np.triu_indices(15, 1)
EDGE = [f'{NAMES[i]}__{NAMES[j]}' for i, j in zip(*IU)]
SEED = 20261122
LOG = OUT / 'amendment2_reseg/logs/partB_amend2.log'


def log(msg):
    with open(LOG, 'a') as f:
        f.write(f"{time.strftime('%F %T')}  {msg}\n")
    print(msg, flush=True)


def wmedian(x, w):
    o = np.argsort(x, kind='mergesort'); x, w = x[o], w[o]
    cw = np.cumsum(w) / w.sum()
    return float(x[np.searchsorted(cw, 0.5)])   # R1 rule: first index with normalised cumulative weight >= q


def m_union(npz, keys):
    z = np.load(npz)
    xs = [z[n + keys[0]] for n in NODES13 if n + keys[0] in z.files]
    ws = [z[n + keys[1]] for n in NODES13 if n + keys[1] in z.files]
    return wmedian(np.concatenate(xs), np.concatenate(ws)) if xs else np.nan


def axes():
    ax = pd.read_csv(R5 / '02_age_axis/frozen_age_axis.csv')
    assert list(ax.edge_id) == EDGE
    heart = ((ax.organ_1 == 'heart') | (ax.organ_2 == 'heart')).values
    brain = ((ax.organ_1 == 'brain') | (ax.organ_2 == 'brain')).values
    sets = {'78': ~heart & ~brain, '91nb': ~brain}
    out = {}
    for k, m in sets.items():
        a = ax.a.values[m]; out[k] = dict(mask=m, A=a / np.linalg.norm(a), edges=[e for e, t in zip(EDGE, m) if t])
    return ax, out


def prep():
    log('prep: start (clinical columns used: age, gender only)')
    demo = pd.read_csv(OUT / 'private/name_to_id.csv')[['AZ_ID', 'age', 'gender']]
    demo.to_csv(INT / 'az_demographics.csv', index=False)
    st = pd.read_csv(OUT / 'anzhen/qc/build_status.csv')
    rows, Wp, Dp = [], {}, {}
    for az in demo.AZ_ID:
        d = AZS / az
        r = dict(AZ_ID=az, built=(d / 'connectome.npz').exists())
        if r['built']:
            q = pd.read_csv(d / 'qc.csv').set_index('roi')
            for n in NODES13 + ['heart']:
                r[f'n_{n}'] = int(q.loc[n, 'n_raw']); r[f'vol_{n}'] = float(q.loc[n, 'volume_ml'])
                r[f'SUVmean_{n}'] = float(q.loc[n, 'SUVmean']) if 'SUVmean' in q and pd.notna(q.loc[n].get('SUVmean')) else np.nan
            z = np.load(d / 'connectome.npz'); Dp[az] = z['D'][IU]
            r['m_i'] = m_union(d / 'compressed_K4000.npz', ('__x', '__w'))
        rows.append(r)
    P = demo.merge(pd.DataFrame(rows), on='AZ_ID')
    # healthy reference
    sc = pd.read_csv(R5 / '01_inputs/subjects_PETCT.csv', dtype={'PID': str})
    Wc = pd.read_csv(R5 / '01_inputs/W_PETCT.csv', dtype={'PID': str}); assert list(Wc.PID) == list(sc.PID)
    Dh, mh, Hq = [], [], []
    for pid in sc.PID:
        z = np.load(CT / 'subjects' / pid / 'connectome.npz'); Dh.append(z['D'][IU])
        mh.append(m_union(CT / 'subjects' / pid / 'compressed_K4000.npz', ('__x', '__w')))
        q = pd.read_csv(CT / 'subjects' / pid / 'qc.csv').set_index('roi'); Hq.append(q.SUVmean.to_dict())
    Dh = np.array(Dh); mh = np.array(mh)
    assert np.allclose(np.exp(-Dh), Wc[EDGE].values, atol=1e-10), 'healthy W != exp(-D)'
    m_ref = float(np.median(mh))
    Hq = pd.DataFrame(Hq)
    # QC rules (decided before outcomes)
    liv_lo, liv_hi = Hq.liver.quantile([.005, .995])
    m_p1 = float(np.quantile(mh, .01))
    P['qc1_small_or_missing'] = [any((not r.built) or (r[f'n_{n}'] < 20) for n in NODES13) if r.built else True for _, r in P.iterrows()]
    P['qc2_liver_outside_P0.5_P99.5'] = (P.SUVmean_liver < liv_lo) | (P.SUVmean_liver > liv_hi)
    P['qc3_m_below_half_P1'] = P.m_i < 0.5 * m_p1
    P['age_clamped'] = (P.age < sc.age.min()) | (P.age > sc.age.max())
    P.to_csv(INT / 'partB_qc_table.csv', index=False)
    ref = dict(m_ref=m_ref, healthy_liver_P0_5=liv_lo, healthy_liver_P99_5=liv_hi, healthy_m_P1=m_p1,
               healthy_age_min=int(sc.age.min()), healthy_age_max=int(sc.age.max()))
    json.dump(ref, open(INT / 'partB_reference.json', 'w'), indent=1)
    # inputs for R norm fit: raw and scale-normalised W (W' = exp(-q D), q = m_ref / m)
    H = pd.DataFrame(dict(id=[f'CT{k + 1:03d}' for k in range(len(sc))], age=sc.age, male=sc.male, m=mh))
    Hw = pd.DataFrame(np.exp(-Dh), columns=EDGE); Hs = pd.DataFrame(np.exp(-(m_ref / mh)[:, None] * Dh), columns=EDGE)
    pd.concat([H, Hw], axis=1).to_csv(INT / 'partB_healthy_W.csv', index=False)
    pd.concat([H, Hs], axis=1).to_csv(INT / 'partB_healthy_Wscaled.csv', index=False)
    B = P[P.built].reset_index(drop=True)
    Dz = np.array([Dp[a] for a in B.AZ_ID])
    Pa = pd.DataFrame(dict(id=B.AZ_ID, age=B.age.clip(sc.age.min(), sc.age.max()), male=B.gender, m=B.m_i))
    pd.concat([Pa, pd.DataFrame(np.exp(-Dz), columns=EDGE)], axis=1).to_csv(INT / 'partB_patients_W.csv', index=False)
    pd.concat([Pa, pd.DataFrame(np.exp(-(m_ref / B.m_i.values)[:, None] * Dz), columns=EDGE)], axis=1).to_csv(INT / 'partB_patients_Wscaled.csv', index=False)
    print(json.dumps(ref, indent=1))
    print(P[['qc1_small_or_missing', 'qc2_liver_outside_P0.5_P99.5', 'qc3_m_below_half_P1', 'age_clamped']].sum())
    log(f'prep: done; built {int(P.built.sum())}; QC1 {int(P.qc1_small_or_missing.sum())}, QC2-candidates {int(P["qc2_liver_outside_P0.5_P99.5"].sum())}, QC3 {int(P.qc3_m_below_half_P1.sum())}')


def scores(excluded):
    ax, S = axes()
    sig = pd.Series(ax.sigma.values, index=EDGE)
    feats = None
    for ver in ['raw', 'scaled']:
        Wp = pd.read_csv(INT / f'partB_patients_W{"" if ver == "raw" else "scaled"}.csv')
        F = pd.read_csv(INT / f'partB_norm_pred_{ver}.csv'); assert list(F.id) == list(Wp.id)
        Z = (Wp[EDGE].values - F[EDGE].values) / sig[EDGE].values
        out = pd.DataFrame(dict(AZ_ID=Wp.id))
        for k, s in S.items():
            z = Z[:, s['mask']]; A = s['A']
            si = z @ A; r = np.linalg.norm(z - si[:, None] * A[None, :], axis=1); nz = np.linalg.norm(z, axis=1)
            tag = ('' if k == '78' else '_91nb') + ('' if ver == 'raw' else '_scaled')
            out[f's{tag}'] = si; out[f'r{tag}'] = r; out[f'cos{tag}'] = si / nz; out[f'normz{tag}'] = nz
            if k == '78' and ver == 'raw':
                ii = [NAMES.index(e.split('__')[0]) for e in s['edges']]; jj = [NAMES.index(e.split('__')[1]) for e in s['edges']]
                for n in NODES13:
                    j = NAMES.index(n)
                    msk = np.array([(a == j) or (b == j) for a, b in zip(ii, jj)])
                    out[f'C_{n}'] = 0.5 * (z[:, msk] @ A[msk])
                np.save(INT / 'partB_Z78_raw.npy', z)
            if k == '78' and ver == 'scaled':
                np.save(INT / 'partB_Z78_scaled.npy', z)
        feats = out if feats is None else feats.merge(out, on='AZ_ID')
    qc = pd.read_csv(INT / 'partB_qc_table.csv')
    feats = qc[['AZ_ID', 'age', 'gender', 'age_clamped', 'qc1_small_or_missing', 'qc2_liver_outside_P0.5_P99.5', 'qc3_m_below_half_P1', 'm_i']].merge(feats, on='AZ_ID', how='left')
    feats['qc_exclude'] = feats.AZ_ID.isin(excluded)
    feats['qc_reason'] = feats.AZ_ID.map(excluded).fillna('')
    p = RES / 'features_locked.csv'
    feats.to_csv(p, index=False)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    (RES / 'features_locked.csv.sha256').write_text(f'{h}  features_locked.csv\n')
    log(f'features_locked.csv written; sha256 {h}; n = {len(feats)}, analysed = {int((~feats.qc_exclude).sum())}. (amendment 2; outcomes already unblinded in the locked analysis)')


def cross():
    ax, S = axes(); s = S['78']; A = s['A']
    feats = pd.read_csv(RES / 'features_locked.csv')
    keep = ~feats.qc_exclude & feats.s.notna()
    ids_all = pd.read_csv(INT / 'partB_patients_W.csv').id
    idx = np.where(ids_all.isin(feats.AZ_ID[keep]))[0]
    ii = np.array([NAMES.index(e.split('__')[0]) for e in s['edges']]); jj = np.array([NAMES.index(e.split('__')[1]) for e in s['edges']])
    nodes = sorted(set(ii) | set(jj))

    def organC(v):
        C = np.zeros(15)
        for e in range(len(v)):
            C[ii[e]] += 0.5 * A[e] * v[e]; C[jj[e]] += 0.5 * A[e] * v[e]
        return C[nodes]
    wj = organC(A)
    rng = np.random.default_rng(SEED)
    boot_idx = [rng.integers(0, len(idx), len(idx)) for _ in range(2000)]
    rows, enr, compr = [], [], []
    for ver in ['raw', 'scaled']:
        Z = np.load(INT / f'partB_Z78_{ver}.npy')[idx]
        D = Z.mean(0); c = float(A @ D); nd = float(np.linalg.norm(D)); cos = c / nd; R = float(np.linalg.norm(D - c * A))
        bc, bcos, bR, bC = [], [], [], []
        for b in boot_idx:
            Db = Z[b].mean(0); cb = A @ Db; bc.append(cb); bcos.append(cb / np.linalg.norm(Db)); bR.append(np.linalg.norm(Db - cb * A)); bC.append(organC(Db))
        # QAP: permute the 13 organ labels of D_HF
        M = np.full((15, 15), np.nan)
        for e in range(len(D)):
            M[ii[e], jj[e]] = M[jj[e], ii[e]] = D[e]
        prng = np.random.default_rng(SEED); null = []
        nodes_arr = np.array(nodes)
        for _ in range(4999):
            p = nodes_arr.copy(); prng.shuffle(p); mp = dict(zip(nodes_arr, p))
            Dperm = np.array([M[mp[a], mp[b]] for a, b in zip(ii, jj)])
            null.append(A @ Dperm / np.linalg.norm(Dperm))
        null = np.array(null)
        P_qap = (1 + np.sum(np.abs(null) >= abs(cos))) / (1 + len(null))
        rows.append(dict(version=ver, n=len(idx), n_edges=len(A), c=c, c_ci_low=np.percentile(bc, 2.5), c_ci_high=np.percentile(bc, 97.5),
                         cosine=cos, cosine_ci_low=np.percentile(bcos, 2.5), cosine_ci_high=np.percentile(bcos, 97.5),
                         norm_D=nd, norm_R=R, norm_R_ci_low=np.percentile(bR, 2.5), norm_R_ci_high=np.percentile(bR, 97.5),
                         P_QAP=P_qap, qap_null_mean=null.mean(), qap_null_q975=np.quantile(null, .975), n_perm=4999, B=2000, seed=SEED))
        C = organC(D); bC = np.array(bC); bc = np.array(bc)
        E = C / (c * wj); bE = bC / (bc[:, None] * wj[None, :])
        rank = (-C).argsort().argsort() + 1
        if ver == 'raw':
            for k, n in enumerate(nodes):
                enr.append(dict(cohort='HFrEF', organ=NAMES[n], w=wj[k], C=C[k], C_ci_low=np.percentile(bC[:, k], 2.5), C_ci_high=np.percentile(bC[:, k], 97.5),
                                c=c, expected=c * wj[k], E=E[k], E_ci_low=np.percentile(bE[:, k], 2.5), E_ci_high=np.percentile(bE[:, k], 97.5),
                                star=bool(np.percentile(bE[:, k], 2.5) > 1), rank_C=int(rank[k]), B=2000, ci_source='patient bootstrap (B=2000, seed 20261122); A78, 13 organs'))
        compr.append(dict(state='HFrEF' if ver == 'raw' else 'HFrEF_scaled', edge_set='78', n_edges=len(A), c=c, norm_D=nd, cosine=cos,
                          theta_deg=float(np.degrees(np.arccos(cos))), cosine_ci_low=np.percentile(bcos, 2.5), cosine_ci_high=np.percentile(bcos, 97.5),
                          c_ci_low=np.percentile(bc, 2.5), c_ci_high=np.percentile(bc, 97.5), norm_R=R, ci_source='patient bootstrap (B=2000)'))
        np.save(INT / f'partB_DHF_{ver}.npy', D)
    pd.DataFrame(rows).to_csv(RES / 'partB_cross_sectional.csv', index=False)
    pd.DataFrame(enr).to_csv(RES / 'partB_organ_contrib.csv', index=False)
    e0 = pd.read_csv(RES / 'organ_enrichment.csv'); e0 = e0[e0.cohort != 'HFrEF']
    pd.concat([e0, pd.DataFrame(enr)]).to_csv(RES / 'organ_enrichment.csv', index=False)
    cp = pd.read_csv(RES / 'compass_points.csv'); cp = cp[~cp.state.str.startswith('HFrEF')]
    pd.concat([cp, pd.DataFrame(compr)]).to_csv(RES / 'compass_points.csv', index=False)
    print(pd.DataFrame(rows).T.to_string()); print(pd.DataFrame(enr)[['organ', 'C', 'E', 'E_ci_low', 'star']].round(3).to_string())
    log('cross-sectional done (no outcome columns used)')


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'prep':
        prep()
    elif stage == 'scores':
        excl = json.load(open(INT / 'partB_qc_exclusions.json'))
        scores(excl)
    elif stage == 'cross':
        cross()
