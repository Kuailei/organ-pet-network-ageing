"""NICMS reference, step 6: HFrEF (n = 122) against the same-scanner NICMS reference, projected on the frozen ageing axis A78.
Norm: per edge OLS W_e ~ 1 + age + male in NICMS (n ~ 60: linear age), prediction for HFrEF with age clamped to the NICMS range.
Z = (W - pred) / sigma_e, sigma_e = frozen axis sigma (same units as the locked analysis; sensitivity: NICMS residual SD).
D = mean Z; c = A.D; cosine; organ contributions C_j = 1/2 sum_e A_e D_e.
Uncertainty: two-sample bootstrap (B = 2000; HFrEF and NICMS resampled, norm refitted each time), organ-label QAP (4,999).
Decomposition: c(HFrEF vs healthy) [amendment 2] ~ c(NICMS vs healthy) + c(HFrEF vs NICMS).
Per-patient scores (s, r, cos, ||z||, raw and scale-normalised) for the Cox step. Seed 20261122."""
import json, numpy as np, pandas as pd
from pathlib import Path
OUT = Path('/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf'); NI = OUT / 'nicms'; RS = NI / 'results'; A2 = OUT / 'amendment2_reseg'
R5 = Path('/mnt/HDD_1/HDD2_users/hanfei/age/sensitivity_extreme_scans/runs/33be5720fd2d/03_R5/E7')
SEED = 20261122; B = 2000
A78 = pd.read_csv(OUT / 'results/A78_axis.csv'); EDGE = list(A78.edge_id); A = A78.A.values
SIG = pd.read_csv(R5 / '02_age_axis/frozen_age_axis.csv').set_index('edge_id').sigma.loc[EDGE].values
N13 = ['spleen', 'kidney', 'liver', 'stomach', 'pancreas', 'adrenal_glands', 'lung', 'thyroid_gland', 'intestine',
       'subcutaneous_fat', 'torso_fat', 'skeletal_muscle', 'vertebrae']
ii = np.array([N13.index(e.split('__')[0]) for e in EDGE]); jj = np.array([N13.index(e.split('__')[1]) for e in EDGE])


def organC(v):
    C = np.zeros(13); np.add.at(C, ii, 0.5 * A * v); np.add.at(C, jj, 0.5 * A * v); return C


def fit_pred(N, P):
    X = np.column_stack([np.ones(len(N)), N.age.values, N.male.values])
    lo, hi = N.age.min(), N.age.max()
    Xp = np.column_stack([np.ones(len(P)), P.age.clip(lo, hi).values, P.male.values])
    beta = np.linalg.lstsq(X, N[EDGE].values, rcond=None)[0]
    res = N[EDGE].values - X @ beta
    return Xp @ beta, res.std(axis=0, ddof=3), beta


def qap(D, cos):
    M = np.full((13, 13), np.nan); M[ii, jj] = D; M[jj, ii] = D
    rng = np.random.default_rng(SEED); null = np.empty(4999); nodes = np.arange(13)
    for k in range(4999):
        p = nodes.copy(); rng.shuffle(p); Dp = M[p[ii], p[jj]]; null[k] = A @ Dp / np.linalg.norm(Dp)
    return (1 + np.sum(np.abs(null) >= abs(cos))) / 5000, float(np.quantile(null, .975))


def summary(Z):
    D = Z.mean(0); c = float(A @ D); nd = float(np.linalg.norm(D)); return D, c, c / nd, nd


rows, contrib, scores = [], [], None
for ver in ['raw', 'scaled']:
    sfx = '' if ver == 'raw' else 'scaled'
    N = pd.read_csv(RS / f'nicms_W{sfx}.csv'); P = pd.read_csv(RS / f'hf_W{sfx}.csv')
    for sig_label in ['frozen sigma', 'NICMS residual SD']:
        pred, sd, beta = fit_pred(N, P); sig = SIG if sig_label == 'frozen sigma' else sd
        Z = (P[EDGE].values - pred) / sig
        D, c, cos, nd = summary(Z)
        rng = np.random.default_rng(SEED); bc, bcos, bC = [], [], []
        for _ in range(B):
            Nb = N.iloc[rng.integers(0, len(N), len(N))]; Pb = P.iloc[rng.integers(0, len(P), len(P))]
            pb, sdb, _ = fit_pred(Nb, Pb); sgb = SIG if sig_label == 'frozen sigma' else sdb
            Db = ((Pb[EDGE].values - pb) / sgb).mean(0); cb = A @ Db
            bc.append(cb); bcos.append(cb / np.linalg.norm(Db)); bC.append(organC(Db))
        Pq, q975 = qap(D, cos); bC = np.array(bC)
        rows.append(dict(comparison='HFrEF vs NICMS', version=ver, sigma=sig_label, n_hf=len(P), n_ref=len(N), c=c,
                         c_ci_low=np.percentile(bc, 2.5), c_ci_high=np.percentile(bc, 97.5), cosine=cos,
                         cosine_ci_low=np.percentile(bcos, 2.5), cosine_ci_high=np.percentile(bcos, 97.5), cos2=cos ** 2, norm_D=nd,
                         P_QAP=Pq, qap_null_q975=q975, B=B))
        if sig_label == 'frozen sigma':
            C = organC(D)
            for k, n in enumerate(N13):
                contrib.append(dict(comparison='HFrEF vs NICMS', version=ver, organ=n, C=C[k], C_ci_low=np.percentile(bC[:, k], 2.5), C_ci_high=np.percentile(bC[:, k], 97.5)))
            np.save(RS / f'D_hf_vs_nicms_{ver}.npy', D)
            si = Z @ A; nz = np.linalg.norm(Z, axis=1); r = np.linalg.norm(Z - si[:, None] * A[None, :], axis=1)
            t = pd.DataFrame({'AZ_ID': P.id, f's{"" if ver == "raw" else "_scaled"}': si, f'r{"" if ver == "raw" else "_scaled"}': r,
                              f'cos{"" if ver == "raw" else "_scaled"}': si / nz, f'normz{"" if ver == "raw" else "_scaled"}': nz})
            scores = t if scores is None else scores.merge(t, on='AZ_ID')

# decomposition against the healthy norm (raw and scaled): NICMS vs healthy, HFrEF vs healthy (amendment 2)
for ver in ['raw', 'scaled']:
    sfx = '' if ver == 'raw' else '_healthyframe_scaled'
    N = pd.read_csv(RS / f'nicms_W{sfx}.csv'); F = pd.read_csv(RS / f'nicms_healthy_norm_pred_{ver}.csv'); assert list(N.id) == list(F.id)
    Zn = (N[EDGE].values - F[EDGE].values) / SIG
    Dn, cn, cosn, ndn = summary(Zn); rng = np.random.default_rng(SEED)
    bc = [A @ Zn[rng.integers(0, len(Zn), len(Zn))].mean(0) for _ in range(B)]
    Pq, q975 = qap(Dn, cosn)
    rows.append(dict(comparison='NICMS vs healthy', version=ver, sigma='frozen sigma', n_hf=len(N), n_ref=220, c=cn, c_ci_low=np.percentile(bc, 2.5),
                     c_ci_high=np.percentile(bc, 97.5), cosine=cosn, cos2=cosn ** 2, norm_D=ndn, P_QAP=Pq, qap_null_q975=q975, B=B))
    C = organC(Dn)
    for k, n in enumerate(N13):
        contrib.append(dict(comparison='NICMS vs healthy', version=ver, organ=n, C=C[k]))
    a2 = pd.read_csv(A2 / 'results/partB_cross_sectional.csv').set_index('version').loc[ver]
    rows.append(dict(comparison='HFrEF vs healthy (amendment 2)', version=ver, sigma='frozen sigma', n_hf=int(a2.n), n_ref=220, c=a2.c, c_ci_low=a2.c_ci_low,
                     c_ci_high=a2.c_ci_high, cosine=a2.cosine, cosine_ci_low=a2.cosine_ci_low, cosine_ci_high=a2.cosine_ci_high, cos2=a2.cosine ** 2,
                     norm_D=a2.norm_D, P_QAP=a2.P_QAP))
oc = pd.read_csv(A2 / 'results/partB_organ_contrib.csv')
for r in oc.itertuples():
    contrib.append(dict(comparison='HFrEF vs healthy (amendment 2)', version='raw', organ=r.organ, C=r.C, C_ci_low=r.C_ci_low, C_ci_high=r.C_ci_high))

# within-NICMS age direction (41 -> 68 y, as in the locked check) with bootstrap
N = pd.read_csv(RS / 'nicms_W.csv'); rng = np.random.default_rng(SEED)
def agedir(X):
    _, _, beta = fit_pred(X, X.iloc[:1]); b = beta[1] * 27 / SIG; return A @ b, A @ b / np.linalg.norm(b)
pt = agedir(N); bt = np.array([agedir(N.iloc[rng.integers(0, len(N), len(N))]) for _ in range(B)])
rows.append(dict(comparison='NICMS within-cohort age direction (41->68 y)', version='raw', sigma='frozen sigma', n_hf=len(N), c=pt[0],
                 c_ci_low=np.percentile(bt[:, 0], 2.5), c_ci_high=np.percentile(bt[:, 0], 97.5), cosine=pt[1]))

res = pd.DataFrame(rows); res.to_csv(RS / 'cross_sectional.csv', index=False)
pd.DataFrame(contrib).to_csv(RS / 'organ_contrib.csv', index=False)
scores.to_csv(RS / 'hf_scores_nicms_ref.csv', index=False)
pd.set_option('display.width', 250)
print(res.round(3).to_string(index=False))
oc2 = pd.DataFrame(contrib); print(oc2[oc2.version == 'raw'].pivot(index='organ', columns='comparison', values='C').round(3).sort_values('HFrEF vs NICMS').to_string())
