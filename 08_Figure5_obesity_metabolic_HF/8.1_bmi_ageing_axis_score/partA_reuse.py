"""Figure 5 Part A, quantities computed from existing R5 E7 outputs (no refitting):
  step-0 reproduction check, §2.3 cos2 share + QAP null, §2.4 organ enrichment (fixed-axis bootstrap reps),
  §3.5.6 BMI on 91 heart-free edges (panel e). All upstream files read only.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
SENS = AGE / 'sensitivity_extreme_scans/runs/33be5720fd2d'
R5 = SENS / '03_R5/E7'
OUT = AGE / 'figure5_bmi_hf'
RES = OUT / 'results'
NAMES = ['brain', 'spleen', 'kidney', 'liver', 'stomach', 'pancreas', 'adrenal_glands', 'lung', 'thyroid_gland',
         'intestine', 'heart', 'subcutaneous_fat', 'torso_fat', 'skeletal_muscle', 'vertebrae']
IU = np.triu_indices(15, 1)


def load_axis():
    ax = pd.read_csv(R5 / '02_age_axis/frozen_age_axis.csv')
    assert list(ax.edge_index) == list(range(105))
    return ax


def organ_contrib(A, D, ii, jj, n=15):
    C = np.zeros(n)
    for e, (i, j) in enumerate(zip(ii, jj)):
        C[i] += 0.5 * A[e] * D[e]
        C[j] += 0.5 * A[e] * D[e]
    return C


def main():
    ax = load_axis()
    A, a, sig = ax.A.values, ax.a.values, ax.sigma.values
    ii = np.array([NAMES.index(x) for x in ax.organ_1]); jj = np.array([NAMES.index(x) for x in ax.organ_2])
    chk = {}
    chk['norm_a'] = float(np.linalg.norm(a)); chk['norm_A'] = float(np.linalg.norm(A))
    ps = pd.read_csv(R5 / '04_projection/projection_summary.csv').set_index('cohort')
    D = {}
    rows = []
    for co in ['PETMRI', 'PETCT']:
        ee = pd.read_csv(R5 / f'03_edge_effects/edge_effects_{co}.csv')
        assert list(ee.edge_id) == list(ax.edge_id)
        assert np.allclose(ee.sigma_discovery, sig)
        D[co] = ee.D_std.values
        c = float(A @ D[co]); cos = c / np.linalg.norm(D[co])
        rows.append(dict(cohort=co, c=c, cosine=cos, c_report=ps.loc[co, 'c'], cosine_report=ps.loc[co, 'cosine'],
                         expected_c={'PETMRI': 1.057, 'PETCT': 0.954}[co], expected_cos={'PETMRI': 0.336, 'PETCT': 0.291}[co]))
    rep = pd.DataFrame(rows)
    rep['pass'] = (rep.c - rep.expected_c).abs().le(0.005) & (rep.cosine - rep.expected_cos).abs().le(0.005)
    rep.to_csv(RES / 'partA_reproduction_check.csv', index=False)
    print(rep.to_string())

    # ---- bootstrap reps (fixed axis): D_rep = bmi_raw / sigma_discovery
    bt = pd.read_csv(RES / 'intermediate/R5_E7_boot_bmi_raw.csv.gz')
    Drep = {co: bt[bt.cohort == co].sort_values('rep').iloc[:, 2:].values / sig for co in ['PETMRI', 'PETCT']}
    rfa = pd.read_csv(R5 / '05_bootstrap/replicates_fixed_axis_main.csv')
    for co in Drep:
        cr = Drep[co] @ A
        ref = rfa[rfa.cohort == co].sort_values('rep').c.values
        chk[f'boot_c_maxdiff_{co}'] = float(np.max(np.abs(cr - ref)))
    print('bootstrap reconstruction', chk)

    # ---- §2.3 share
    ia = pd.read_csv(R5 / '05_bootstrap/intervals_fixed_axis.csv')
    ia = ia[(ia.branch == 'main')].set_index(['cohort', 'metric'])
    qr = pd.read_csv(R5 / '04_projection/qap_results.csv')
    qn = pd.read_csv(R5 / '04_projection/qap_null_distributions.csv')
    share = []
    for co in ['PETMRI', 'PETCT']:
        q = qr[qr.cohort == co].iloc[0]
        null = qn[f'{co}_BMI'].values
        cos = ps.loc[co, 'cosine']
        share.append(dict(cohort=co, n=int(ps.loc[co, 'n']), cosine=cos,
                          cosine_ci_low=ia.loc[(co, 'cosine'), 'ci_low'], cosine_ci_high=ia.loc[(co, 'cosine'), 'ci_high'],
                          P_QAP=q.p_two_sided, n_perm=int(q.n_perm), qap_seed=int(q.seed),
                          cos2=ps.loc[co, 'aligned_energy_fraction'],
                          cos2_ci_low=ia.loc[(co, 'aligned_energy_fraction'), 'ci_low'],
                          cos2_ci_high=ia.loc[(co, 'aligned_energy_fraction'), 'ci_high'],
                          cos2_null95=float(np.quantile(null ** 2, 0.95)), cos2_null_source='saved R5 E7 QAP permutations (4,999; qap_null_distributions.csv), no rerun',
                          theta_deg=float(np.degrees(np.arccos(cos))), c=ps.loc[co, 'c'],
                          c_ci_low=ia.loc[(co, 'c'), 'ci_low'], c_ci_high=ia.loc[(co, 'c'), 'ci_high'],
                          norm_D=ps.loc[co, 'norm_D'], norm_R=ps.loc[co, 'norm_R']))
    share = pd.DataFrame(share)
    share.to_csv(RES / 'partA_share.csv', index=False)
    print(share.T.to_string())

    # ---- §2.4 enrichment
    w = organ_contrib(A, A, ii, jj)  # 0.5 * sum A_e^2
    chk['sum_w'] = float(w.sum())
    oc = pd.read_csv(R5 / '04_projection/organ_contributions.csv')
    enr = []
    for co in ['PETMRI', 'PETCT']:
        c = float(A @ D[co]); C = organ_contrib(A, D[co], ii, jj)
        ref = oc[oc.cohort == co].set_index('organ').organ_contribution.reindex(NAMES).values
        chk[f'organC_vs_R5_maxdiff_{co}'] = float(np.max(np.abs(C - ref)))
        chk[f'sumC_minus_c_{co}'] = float(C.sum() - c)
        Cr = np.array([organ_contrib(A, d, ii, jj) for d in Drep[co]]); cr = Drep[co] @ A
        Er = Cr / (cr[:, None] * w[None, :])
        E = C / (c * w)
        lo, hi = np.percentile(Er, [2.5, 97.5], axis=0)
        Clo, Chi = np.percentile(Cr, [2.5, 97.5], axis=0)
        rank = (-C).argsort().argsort() + 1
        for k, n in enumerate(NAMES):
            enr.append(dict(cohort=f'BMI_{co}', organ=n, w=w[k], C=C[k], C_ci_low=Clo[k], C_ci_high=Chi[k], c=c, expected=c * w[k],
                            E=E[k], E_ci_low=lo[k], E_ci_high=hi[k], star=bool(lo[k] > 1), rank_C=int(rank[k]), B=len(cr),
                            ci_source='R5 E7 fixed-axis subject bootstrap reps (B=2000, seed 20261109), no rerun'))
    enr = pd.DataFrame(enr)
    enr.to_csv(RES / 'organ_enrichment.csv', index=False)
    for co in ['BMI_PETMRI', 'BMI_PETCT']:
        t = enr[enr.cohort == co].sort_values('C', ascending=False)
        print(co, 'top3', t.organ.head(3).tolist(), 'stars', t[t.star].organ.tolist())

    # ---- §3.5.6 BMI on the panel-e edge set (Addendum 1: 78 edges without heart and brain; 91 heart-free kept for reference)
    heart = ((ax.organ_1 == 'heart') | (ax.organ_2 == 'heart')).values
    brain = ((ax.organ_1 == 'brain') | (ax.organ_2 == 'brain')).values
    comp = []
    for tagk, keep in [('78', ~heart & ~brain), ('91', ~heart), ('91nb', ~brain)]:
        ak = a[keep]; Ak = ak / np.linalg.norm(ak)
        chk[f'n_keep_{tagk}'] = int(keep.sum()); chk[f'norm_A{tagk}'] = float(np.linalg.norm(Ak))
        chk[f'cos_A{tagk}_vs_A_restricted'] = float(Ak @ (A[keep] / np.linalg.norm(A[keep])))
        pd.DataFrame(dict(edge_id=ax.edge_id[keep].values, a=ak, A=Ak)).to_csv(RES / f'A{tagk}_axis.csv', index=False)
        for co in ['PETMRI', 'PETCT']:
            d = D[co][keep]; c = float(Ak @ d); nd = float(np.linalg.norm(d))
            dr = Drep[co][:, keep]; crr = dr @ Ak; cosr = crr / np.linalg.norm(dr, axis=1)
            comp.append(dict(state=f'BMI_{co}', edge_set=tagk, n_edges=int(keep.sum()), c=c, norm_D=nd, cosine=c / nd,
                             theta_deg=float(np.degrees(np.arccos(c / nd))),
                             cosine_ci_low=np.percentile(cosr, 2.5), cosine_ci_high=np.percentile(cosr, 97.5),
                             c_ci_low=np.percentile(crr, 2.5), c_ci_high=np.percentile(crr, 97.5),
                             norm_R=float(np.linalg.norm(d - c * Ak)), ci_source='R5 E7 fixed-axis bootstrap reps restricted to the edge set'))
    comp = pd.DataFrame(comp)
    comp.to_csv(RES / 'compass_points.csv', index=False)
    print(comp.to_string())
    json.dump(chk, open(RES / 'partA_reuse_checks.json', 'w'), indent=1)
    print(json.dumps(chk, indent=1))


if __name__ == '__main__':
    main()
