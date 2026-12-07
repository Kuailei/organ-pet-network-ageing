"""Stage 05-08: C2 age signal, C3 cross-platform replication, C4 agreement with ED, C5 mechanism, C6 BMI projection, C7 scale
sensitivity. Paired bootstrap = R5 bootstrap replicates (identical subject draws for every metric)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r7_lib import *  # noqa
from scipy import stats

AE = RUN / '03_age_effects'
FSET = ['skeletal_muscle', 'pancreas', 'vertebrae', 'liver']
EIX = {e: k for k, e in enumerate(EDGE_ID)}


def eidx(a, b):
    return EIX.get(f'{a}__{b}', EIX.get(f'{b}__{a}'))


CONV = [eidx(a, b) for k, a in enumerate(FSET) for b in FSET[k + 1:]]
DIVG = [eidx('spleen', b) for b in FSET]


def mech_score(a):
    a = np.asarray(a, float)
    return float(a[..., CONV].mean(-1) - a[..., DIVG].mean(-1)) if a.ndim == 1 else a[:, CONV].mean(1) - a[:, DIVG].mean(1)


def mech_perm(a, B, seed):
    M = vec2mat(a); rng = np.random.default_rng(seed); obs = mech_score(a)
    null = np.array([mech_score(M[np.ix_(q, q)][IU]) for q in (rng.permutation(15) for _ in range(B))])
    return obs, float((1 + np.sum(null >= obs - 1e-14)) / (B + 1))


def boot_reps():
    """Per metric: dict cohort -> (reps x 105) standardized contrasts and BMI effects, restricted to replicates valid in all metrics."""
    raw = {}
    for m in METRIC_CODES:
        t = pd.read_csv(AE / m / 'R5' / 'bootstrap_contrasts.csv.gz')
        raw[m] = t
    common = set.intersection(*[set(t.rep[t.valid.astype(str).eq('True')]) for t in raw.values()])
    reps = sorted(common)
    out = {}
    for m, t in raw.items():
        sig = pd.read_csv(AE / m / 'R5' / '02_age_axis' / 'frozen_age_axis.csv').sigma.to_numpy()
        cols = [f'e{k}' for k in range(105)]
        d = {}
        for co in ['PETMRI', 'PETCT']:
            for w in ['contrast', 'bmi5']:
                x = t[(t.cohort == co) & (t.what == w)].set_index('rep').loc[reps, cols].to_numpy(float)
                d[co, w] = x / sig
        out[m] = d
    return reps, out


def main():
    ensure_dirs()
    L = pd.read_csv(AE / 'age_effects_long.csv')
    reps, BR = boot_reps()
    nb = CONFIG['n_boot_C3']; r3 = reps[:nb]
    Q = CONFIG['n_perm']; sd = CONFIG['seeds']
    rows = []
    rho0b = None
    for m in METRIC_CODES + ['M8s']:
        t = L[L.metric == m].reset_index(drop=True)
        aM, aC = t.a_MRI.to_numpy(), t.a_CT.to_numpy()
        rho, p2, p1 = qap(aM, aC, Q, sd['qap'])
        sig = t.q_MRI.lt(.05).to_numpy()
        r = dict(metric=m, label=METRICS.get(m, (EXTRA_METRICS.get(m),))[0], family=METRICS.get(m, ('', 'dist'))[1],
                 C2_n_sig_MRI=int(sig.sum()), C2_n_sig_CT=int(t.q_CT.lt(.05).sum()),
                 rho=rho, qap_p=p2, qap_p_one_sided=p1, direction_agree_all=float(np.mean(np.sign(aM) == np.sign(aC))),
                 direction_agree_sig=float(np.mean(np.sign(aM[sig]) == np.sign(aC[sig]))) if sig.any() else np.nan,
                 n_sig_same_direction=int((np.sign(aM[sig]) == np.sign(aC[sig])).sum()), cosine_aMRI_aCT=cos(aM, aC))
        m0 = L[L.metric == 'M0'].reset_index(drop=True)
        r['C4_cos_A_vs_M0_MRI'] = cos(aM, m0.a_MRI); r['C4_cos_A_vs_M0_CT'] = cos(aC, m0.a_CT)
        # C5
        for co, a in [('MRI', aM), ('CT', aC)]:
            obs, p = mech_perm(a, Q, sd['mechanism'])
            r[f'C5_score_{co}'] = obs; r[f'C5_p_{co}'] = p
        if m in BR:
            bM, bC = BR[m]['PETMRI', 'contrast'][:len(r3)], BR[m]['PETCT', 'contrast'][:len(r3)]
            rb = np.array([spearman(x, y) for x, y in zip(bM, bC)])
            if m == 'M0':
                rho0b = rb
            r['rho_ci_low'], r['rho_ci_high'] = ci(rb)
            dr = rb - rho0b
            r['rho_diff_vs_M0'] = rho - rows[0]['rho'] if m != 'M0' else 0.0
            r['rho_diff_ci_low'], r['rho_diff_ci_high'] = ci(dr) if m != 'M0' else (0.0, 0.0)
            r['C3_B'] = len(rb)
            for co, b in [('MRI', bM), ('CT', bC)]:
                s5 = mech_score(b); s50 = mech_score(BR['M0'][('PETMRI' if co == 'MRI' else 'PETCT'), 'contrast'][:len(r3)])
                r[f'C5_score_{co}_ci_low'], r[f'C5_score_{co}_ci_high'] = ci(s5)
                r[f'C5_diff_vs_M0_{co}'] = r[f'C5_score_{co}'] - (rows[0][f'C5_score_{co}'] if m != 'M0' else r[f'C5_score_{co}'])
                r[f'C5_diff_{co}_ci_low'], r[f'C5_diff_{co}_ci_high'] = ci(s5 - s50) if m != 'M0' else (0.0, 0.0)
        # C6 (R5 summarize intervals; fixed axis subject bootstrap)
        if m in BR:
            iv = pd.read_csv(AE / m / 'R5' / '05_bootstrap' / 'intervals_all.csv')
            iv = iv[(iv.branch == 'main') & (iv.interval_type == 'fixed_axis_subject_bootstrap')]
            for co in ['PETMRI', 'PETCT']:
                for met in ['c', 'cosine']:
                    x = iv[(iv.cohort == co) & (iv.metric == met)]
                    k = f'C6_{met}_{"MRI" if co == "PETMRI" else "CT"}'
                    r[k] = float(x.point.iloc[0]); r[k + '_ci_low'] = float(x.ci_low.iloc[0]); r[k + '_ci_high'] = float(x.ci_high.iloc[0])
            ax = pd.read_csv(AE / m / 'R5' / '02_age_axis' / 'frozen_age_axis.csv'); A = ax.A.to_numpy()
            ax0 = pd.read_csv(AE / 'M0' / 'R5' / '02_age_axis' / 'frozen_age_axis.csv'); A0 = ax0.A.to_numpy()
            for co in ['PETMRI', 'PETCT']:
                D = BR[m][co, 'bmi5']; D0 = BR['M0'][co, 'bmi5']
                cs = (D @ A) / np.linalg.norm(D, axis=1); cs0 = (D0 @ A0) / np.linalg.norm(D0, axis=1)
                k = 'MRI' if co == 'PETMRI' else 'CT'
                r[f'C6_cosine_diff_vs_M0_{k}'] = r[f'C6_cosine_{k}'] - (rows[0][f'C6_cosine_{k}'] if m != 'M0' else r[f'C6_cosine_{k}'])
                r[f'C6_cosine_diff_{k}_ci_low'], r[f'C6_cosine_diff_{k}_ci_high'] = ci(cs - cs0) if m != 'M0' else (0.0, 0.0)
            q5 = pd.read_csv(AE / m / 'R5' / '04_projection' / 'qap_results.csv')
            r['C6_qap_p_MRI'], r['C6_qap_p_CT'] = float(q5.p_two_sided[0]), float(q5.p_two_sided[1])
        rows.append(r)
    S = pd.DataFrame(rows)
    # C7 scale sensitivity with subject-bootstrap CI of the difference vs M0
    rng = np.random.default_rng(20261117)
    for co, k in [('PETMRI', 'MRI'), ('PETCT', 'CT')]:
        s = subjects(co); lm = np.log(s.m_median.to_numpy())
        idx = rng.integers(0, len(s), size=(CONFIG['n_boot_custom'], len(s)))
        def med_abs_r(X, ii=None):
            X_ = X if ii is None else X[ii]; y = lm if ii is None else lm[ii]
            Rx = stats.rankdata(X_, axis=0); ry = stats.rankdata(y)
            Rx = Rx - Rx.mean(0); ry = ry - ry.mean()
            r_ = (Rx * ry[:, None]).sum(0) / np.sqrt((Rx ** 2).sum(0) * (ry ** 2).sum())
            return r_
        R0 = med_abs_r(matrix(co, 'M0')); b0 = np.array([np.nanmedian(np.abs(med_abs_r(matrix(co, 'M0'), ii))) for ii in idx])
        per = []
        for m in METRIC_CODES + ['M8s']:
            X = matrix(co, m); R_ = med_abs_r(X)
            per.append(pd.DataFrame(dict(metric=m, edge_id=EDGE_ID, spearman_log_m=R_)))
            j = S.index[S.metric == m][0]
            S.loc[j, f'C7_median_abs_r_{k}'] = float(np.nanmedian(np.abs(R_)))
            if m != 'M0':
                bb = np.array([np.nanmedian(np.abs(med_abs_r(X, ii))) for ii in idx]) - b0
                S.loc[j, f'C7_diff_{k}_ci_low'], S.loc[j, f'C7_diff_{k}_ci_high'] = ci(bb)
            S.loc[j, f'C7_diff_vs_M0_{k}'] = S.loc[j, f'C7_median_abs_r_{k}'] - float(np.nanmedian(np.abs(R0)))
        pd.concat(per).to_csv(RUN / '08_scale' / f'C7_edge_spearman_log_m_{co}.csv', index=False)
    # C1 merge
    c1 = pd.read_csv(RUN / '04_retest' / 'C1_edge_metric_icc.csv')
    S = S.merge(c1.drop(columns=['label']), on='metric', how='left')
    S.to_csv(RUN / '05_replication' / 'metric_summary.csv', index=False)
    S[[c for c in S if c.startswith(('metric', 'label', 'rho', 'qap', 'direction', 'cosine', 'C2', 'C4'))]].to_csv(RUN / '05_replication' / 'C2_C3_C4.csv', index=False)
    S[['metric'] + [c for c in S if c.startswith('C5')]].to_csv(RUN / '06_mechanism' / 'C5_mechanism.csv', index=False)
    S[['metric'] + [c for c in S if c.startswith('C6')]].to_csv(RUN / '07_bmi' / 'C6_bmi_projection.csv', index=False)
    S[['metric'] + [c for c in S if c.startswith('C7')]].to_csv(RUN / '08_scale' / 'C7_scale.csv', index=False)
    # pairwise cosine of ageing directions
    cm = []
    for co, col in [('PETMRI', 'a_MRI'), ('PETCT', 'a_CT')]:
        V = {m: L[L.metric == m][col].to_numpy() for m in METRIC_CODES + ['M8s']}
        for a in V:
            for b in V:
                cm.append(dict(cohort=co, metric_a=a, metric_b=b, cosine=cos(V[a], V[b])))
    pd.DataFrame(cm).to_csv(RUN / '05_replication' / 'direction_cosine_matrix.csv', index=False)
    # EX C3
    X = pd.read_csv(AE / 'EX_age_effects_long.csv'); ex_rows = []
    for m in METRIC_CODES:
        t = X[X.metric == m]
        rho, p2, p1 = qap(t.a_MRI, t.a_CT, Q, sd['qap'])
        ex_rows.append(dict(sample='EX', metric=m, n_MRI=int(t.n_MRI.iloc[0]), n_CT=int(t.n_CT.iloc[0]), rho=rho, qap_p=p2, qap_p_one_sided=p1,
                            rho_E7=float(S.rho[S.metric == m].iloc[0]), cosine_aMRI_aCT=cos(t.a_MRI, t.a_CT)))
    pd.DataFrame(ex_rows).to_csv(RUN / '05_replication' / 'EX_C3.csv', index=False)
    js(dict(n_common_valid_reps=len(reps), C3_reps_used=len(r3)), RUN / '05_replication' / 'bootstrap_meta.json')
    print(S[['metric', 'C2_n_sig_MRI', 'rho', 'rho_ci_low', 'rho_ci_high', 'qap_p', 'rho_diff_ci_low', 'rho_diff_ci_high', 'C4_cos_A_vs_M0_MRI',
             'C4_cos_A_vs_M0_CT', 'C5_score_CT', 'C5_p_CT', 'C6_cosine_MRI', 'C6_cosine_CT', 'C7_median_abs_r_MRI']].round(3).to_string(), flush=True)
    mark('05_criteria')


if __name__ == '__main__':
    main()
