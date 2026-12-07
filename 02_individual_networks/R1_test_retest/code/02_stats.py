"""R1 stage 02: reliability statistics (sections 4-7 of the R1 prompt).

Inputs: per subject x session caches from 01_images.py; frozen R5 axis; R3 matrices; PET/CT young reference caches.
Outputs: 04_reliability, 05_derived_scores, 06_noise_structure, 08_source_data, results.json
"""
import os
import sys
from pathlib import Path
os.environ.setdefault('MPLBACKEND', 'Agg')
sys.path.insert(0, str(Path(__file__).parent))
from r1_common import *  # noqa
import numpy as np
import pandas as pd
from scipy import stats
import organ_vulnerability as ov  # frozen mean_reference_energy (read-only import)

SEED = CONFIG['icc']['seed']
B = CONFIG['icc']['bootstrap_B']
NPERM = CONFIG['fingerprint']['n_perm']
OUT4, OUT5, OUT6, SRC = RUN / '04_reliability', RUN / '05_derived_scores', RUN / '06_noise_structure', RUN / '08_source_data'
RES = {}


# ----------------------------------------------------------------------------- ICC machinery
def ms_parts(Y):
    """Y (..., n, 2, m) -> MSR, MSC, MSE (..., m). Two-way ANOVA without replication."""
    n, k = Y.shape[-3], Y.shape[-2]
    g = Y.mean(axis=(-3, -2), keepdims=True)
    r = Y.mean(axis=-2, keepdims=True)
    c = Y.mean(axis=-3, keepdims=True)
    msr = k * ((r - g) ** 2).sum(axis=(-3, -2)) / (n - 1)
    msc = n * ((c - g) ** 2).sum(axis=(-3, -2)) / (k - 1)
    sse = ((Y - r - c + g) ** 2).sum(axis=(-3, -2))
    mse = sse / ((n - 1) * (k - 1))
    return msr, msc, mse


def icc_from_ms(msr, msc, mse, n, k=2):
    icc2 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    icc3 = (msr - mse) / (msr + (k - 1) * mse)
    return icc2, icc3


def icc_f_ci(msr, msc, mse, n, k=2, alpha=.05):
    """McGraw & Wong (1996) F-based CIs: ICC(A,1) [=ICC(2,1)] and ICC(C,1) [=ICC(3,1)]."""
    icc2, icc3 = icc_from_ms(msr, msc, mse, n, k)
    df1, df2 = n - 1, (n - 1) * (k - 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        F = msr / mse
        fl = F / stats.f.ppf(1 - alpha / 2, df1, df2)
        fu = F * stats.f.ppf(1 - alpha / 2, df2, df1)
        c3 = ((fl - 1) / (fl + k - 1), (fu - 1) / (fu + k - 1))
        a = k * icc2 / (n * (1 - icc2))
        b = 1 + k * icc2 * (n - 1) / (n * (1 - icc2))
        v = (a * msc + b * mse) ** 2 / ((a * msc) ** 2 / (k - 1) + (b * mse) ** 2 / ((n - 1) * (k - 1)))
        FL = stats.f.ppf(1 - alpha / 2, n - 1, v)
        FU = stats.f.ppf(1 - alpha / 2, v, n - 1)
        L = n * (msr - FL * mse) / (FL * (k * msc + (k * n - k - n) * mse) + n * msr)
        U = n * (FU * msr - mse) / (k * msc + (k * n - k - n) * mse + n * FU * msr)
    return (L, U), c3


def koo_li(x):
    return np.select([x < .5, x < .75, x < .9, x >= .9], ['poor', 'moderate', 'good', 'excellent'], 'undefined')


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        from statsmodels.stats.multitest import multipletests
        q[ok] = multipletests(p[ok], method='fdr_bh')[1]
    return q


def reliability(Y, names, boot_idx=None, label=''):
    """Y: (n, 2, m) [Test, Retest]. Returns a per-measure DataFrame with all prespecified metrics."""
    Y = np.asarray(Y, float)
    n, _, m = Y.shape
    msr, msc, mse = ms_parts(Y)
    icc2, icc3 = icc_from_ms(msr, msc, mse, n)
    (l2, u2), (l3, u3) = icc_f_ci(msr, msc, mse, n)
    d = Y[:, 1, :] - Y[:, 0, :]
    mu = Y.mean(axis=1)
    wsd = np.sqrt((d ** 2).sum(0) / (2 * n))
    bias = d.mean(0)
    sdd = d.std(0, ddof=1)
    tcrit = stats.t.ppf(.975, n - 1)
    out = pd.DataFrame(dict(measure=names, n=n, mean_test=Y[:, 0].mean(0), mean_retest=Y[:, 1].mean(0),
                            sd_test=Y[:, 0].std(0, ddof=1), sd_retest=Y[:, 1].std(0, ddof=1),
                            ICC21=icc2, ICC21_F_low=l2, ICC21_F_high=u2, ICC31=icc3, ICC31_F_low=l3, ICC31_F_high=u3,
                            wSD=wsd, MDC95=1.96 * np.sqrt(2) * wsd,
                            between_SD=np.sqrt(np.maximum(0, (msr - mse) / 2)),
                            bias=bias, bias_low=bias - tcrit * sdd / np.sqrt(n), bias_high=bias + tcrit * sdd / np.sqrt(n),
                            sd_diff=sdd, LoA_low=bias - 1.96 * sdd, LoA_high=bias + 1.96 * sdd))
    out['wSD_over_between_SD'] = out.wSD / out.between_SD.replace(0, np.nan)
    out['wSD_pct_of_mean'] = 100 * out.wSD / mu.mean(0)
    pt, pw, hr, hp = [], [], [], []
    for j in range(m):
        if sdd[j] > 0:
            pt.append(stats.ttest_rel(Y[:, 1, j], Y[:, 0, j]).pvalue)
            pw.append(stats.wilcoxon(d[:, j]).pvalue if np.any(d[:, j] != 0) else np.nan)
            r = stats.spearmanr(np.abs(d[:, j]), mu[:, j])
            hr.append(r.statistic)
            hp.append(r.pvalue)
        else:
            pt.append(np.nan); pw.append(np.nan); hr.append(np.nan); hp.append(np.nan)
    out['p_paired_t'] = pt
    out['p_wilcoxon'] = pw
    out['q_paired_t_BH'] = bh(pt)
    out['q_wilcoxon_BH'] = bh(pw)
    out['hetero_spearman_absdiff_vs_mean'] = hr
    out['hetero_p'] = hp
    if boot_idx is not None:
        Yb = Y[boot_idx]  # (B, n, 2, m)
        bm = ms_parts(Yb)
        b2, b3 = icc_from_ms(*bm, n)
        out['ICC21_boot_low'] = np.nanpercentile(b2, 2.5, axis=0)
        out['ICC21_boot_high'] = np.nanpercentile(b2, 97.5, axis=0)
        out['ICC31_boot_low'] = np.nanpercentile(b3, 2.5, axis=0)
        out['ICC31_boot_high'] = np.nanpercentile(b3, 97.5, axis=0)
        db = Yb[:, :, 1, :] - Yb[:, :, 0, :]
        wb = np.sqrt((db ** 2).sum(1) / (2 * n))
        out['wSD_boot_low'] = np.percentile(wb, 2.5, axis=0)
        out['wSD_boot_high'] = np.percentile(wb, 97.5, axis=0)
        out['MDC95_boot_low'] = 1.96 * np.sqrt(2) * out.wSD_boot_low
        out['MDC95_boot_high'] = 1.96 * np.sqrt(2) * out.wSD_boot_high
        out['boot_B'] = len(boot_idx)
    out['KooLi_point'] = koo_li(out.ICC21)
    if 'ICC21_boot_low' in out:
        out['KooLi_boot_lower'] = koo_li(out.ICC21_boot_low)
    out['KooLi_F_lower'] = koo_li(out.ICC21_F_low)
    out['family'] = label
    return out


def boot_indices(n, seed=SEED, B=B):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(B, n))


def summarize(df, col='ICC21'):
    x = df[col].to_numpy()
    s = dict(n_measures=len(x), median=float(np.nanmedian(x)), q25=float(np.nanpercentile(x, 25)),
             q75=float(np.nanpercentile(x, 75)), min=float(np.nanmin(x)), max=float(np.nanmax(x)))
    for cat in ['poor', 'moderate', 'good', 'excellent']:
        s['point_' + cat] = int((df.KooLi_point == cat).sum())
        if 'KooLi_boot_lower' in df:
            s['bootlower_' + cat] = int((df.KooLi_boot_lower == cat).sum())
        s['Flower_' + cat] = int((df.KooLi_F_lower == cat).sum())
    return s


# ----------------------------------------------------------------------------- load data
def load_networks(pids):
    rows, net = [], {}
    for pid in pids:
        for ses in SESSIONS:
            f = RUN / '03_networks' / pid / ses / 'connectome.npz'
            q = RUN / '02_compression' / pid / ses / 'qc.csv'
            if not f.exists():
                rows.append(dict(PID=pid, session=ses, network='missing'))
                continue
            with np.load(f) as z:
                assert list(z['roi_names'].astype(str)) == NAMES
                net[pid, ses] = dict(D=z['D'], W=z['W'], SUVmean=z['SUVmean'], gmed=float(z['global_median']),
                                     complete=bool(z['complete']))
            qc = pd.read_csv(q).set_index('roi').reindex(NAMES)
            net[pid, ses]['volume'] = qc.volume_ml.to_numpy()
            net[pid, ses]['qc'] = qc
            rows.append(dict(PID=pid, session=ses, network='complete' if net[pid, ses]['complete'] else 'incomplete'))
    return net, pd.DataFrame(rows)


def load_dists(pid, ses, scale=1.0):
    out = {}
    with np.load(RUN / '02_compression' / pid / ses / 'compressed_K4000.npz') as z:
        for n in NAMES:
            if n + '__x' in z.files:
                out[n] = (z[n + '__x'] * scale, z[n + '__w'])
    return out


def wmedian(x, w):
    i = np.argsort(x, kind='stable')
    x, w = x[i], w[i]
    c = np.cumsum(w) / w.sum()
    return float(x[np.searchsorted(c, .5)])


def load_reference():
    ref = pd.read_csv(RUN / '01_inputs' / 'petct_young_reference_caches.csv', dtype={'PID': str})
    dists, med = [], []
    for r in ref.itertuples():
        assert sha(r.file) == r.sha256, 'reference cache changed: ' + r.PID
        with np.load(r.file) as z:
            d = {n: (z[n + '__x'].astype(float), z[n + '__w'].astype(float)) for n in NAMES}
        dists.append(d)
        med.append(wmedian(np.concatenate([d[n][0] for n in NAMES]), np.concatenate([d[n][1] for n in NAMES])))
    return ref, dists, np.array(med)


# ----------------------------------------------------------------------------- organ scores
def organ_scores(pids_by_organ, sess_dists, ref_dists, ref_scale=None):
    """Primary: mean ED to PET/CT young reference (exact ov.mean_reference_energy). Returns dict organ -> (n,2)."""
    out = {}
    for j, name in enumerate(NAMES):
        pids = pids_by_organ[name]
        refs = [ov.distribution(d[name][0] * (1 if ref_scale is None else 1 / ref_scale[i]), d[name][1])
                for i, d in enumerate(ref_dists)]
        tg = [ov.distribution(*sess_dists[p, s][name]) for p in pids for s in SESSIONS]
        vals = ov.mean_reference_energy(refs + tg, np.arange(len(refs)))[len(refs):]
        out[name] = vals.reshape(len(pids), 2)
    return out


def loo_scores(pids_by_organ, sess_dists):
    """Secondary: within-session leave-one-out typicality among the same subjects in both sessions."""
    out = {}
    for name in NAMES:
        pids = pids_by_organ[name]
        cols = []
        for s in SESSIONS:
            ds = [ov.distribution(*sess_dists[p, s][name]) for p in pids]
            cols.append(ov.mean_reference_energy(ds, np.arange(len(ds))))
        out[name] = np.stack(cols, 1)
    return out


def scores_frame(sc, pids_by_organ, kind):
    rows = []
    for name, v in sc.items():
        for i, p in enumerate(pids_by_organ[name]):
            rows.append(dict(PID=p, organ=name, Test=v[i, 0], Retest=v[i, 1], kind=kind))
    return pd.DataFrame(rows)


def score_reliability(sc, pids_by_organ, kind, seed_offset):
    tabs = []
    for j, name in enumerate(NAMES):
        Y = sc[name][:, :, None]
        tabs.append(reliability(Y, [name], boot_indices(len(Y), SEED + seed_offset + j), kind))
    return pd.concat(tabs, ignore_index=True)


# ----------------------------------------------------------------------------- matrices / QAP
def offdiag(M):
    return M[IU]


def qap(M_obs, M_ref, n_perm=NPERM, seed=SEED):
    """Synchronous organ-label permutation of M_obs; statistic Spearman over 105 off-diagonal elements."""
    rng = np.random.default_rng(seed)
    a, b = offdiag(M_obs), offdiag(M_ref)
    obs = stats.spearmanr(a, b).statistic
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(15)
        null[i] = stats.spearmanr(offdiag(M_obs[np.ix_(p, p)]), b).statistic
    pval = (1 + np.sum(np.abs(null) >= abs(obs) - 1e-14)) / (n_perm + 1)
    return dict(spearman=obs, pearson=stats.pearsonr(a, b).statistic, p_qap=pval, null_mean=null.mean(),
                null_q025=np.quantile(null, .025), null_q975=np.quantile(null, .975), n_perm=n_perm), null


def matrix_from_edges(df, col='r'):
    M = np.eye(15)
    ix = {n: i for i, n in enumerate(NAMES)}
    for r in df.itertuples():
        i, j = ix[r.roi_i], ix[r.roi_j]
        M[i, j] = M[j, i] = getattr(r, col)
    return M


def noise_corr(sc_complete):
    """sc_complete: (n, 2, 15) organ scores for subjects complete in both sessions."""
    Dl = sc_complete[:, 1, :] - sc_complete[:, 0, :]
    P = np.corrcoef(Dl, rowvar=False)
    S = stats.spearmanr(Dl).statistic
    return Dl, P, S


def matrix_long(M, name):
    return pd.DataFrame([dict(organ_i=NAMES[i], organ_j=NAMES[j], value=M[i, j], matrix=name)
                         for i in range(15) for j in range(15)])


# ----------------------------------------------------------------------------- main
def main():
    ensure_dirs()
    t0 = pd.Timestamp.now()
    pids = subjects()
    net, netinv = load_networks(pids)
    sc_cond = pd.read_csv(RUN / '00_QC' / 'scan_conditions.csv')
    # ---------------- inclusion
    incl = []
    for p in pids:
        st = {s: ('missing' if (p, s) not in net else ('complete' if net[p, s]['complete'] else 'incomplete')) for s in SESSIONS}
        miss = {s: [n for n in NAMES if (p, s) in net and not np.isfinite(net[p, s]['SUVmean'][NAMES.index(n)])] for s in SESSIONS}
        incl.append(dict(PID=p, Test=st['Test'], Retest=st['Retest'],
                         main_analysis=st['Test'] == 'complete' and st['Retest'] == 'complete',
                         missing_organs_Test=';'.join(miss['Test']), missing_organs_Retest=';'.join(miss['Retest']),
                         reason='' if st['Test'] == st['Retest'] == 'complete' else f"Test={st['Test']}, Retest={st['Retest']}"))
    incl = pd.DataFrame(incl)
    incl.to_csv(RUN / '00_QC' / 'subject_inclusion.csv', index=False)
    main_p = incl.PID[incl.main_analysis].tolist()
    n = len(main_p)
    RES['n_subjects_total'] = len(pids)
    RES['n_main'] = n
    RES['excluded'] = incl.loc[~incl.main_analysis, ['PID', 'reason']].to_dict('records')
    pids_by_organ = {name: [p for p in pids if all((p, s) in net and np.isfinite(net[p, s]['SUVmean'][j]) for s in SESSIONS)]
                     for j, name in enumerate(NAMES)}
    RES['n_by_organ'] = {k: len(v) for k, v in pids_by_organ.items()}
    # ---------------- ROI QC table
    qc = pd.concat([net[k]['qc'].reset_index() for k in net], ignore_index=True)
    qc.to_csv(RUN / '00_QC' / 'roi_qc_all.csv', index=False)
    bidx = boot_indices(n)
    # ---------------- 4.1 edges
    W = np.stack([[net[p, s]['W'][IU] for s in SESSIONS] for p in main_p])  # (n,2,105)
    Dm = np.stack([[net[p, s]['D'][IU] for s in SESSIONS] for p in main_p])
    eW = reliability(W, EDGE_IDS, bidx, 'edge_W')
    eD = reliability(Dm, EDGE_IDS, bidx, 'edge_D')
    for e in (eW, eD):
        e.insert(1, 'organ_i', [NAMES[i] for i in IU[0]])
        e.insert(2, 'organ_j', [NAMES[j] for j in IU[1]])
    eW.to_csv(OUT4 / 'edge_reliability_W.csv', index=False)
    eD.to_csv(OUT4 / 'edge_reliability_D.csv', index=False)
    RES['edge_W'] = summarize(eW)
    RES['edge_W']['ICC31_median'] = float(eW.ICC31.median())
    RES['edge_W']['n_bias_q05_t'] = int((eW.q_paired_t_BH < .05).sum())
    RES['edge_W']['n_bias_q05_wilcoxon'] = int((eW.q_wilcoxon_BH < .05).sum())
    RES['edge_W']['n_hetero_p05'] = int((eW.hetero_p < .05).sum())
    RES['edge_D'] = summarize(eD)
    RES['edge_D']['n_bias_q05_t'] = int((eD.q_paired_t_BH < .05).sum())
    pd.DataFrame([dict(family=k, **RES[k]) for k in ['edge_W', 'edge_D']]).to_csv(OUT4 / 'edge_reliability_summary.csv', index=False)
    # matrix: lower ICC, upper wSD
    Mi = np.full((15, 15), np.nan)
    Mw = np.full((15, 15), np.nan)
    for k, (i, j) in enumerate(zip(*IU)):
        Mi[j, i] = eW.ICC21[k]
        Mw[i, j] = eW.wSD[k]
    # ---------------- 4.4 conventional comparators
    SUV = np.stack([[net[p, s]['SUVmean'] for s in SESSIONS] for p in pids if all((p, s) in net and np.isfinite(net[p, s]['SUVmean']).all() for s in SESSIONS)])
    VOL = np.stack([[net[p, s]['volume'] for s in SESSIONS] for p in pids if all((p, s) in net and np.isfinite(net[p, s]['SUVmean']).all() for s in SESSIONS)])
    nb = len(SUV)
    rS = reliability(SUV, NAMES, boot_indices(nb, SEED + 1), 'organ_SUVmean')
    rV = reliability(VOL, NAMES, boot_indices(nb, SEED + 2), 'organ_volume')
    MD = np.abs(SUV[:, :, IU[0]] - SUV[:, :, IU[1]])
    rMD = reliability(MD, EDGE_IDS, boot_indices(nb, SEED + 3), 'edge_meanSUVdiff')
    rS.to_csv(OUT4 / 'organ_SUVmean_reliability.csv', index=False)
    rV.to_csv(OUT4 / 'organ_volume_reliability.csv', index=False)
    rMD.to_csv(OUT4 / 'edge_meanSUVdiff_reliability.csv', index=False)
    RES['organ_SUVmean'] = summarize(rS)
    RES['organ_volume'] = summarize(rV)
    RES['edge_meanSUVdiff'] = summarize(rMD)
    RES['edge_W_vs_meandiff_spearman_ICC'] = float(stats.spearmanr(eW.ICC21, rMD.ICC21).statistic) if nb == n else None
    # ---------------- 4.2 ageing-axis projection
    ax = pd.read_csv(CONFIG['r5_axis'])
    assert sha(CONFIG['r5_axis']) == CONFIG['r5_axis_sha256']
    assert (ax.organ_1.tolist() == [NAMES[i] for i in IU[0]]) and (ax.organ_2.tolist() == [NAMES[j] for j in IU[1]])
    A, sig = ax.A.to_numpy(), ax.sigma.to_numpy()
    assert np.isclose(np.linalg.norm(A), 1)
    s_all = {(p, ses): float(A @ (net[p, ses]['W'][IU] / sig)) for (p, ses) in net if net[p, ses]['complete']}
    Ys = np.array([[s_all[p, ses] for ses in SESSIONS] for p in main_p])[:, :, None]
    rs = reliability(Ys, ['s'], bidx, 'projection_s')
    # scanner-scale-free version
    rs['wSD_over_between_SD_session_pooled_SD'] = rs.wSD / Ys.reshape(-1).std(ddof=1)
    rs['wSD_over_SD_Test'] = rs.wSD / Ys[:, 0, 0].std(ddof=1)
    rs.to_csv(OUT5 / 's_reliability.csv', index=False)
    sdf = pd.DataFrame(dict(PID=main_p, s_Test=Ys[:, 0, 0], s_Retest=Ys[:, 1, 0]))
    proj = pd.read_csv(CONFIG['r5_projection'])
    c_ct = float(proj.loc[proj.cohort == 'PETCT', 'c'].iloc[0])
    c_mri = float(proj.loc[proj.cohort == 'PETMRI', 'c'].iloc[0])
    RES['s'] = rs.iloc[0].drop(['measure', 'family']).to_dict()
    RES['R5_c_PETCT'] = c_ct
    RES['R5_c_PETMRI'] = c_mri
    RES['MDC95_over_c_PETCT'] = float(rs.MDC95.iloc[0] / c_ct)
    # ---------------- 7 sample size
    za = stats.norm.ppf(.975)
    rows = []
    for pw in [.8, .9]:
        zb = stats.norm.ppf(pw)
        for lab, dlt in [('0.25', .25), ('0.5', .5), ('1.0', 1.), (f'R5 PET/CT c per 5 kg/m2 ({c_ct:.3f})', c_ct)]:
            var = 2 * float(rs.wSD.iloc[0]) ** 2
            rows.append(dict(delta_label=lab, delta=dlt, power=pw, alpha=.05, wSD=float(rs.wSD.iloc[0]), sigma_delta_sq_lower=var,
                             n_per_arm_exact=2 * (za + zb) ** 2 * var / dlt ** 2,
                             n_per_arm=int(np.ceil(2 * (za + zb) ** 2 * var / dlt ** 2)),
                             note='lower bound; excludes between-person variability of true change'))
    ss = pd.DataFrame(rows)
    ss.to_csv(OUT5 / 'sample_size_s.csv', index=False)
    # ---------------- 4.3 organ scores
    sess_dists = {(p, s): load_dists(p, s) for p in pids for s in SESSIONS if (p, s) in net}
    ref, ref_dists, ref_med = load_reference()
    SC = organ_scores(pids_by_organ, sess_dists, ref_dists)
    LO = loo_scores(pids_by_organ, sess_dists)
    long = pd.concat([scores_frame(SC, pids_by_organ, 'PETCT_young_reference'), scores_frame(LO, pids_by_organ, 'LOO_typicality')])
    long.to_csv(OUT5 / 'organ_scores_long.csv', index=False)
    rSC = score_reliability(SC, pids_by_organ, 'organ_score_PETCT_ref', 100)
    rLO = score_reliability(LO, pids_by_organ, 'organ_score_LOO', 200)
    rSC.to_csv(OUT5 / 'organ_score_reliability_PETCT_ref.csv', index=False)
    rLO.to_csv(OUT5 / 'organ_score_reliability_LOO.csv', index=False)
    RES['organ_score_ref'] = summarize(rSC)
    RES['organ_score_loo'] = summarize(rLO)
    # ---------------- 5.1 fingerprinting (W edges, z within session)
    Z = (W - W.mean(0, keepdims=True)) / W.std(0, ddof=1, keepdims=True)
    C = np.corrcoef(Z[:, 0, :], Z[:, 1, :])[:n, n:]  # rows Test i, cols Retest k

    def fp_stats(C):
        idr_tr = float(np.mean(C.argmax(1) == np.arange(len(C))))
        idr_rt = float(np.mean(C.argmax(0) == np.arange(len(C))))
        self_ = np.diag(C).mean()
        other = C[~np.eye(len(C), dtype=bool)].mean()
        return idr_tr, idr_rt, (self_ - other) * 100, self_, other
    tr, rt, idiff, sm_, om_ = fp_stats(C)
    rng = np.random.default_rng(SEED)
    null = np.array([fp_stats(C[:, rng.permutation(n)])[:3] for _ in range(NPERM)])
    fp = dict(n=n, id_rate_test_to_retest=tr, id_rate_retest_to_test=rt, id_rate_mean=(tr + rt) / 2, Idiff=idiff,
              mean_self_r=sm_, mean_other_r=om_,
              p_id_test_to_retest=(1 + np.sum(null[:, 0] >= tr)) / (NPERM + 1),
              p_id_retest_to_test=(1 + np.sum(null[:, 1] >= rt)) / (NPERM + 1),
              p_Idiff=(1 + np.sum(null[:, 2] >= idiff)) / (NPERM + 1),
              null_id_mean=null[:, :2].mean(), null_Idiff_mean=null[:, 2].mean(), null_Idiff_q95=np.quantile(null[:, 2], .95), n_perm=NPERM)
    RES['fingerprint'] = fp
    pd.DataFrame([fp]).to_csv(OUT5 / 'fingerprint_summary.csv', index=False)
    pd.DataFrame(null, columns=['id_test_to_retest', 'id_retest_to_test', 'Idiff']).to_csv(OUT5 / 'fingerprint_null.csv', index=False)
    Cdf = pd.DataFrame(C, index=main_p, columns=main_p)
    Cdf.to_csv(OUT5 / 'fingerprint_corr_matrix.csv')
    # ---------------- 5.2 organ distribution reproducibility
    rows = []
    for name in NAMES:
        pl = pids_by_organ[name]
        dT = [frozen.distribution(*sess_dists[p, 'Test'][name]) for p in pl]
        dR = [frozen.distribution(*sess_dists[p, 'Retest'][name]) for p in pl]
        E = np.array([[frozen.ed_sorted(a, b) for b in dR] for a in dT])
        selfv = np.diag(E)
        off = ~np.eye(len(pl), dtype=bool)
        other_mean = np.array([E[i, off[i]].mean() for i in range(len(pl))])
        auc = np.mean([np.mean(E[i, off[i]] > selfv[i]) + .5 * np.mean(E[i, off[i]] == selfv[i]) for i in range(len(pl))])
        rows.append(dict(organ=name, n=len(pl), median_ED_self=np.median(selfv), median_ED_other=np.median(other_mean),
                         median_ratio_self_over_other=np.median(selfv / other_mean), AUC_self_vs_other=auc,
                         frac_self_is_nearest=np.mean([selfv[i] < E[i, off[i]].min() for i in range(len(pl))])))
    od = pd.DataFrame(rows)
    od.to_csv(OUT5 / 'organ_distribution_reproducibility.csv', index=False)
    RES['organ_distribution'] = od.set_index('organ')[['median_ratio_self_over_other', 'AUC_self_vs_other']].to_dict('index')
    # ---------------- 6 noise structure
    comp_org = [p for p in pids if all(p in pids_by_organ[nm] for nm in NAMES)]
    ix = {nm: {p: i for i, p in enumerate(pids_by_organ[nm])} for nm in NAMES}
    SCc = np.stack([np.stack([SC[nm][ix[nm][p]] for nm in NAMES], -1) for p in comp_org])  # (n,2,15)
    LOc = np.stack([np.stack([LO[nm][ix[nm][p]] for nm in NAMES], -1) for p in comp_org])
    r3_mri = pd.read_csv(CONFIG['r3_petmri'], index_col=0).loc[NAMES, NAMES].to_numpy()
    r3_ct = matrix_from_edges(pd.read_csv(CONFIG['r3_petct_edges']))
    assert np.allclose(r3_mri, matrix_from_edges(pd.read_csv(CONFIG['r3_petmri_edges'])), atol=1e-12)
    gmed = np.array([[net[p, s]['gmed'] for s in SESSIONS] for p in comp_org])
    # global-median normalised scores
    sess_dists_n = {(p, s): {k: (v[0] / net[p, s]['gmed'], v[1]) for k, v in sess_dists[p, s].items()} for (p, s) in sess_dists}
    pbo_c = {nm: comp_org for nm in NAMES}
    SCn = organ_scores(pbo_c, sess_dists_n, ref_dists, ref_scale=ref_med)
    LOn = loo_scores(pbo_c, sess_dists_n)
    SCn = np.stack([SCn[nm] for nm in NAMES], -1)
    LOn = np.stack([LOn[nm] for nm in NAMES], -1)
    rSCn = pd.concat([reliability(SCn[:, :, [j]], [nm], boot_indices(len(SCn), SEED + 300 + j), 'organ_score_PETCT_ref_gmednorm') for j, nm in enumerate(NAMES)])
    rSCn.to_csv(OUT6 / 'organ_score_reliability_PETCT_ref_globalnorm.csv', index=False)
    # compressed-domain vs voxel median agreement in QUADRA (justifies reference normalisation)
    cm = np.array([[wmedian(np.concatenate([sess_dists[p, s][k][0] for k in NAMES]), np.concatenate([sess_dists[p, s][k][1] for k in NAMES]))
                    for s in SESSIONS] for p in comp_org])
    RES['global_median_compressed_vs_voxel'] = dict(median_ratio=float(np.median(cm / gmed)), min_ratio=float((cm / gmed).min()),
                                                     max_ratio=float((cm / gmed).max()), spearman=float(stats.spearmanr(cm.ravel(), gmed.ravel()).statistic))
    pd.DataFrame(dict(PID=comp_org, gmed_Test=gmed[:, 0], gmed_Retest=gmed[:, 1], cmed_Test=cm[:, 0], cmed_Retest=cm[:, 1])).to_csv(OUT6 / 'global_median.csv', index=False)
    pd.DataFrame(dict(PID=ref.PID, compressed_weighted_median_union15=ref_med)).to_csv(OUT6 / 'reference_global_median.csv', index=False)
    rg = reliability(gmed[:, :, None], ['global_median_union15'], boot_indices(len(gmed), SEED + 400), 'global_median')
    rg.to_csv(OUT6 / 'global_median_reliability.csv', index=False)
    RES['global_median'] = rg.iloc[0][['n', 'ICC21', 'wSD', 'bias', 'p_paired_t', 'mean_test', 'mean_retest']].to_dict()
    variants = {'PETCT_ref': SCc, 'LOO': LOc, 'PETCT_ref_globalnorm': SCn, 'LOO_globalnorm': LOn}
    cmp_rows, mats, nulls = [], [], {}
    dg = gmed[:, 1] - gmed[:, 0]
    glob_rows = []
    for vname, V in variants.items():
        Dl, P, S = noise_corr(V)
        mats += [matrix_long(P, f'noise_pearson_{vname}'), matrix_long(S, f'noise_spearman_{vname}')]
        od_ = offdiag(P)
        base = dict(variant=vname, n=len(V), median_offdiag_r=np.median(od_), mean_offdiag_r=od_.mean(),
                    q25=np.percentile(od_, 25), q75=np.percentile(od_, 75), frac_positive=np.mean(od_ > 0),
                    median_offdiag_spearman=np.median(offdiag(S)))
        for rname, R in [('R3_PETMRI', r3_mri), ('R3_PETCT', r3_ct)]:
            for mname, M in [('pearson', P), ('spearman', S)]:
                res, nl = qap(M, R)
                cmp_rows.append(dict(**base, noise_matrix=mname, R3=rname, **res))
                nulls[f'{vname}|{mname}|{rname}'] = nl
        for j, nm in enumerate(NAMES):
            glob_rows.append(dict(variant=vname, organ=nm, pearson_r=stats.pearsonr(dg, Dl[:, j]).statistic,
                                  pearson_p=stats.pearsonr(dg, Dl[:, j]).pvalue, spearman_r=stats.spearmanr(dg, Dl[:, j]).statistic,
                                  spearman_p=stats.spearmanr(dg, Dl[:, j]).pvalue))
        pd.DataFrame(Dl, columns=NAMES).assign(PID=comp_org, variant=vname).to_csv(OUT6 / f'delta_organ_scores_{vname}.csv', index=False)
    cmpdf = pd.DataFrame(cmp_rows)
    cmpdf.to_csv(OUT6 / 'noise_vs_R3_comparison.csv', index=False)
    pd.concat(mats).to_csv(OUT6 / 'noise_correlation_matrices_long.csv', index=False)
    pd.DataFrame(nulls).to_csv(OUT6 / 'qap_null_distributions.csv', index=False)
    gdf = pd.DataFrame(glob_rows)
    gdf.to_csv(OUT6 / 'delta_global_median_vs_delta_organ_scores.csv', index=False)
    RES['noise'] = cmpdf[cmpdf.noise_matrix == 'pearson'][['variant', 'R3', 'n', 'median_offdiag_r', 'frac_positive', 'spearman', 'p_qap']].to_dict('records')
    RES['delta_global_vs_organ'] = gdf.groupby('variant').pearson_r.median().to_dict()
    # ---------------- 6.4 attenuation correction
    icc_o = rSC.set_index('measure').ICC21.reindex(NAMES).to_numpy()
    att = []
    for rname, R in [('R3_PETMRI', r3_mri), ('R3_PETCT', r3_ct)]:
        for i, j in zip(*IU):
            prod = icc_o[i] * icc_o[j]
            rc = R[i, j] / np.sqrt(prod) if icc_o[i] > 0 and icc_o[j] > 0 else np.nan
            att.append(dict(R3=rname, organ_i=NAMES[i], organ_j=NAMES[j], r_obs=R[i, j], ICC_i=icc_o[i], ICC_j=icc_o[j], r_corrected=rc,
                            flag=('ICC<=0: undefined' if not np.isfinite(rc) else ('>1: exceeds bound' if abs(rc) > 1 else ''))))
    att = pd.DataFrame(att)
    att.to_csv(OUT6 / 'R3_attenuation_corrected.csv', index=False)
    RES['attenuation'] = att.groupby('R3').agg(n_undefined=('r_corrected', lambda x: int(x.isna().sum())),
                                               n_gt1=('flag', lambda x: int((x == '>1: exceeds bound').sum())),
                                               median_r_obs=('r_obs', 'median'), median_r_corr=('r_corrected', 'median')).to_dict('index')
    # ---------------- 6.5 exploratory conditions
    cond = sc_cond.set_index('PID')
    ex = []
    ds_ = dict(zip(main_p, Ys[:, 1, 0] - Ys[:, 0, 0]))
    for var in ['delta_uptake_min', 'delta_dose_MBq', 'delta_weight_kg']:
        targets = [('s', main_p, np.array([ds_[p] for p in main_p]))]
        for j, nm in enumerate(NAMES):
            targets.append((f'organ_score_{nm}', comp_org, SCc[:, 1, j] - SCc[:, 0, j]))
        targets.append(('global_median', comp_org, dg))
        for tname, pl, y in targets:
            x = cond.loc[pl, var].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            r = stats.spearmanr(x[ok], y[ok]) if np.std(x[ok]) > 0 else None
            ex.append(dict(condition=var, target=tname, n=int(ok.sum()), spearman_r=r.statistic if r else np.nan,
                           p=r.pvalue if r else np.nan, note='exploratory, descriptive only'))
    pd.DataFrame(ex).to_csv(OUT6 / 'exploratory_condition_associations.csv', index=False)
    # ---------------- source data for figures
    order = pd.read_csv(R3_DISC / 'heatmap_cluster_order.csv').sort_values('order').roi.tolist()
    pd.DataFrame(dict(organ=order, display=[DISPLAY[o] for o in order], order=range(15))).to_csv(SRC / 'organ_order_R3.csv', index=False)
    pd.concat([matrix_long(Mi, 'ICC21_lower'), matrix_long(Mw, 'wSD_upper')]).to_csv(SRC / 'FigR1a_icc_wsd_matrix.csv', index=False)
    eW.to_csv(SRC / 'FigR1a_edge_reliability_W.csv', index=False)
    pd.concat([eW.assign(group='Energy-distance edges (W)'), rMD.assign(group='Mean-difference edges |ΔSUVmean|'),
               rS.assign(group='Organ SUVmean'), rV.assign(group='Organ volume'),
               rSC.assign(group='Organ score (PET/CT young reference)'), rLO.assign(group='Organ score (LOO typicality)')],
              ignore_index=True).to_csv(SRC / 'FigR1b_icc_distributions.csv', index=False)
    sdf.assign(mean=(sdf.s_Test + sdf.s_Retest) / 2, diff=sdf.s_Retest - sdf.s_Test).to_csv(SRC / 'FigR1c_projection_s.csv', index=False)
    rs.to_csv(SRC / 'FigR1c_s_reliability.csv', index=False)
    Cdf.to_csv(SRC / 'FigR1d_fingerprint_matrix.csv')
    pd.DataFrame([fp]).to_csv(SRC / 'FigR1d_fingerprint_summary.csv', index=False)
    pd.concat(mats + [matrix_long(r3_mri, 'R3_PETMRI'), matrix_long(r3_ct, 'R3_PETCT')]).to_csv(SRC / 'FigR1e_matrices.csv', index=False)
    cmpdf.to_csv(SRC / 'FigR1e_comparison.csv', index=False)
    # scatter data noise vs R3
    sc_rows = []
    for vname, V in variants.items():
        _, P, _ = noise_corr(V)
        for k, (i, j) in enumerate(zip(*IU)):
            sc_rows.append(dict(variant=vname, organ_i=NAMES[i], organ_j=NAMES[j], noise_r=P[i, j], R3_PETMRI=r3_mri[i, j], R3_PETCT=r3_ct[i, j]))
    pd.DataFrame(sc_rows).to_csv(SRC / 'FigR1e_scatter.csv', index=False)
    sc_cond.to_csv(SRC / 'FigS_scan_conditions.csv', index=False)
    # BA source for organs: SUVmean and volume per subject
    ba = []
    for p in pids:
        if not all((p, s) in net for s in SESSIONS):
            continue
        for j, nm in enumerate(NAMES):
            ba.append(dict(PID=p, organ=nm, SUV_Test=net[p, 'Test']['SUVmean'][j], SUV_Retest=net[p, 'Retest']['SUVmean'][j],
                           VOL_Test=net[p, 'Test']['volume'][j], VOL_Retest=net[p, 'Retest']['volume'][j]))
    pd.DataFrame(ba).to_csv(SRC / 'FigS_organ_BA.csv', index=False)
    pd.concat([rSC, rLO, rSCn]).to_csv(SRC / 'FigS_organ_score_icc.csv', index=False)
    ss.to_csv(SRC / 'FigS_sample_size.csv', index=False)
    RES['reliability_type'] = 'test-retest reproducibility (separate days, separate injections)'
    RES['started'] = str(t0)
    RES['finished'] = str(pd.Timestamp.now())
    js(RES, RUN / '09_report' / 'results.json')
    print(json.dumps({k: RES[k] for k in ['n_main', 'edge_W', 's', 'fingerprint']}, indent=1, default=str))


if __name__ == '__main__':
    main()
