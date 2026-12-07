"""Stage 09/10: ED decompositions. (a) between/within (-ED = -2C + W_A + W_B, fixed sp); (b) location/shape (M5 vs M1);
(c) SUV-band decomposition (section 5) with additive fixed-sp contrasts, bootstrap with R5 subject draws."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r7_lib import *  # noqa
from r7_metrics import BAND_VERSIONS
from scipy import stats

AE = RUN / '03_age_effects'
D9, D10 = RUN / '09_decomposition', RUN / '10_bands'
KEY6 = CONFIG['bands']['key_edges']
THR = 0.1


def comps(co):
    ED = matrix(co, 'ED'); C = matrix(co, 'C'); Wn = matrix(co, 'N1_within')
    out = dict(ED=ED, C=C, WA=Wn[:, IU[0]], WB=Wn[:, IU[1]])
    for v in BAND_VERSIONS:
        b = matrix(co, 'band_' + v)
        out[f'{v}_low'], out[f'{v}_mid'], out[f'{v}_high'] = b[:, :, 0], b[:, :, 1], b[:, :, 2]
    return out


def fixedsp(co, s, X, total, components, tag):
    d = RUN / 'logs' / 'rfit' / tag; d.mkdir(parents=True, exist_ok=True)
    spec = dict(mode='fixedsp', subjects=subj_csv(s, d / 'subjects.csv'), Y=tmpcsv(X[total], EDGE_ID, d / 'total.csv'), rhs=stats_rhs(co),
                bmi_mean=bmi_mean(), components={c: tmpcsv(X[c], EDGE_ID, d / f'{c}.csv') for c in components}, out=str(d / 'out.csv'))
    rfit(spec, tag)
    return pd.read_csv(d / 'out.csv')


def boot(co, s, X, tag, tasks, mats):
    d = RUN / 'logs' / 'rfit' / tag; d.mkdir(parents=True, exist_ok=True)
    if (d / 'boot_meta.json').exists():
        return d
    spec = dict(mode='boot', cohort=co, subjects=subj_csv(s, d / 'subjects.csv'), rhs=stats_rhs(co), bmi_mean=bmi_mean(),
                B=CONFIG['n_boot_custom'], seed=CONFIG['seeds']['r5'], min_stratum_n=3 if PILOT else 10,
                strata=['sex'] if co == 'PETMRI' else ['sex', 'scanner'], outdir=str(d), tasks=tasks,
                matrices={k: tmpcsv(X[k], EDGE_ID, d / f'm_{k}.csv') for k in mats})
    if 'sex' not in s:
        raise ValueError('sex column needed')
    rfit(spec, tag)
    return d


def main():
    ensure_dirs()
    L = pd.read_csv(AE / 'age_effects_long.csv')
    m0 = L[L.metric == 'M0'].set_index('edge_id')
    sigdir = np.where(m0.q_MRI.lt(.05) & (m0.a_MRI > 0), 'convergent', np.where(m0.q_MRI.lt(.05) & (m0.a_MRI < 0), 'divergent', 'ns'))
    sigdir = pd.Series(sigdir, index=m0.index)
    top_c = m0[sigdir == 'convergent'].a_MRI.nlargest(5).index.tolist(); top_d = m0[sigdir == 'divergent'].a_MRI.nsmallest(5).index.tolist()
    sig_ed = matrix('PETMRI', 'ED').std(0, ddof=1)          # sigma_ED (PET/MRI E7) used for both cohorts
    res = dict(top5_convergent=top_c, top5_divergent=top_d, n_convergent=int((sigdir == 'convergent').sum()), n_divergent=int((sigdir == 'divergent').sum()))
    bands_long, bw_long, summ = [], [], []
    for co in ['PETMRI', 'PETCT']:
        s = subjects(co); X = comps(co)
        # (a) between / within
        bw = fixedsp(co, s, X, 'ED', ['C', 'WA', 'WB'], f'bw_{co}')
        tot = -bw.total / sig_ed; between = -2 * bw.C / sig_ed; within = (bw.WA + bw.WB) / sig_ed
        chk_bw = float(np.max(np.abs(tot - (between + within))))
        bw_long.append(pd.DataFrame(dict(cohort=co, edge_id=EDGE_ID, total=tot, between=between, within=within, within_A=bw.WA / sig_ed,
                                         within_B=bw.WB / sig_ed, between_share=between / tot, within_share=within / tot,
                                         sig_direction=sigdir.loc[EDGE_ID].values)))
        res[f'between_within_additivity_max_abs_{co}'] = chk_bw
        # (c) bands, all versions (point)
        for v in BAND_VERSIONS:
            b = fixedsp(co, s, X, 'ED', [f'{v}_low', f'{v}_mid', f'{v}_high'], f'bands_{v}_{co}')
            t, lo, mi, hi = -b.total / sig_ed, -b[f'{v}_low'] / sig_ed, -b[f'{v}_mid'] / sig_ed, -b[f'{v}_high'] / sig_ed
            res[f'band_additivity_max_abs_{v}_{co}'] = float(np.max(np.abs(t - lo - mi - hi)))
            bands_long.append(pd.DataFrame(dict(version=v, cohort=co, edge_id=EDGE_ID, total=t, low=lo, mid=mi, high=hi,
                                                low_share=np.where(np.abs(t) >= THR, lo / t, np.nan), sig_direction=sigdir.loc[EDGE_ID].values)))
        # bootstrap (main bands + between/within)
        s2 = s.copy(); s2['sex'] = np.where(s2.male.eq(1), 'M', 'F')
        tasks = {'bands': dict(type='fixedsp', total='ED', components=['main_low', 'main_mid', 'main_high']),
                 'bw': dict(type='fixedsp', total='ED', components=['C', 'WA', 'WB'])}
        boot(co, s2, X, f'boot_decomp_{co}', tasks, ['ED', 'main_low', 'main_mid', 'main_high', 'C', 'WA', 'WB'])
    BL = pd.concat(bands_long); BL.to_csv(D10 / 'band_contrasts_all_versions.csv', index=False)
    BW = pd.concat(bw_long); BW.to_csv(D9 / 'between_within.csv', index=False)
    # bootstrap summaries
    band_boot, sum_rows, bw_sum = [], [], []
    for co in ['PETMRI', 'PETCT']:
        d = RUN / 'logs' / 'rfit' / f'boot_decomp_{co}'
        bb = pd.read_csv(d / 'bands.csv')            # rep, col, total, main_low, main_mid, main_high (distance contrasts)
        reps = sorted(bb.rep.unique())
        tot = -bb.pivot(index='rep', columns='col', values='total').loc[reps].to_numpy() / sig_ed
        low = -bb.pivot(index='rep', columns='col', values='main_low').loc[reps].to_numpy() / sig_ed
        P = BL[(BL.version == 'main') & (BL.cohort == co)].set_index('edge_id').loc[EDGE_ID]
        lo_ci, hi_ci = np.nanquantile(tot, [.025, .975], axis=0)
        low_ci = np.nanquantile(low, [.025, .975], axis=0)
        band_boot.append(pd.DataFrame(dict(cohort=co, edge_id=EDGE_ID, total_ci_low=lo_ci, total_ci_high=hi_ci, low_ci_low=low_ci[0], low_ci_high=low_ci[1])))
        elig = np.abs(P.total.to_numpy()) >= THR
        cv = (P.sig_direction.to_numpy() == 'convergent') & elig; dv = (P.sig_direction.to_numpy() == 'divergent') & elig
        share = low / tot
        mc, md = np.nanmedian(P.low_share.to_numpy()[cv]), np.nanmedian(P.low_share.to_numpy()[dv])
        bd = np.nanmedian(share[:, cv], 1) - np.nanmedian(share[:, dv], 1)
        sum_rows.append(dict(cohort=co, low_share_convergent=mc, low_share_divergent=md, difference=mc - md, ci_low=ci(bd)[0], ci_high=ci(bd)[1],
                             n_convergent_edges=int(cv.sum()), n_divergent_edges=int(dv.sum()), B=len(reps),
                             role='test' if co == 'PETCT' else 'descriptive'))
        # between / within shares for top edges
        bwb = pd.read_csv(d / 'bw.csv')
        T = -bwb.pivot(index='rep', columns='col', values='total').to_numpy(); Wt = (bwb.pivot(index='rep', columns='col', values='WA') +
                                                                                    bwb.pivot(index='rep', columns='col', values='WB')).to_numpy()
        ws = Wt / T
        for grp, edges in [('top5_convergent', top_c), ('top5_divergent', top_d)]:
            ix = [EDGE_ID.index(e) for e in edges]
            pt = BW[(BW.cohort == co)].set_index('edge_id').loc[edges]
            bsh = np.nanmedian(ws[:, ix], 1)
            bw_sum.append(dict(cohort=co, group=grp, edges=';'.join(edges), median_within_share=float(np.median(pt.within_share)),
                               ci_low=ci(bsh)[0], ci_high=ci(bsh)[1], median_between_share=float(np.median(pt.between_share)),
                               mean_total=float(pt.total.mean()), mean_within=float(pt.within.mean()), mean_between=float(pt.between.mean())))
    BB = pd.concat(band_boot)
    BM = BL[BL.version == 'main'].merge(BB, on=['cohort', 'edge_id'])
    BM.to_csv(D10 / 'band_contrasts_main_with_ci.csv', index=False)
    pd.DataFrame(sum_rows).to_csv(D10 / 'band_low_share_summary.csv', index=False)
    pd.DataFrame(bw_sum).to_csv(D9 / 'between_within_summary.csv', index=False)
    # sensitivity summary (point) for all band versions
    sv = []
    for (v, co), g in BL.groupby(['version', 'cohort']):
        e = np.abs(g.total) >= THR
        sv.append(dict(version=v, cohort=co, low_share_convergent=float(np.nanmedian(g.low_share[e & g.sig_direction.eq('convergent')])),
                       low_share_divergent=float(np.nanmedian(g.low_share[e & g.sig_direction.eq('divergent')]))))
    pd.DataFrame(sv).assign(difference=lambda x: x.low_share_convergent - x.low_share_divergent).to_csv(D10 / 'band_sensitivity_summary.csv', index=False)
    # (b) location / shape: M5 vs M1 (own REML fits; ratio of raw distance-scale contrasts) + paired R5 bootstrap
    shp = []
    for co, col, cbo in [('PETMRI', 'a_raw_MRI', 'PETMRI'), ('PETCT', 'a_raw_CT', 'PETCT')]:
        f1, f5 = L[L.metric == 'M1'].set_index('edge_id').loc[EDGE_ID], L[L.metric == 'M5'].set_index('edge_id').loc[EDGE_ID]
        share = (f5[col] / f1[col]).to_numpy()
        sel = (sigdir.loc[EDGE_ID] != 'ns').to_numpy()
        b1 = pd.read_csv(AE / 'M1' / 'R5' / 'bootstrap_contrasts.csv.gz'); b5 = pd.read_csv(AE / 'M5' / 'R5' / 'bootstrap_contrasts.csv.gz')
        cols = [f'e{k}' for k in range(105)]
        g1 = b1[(b1.cohort == cbo) & (b1.what == 'contrast') & b1.valid.astype(str).eq('True')].set_index('rep')
        g5 = b5[(b5.cohort == cbo) & (b5.what == 'contrast') & b5.valid.astype(str).eq('True')].set_index('rep')
        rr = sorted(set(g1.index) & set(g5.index))[:CONFIG['n_boot_C3']]
        bs = np.nanmedian((g5.loc[rr, cols].to_numpy() / g1.loc[rr, cols].to_numpy())[:, sel], 1)
        a0 = m0['a_MRI' if co == 'PETMRI' else 'a_CT'].loc[EDGE_ID].to_numpy(); a5 = f5['a_MRI' if co == 'PETMRI' else 'a_CT'].to_numpy()
        shp.append(dict(cohort=co, spearman_full_vs_shape=spearman(a0, a5), shape_share_median=float(np.nanmedian(share[sel])),
                        shape_share_ci_low=ci(bs)[0], shape_share_ci_high=ci(bs)[1], n_edges=int(sel.sum()), B=len(rr)))
        res[f'shape_share_per_edge_{co}'] = dict(zip(EDGE_ID, share))
    pd.DataFrame(shp).to_csv(D9 / 'location_shape_summary.csv', index=False)
    f5 = L[L.metric == 'M5'].set_index('edge_id').loc[EDGE_ID]
    pd.DataFrame(dict(edge_id=EDGE_ID, a_full_MRI=m0.a_MRI.loc[EDGE_ID].values, a_shape_MRI=f5.a_MRI.values, a_full_CT=m0.a_CT.loc[EDGE_ID].values,
                      a_shape_CT=f5.a_CT.values, q_full_MRI=m0.q_MRI.loc[EDGE_ID].values, sig_direction=sigdir.loc[EDGE_ID].values,
                      shape_share_MRI=list(res['shape_share_per_edge_PETMRI'].values()), shape_share_CT=list(res['shape_share_per_edge_PETCT'].values()))
                 ).to_csv(D9 / 'location_shape_edges.csv', index=False)
    js(res, D9 / 'decomposition_checks.json')
    print(pd.DataFrame(sum_rows).round(3).to_string(), pd.DataFrame(bw_sum).round(3).to_string(), pd.DataFrame(shp).round(3).to_string(), sep='\n', flush=True)
    mark('06_decomposition', {k: v for k, v in res.items() if 'additivity' in k})
    assert all(v < CONFIG['tolerances']['band_contrast_abs'] for k, v in res.items() if 'additivity' in k), 'fixed-sp additivity failed'


if __name__ == '__main__':
    main()
