"""Stage 02: Figure 1 (R2 edge age effects) on E7 and EX; endpoints fixed 41/68 (primary) and sample P10/P90 (sensitivity).
Comparison with the original R2 run and PET/CT cross-platform replication (a_CT from the original R5 Supp_S3)."""
import sys
import shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from se_lib import *  # noqa
from scipy import stats

TOP4 = {'spleen__pancreas', 'pancreas__skeletal_muscle', 'spleen__vertebrae', 'skeletal_muscle__vertebrae'}


def eid(t):
    return (t.roi_i + '__' + t.roi_j).tolist()


def summarize(t):
    t = t.assign(edge_id=eid(t))
    sig = t.status.eq('ok') & t.q_age.lt(.05)
    return dict(n=int(t.n.iloc[0]), n_sig=int(sig.sum()), n_convergent=int((sig & (t.delta_std > 0)).sum()),
                n_divergent=int((sig & (t.delta_std < 0)).sum()), sig_edges=set(t.edge_id[sig]),
                top4=t.reindex(t.delta_std.abs().sort_values(ascending=False).index).head(4)[['edge_id', 'delta_std', 'q_age']].to_dict('records'))


def organ_mean(t):
    return pd.Series({n: t[(t.roi_i == n) | (t.roi_j == n)].delta_std.mean() for n in NAMES})


def crossplatform(t, aCT, B, seed):
    t = t.assign(edge_id=eid(t)).set_index('edge_id').loc[aCT.index]
    rho, p = qap(t.delta_std.to_numpy(), aCT.to_numpy(), B, seed, one_sided=True)
    sig = t.status.eq('ok') & t.q_age.lt(.05)
    same = (np.sign(t.delta_std[sig]) == np.sign(aCT[sig])).sum()
    return dict(spearman_rho=rho, qap_p=p, same_sign=f'{int(same)}/{int(sig.sum())}', same_sign_n=int(same), n_sig=int(sig.sum()))


def compare(orig, new, aCT, label):
    o, n = orig.assign(edge_id=eid(orig)).set_index('edge_id'), new.assign(edge_id=eid(new)).set_index('edge_id')
    n = n.loc[o.index]
    dlt = n.delta_std - o.delta_std
    so, sn = summarize(orig), summarize(new)
    om, nm = organ_mean(orig), organ_mean(new)
    F = CONFIG['fig1']
    cpo, cpn = crossplatform(orig, aCT, F['qap_n'], F['qap_seed']), crossplatform(new, aCT, F['qap_n'], F['qap_seed'])
    top_new = {r['edge_id'] for r in sn['top4']}
    res = dict(sample=label, n_orig=so['n'], n_new=sn['n'],
               spearman_delta=stats.spearmanr(o.delta_std, n.delta_std).statistic, pearson_delta=stats.pearsonr(o.delta_std, n.delta_std).statistic,
               max_abs_change=float(dlt.abs().max()), median_abs_change=float(dlt.abs().median()),
               sig_orig=f"{so['n_convergent']}/{so['n_divergent']}", sig_new=f"{sn['n_convergent']}/{sn['n_divergent']}",
               n_sig_orig=so['n_sig'], n_sig_new=sn['n_sig'], new_sig_edges=sorted(sn['sig_edges'] - so['sig_edges']),
               lost_sig_edges=sorted(so['sig_edges'] - sn['sig_edges']), top4_new=sn['top4'], top4_unchanged=top_new == TOP4,
               organ_rank_spearman=stats.spearmanr(om, nm).statistic,
               organ_order_orig=';'.join(om.sort_values(ascending=False).index), organ_order_new=';'.join(nm.sort_values(ascending=False).index),
               crossplatform_orig=cpo, crossplatform_new=cpn, crossplatform_rho_change=cpn['spearman_rho'] - cpo['spearman_rho'])
    res['decision_unchanged'] = bool(res['spearman_delta'] >= .95 and res['top4_unchanged'] and abs(res['crossplatform_rho_change']) < .05)
    edge = pd.DataFrame(dict(edge_id=o.index, delta_orig=o.delta_std.values, delta_new=n.delta_std.values, change=dlt.values,
                             q_orig=o.q_age.values, q_new=n.q_age.values, a_CT=aCT.loc[o.index].values))
    organs = pd.DataFrame(dict(organ=NAMES, mean_delta_orig=om.values, mean_delta_new=nm.values,
                               rank_orig=om.rank(ascending=False).values, rank_new=nm.rank(ascending=False).values))
    return res, edge, organs


def main():
    ensure_dirs()
    out = RUN / '02_fig1_edge_gam'
    orig = pd.read_csv(R2 / 'edge_age_effects_gam.csv')
    if PILOT:   # pilot: compare against the pilot-sample original refit
        orig = fig1_run(set(), RUN / '00_reproduce' / 'fig1_orig_fixed_41_68', (41.0, 68.0))
    aCT = pd.read_csv(R5_RUN / '08_source_data' / 'Supp_S3_age_axis.csv').set_index('edge_id').a_CT
    allres = {}
    for S in ['E7', 'EX']:
        excl = exclusion(S)['PETMRI']
        t = fig1_run(excl, out / S, (41.0, 68.0))
        tq = fig1_run(excl, out / S / 'sensitivity_sample_P10_P90', None)
        res, edge, organs = compare(orig, t, aCT, S)
        resq, _, _ = compare(orig, tq, aCT, S + '_sample_quantile_endpoints')
        res['sample_quantile_endpoints'] = dict(endpoints=[float(tq.age_low.iloc[0]), float(tq.age_high.iloc[0])],
                                                spearman_delta=resq['spearman_delta'], max_abs_change=resq['max_abs_change'],
                                                sig_new=resq['sig_new'], crossplatform_rho=resq['crossplatform_new']['spearman_rho'],
                                                spearman_vs_fixed=stats.spearmanr(t.delta_std, tq.delta_std).statistic)
        edge.assign(abs_change=edge.change.abs()).sort_values('abs_change', ascending=False).to_csv(out / f'{S}_edge_comparison.csv', index=False)
        organs.to_csv(out / f'{S}_organ_comparison.csv', index=False)
        res['top10_changed'] = edge.assign(a=edge.change.abs()).nlargest(10, 'a')[['edge_id', 'delta_orig', 'delta_new', 'change']].to_dict('records')
        allres[S] = res
        print(S, {k: res[k] for k in ['n_new', 'spearman_delta', 'max_abs_change', 'sig_new', 'top4_unchanged', 'crossplatform_rho_change', 'decision_unchanged']}, flush=True)
    js(allres, out / 'fig1_comparison.json')
    # source data (original formats) for the local Figure 1 script
    sd = RUN / '07_source_data' / 'fig1' / 'E7'; sd.mkdir(parents=True, exist_ok=True)
    for f in ['edge_age_effects_gam.csv', 'gam_predictions.csv', 'gam_adjusted_points.csv', 'config.json']:
        shutil.copy(out / 'E7' / f, sd / f)


if __name__ == '__main__':
    main()
