"""Stage 05: mediation of edge age contrasts by organ fat indices (main: smooth, erosion 1, bootstrap) + sensitivities (point)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r8_lib import *  # noqa

D5 = RUN / '05_mediation'
MED = {'PETMRI': 'dixon_ff', 'PETCT': 'ct_fat_index'}


def edge_spec(co, edges, form='smooth', use='both', drop=()):
    rows = []
    M = mediator(co)
    for e in edges:
        a, b = e.split('__')
        fi = a if (M[a].notna().any() and a not in drop and use in ('both', 'i')) else None
        fj = b if (M[b].notna().any() and b not in drop and use in ('both', 'j')) else None
        rows.append(dict(edge=e, wcol=e, fi=fi, fj=fj, form=form))
    return rows


def run(co, tag, edges, version='e1', form='smooth', use='both', drop=(), B=0):
    d = D5 / co / tag; d.mkdir(parents=True, exist_ok=True)
    if (d / 'point.csv').exists() and (B == 0 or (d / 'boot.csv.gz').exists()):
        return d
    pd.DataFrame(edges_W(co), columns=EDGE_ID).assign(PID=subjects(co).PID.values)[['PID'] + EDGE_ID].to_csv(d / 'W.csv', index=False)
    mediator(co, version).to_csv(d / 'F.csv', index=False)
    E = edge_spec(co, edges, form, use, drop)
    if not any(r['fi'] or r['fj'] for r in E):
        return None
    spec = dict(mode='mediation', cohort=co, subjects=cov_csv(co, d / 'subjects.csv'), W=str(d / 'W.csv'), F=str(d / 'F.csv'), rhs=co, bmi_mean=bmi_mean(),
                edges=[{k: (v if v is not None else 'NA') for k, v in r.items()} for r in E], B=B, seed=CONFIG['mediation']['seed'],
                out=str(d / 'point.csv'), out_boot=str(d / 'boot.csv.gz'))
    # JSON 'NA' strings -> R NA
    for r in spec['edges']:
        for k in ('fi', 'fj'):
            if r[k] == 'NA':
                r[k] = None
    rfit(spec, f'med_{co}_{tag}')
    return d


def summarise(co, d, sig, groups):
    p = pd.read_csv(d / 'point.csv')
    s_ = pd.Series(sig, index=EDGE_ID).loc[p.edge].to_numpy()
    p['a_total'] = p.total / s_; p['a_adj'] = p.adj / s_; p['a_total_fullsample'] = p.total_fullsample / s_
    p['proportion_raw'] = (p.total - p.adj) / p.total
    b = pd.read_csv(d / 'boot.csv.gz') if (d / 'boot.csv.gz').exists() else None
    p['group'] = groups.loc[p.edge].values
    if b is not None:
        T = b.pivot(index='rep', columns='edge', values='total')[p.edge]; A = b.pivot(index='rep', columns='edge', values='adj')[p.edge]
        S = pd.Series(s_, index=p.edge.values)
        tq = (T / S).quantile([.025, .975]); aq = (A / S).quantile([.025, .975]); P = (T - A) / T
        pq = P.quantile([.025, .975]); dq = ((T - A) / S).quantile([.025, .975])
        p['a_total_ci_low'], p['a_total_ci_high'] = tq.iloc[0].values, tq.iloc[1].values
        p['a_adj_ci_low'], p['a_adj_ci_high'] = aq.iloc[0].values, aq.iloc[1].values
        p['diff'] = (p.total - p.adj) / s_; p['diff_ci_low'], p['diff_ci_high'] = dq.iloc[0].values, dq.iloc[1].values
        elig = (p.a_total_ci_low > 0) | (p.a_total_ci_high < 0)
        p['total_ci_excludes_0'] = elig.values
        p['proportion'] = np.where(elig, p.proportion_raw, np.nan)
        p['prop_ci_low'] = np.where(elig, pq.iloc[0].values, np.nan); p['prop_ci_high'] = np.where(elig, pq.iloc[1].values, np.nan)
        p['B'] = len(T)
        # summary: Figure 1 convergent vs divergent, eligible in this cohort
        cv = ((p.group == 'convergent') & elig).values; dv = ((p.group == 'divergent') & elig).values
        mc, md = np.nanmedian(p.proportion_raw[cv]), np.nanmedian(p.proportion_raw[dv])
        bd = np.nanmedian(P.values[:, cv], 1) - np.nanmedian(P.values[:, dv], 1)
        summ = dict(cohort=co, mediator=MED[co], prop_convergent_median=mc, prop_divergent_median=md, difference=mc - md, ci_low=ci(bd)[0],
                    ci_high=ci(bd)[1], n_convergent=int(cv.sum()), n_divergent=int(dv.sum()), B=len(T))
    else:
        summ = None
        p['proportion'] = p.proportion_raw
    return p, summ


def main():
    ensure_dirs()
    sig = sigma(); groups = fig1_groups()
    B = CONFIG['mediation']['B']
    allp, summ, sens = [], [], []
    for co in ['PETMRI', 'PETCT']:
        d = run(co, 'main', EDGE_ID, B=B)
        p, s_ = summarise(co, d, sig, groups); p['cohort'] = co; p['mediator'] = MED[co]
        allp.append(p); summ.append(s_)
        variants = [('linear', dict(form='linear')), ('only_i', dict(use='i')), ('only_j', dict(use='j')), ('erosion0', dict(version='e0')),
                    ('erosion2', dict(version='e2'))]
        if co == 'PETCT':
            variants += [('no_vertebrae', dict(drop=('vertebrae',))), ('liver_minus_spleen', dict(version='liverminusspleen'))]
        for tag, kw in variants:
            dd = run(co, tag, KEY6, **kw)
            if dd is None:
                continue
            q, _ = summarise(co, dd, sig, groups)
            q['cohort'] = co; q['variant'] = tag; sens.append(q)
    P = pd.concat(allp); P.to_csv(D5 / 'mediation_105_edges.csv', index=False)
    P[P.edge.isin(KEY6)].to_csv(D5 / 'mediation_key6.csv', index=False)
    pd.DataFrame(summ).to_csv(D5 / 'mediation_summary.csv', index=False)
    S = pd.concat(sens); S.to_csv(D5 / 'mediation_sensitivity_key6.csv', index=False)
    # a paths (age contrasts of the mediators)
    fc = pd.read_csv(RUN / '04_fat_descriptives' / 'fat_index_contrasts.csv')
    fc.to_csv(D5 / 'a_paths_fat_index_contrasts.csv', index=False)
    print(P[P.edge.isin(KEY6)][['cohort', 'edge', 'n', 'a_total', 'a_adj', 'proportion', 'prop_ci_low', 'prop_ci_high', 'b_i', 'b_j']].round(3).to_string(),
          pd.DataFrame(summ).round(3).to_string(), sep='\n', flush=True)
    mark('05_mediation')


if __name__ == '__main__':
    main()
