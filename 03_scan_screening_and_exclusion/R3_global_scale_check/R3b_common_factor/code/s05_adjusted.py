"""Stage 05: co-ageing after technical adjustment (Figure 2 b2).
Organ GAMs are REFIT with technical covariates (b_gam.R), residual correlations re-inferred (Pearson & Spearman,
frozen permutation/bootstrap scheme), compared with T0 and across platforms."""
import sys
import subprocess
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from b_common import *  # noqa
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

T1 = 'logm'
T2 = "log_dose_kg + s(uptake_min, bs = 'cr', k = 4) + glucose + s(scan_date_days, bs = 'cr', k = 4)"
T2_NOGLU = "log_dose_kg + s(uptake_min, bs = 'cr', k = 4) + s(scan_date_days, bs = 'cr', k = 4)"
EXTRA = {'T0': 'none', 'T1': T1, 'T2': T2, 'T3': T1 + ' + ' + T2, 'T4': T1 + ' + ' + T2,
         'T0_noglucose': 'none', 'T3_noglucose': T1 + ' + ' + T2_NOGLU}
NEED = {'full': ['logm', 'log_dose_kg', 'uptake_min', 'glucose', 'scan_date_days'], 'noglucose': ['logm', 'log_dose_kg', 'uptake_min', 'scan_date_days']}
OUTD = RUN / '05_adjusted_coaging'


def versions_for(co):
    t = tech(co)
    v = list(VERSIONS)
    if t.glucose.isna().mean() > CONFIG['glucose_missing_threshold']:
        v += ['T0_noglucose', 'T3_noglucose']
    return v


def tech(co):
    d = cohort(co)
    t = pd.read_csv(RUN / '02_tech_covariates' / f'tech_covariates_{co}.csv', dtype={'PID': str}).set_index('PID').loc[d.PID].reset_index()
    return t


def sample(co, v):
    t = tech(co)
    need = NEED['noglucose' if v.endswith('noglucose') else 'full']
    keep = t[need].notna().all(1) & np.isfinite(t[need].to_numpy(float)).all(1)
    if v == 'T4':
        ext = set(pd.read_csv(RUN / '03_extreme_scans' / f'extreme_primary_PIDs_{co}.csv', dtype={'PID': str}).PID)
        keep &= ~t.PID.isin(ext)
    return t[keep].reset_index(drop=True)


def gam_job(co, v):
    out = OUTD / co / v / 'gam'
    s = sample(co, v)
    A = organ_scores(co, s.PID)
    fp = hashlib.sha256(np.ascontiguousarray(A).tobytes() + json.dumps([s.PID.tolist(), EXTRA[v], s[NEED['full'][:2]].round(12).values.tolist()]).encode()).hexdigest()
    done = out / 'done.json'
    if done.exists() and json.loads(done.read_text()).get('fp') == fp:
        return co, v, 'cached'
    out.mkdir(parents=True, exist_ok=True)
    cols = ['PID', 'age', 'gender', 'BMI'] + NEED['full']
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        s[cols].to_csv(td / 'subjects.csv', index=False)
        pd.DataFrame(A, columns=NAMES).to_csv(td / 'outcomes.csv', index=False)
        p = subprocess.run([RSCRIPT, str(CODE / 'b_gam.R'), str(td / 'subjects.csv'), str(td / 'outcomes.csv'), str(out), EXTRA[v], '6'],
                           text=True, capture_output=True)
        (out / 'R_fit.log').write_text(p.stdout + '\n' + p.stderr)
        if p.returncode:
            raise RuntimeError(f'{co} {v} GAM failed: ' + p.stderr[-3000:])
    s[['PID'] + ['age', 'gender', 'BMI'] + NEED['full']].to_csv(out / 'analysis_subjects.csv', index=False)
    js(dict(fp=fp, n=len(s)), done)
    return co, v, 'ok'


def residuals(co, v):
    if v == 'T5':
        s = pd.read_csv(OUTD / co / 'T3' / 'gam' / 'analysis_subjects.csv', dtype={'PID': str})
        E = read_rows(OUTD / co / 'T3' / 'gam' / 'organ_gam_residuals.csv', s.PID)
        Z, v1, val, sc = pca(E)
        return s, Z - np.outer(sc, v1), dict(pc1_var_fraction=val[0] / val.sum(), loadings=v1.tolist())
    s = pd.read_csv(OUTD / co / v / 'gam' / 'analysis_subjects.csv', dtype={'PID': str})
    return s, read_rows(OUTD / co / v / 'gam' / 'organ_gam_residuals.csv', s.PID), {}


def infer_job(co, v, m):
    out = OUTD / co / v / m
    s, E, extra = residuals(co, v)
    n_p, n_b = CONFIG['inference']['n_permutations'], CONFIG['inference']['n_bootstrap']
    fp = hashlib.sha256(np.ascontiguousarray(E).tobytes() + json.dumps([v, m, n_p, n_b, SEEDS[co]]).encode()).hexdigest()
    if (out / 'done.json').exists() and json.loads((out / 'done.json').read_text()).get('fp') == fp:
        return co, v, m, 'cached'
    out.mkdir(parents=True, exist_ok=True)
    edges, R, blocks = infer(E, s, m, n_p, n_b, SEEDS[co])
    edges.to_csv(out / 'coaging_edges.csv', index=False)
    pd.DataFrame(R, index=NAMES, columns=NAMES).to_csv(out / 'residual_correlation.csv', index_label='roi')
    blocks.to_csv(out / 'permutation_blocks.csv', index=False)
    mb = median_boot(E, m, CONFIG['median_boot']['B'], CONFIG['median_boot']['seed'])
    pd.DataFrame(dict(median_r=mb)).to_csv(out / 'median_r_bootstrap.csv', index=False)
    js(dict(fp=fp, n=len(E), **extra), out / 'done.json')
    return co, v, m, 'ok'


def concordance(x, y, seed, B):
    """R3G/petct_statistics concordance (Spearman, QAP P with synchronous organ permutation, direction agreement)."""
    from scipy import stats
    rng = np.random.default_rng(seed)
    rho = stats.spearmanr(x, y).statistic
    mat = np.zeros((15, 15)); mat[IU] = y; mat += mat.T
    perms = [stats.spearmanr(x, mat[np.ix_(q, q)][IU]).statistic for q in (rng.permutation(15) for _ in range(B))]
    same = np.sign(x) == np.sign(y)
    return dict(crossplatform_rho=rho, crossplatform_qap_p=(1 + np.sum(np.abs(perms) >= abs(rho))) / (B + 1),
                crossplatform_direction=same.mean(), crossplatform_direction_n=int(same.sum()))


def metrics():
    from scipy import stats
    B, seed = CONFIG['qap']['n_perm'], CONFIG['qap']['seed']
    rows, nodes, allpairs = [], [], []
    e = {}
    traj = {co: coaging.trajectory_similarity(AGE / 'R3_global_scale_check' / 'runs' / '最终' / '04_gam_residuals' / co / 'V0' / 'all', np.array(NAMES))[0][IU]
            for co in COHORTS}
    for co in COHORTS:
        for v in versions_for(co):
            for m in METHODS:
                e[co, v, m] = pd.read_csv(OUTD / co / v / m / 'coaging_edges.csv')
    for co in COHORTS:
        for v in versions_for(co):
            base = 'T0_noglucose' if v.endswith('noglucose') else 'T0'
            for m in METHODS:
                ed = e[co, v, m]; r = ed.r.to_numpy(); r0 = e[co, base, m].r.to_numpy()
                mb = pd.read_csv(OUTD / co / v / m / 'median_r_bootstrap.csv').median_r
                rho, p = qap(r, r0, B, seed) if v != base else (1.0, np.nan)
                part = {n: ed[(ed.roi_i == n) | (ed.roi_j == n)].r.mean() for n in NAMES}
                rk = pd.Series(part).rank(ascending=False, method='min')
                kl = ed[(ed.roi_i == 'kidney') & (ed.roi_j == 'liver') | (ed.roi_i == 'liver') & (ed.roi_j == 'kidney')].r.iloc[0]
                row = dict(cohort=co, version=v, method=m, n=int(ed.n.iloc[0]), median_r=np.median(r), median_r_boot_low=np.quantile(mb, .025),
                           median_r_boot_high=np.quantile(mb, .975), q25=np.percentile(r, 25), q75=np.percentile(r, 75), min_r=r.min(), max_r=r.max(),
                           n_positive=int((r > 0).sum()), n_q05=int(ed.significant.sum()), n_q05_positive=int((ed.significant & (ed.r > 0)).sum()),
                           n_q05_negative=int((ed.significant & (ed.r < 0)).sum()), baseline=base,
                           relative_median_vs_T0=np.median(r) / np.median(r0), spearman_vs_T0=rho, qap_p_vs_T0=p,
                           kidney_liver_r=kl, rank_kidney=int(rk['kidney']), rank_liver=int(rk['liver']), rank_pancreas=int(rk['pancreas']),
                           top3=';'.join(rk.sort_values().index[:3]), trajectory_vs_residual_spearman=coaging.descriptive_spearman(traj[co], r))
                if v == 'T4':
                    r3 = e[co, 'T3', m].r.to_numpy()
                    rr, pp = qap(r, r3, B, seed)
                    row.update(spearman_vs_T3=rr, qap_p_vs_T3=pp, median_change_vs_T3_rel=(np.median(r) - np.median(r3)) / np.median(r3))
                if v == 'T5':
                    row['pc1_var_fraction_T3'] = json.loads((OUTD / co / 'T5' / m / 'done.json').read_text()).get('pc1_var_fraction')
                rows.append(row)
                for n in NAMES:
                    nodes.append(dict(cohort=co, version=v, method=m, organ=n, mean_r=part[n], rank=int(rk[n])))
                allpairs.append(ed.assign(cohort=co, version=v, method=m, r_T0=r0))
    met = pd.DataFrame(rows)
    cp = []
    for v in VERSIONS:
        for m in METHODS:
            c_ = concordance(e['PETMRI', v, m].r.to_numpy(), e['PETCT', v, m].r.to_numpy(), SEEDS['PETCT'], B)
            cp.append(dict(version=v, method=m, **c_))
    if 'T3_noglucose' in versions_for('PETCT'):
        for m in METHODS:   # PET/CT without glucose vs PET/MRI primary T3
            c_ = concordance(e['PETMRI', 'T3', m].r.to_numpy(), e['PETCT', 'T3_noglucose', m].r.to_numpy(), SEEDS['PETCT'], B)
            cp.append(dict(version='T3_noglucose', method=m, note='PET/MRI T3 vs PET/CT T3_noglucose', **c_))
    cp = pd.DataFrame(cp)
    met = met.merge(cp[['version', 'method', 'crossplatform_rho', 'crossplatform_qap_p', 'crossplatform_direction']], on=['version', 'method'], how='left')
    met.to_csv(OUTD / 'version_metrics.csv', index=False)
    cp.to_csv(RUN / '06_petct' / 'crossplatform_concordance.csv', index=False)
    pd.DataFrame(nodes).to_csv(OUTD / 'organ_participation.csv', index=False)
    pd.concat(allpairs).to_csv(OUTD / 'edges_all_versions.csv', index=False)
    # fixed-format Figure 2 b2 exports
    for (co, v, m), ed in e.items():
        ed.rename(columns={'roi_i': 'o1', 'roi_j': 'o2', 'p_permutation': 'p_perm', 'q_fdr': 'q'})[['o1', 'o2', 'r', 'ci_low', 'ci_high', 'p_perm', 'q', 'n']] \
            .to_csv(RUN / '08_source_data' / f'fig2_b2_pairs_{co}_{v}_{m}.csv', index=False)
    # GAM term summaries (EDF of technical smooths etc.)
    terms = []
    for co in COHORTS:
        for v in versions_for(co):
            if v == 'T5':
                continue
            tt = pd.read_csv(OUTD / co / v / 'gam' / 'organ_gam_terms.csv').assign(cohort=co, version=v)
            terms.append(tt)
    pd.concat(terms).to_csv(OUTD / 'gam_terms_all_versions.csv', index=False)
    classify(met, cp)
    print(met[['cohort', 'version', 'method', 'n', 'median_r', 'relative_median_vs_T0', 'spearman_vs_T0', 'qap_p_vs_T0', 'n_positive', 'n_q05', 'crossplatform_rho']].round(3).to_string(), flush=True)


def classify(met, cp):
    """§7 rules, pre-locked in CONFIG['classification']; every applicable rule is reported."""
    reg = pd.read_csv(RUN / '04_common_component' / 'technical_regression.csv')
    res = {}
    for co in COHORTS:
        for m in METHODS:
            g = met[(met.cohort == co) & (met.method == m)].set_index('version')
            rel = g.relative_median_vs_T0
            struct = bool(g.loc['T3', 'spearman_vs_T0'] > 0 and g.loc['T3', 'qap_p_vs_T0'] < .05)
            c_ = cp[(cp.version == 'T3') & (cp.method == m)].iloc[0]
            repl = bool(c_.crossplatform_rho > 0 and c_.crossplatform_qap_p < .05)
            r2 = reg[(reg.cohort == co) & (reg.version == 'all') & (reg.score == 'pc1_score') & (reg.model == 'technical_measured_only') & (reg.term == '(model)')].R2.iloc[0]
            t4 = g.loc['T4']
            cn = cp[(cp.version == 'T3_noglucose') & (cp.method == m)]
            repl_ng = bool(cn.crossplatform_rho.iloc[0] > 0 and cn.crossplatform_qap_p.iloc[0] < .05) if len(cn) else None
            crit = dict(rel_T1=rel['T1'], rel_T2=rel['T2'], rel_T3=rel['T3'], rel_T4=rel['T4'], T3_structure=struct, T3_replication=repl,
                        R2_PC1_measured_technical=r2,
                        T4_vs_T3_median_change_rel=t4.median_change_vs_T3_rel, T4_vs_T3_spearman=t4.spearman_vs_T3,
                        T3_replication_vs_PETCT_T3_noglucose_descriptive=repl_ng)
            applies = []
            if rel['T2'] >= .75 and rel['T3'] >= .75 and struct and repl and r2 < .10:
                applies.append('biological: common component mainly a biological whole-body signal')
            if rel['T1'] < .75 and rel['T2'] >= .75:
                applies.append('m_bound: tied to global uptake level, not to measured technical factors')
            if rel['T2'] < .5 or rel['T3'] < .5 or not struct:
                applies.append('technical: co-ageing mainly technical')
            if abs(t4.median_change_vs_T3_rel) > .25 or t4.spearman_vs_T3 < .8:
                applies.append('extreme_driven: a few extreme scans drive the result')
            if not applies:
                applies.append('none of the pre-specified patterns: report criteria individually')
            res[f'{co}_{m}'] = dict(criteria=crit, applies=applies, primary=(co == 'PETMRI' and m == 'spearman'))
    js(res, OUTD / 'classification.json')


def main():
    ensure_dirs()
    jobs = [(co, v) for co in COHORTS for v in versions_for(co) if v != 'T5']
    with ThreadPoolExecutor(max_workers=min(WORKERS, len(jobs))) as ex:   # one single-threaded Rscript per job
        for r in ex.map(lambda a: gam_job(*a), jobs):
            print('GAM', r, flush=True)
    for co in COHORTS:   # sample sizes
        rows = [dict(cohort=co, version=v, n=len(sample(co, v)) if v != 'T5' else len(sample(co, 'T3'))) for v in versions_for(co)]
        pd.DataFrame(rows).to_csv(OUTD / f'sample_sizes_{co}.csv', index=False)
    ij = [(co, v, m) for co in COHORTS for v in versions_for(co) for m in METHODS]
    with ProcessPoolExecutor(max_workers=min(WORKERS, len(ij))) as ex:
        for r in ex.map(infer_job, *zip(*ij)):
            print('inference', r, flush=True)
    metrics()


if __name__ == '__main__':
    main()
