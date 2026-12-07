"""Analysis building blocks shared by the reproduction step and the re-runs."""
import sys
import shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from se_common import *  # noqa
import age_effects as linear          # noqa: E402  (frozen R2 data loader)
import organ_vulnerability as ov      # noqa: E402  (frozen mean_reference_energy)

KEYS = {'PETMRI': ('__suv', '__weight'), 'PETCT': ('__x', '__w')}   # verified in R3G 00_inputs


# ------------------------------------------------------------------------------------------- cohorts
def mri_table():
    d = pd.read_csv(S04 / 'analysis_subjects.csv', dtype={'PID': str, 'subject_key': str})
    d['is_ref'] = d.is_young_reference.astype(str).eq('True')
    return d[['PID', 'age', 'gender', 'BMI', 'is_ref']]


def ct_table():
    d = pd.read_csv(CT / '00_QC' / 'analysis_subjects.csv', dtype={'PID': str})
    d['is_ref'] = d.age.lt(45)
    d['scanner_GE'] = d.scanner.eq('Discovery MI').astype(int)
    return d[['PID', 'age', 'gender', 'BMI', 'is_ref', 'scanner', 'scanner_GE']]


def table(co):
    d = mri_table() if co == 'PETMRI' else ct_table()
    if PILOT and co == 'PETMRI':
        d = d[d.PID.isin(pilot_mri_pids())].reset_index(drop=True)
    return d


# ------------------------------------------------------------------------------------------- Figure 1 (R2 edge GAM)
def r2_data():
    d, Y, names, audit = linear.load_data(SRC)
    assert list(names) == NAMES and audit.included.all()
    if PILOT:
        keep = d.PID.isin(pilot_mri_pids()).to_numpy()
        d, Y = d[keep].reset_index(drop=True), Y[keep]
    return d, Y


def fig1_run(excl, out, endpoints=(41.0, 68.0)):
    """Same code path as age_effects_gam.fit_edges_gam (backend copy with optional fixed endpoints)."""
    out = Path(out)
    done = out / 'done.json'
    d, Y = r2_data()
    keep = ~d.PID.isin(excl).to_numpy()
    d, Y = d[keep].reset_index(drop=True), Y[keep]
    fp = hashlib.sha256(json.dumps([d.PID.tolist(), list(endpoints) if endpoints else None, sha(CODE / 'se_edge_gam_backend.R')]).encode()).hexdigest()
    if done.exists() and json.loads(done.read_text()).get('fp') == fp:
        return pd.read_csv(out / 'edge_age_effects_gam.csv')
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        d.to_csv(td / 'subjects.csv', index=False)
        pd.DataFrame(Y).to_csv(td / 'edges.csv', index=False)
        args = [td / 'subjects.csv', td / 'edges.csv', out.resolve(), 6] + (list(endpoints) if endpoints else [])
        run_r(CODE / 'se_edge_gam_backend.R', *args, log=out / 'R_fit.log')
    edges = pd.read_csv(out / 'gam_statistics.csv')
    edges.insert(1, 'roi_i', np.asarray(NAMES)[IU[0]]); edges.insert(2, 'roi_j', np.asarray(NAMES)[IU[1]])
    edges['n'] = len(d)
    valid = edges.status.eq('ok')
    edges['significant_age'] = valid & edges.q_age.lt(.05)
    edges['basis_check_flag'] = valid & edges.k_p.lt(.05) & edges.k_index.lt(1)
    edges.to_csv(out / 'edge_age_effects_gam.csv', index=False)
    d.to_csv(out / 'analysis_subjects.csv', index=False)
    (out / 'config.json').write_text(json.dumps(dict(
        settings=dict(model='connectivity ~ s(age, bs="cr", k=k) + male + BMI_centered', k=6, family='Gaussian identity', smoothing='REML',
                      fdr='BH over 105 overall age smooth tests; constant edges p=1',
                      contrast='(prediction at age_high - prediction at age_low) / sample SD(connectivity)',
                      endpoints=list(endpoints) if endpoints else 'sample P10/P90'),
        source=str(SRC), excluded=sorted(excl), n=len(d), backend='se_edge_gam_backend.R (copy of age_effects_gam_backend.R)',
        backend_sha256=sha(CODE / 'se_edge_gam_backend.R'), original_R2=str(R2)), indent=2, ensure_ascii=False))
    js(dict(fp=fp, n=len(d)), done)
    return edges


# ------------------------------------------------------------------------------------------- organ scores
def cache_path(co, pid):
    return (SRC / 'subjects' if co == 'PETMRI' else CT / 'subjects') / pid / 'compressed_K4000.npz'


def _load_dist(args):
    co, pid = args
    sx, sw = KEYS[co]
    with np.load(cache_path(co, pid)) as z:
        return {n: (z[n + sx].astype(float), z[n + sw].astype(float)) for n in NAMES}


def frozen_scores(co):
    if co == 'PETMRI':
        with np.load(S04 / 'organ_deviation.npz') as z:
            return pd.DataFrame(z['A'], columns=NAMES, index=z['PID'].astype(str))
    with np.load(CT / '02_network_scores' / 'organ_deviation.npz') as z:
        return pd.DataFrame(z['A'], columns=NAMES, index=z['PID'].astype(str))


def recompute_scores(co, d):
    """Exact mean_reference_energy for sample d (reference = d.is_ref); K=4000 caches reused."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        dists = list(ex.map(_load_dist, [(co, p) for p in d.PID], chunksize=8))
    idx = np.flatnonzero(d.is_ref.to_numpy())
    A = np.empty((len(d), 15))
    for j, n in enumerate(NAMES):
        A[:, j] = ov.mean_reference_energy([ov.distribution(*dd[n]) for dd in dists], idx)
    return pd.DataFrame(A, columns=NAMES, index=d.PID.to_numpy())


def scores(co, d, excl_ref):
    """Frozen scores when the reference set is unchanged; recomputed otherwise."""
    if not excl_ref:
        return frozen_scores(co).loc[d.PID]
    return recompute_scores(co, d)


# ------------------------------------------------------------------------------------------- Figure 2 (organ GAM + co-ageing)
def organ_gam(d, A, out, extra='none', contrast=None, seed=20260917):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cols = ['PID', 'age', 'gender', 'BMI'] + ([] if extra == 'none' else extra.split(','))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        d[cols].to_csv(td / 'subjects.csv', index=False)
        pd.DataFrame(np.asarray(A, float), columns=NAMES).to_csv(td / 'outcomes.csv', index=False)
        lo, hi = contrast if contrast else ('NA', 'NA')
        run_r(CODE / 'se_organ_gam.R', td / 'subjects.csv', td / 'outcomes.csv', out.resolve(), 6, lo, hi, seed, extra, log=out / 'R_fit.log')
    tab = pd.read_csv(out / 'organ_gam_statistics.csv')
    tab['q_age'] = oac.bh(tab.p_age)
    tab.to_csv(out / 'organ_gam_statistics.csv', index=False)
    return tab


def read_res(path, pids):
    t = pd.read_csv(path, dtype={'PID': str}).set_index('PID')
    return t.loc[list(pids), NAMES].to_numpy(float)


def coaging_run(co, excl, out, extra='none'):
    """Writes organ_gam_residuals.csv, organ_gam_predictions.csv, permutation_blocks.csv, trajectory_similarity_descriptive.csv
    (original coaging_<hash>/ formats) + Pearson/Spearman inference and summaries."""
    out = Path(out)
    d = table(co)
    d = d[~d.PID.isin(excl)].reset_index(drop=True)
    excl_ref = bool(set(excl) & set(table(co).PID[table(co).is_ref]))
    fp = hashlib.sha256(json.dumps([co, d.PID.tolist(), extra, CONFIG['fig2'], sha(CODE / 'se_organ_gam.R')], default=str).encode()).hexdigest()
    if (out / 'done.json').exists() and json.loads((out / 'done.json').read_text()).get('fp') == fp:
        return
    out.mkdir(parents=True, exist_ok=True)
    A = scores(co, d, excl_ref).to_numpy(float)
    nr = ~d.is_ref.to_numpy()
    cohort = d[nr].reset_index(drop=True)
    organ_gam(cohort, A[nr], out / 'gam_nonref', extra)
    organ_gam(d, A, out / 'gam_all', extra, contrast=(max(30., float(d.age.min())), min(70., float(d.age.max()))))                  # trajectories (Stage 04 style, full sample)
    shutil.copy(out / 'gam_nonref' / 'organ_gam_residuals.csv', out / 'organ_gam_residuals.csv')
    shutil.copy(out / 'gam_nonref' / 'organ_gam_predictions.csv', out / 'organ_gam_predictions.csv')
    pd.DataFrame(A, columns=NAMES).assign(PID=d.PID.values, is_ref=d.is_ref.values).to_csv(out / 'organ_scores.csv', index=False)
    cohort.to_csv(out / 'analysis_subjects.csv', index=False)
    E = read_res(out / 'organ_gam_residuals.csv', cohort.PID)
    tR, _ = coaging.trajectory_similarity(out / 'gam_all', np.array(NAMES))
    pd.DataFrame(tR, index=NAMES, columns=NAMES).to_csv(out / 'trajectory_similarity_descriptive.csv', index_label='roi')
    F = CONFIG['fig2']
    for m in ['pearson', 'spearman']:
        edges, R, blocks = infer(E, cohort, m, F['n_permutations'], F['n_bootstrap'], SEEDS[co])
        sub = out / m; sub.mkdir(exist_ok=True)
        edges.to_csv(sub / 'coaging_edges.csv', index=False)
        pd.DataFrame(R, index=NAMES, columns=NAMES).to_csv(sub / 'residual_correlation.csv', index_label='roi')
        pd.DataFrame(dict(median_r=median_boot(E, m, F['median_boot']['B'], F['median_boot']['seed']))).to_csv(sub / 'median_r_bootstrap.csv', index=False)
        if m == 'pearson':
            blocks.to_csv(out / 'permutation_blocks.csv', index=False)
            edges.to_csv(out / 'coaging_edges.csv', index=False)
            pd.DataFrame(R, index=NAMES, columns=NAMES).to_csv(out / 'residual_correlation.csv', index_label='roi')
    _, v1, val, _ = pca(E)
    js(dict(fp=fp, n_all=len(d), n_nonref=len(cohort), extra=extra, reference_changed=excl_ref, pc1_var_fraction=val[0] / val.sum(),
            pc1_loadings=dict(zip(NAMES, v1)), pc1_all_same_sign=bool((v1 > 0).all() or (v1 < 0).all())), out / 'done.json')
