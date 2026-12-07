"""Wrappers: edge GAM backend (R2 copy), per-metric R5 runs (frozen R5 code), generic R GAM engine, metric matrices."""
import sys
import shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r7_common import *  # noqa

R5C = CODE / 'R5'
R5_STAGES = [('axis', 'fit_R5_edges.R', ['axis']), ('edges', 'fit_R5_edges.R', ['edges']), ('qap', 'run_R5_qap.R', []),
             ('boot_main', 'bootstrap_R5.R', ['run', 'main']), ('boot_summary', 'bootstrap_R5.R', ['summarize'])]
R5_SUBDIRS = ['00_QC', '01_inputs', '02_age_axis', '03_edge_effects', '04_projection', '05_bootstrap', '06_sensitivity', 'logs']


def write_csv_exact(df, f):
    df.to_csv(f, index=False, float_format=None)


def edge_gam(s, Y, out, endpoints=(41.0, 68.0)):
    """R2 backend copy (s(age,cr,6)+male+BMI_c, REML, fixed 41/68). Y (n, 105) similarity values."""
    out = Path(out)
    fp = hashlib.sha256(np.ascontiguousarray(Y).tobytes() + json.dumps([s.PID.tolist(), list(endpoints), sha(CODE / 'r7_edge_gam_backend.R')]).encode()).hexdigest()
    if (out / 'done.json').exists() and rjs(out / 'done.json').get('fp') == fp:
        return pd.read_csv(out / 'edge_age_effects_gam.csv')
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        s[['PID', 'age', 'gender', 'BMI']].to_csv(td / 'subjects.csv', index=False)
        pd.DataFrame(Y, columns=EDGE_ID).to_csv(td / 'edges.csv', index=False)
        run_r(CODE / 'r7_edge_gam_backend.R', td / 'subjects.csv', td / 'edges.csv', out.resolve(), 6, *endpoints, log=out / 'R_fit.log')
    t = pd.read_csv(out / 'gam_statistics.csv')
    t.insert(1, 'edge_id', EDGE_ID)
    t['n'] = len(s)
    t.to_csv(out / 'edge_age_effects_gam.csv', index=False)
    s[['PID', 'age', 'gender', 'BMI']].to_csv(out / 'analysis_subjects.csv', index=False)
    js(dict(model='y ~ s(age, bs="cr", k=6) + male + BMI_centered', family='Gaussian identity', smoothing='REML', endpoints=list(endpoints),
            contrast='(f(68) - f(41)) / sample SD', backend='r7_edge_gam_backend.R (copy of age_effects_gam_backend.R, fixed endpoints)',
            n=len(s)), out / 'config.json')
    js(dict(fp=fp, n=len(s)), out / 'done.json')
    return t


def r5_run(metric, Wm, Wc, rd, r2dir, stages=None):
    """Per-metric R5 run directory: original E7 R5 inputs with W replaced by the metric (W_SUL placeholders = same matrix,
    never used because no SUL branch is run). Stages run with the frozen R5 scripts."""
    rd = Path(rd)
    for d in R5_SUBDIRS:
        (rd / d).mkdir(parents=True, exist_ok=True)
    src = SENS / '03_R5' / 'E7' / '01_inputs'
    sm, sc = subjects('PETMRI'), subjects('PETCT')
    i = rd / '01_inputs'
    for f, co, t in [('subjects_PETMRI.csv', 'PETMRI', sm), ('subjects_PETCT.csv', 'PETCT', sc)]:
        o = pd.read_csv(src / f, dtype=str)
        o = o.set_index('PID').loc[t.PID].reset_index()        # raw text rows (byte-identical values)
        o.to_csv(i / f, index=False)
    shutil.copy(src / 'edges.csv', i / 'edges.csv')
    for f, t, W in [('W_PETMRI.csv', sm, Wm), ('W_PETCT.csv', sc, Wc), ('W_SUL_PETMRI.csv', sm, Wm), ('W_SUL_PETCT.csv', sc, Wc)]:
        pd.DataFrame(W, columns=EDGE_ID).assign(PID=t.PID.values)[['PID'] + EDGE_ID].to_csv(i / f, index=False)
    cfg = json.loads((src / 'config_locked_resolved.json').read_text())
    cfg['paths']['disc_R2_dir_abs'] = str(Path(r2dir).resolve())
    cfg['R7'] = dict(metric=metric, label=METRICS.get(metric, (metric,))[0], note='W_* = metric similarity values; W_SUL_* placeholders (unused)')
    cfg['bootstrap']['B_main'] = CONFIG['r5_bootstrap_B']
    if PILOT:
        cfg['bootstrap']['batch_size'] = 20; cfg['qap']['n_perm'] = 199; cfg['bootstrap']['min_stratum_n'] = 3
    (i / 'config_locked_resolved.json').write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    env = {'R5_WORKERS': str(WORKERS)}
    for name, script, args in R5_STAGES:
        if stages and name not in stages:
            continue
        mk = rd / 'logs' / f'{name}.done'
        if mk.exists():
            continue
        p = subprocess.run([RSCRIPT, str(R5C / script), str(rd), *args], text=True, capture_output=True, env={**os.environ, **env})
        (rd / 'logs' / f'{name}.log').write_text(p.stdout + '\n' + p.stderr)
        if p.returncode:
            raise RuntimeError(f'R5 {metric} {name} failed: ' + p.stderr[-3000:])
        mk.write_text('ok')


def rfit(spec, tag):
    """Run r7_fit.R with a JSON spec (paths are strings)."""
    d = RUN / 'logs' / 'rfit'; d.mkdir(parents=True, exist_ok=True)
    f = d / f'{tag}.json'
    js(spec, f)
    run_r(CODE / 'r7_fit.R', f, log=d / f'{tag}.log', env={'R7_WORKERS': str(WORKERS)})


def tmpcsv(arr, cols, f):
    pd.DataFrame(np.asarray(arr, float), columns=cols).to_csv(f, index=False)
    return str(f)


def subj_csv(s, f):
    cols = [c for c in ['PID', 'age', 'male', 'BMI', 'scanner', 'gender', 'sex'] if c in s]
    s[cols].to_csv(f, index=False)
    return str(f)


# ------------------------------------------------------------------------------------------------ metric matrices
def matrix(co, key, ses=None):
    """Stacked per-subject cache values (rows = subjects in analysis order)."""
    f = RUN / '02_metrics' / 'matrices' / f'{co}{"_" + ses if ses else ""}__{key}.npy'
    if f.exists():
        return np.load(f)
    s = subjects(co)
    arr = []
    for pid in s.PID:
        with np.load(RUN / '02_metrics' / 'cache' / co / (pid + (f'__{ses}' if ses else '') + '.npz')) as z:
            arr.append(z[key])
    a = np.array(arr)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, a)
    return a


def bmi_mean(sample='E7'):
    s = subjects('PETMRI')
    if sample == 'EX':
        s = s[~s.in_EX]
    return float(s.BMI.mean())


def stats_rhs(co):
    return 'PETMRI' if co == 'PETMRI' else 'PETCT'


def contrasts(co, s, Y, cols, tag, extra=None, curves=False, grid=None, rhs=None, bmi=None):
    """Generic per-outcome GAM (R5 RHS); returns table (+curves)."""
    d = RUN / 'logs' / 'rfit' / tag; d.mkdir(parents=True, exist_ok=True)
    spec = dict(mode='contrasts', subjects=subj_csv(s, d / 'subjects.csv'), Y=tmpcsv(Y, cols, d / 'Y.csv'), rhs=rhs or stats_rhs(co),
                bmi_mean=bmi if bmi is not None else bmi_mean(), out=str(d / 'contrasts.csv'), curves=curves,
                grid=list(grid) if grid is not None else [0], out_curves=str(d / 'curves.csv'))
    if extra:
        spec['extra'] = {k: tmpcsv(v, cols, d / f'extra_{k}.csv') for k, v in extra.items()}
    rfit(spec, tag)
    t = pd.read_csv(d / 'contrasts.csv')
    return (t, pd.read_csv(d / 'curves.csv')) if curves else t
