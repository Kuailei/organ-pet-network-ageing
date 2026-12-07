"""Stage 02: organ GAMs per cohort x variant (non-reference cohort -> residuals; full cohort -> trajectories),
V4 (log m_median covariate), global-level GAM, and V0 residual reproduction check."""
import sys
import shutil
import subprocess
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r3_common import *  # noqa
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor


def fit_v4(d, A, out, k=6, seed=20260917):
    """Mirror of organ_aging_common.fit_organs (contrast=None) calling organ_aging_gam_V4.R."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    assert np.isfinite(A).all() and np.isfinite(d.logm).all()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        d.to_csv(td / 'subjects.csv', index=False)
        pd.DataFrame(A, columns=NAMES).to_csv(td / 'outcomes.csv', index=False)
        cmd = [RSCRIPT, str(CODE / 'organ_aging_gam_V4.R'), str(td / 'subjects.csv'), str(td / 'outcomes.csv'), str(out), str(k), 'NA', 'NA', str(seed)]
        p = subprocess.run(cmd, text=True, capture_output=True)
        (out / 'R_fit.log').write_text(p.stdout + '\n' + p.stderr)
        if p.returncode:
            raise RuntimeError('V4 GAM failed: ' + p.stderr[-2000:])
    tab = pd.read_csv(out / 'organ_gam_statistics.csv')
    tab['q_age'] = oac.bh(tab.p_age)
    tab.to_csv(out / 'organ_gam_statistics.csv', index=False)
    return tab


def job(co, v, sample):
    d, _, ref = load_cohort(co)
    with np.load(RUN / '03_organ_scores' / f'scores_{co}.npz') as z:
        A = z['V0' if v == 'V4' else v]
    lv = pd.read_csv(RUN / '02_global_level' / f'global_level_{co}.csv', dtype={'PID': str})
    assert lv.PID.tolist() == d.PID.tolist()
    keep = ~ref if sample == 'nonref' else np.ones(len(d), bool)
    dd = d.loc[keep].reset_index(drop=True)
    out = RUN / '04_gam_residuals' / co / v / sample
    done = out / 'done.json'
    fp = hashlib.sha256(np.ascontiguousarray(A[keep]).tobytes() + json.dumps([dd.PID.tolist(), CONFIG], default=str).encode()).hexdigest()
    if done.exists() and json.loads(done.read_text()).get('fp') == fp:
        return co, v, sample, 'cached'
    if out.exists():
        shutil.rmtree(out)
    if v == 'V4':
        dd = dd.assign(logm=np.log(lv.m_median.to_numpy()[keep]))
        fit_v4(dd, A[keep], out, seed=SEEDS[co])
    else:
        oac.fit_organs(dd, A[keep], NAMES, out, k=6, contrast=None, seed=SEEDS[co])
    js(dict(fp=fp, n=len(dd)), done)
    return co, v, sample, 'ok'


def main():
    ensure_dirs()
    jobs = [(co, v, s) for co in COHORTS for v in SCORE_VARIANTS + ['V4'] for s in ['nonref', 'all']]
    with ThreadPoolExecutor(max_workers=min(10, WORKERS)) as ex:  # each job is one single-threaded Rscript
        for r in ex.map(lambda a: job(*a), jobs):
            print('GAM', r, flush=True)
    # global level GAM
    for co in COHORTS:
        p = subprocess.run([RSCRIPT, str(CODE / 'level_gam.R'), str(RUN / '02_global_level' / f'global_level_{co}.csv'),
                            str(RUN / '02_global_level' / f'level_gam_{co}'), str(SEEDS[co])], text=True, capture_output=True)
        if p.returncode:
            raise RuntimeError(p.stderr[-2000:])
    # V0 residual-correlation reproduction
    rows = []
    for co in COHORTS:
        d, _, ref = load_cohort(co)
        cohort = d.loc[~ref].reset_index(drop=True)
        E = oac.read_wide(RUN / '04_gam_residuals' / co / 'V0' / 'nonref' / 'organ_gam_residuals.csv', cohort.PID, NAMES)
        R = coaging.correlation(E)
        if co == 'PETMRI':
            E0 = oac.read_wide(S05 / 'organ_gam_residuals.csv', cohort.PID, NAMES) if not PILOT else E
            R0 = pd.read_csv(S05 / 'residual_correlation.csv', index_col=0).loc[NAMES, NAMES].to_numpy()
        else:
            E0 = oac.read_wide(CT / '05_coaging' / 'GAM_nonreference' / 'organ_gam_residuals.csv', cohort.PID, NAMES) if not PILOT else E
            ed = pd.read_csv(CT / '05_coaging' / 'validation_coaging_edges.csv')
            R0 = np.eye(15)
            ix = {n: i for i, n in enumerate(NAMES)}
            for r in ed.itertuples():
                R0[ix[r.roi_i], ix[r.roi_j]] = R0[ix[r.roi_j], ix[r.roi_i]] = r.r
        iu = np.triu_indices(15, 1)
        rows.append(dict(cohort=co, n=len(cohort), max_abs_diff_residuals=float(np.abs(E - E0).max()),
                         max_abs_diff_r=float(np.abs(R[iu] - R0[iu]).max()), tolerance_r=CONFIG['tolerances']['r_abs'],
                         passed=bool(np.abs(R[iu] - R0[iu]).max() <= CONFIG['tolerances']['r_abs'])))
    rep = pd.DataFrame(rows)
    rep.to_csv(RUN / '01_reproduce_V0' / 'residual_correlation_reproduction.csv', index=False)
    print(rep.to_string(), flush=True)
    if not PILOT and not rep.passed.all():
        raise SystemExit('V0 residual-correlation reproduction FAILED; variants stopped')


if __name__ == '__main__':
    main()
