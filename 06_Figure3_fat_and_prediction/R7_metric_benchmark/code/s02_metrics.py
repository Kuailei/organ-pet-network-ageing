"""Stage 02: all edge/node metrics, band components and fat-like fractions per subject (cached per subject x session)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r7_metrics import *  # noqa
from r7_lib import matrix
from concurrent.futures import ProcessPoolExecutor

KEYS_OUT = METRIC_CODES + ['M8s', 'ED', 'C', 'N1_within', 'N2_mean', 'N3_entropy', 'N4_var', 'log_clip_frac', 'tau', 'mid_empty'] + \
    ['band_' + v for v in BAND_VERSIONS] + ['ff_' + v for v in FF_VERSIONS]


def main():
    ensure_dirs()
    jobs = [('PETMRI', p, None) for p in subjects('PETMRI').PID] + [('PETCT', p, None) for p in subjects('PETCT').PID] + \
           [('R1', p, s) for p in subjects('R1').PID for s in ['Test', 'Retest']]
    with ProcessPoolExecutor(WORKERS) as ex_:
        for k, _ in enumerate(ex_.map(compute_one, jobs, chunksize=4)):
            if k % 200 == 0:
                print('metrics', k, '/', len(jobs), flush=True)
    for co, ses in [('PETMRI', None), ('PETCT', None), ('R1', 'Test'), ('R1', 'Retest')]:
        for key in KEYS_OUT:
            matrix(co, key, ses)
    # QC summary
    rows = []
    for co, ses in [('PETMRI', None), ('PETCT', None), ('R1', 'Test'), ('R1', 'Retest')]:
        tau = matrix(co, 'tau', ses); me = matrix(co, 'mid_empty', ses); lc = matrix(co, 'log_clip_frac', ses)
        r = dict(cohort=co + (f'_{ses}' if ses else ''), n=len(tau), log_clip_frac_mean=float(lc.mean()), log_clip_frac_max=float(lc.max()),
                 log_clip_any_subjects=int((lc > 0).any(1).sum()))
        for j, k in enumerate(['fatP90', 'fatP75', 'fatP95', 'visceralP90', 'highP75', 'highP90']):
            r[f'tau_{k}_median'] = float(np.median(tau[:, j]))
        for j, v in enumerate(BAND_VERSIONS):
            r[f'mid_empty_{v}'] = int(me[:, j].sum())
        for k in METRIC_CODES + ['M8s']:
            m = matrix(co, k, ses)
            r[f'{k}_n_constant_edges'] = int((m.std(0) < 1e-12).sum())
        rows.append(r)
    pd.DataFrame(rows).to_csv(RUN / '02_metrics' / 'metrics_qc.csv', index=False)
    for co in ['PETMRI', 'PETCT']:
        s = subjects(co)
        for k in METRIC_CODES + ['M8s']:
            pd.DataFrame(matrix(co, k), columns=EDGE_ID).assign(PID=s.PID.values)[['PID'] + EDGE_ID].to_csv(
                RUN / '02_metrics' / f'{k}_{co}.csv', index=False)
    print(pd.DataFrame(rows).T.to_string(), flush=True)
    mark('02_metrics')


if __name__ == '__main__':
    main()
