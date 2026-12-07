"""Stage 01: global uptake level m_i and organ scores for V0-V3 (exact recomputation on K=4000 caches).
Cached per cohort x variant (content fingerprint); V0 reproduction of the frozen organ scores is checked here."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r3_common import *  # noqa
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor


def wmedian(x, w):
    i = np.argsort(x, kind='stable')
    x, w = x[i], w[i]
    c = np.cumsum(w) / w.sum()
    return float(x[np.searchsorted(c, .5)])


def load_subject(args):
    co, pid = args
    sx, sw = KEYS[co]
    with np.load(cache_path(co, pid)) as z:
        dd = {n: (z[n + sx].astype(float), z[n + sw].astype(float)) for n in NAMES}
    x = np.concatenate([dd[n][0] for n in NAMES])
    w = np.concatenate([dd[n][1] for n in NAMES])
    return pid, dd, wmedian(x, w), float(np.average(x, weights=w)), float(w.sum())


def scores(dists, f, ref):
    A = np.empty((len(dists), 15))
    idx = np.flatnonzero(ref)
    for j, n in enumerate(NAMES):
        A[:, j] = ov.mean_reference_energy([ov.distribution(d[n][0] * f[i], d[n][1]) for i, d in enumerate(dists)], idx)
    return A


def main():
    ensure_dirs()
    sp = RUN / '01_reproduce_V0' / 'organ_score_reproduction_summary.json'
    summary = json.loads(sp.read_text()) if sp.exists() else {}
    for co in COHORTS:
        d, A0, ref = load_cohort(co)
        fpr = hashlib.sha256(json.dumps(dict(pids=d.PID.tolist(), ref=ref.tolist(), files=[sha(cache_path(co, p)) for p in d.PID],
                                             q=d.q_SUL.tolist(), cfg=CONFIG), default=str).encode()).hexdigest()
        cache = RUN / '03_organ_scores' / f'scores_{co}.npz'
        if cache.exists():
            with np.load(cache) as z:
                if str(z['fingerprint']) == fpr:
                    print(co, 'scores cached', flush=True)
                    continue
        with ProcessPoolExecutor(max_workers=WORKERS) as ex:
            res = list(ex.map(load_subject, [(co, p) for p in d.PID], chunksize=8))
        assert [r[0] for r in res] == d.PID.tolist()
        dists = [r[1] for r in res]
        lv = pd.DataFrame(dict(PID=d.PID, m_median=[r[2] for r in res], m_mean=[r[3] for r in res], n_voxels_union=[r[4] for r in res],
                               age=d.age, gender=d.gender, male=d.male, BMI=d.BMI, is_ref=ref, q_SUL=d.q_SUL))
        lv.to_csv(RUN / '02_global_level' / f'global_level_{co}.csv', index=False)
        q = d.q_SUL.to_numpy(float)
        if not np.isfinite(q).all():
            raise SystemExit(f'{co}: SUL factor missing for {int((~np.isfinite(q)).sum())} subjects (complete-case rule needed)')
        fac = {'V0': np.ones(len(d)), 'V1': 1 / lv.m_median.to_numpy(), 'V2': 1 / lv.m_mean.to_numpy(), 'V3': q}
        out = {}
        for v in SCORE_VARIANTS:
            out[v] = scores(dists, fac[v], ref)
            print(co, v, 'scores done', flush=True)
            pd.DataFrame(out[v], columns=NAMES).assign(PID=d.PID, is_ref=ref).to_csv(RUN / '03_organ_scores' / f'organ_scores_{co}_{v}.csv', index=False)
        np.savez_compressed(cache, fingerprint=fpr, PID=d.PID.to_numpy(str), reference=ref, **out,
                            **{'factor_' + k: v for k, v in fac.items()})
        diff = np.abs(out['V0'] - A0)
        rep = pd.DataFrame(dict(organ=NAMES, max_abs_diff=diff.max(0), max_rel_diff=(diff / np.maximum(A0, 1e-300)).max(0)))
        rep['pass'] = rep.max_abs_diff <= CONFIG['tolerances']['score_abs']
        rep.to_csv(RUN / '01_reproduce_V0' / f'organ_score_reproduction_{co}.csv', index=False)
        summary[co] = dict(n=len(d), max_abs_diff=float(diff.max()), passed=bool(rep['pass'].all()))
        print(co, summary[co], flush=True)
    if summary:
        js(summary, RUN / '01_reproduce_V0' / 'organ_score_reproduction_summary.json')
    s = json.loads((RUN / '01_reproduce_V0' / 'organ_score_reproduction_summary.json').read_text())
    if not PILOT and not all(v['passed'] for v in s.values()):
        raise SystemExit('V0 organ-score reproduction FAILED; later variants stopped')


if __name__ == '__main__':
    main()
