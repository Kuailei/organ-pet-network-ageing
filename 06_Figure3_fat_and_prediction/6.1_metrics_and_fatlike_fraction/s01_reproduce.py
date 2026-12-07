"""Stage 01 (section 2): reproduction gates. 1) M0 W from caches vs stored W; 2) E7 age effects and A vs SENS;
3) CDF identity 2*int (F_A-F_B)^2 == frozen energy(); 4) band additivity. Any failure stops dependent stages."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r7_metrics import *  # noqa
from r7_lib import edge_gam
from concurrent.futures import ProcessPoolExecutor


def w_one(args):
    co, pid = args
    raw = load(co, pid)
    fz = [ov.distribution(*raw[n]) for n in NAMES]
    return np.array([np.exp(-ov.energy(fz[i], fz[j])) for i, j in zip(*IU)])


def stored_W(co, pids):
    f = SRC / 'all_connectomes.npz' if co == 'PETMRI' else CT / '02_network_scores' / 'all_connectomes.npz'
    with np.load(f) as z:
        idx = {p: k for k, p in enumerate(z['PID'].astype(str))}
        assert list(z['roi_names'].astype(str)) == NAMES
        A = z['adjacency'] if 'adjacency' in z.files else z['W']
        return np.array([A[idx[p]][IU] for p in pids])


def main():
    ensure_dirs()
    out = RUN / '01_reproduce'
    T = CONFIG['tolerances']
    res = {}
    # 1 ---- W
    for co in ['PETMRI', 'PETCT']:
        s = subjects(co)
        with ProcessPoolExecutor(WORKERS) as ex_:
            W = np.array(list(ex_.map(w_one, [(co, p) for p in s.PID], chunksize=8)))
        d = np.abs(W - stored_W(co, s.PID))
        res[f'W_{co}'] = dict(n=len(s), max_abs_diff=float(d.max()), pass_=bool(d.max() < T['W_abs']))
    # also R5 E7 input W (PET/MRI) row-order check
    w5 = pd.read_csv(SENS / '03_R5' / 'E7' / '01_inputs' / 'W_PETMRI.csv', dtype={'PID': str}).set_index('PID')
    s = subjects('PETMRI')
    res['W_PETMRI_vs_R5_inputs_max_abs'] = float(np.abs(w5.loc[s.PID, EDGE_ID].to_numpy() - stored_W('PETMRI', s.PID)).max())
    # 2 ---- age effects + A (E7, fixed 41/68), same backend as the E7 re-run
    W = stored_W('PETMRI', s.PID)
    t = edge_gam(s, W, out / 'M0_edge_gam_E7')
    ref = pd.read_csv(SENS / '02_fig1_edge_gam' / 'E7' / 'edge_age_effects_gam.csv')
    da = float(np.abs(t.delta_std.to_numpy() - ref.delta_std.to_numpy()).max()) if not PILOT else None
    a = t.delta_raw.to_numpy() / W.std(0, ddof=1); A = a / np.linalg.norm(a)
    ax = pd.read_csv(SENS / '03_R5' / 'E7' / '02_age_axis' / 'frozen_age_axis.csv')
    res['age_effects'] = dict(max_abs_delta_std_diff=da, cosine_A_vs_SENS_R5=None if PILOT else cos(A, ax.A),
                              max_abs_q_diff=None if PILOT else float(np.abs(t.q_age - ref.q_age).max()),
                              pass_=True if PILOT else bool(da < T['delta_abs'] and cos(A, ax.A) > T['A_cosine']))
    # 3/4 ---- CDF identity and band additivity on 20 PET/MRI subjects
    rng = np.random.default_rng(20261116)
    pids = rng.choice(s.PID, min(20, len(s)), replace=False)
    cdf, band, ws = [], [], []
    for pid in pids:
        raw = load('PETMRI', pid)
        D = {n: Dist(*raw[n]) for n in NAMES}
        ux = np.concatenate([raw[n][0] for n in NAMES]); uw = np.concatenate([raw[n][1] for n in NAMES])
        r = subject_metrics(D, ux, uw)
        for e, (i, j) in enumerate(zip(*IU)):
            z, dF = cdf_grid(D[NAMES[i]], D[NAMES[j]])
            integ = 2 * float(np.dot(np.diff(z), dF ** 2))
            cdf.append(abs(integ - r['ED'][e]) / max(r['ED'][e], 1e-300))
        for v in BAND_VERSIONS:
            band.append(float(np.max(np.abs(r['band_' + v].sum(1) - r['ED']) / r['ED'])))
        ws.append(float(np.max(np.abs(r['M1'] + (2 * r['C'] - r['N1_within'][IU[0]] - r['N1_within'][IU[1]])))))
    res['cdf_identity'] = dict(n_subjects=len(pids), n_pairs=len(cdf), max_rel_diff=float(max(cdf)), pass_=bool(max(cdf) < T['cdf_rel']))
    res['band_additivity'] = dict(max_rel_diff=float(max(band)), pass_=bool(max(band) < T['band_rel']))
    res['between_within_identity_max_abs'] = float(max(ws))
    res['all_pass'] = bool(all(v['pass_'] for k, v in res.items() if isinstance(v, dict) and 'pass_' in v))
    js(res, out / 'reproduce_checks.json')
    print((out / 'reproduce_checks.json').read_text(), flush=True)
    if not res['all_pass']:
        raise SystemExit('Reproduction gate failed')
    mark('01_reproduce', res)


if __name__ == '__main__':
    main()
