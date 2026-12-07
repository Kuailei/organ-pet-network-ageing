"""Stage 01 (section 2): feature tables P0, P1, P2, P3, P4, P0s and the feature gates.
P0/P1/P2 are read from R7 02_metrics; P4 (the R7 M11 inputs, not stored by R7) is recomputed from the K=4000 caches with
the frozen R7 code (copied to code/frozen_r7, unchanged) and verified against every stored R7 quantity it determines."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(1, str(Path(__file__).parent / 'frozen_r7'))
from r9_common import *  # noqa
import r7_metrics as r7m   # noqa: E402  frozen Dist / entropy / load (R7 code, unchanged)

TOL = dict(W_abs=1e-10, mean_rel=1e-8, M3_abs=1e-10, P4_abs=1e-10)


def r7_pids(co):
    return pd.read_csv(R7 / '00_QC' / f'subjects_{co}.csv', dtype={'PID': str}).PID.to_numpy()


def p4_one(args):
    co, pid = args
    raw = r7m.load(co, pid)
    D = [r7m.Dist(*raw[n]) for n in NAMES]
    nb = max(d.nbins(.1) for d in D)
    H = [d.hist(.1, nb) for d in D]
    return np.array([[d.mean, d.sd, d.skew, d.kurt, r7m.entropy(h), d.p10, d.p50, d.p90] for d, h in zip(D, H)])


def raw_mean(args):
    co, pid = args
    raw = r7m.load(co, pid)
    return np.array([np.average(raw[n][0], weights=raw[n][1]) for n in NAMES])


def stored_W(co, pids):
    f = SRC / 'all_connectomes.npz' if co == 'PETMRI' else CT / '02_network_scores' / 'all_connectomes.npz'
    with np.load(f) as z:
        idx = {p: k for k, p in enumerate(z['PID'].astype(str))}
        assert list(z['roi_names'].astype(str)) == NAMES
        A = z['adjacency'] if 'adjacency' in z.files else z['W']
        return np.array([A[idx[p]][IU] for p in pids])


def main():
    ensure_dirs()
    out = RUN / '01_features'
    res = {}
    for co in ['PETMRI', 'PETCT']:
        s = subjects(co)
        pids_all = r7_pids(co)
        pids = pids_all[s.r7_row.to_numpy()]
        assert [shash(p) for p in pids] == s.subject_hash.tolist(), 'row mapping to R7 subjects failed'
        rows = s.r7_row.to_numpy()
        mat = lambda k: np.load(R7 / '02_metrics' / 'matrices' / f'{co}__{k}.npy')[rows]   # noqa: E731
        P0 = mat('M0'); P2 = mat('N2_mean'); P1 = -mat('M3')
        # gate 1: P0 vs all_connectomes W
        d1 = float(np.abs(P0 - stored_W(co, pids)).max())
        # gate 2: P2 vs weighted means recomputed from caches on 20 subjects
        rng = np.random.default_rng(SEED)
        k20 = rng.choice(len(s), min(20, len(s)), replace=False)
        m20 = np.array(pool(raw_mean, [(co, pids[k]) for k in k20]))
        d2 = float(np.max(np.abs(m20 - P2[k20]) / np.abs(P2[k20])))
        # gate 3: P1 = |P2_i - P2_j|
        d3 = float(np.abs(P1 - np.abs(P2[:, IU[0]] - P2[:, IU[1]])).max())
        # gate 4: P4 recomputed for every subject; checked against R7 N2 / N3 / N4 and R7 M11 (rebuilt from the features)
        F = np.array(pool(p4_one, [(co, p) for p in pids]))          # n x 15 x 8
        Fz = (F - F.mean(1, keepdims=True)) / F.std(1, keepdims=True)
        M11 = np.array([np.corrcoef(f)[IU] for f in Fz])
        d4 = dict(mean_vs_N2=float(np.abs(F[:, :, 0] - P2).max()), entropy_vs_N3=float(np.abs(F[:, :, 4] - mat('N3_entropy')).max()),
                  var_vs_N4=float(np.abs(F[:, :, 1] ** 2 - mat('N4_var')).max() / np.abs(mat('N4_var')).max()),
                  M11_rebuilt_vs_R7=float(np.abs(M11 - mat('M11')).max()), n_subjects=len(s))
        P4 = F.reshape(len(s), -1)
        P4n = [f'{n}__{f}' for n in NAMES for f in FEAT8]
        Wm = np.zeros((len(s), 15, 15)); Wm[:, IU[0], IU[1]] = P0; Wm += Wm.transpose(0, 2, 1)
        P0s = Wm.sum(2) / 14
        sets = dict(P0=(P0, EDGE_ID), P1=(P1, ['absmeandiff__' + e for e in EDGE_ID]), P2=(P2, [n + '__suvmean' for n in NAMES]),
                    P4=(P4, P4n), P0s=(P0s, [n + '__ed_strength' for n in NAMES]))
        sets['P3'] = (np.column_stack([P2, P0]), sets['P2'][1] + sets['P0'][1])
        miss = {k: int((~np.isfinite(v[0])).any(1).sum()) for k, v in sets.items()}
        np.savez(out / f'features_{co}.npz', subject_hash=s.subject_hash.to_numpy().astype(str),
                 **{k: v[0] for k, v in sets.items()}, **{k + '_names': np.array(v[1]) for k, v in sets.items()})
        res[co] = dict(n=len(s), gate1_W_max_abs=d1, gate2_mean_max_rel_20=d2, gate3_M3_max_abs=d3, gate4_P4=d4, missing_rows=miss,
                       n_features={k: v[0].shape[1] for k, v in sets.items()},
                       pass_=bool(d1 < TOL['W_abs'] and d2 < TOL['mean_rel'] and d3 < TOL['M3_abs']
                                  and max(d4['mean_vs_N2'], d4['entropy_vs_N3'], d4['M11_rebuilt_vs_R7']) < TOL['P4_abs']
                                  and d4['var_vs_N4'] < 1e-10 and sum(miss.values()) == 0))
        print(co, res[co], flush=True)
    res['tolerances'] = TOL
    res['all_pass'] = bool(all(res[c]['pass_'] for c in ['PETMRI', 'PETCT']))
    js(res, out / 'feature_checks.json')
    if not res['all_pass']:
        raise SystemExit('feature gate failed')
    mark('01_features', res)


if __name__ == '__main__':
    main()
