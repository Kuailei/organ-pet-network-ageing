"""Stage 04 (C1): test-retest ICC(2,1) in R1 (QUADRA_HC) for every metric, band components, fat-like fractions, node measures.
ICC machinery = copy of R1 02_stats.py ms_parts / icc_from_ms; bootstrap = R1 boot_indices (seed 20261111)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r7_lib import *  # noqa
from r7_metrics import BAND_VERSIONS, FF_VERSIONS
from scipy import stats

OUTD = RUN / '04_retest'


def ms_parts(Y):
    n, k = Y.shape[-3], Y.shape[-2]
    g = Y.mean(axis=(-3, -2), keepdims=True)
    r = Y.mean(axis=-2, keepdims=True)
    c = Y.mean(axis=-3, keepdims=True)
    msr = k * ((r - g) ** 2).sum(axis=(-3, -2)) / (n - 1)
    msc = n * ((c - g) ** 2).sum(axis=(-3, -2)) / (k - 1)
    sse = ((Y - r - c + g) ** 2).sum(axis=(-3, -2))
    mse = sse / ((n - 1) * (k - 1))
    return msr, msc, mse


def icc21(Y):
    msr, msc, mse = ms_parts(Y)
    n, k = Y.shape[-3], 2
    with np.errstate(divide='ignore', invalid='ignore'):
        return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def stack(key, sl=None):
    a, b = matrix('R1', key, 'Test'), matrix('R1', key, 'Retest')
    if sl is not None:
        a, b = a[..., sl], b[..., sl]
    return np.stack([a, b], axis=1)       # (n, 2, m)


def main():
    ensure_dirs()
    n = len(subjects('R1'))
    B = CONFIG['n_boot_C1']
    bidx = np.random.default_rng(CONFIG['seeds']['retest']).integers(0, n, size=(B, n))
    Y0 = stack('M0'); I0 = icc21(Y0); I0b = np.array([icc21(Y0[b]) for b in bidx])
    rows, edges = [], []
    for m in METRIC_CODES + ['M8s']:
        Y = stack(m); I = icc21(Y)
        Ib = np.array([icc21(Y[b]) for b in bidx])
        med_b = np.nanmedian(Ib, 1); dif_b = med_b - np.nanmedian(I0b, 1)
        w = stats.wilcoxon(I - I0).pvalue if m != 'M0' else np.nan
        rows.append(dict(metric=m, label=METRICS.get(m, (EXTRA_METRICS.get(m),))[0], n_subjects=n, icc_median=float(np.nanmedian(I)),
                         icc_q25=float(np.nanpercentile(I, 25)), icc_q75=float(np.nanpercentile(I, 75)),
                         icc_median_ci_low=ci(med_b)[0], icc_median_ci_high=ci(med_b)[1],
                         icc_diff_vs_M0=float(np.nanmedian(I) - np.nanmedian(I0)), icc_diff_ci_low=ci(dif_b)[0], icc_diff_ci_high=ci(dif_b)[1],
                         median_paired_edge_diff=float(np.nanmedian(I - I0)), wilcoxon_p_vs_M0=w, n_edges_icc_ge_0_75=int((I >= .75).sum())))
        edges.append(pd.DataFrame(dict(metric=m, edge_id=EDGE_ID, ICC21=I)))
    c1 = pd.DataFrame(rows); c1.to_csv(OUTD / 'C1_edge_metric_icc.csv', index=False)
    pd.concat(edges).to_csv(OUTD / 'C1_edge_icc_long.csv', index=False)
    # reproduction: M0 per-edge ICC vs R1 edge_reliability_W
    r1 = pd.read_csv(R1 / '04_reliability' / 'edge_reliability_W.csv')
    rep = dict(max_abs_ICC_diff_vs_R1=float(np.abs(r1.ICC21.to_numpy() - I0).max()) if not PILOT else None,
               R1_median=float(r1.ICC21.median()), R7_median=float(np.median(I0)))
    # band components, fat fractions, nodes
    other = []
    for v in ['main', 'fixed']:
        for j, b in enumerate(['low', 'mid', 'high']):
            I = icc21(np.stack([matrix('R1', 'band_' + v, s)[:, :, j] for s in ['Test', 'Retest']], 1))
            other.append(dict(family=f'band_{v}', measure=b, icc_median=float(np.nanmedian(I)), icc_q25=float(np.nanpercentile(I, 25)),
                              icc_q75=float(np.nanpercentile(I, 75)), n=len(I)))
    ED = icc21(np.stack([-matrix('R1', 'ED', s) for s in ['Test', 'Retest']], 1))
    other.append(dict(family='band_main', measure='total (-ED)', icc_median=float(np.nanmedian(ED)), icc_q25=float(np.nanpercentile(ED, 25)),
                      icc_q75=float(np.nanpercentile(ED, 75)), n=105))
    ff = []
    for v in FF_VERSIONS:
        I = icc21(stack('ff_' + v))
        ff.append(pd.DataFrame(dict(version=v, organ=NONFAT, ICC21=I)))
        other.append(dict(family=f'fat_fraction_{v}', measure='13 organs', icc_median=float(np.nanmedian(I)), icc_q25=float(np.nanpercentile(I, 25)),
                          icc_q75=float(np.nanpercentile(I, 75)), n=13))
    pd.concat(ff).to_csv(OUTD / 'fat_fraction_icc.csv', index=False)
    nd = []
    for k in ['N1_within', 'N2_mean', 'N3_entropy', 'N4_var']:
        I = icc21(stack(k))
        nd.append(pd.DataFrame(dict(measure=k, organ=NAMES, ICC21=I)))
        other.append(dict(family='node', measure=k, icc_median=float(np.nanmedian(I)), icc_q25=float(np.nanpercentile(I, 25)),
                          icc_q75=float(np.nanpercentile(I, 75)), n=15))
    pd.concat(nd).to_csv(OUTD / 'node_icc.csv', index=False)
    pd.DataFrame(other).to_csv(OUTD / 'other_icc_summary.csv', index=False)
    js(rep, OUTD / 'M0_reproduction.json')
    print(c1[['metric', 'icc_median', 'icc_q25', 'icc_q75', 'icc_diff_vs_M0', 'icc_diff_ci_low', 'icc_diff_ci_high', 'wilcoxon_p_vs_M0']].round(3).to_string(), rep, flush=True)
    mark('04_retest', rep)


if __name__ == '__main__':
    main()
