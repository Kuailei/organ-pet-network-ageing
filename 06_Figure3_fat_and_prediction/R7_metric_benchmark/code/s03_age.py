"""Stage 03: age effects and ageing direction per metric via the frozen R5 path (R2 backend copy -> R5 axis/edges/qap/bootstrap).
Also EX sample point estimates (PET/MRI backend + PET/CT R5-RHS contrasts, sigma from EX PET/MRI)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r7_lib import *  # noqa
from concurrent.futures import ThreadPoolExecutor

OUTD = RUN / '03_age_effects'
ALL = METRIC_CODES + ['M8s']


def prepare(m):
    s = subjects('PETMRI')
    Wm, Wc = matrix('PETMRI', m), matrix('PETCT', m)
    edge_gam(s, Wm, OUTD / m / 'R2')
    r5_run(m, Wm, Wc, OUTD / m / 'R5', OUTD / m / 'R2', stages=['axis', 'edges', 'qap'])
    return m


def ex_point(m):
    """EX: PET/MRI without EX (edge GAM backend), PET/CT without EX (R5 PETCT RHS); sigma = EX PET/MRI SD."""
    sm, sc = subjects('PETMRI'), subjects('PETCT')
    km, kc = ~sm.in_EX.to_numpy(), ~sc.in_EX.to_numpy()
    Wm, Wc = matrix('PETMRI', m)[km], matrix('PETCT', m)[kc]
    t = edge_gam(sm[km].reset_index(drop=True), Wm, OUTD / 'EX' / m / 'R2')
    c = contrasts('PETCT', sc[kc].reset_index(drop=True), Wc, EDGE_ID, f'EX_{m}_PETCT', bmi=bmi_mean('EX'))
    sig = Wm.std(0, ddof=1)
    return pd.DataFrame(dict(metric=m, edge_id=EDGE_ID, a_MRI=t.delta_raw / sig, q_MRI=t.q_age, a_CT=c.contrast_raw / sig,
                             q_CT=bh(c.p_age), n_MRI=int(km.sum()), n_CT=int(kc.sum())))


def collect(m):
    rd = OUTD / m / 'R5'
    ax = pd.read_csv(rd / '02_age_axis' / 'frozen_age_axis.csv')
    em = pd.read_csv(rd / '03_edge_effects' / 'edge_effects_PETMRI.csv'); ec = pd.read_csv(rd / '03_edge_effects' / 'edge_effects_PETCT.csv')
    assert (ax.edge_id == EDGE_ID).all()
    return pd.DataFrame(dict(metric=m, edge_id=EDGE_ID, sigma=ax.sigma, a_raw_MRI=ax.a_raw, a_MRI=ax.a, A_MRI=ax.A, p_MRI=em.p_age, q_MRI=em.q_age,
                             a_raw_CT=ec.age_contrast_raw, a_CT=ec.age_contrast_std, p_CT=ec.p_age, q_CT=ec.q_age,
                             D_MRI=em.D_std, D_CT=ec.D_std))


def main():
    ensure_dirs()
    # point stages in parallel (single-threaded R each), then bootstraps sequentially with 12 workers
    with ThreadPoolExecutor(min(WORKERS, len(ALL))) as ex_:
        for m in ex_.map(prepare, ALL):
            print('age effects (point)', m, flush=True)
    with ThreadPoolExecutor(min(WORKERS, len(ALL))) as ex_:
        exl = list(ex_.map(ex_point, METRIC_CODES))
    pd.concat(exl).to_csv(OUTD / 'EX_age_effects_long.csv', index=False)
    pd.concat([collect(m) for m in ALL]).to_csv(OUTD / 'age_effects_long.csv', index=False)
    for m in METRIC_CODES:
        rd = OUTD / m / 'R5'
        r5_run(m, matrix('PETMRI', m), matrix('PETCT', m), rd, OUTD / m / 'R2', stages=['boot_main', 'boot_summary'])
        f = rd / 'bootstrap_contrasts.csv.gz'
        if not f.exists():
            run_r(CODE / 'r7_extract_boot.R', rd, f)
        print('R5 bootstrap', m, 'done', flush=True)
    # M0 vs the E7 re-run R5 (same code, same inputs -> identical)
    if not PILOT:
        o, n = SENS / '03_R5' / 'E7', OUTD / 'M0' / 'R5'
        ax0, ax1 = pd.read_csv(o / '02_age_axis' / 'frozen_age_axis.csv'), pd.read_csv(n / '02_age_axis' / 'frozen_age_axis.csv')
        i0, i1 = pd.read_csv(o / '05_bootstrap' / 'intervals_all.csv'), pd.read_csv(n / '05_bootstrap' / 'intervals_all.csv')
        i0 = i0[i0.branch == 'main'].reset_index(drop=True); i1 = i1[i1.branch == 'main'].reset_index(drop=True)
        c0, c1 = pd.read_csv(o / '03_edge_effects' / 'edge_effects_PETCT.csv'), pd.read_csv(n / '03_edge_effects' / 'edge_effects_PETCT.csv')
        js(dict(cosine_A=cos(ax0.A, ax1.A), max_abs_a=float((ax0.a - ax1.a).abs().max()), max_abs_sigma=float((ax0.sigma - ax1.sigma).abs().max()),
                max_abs_aCT=float((c0.age_contrast_std - c1.age_contrast_std).abs().max()),
                max_abs_interval_diff=float(np.nanmax(np.abs(i0[['point', 'ci_low', 'ci_high']].to_numpy() - i1[['point', 'ci_low', 'ci_high']].to_numpy())))),
           OUTD / 'M0_vs_SENS_R5_E7.json')
        print(open(OUTD / 'M0_vs_SENS_R5_E7.json').read(), flush=True)
    mark('03_age_effects')


if __name__ == '__main__':
    main()
