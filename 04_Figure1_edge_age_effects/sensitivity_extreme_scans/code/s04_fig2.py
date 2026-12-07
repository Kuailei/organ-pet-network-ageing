"""Stage 04: Figure 2 residual co-ageing. PET/MRI E7 and EX (organ GAM refit, no technical adjustment);
PET/CT CT0 (original model) and CT_scanner (+ factor(scanner)); CT_scanner_EX if EX flags PET/CT subjects."""
import sys
import shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from se_lib import *  # noqa

OUTD = RUN / '04_fig2_coaging'


def versions():
    v = [('PETMRI_orig', 'PETMRI', 'orig', 'none'), ('PETMRI_E7', 'PETMRI', 'E7', 'none'), ('PETMRI_EX', 'PETMRI', 'EX', 'none'),
         ('PETCT_CT0', 'PETCT', 'orig', 'none'), ('PETCT_scanner', 'PETCT', 'orig', 'scanner_GE')]
    if exclusion('EX')['PETCT']:
        v.append(('PETCT_scanner_EX', 'PETCT', 'EX', 'scanner_GE'))
    return v


def vdir(label):
    return RUN / '00_reproduce' / f'fig2_orig_{label.split("_")[0]}' if label in ('PETMRI_orig',) else OUTD / label


def concordance(x, y, seed, B):
    from scipy import stats
    rng = np.random.default_rng(seed)
    rho = stats.spearmanr(x, y).statistic
    M = np.zeros((15, 15)); M[IU] = y; M += M.T
    perms = [stats.spearmanr(x, M[np.ix_(q, q)][IU]).statistic for q in (rng.permutation(15) for _ in range(B))]
    same = np.sign(x) == np.sign(y)
    return rho, (1 + np.sum(np.abs(perms) >= abs(rho))) / (B + 1), same.mean(), int(same.sum())


def main():
    ensure_dirs()
    for label, co, S, extra in versions():
        if label == 'PETMRI_orig':
            continue
        excl = exclusion(S)[co]
        coaging_run(co, excl, OUTD / label, extra)
        print('fig2', label, 'done', flush=True)
    Q = CONFIG['fig2']['qap']
    rows, nodes = [], []
    e = {}
    for label, co, S, extra in versions():
        for m in ['pearson', 'spearman']:
            e[label, m] = pd.read_csv(vdir(label) / m / 'coaging_edges.csv')
    base = {'PETMRI': 'PETMRI_orig', 'PETCT': 'PETCT_CT0'}
    for label, co, S, extra in versions():
        dn = json.loads((vdir(label) / 'done.json').read_text())
        traj = pd.read_csv(vdir(label) / 'trajectory_similarity_descriptive.csv', index_col=0).loc[NAMES, NAMES].to_numpy()[IU]
        for m in ['pearson', 'spearman']:
            ed = e[label, m]; r = ed.r.to_numpy(); r0 = e[base[co], m].r.to_numpy()
            mb = pd.read_csv(vdir(label) / m / 'median_r_bootstrap.csv').median_r
            rho, p = qap(r, r0, Q['n'], Q['seed']) if label != base[co] else (1.0, np.nan)
            part = pd.Series({n: ed[(ed.roi_i == n) | (ed.roi_j == n)].r.mean() for n in NAMES})
            kl = ed[(ed.roi_i == 'kidney') & (ed.roi_j == 'liver') | (ed.roi_i == 'liver') & (ed.roi_j == 'kidney')].r.iloc[0]
            row = dict(version=label, cohort=co, sample=S, covariates=extra, method=m, n=int(ed.n.iloc[0]), median_r=np.median(r),
                       median_r_boot_low=np.quantile(mb, .025), median_r_boot_high=np.quantile(mb, .975), q25=np.percentile(r, 25), q75=np.percentile(r, 75),
                       n_positive=int((r > 0).sum()), n_q05_positive=int((ed.significant & (ed.r > 0)).sum()),
                       n_q05_negative=int((ed.significant & (ed.r < 0)).sum()), pc1_var_fraction=dn['pc1_var_fraction'],
                       pc1_all_same_sign=dn['pc1_all_same_sign'], reference_changed=dn['reference_changed'],
                       top3=';'.join(part.sort_values(ascending=False).index[:3]), kidney_liver_r=kl,
                       spearman_vs_original=rho, qap_p_vs_original=p, trajectory_vs_residual_spearman=coaging.descriptive_spearman(traj, r))
            if co == 'PETMRI':
                ct = e['PETCT_scanner', m].r.to_numpy()
                cr, cp, cd, cn = concordance(r, ct, SEEDS['PETCT'], Q['n'])
                row.update(crossplatform_vs='PETCT_scanner', crossplatform_rho=cr, crossplatform_qap_p=cp, crossplatform_direction=cd, crossplatform_direction_n=cn)
                ct0 = e['PETCT_CT0', m].r.to_numpy()
                cr0, cp0, cd0, _ = concordance(r, ct0, SEEDS['PETCT'], Q['n'])
                row.update(crossplatform_rho_vs_CT0=cr0, crossplatform_qap_p_vs_CT0=cp0, crossplatform_direction_vs_CT0=cd0)
            rows.append(row)
            for n in NAMES:
                nodes.append(dict(version=label, method=m, organ=n, mean_r=part[n], rank=int(part.rank(ascending=False)[n])))
    met = pd.DataFrame(rows)
    met.to_csv(OUTD / 'version_metrics.csv', index=False)
    pd.DataFrame(nodes).to_csv(OUTD / 'organ_participation.csv', index=False)
    pd.concat([ed.assign(version=l, method=m) for (l, m), ed in e.items()]).to_csv(OUTD / 'edges_all_versions.csv', index=False)
    print(met[['version', 'method', 'n', 'median_r', 'n_positive', 'n_q05_positive', 'n_q05_negative', 'pc1_var_fraction', 'spearman_vs_original',
               'crossplatform_rho']].round(3).to_string(), flush=True)
    for label in ['PETMRI_E7', 'PETCT_scanner', 'PETCT_CT0', 'PETMRI_EX']:
        dst = RUN / '07_source_data' / 'fig2' / label; dst.mkdir(parents=True, exist_ok=True)
        for f in ['organ_gam_residuals.csv', 'organ_gam_predictions.csv', 'permutation_blocks.csv', 'trajectory_similarity_descriptive.csv',
                  'analysis_subjects.csv']:
            shutil.copy(OUTD / label / f, dst / f)
        # DEFAULT = Spearman (user decision 2026-11-16): unsuffixed files are Spearman; Pearson kept with _pearson suffix
        for f in ['coaging_edges.csv', 'residual_correlation.csv', 'median_r_bootstrap.csv']:
            shutil.copy(OUTD / label / 'spearman' / f, dst / f)
            shutil.copy(OUTD / label / 'pearson' / f, dst / f.replace('.csv', '_pearson.csv'))
        (dst / 'README.txt').write_text('Default correlation = Spearman (coaging_edges.csv, residual_correlation.csv, median_r_bootstrap.csv).\n'
                                        'Pearson versions: *_pearson.csv. Residuals/predictions/blocks/trajectory files do not depend on the method.\n')


if __name__ == '__main__':
    main()
