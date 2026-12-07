"""Stage 04: fat-index age models (FF PET/MRI, -HU PET/CT), curves, FF-BMI correlation, correlation with R7 PET fat-like fraction."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r8_lib import *  # noqa
from scipy import stats

D4 = RUN / '04_fat_descriptives'
GRID = list(np.arange(45, 88.0001, .5))
R7_NONFAT = [n for n in NAMES if n not in ('subcutaneous_fat', 'torso_fat')]


def main():
    ensure_dirs()
    con, cur, cor = [], [], []
    for co, med in [('PETMRI', 'dixon_ff'), ('PETCT', 'ct_fat_index')]:
        M = mediator(co)
        d = D4 / co; d.mkdir(exist_ok=True)
        spec = dict(mode='organ', subjects=cov_csv(co, d / 'subjects.csv'), Y=str(d / 'Y.csv'), rhs=co, bmi_mean=bmi_mean(), grid=GRID,
                    out=str(d / 'contrasts.csv'), out_curves=str(d / 'curves.csv'))
        M.to_csv(d / 'Y.csv', index=False)
        rfit(spec, f'organ_{co}')
        t = pd.read_csv(d / 'contrasts.csv'); t['cohort'] = co; t['mediator'] = med
        t['ci_low'] = t.contrast - 1.96 * t.se; t['ci_high'] = t.contrast + 1.96 * t.se; t['contrast_std'] = t.contrast / t.sd
        t['q_age'] = bh(t.p_age); con.append(t)
        c = pd.read_csv(d / 'curves.csv'); c['cohort'] = co; cur.append(c)
        s = subjects(co)
        r7 = None
        f7 = R7RUN / '02_metrics' / 'matrices' / f'{co}__ff_P90.npy'
        if f7.exists():
            r7s = pd.read_csv(R7RUN / '00_QC' / f'subjects_{co}.csv', dtype={'PID': str})
            r7 = pd.DataFrame(np.load(f7), columns=R7_NONFAT, index=r7s.PID)
        for n in NAMES:
            x = M[n].to_numpy(); ok = np.isfinite(x)
            row = dict(cohort=co, organ=n, n=int(ok.sum()), median=float(np.nanmedian(x)) if ok.any() else np.nan,
                       p5=float(np.nanpercentile(x, 5)) if ok.any() else np.nan, p95=float(np.nanpercentile(x, 95)) if ok.any() else np.nan)
            if ok.sum() > 10:
                row['spearman_BMI'] = stats.spearmanr(x[ok], s.BMI.to_numpy()[ok]).statistic
                row['spearman_age'] = stats.spearmanr(x[ok], s.age.to_numpy()[ok]).statistic
            if r7 is not None and n in R7_NONFAT and ok.sum() > 10:
                y = r7.reindex(s.PID)[n].to_numpy(); k = ok & np.isfinite(y)
                if k.sum() > 10 and np.std(y[k]) > 0:
                    rr = stats.spearmanr(x[k], y[k]); row.update(spearman_R7_fatlike=rr.statistic, p_R7=rr.pvalue, n_R7=int(k.sum()))
            cor.append(row)
    pd.concat(con).to_csv(D4 / 'fat_index_contrasts.csv', index=False)
    pd.concat(cur).to_csv(D4 / 'fat_index_curves.csv', index=False)
    C = pd.DataFrame(cor); C.to_csv(D4 / 'fat_index_correlations.csv', index=False)
    # scatter source for R7 comparison (PET/MRI and PET/CT, 6 curve organs)
    rows = []
    for co in ['PETMRI', 'PETCT']:
        f7 = R7RUN / '02_metrics' / 'matrices' / f'{co}__ff_P90.npy'
        if not f7.exists():
            continue
        r7 = pd.DataFrame(np.load(f7), columns=R7_NONFAT, index=pd.read_csv(R7RUN / '00_QC' / f'subjects_{co}.csv', dtype={'PID': str}).PID)
        M = mediator(co).set_index('PID')
        for n in CURVE_ORGANS:
            rows.append(pd.DataFrame(dict(cohort=co, organ=n, PID=M.index, fat_index=M[n].values, R7_fatlike=r7.reindex(M.index)[n].values)))
    if rows:
        pd.concat(rows).to_csv(D4 / 'fat_index_vs_R7.csv', index=False)
    print(pd.concat(con)[['cohort', 'organ', 'n', 'contrast', 'contrast_std', 'q_age']].round(3).to_string(),
          C[['cohort', 'organ', 'median', 'spearman_BMI', 'spearman_R7_fatlike']].round(3).to_string(), sep='\n', flush=True)
    mark('04_fat_descriptives')


if __name__ == '__main__':
    main()
