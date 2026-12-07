#!/usr/bin/env python3
"""R10 step 2: tests 1 and 2 of the blood-pool hypothesis (PET/MRI, n = 862, same subjects and model as Figure 4).

Test 1  blood-pool SUV (aorta core, vena cava core) ~ age per 10 y + sex + BMI (OLS, HC3), as % of the cohort mean
        (same scaling as Figure 4c), plus log-scale % per 10 y.
Test 2  Figure 4b shift function of the spleen (P5 ... P95 of the participant's own K4000 voxels) and Figure 4c organ
        mean slopes, recomputed after dividing by the participant's aorta-core median SUV; raw and liver-normalized
        versions computed the same way for comparison. Vena cava normalization as a sensitivity check.
Inputs: results/blood_pool_PETMRI.csv (step 1); K4000 caches via organ_distribution_age/code/make_distribution_figure_v5.load
Outputs: results/test1_blood_pool_age.csv, test2_shift_function.csv, test2_organ_slopes.csv, R10_blood_pool.{pdf,png}
"""
import importlib.util
import os
from pathlib import Path
os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
R = AGE / 'R10_blood_pool/results'
spec = importlib.util.spec_from_file_location('v5', AGE / 'organ_distribution_age/code/make_distribution_figure_v5.py')
v5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5)
Q = v5.Q


def fit(d, y):
    f = smf.ols('y ~ ad + male + BMI', data=d.assign(y=np.asarray(y, float), ad=d.age / 10)).fit(cov_type='HC3')
    lo, hi = f.conf_int().loc['ad']
    m = np.mean(y)
    return dict(pct=100 * f.params['ad'] / m, lo=100 * lo / m, hi=100 * hi / m, p=f.pvalues['ad'])


def main():
    s, pts, qd, md = v5.load()
    bp = pd.read_csv(R / 'blood_pool_PETMRI.csv')
    assert 'error' not in bp or bp['error'].isna().all(), bp[bp['error'].notna()]
    md = md.merge(bp, on='PID')
    print('n', len(md), 'aorta core voxels median', md.aorta_n_core.median(), 'min', md.aorta_n_core.min())
    print('spleen K4000 vs raw image mean, r =', np.corrcoef(md.spleen, md.spleen_mean_raw)[0, 1].round(4))

    # ---- test 1
    t1 = []
    for col, lab in (('aorta_median', 'Aorta core median'), ('aorta_mean', 'Aorta core mean'),
                     ('aorta_median_all', 'Aorta all voxels median'), ('vena_cava_median', 'Vena cava core median'),
                     ('liver', 'Liver mean (K4000)'), ('spleen', 'Spleen mean (K4000)')):
        r = fit(md, md[col]); f = smf.ols('y ~ ad + male + BMI', data=md.assign(y=np.log(md[col]), ad=md.age / 10)).fit(cov_type='HC3')
        t1.append(dict(measure=lab, cohort_mean=md[col].mean(), **r, log_pct=100 * (np.exp(f.params['ad']) - 1)))
    for a, b in (('spleen', 'aorta_median'), ('liver', 'aorta_median'), ('spleen', 'liver')):
        y = md[a] / md[b]; r = fit(md, y)
        t1.append(dict(measure=f'{a} / {b}', cohort_mean=y.mean(), **r, log_pct=np.nan))
    t1 = pd.DataFrame(t1); t1.to_csv(R / 'test1_blood_pool_age.csv', index=False)
    print(t1.round(4).to_string())

    # ---- test 2: shift function, spleen (and muscle, liver for reference)
    norm = {'raw': None, 'liver': md.set_index('PID').liver, 'aorta': md.set_index('PID').aorta_median,
            'vena_cava': md.set_index('PID').vena_cava_median}
    rows = []
    for o in ('spleen', 'skeletal_muscle', 'pancreas', 'vertebrae'):
        d = qd[qd.organ == o].copy()
        for nm, ref in norm.items():
            for q in Q:
                y = d[f'P{q}'] if ref is None else d[f'P{q}'] / d.PID.map(ref).values
                rows.append(dict(organ=o, norm=nm, percentile=q, **fit(d, y)))
    sf = pd.DataFrame(rows); sf.to_csv(R / 'test2_shift_function.csv', index=False)
    print(sf[(sf.organ == 'spleen') & sf.percentile.isin([5, 25, 50, 75, 90, 95])].pivot_table(index='percentile', columns='norm', values=['pct', 'p']).round(3).to_string())

    # ---- test 2: organ means
    rows = []
    for o in v5.NAMES:
        for nm, ref in norm.items():
            y = md[o] if ref is None else md[o] / md.PID.map(ref).values
            rows.append(dict(organ=o, norm=nm, **fit(md, y)))
    sl = pd.DataFrame(rows); sl.to_csv(R / 'test2_organ_slopes.csv', index=False)
    print(sl.pivot_table(index='organ', columns='norm', values='pct').round(2).sort_values('raw').to_string())

    # ---- figure (internal summary)
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 6, 'axes.linewidth': 0.5, 'pdf.fonttype': 42})
    fig, ax = plt.subplots(1, 3, figsize=(183 / 25.4, 60 / 25.4), gridspec_kw=dict(width_ratios=[1, 1.1, 1.1], wspace=0.55))
    a = ax[0]                       # aorta (red) and vena cava (blue): donors, OLS fit + 95% CI band, decade medians
    grid = pd.DataFrame(dict(ad=np.linspace(2.0, 8.5, 60), male=md.male.mean(), BMI=md.BMI.mean()))
    bins = np.arange(20, 90, 10)
    handles = []
    for col, lab, c, dx in (('aorta_median', 'Aorta', '#C0392B', -0.8), ('vena_cava_median', 'Vena cava', '#2166AC', 0.8)):
        a.scatter(md.age + dx, md[col], s=1.6, color=c, alpha=0.28, lw=0, zorder=1)
        f = smf.ols('y ~ ad + male + BMI', data=md.assign(y=md[col], ad=md.age / 10)).fit(cov_type='HC3')
        pr = f.get_prediction(grid).summary_frame()
        a.fill_between(grid.ad * 10, pr.mean_ci_lower, pr.mean_ci_upper, color=c, alpha=0.18, lw=0, zorder=2)
        a.plot(grid.ad * 10, pr['mean'], color=c, lw=1.1, zorder=3)
        med = [md[col][(md.age >= b) & (md.age < b + 10)].median() for b in bins]
        a.plot(bins + 5 + dx, med, 'o', ms=3.2, mfc=c, mec='white', mew=0.5, zorder=4)
        r = t1.set_index('measure').loc[f'{lab} core median']
        handles.append(plt.Line2D([], [], color=c, marker='o', ms=3.2, mfc=c, mec='white', mew=0.5, lw=1.1,
                                  label=f'{lab}: {r.pct:+.1f}% per 10 y ({r.lo:.1f}–{r.hi:.1f}), P = {r.p:.0e}'.replace('e-0', 'e-')))
    a.legend(handles=handles, loc='lower left', bbox_to_anchor=(0, 0.0), frameon=False, fontsize=5, handlelength=1.6,
             labelcolor='#222222')
    a.set_title('Blood pool SUV', fontsize=6)
    a.set_xlabel('Age (years)'); a.set_ylabel('SUV (core median of vessel lumen)')
    a.set_ylim(0, np.percentile(md.aorta_median, 99.5) * 1.1); a.set_xlim(17, 90)
    a = ax[1]
    sp = sf[sf.organ == 'spleen']
    for nm, c, lab in (('raw', '#54278F', 'Raw SUV'), ('liver', '#8a8985', '÷ liver'), ('aorta', '#B2182B', '÷ aorta blood pool')):
        z = sp[sp.norm == nm]
        a.fill_between(z.percentile, z.lo, z.hi, color=c, alpha=0.15, lw=0); a.plot(z.percentile, z.pct, color=c, lw=1, label=lab)
    a.axhline(0, color='k', lw=0.5); a.set_xticks([5, 25, 50, 75, 95], ['P5', 'P25', 'P50', 'P75', 'P95'])
    a.set_ylabel('Spleen SUV change per 10 y (%)'); a.set_title('Spleen shift function', fontsize=6); a.legend(frameon=False, fontsize=5)
    a = ax[2]
    w = sl.pivot_table(index='organ', columns='norm', values='pct').sort_values('raw')
    y = np.arange(len(w))
    a.scatter(w.raw, y, s=8, c='#8a8985', label='Raw SUV', zorder=3); a.scatter(w.aorta, y, s=8, c='#B2182B', label='÷ aorta', zorder=3)
    for i, (rw, ao) in enumerate(zip(w.raw, w.aorta)): a.plot([rw, ao], [i, i], color='#cccccc', lw=0.6, zorder=1)
    a.set_yticks(y, [v5.NAMES[o] for o in w.index], fontsize=5); a.axvline(0, color='k', lw=0.5)
    a.set_xlabel('Mean SUV change per 10 y (%)'); a.legend(frameon=False, fontsize=5, loc='lower right')
    for x in ax:
        for sp_ in ('top', 'right'): x.spines[sp_].set_visible(False)
    for ext in ('pdf', 'png'):
        fig.savefig(R / f'R10_blood_pool.{ext}', dpi=300, bbox_inches='tight')


if __name__ == '__main__':
    main()
