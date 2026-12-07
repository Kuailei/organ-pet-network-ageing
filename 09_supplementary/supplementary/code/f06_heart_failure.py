"""Supplementary Fig. 6. Heart-failure analyses: cohorts, dose check, same-scanner reference, the HFrEF–NICMS difference
on the 78-edge ageing direction and sensitivity of the within-cohort age effects. Reads figure5_bmi_hf results.

No patient identifiers are shown.
"""
from sstyle import *

# ---------------- data
ages = {'Healthy PET/CT': pd.read_csv(R7 / '00_QC/subjects_PETCT.csv').age.values,
        'NICMS': pd.read_csv(F5 / 'nicms/results/conversion.csv').age.values,
        'HFrEF': pd.read_csv(F5 / 'anzhen/qc/step0_inventory.csv').age.values}
assert [len(v) for v in ages.values()] == [220, 62, 122]
dose = pd.read_csv(F5 / 'amendment2_reseg/results/dose_check/window_dose_fraction.csv')
med = dose.window_fraction.median()
flag = dose.window_fraction < med / 3
assert flag.sum() == 2
xs = pd.read_csv(F5 / 'nicms/results/cross_sectional.csv')
xs = xs[(xs.version == 'raw') & (xs.sigma == 'frozen sigma')].set_index('comparison')
a78 = pd.read_csv(F5 / 'results/A78_axis.csv')
a78['D'] = np.load(F5 / 'nicms/results/D_hf_vs_nicms_raw.npy')
hv = xs.loc['HFrEF vs NICMS']
assert np.isclose(np.dot(a78.A, a78.D), hv.c) and np.isclose(np.linalg.norm(a78.D), hv.norm_D)
oc = pd.read_csv(F5 / 'nicms/results/organ_contrib.csv'); oc = oc[(oc.comparison == 'HFrEF vs NICMS') & (oc.version == 'raw')].set_index('organ')
dr = pd.concat([pd.read_csv(F5 / 'within_age_direction/results/direction.csv'),
                pd.read_csv(F5 / 'within_age_direction/results/sensitivity.csv')], ignore_index=True)
ct = pd.read_csv(F5 / 'within_age_direction/results/contrast.csv')
ct = ct[ct.contrast == 'HFrEF - NICMS'].set_index('version')
norm_a78 = float(np.linalg.norm(a78.a))

share = 1 - (xs.loc['HFrEF vs healthy (amendment 2)', 'c'] - xs.loc['NICMS vs healthy', 'c']) / xs.loc['HFrEF vs healthy (amendment 2)', 'c']
num = {'age_mean_sd': {k: f'{v.mean():.1f} ± {v.std(ddof=1):.1f} ({v.min():.0f}–{v.max():.0f})' for k, v in ages.items()},
       'HF_older_than_oldest_NICMS': int((ages['HFrEF'] > ages['NICMS'].max()).sum()),
       'dose_window_median': med, 'dose_flagged_fraction': dose.window_fraction[flag].round(3).tolist(),
       'dose_flagged_robust_z': dose.robust_z[flag].round(2).tolist(), 'dose_flagged_k': dose.k_correction[flag].round(2).tolist(),
       'share_of_HF_vs_healthy_due_to_NICMS_shift': (xs.loc['NICMS vs healthy', 'c'] / xs.loc['HFrEF vs healthy (amendment 2)', 'c']),
       'HF_vs_NICMS_c': hv.c, 'HF_vs_NICMS_cos': hv.cosine, 'HF_vs_NICMS_cos_ci': (hv.cosine_ci_low, hv.cosine_ci_high), 'HF_vs_NICMS_normD': hv.norm_D,
       'HF_vs_NICMS_P_QAP': hv.P_QAP, 'norm_a78': norm_a78}
pd.Series(num).to_csv(CHK / 'sfig6_numbers.csv'); print(pd.Series(num).to_string())
dr.to_csv(CHK / 'sfig6_within_cohort_versions.csv', index=False)

# ---------------- figure
F = Fig(183, 118)
GC = {'Healthy PET/CT': GREY, 'NICMS': BLUE, 'HFrEF': RED}
a = F.ax(14, 9, 36, 36)
rng_ = np.random.default_rng(1)
for i, (k, v) in enumerate(ages.items()):
    vp = a.violinplot(v, positions=[i], widths=0.75, showextrema=False)
    for b in vp['bodies']:
        b.set_facecolor(GC[k]); b.set_alpha(0.35); b.set_edgecolor('none')
    a.scatter(i + rng_.uniform(-0.12, 0.12, len(v)), v, s=2.5, c=GC[k] if k != 'Healthy PET/CT' else MUTED, lw=0, alpha=0.8)
    a.text(i, 88, f'n = {len(v)}', ha='center', fontsize=5)
a.axhline(ages['NICMS'].max(), color=BLUE, ls=':', lw=0.6)
a.text(2.45, ages['NICMS'].max() + 0.8, 'oldest\nNICMS', fontsize=4.6, color=BLUE, ha='right', va='bottom')
a.set_xticks(range(3)); a.set_xticklabels(['Healthy\nPET/CT', 'NICMS\n(mCT)', 'HFrEF\n(mCT)'])
a.set_ylabel('Age (years)'); a.set_ylim(15, 92)
despine(a)
F.tag(2, 4, 'a')

b = F.ax(64, 9, 36, 36)
b.scatter(dose.uptake_min[~flag], dose.window_fraction[~flag], s=5, c=RED_L, lw=0, alpha=0.7)
b.scatter(dose.uptake_min[flag], dose.window_fraction[flag], s=14, facecolors='none', edgecolors=INK, lw=0.8, label='rescaled (n = 2)')
b.axhline(med, color=INK, lw=0.6); b.axhline(med / 3, color=INK, lw=0.6, ls='--')
b.text(1.0, med, ' median', transform=b.get_yaxis_transform(), fontsize=4.8, va='center')
b.text(1.0, med / 3, ' ⅓ median', transform=b.get_yaxis_transform(), fontsize=4.8, va='center', color=INK)
b.set_xlabel('Uptake time (min)'); b.set_ylabel('Activity in anatomical window /\ndecayed recorded dose')
b.set_ylim(0, 0.6)
b.legend(loc='lower right', fontsize=4.9, handletextpad=0.2)
despine(b)
F.tag(52, 4, 'b')

c = F.ax(128, 9, 50, 36)
rows = [('NICMS vs healthy', 'NICMS vs healthy PET/CT\n(scanner + population)', BLUE),
        ('HFrEF vs healthy (amendment 2)', 'HFrEF vs healthy PET/CT', RED_L),
        ('HFrEF vs NICMS', 'HFrEF vs NICMS\n(same scanner, primary)', RED)]
for i, (k, lab, col) in enumerate(rows[::-1]):
    r = xs.loc[k]
    c.barh(i, r.c, color=col, alpha=0.45, height=0.55)   # light fill so the value labels stay readable
    c.hlines(i, r.c_ci_low, r.c_ci_high, color=INK, lw=0.8)
    c.text(r.c_ci_high + 0.06, i, f'{r.c:.2f}'.replace('-', '−'), va='center', fontsize=5.2)
c.set_yticks(range(3)); c.set_yticklabels([r[1] for r in rows[::-1]], fontsize=5.2)
c.axvline(0, color=INK, lw=0.5)
c.set_xlabel('Projection c on A$_{78}$ (σ units)\n← opposite to ageing    ageing-like →')
c.set_xlim(-1.9, 1.0)
despine(c)
F.tag(104, 4, 'c')

d = F.ax(14, 66, 40, 38)
d.scatter(a78.a, a78.D, s=7, c=RED, lw=0, alpha=0.8)
d.axhline(0, color=GREY, lw=0.5); d.axvline(0, color=GREY, lw=0.5)
d.set_xlabel('Age effect a, PET/MRI (σ)'); d.set_ylabel('HFrEF − NICMS, D (σ)')
d.set_title(f'78 edges; cos = {hv.cosine:.2f} ({hv.cosine_ci_low:.2f} to {hv.cosine_ci_high:.2f})\n||D|| = {hv.norm_D:.2f}; QAP P = {hv.P_QAP:.2f}'.replace('-', '−'), fontsize=5.0, pad=3)
despine(d)
F.tag(2, 60, 'd')

e = F.ax(70, 66, 40, 38)
o = oc.reindex([x for x in ORGANS if x in oc.index]).sort_values('C')
yy = np.arange(len(o))
e.hlines(yy, o.C_ci_low, o.C_ci_high, color=RED, lw=0.7)
e.scatter(o.C, yy, s=9, c=RED, lw=0, zorder=3)
e.axvline(0, color=INK, lw=0.5)
e.set_yticks(yy); e.set_yticklabels([LABEL[k] for k in o.index], fontsize=5.0)
e.set_xlabel('Organ contribution C$_j$ to c')
e.text(0.98, 0.03, f'Σ C$_j$ = c = {hv.c:.2f}'.replace('-', '−'), transform=e.transAxes, ha='right', fontsize=4.9)
despine(e)
F.tag(56, 60, 'e')

f = F.ax(132, 66, 46, 38)
VER = [('primary', 'Primary'), ('bmi', '+ BMI'), ('age35_73', 'Age 35–73 y'), ('k4', 'k = 4')]
COH = [('healthy', 'Healthy PET/CT', GREY, 'o'), ('NICMS', 'NICMS', BLUE, 's'), ('HFrEF', 'HFrEF', RED, 'D')]
for j, (ck, cl, col, mk) in enumerate(COH):
    for i, (v, vl) in enumerate(VER):
        r = dr[(dr.version == v) & (dr.cohort == ck)].iloc[0]
        x = i + (j - 1) * 0.22
        f.vlines(x, r.c_lo, r.c_hi, color=col if ck != 'healthy' else MUTED, lw=0.8)
        f.scatter(x, r.c, s=11, marker=mk, c=col if ck != 'healthy' else MUTED, lw=0, zorder=3, label=cl if i == 0 else None)
f.axhline(norm_a78, color=INK, ls='--', lw=0.6)
f.text(-0.45, norm_a78 + 0.08, f'PET/MRI {norm_a78:.2f}', fontsize=4.6, ha='left', va='bottom')
f.axhline(0, color=GREY, lw=0.4)
f.set_xticks(range(len(VER))); f.set_xticklabels([v[1] for v in VER], fontsize=5.2)
for i, (v, vl) in enumerate(VER):
    r = ct.loc[v]
    f.text(i, -0.95, f'Δ {r.dc:.2f}\n({r.dc_lo:.1f} to {r.dc_hi:.1f})'.replace('-', '−'), ha='center', va='top', fontsize=4.3, color=RED)
f.set_ylim(-0.5, 4.6)
f.set_ylabel('Age effect along A$_{78}$, 41→68 y')
f.legend(loc='upper left', fontsize=4.8, ncol=3, handletextpad=0.1, columnspacing=0.7, bbox_to_anchor=(-0.02, 1.08))
despine(f)
F.tag(118, 60, 'f')
F.txt(132, 112.5, 'Δ, HFrEF − NICMS (95% CI)', fontsize=4.6, color=RED)
F.save('Supplementary_Fig_6')
