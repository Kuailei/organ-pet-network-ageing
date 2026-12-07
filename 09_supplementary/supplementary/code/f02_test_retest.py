"""Supplementary Fig. 2. Test–retest reproducibility of the projection onto the ageing direction (48 volunteers, two days).

s = Σ_e A_e W_e / σ_e with the primary-sample direction A and edge SDs σ (PET/MRI, n = 863; E7 axis).
The R1 run used the earlier axis (n = 870); it is recomputed here first to check that the pipeline reproduces R1
exactly, then with the primary axis. ICC(2,1) and bootstrap CIs follow R1 (seed 20261111, 2,000 participant resamples).
"""
from scipy import stats
from sstyle import *

NET = R1 / '03_networks'
inc = pd.read_csv(R1 / '00_QC/subject_inclusion.csv')
pids = inc.PID[inc.main_analysis].tolist()
sc = pd.read_csv(R1 / '08_source_data/FigS_scan_conditions.csv').set_index('PID').loc[pids]
r1 = pd.read_csv(R1 / '08_source_data/FigR1c_projection_s.csv').set_index('PID').loc[pids]
r1rel = pd.read_csv(R1 / '08_source_data/FigR1c_s_reliability.csv').iloc[0]

W = {}
for p in pids:
    for ses in ['Test', 'Retest']:
        d = np.load(NET / p / ses / 'connectome.npz', allow_pickle=True)
        names = list(d['roi_names'])
        W[p, ses] = (names, d['W'])


def proj(axis_csv):
    ax = pd.read_csv(axis_csv)
    out = np.zeros((len(pids), 2))
    for i, p in enumerate(pids):
        for k, ses in enumerate(['Test', 'Retest']):
            names, w = W[p, ses]
            ii = [names.index(a) for a in ax.organ_1]; jj = [names.index(b) for b in ax.organ_2]
            out[i, k] = float(ax.A.values @ (w[ii, jj] / ax.sigma.values))
    return out


def ms_parts(Y):  # Y (..., n, 2)
    n, k = Y.shape[-2], Y.shape[-1]
    g = Y.mean(axis=(-2, -1), keepdims=True)
    r = Y.mean(axis=-1, keepdims=True)
    c = Y.mean(axis=-2, keepdims=True)
    msr = k * ((r - g) ** 2).sum(axis=(-2, -1)) / (n - 1)
    msc = n * ((c - g) ** 2).sum(axis=(-2, -1)) / (k - 1)
    mse = ((Y - r - c + g) ** 2).sum(axis=(-2, -1)) / ((n - 1) * (k - 1))
    return msr, msc, mse


def icc21(Y):
    msr, msc, mse = ms_parts(Y)
    n, k = Y.shape[-2], Y.shape[-1]
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def summary(Y):
    n = len(Y)
    bidx = np.random.default_rng(20261111).integers(0, n, size=(2000, n))
    b = icc21(Y[bidx])
    d = Y[:, 1] - Y[:, 0]
    t = stats.t.ppf(.975, n - 1)
    wsd = np.sqrt((d ** 2).sum() / (2 * n))
    return dict(n=n, ICC21=icc21(Y), ICC21_boot_low=np.percentile(b, 2.5), ICC21_boot_high=np.percentile(b, 97.5),
                bias=d.mean(), bias_low=d.mean() - t * d.std(ddof=1) / np.sqrt(n), bias_high=d.mean() + t * d.std(ddof=1) / np.sqrt(n),
                P_paired_t=stats.ttest_rel(Y[:, 1], Y[:, 0]).pvalue, LoA_low=d.mean() - 1.96 * d.std(ddof=1),
                LoA_high=d.mean() + 1.96 * d.std(ddof=1), wSD=wsd, MDC95=1.96 * np.sqrt(2) * wsd,
                SD_test=Y[:, 0].std(ddof=1), SD_retest=Y[:, 1].std(ddof=1), mean_test=Y[:, 0].mean(), mean_retest=Y[:, 1].mean())


Yold = proj(AGE / 'R5_obesity_direction/runs/5cd2063a451c/02_age_axis/frozen_age_axis.csv')
assert np.allclose(Yold, r1[['s_Test', 's_Retest']].values, atol=1e-8), 'pipeline does not reproduce R1'
so = summary(Yold)
assert np.isclose(so['ICC21'], r1rel.ICC21) and np.isclose(so['ICC21_boot_low'], r1rel.ICC21_boot_low)
axis_e7 = SE / '03_R5/E7/02_age_axis/frozen_age_axis.csv'
Y = proj(axis_e7)
s7 = summary(Y)
norm_a = float(pd.read_csv(axis_e7).norm_a.iloc[0])
res = pd.DataFrame({'earlier axis (n = 870; R1 run)': so, 'primary axis (n = 863)': s7})
res.loc['expected s difference, 68 vs 41 y (= ‖a‖)'] = [np.nan, norm_a]
res.loc['interval between sessions, days: median (range)'] = ['', f'{sc.interval_scan_d.median():.0f} ({sc.interval_scan_d.min():.0f}–{sc.interval_scan_d.max():.0f})']
res.to_csv(CHK / 'sfig2_numbers.csv')
pd.DataFrame({'participant': [f'TR{i + 1:02d}' for i in range(len(pids))], 'age': sc.age.values, 'sex': sc.sex.values,
              's_Test': Y[:, 0], 's_Retest': Y[:, 1]}).to_csv(CHK / 'sfig2_source_s.csv', index=False)
print(res.to_string())

# ---------------- figure
# colour = age (one-hue sequential ramp, light = young, dark = old); red = agreement statistics
AGE_CMAP = mpl.colors.LinearSegmentedColormap.from_list('age', mpl.colormaps['Blues'](np.linspace(0.38, 0.95, 256)))
AGE_NORM = mpl.colors.Normalize(20, 65, clip=True)
age = sc.age.values.astype(float)
col = AGE_CMAP(AGE_NORM(age))
order = np.argsort(age)  # older participants drawn on top
DOT = dict(s=12, edgecolors='white', linewidths=0.3)

F = Fig(183, 62)
mean, diff = Y.mean(1), Y[:, 1] - Y[:, 0]
a = F.ax(14, 8, 42, 42)
lo, hi = Y.min() - 0.4, Y.max() + 0.4
a.plot([lo, hi], [lo, hi], ls='--', color=MUTED, lw=0.6, zorder=1)
a.scatter(Y[order, 0], Y[order, 1], c=col[order], zorder=2, **DOT)
a.set_xlim(lo, hi); a.set_ylim(lo, hi)
a.set_xlabel('Projection s, session 1'); a.set_ylabel('Projection s, session 2')
a.text(0.04, 0.97, f"ICC(2,1) = {s7['ICC21']:.2f}\n95% CI {s7['ICC21_boot_low']:.2f}–{s7['ICC21_boot_high']:.2f}\nn = {s7['n']}",
       transform=a.transAxes, va='top', fontsize=5.4)
cax = a.inset_axes([0.64, 0.09, 0.32, 0.035])
cb = F.fig.colorbar(mpl.cm.ScalarMappable(AGE_NORM, AGE_CMAP), cax=cax, orientation='horizontal', ticks=[20, 40, 60])
cb.outline.set_visible(False)
cax.tick_params(labelsize=4.8, length=1.5, pad=1)
cax.set_title('Age (years)', fontsize=5.0, pad=1.5)
despine(a)
F.tag(2, 4, 'a')

b = F.ax(72, 8, 40, 42)
mn = lambda v: f'{v:.2f}'.replace('-', '−')
b.axhspan(s7['LoA_low'], s7['LoA_high'], color=RED, alpha=0.07, lw=0, zorder=0)
b.axhline(0, color=GREY, lw=0.5, zorder=1)
b.axhline(s7['bias'], color=RED, lw=0.8, zorder=1)
for v in (s7['LoA_low'], s7['LoA_high']):
    b.axhline(v, color=RED, lw=0.6, ls='--', zorder=1)
b.scatter(mean[order], diff[order], c=col[order], zorder=2, **DOT)
b.text(1.0, s7['bias'], f" bias {mn(s7['bias'])}\n (95% CI {mn(s7['bias_low'])} to {mn(s7['bias_high'])})", transform=b.get_yaxis_transform(),
       va='center', fontsize=4.9, color=RED, clip_on=False)
b.text(1.0, s7['LoA_high'], f" +1.96 SD: {mn(s7['LoA_high'])}", transform=b.get_yaxis_transform(), va='center', fontsize=4.9, color=RED)
b.text(1.0, s7['LoA_low'], f" −1.96 SD: {mn(s7['LoA_low'])}", transform=b.get_yaxis_transform(), va='center', fontsize=4.9, color=RED)
b.set_xlabel('Mean of the two sessions'); b.set_ylabel('Session 2 − session 1')
despine(b)
F.tag(60, 4, 'b')

c = F.ax(148, 8, 31, 42)
for i in order:
    c.plot([0, 1], Y[i], color=col[i], lw=0.55, alpha=0.75, zorder=1)
c.scatter(np.zeros(len(Y)), Y[order, 0], c=col[order], zorder=2, **{**DOT, 's': 8})
c.scatter(np.ones(len(Y)), Y[order, 1], c=col[order], zorder=2, **{**DOT, 's': 8})
c.errorbar([-0.18, 1.18], Y.mean(0), yerr=Y.std(0, ddof=1), fmt='o', ms=3.2, color=RED, mec='white', mew=0.4,
           lw=0.8, capsize=1.5)
c.set_xticks([0, 1]); c.set_xticklabels(['Session 1', 'Session 2'])
c.set_xlim(-0.4, 1.4); c.set_ylabel('Projection s')
c.text(0.5, 1.0, f"paired t test P = {s7['P_paired_t']:.2f}", transform=c.transAxes, ha='center', va='bottom', fontsize=5.2)
despine(c)
F.tag(134, 4, 'c')
F.save('Supplementary_Fig_2')
