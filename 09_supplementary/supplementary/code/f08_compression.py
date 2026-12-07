"""Supplementary Fig. 8. Choice of the compression size K (pilot, PET/MRI).

Reads the finished pilot run of the spatially aware compression (age_pet_connectomes/01_spatial_compression_plateau.ipynb,
run pilot_f9a6df635d79: 50 calibration + 20 validation participants, stratified by age x sex; 19 validation
participants completed). Nothing is recompressed. Every metric compares the compressed network or organ distribution
with the exact full-voxel reference of the same scan.

Pass rule (final tolerances of the notebook): an organ passes if its normalised ED <= 0.02, relative SD error <= 0.10
and scaled quantile error <= 0.10; a participant passes at K if all organs pass, edge-rank rho >= 0.95 and network
NRMSE <= 0.02. K is the smallest grid value at which >= 75% of calibration participants pass at that K and at every
larger K, and >= 75% change by NRMSE <= 0.02 when K is increased further. The pass flags stored in network_metrics.csv
were written with stricter initial tolerances and are therefore recomputed here.
No participant identifiers are written (example participant shown without ID).
"""
import nibabel as nib
from sstyle import *

RUN = AGE / 'age_pet_connectomes/spatial_compression_results/pilot_f9a6df635d79'
TOL = dict(organ_ned=0.02, sd_rel=0.10, quantile_scaled=0.10, rho=0.95, network_nrmse=0.02, pass_fraction=0.75,
           adjacent_nrmse=0.02)
K_SEL = 4000
EX_ORGAN = 'liver'

net = pd.read_csv(RUN / 'network_metrics.csv')
org = pd.read_csv(RUN / 'organ_metrics.csv')
org['organ_pass'] = (org.organ_ned <= TOL['organ_ned']) & (org.sd_rel <= TOL['sd_rel']) & (org.quantile_scaled <= TOL['quantile_scaled'])
ap = org.groupby(['PID', 'split', 'K']).organ_pass.all().rename('all_organs_pass').reset_index()
net = net.drop(columns=['all_organs_pass', 'pass_all']).merge(ap, on=['PID', 'split', 'K'])
net['pass_all'] = net.all_organs_pass & (net.rho >= TOL['rho']) & (net.network_nrmse <= TOL['network_nrmse'])
KS = sorted(net.K.unique())


def choose_k(df):
    for K in KS[:-1]:
        rates = df[df.K >= K].groupby('K').pass_all.mean()
        here = df[df.K == K]
        if (rates >= TOL['pass_fraction']).all() and (here.larger_change_max <= TOL['adjacent_nrmse']).mean() >= TOL['pass_fraction']:
            return int(K)
    return None


cal, val = net[net.split == 'calibration'], net[net.split == 'validation']
k_cal = choose_k(cal)
assert k_cal == K_SEL, k_cal
assert cal.PID.nunique() == 50 and val.PID.nunique() == 19
val_rate = val[val.K == K_SEL].pass_all.mean()
assert np.isclose(val_rate, 18 / 19)

# participant-bootstrap 95% CIs of the split means (2,000 resamples)
rng = np.random.default_rng(20260909)
rows = []
for split, g in net.groupby('split'):
    pids = g.PID.unique()
    w = g.pivot(index='PID', columns='K')
    for m in ['rho', 'network_nrmse', 'pass_all', 'larger_change_max']:
        x = w[m].astype(float)
        b = np.stack([x.loc[rng.choice(pids, len(pids))].mean().values for _ in range(2000)])
        for j, K in enumerate(x.columns):
            rows.append(dict(split=split, K=K, metric=m, mean=x[K].mean(), lo=np.nanpercentile(b[:, j], 2.5),
                             hi=np.nanpercentile(b[:, j], 97.5), n=len(pids)))
ci = pd.DataFrame(rows)
summ = ci.pivot_table(index=['split', 'K'], columns='metric', values='mean').round(4)
summ.to_csv(CHK / 'sfig8_numbers.csv')
ci.to_csv(CHK / 'sfig8_network_ci.csv', index=False)
pd.Series(dict(K_selected=k_cal, n_calibration=cal.PID.nunique(), n_validation=val.PID.nunique(), validation_pass=val_rate,
               calibration_pass=cal[cal.K == K_SEL].pass_all.mean())).to_csv(CHK / 'sfig8_choice.csv')
print(summ.to_string()); print('K =', k_cal, 'validation pass', round(val_rate, 3))

# organ fidelity heat maps (calibration means; compressed organs only)
oc = org[(org.split == 'calibration') & org.compressed]
ned = oc.pivot_table(index='roi', columns='K', values='organ_ned').reindex(ORGANS)
sdr = oc.pivot_table(index='roi', columns='K', values='sd_rel').reindex(ORGANS)
nraw = org[org.split == 'calibration'].groupby('roi').n_raw.median().reindex(ORGANS)

# ---------------- example organ: raw voxels vs K = 4,000 points (no identifier shown)
sel = pd.read_csv(RUN / 'selected_subjects.csv')
ex = sel[(sel.split == 'calibration')].sort_values('selection_order').iloc[0]
img = nib.load(ex.pet); pet = img.get_fdata(dtype=np.float32) * float(ex.SUV_ratio)
seg = np.rint(nib.load(ex.organ).get_fdata(dtype=np.float32)).astype(int)
ijk = np.argwhere(seg == 4)                                   # liver in the local PET organ map
raw_xyz = nib.affines.apply_affine(img.affine, ijk); raw_suv = pet[tuple(ijk.T)]
z = np.load(RUN / 'subjects' / ex.PID / f'compressed_K{K_SEL}.npz')
c_xyz, c_suv, c_w = z[f'{EX_ORGAN}__xyz_mm'], z[f'{EX_ORGAN}__suv'], z[f'{EX_ORGAN}__weight']
assert np.isclose(c_w.sum(), len(raw_suv)) and np.isclose((c_w * c_suv).sum() / c_w.sum(), raw_suv.mean(), rtol=1e-6)
yc = np.median(raw_xyz[:, 1]); slab = 6.0                     # coronal slab of 12 mm through the organ centre
rs, cs = np.abs(raw_xyz[:, 1] - yc) <= slab, np.abs(c_xyz[:, 1] - yc) <= slab
ex_ned = org[(org.PID == ex.PID) & (org.K == K_SEL) & (org.roi == EX_ORGAN)].organ_ned.iloc[0]

SUVCMAP = mpl.colors.LinearSegmentedColormap.from_list('suv', ['#FDDBC7', '#F4A582', '#D6604D', '#B2182B', '#67001F'])
vmin, vmax = np.percentile(raw_suv, [2, 98])

F = Fig(183, 184)
xl = (raw_xyz[:, 0].min() - 5, raw_xyz[:, 0].max() + 5); zl = (raw_xyz[:, 2].min() - 5, raw_xyz[:, 2].max() + 5)
for x0, (xyz, suv, msk, size, ttl) in zip([14, 62], [
        (raw_xyz, raw_suv, rs, np.full(rs.sum(), 2.0), f'Voxels ({len(raw_suv):,} in organ)'),
        (c_xyz, c_suv, cs, 1.0 + 6 * c_w[cs] / c_w.max(), f'K = {K_SEL:,} weighted points')]):
    a = F.ax(x0, 10, 44, 44)
    a.scatter(xyz[msk, 0], xyz[msk, 2], c=suv[msk], s=size, cmap=SUVCMAP, vmin=vmin, vmax=vmax, lw=0)
    a.set_xlim(*xl); a.set_ylim(*zl); a.set_aspect('equal', adjustable='box')
    a.set_title(ttl, fontsize=5.6, pad=2)
    a.set_xlabel('x (mm)')
    if x0 == 14:
        a.set_ylabel('z (mm)')
    despine(a)
cax = F.ax(108, 18, 1.6, 28)
cb = F.fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(vmin, vmax), SUVCMAP), cax=cax)
cb.outline.set_visible(False); cax.tick_params(labelsize=4.8, length=1.5); cax.set_title('SUV', fontsize=5.0, pad=2)
F.tag(2, 4, 'a')
F.txt(14, 58.5, f'Liver of one calibration participant, coronal slab of {2 * slab:.0f} mm; point size, voxels represented',
      fontsize=4.8, color=MUTED)

b = F.ax(132, 10, 46, 40)
o = np.argsort(raw_suv); b.plot(raw_suv[o], np.arange(1, len(o) + 1) / len(o), color=GREY, lw=2.2, label='All voxels')
o = np.argsort(c_suv); b.step(c_suv[o], np.cumsum(c_w[o]) / c_w.sum(), where='post', color=RED, lw=0.8, ls='--',
                              label=f'K = {K_SEL:,}, weighted')
b.set_xlabel('SUV'); b.set_ylabel('Cumulative fraction of voxels')
b.legend(loc='lower right', fontsize=5.0, handlelength=1.6)
b.text(0.03, 0.97, f'normalised ED = {ex_ned:.1e}'.replace('e-0', ' × 10$^{-') + '}$', transform=b.transAxes,
       va='top', fontsize=5.0)
despine(b)
F.tag(122, 4, 'b')

# ---------------- network fidelity and pass rate against K
PAN = [('rho', 'Edge-rank correlation ρ\nwith full-voxel network', TOL['rho'], (0.94, 1.003), 'c'),
       ('network_nrmse', 'Network NRMSE', TOL['network_nrmse'], (0.008, 0.032), 'd'),
       ('pass_all', 'Participants passing\nall criteria', TOL['pass_fraction'], (-0.03, 1.05), 'e')]
for i, (m, lab, thr, yl, tag) in enumerate(PAN):
    p = F.ax(18 + i * 58, 72, 40, 34)
    for split, col, fc, dx in [('calibration', RED, RED, -40), ('validation', BLUE, 'white', 40)]:
        d = ci[(ci.split == split) & (ci.metric == m)].sort_values('K')
        p.fill_between(d.K + dx, d.lo, d.hi, color=col, alpha=0.15, lw=0)
        p.plot(d.K + dx, d['mean'], color=col, lw=0.8)
        p.scatter(d.K + dx, d['mean'], s=10, facecolors=fc, edgecolors=col, lw=0.7, zorder=3,
                  label=f'{split.capitalize()} (n = {d.n.iloc[0]})')
    p.axhline(thr, color=INK, ls='--', lw=0.6)
    p.axvline(K_SEL, color=MUTED, ls=':', lw=0.7)
    p.set_ylim(*yl); p.set_xticks([1000, 2000, 3000, 4000, 5000]); p.set_xticklabels(['1,000', '2,000', '3,000', '4,000', '5,000'])
    p.set_xlabel('Points per organ, K'); p.set_ylabel(lab)
    despine(p)
    F.tag(4 + i * 58, 66, tag)
    if m == 'pass_all':
        p.legend(loc='upper left', fontsize=4.8, handletextpad=0.3)
        p.text(K_SEL - 80, 0.06, f'K = {K_SEL:,}', ha='right', fontsize=4.8, color=MUTED)

# ---------------- organ fidelity heat maps
HCMAP = mpl.colors.LinearSegmentedColormap.from_list('err', ['#FFF5F0', '#FDDBC7', '#F4A582', '#D6604D', '#B2182B', '#67001F'])
for j, (mat, ttl, tag, fmt) in enumerate([(ned, 'Normalised ED of organ distribution', 'f', '{:.0e}'),
                                           (sdr, 'Relative error of organ SUV SD', 'g', '{:.2f}')]):
    h = F.ax(30 + j * 92, 126, 50, 46)
    v = mat.values.astype(float)
    im = h.imshow(np.ma.masked_invalid(v), cmap=HCMAP, vmin=0, vmax=np.nanmax(v), aspect='auto')
    h.set_facecolor(LIGHT)
    h.set_xticks(range(len(KS))); h.set_xticklabels([f'{k / 1000:g}k' for k in KS], fontsize=5.0)
    h.set_yticks(range(len(ORGANS)))
    h.set_yticklabels([LABEL[o] + ('' if np.isfinite(v[i]).any() else '*') for i, o in enumerate(ORGANS)] if j == 0 else [], fontsize=5.0)
    h.axvline(KS.index(K_SEL), color=INK, lw=0.6, ls=':')
    h.set_xlabel('Points per organ, K'); h.set_title(ttl, fontsize=5.8, pad=3)
    for s in h.spines.values():
        s.set_visible(False)
    h.tick_params(length=0)
    c_ = F.ax(82 + j * 92, 126, 1.6, 46)
    cb = F.fig.colorbar(im, cax=c_); cb.outline.set_visible(False); c_.tick_params(labelsize=4.6, length=1.5)
    if j == 0:
        cb.formatter = mpl.ticker.ScalarFormatter(useMathText=True); cb.formatter.set_powerlimits((0, 0)); cb.update_ticks()
        c_.yaxis.get_offset_text().set_fontsize(4.6)
    F.tag(4 + j * 92 if j == 0 else 4 + j * 92 + 14, 120, tag)
F.txt(30, 181, 'Grey, organ not compressed at that K (fewer voxels than K); *, never compressed '
      f'(median voxels: adrenal glands {nraw["adrenal_glands"]:.0f}, thyroid {nraw["thyroid_gland"]:.0f}).',
      fontsize=4.8, color=MUTED)
F.save('Supplementary_Fig_8')
