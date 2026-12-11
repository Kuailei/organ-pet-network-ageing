"""Supplementary Table 13 (S12 until 2026-12-09). Fidelity of the K = 4,000 compression by node (pilot, PET/MRI; companion of Supplementary Fig. 8).

Reads the pilot run age_pet_connectomes/spatial_compression_results/pilot_f9a6df635d79 (69 completed participants:
50 calibration, 19 validation). Organ errors compare the weighted compressed points with all voxels of the same organ
(notebook definitions): scale = max(|mean|, SD) of the voxel SUVs; normalised ED = energy distance / scale; relative SD
error = |SD_c − SD| / SD; scaled quantile error = max |ΔP5|, |ΔP50|, |ΔP95| / scale. Organ criteria: normalised ED ≤ 0.02,
relative SD error ≤ 0.10, scaled quantile error ≤ 0.10. Errors are summarised over the participants whose organ was
compressed (an uncompressed organ is exact). No participant identifiers are written.
"""
from sstyle import *

RUN = AGE / 'age_pet_connectomes/spatial_compression_results/pilot_f9a6df635d79'
K = 4000
o = pd.read_csv(RUN / 'organ_metrics.csv')
o = o[o.K == K].copy()
o['organ_pass'] = (o.organ_ned <= 0.02) & (o.sd_rel <= 0.10) & (o.quantile_scaled <= 0.10)
n = o.PID.nunique()
assert n == 69 and o.groupby('split').PID.nunique().to_dict() == {'calibration': 50, 'validation': 19}
assert (o.compressed == (o.n_raw > K)).all() and (o.mean_rel.abs() < 1e-6).all()    # mean SUV preserved exactly


def med_max(x, f):
    return f'{f(np.median(x))} ({f(np.max(x))})'


rows = []
for r in ORGANS:
    g = o[o.roi == r]; c = g[g.compressed]
    assert len(g) == n
    row = {'Node': LABEL[r],
           'PET voxels, median (range)': f'{np.median(g.n_raw):,.0f} ({g.n_raw.min():,}–{g.n_raw.max():,})',
           f'Compressed at K = {K:,}, n of {n}': f'{len(c)}'}
    if len(c):
        row['Normalised ED × 10⁴, median (max)'] = med_max(c.organ_ned, lambda v: f'{v * 1e4:.1f}')
        row['Relative SD error, median (max)'] = med_max(c.sd_rel, lambda v: f'{v:.3f}')
        row['Scaled quantile error, median (max)'] = med_max(c.quantile_scaled, lambda v: f'{v:.3f}')
    else:
        row.update({'Normalised ED × 10⁴, median (max)': 'not compressed', 'Relative SD error, median (max)': '—',
                    'Scaled quantile error, median (max)': '—'})
    row['Met organ criteria, % of participants'] = f'{100 * g.organ_pass.mean():.0f}'
    rows.append(row)
t = pd.DataFrame(rows)
t.to_csv(TAB / 'Table_S13.csv', index=False)

# network-level numbers quoted in the table note (checked against the Supplementary Fig. 8 output)
nw = pd.read_csv(CHK / 'sfig8_numbers.csv').set_index(['split', 'K']).xs(K, level='K')
note = {s: dict(rho=nw.loc[s, 'rho'], nrmse=nw.loc[s, 'network_nrmse'], passed=nw.loc[s, 'pass_all']) for s in nw.index}
assert abs(note['calibration']['passed'] - 38 / 50) < 1e-3 and abs(note['validation']['passed'] - 18 / 19) < 1e-3
assert round(note['calibration']['nrmse'], 3) == 0.014 and round(note['validation']['nrmse'], 3) == 0.013
assert min(note['calibration']['rho'], note['validation']['rho']) >= 0.999
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
print(t.to_string()); print(note)
