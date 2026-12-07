"""Stage 03: QC (fat-water swap, noise floor, HU plausibility) and final mediator tables (wide, per erosion)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r8_common import *  # noqa

D3 = RUN / '03_qc'


def main():
    ensure_dirs()
    ff = pd.read_csv(RUN / '01_dixon_ff' / 'ff_long.csv', dtype={'PID': str})
    zb = pd.read_csv(RUN / '01_dixon_ff' / 'sat_zbands.csv', dtype={'PID': str}).set_index('PID')
    m1 = ff[ff.erosion == 1].pivot(index='PID', columns='organ', values='median')
    q = pd.DataFrame(index=m1.index)
    q['sat_median'] = m1.subcutaneous_fat; q['liver_median'] = m1.liver; q['muscle_median'] = m1.skeletal_muscle; q['brain_median'] = m1.brain
    bands = {p: json.loads(zb.bands_json[p]) for p in q.index}
    q['n_bands'] = [len(bands[p]) for p in q.index]
    q['n_swapped_bands'] = [sum(b['swapped'] for b in bands[p]) for p in q.index]
    q['swapped_bands'] = [';'.join(f"{b['z_from']:.0f}mm:{b['median']:.0f}%" for b in bands[p] if b['swapped']) for p in q.index]
    q['local_swap'] = q.n_swapped_bands > 0
    q['global_swap'] = (q.sat_median < 50) | q.sat_median.isna() | (q.liver_median > 60) | (q.muscle_median > 60) | (q.n_swapped_bands >= .5 * q.n_bands)
    q['sat_below_70'] = q.sat_median < 70
    q['excluded'] = q.global_swap
    q['reason'] = np.where(q.global_swap, 'global fat-water swap criterion', '')
    q.reset_index().to_csv(D3 / 'dixon_qc.csv', index=False)
    s = subjects('PETMRI')
    for e in (0, 1, 2):
        w = ff[ff.erosion == e].pivot(index='PID', columns='organ', values='median').reindex(index=s.PID, columns=NAMES)
        w.loc[w.index.isin(q.index[q.excluded])] = np.nan
        w.reset_index().to_csv(D3 / f'mediator_PETMRI_dixon_ff_e{e}.csv', index=False)
    # CT
    hu = pd.read_csv(RUN / '02_ct_hu' / 'hu_long.csv', dtype={'PID': str})
    h1 = hu[hu.erosion == 1].pivot(index='PID', columns='organ', values='median')
    c = pd.DataFrame(index=h1.index)
    c['liver_HU'] = h1.liver; c['spleen_HU'] = h1.spleen
    c['liver_flag'] = (h1.liver > 100) | (h1.liver < -100)
    c['n_missing_organs'] = h1[NAMES].isna().sum(1)
    c['excluded'] = c.liver_flag
    c['reason'] = np.where(c.liver_flag, 'liver HU median outside -100..100 (contrast or segmentation error)', '')
    c.reset_index().to_csv(D3 / 'ct_qc.csv', index=False)
    sc = subjects('PETCT')
    for e in (0, 1, 2):
        w = -hu[hu.erosion == e].pivot(index='PID', columns='organ', values='median').reindex(index=sc.PID, columns=NAMES)
        w.loc[w.index.isin(c.index[c.excluded])] = np.nan
        w.reset_index().to_csv(D3 / f'mediator_PETCT_ct_fat_index_e{e}.csv', index=False)
        if e == 1:
            w2 = w.copy(); w2['liver'] = w['liver'] - w['spleen']            # -(liver - spleen) HU
            w2.reset_index().to_csv(D3 / 'mediator_PETCT_ct_fat_index_liverminusspleen_e1.csv', index=False)
    hs = hu[hu.erosion == 1].groupby('organ')['median'].describe().round(1)
    hs.to_csv(D3 / 'hu_distribution.csv')
    res = dict(PETMRI=dict(n=len(q), global_swap=int(q.global_swap.sum()), local_swap_subjects=int(q.local_swap.sum()), local_swap_only=int((q.local_swap & ~q.global_swap).sum()),
                           swapped_bands_total=int(q.n_swapped_bands.sum()),
                           excluded=int(q.excluded.sum()), sat_below_70=int(q.sat_below_70.sum()),
                           sat_median_quantiles=q.sat_median.quantile([.01, .05, .5, .95]).to_dict(),
                           brain_noise_floor=q.brain_median.describe().to_dict(), brain_missing=int(q.brain_median.isna().sum()),
                           excluded_list=q[q.excluded][['reason', 'sat_median', 'liver_median', 'muscle_median', 'swapped_bands']].reset_index().to_dict('records')),
               PETCT=dict(n=len(c), liver_flag=int(c.liver_flag.sum()), excluded=int(c.excluded.sum()),
                          organ_missing=h1[NAMES].isna().sum().to_dict(), excluded_list=c[c.excluded].reset_index().to_dict('records')))
    js(res, D3 / 'qc_summary.json')
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if 'list' not in kk} for k, v in res.items()}, default=str, indent=1), flush=True)
    mark('03_qc', dict(PETMRI_excluded=res['PETMRI']['excluded'], PETCT_excluded=res['PETCT']['excluded']))


if __name__ == '__main__':
    main()
