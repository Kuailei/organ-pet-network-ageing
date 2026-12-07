"""Stage 01: objective screening of every subject (incl. young reference) in both cohorts -> EX list (sensitivity only).
Inputs: R3b technical covariates (DICOM) and R3G global uptake level m. Criteria pre-specified in CONFIG['EX_rules']."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from se_lib import *  # noqa
from concurrent.futures import ProcessPoolExecutor

WIN = ('2023-07-01', '2023-09-30')


def pct(x, v):
    x = x[np.isfinite(x)]
    return float((x < v).mean() * 100 + (x == v).mean() * 50) if np.isfinite(v) else np.nan


def screen(co):
    t = pd.read_csv(R3B / '02_tech_covariates' / f'tech_covariates_{co}.csv', dtype={'PID': str})
    lv = pd.read_csv(R3G / '02_global_level' / f'global_level_{co}.csv', dtype={'PID': str})[['PID', 'm_median']]
    t = t.drop(columns=['m_median'], errors='ignore').merge(lv, on='PID', how='right', validate='one_to_one')
    tab = table(co)[['PID', 'is_ref']]
    t = tab.merge(t.drop(columns=['is_ref'], errors='ignore'), on='PID', how='left', validate='one_to_one')
    m, dk = t.m_median.to_numpy(float), t.dose_MBq_per_kg.to_numpy(float)
    q = lambda x, p: np.nanquantile(x, p)
    t['C1'] = (m < q(m, .005)) | (m > q(m, .995))
    t['C2'] = ((dk < q(dk, .01)) & (m > q(m, .99))) | ((dk > q(dk, .99)) & (m < q(m, .01)))
    t['C3'] = t.glucose.astype(float) > 11.1
    t['C4'] = t.series_status.astype(str).eq('no_FDG_PET_series_found') | t.dose_MBq.isna() | t.injection_ts.isna()
    t['C5'] = (t.uptake_min < 40) | (t.uptake_min > 120)
    # ---- C6 batch check
    t['date'] = pd.to_datetime(t.scan_date_iso, errors='coerce')
    iso = t.date.dt.isocalendar()
    t['week'] = iso.year.astype('Int64').astype(str) + '-W' + iso.week.astype('Int64').astype(str).str.zfill(2)
    wk = t.groupby('week').m_median.agg(n='size', median='median', q25=lambda x: x.quantile(.25), q75=lambda x: x.quantile(.75)).reset_index()
    wk['week_start'] = [t.date[t.week == w].min().strftime('%Y-%m-%d') if t.date[t.week == w].notna().any() else None for w in wk.week]
    t['C6'] = False
    c6 = dict(window=WIN, applied=co == 'PETMRI')
    if co == 'PETMRI':
        inw = t.date.between(*map(pd.Timestamp, WIN))
        outside = t.m_median[~inw & t.date.notna()]
        p5, p95 = outside.quantile([.05, .95])
        med = outside.median(); mad = 1.4826 * (outside - med).abs().median()
        ww = t[inw].groupby('week').m_median.median()
        bad_weeks = ww[(ww < p5) | (ww > p95)]
        c6.update(n_window=int(inw.sum()), outside_median=med, outside_mad_scaled=mad, outside_P5=p5, outside_P95=p95,
                  window_weekly_medians=ww.to_dict(), weeks_outside_P5_P95=bad_weeks.to_dict(), batch_problem=bool(len(bad_weeks)))
        from scipy import stats
        c6['mannwhitney_window_vs_outside_p'] = float(stats.mannwhitneyu(t.m_median[inw], outside).pvalue) if inw.sum() > 2 else None
        if len(bad_weeks):
            t['C6'] = inw & ((t.m_median < med - 3 * mad) | (t.m_median > med + 3 * mad))
        t[inw].assign(m_pct=[pct(m, v) for v in t.m_median[inw]]).sort_values('date')[
            ['PID', 'scan_date_iso', 'week', 'age', 'is_ref', 'm_median', 'm_pct', 'dose_MBq_per_kg', 'uptake_min', 'glucose', 'C1', 'C6']] \
            .to_csv(RUN / '01_screening' / 'C6_window_2023_07_09_PETMRI.csv', index=False)
    wk.to_csv(RUN / '01_screening' / f'weekly_m_{co}.csv', index=False)
    t[['PID', 'scan_date_iso', 'week', 'm_median', 'is_ref']].to_csv(RUN / '01_screening' / f'm_by_date_{co}.csv', index=False)
    t['E7'] = t.PID.isin(E7) if co == 'PETMRI' else False
    crit = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6']
    t['criteria'] = t[crit].apply(lambda r: ';'.join(c for c in crit if r[c]), axis=1)
    t['in_EX'] = t.E7 | t[['C1', 'C2', 'C3', 'C4', 'C6']].any(axis=1)
    t['m_pct'] = [pct(m, v) for v in m]
    t['dose_kg_pct'] = [pct(dk, v) for v in dk]
    t['cohort'] = co
    return t, c6


def main():
    ensure_dirs()
    out = RUN / '01_screening'
    rows, c6s = [], {}
    for co in ['PETMRI', 'PETCT']:
        t, c6 = screen(co)
        rows.append(t); c6s[co] = c6
    t = pd.concat(rows, ignore_index=True)
    cols = ['cohort', 'PID', 'E7', 'in_EX', 'criteria', 'age', 'is_ref', 'm_median', 'm_pct', 'dose_MBq_per_kg', 'dose_kg_pct', 'glucose',
            'uptake_min', 'scan_date_iso', 'series_status']
    flagged = t[t.E7 | t.criteria.ne('')][cols].sort_values(['cohort', 'in_EX', 'PID'], ascending=[True, False, True])
    flagged.to_csv(out / 'flagged_subjects.csv', index=False)
    ex = t[t.in_EX].assign(in_reference=lambda x: x.is_ref, criteria=lambda x: np.where(x.E7, 'E7' + np.where(x.criteria.ne(''), ';', '') + x.criteria, x.criteria))
    ex[['cohort', 'PID', 'criteria', 'in_reference']].to_csv(out / 'EX.csv', index=False)
    summ = dict(n_screened={co: int((t.cohort == co).sum()) for co in ['PETMRI', 'PETCT']},
                counts={co: {c: int(t[(t.cohort == co)][c].sum()) for c in ['C1', 'C2', 'C3', 'C4', 'C5', 'C6']} for co in ['PETMRI', 'PETCT']},
                EX={co: ex[ex.cohort == co].PID.tolist() for co in ['PETMRI', 'PETCT']},
                EX_added_beyond_E7={co: ex[(ex.cohort == co) & ~ex.E7].PID.tolist() for co in ['PETMRI', 'PETCT']},
                EX_in_reference={co: ex[(ex.cohort == co) & ex.is_ref].PID.tolist() for co in ['PETMRI', 'PETCT']},
                E7_criteria=dict(zip(t[t.E7].PID, t[t.E7].criteria)), C6=c6s)
    js(summ, out / 'screening_summary.json')
    if not PILOT:
        el = OUT / 'exclusion_lists'; el.mkdir(exist_ok=True)
        pd.DataFrame(dict(PID=list(E7), reason=list(E7.values()))).to_csv(el / 'E7.csv', index=False)
        ex[['cohort', 'PID', 'criteria', 'in_reference']].to_csv(el / 'EX.csv', index=False)
    # ---- MIP review images for every flagged subject not already reviewed in R3b (internal QC)
    sys.path.insert(0, str(R3B_CODE))
    import s03_extreme_scans as r3b   # read-only reuse of the R3b MIP routine
    (out / 'qc_images').mkdir(exist_ok=True)
    jobs = []
    for co in ['PETMRI', 'PETCT']:
        zf = R3B / '03_extreme_scans' / f'residual_z_{co}.csv'
        z = pd.read_csv(zf, dtype={'PID': str}).set_index('PID') if zf.exists() else pd.DataFrame()
        ip = r3b.image_paths(co)
        for r in flagged[flagged.cohort == co].itertuples():
            zz = z.loc[r.PID, NAMES].to_numpy(float) if r.PID in z.index else np.zeros(15)
            title = f'{co}: {r.PID}  criteria={r.criteria or "-"}  E7={r.E7}  ref={r.is_ref}  m pct={r.m_pct:.1f}' + ('' if r.PID in z.index else '  (reference: no V0 residual z)')
            jobs.append((co, r.PID, ip.loc[r.PID].to_dict(), zz, title, str(out / 'qc_images' / f'{co}_{r.PID}.png')))
    if PILOT:
        jobs = jobs[:2]
    with ProcessPoolExecutor(max_workers=min(WORKERS, 6)) as ex_:
        st = dict(ex_.map(r3b.mip_png, jobs))
    js(st, out / 'qc_images_status.json')
    print(json.dumps(_c(summ), ensure_ascii=False, indent=1)[:3000], flush=True)


def _c(o):
    return json.loads(json.dumps(o, default=str))


if __name__ == '__main__':
    main()
