"""Stage 02: per-subject technical covariates from the PET-series DICOM headers (both cohorts, all subjects incl. reference).

Outputs 02_tech_covariates/tech_covariates_<cohort>.csv (+ QC tables), 00_QC/glucose_field_discovery_<cohort>.csv,
06_petct/clinical_glucose_alignment*.csv
"""
import re
import sys
import glob
import warnings
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).parent))
from b_common import *  # noqa
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings('ignore')
import pydicom  # noqa: E402
from pydicom.tag import Tag  # noqa: E402

TIME_TAGS = [Tag(0x0008, 0x0022), Tag(0x0008, 0x0032), Tag(0x0008, 0x002A), Tag(0x0008, 0x0031), Tag(0x0008, 0x0021)]


def parse_dt(date, time):
    if not date or not time:
        return None
    t = str(time).split('.')[0].ljust(6, '0')[:6]
    frac = str(time).split('.')[1] if '.' in str(time) else '0'
    try:
        return datetime.strptime(str(date)[:8] + t, '%Y%m%d%H%M%S').timestamp() + float('0.' + frac)
    except ValueError:
        return None


def parse_dt_str(s):
    if not s:
        return None
    s = str(s).split('+')[0].split('-')[0]
    return parse_dt(s[:8], s[8:])


def glucose_from(ds):
    """Returns (raw string, value, unit_text, source)."""
    try:
        rp = ds.RadiopharmaceuticalInformationSequence[0]
    except (AttributeError, IndexError):
        rp = None
    if rp is not None and Tag(0x0061, 0x1606) in rp:
        try:
            j = json.loads(str(rp[Tag(0x0061, 0x1606)].value))
            if 'BloodGlucose' in j:
                raw = str(j['BloodGlucose']).strip()
                return raw, *split_unit(raw), 'RadiopharmaceuticalInformationSequence[0]>(0061,1606).BloodGlucose'
        except Exception:
            pass
    if Tag(0x0067, 0x100D) in ds:
        raw = str(ds[Tag(0x0067, 0x100D)].value).strip()
        return raw, *split_unit(raw), '(0067,100D)'
    return None, np.nan, None, None


def split_unit(raw):
    m = re.match(r'^\s*([0-9]*\.?[0-9]+)\s*([A-Za-z/]*)', raw or '')
    if not m:
        return np.nan, None
    return float(m.group(1)), (m.group(2) or None)


def walk(ds, path=''):
    for el in ds:
        nm = f'{path}{el.tag} {el.keyword or el.name}'
        if el.VR == 'SQ':
            for i, it in enumerate(el.value):
                yield from walk(it, nm + f'[{i}] > ')
        else:
            try:
                v = el.value.decode('latin1', 'ignore') if isinstance(el.value, bytes) else str(el.value)
            except Exception:
                v = ''
            yield nm, el.VR, v[:400]


def discover(files):
    rows = []
    for f in files:
        ds = pydicom.dcmread(f, stop_before_pixels=True)
        for nm, vr, v in walk(ds):
            if 'glucose' in nm.lower() or ('glucose' in v.lower() and 'fluorodeoxyglucose' not in v.lower()) or 'bloodglucose' in v.lower():
                rows.append(dict(file=f, manufacturer=str(ds.get('Manufacturer')), element=nm, VR=vr, value=v))
        if str(ds.get('Manufacturer', '')).upper().startswith('GE') and Tag(0x0009, 0x10F3) in ds:
            rows.append(dict(file=f, manufacturer=str(ds.get('Manufacturer')), element='(0009,10F3) GEMS_PETD_01 unnamed (candidate only)',
                             VR=ds[Tag(0x0009, 0x10F3)].VR, value=str(ds[Tag(0x0009, 0x10F3)].value)))
    return rows


def read_series(d):
    files = sorted(glob.glob(str(Path(d) / '*')))
    files = [f for f in files if Path(f).is_file()]
    if not files:
        return None
    ds = pydicom.dcmread(files[0], stop_before_pixels=True)
    rp = ds.RadiopharmaceuticalInformationSequence[0] if 'RadiopharmaceuticalInformationSequence' in ds else None
    tracer = ' '.join(str(x) for x in [rp.get('Radiopharmaceutical') if rp else '',
                                        rp.RadiopharmaceuticalCodeSequence[0].get('CodeMeaning') if rp and 'RadiopharmaceuticalCodeSequence' in rp else ''])
    dose = float(rp.get('RadionuclideTotalDose')) if rp and rp.get('RadionuclideTotalDose') not in (None, '') else np.nan
    half = float(rp.get('RadionuclideHalfLife')) if rp and rp.get('RadionuclideHalfLife') not in (None, '') else 6586.2
    inj = parse_dt_str(rp.get('RadiopharmaceuticalStartDateTime')) if rp else None
    inj_src = 'RadiopharmaceuticalStartDateTime'
    if inj is None and rp is not None:
        inj = parse_dt(ds.get('AcquisitionDate') or ds.get('SeriesDate'), rp.get('RadiopharmaceuticalStartTime'))
        inj_src = 'RadiopharmaceuticalStartTime+AcquisitionDate/SeriesDate'
    acq, ser = [], []
    for f in files:
        h = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=TIME_TAGS)
        a = parse_dt_str(h.get('AcquisitionDateTime')) or parse_dt(h.get('AcquisitionDate'), h.get('AcquisitionTime'))
        if a is not None:
            acq.append(a)
        s = parse_dt(h.get('SeriesDate'), h.get('SeriesTime'))
        if s is not None:
            ser.append(s)
    acq0 = min(acq) if acq else (min(ser) if ser else None)
    ser0 = min(ser) if ser else None
    gl_raw, gl_val, gl_unit, gl_src = glucose_from(ds)
    ge_cand = float(ds[Tag(0x0009, 0x10F3)].value) if Tag(0x0009, 0x10F3) in ds and str(ds.get('Manufacturer', '')).upper().startswith('GE') else np.nan
    w = float(ds.get('PatientWeight')) if ds.get('PatientWeight') not in (None, '') else np.nan
    inj_loc = None
    try:
        inj_loc = json.loads(str(rp[Tag(0x0061, 0x1606)].value)).get('InjectLocation')
    except Exception:
        pass

    def suvf(t):
        if t is None or inj is None or not np.isfinite(dose) or not np.isfinite(w):
            return np.nan
        return w * 1000 / (dose * 2 ** (-(t - inj) / half))
    date = str(ds.get('AcquisitionDate') or ds.get('SeriesDate') or ds.get('StudyDate') or '')
    return dict(series_dir=str(d), n_files=len(files), tracer=tracer, is_fdg=('FDG' in tracer.upper() or 'FLUORODEOXYGLUCOSE' in tracer.upper()) and 'FAPI' not in tracer.upper(),
                dose_Bq=dose, half_life_s=half, injection_ts=inj, injection_source=inj_src, acq_start_ts=acq0, series_start_ts=ser0,
                uptake_min=(acq0 - inj) / 60 if acq0 is not None and inj is not None else np.nan,
                uptake_series_min=(ser0 - inj) / 60 if ser0 is not None and inj is not None else np.nan,
                weight_kg=w, scan_date=date, study_date=str(ds.get('StudyDate') or ''),
                manufacturer=str(ds.get('Manufacturer') or ''), model=str(ds.get('ManufacturerModelName') or ''),
                software=str(ds.get('SoftwareVersions') or ''), station=str(ds.get('StationName') or ''),
                units=str(ds.get('Units') or ''), decay_correction=str(ds.get('DecayCorrection') or ''),
                glucose_raw=gl_raw, glucose_value=gl_val, glucose_unit=gl_unit, glucose_source=gl_src, ge_0009_10F3_candidate=ge_cand,
                inject_location=inj_loc, suv_factor_acq=suvf(acq0), suv_factor_series=suvf(ser0))


def candidates(co, row):
    if co == 'PETMRI':
        wb = DICOM_MRI / row.PID / 'wb'
        if not wb.is_dir():
            return []
        return [wb / x for x in sorted(os.listdir(wb)) if ('pet' in x.lower() or x.upper().startswith('PMR_WB'))
                and not any(k in x.lower() for k in ['umap', 'mip', 'scout'])]
    return [DICOM_CT / row.matched_imaging_subject / row.series]


def one_subject(args):
    co, row = args
    out = []
    for d in candidates(co, row):
        try:
            r = read_series(d)
        except Exception as e:  # noqa
            r = dict(series_dir=str(d), error=repr(e)[:300])
        if r:
            out.append(r)
    return row.PID, out


def load_subjects(co):
    lv = all_subjects(co)
    if co == 'PETMRI':
        s = pd.read_csv(MRI_SELECTED, dtype={'PID': str})[['PID', 'SUV_ratio']]
    else:
        s = pd.read_csv(CT / '00_QC' / 'analysis_subjects.csv', dtype={'PID': str})[['PID', 'SUV_ratio', 'matched_imaging_subject', 'series', 'scanner',
                                                                                      'ReconstructionMethod', 'clinical_pid', 'exam_date', 'fasting_glucose']]
    d = lv.merge(s, on='PID', how='left', validate='one_to_one')
    assert d.SUV_ratio.notna().all()
    return d


def main():
    ensure_dirs()
    tol = CONFIG['tolerances']['suv_ratio_rel']
    for co in COHORTS:
        d = load_subjects(co)
        # ---- glucose-field discovery on 3 subjects (full element walk incl. private tags and nested sequences)
        pick = d.PID.iloc[np.random.default_rng(20261115).choice(len(d), 3, replace=False)].tolist()
        if co == 'PETCT':  # make sure both scanner vendors are inspected
            ge = d[d.scanner == 'Discovery MI'].PID.iloc[:2].tolist(); ui = d[d.scanner == 'uMI 550'].PID.iloc[:1].tolist()
            pick = ge + ui
        files = []
        for p in pick:
            for c_ in candidates(co, d[d.PID == p].iloc[0]):
                fs = sorted(glob.glob(str(c_ / '*')))
                if fs:
                    files.append(fs[0])
        disc = pd.DataFrame(discover(files))
        disc.to_csv(RUN / '00_QC' / f'glucose_field_discovery_{co}.csv', index=False)
        print(co, 'glucose discovery', len(disc), 'elements', flush=True)
        # ---- extraction
        raw = RUN / '02_tech_covariates' / f'raw_extraction_{co}.json'
        res = json.loads(raw.read_text()) if raw.exists() else {}
        todo = [r for r in d.itertuples(index=False) if r.PID not in res]
        if todo:
            with ProcessPoolExecutor(max_workers=WORKERS) as ex:
                res.update(dict(ex.map(one_subject, [(co, SimpleNamespace(**r._asdict())) for r in todo], chunksize=2)))
            js(res, raw)
        rows, series_rows = [], []
        for r in d.itertuples(index=False):
            ser = res.get(r.PID, [])
            for s in ser:
                series_rows.append(dict(PID=r.PID, **s))
            ok = [dict(s) for s in ser if 'error' not in s and s['is_fdg']]
            for s in ok:
                for k_ in ['suv_factor_acq', 'suv_factor_series', 'glucose_value', 'uptake_min', 'uptake_series_min', 'dose_Bq', 'weight_kg', 'ge_0009_10F3_candidate']:
                    s[k_] = np.nan if s.get(k_) is None else float(s[k_])
            for s in ok:
                s['rel_diff_acq'] = abs(s['suv_factor_acq'] / r.SUV_ratio - 1)
                s['rel_diff_series'] = abs(s['suv_factor_series'] / r.SUV_ratio - 1)
                s['best'] = np.nanmin([s['rel_diff_acq'], s['rel_diff_series']])
            match = sorted(ok, key=lambda s: s['best'])
            chosen = match[0] if match else None
            row = dict(PID=r.PID, n_series_candidates=len(ser), n_fdg_series=len(ok))
            if chosen is None:
                row.update(series_status='no_FDG_PET_series_found')
            else:
                row.update({k: chosen[k] for k in chosen if k not in ('best',)})
                if co == 'PETCT':
                    row['series_status'] = 'series_fixed_by_analysis_table'
                elif len(ok) == 1:
                    row['series_status'] = 'single_FDG_series' + ('' if chosen['best'] <= tol else '_suv_factor_differs_gt1pct')
                else:
                    row['series_status'] = 'multiple_series_matched_by_suv_factor' if chosen['best'] <= tol else 'multiple_series_UNRESOLVED'
                row['suv_factor_matched_on'] = 'acquisition_start' if chosen['rel_diff_acq'] <= chosen['rel_diff_series'] else 'series_time'
                gl = [s['glucose_value'] for s in ok if np.isfinite(s['glucose_value'])]
                row['glucose_n_series_values'] = len(gl)
                row['glucose_inconsistent_across_series'] = bool(len(set(gl)) > 1)
            rows.append(row)
        t = pd.DataFrame(rows)
        t = d[['PID', 'age', 'gender', 'male', 'BMI', 'is_ref', 'm_median', 'SUV_ratio'] + (['scanner', 'ReconstructionMethod', 'clinical_pid', 'exam_date', 'fasting_glucose'] if co == 'PETCT' else [])] \
            .merge(t, on='PID', how='left', validate='one_to_one')
        # ---- unit handling: mmol/L (mg/dL if stated, or cohort median > 30)
        unit = t.glucose_unit.fillna('').str.lower()
        g = t.glucose_value.astype(float)
        mgdl = unit.str.contains('mg') | (np.nanmedian(g) > 30 if np.isfinite(g).any() else False)
        t['glucose_mmol_L_raw'] = np.where(mgdl, g / 18, g)
        t['glucose_unit_rule'] = np.where(mgdl, 'mg/dL -> /18', np.where(unit.str.contains('mmol'), 'mmol/L stated', 'no unit; mmol/L (cohort median <= 30)'))
        lo, hi = CONFIG['dicom']['blood_glucose']['valid_range_mmol_L']
        gg = t.glucose_mmol_L_raw
        t['glucose_status'] = np.where(gg.isna(), 'missing', np.where((gg < lo) | (gg > hi), 'out_of_range_set_missing', 'ok'))
        t['glucose'] = gg.where(t.glucose_status.eq('ok'))
        t['dose_MBq'] = t.dose_Bq / 1e6
        t['dose_MBq_per_kg'] = t.dose_MBq / t.weight_kg
        t['log_dose_kg'] = np.log(t.dose_MBq_per_kg)
        t['logm'] = np.log(t.m_median)
        sd = pd.to_datetime(t.scan_date, format='%Y%m%d', errors='coerce')
        t['scan_date_days'] = (sd - sd.min()).dt.days.astype(float)
        t['scan_date_iso'] = sd.dt.strftime('%Y-%m-%d')
        t['device_group'] = t.model.astype(str) + ' | ' + t.software.astype(str)
        # flags (marked only)
        f = CONFIG['flags']
        q1, q99 = t.dose_MBq_per_kg.quantile(f['dose_per_kg_quantiles'])
        t['flag_uptake'] = (t.uptake_min < f['uptake_min_low']) | (t.uptake_min > f['uptake_min_high'])
        t['flag_dose_per_kg'] = (t.dose_MBq_per_kg < q1) | (t.dose_MBq_per_kg > q99)
        # R5 cross-check
        r5 = pd.read_csv(R5_RUN / '01_inputs' / f'subjects_{co}.csv', dtype={'PID': str})[['PID', 'dose_MBq', 'uptake_min', 'weight_kg_dicom']] \
            .rename(columns={'dose_MBq': 'R5_dose_MBq', 'uptake_min': 'R5_uptake_min', 'weight_kg_dicom': 'R5_weight_kg'})
        t = t.merge(r5, on='PID', how='left')
        t['weight_minus_R5'] = t.weight_kg - t.R5_weight_kg
        t['dose_minus_R5'] = t.dose_MBq - t.R5_dose_MBq
        t['uptake_minus_R5'] = t.uptake_min - t.R5_uptake_min
        t.drop(columns=['suv_factor_acq', 'suv_factor_series'], errors='ignore')
        t.to_csv(RUN / '02_tech_covariates' / f'tech_covariates_{co}.csv', index=False)
        pd.DataFrame(series_rows).to_csv(RUN / '02_tech_covariates' / f'series_candidates_{co}.csv', index=False)
        qc(co, t)
        if co == 'PETCT':
            align_clinical(t)
        print(co, 'extracted', len(t), t.series_status.value_counts().to_dict(), t.glucose_status.value_counts().to_dict(), flush=True)


def qc(co, t):
    from scipy import stats
    vars_ = ['dose_MBq', 'dose_MBq_per_kg', 'uptake_min', 'weight_kg', 'glucose', 'scan_date_days', 'm_median']
    rows = []
    for sample, s in [('all', t), ('nonref', t[~t.is_ref.astype(bool)])]:
        for v in vars_:
            x = s[v].astype(float)
            r = dict(cohort=co, sample=sample, variable=v, n=len(x), n_missing=int(x.isna().sum()), mean=x.mean(), sd=x.std(),
                     min=x.min(), p01=x.quantile(.01), q25=x.quantile(.25), median=x.median(), q75=x.quantile(.75), p99=x.quantile(.99), max=x.max())
            ok = x.notna()
            for c_ in ['age', 'BMI', 'male']:
                if ok.sum() > 3:
                    rr = stats.spearmanr(x[ok], s.loc[ok, c_].astype(float))
                    r[f'spearman_{c_}'] = rr.statistic; r[f'p_{c_}'] = rr.pvalue
            rows.append(r)
    pd.DataFrame(rows).to_csv(RUN / '02_tech_covariates' / f'qc_distributions_{co}.csv', index=False)
    nr = t[~t.is_ref.astype(bool)]
    summ = dict(cohort=co, n_all=len(t), n_nonref=len(nr),
                series_status=t.series_status.value_counts().to_dict(), suv_matched_on=t.suv_factor_matched_on.value_counts().to_dict(),
                glucose_status_all=t.glucose_status.value_counts().to_dict(), glucose_status_nonref=nr.glucose_status.value_counts().to_dict(),
                glucose_unit_rule=t.glucose_unit_rule.value_counts().to_dict(), glucose_source=t.glucose_source.value_counts(dropna=False).astype(int).to_dict(),
                glucose_inconsistent_across_series=int(t.glucose_inconsistent_across_series.fillna(False).sum()),
                glucose_missing_fraction_nonref=float(nr.glucose.isna().mean()),
                injection_source=t.injection_source.value_counts().to_dict(),
                device_groups=t.device_group.value_counts().to_dict(), stations=t.station.value_counts().to_dict(),
                flag_uptake_nonref=int(nr.flag_uptake.sum()), flag_dose_per_kg_nonref=int(nr.flag_dose_per_kg.sum()),
                max_abs_weight_minus_R5=float(t.weight_minus_R5.abs().max()), n_weight_mismatch_R5=int((t.weight_minus_R5.abs() > .01).sum()),
                max_abs_dose_minus_R5=float(t.dose_minus_R5.abs().max()), median_abs_uptake_minus_R5=float(t.uptake_minus_R5.abs().median()),
                n_uptake_diff_gt2min_R5=int((t.uptake_minus_R5.abs() > 2).sum()))
    js(summ, RUN / '02_tech_covariates' / f'qc_summary_{co}.json')
    flags = t[(t.flag_uptake | t.flag_dose_per_kg) & ~t.is_ref.astype(bool)][['PID', 'age', 'uptake_min', 'dose_MBq', 'dose_MBq_per_kg', 'weight_kg', 'flag_uptake', 'flag_dose_per_kg']]
    flags.to_csv(RUN / '02_tech_covariates' / f'flagged_subjects_{co}.csv', index=False)


def align_clinical(t):
    from scipy import stats
    out = RUN / '06_petct'
    try:
        x = pd.read_excel(CT_CLINICAL, dtype={'PID': str, 'SUV_DICOM_PID': str})
    except Exception as e:  # noqa
        js(dict(status='skipped', reason=repr(e)), out / 'clinical_glucose_alignment_summary.json')
        return
    x = x.rename(columns={'PID': 'clinical_pid', '检查日期': 'clinical_exam_date', '空腹血糖': 'clinical_glucose'})[['clinical_pid', 'clinical_exam_date', 'clinical_glucose']]
    x['clinical_exam_date'] = pd.to_datetime(x.clinical_exam_date, errors='coerce')
    t = t.assign(clinical_pid=t.clinical_pid.astype(str))
    x['clinical_pid'] = x.clinical_pid.astype(str)
    m = t[['PID', 'clinical_pid', 'scan_date_iso', 'glucose', 'glucose_raw', 'model', 'ge_0009_10F3_candidate', 'is_ref']].merge(x, on='clinical_pid', how='left')
    m['date_gap_days'] = (m.clinical_exam_date - pd.to_datetime(m.scan_date_iso)).dt.days
    m['clinical_glucose'] = pd.to_numeric(m.clinical_glucose, errors='coerce')
    m.to_csv(out / 'clinical_glucose_alignment.csv', index=False)
    both = m.dropna(subset=['glucose', 'clinical_glucose'])
    s = dict(source=str(CT_CLINICAL), rows_clinical=len(x), n_subjects=len(m), n_with_clinical=int(m.clinical_glucose.notna().sum()),
             n_with_dicom=int(m.glucose.notna().sum()), n_aligned_both=len(both),
             date_gap_days_distribution=m.date_gap_days.describe().to_dict())
    if len(both) > 3:
        diff = both.glucose - both.clinical_glucose
        s.update(pearson=stats.pearsonr(both.glucose, both.clinical_glucose).statistic, spearman=stats.spearmanr(both.glucose, both.clinical_glucose).statistic,
                 bland_altman_mean_diff_dicom_minus_clinical=diff.mean(), bland_altman_sd=diff.std(),
                 limits_of_agreement=[diff.mean() - 1.96 * diff.std(), diff.mean() + 1.96 * diff.std()])
    ge = m.dropna(subset=['ge_0009_10F3_candidate', 'clinical_glucose'])
    if len(ge) > 3:
        s['GE_0009_10F3_candidate_vs_clinical'] = dict(n=len(ge), spearman=stats.spearmanr(ge.ge_0009_10F3_candidate, ge.clinical_glucose).statistic,
                                                       n_distinct_values=int(ge.ge_0009_10F3_candidate.nunique()),
                                                       note='descriptive only; not used as glucose')
    js(s, out / 'clinical_glucose_alignment_summary.json')


if __name__ == '__main__':
    main()
