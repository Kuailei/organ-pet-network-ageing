"""Stage 00: analysis tables, key mapping, missing-ROI audit, locked configuration."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r7_common import *  # noqa


def main():
    ensure_dirs()
    q = RUN / '00_QC'
    R5I = SENS / '03_R5' / 'E7' / '01_inputs'
    sm = pd.read_csv(R5I / 'subjects_PETMRI.csv', dtype={'PID': str})
    sc = pd.read_csv(R5I / 'subjects_PETCT.csv', dtype={'PID': str, 'clinical_pid': str})
    r2 = pd.read_csv(SENS / '02_fig1_edge_gam' / 'E7' / 'analysis_subjects.csv', dtype={'PID': str})
    assert sm.PID.tolist() == r2.PID.tolist() and len(sm) == 863 and not (set(sm.PID) & e7())
    s04 = pd.read_csv(S04 / 'analysis_subjects.csv', dtype={'PID': str})
    assert set(sm.PID) | e7() == set(s04.PID) and len(s04) == 870
    ref = dict(zip(s04.PID, s04.is_young_reference.astype(str).eq('True')))
    sm['is_ref'] = sm.PID.map(ref); sc['is_ref'] = sc.age.lt(45)
    for t in (sm, sc):
        t['gender'] = np.where(t.male.eq(1), 'M', 'F')
    gm = pd.read_csv(R3G / '02_global_level' / 'global_level_PETMRI.csv', dtype={'PID': str}).set_index('PID')
    gc = pd.read_csv(R3G / '02_global_level' / 'global_level_PETCT.csv', dtype={'PID': str}).set_index('PID')
    sm['m_median'] = sm.PID.map(gm.m_median); sc['m_median'] = sc.PID.map(gc.m_median)
    assert sm.m_median.notna().all() and sc.m_median.notna().all()
    sm['in_EX'] = sm.PID.isin(ex('PETMRI')); sc['in_EX'] = sc.PID.isin(ex('PETCT'))
    inc = pd.read_csv(R1 / '00_QC' / 'subject_inclusion.csv', dtype={'PID': str})
    r1 = inc[inc.main_analysis.astype(str).eq('True')][['PID']].reset_index(drop=True)
    if PILOT:
        rng = np.random.default_rng(7)
        o = sm.sort_values('age')
        must = set(o.PID.head(2)) | set(o.PID.tail(2))
        sm = sm[sm.PID.isin(must | set(rng.choice(sm.PID[~sm.PID.isin(must)], 26, replace=False)))].reset_index(drop=True)
        sc = sc[sc.PID.isin(set(rng.choice(sc.PID, 30, replace=False)) | set(sc.sort_values('age').PID.iloc[[0, -1]]))].reset_index(drop=True)
        sm.loc[sm.index[:3], 'in_EX'] = True; sc.loc[sc.index[:2], 'in_EX'] = True
        r1 = r1.head(10)
    sm.to_csv(q / 'subjects_PETMRI.csv', index=False); sc.to_csv(q / 'subjects_PETCT.csv', index=False); r1.to_csv(q / 'subjects_R1.csv', index=False)
    # key and missing-ROI audit
    rows = []
    for co, t in [('PETMRI', sm), ('PETCT', sc)]:
        for pid in t.PID:
            with np.load(cache_path(co, pid)) as z:
                fs = set(z.files)
            rows.append(dict(cohort=co, PID=pid, session='', missing=';'.join(n for n in NAMES if n + KEYS[co][0] not in fs or n + KEYS[co][1] not in fs)))
    for pid in r1.PID:
        for ses in ['Test', 'Retest']:
            with np.load(cache_path('R1', pid, ses)) as z:
                fs = set(z.files)
            rows.append(dict(cohort='R1', PID=pid, session=ses, missing=';'.join(n for n in NAMES if n + '__x' not in fs)))
    au = pd.DataFrame(rows); au.to_csv(q / 'cache_key_audit.csv', index=False)
    js(dict(config=CONFIG, config_hash=config_hash(), key_map={k: dict(value=v[0], weight=v[1]) for k, v in KEYS.items()},
            n=dict(PETMRI=len(sm), PETCT=len(sc), R1=len(r1), PETMRI_ref=int(sm.is_ref.sum()), PETCT_ref=int(sc.is_ref.sum()),
                   PETMRI_EX_extra=int(sm.in_EX.sum()), PETCT_EX=int(sc.in_EX.sum())),
            missing_any=int((au.missing != '').sum()),
            code_sha256={f.name: sha(f) for f in sorted(CODE.rglob('*')) if f.is_file() and f.suffix in ('.py', '.R', '.sh', '.conf')}),
       q / 'config_locked.json')
    print('subjects', len(sm), len(sc), len(r1), 'missing ROI caches', int((au.missing != '').sum()), flush=True)
    assert (au.missing == '').all(), 'missing ROI present: handle as original pipeline'
    mark('00_QC')


if __name__ == '__main__':
    main()
