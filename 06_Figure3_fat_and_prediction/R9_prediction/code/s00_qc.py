"""Stage 00: subject tables (hashed IDs), sample checks, running-process check, configuration lock (before any test-set result)."""
import sys
import subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r9_common import *  # noqa


def r7_subjects(co):
    return pd.read_csv(R7 / '00_QC' / f'subjects_{co}.csv', dtype={'PID': str, 'clinical_pid': str})


def main():
    ensure_dirs()
    q = RUN / '00_QC'
    e7 = set(pd.read_csv(EXCL / 'E7.csv', dtype={'PID': str}).PID)
    exl = pd.read_csv(EXCL / 'EX.csv', dtype={'PID': str})
    sm, sc = r7_subjects('PETMRI'), r7_subjects('PETCT')
    s04 = pd.read_csv(S04 / 'analysis_subjects.csv', dtype={'PID': str})
    checks = dict(
        PETMRI_n=len(sm), PETMRI_is_863=len(sm) == 863, PETMRI_no_E7_overlap=not (set(sm.PID) & e7),
        PETMRI_plus_E7_equals_S04_870=(set(sm.PID) | e7) == set(s04.PID) and len(s04) == 870,
        PETMRI_reference_included=int(sm.is_ref.sum()), PETCT_n=len(sc), PETCT_is_220=len(sc) == 220,
        PETMRI_order_equals_R5_E7=sm.PID.tolist() == pd.read_csv(SENS / '03_R5' / 'E7' / '01_inputs' / 'subjects_PETMRI.csv',
                                                                 dtype={'PID': str}).PID.tolist(),
        EX_PETMRI_in_E7_sample=int(sm.PID.isin(exl.PID[exl.cohort == 'PETMRI']).sum()),
        EX_PETCT=int(sc.PID.isin(exl.PID[exl.cohort == 'PETCT']).sum()),
        BMI_missing=dict(PETMRI=int(sm.BMI.isna().sum()), PETCT=int(sc.BMI.isna().sum())),
        age_missing=dict(PETMRI=int(sm.age.isna().sum()), PETCT=int(sc.age.isna().sum())),
        sex_missing=dict(PETMRI=int(sm.male.isna().sum()), PETCT=int(sc.male.isna().sum())),
        scanners=dict(PETMRI=sm.scanner.value_counts().to_dict(), PETCT=sc.scanner.value_counts().to_dict()))
    assert checks['PETMRI_is_863'] and checks['PETMRI_no_E7_overlap'] and checks['PETMRI_plus_E7_equals_S04_870'] and checks['PETCT_is_220']
    assert checks['PETMRI_order_equals_R5_E7']
    tabs = {}
    for co, t in [('PETMRI', sm), ('PETCT', sc)]:
        o = pd.DataFrame(dict(subject_hash=t.PID.map(shash), r7_row=np.arange(len(t)), cohort=co, age=t.age.astype(float),
                              male=t.male.astype(int), BMI=t.BMI.astype(float), scanner=t.scanner,
                              scanner_dmi=(t.scanner == 'Discovery MI').astype(int), is_ref=t.is_ref.astype(bool),
                              in_EX=t.in_EX.astype(bool)))
        assert o.subject_hash.is_unique
        tabs[co] = o
    if PILOT:
        m = tabs['PETMRI'].sort_values('age'); tabs['PETMRI'] = m.iloc[np.linspace(0, len(m) - 1, 100).round().astype(int)].sort_values('r7_row')
        c = tabs['PETCT'].sort_values('age'); tabs['PETCT'] = c.iloc[np.linspace(0, len(c) - 1, 40).round().astype(int)].sort_values('r7_row')
    for co, o in tabs.items():
        o.reset_index(drop=True).to_csv(q / f'subjects_{co}.csv', index=False)
    # running processes (the prompt caps R9 at 4 cores; total with other analyses <= 12)
    ps = subprocess.run(['ps', '-eo', 'pid,pcpu,etime,user,comm', '--sort=-pcpu'], text=True, capture_output=True).stdout.splitlines()[:15]
    load = Path('/proc/loadavg').read_text().split()[:3]
    inputs = {str(p.relative_to(AGE)): sha(p) for p in [R7 / '00_QC' / 'subjects_PETMRI.csv', R7 / '00_QC' / 'subjects_PETCT.csv',
                                                          *(R7 / '02_metrics' / 'matrices' / f'{co}__{k}.npy' for co in ['PETMRI', 'PETCT']
                                                            for k in ['M0', 'M3', 'N2_mean', 'N3_entropy', 'N4_var', 'M11']),
                                                          SRC / 'all_connectomes.npz', CT / '02_network_scores' / 'all_connectomes.npz',
                                                          EXCL / 'E7.csv', EXCL / 'EX.csv']}
    lock = dict(config=CONFIG, config_hash=config_hash(), lock_time=now(), checks=checks,
                n=dict(PETMRI=len(tabs['PETMRI']), PETCT=len(tabs['PETCT'])), input_sha256=inputs,
                code_sha256={str(f.relative_to(CODE)): sha(f) for f in sorted(CODE.rglob('*')) if f.is_file() and f.suffix in ('.py', '.R', '.sh')},
                resources=dict(workers=WORKERS, loadavg=load, top_processes=ps),
                note='Locked before any test-set computation; stages touching test sets assert this hash.')
    f = q / 'config_locked.json'
    if f.exists():
        old = rjs(f)
        assert old['config_hash'] == config_hash()
        lock['lock_time'] = old['lock_time']     # keep the original lock time on resume
    js(lock, f)
    print('locked', config_hash(), lock['lock_time'], 'n', lock['n'], 'load', load, flush=True)
    mark('00_QC', dict(n=lock['n']))


if __name__ == '__main__':
    main()
