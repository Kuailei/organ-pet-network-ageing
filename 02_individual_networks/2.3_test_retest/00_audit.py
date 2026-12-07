"""R1 stage 00: inventory, scan-condition audit, label-scheme and grid audit, locked inputs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r1_common import *  # noqa
import numpy as np
import pandas as pd
import nibabel as nib
from concurrent.futures import ProcessPoolExecutor

# Key labels used to discriminate the two candidate schemes.
TSV2 = {'spleen': 1, 'kidney_right': 2, 'kidney_left': 3, 'gallbladder': 4, 'liver': 5, 'thyroid_gland': 17,
        'heart': 51, 'brain': 90, 'vertebrae_T3': 41, 'lung_upper_lobe_left': 10, 'stomach': 6}
MOOSE = {'liver_if_MOOSE': 4, 'brain_if_MOOSE': 41, 'vertebrae_if_MOOSE': 19, 'heart_if_MOOSE': 20}


def scan_conditions():
    raw = pd.read_excel(DEMO, header=None)
    hdr = raw.iloc[:2].copy()
    body = raw.iloc[2:].reset_index(drop=True)
    cols = ['subject', 'sex', 'height_m', 'age',
            'Test_weight_kg', 'Test_BMI', 'Test_uptake_min', 'Test_dose_MBq',
            'Retest_weight_kg', 'Retest_BMI', 'Retest_uptake_min', 'Retest_dose_MBq',
            'diff_weight_pct', 'diff_prescan_d', 'interval_scan_d', 'diff_postscan_d']
    # verify header layout before trusting the positional mapping
    expected = ['Weight [kg]', 'BMI [kg/m²]', 'TPI [min]', 'Inj. A. [MBq]'] * 2 + \
        ['Weight %', 'Pre-Scan [d]', 'Scan [d]', 'Post-Scan [d]']
    got = [str(x).strip() for x in hdr.iloc[1, 4:16]]
    assert got == expected, got
    assert [str(x) for x in hdr.iloc[0, [0, 1, 2, 3, 4, 8, 12]]] == \
        ['Subject', 'Sex', 'Height [m]', 'Age [y]', 'Test', 'Retest', 'Difference'], hdr.iloc[0].tolist()
    body.columns = cols
    body = body[body.subject.notna()].copy()
    for c in cols:
        if c != 'sex':
            body[c] = pd.to_numeric(body[c], errors='coerce')
    body['PID'] = body.subject.astype(int).map(lambda x: f'QUADRA_HC_{x:03d}')
    body['delta_uptake_min'] = body.Retest_uptake_min - body.Test_uptake_min
    body['delta_dose_MBq'] = body.Retest_dose_MBq - body.Test_dose_MBq
    body['delta_weight_kg'] = body.Retest_weight_kg - body.Test_weight_kg
    body['same_injection'] = False  # two distinct injected activities and uptake times are recorded
    body['separate_injection_evidence'] = 'distinct injected activity and uptake time recorded per session'
    body['scan_date_time'] = 'not available (no DICOM headers/scan dates in local files)'
    body['scanner'] = 'not recorded in local files (dataset name implies Siemens Biograph Vision Quadra; unverified)'
    body['reconstruction'] = 'not recorded in local files'
    body['pet_units'] = 'SUVbw (provider file *_PT-SUV.nii.gz); not re-scaled'
    body['blood_glucose'] = 'not available'
    body['interval_note'] = "'Scan [d]' under 'Difference' interpreted as Test-Retest interval (days)"
    return body


def audit_session(args):
    pid, ses = args
    p = session_paths(pid, ses)
    row = dict(PID=pid, session=ses, **{k + '_exists': v.exists() for k, v in p.items()})
    if not all(row[k + '_exists'] for k in p):
        row['status'] = 'missing_files'
        return row, []
    pet = nib.load(str(p['pet']))
    vv = abs(np.linalg.det(pet.affine[:3, :3])) / 1000
    row.update(pet_shape=str(pet.shape), voxel_mm=str(tuple(round(float(z), 4) for z in pet.header.get_zooms())),
               voxel_ml=vv)
    labs = []
    for src in ['organ', 'tissue']:
        for kind in ['pet', 'ct']:
            im = nib.load(str(p[f'{kind}_{src}']))
            row[f'{kind}_{src}_shape'] = str(im.shape)
            row[f'{kind}_{src}_grid_match'] = bool(im.shape == pet.shape and np.allclose(im.affine, pet.affine, atol=GRID_ATOL, rtol=0))
            if kind == 'ct':
                continue
            arr = np.asanyarray(im.dataobj)
            u, c = np.unique(arr, return_counts=True)
            row[f'{src}_labels'] = ' '.join(map(str, u.tolist()))
            row[f'{src}_max_label'] = int(u.max())
            if src == 'organ':
                for name, lab in {**TSV2, **MOOSE}.items():
                    ijk = np.argwhere(arr == lab)
                    xyz = nib.affines.apply_affine(im.affine, ijk.mean(0)) if len(ijk) else [np.nan] * 3
                    labs.append(dict(PID=pid, session=ses, scheme_label=name, label=lab, volume_ml=len(ijk) * vv,
                                     x=xyz[0], y=xyz[1], z=xyz[2]))
            else:
                for lab in [1, 2, 3]:
                    ijk = np.argwhere(arr == lab)
                    xyz = nib.affines.apply_affine(im.affine, ijk.mean(0)) if len(ijk) else [np.nan] * 3
                    labs.append(dict(PID=pid, session=ses, scheme_label=f'tissue_{lab}', label=lab,
                                     volume_ml=len(ijk) * vv, x=xyz[0], y=xyz[1], z=xyz[2]))
            del arr
    row['status'] = 'ok'
    return row, labs


def main():
    ensure_dirs()
    pids = subjects()
    # ---- scan conditions
    sc = scan_conditions()
    sc.to_csv(RUN / '00_QC' / 'scan_conditions.csv', index=False)
    # ---- inventory + label audit
    jobs = [(p, s) for p in pids for s in SESSIONS]
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(audit_session, jobs))
    inv = pd.DataFrame([r for r, _ in res])
    lab = pd.DataFrame([x for _, l in res for x in l])
    inv.to_csv(RUN / '00_QC' / 'session_inventory.csv', index=False)
    lab.to_csv(RUN / '00_QC' / 'label_scheme_audit_long.csv', index=False)
    # ---- label-scheme decision rules (evaluated per session)
    piv = lab.pivot_table(index=['PID', 'session'], columns='scheme_label', values=['volume_ml', 'x', 'z'])
    checks = pd.DataFrame(index=piv.index)
    checks['TSV2_liver_volume_0.8_3.5L'] = piv['volume_ml']['liver'].between(800, 3500)
    checks['TSV2_liver_same_side_as_kidney_right'] = np.sign(piv['x']['liver']) == np.sign(piv['x']['kidney_right'])
    checks['TSV2_spleen_same_side_as_kidney_left'] = np.sign(piv['x']['spleen']) == np.sign(piv['x']['kidney_left'])
    checks['TSV2_brain_most_cranial'] = piv['z']['brain'] > piv['z'][['heart', 'liver', 'thyroid_gland']].max(axis=1)
    checks['TSV2_thyroid_between_brain_heart'] = (piv['z']['thyroid_gland'] < piv['z']['brain']) & (piv['z']['thyroid_gland'] > piv['z']['heart'])
    checks['TSV2_brain_volume_0.9_1.9L'] = piv['volume_ml']['brain'].between(900, 1900)
    checks['MOOSE_liver(label4)_volume_0.8_3.5L'] = piv['volume_ml']['liver_if_MOOSE'].between(800, 3500)
    checks['MOOSE_brain(label41)_volume_0.9_1.9L'] = piv['volume_ml']['brain_if_MOOSE'].between(900, 1900)
    checks['tissue_volumes_positive'] = (piv['volume_ml'][['tissue_1', 'tissue_2', 'tissue_3']] > 0).all(axis=1)
    checks = checks.reset_index()
    checks.to_csv(RUN / '00_QC' / 'label_scheme_checks.csv', index=False)
    tsv_cols = [c for c in checks if c.startswith('TSV2')]
    moose_cols = [c for c in checks if c.startswith('MOOSE')]
    decision = dict(
        sessions=len(checks),
        TSV2_all_rules_pass_sessions=int(checks[tsv_cols].all(axis=1).sum()),
        MOOSE_any_rule_pass_sessions=int(checks[moose_cols].any(axis=1).sum()),
        organ_max_label=int(inv.organ_max_label.max()), tissue_labels=sorted(set(' '.join(inv.tissue_labels).split())),
        pet_seg_grid_match_sessions=int((inv.pet_organ_grid_match & inv.pet_tissue_grid_match).sum()),
        ct_seg_grid_match_sessions=int((inv.ct_organ_grid_match & inv.ct_tissue_grid_match).sum()),
    )
    decision['locked_scheme'] = ('TotalSegmentator v2 total (117 labels) = PET/CT CT_ROI'
                                 if decision['TSV2_all_rules_pass_sessions'] == len(checks) and decision['MOOSE_any_rule_pass_sessions'] == 0
                                 else 'UNRESOLVED')
    decision['roi_map'] = ROI_MAP
    decision['failed_sessions'] = checks.loc[~checks[tsv_cols].all(axis=1), ['PID', 'session']].values.tolist()
    js(decision, RUN / '00_QC' / 'label_scheme_decision.json')
    vol = lab.groupby('scheme_label').volume_ml.describe()
    vol.to_csv(RUN / '00_QC' / 'label_scheme_volume_summary.csv')
    # ---- subject inclusion (file level)
    incl = inv.groupby('PID').status.apply(lambda s: 'ok' if (s == 'ok').all() and len(s) == 2 else 'missing').rename('file_status').reset_index()
    incl.to_csv(RUN / '00_QC' / 'subject_file_inventory.csv', index=False)
    # ---- locked inputs: hashes of upstream frozen artefacts
    axis = R5_RUN / '02_age_axis' / 'frozen_age_axis.csv'
    h_axis = sha(axis)
    assert h_axis == CONFIG['r5_axis_sha256'], 'R5 frozen axis hash mismatch'
    ref = pd.read_csv(CT / '02_network_scores' / 'young_reference_subjects.csv', dtype={'PID': str})
    clin = pd.read_csv(CT / '02_network_scores' / 'clinical_network_merged.csv', dtype={'PID': str})
    assert set(ref.PID) == set(clin.PID[clin.age < 45]) and len(ref) == 88
    ref_rows = []
    for pid in ref.PID:
        f = CT / 'subjects' / pid / 'compressed_K4000.npz'
        ref_rows.append(dict(PID=pid, age=float(ref.set_index('PID').age[pid]), file=str(f), sha256=sha(f),
                             fingerprint=json.loads((CT / 'subjects' / pid / 'complete.json').read_text())['fingerprint']))
    pd.DataFrame(ref_rows).to_csv(RUN / '01_inputs' / 'petct_young_reference_caches.csv', index=False)
    files = {
        'R5_frozen_age_axis': axis, 'R5_projection_summary': R5_RUN / '04_projection' / 'projection_summary.csv',
        'R5_complete': R5_RUN / 'complete.json', 'R5_config_locked': AGE / 'R5_obesity_direction' / 'code' / 'config.locked.json',
        'R3_PETMRI_residual_correlation': R3_DISC / 'residual_correlation.csv', 'R3_PETMRI_edges': R3_DISC / 'coaging_edges.csv',
        'R3_PETMRI_gam_statistics': R3_DISC / 'organ_gam_statistics.csv', 'R3_PETMRI_complete': R3_DISC / 'complete.json',
        'R3_PETMRI_output_hashes': R3_DISC / 'output_hashes.json', 'R3_PETMRI_heatmap_order': R3_DISC / 'heatmap_cluster_order.csv',
        'R3_PETCT_edges': CT / '05_coaging' / 'validation_coaging_edges.csv',
        'R3_PETCT_concordance': CT / '05_coaging' / 'coaging_matrix_concordance.csv',
        'R3_PETCT_gam_statistics': CT / '05_coaging' / 'GAM_nonreference' / 'organ_gam_statistics.csv',
        'PETCT_young_reference_list': CT / '02_network_scores' / 'young_reference_subjects.csv',
        'demographics_xlsx': DEMO,
        'frozen_spatial_k4000.py': DISC / 'spatial_k4000.py', 'frozen_organ_vulnerability.py': DISC / 'organ_vulnerability.py',
        'frozen_individual_connectomes.py': DISC / 'individual_connectomes.py', 'frozen_coaging.py': DISC / 'coaging.py',
        'petct_06_script': ROOT / '06_petct_external_validation.py', 'petct_statistics.py': ROOT / 'petct_statistics.py',
    }
    # R3 version check: residual_correlation hash recorded in output_hashes.json
    oh = json.loads((R3_DISC / 'output_hashes.json').read_text())
    r3_ok = {k: oh.get(k) == sha(R3_DISC / k) for k in ['residual_correlation.csv', 'coaging_edges.csv'] if k in oh}
    locked = dict(config=CONFIG, config_hash=config_hash(), input_sha256={k: sha(v) for k, v in files.items()},
                  input_paths={k: str(v) for k, v in files.items()}, R3_output_hash_check=r3_ok,
                  label_decision=decision['locked_scheme'])
    js(locked, RUN / '01_inputs' / 'locked_config.json')
    print(json.dumps({k: v for k, v in decision.items() if k != 'roi_map'}, indent=1, default=str))
    print('R3 output hash check', r3_ok)
    if decision['locked_scheme'] == 'UNRESOLVED':
        raise SystemExit('Label scheme could not be verified on every session; see label_scheme_checks.csv')


if __name__ == '__main__':
    main()
