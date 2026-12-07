#!/usr/bin/env python
"""R5 stage 0/1: input audit, cohort QC, explicit PID alignment, edge mapping, SUL scaling inputs.

Reads upstream results read-only; writes only inside R5_WORK/runs/<config_hash>/.
No glucose column is read into any analysis table (explicit whitelists below).
"""
import argparse, hashlib, json, os, sys, datetime, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import energy_distance

CODE = Path(__file__).resolve().parent
CFG = json.loads((CODE / 'config.locked.json').read_text())
AGE = Path('/mnt/HDD_1/HDD2_users/hanfei/age')
P = {k: (Path(v) if v.startswith('/') else AGE / v) for k, v in CFG['paths'].items()}
NODES = CFG['nodes']; FAT = CFG['fat_nodes']; TOL = CFG['tolerances']
IU = np.triu_indices(15, 1)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def edge_table():
    rows = []
    for e, (i, j) in enumerate(zip(*IU)):
        a, b = NODES[i], NODES[j]
        rows.append(dict(edge_index=e, edge_id=f'{a}__{b}', organ_1=a, organ_2=b, i=int(i), j=int(j),
                         display_1=CFG['display_names'][a], display_2=CFG['display_names'][b],
                         display=f"{CFG['display_names'][a]} – {CFG['display_names'][b]}",
                         involves_fat=bool(a in FAT or b in FAT)))
    return pd.DataFrame(rows)


def reorder(M, names):
    names = [str(x) for x in names]
    if sorted(names) != sorted(NODES):
        raise ValueError(f'ROI set mismatch: {names}')
    ix = [names.index(n) for n in NODES]
    return M[..., ix, :][..., :, ix]


def matrix_qc(cohort, W, D=None):
    off = ~np.eye(15, dtype=bool)
    r = dict(cohort=cohort, n=W.shape[0], shape=str(W.shape[1:]),
             finite=bool(np.isfinite(W).all()),
             max_asym=float(np.abs(W - W.transpose(0, 2, 1)).max()),
             diag_max_abs=float(np.abs(np.diagonal(W, axis1=1, axis2=2)).max()),
             W_min_offdiag=float(W[:, off].min()), W_max_offdiag=float(W[:, off].max()),
             n_W_zero_offdiag=int((W[:, off] == 0).sum()))
    if D is not None:
        r.update(D_finite=bool(np.isfinite(D).all()), D_min_offdiag=float(D[:, off].min()),
                 D_max_offdiag=float(D[:, off].max()),
                 max_abs_expnegD_minus_W=float(np.abs(np.exp(-D[:, off]) - W[:, off]).max()),
                 D_max_asym=float(np.abs(D - D.transpose(0, 2, 1)).max()))
    r['pass'] = bool(r['finite'] and r['max_asym'] <= TOL['symmetry_abs'] and r['diag_max_abs'] == 0
                     and r['W_min_offdiag'] >= 0 and r['W_max_offdiag'] <= 1
                     and (D is None or (r['D_finite'] and r['max_abs_expnegD_minus_W'] <= TOL['exp_negD_vs_W_abs'])))
    return r


def janmahasatian_lbm(sex_male, weight_kg, height_m):
    bmi = weight_kg / height_m ** 2
    return np.where(sex_male, 9270 * weight_kg / (6680 + 216 * bmi), 9270 * weight_kg / (8780 + 244 * bmi))


def wdist(x, w):
    ix = np.argsort(x, kind='stable'); x = x[ix]; w = w[ix] / w.sum(); c = np.cumsum(w); c[-1] = 1.
    return x, w, c


def ed_exact(a, b):
    x, _, cx = a; y, _, cy = b
    z = np.sort(np.concatenate([x, y])); dx = np.diff(z)
    fx = np.r_[0., cx][np.searchsorted(x, z[:-1], side='right')]
    fy = np.r_[0., cy][np.searchsorted(y, z[:-1], side='right')]
    return float(2 * np.dot(dx, (fx - fy) ** 2))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--print-run-dir', action='store_true'); a = ap.parse_args()
    # ---------------- input manifest & hashes ----------------
    r2 = P['disc_R2_dir']
    inputs = {
        'disc_connectomes': (P['disc_connectomes'], 'PET/MRI 870x15x15 adjacency + energy_distance'),
        'disc_selected_subjects': (P['disc_selected_subjects'], 'PET/MRI original metadata (PID/age/sex/BMI)'),
        'disc_frozen_subjects_04': (P['disc_frozen_subjects_04'], 'frozen discovery analysis subjects (04)'),
        'disc_R2_subjects': (r2 / 'analysis_subjects.csv', 'R2 GAM analysis subjects'),
        'disc_R2_edges': (r2 / 'edge_age_effects_gam.csv', 'R2 frozen edge age contrasts (P10->P90)'),
        'disc_R2_stats': (r2 / 'gam_statistics.csv', 'R2 GAM statistics'),
        'disc_R2_models': (r2 / 'gam_models.rds', 'R2 mgcv models (BMI_c coefficient)'),
        'disc_R2_predictions': (r2 / 'gam_predictions.csv', 'R2 GAM predictions'),
        'disc_R2_config': (r2 / 'config.json', 'R2 config'),
        'disc_R2_complete': (r2 / 'complete.json', 'R2 completion flag'),
        'disc_dicom_header': (P['disc_dicom_header'], 'PET/MRI DICOM header: weight/height/dose/uptake'),
        'ct_connectomes': (P['ct_connectomes'], 'PET/CT 220x15x15 W'),
        'ct_clinical': (P['ct_clinical'], 'PET/CT merged clinical (whitelisted columns only)'),
        'ct_manifest': (P['ct_manifest'], 'PET/CT config'),
        'ct_units_audit': (P['ct_units_audit'], 'PET/CT DICOM units/reconstruction audit'),
        'ct_dicom_header': (Path('/mnt/HDD_1/Screen/Shaoyifu_screen/data/Dicom_header/Dicom_organized.csv'), 'PET/CT DICOM header: weight/height'),
    }
    man = []
    hashes = {}
    for k, (p, use) in inputs.items():
        if not p.exists():
            raise FileNotFoundError(p)
        h = sha(p); hashes[k] = h
        man.append(dict(key=k, path=str(p), size_bytes=p.stat().st_size, sha256=h, purpose=use))
    cfg_core = {k: v for k, v in CFG.items() if k != 'plan_changes'}
    config_hash = hashlib.sha256(json.dumps(dict(cfg=cfg_core, inputs=hashes), sort_keys=True).encode()).hexdigest()[:12]
    run = P['R5_WORK'] / 'runs' / config_hash
    if a.print_run_dir:
        print(run); return
    for s in ['00_QC', '01_inputs', '02_age_axis', '03_edge_effects', '04_projection', '05_bootstrap',
              '06_sensitivity', '07_figures', '08_source_data', '09_report', 'logs']:
        (run / s).mkdir(parents=True, exist_ok=True)
    q = run / '00_QC'; inp = run / '01_inputs'
    et = edge_table(); et.to_csv(q / 'organ_edge_mapping.csv', index=False)

    # ---------------- PET/MRI ----------------
    z = np.load(P['disc_connectomes'], allow_pickle=False)
    pid_m = z['PID'].astype(str); Wm = reorder(z['adjacency'], z['roi_names']); Dm = reorder(z['energy_distance'], z['roi_names'])
    sel = pd.read_csv(P['disc_selected_subjects'], dtype=str)
    sel = sel[['PID', 'subject_key', 'age', 'gender', 'BMI']]  # whitelist
    r2s = pd.read_csv(r2 / 'analysis_subjects.csv', dtype=str)
    fr04 = pd.read_csv(P['disc_frozen_subjects_04'], dtype=str)
    hdr = pd.read_csv(P['disc_dicom_header'], dtype=str)[['PID', 'Study_date', 'ManufacturerModelName', 'Dose', 'post_inj_time', 'gender', 'age', 'weight', 'height', 'BMI', 'SUV_ratio']]
    flow = []; excl = []
    flow.append(dict(cohort='PETMRI', step='connectome NPZ subjects', n=len(pid_m)))
    if len(set(pid_m)) != len(pid_m): raise ValueError('dup PID in NPZ')
    mm = pd.DataFrame({'PID': pid_m, 'npz_row': np.arange(len(pid_m))}).merge(sel, on='PID', how='left', validate='one_to_one')
    flow.append(dict(cohort='PETMRI', step='matched to selected_subjects.csv', n=int(mm.subject_key.notna().sum())))
    in_r2 = mm.PID.isin(r2s.PID); in_04 = mm.PID.isin(fr04.PID)
    flow.append(dict(cohort='PETMRI', step='in frozen R2 GAM subject list', n=int(in_r2.sum())))
    flow.append(dict(cohort='PETMRI', step='in frozen 04 subject list', n=int(in_04.sum())))
    if set(r2s.PID) != set(fr04.PID): raise ValueError('R2 and 04 subject lists differ')
    hd = hdr.drop_duplicates()
    dupc = hd[hd.PID.duplicated(keep=False)]
    hd = hd[~hd.PID.isin(dupc.PID)]
    mm = mm.merge(hd.rename(columns={c: 'hdr_' + c for c in hd.columns if c != 'PID'}), on='PID', how='left', validate='one_to_one')
    for c in ['age', 'BMI', 'hdr_weight', 'hdr_height', 'hdr_Dose', 'hdr_post_inj_time', 'hdr_age', 'hdr_BMI']:
        mm[c] = pd.to_numeric(mm[c], errors='coerce')
    mm['sex'] = mm.gender.str.strip().str.upper()
    mm['cohort'] = 'PETMRI'
    for r in mm.itertuples():
        why = []
        if not (np.isfinite(r.age) and r.age >= 0): why.append('invalid_age')
        if r.sex not in ('M', 'F'): why.append('invalid_sex')
        if not (np.isfinite(r.BMI) and r.BMI > 0): why.append('invalid_BMI')
        if not np.isfinite(Wm[r.npz_row][IU]).all(): why.append('nonfinite_edge')
        if not in_r2[r.Index]: why.append('not_in_frozen_R2_list')
        if why: excl.append(dict(cohort='PETMRI', PID=r.PID, branch='main', reason=';'.join(why)))
    ex_m = {e['PID'] for e in excl if e['cohort'] == 'PETMRI'}
    md = mm[~mm.PID.isin(ex_m)].copy()
    # explicit order = R2 analysis_subjects order (the order the R2 models were fit in)
    order = r2s.PID.tolist()
    md = md.set_index('PID').loc[order].reset_index()
    if not np.allclose(md.age.values, pd.to_numeric(r2s.age).values) or not np.allclose(md.BMI.values, pd.to_numeric(r2s.BMI).values):
        raise ValueError('R2 subject covariates mismatch')
    flow.append(dict(cohort='PETMRI', step='main analysis complete cases (age, sex, BMI, 105 edges)', n=len(md)))
    # header-based fields (technical + SUL); duplicate-conflict PIDs -> missing
    md['hdr_conflict'] = md.PID.isin(dupc.PID)
    md['weight_kg_dicom'] = md.hdr_weight; md['height_m_dicom'] = md.hdr_height
    md['dose_MBq'] = md.hdr_Dose / 1e6; md['uptake_min'] = md.hdr_post_inj_time
    md['scanner'] = md.hdr_ManufacturerModelName
    md['hdr_age_match'] = md.age == md.hdr_age
    md['hdr_bmi_absdiff'] = (md.BMI - md.hdr_BMI).abs()
    md['hdr_bmi_from_wh_absdiff'] = (md.BMI - md.weight_kg_dicom / md.height_m_dicom ** 2).abs()
    md['scan_year'] = pd.to_numeric(md.hdr_Study_date.str[:4], errors='coerce')
    md['male'] = (md.sex == 'M').astype(int)

    # ---------------- PET/CT ----------------
    zc = np.load(P['ct_connectomes'], allow_pickle=False)
    pid_c = zc['PID'].astype(str); Wc = reorder(zc['W'], zc['roi_names'])
    keep = ['PID', 'clinical_pid', 'imaging_pid', 'matched_imaging_subject', 'exam_date', 'study_date', 'date_gap_days',
            'sex', 'gender', 'age', 'imaging_age', 'BMI_final', 'height_cm', 'weight_kg', 'scanner', 'ReconstructionMethod',
            'uptake_time', 'dose', 'SUV_ratio', 'Units', 'series', 'DICOM_StudyDate']  # whitelist; no glucose
    cl = pd.read_csv(P['ct_clinical'], dtype=str, usecols=keep)
    flow.append(dict(cohort='PETCT', step='connectome NPZ subjects', n=len(pid_c)))
    if len(set(pid_c)) != len(pid_c) or cl.PID.duplicated().any(): raise ValueError('dup CT PID')
    cm = pd.DataFrame({'PID': pid_c, 'npz_row': np.arange(len(pid_c))}).merge(cl, on='PID', how='left', validate='one_to_one')
    flow.append(dict(cohort='PETCT', step='matched to clinical_network_merged.csv', n=int(cm.clinical_pid.notna().sum())))
    for c in ['age', 'imaging_age', 'BMI_final', 'height_cm', 'weight_kg', 'uptake_time', 'dose', 'SUV_ratio', 'date_gap_days']:
        cm[c] = pd.to_numeric(cm[c], errors='coerce')
    sexmap = pd.crosstab(cm.sex, cm.gender)
    sexmap.to_csv(q / 'PETCT_sex_coding_crosstab.csv')
    if not (sexmap.loc['0'].get('M', 0) == 0 and sexmap.loc['1'].get('F', 0) == 0):
        raise ValueError('sex coding inconsistent')
    cm['sex_code'] = cm.sex; cm['sex'] = cm.sex.map({'0': 'F', '1': 'M'})
    cm['BMI'] = cm.BMI_final; cm['cohort'] = 'PETCT'
    ch = pd.read_csv(inputs['ct_dicom_header'][0], dtype=str)
    chw = ch[ch.SeriesDescription.str.contains('WB', case=False, na=False)][['PID', 'Study_date', 'weight', 'height', 'SUV_ratio', 'Dose', 'post_inj_time']].drop_duplicates()
    chw = chw.rename(columns={'Study_date': 'study_date', 'weight': 'weight_kg_dicom', 'height': 'height_m_dicom', 'SUV_ratio': 'hdr_SUV_ratio', 'Dose': 'hdr_Dose', 'post_inj_time': 'hdr_uptake'})
    chw = chw[~chw.duplicated(['PID', 'study_date'], keep=False)]
    cm = cm.merge(chw, on=['PID', 'study_date'], how='left', validate='one_to_one')
    for c in ['weight_kg_dicom', 'height_m_dicom', 'hdr_SUV_ratio']:
        cm[c] = pd.to_numeric(cm[c], errors='coerce')
    cm['hdr_SUV_ratio_match'] = np.isclose(cm.hdr_SUV_ratio, cm.SUV_ratio, rtol=1e-9)
    for r in cm.itertuples():
        why = []
        if not (np.isfinite(r.age) and r.age >= 0): why.append('invalid_age')
        if r.sex not in ('M', 'F'): why.append('invalid_sex')
        if not (np.isfinite(r.BMI) and r.BMI > 0): why.append('invalid_BMI')
        if not isinstance(r.scanner, str) or not r.scanner: why.append('missing_scanner')
        if not np.isfinite(Wc[r.npz_row][IU]).all(): why.append('nonfinite_edge')
        if why: excl.append(dict(cohort='PETCT', PID=r.PID, branch='main', reason=';'.join(why)))
    # per-subject D for CT (and verify vs W)
    Dc = np.full_like(Wc, np.nan)
    for r in cm.itertuples():
        c = np.load(P['ct_subject_dir'] / r.PID / 'connectome.npz', allow_pickle=False)
        if str(c['PID']) != r.PID: raise ValueError('CT cache PID mismatch')
        Wi = reorder(c['W'], c['roi_names']); Di = reorder(c['D'], c['roi_names'])
        if np.abs(Wi - Wc[r.npz_row]).max() > 0: raise ValueError(f'CT cache W != NPZ W for {r.PID}')
        Dc[r.npz_row] = Di
    # cross-cohort duplicate check
    cm['scan_year'] = pd.to_numeric(cm.study_date.str[:4], errors='coerce')
    norm = lambda s: re.sub(r'[^A-Z]', '', str(s).upper())
    mk = md.assign(nm=md.subject_key.map(norm)); ck = cm.assign(nm=cm.matched_imaging_subject.map(norm))
    dd = mk[['PID', 'nm', 'sex', 'age', 'scan_year']].merge(ck[['PID', 'nm', 'sex', 'age', 'scan_year']], on='nm', suffixes=('_MRI', '_CT'))
    dd['age_gap_minus_year_gap'] = (dd.age_CT - dd.age_MRI) - (dd.scan_year_CT - dd.scan_year_MRI)
    dd['same_person'] = (dd.sex_MRI == dd.sex_CT) & (dd.age_gap_minus_year_gap.abs() <= 1)
    dd['decision'] = np.where(dd.same_person, 'probable same person: excluded from PETCT', 'name collision only: ages/sex inconsistent; retained')
    dd.to_csv(q / 'cross_cohort_duplicates.csv', index=False)
    for pid in dd.loc[dd.same_person, 'PID_CT']:
        excl.append(dict(cohort='PETCT', PID=pid, branch='main', reason='probable_cross_cohort_duplicate'))
    ex_c = {e['PID'] for e in excl if e['cohort'] == 'PETCT'}
    cd = cm[~cm.PID.isin(ex_c)].sort_values('PID').reset_index(drop=True)
    flow.append(dict(cohort='PETCT', step='main analysis complete cases (age, sex, BMI, scanner, 105 edges; no cross-cohort duplicate)', n=len(cd)))
    cd['male'] = (cd.sex == 'M').astype(int)
    cd['dose_MBq'] = cd.dose / 1e6; cd['uptake_min'] = cd.uptake_time
    cd['recon'] = cd.ReconstructionMethod

    # ---------------- matrix QC ----------------
    mq = [matrix_qc('PETMRI', Wm, Dm), matrix_qc('PETCT', Wc, Dc)]
    pd.DataFrame(mq).to_csv(q / 'matrix_QC.csv', index=False)
    if not all(r['pass'] for r in mq): raise ValueError(f'matrix QC failed {mq}')

    # ---------------- ED definition check on real compressed caches ----------------
    rng = np.random.default_rng(20261109); chk = []
    for cohort, ids, sub, keys in [('PETMRI', md.PID.tolist(), P['disc_subject_dir'], ('__suv', '__weight')),
                                   ('PETCT', cd.PID.tolist(), P['ct_subject_dir'], ('__x', '__w'))]:
        Dsrc = Dm if cohort == 'PETMRI' else Dc
        rowmap = dict(zip(md.PID, md.npz_row)) if cohort == 'PETMRI' else dict(zip(cd.PID, cd.npz_row))
        for pid in rng.choice(ids, 4, replace=False):
            zz = np.load(sub / pid / 'compressed_K4000.npz', allow_pickle=False)
            hashes[f'{cohort}_compressed_{pid}'] = sha(sub / pid / 'compressed_K4000.npz')
            for (i, j) in [(0, 3), (3, 12), (11, 12), (1, 14)]:
                xi, wi = zz[NODES[i] + keys[0]], zz[NODES[i] + keys[1]]; xj, wj = zz[NODES[j] + keys[0]], zz[NODES[j] + keys[1]]
                d_ex = ed_exact(wdist(xi, wi), wdist(xj, wj))
                d_sp = energy_distance(xi, xj, wi, wj)
                stored = Dsrc[rowmap[pid], i, j]
                for qq in [0.6, 0.8, 1.3]:
                    d_q = ed_exact(wdist(qq * xi, wi), wdist(qq * xj, wj))
                    chk.append(dict(cohort=cohort, PID=pid, organ_1=NODES[i], organ_2=NODES[j], D_stored=stored, D_recomputed=d_ex,
                                    scipy_energy_distance=d_sp, scipy_squared=d_sp ** 2, q=qq, D_scaled_recomputed=d_q,
                                    q_times_D=qq * d_ex, q2_times_D=qq * qq * d_ex,
                                    rel_err_stored=abs(d_ex - stored) / stored, rel_err_scipy_sq=abs(d_sp ** 2 - stored) / stored,
                                    rel_err_linear=abs(d_q - qq * d_ex) / (qq * d_ex), rel_err_quadratic=abs(d_q - qq * qq * d_ex) / (qq * d_ex)))
    chk = pd.DataFrame(chk); chk.to_csv(q / 'ED_definition_and_SUL_linearity_check.csv', index=False)
    ed_ok = bool((chk.rel_err_stored < TOL['ed_recompute_rel']).all() and (chk.rel_err_scipy_sq < 1e-6).all() and (chk.rel_err_linear < TOL['sul_linearity_rel']).all())

    # ---------------- SUL scaling factors ----------------
    for d in (md, cd):
        ok = d.weight_kg_dicom.gt(0) & d.height_m_dicom.gt(0.5) & d.height_m_dicom.lt(2.5)
        if 'hdr_conflict' in d: ok &= ~d.hdr_conflict
        lbm = janmahasatian_lbm(d.male.astype(bool).values, d.weight_kg_dicom.values, d.height_m_dicom.values)
        d['LBM_kg'] = np.where(ok, lbm, np.nan); d['q_SUL'] = d.LBM_kg / d.weight_kg_dicom
        d['SUL_available'] = d.q_SUL.notna() & np.isfinite(d.q_SUL)
    if 'hdr_SUV_ratio_match' in cd:
        cd.loc[~cd.hdr_SUV_ratio_match, 'SUL_available'] = False
    # clinical vs DICOM weight for CT (report)
    cd['weight_clinical_minus_dicom'] = cd.weight_kg - cd.weight_kg_dicom

    # ---------------- write analysis inputs ----------------
    eid = et.edge_id.tolist()
    def wtab(d, M, rowcol='npz_row'):
        V = M[d[rowcol].values][:, IU[0], IU[1]]
        return pd.DataFrame(V, columns=eid).assign(PID=d.PID.values)[['PID'] + eid]
    mcols = ['PID', 'cohort', 'subject_key', 'age', 'sex', 'male', 'BMI', 'scanner', 'dose_MBq', 'uptake_min', 'weight_kg_dicom', 'height_m_dicom', 'LBM_kg', 'q_SUL', 'SUL_available', 'scan_year', 'npz_row']
    ccols = ['PID', 'cohort', 'clinical_pid', 'age', 'sex', 'male', 'BMI', 'scanner', 'recon', 'dose_MBq', 'uptake_min', 'date_gap_days', 'weight_kg', 'height_cm', 'weight_kg_dicom', 'height_m_dicom', 'LBM_kg', 'q_SUL', 'SUL_available', 'scan_year', 'npz_row']
    md[mcols].to_csv(inp / 'subjects_PETMRI.csv', index=False)
    cd[ccols].to_csv(inp / 'subjects_PETCT.csv', index=False)
    wtab(md, Wm).to_csv(inp / 'W_PETMRI.csv', index=False)
    wtab(cd, Wc).to_csv(inp / 'W_PETCT.csv', index=False)
    wtab(md, Dm).to_csv(inp / 'D_PETMRI.csv', index=False)
    wtab(cd, Dc).to_csv(inp / 'D_PETCT.csv', index=False)
    # SUL W' = exp(-q D) (fixed representation); NaN when SUL unavailable
    for d, Dx, name in [(md, Dm, 'PETMRI'), (cd, Dc, 'PETCT')]:
        V = Dx[d.npz_row.values][:, IU[0], IU[1]] * d.q_SUL.values[:, None]
        pd.DataFrame(np.exp(-V), columns=eid).assign(PID=d.PID.values)[['PID'] + eid].to_csv(inp / f'W_SUL_{name}.csv', index=False)
    et.to_csv(inp / 'edges.csv', index=False)

    # ---------------- QC tables ----------------
    pd.DataFrame(flow).to_csv(q / 'subject_flow.csv', index=False)
    pd.DataFrame(excl, columns=['cohort', 'PID', 'branch', 'reason']).to_csv(q / 'exclusions.csv', index=False)
    fm = [
        ('PETMRI', 'PID', 'all_connectomes.npz PID / selected_subjects.csv PID', 'string, unchanged'),
        ('PETMRI', 'age', 'selected_subjects.csv age', 'years'), ('PETMRI', 'sex', 'selected_subjects.csv gender (M/F)', 'male=1 if M'),
        ('PETMRI', 'BMI', 'selected_subjects.csv BMI', 'kg/m^2; = DICOM weight/height^2'),
        ('PETMRI', 'W', 'all_connectomes.npz adjacency', 'exp(-D), diag 0'), ('PETMRI', 'D', 'all_connectomes.npz energy_distance', 'squared energy distance'),
        ('PETMRI', 'scanner', 'All.csv ManufacturerModelName', 'single scanner'),
        ('PETMRI', 'dose_MBq', 'All.csv Dose (Bq)/1e6', 'MBq'), ('PETMRI', 'uptake_min', 'All.csv post_inj_time', 'min'),
        ('PETMRI', 'weight/height', 'All.csv weight (kg), height (m)', 'DICOM header, same source as SUVbw'),
        ('PETMRI', 'compressed SUV', 'compressed_K4000.npz <roi>__suv / <roi>__weight / <roi>__xyz_mm', ''),
        ('PETCT', 'PID', 'clinical_network_merged.csv PID = subjects/<PID>', 'string, unchanged'),
        ('PETCT', 'age', 'clinical_network_merged.csv age', 'years'),
        ('PETCT', 'sex', 'clinical_network_merged.csv sex (0/1)', 'verified crosstab vs DICOM gender: 0=F, 1=M'),
        ('PETCT', 'BMI', 'clinical_network_merged.csv BMI_final', 'kg/m^2'),
        ('PETCT', 'scanner', 'clinical_network_merged.csv scanner', '2 levels'),
        ('PETCT', 'recon', 'clinical_network_merged.csv ReconstructionMethod', '3 levels nested in scanner'),
        ('PETCT', 'dose_MBq', 'clinical_network_merged.csv dose (Bq)/1e6', 'MBq'), ('PETCT', 'uptake_min', 'clinical_network_merged.csv uptake_time', 'min'),
        ('PETCT', 'date_gap_days', 'clinical_network_merged.csv date_gap_days', 'clinical exam date - PET study date'),
        ('PETCT', 'W', 'all_connectomes.npz W', 'exp(-D), diag 0'), ('PETCT', 'D', 'subjects/<PID>/connectome.npz D', 'squared energy distance; W verified identical'),
        ('PETCT', 'weight/height', 'Dicom_organized.csv WB series weight (kg), height (m)', 'DICOM header; SUV_ratio matched'),
        ('PETCT', 'compressed SUV', 'compressed_K4000.npz <roi>__x / <roi>__w / <roi>__p', ''),
        ('both', 'fasting_glucose', 'NOT READ', 'excluded by user instruction'),
        ('both', 'MAS/NAB/KDE fields', 'NOT READ', 'excluded by user instruction')]
    pd.DataFrame(fm, columns=['cohort', 'field', 'source', 'note']).to_csv(q / 'field_mapping.csv', index=False)
    mu = []
    for name, d, cols in [('PETMRI', md, ['age', 'BMI', 'male', 'dose_MBq', 'uptake_min', 'weight_kg_dicom', 'height_m_dicom', 'q_SUL']),
                          ('PETCT', cd, ['age', 'BMI', 'male', 'dose_MBq', 'uptake_min', 'date_gap_days', 'weight_kg', 'weight_kg_dicom', 'height_m_dicom', 'q_SUL', 'weight_clinical_minus_dicom'])]:
        for c in cols:
            x = d[c].astype(float)
            q1, q3 = x.quantile([.25, .75])
            mu.append(dict(cohort=name, variable=c, n=int(x.notna().sum()), n_missing=int(x.isna().sum()), pct_missing=100 * x.isna().mean(),
                           mean=x.mean(), sd=x.std(), min=x.min(), q25=q1, median=x.median(), q75=q3, max=x.max(),
                           n_outside_3IQR_flag_only=int(((x < q1 - 3 * (q3 - q1)) | (x > q3 + 3 * (q3 - q1))).sum()),
                           unit={'age': 'years', 'BMI': 'kg/m^2', 'dose_MBq': 'MBq', 'uptake_min': 'min', 'weight_kg_dicom': 'kg', 'weight_kg': 'kg', 'height_m_dicom': 'm', 'date_gap_days': 'days', 'q_SUL': 'ratio LBM/weight'}.get(c, '')))
        for c in ['scanner'] + (['recon', 'sex'] if name == 'PETCT' else ['sex']):
            mu.append(dict(cohort=name, variable=c, n=int(d[c].notna().sum()), n_missing=int(d[c].isna().sum()),
                           pct_missing=100 * d[c].isna().mean(), unit='levels: ' + '; '.join(f'{k}={v}' for k, v in d[c].value_counts().items())))
    pd.DataFrame(mu).to_csv(q / 'missingness_and_units.csv', index=False)
    cov = []
    for name, d in [('PETMRI', md), ('PETCT', cd)]:
        cov.append(dict(cohort=name, n=len(d), pearson_age_BMI=d.age.corr(d.BMI), spearman_age_BMI=d.age.corr(d.BMI, method='spearman'),
                        age_min=d.age.min(), age_max=d.age.max(), BMI_min=d.BMI.min(), BMI_max=d.BMI.max(),
                        n_age_within5_of_41=int(d.age.between(36, 46).sum()), n_age_within5_of_68=int(d.age.between(63, 73).sum()),
                        n_age_within5_of_30=int(d.age.between(25, 35).sum()), n_age_within5_of_70=int(d.age.between(65, 75).sum()),
                        n_BMI_lt18_5=int((d.BMI < 18.5).sum()), n_BMI_ge30=int((d.BMI >= 30).sum())))
    pd.DataFrame(cov).to_csv(q / 'age_BMI_coverage.csv', index=False)
    strata = pd.concat([md.groupby(['sex']).size().rename('n').reset_index().assign(cohort='PETMRI', scanner=md.scanner.iloc[0]),
                        cd.groupby(['sex', 'scanner']).size().rename('n').reset_index().assign(cohort='PETCT')])
    strata.to_csv(q / 'coverage_by_sex_scanner.csv', index=False)

    cfg_locked = dict(CFG, config_hash=config_hash, input_hashes=hashes,
                      locked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      ED_definition_check_pass=ed_ok,
                      code_hashes={p.name: sha(p) for p in sorted(CODE.glob('*')) if p.is_file()})
    (inp / 'config_locked_resolved.json').write_text(json.dumps(cfg_locked, indent=2))
    pd.DataFrame(man).to_csv(q / 'input_manifest.csv', index=False)
    if not ed_ok:
        raise SystemExit('ED definition / SUL linearity check FAILED; see 00_QC/ED_definition_and_SUL_linearity_check.csv')
    print(json.dumps(dict(run_dir=str(run), n_PETMRI=len(md), n_PETCT=len(cd), SUL_MRI=int(md.SUL_available.sum()), SUL_CT=int(cd.SUL_available.sum()),
                          excluded=len(excl), ED_check=ed_ok), indent=1))


if __name__ == '__main__':
    main()
