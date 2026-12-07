"""Stage 00: PID <-> case mapping, Dixon / segmentation / CT inventory, grid checks, label mapping, anatomical-definition check."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r8_common import *  # noqa
import nibabel as nib
from concurrent.futures import ProcessPoolExecutor


def dixon_files(pid):
    d = MRW / 'Nifti' / pid
    fs = sorted(x.name for x in d.iterdir()) if d.is_dir() else []
    w = [f for f in fs if ('wfi3d' in f and f.endswith('_w.nii.gz')) or 'mr_t1_water' in f]
    f_ = [f for f in fs if ('wfi3d' in f and f.endswith('_f.nii.gz')) or 'mr_t1_fat' in f]
    return d, w, f_


def check_mri(pid):
    d, w, f_ = dixon_files(pid)
    r = dict(PID=pid, case_dir=str(d), case_exists=d.is_dir(), n_water=len(w), n_fat=len(f_), water='', fat='', status='ok', reason='')
    so, st, mw = MRW / 'MR' / pid / 'MR_T1_water_organ_seg.nii.gz', MRW / 'MR' / pid / 'MR_T1_water_tissue_seg.nii.gz', MRW / 'MR' / pid / 'MR_T1_water.nii.gz'
    r.update(organ_seg=str(so), tissue_seg=str(st), organ_seg_exists=so.exists(), tissue_seg_exists=st.exists())
    if not w or not f_:
        r.update(status='excluded', reason='missing water or fat image'); return r
    if len(w) > 1 or len(f_) > 1:
        ref = sha(mw) if mw.exists() else None
        pick = [x for x in w if ref and sha(d / x) == ref]
        wsel = pick[0] if pick else w[0]
        stem = wsel[:-len('_w.nii.gz')] if wsel.endswith('_w.nii.gz') else wsel.replace('water', '')
        fsel = [x for x in f_ if x.startswith(stem)] or f_
        r['reason'] = f'{len(w)} water / {len(f_)} fat images; chose {wsel} (' + ('equals MR_T1_water' if pick else 'first') + ')'
        w, f_ = [wsel], [fsel[0]]
    r.update(water=str(d / w[0]), fat=str(d / f_[0]))
    if not (so.exists() and st.exists()):
        r.update(status='excluded', reason='missing MR segmentation'); return r
    ims = {k: nib.load(p) for k, p in [('water', r['water']), ('fat', r['fat']), ('organ', so), ('tissue', st)]}
    ok = all(ims[k].shape == ims['water'].shape and np.allclose(ims[k].affine, ims['water'].affine, atol=1e-3) for k in ims)
    r.update(shape=str(ims['water'].shape), zooms=str(tuple(round(float(z), 3) for z in ims['water'].header.get_zooms()[:3])), grid_consistent=ok)
    if not ok:
        r.update(status='excluded', reason=(r['reason'] + '; ' if r['reason'] else '') + 'shape/affine mismatch water/fat/seg')
    return r


def check_ct(row):
    pid, organ, tissue = row
    fix = lambda p: Path(p) if Path(p).exists() else Path(str(p).replace('/Processed/', '/Processed/HC/'))
    o, t = fix(organ), fix(tissue)
    ct = Path(str(o).replace('/seg/', '/Nifti/').replace('CT_organ_seg.nii.gz', 'CT_WB.nii.gz'))
    r = dict(PID=pid, ct=str(ct), organ_seg=str(o), tissue_seg=str(t), ct_exists=ct.exists(), organ_exists=o.exists(), tissue_exists=t.exists(), status='ok', reason='')
    if not (ct.exists() and o.exists() and t.exists()):
        r.update(status='excluded', reason='missing CT or CT segmentation'); return r
    ims = {k: nib.load(p) for k, p in [('ct', ct), ('organ', o), ('tissue', t)]}
    ok = all(ims[k].shape == ims['ct'].shape and np.allclose(ims[k].affine, ims['ct'].affine, atol=1e-3) for k in ims)
    r.update(shape=str(ims['ct'].shape), grid_consistent=ok)
    if not ok:
        r.update(status='excluded', reason='shape/affine mismatch CT/seg')
    return r


def dice_check(pid):
    """PET space: age-analysis organ masks (seg/PET_organ_seg) vs the MR organ segmentation registered to PET (seg/PET_organ_seg_fromMR)."""
    a = np.asarray(nib.load(MRW / 'seg' / pid / 'PET_organ_seg.nii.gz').dataobj)
    f = MRW / 'seg' / pid / 'PET_organ_seg_fromMR.nii.gz'
    if not f.exists():
        return []
    b = np.asarray(nib.load(f).dataobj)
    out = []
    for n, lab in AGE_PETMRI_ROI.items():
        A = np.isin(a, lab); B = np.isin(b, MR_ROI[n][1]) if MR_ROI[n][1] else np.zeros_like(A)
        out.append(dict(PID=pid, organ=n, n_age=int(A.sum()), n_mr=int(B.sum()), dice=float(2 * (A & B).sum() / max(1, A.sum() + B.sum()))))
    return out


def main():
    ensure_dirs()
    o = RUN / '00_mapping'
    R5I = SENS / '03_R5' / 'E7' / '01_inputs'
    sm = pd.read_csv(R5I / 'subjects_PETMRI.csv', dtype={'PID': str})
    sc = pd.read_csv(R5I / 'subjects_PETCT.csv', dtype={'PID': str, 'clinical_pid': str})
    e7 = set(pd.read_csv(EXCL / 'E7.csv').PID)
    assert len(sm) == 863 and not (set(sm.PID) & e7) and len(sc) == 220
    if PILOT:
        rng = np.random.default_rng(3)
        o_ = sm.sort_values('age'); must = set(o_.PID.iloc[[0, -1]])
        sm = sm[sm.PID.isin(must | set(rng.choice(sm.PID, 18, replace=False)))].reset_index(drop=True)
        o_ = sc.sort_values('age'); must = set(o_.PID.iloc[[0, -1]])
        sc = sc[sc.PID.isin(must | set(rng.choice(sc.PID, 18, replace=False)))].reset_index(drop=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        mri = pd.DataFrame(list(ex.map(check_mri, sm.PID)))
    ctq = pd.read_csv(CTV / '00_QC' / 'analysis_subjects.csv', dtype={'PID': str}).set_index('PID')
    with ProcessPoolExecutor(WORKERS) as ex:
        ct = pd.DataFrame(list(ex.map(check_ct, [(p, ctq.organ[p], ctq.tissue[p]) for p in sc.PID])))
    mri.to_csv(o / 'mapping_PETMRI.csv', index=False); ct.to_csv(o / 'mapping_PETCT.csv', index=False)
    sm = sm.merge(mri[['PID', 'water', 'fat', 'organ_seg', 'tissue_seg', 'status', 'reason']], on='PID')
    sc = sc.merge(ct[['PID', 'ct', 'organ_seg', 'tissue_seg', 'status', 'reason']], on='PID')
    sm.to_csv(o / 'subjects_PETMRI.csv', index=False); sc.to_csv(o / 'subjects_PETCT.csv', index=False)
    # label mapping tables
    rows = [dict(organ=n, MR_source=MR_ROI[n][0], MR_labels=str(MR_ROI[n][1]), CT_source=CT_ROI[n][0], CT_labels=str(CT_ROI[n][1]),
                 age_PETMRI_source='organ (seg/PET_organ_seg.nii.gz)' if n in AGE_PETMRI_ROI else 'tissue (seg/PET_tissue_seg_fromMR.nii.gz)',
                 age_PETMRI_labels=str(AGE_PETMRI_ROI.get(n, MR_ROI[n][1]))) for n in NAMES]
    pd.DataFrame(rows).to_csv(o / 'label_mapping.csv', index=False)
    # anatomical definition check on 40 subjects (seed 20261116)
    rng = np.random.default_rng(20261116)
    pids = rng.choice(sm.PID, min(40, len(sm)), replace=False)
    with ProcessPoolExecutor(WORKERS) as ex:
        dl = [r for rr in ex.map(dice_check, pids) for r in rr]
    dd = pd.DataFrame(dl); dd.to_csv(o / 'dice_age_masks_vs_MRseg.csv', index=False)
    dsum = dd.groupby('organ').dice.describe()[['count', 'mean', '25%', '50%', '75%']].reset_index()
    dsum.to_csv(o / 'dice_summary.csv', index=False)
    res = dict(n_PETMRI=len(sm), PETMRI_status=mri.status.value_counts().to_dict(), PETMRI_reasons=mri[mri.reason != ''][['PID', 'reason']].to_dict('records'),
               n_PETCT=len(sc), PETCT_status=ct.status.value_counts().to_dict(), PETCT_reasons=ct[ct.reason != ''][['PID', 'reason']].to_dict('records'),
               PETCT_scanner=sc.scanner.value_counts().to_dict(),
               pid_mapping='PET/MRI PID string == Processed/Nifti and Processed/MR case folder name (identical naming); PET/CT via CT 00_QC/analysis_subjects '
                           'segmentation paths (folder moved to Processed/HC)',
               age_mask_definition=('PET/MRI age masks: organs from seg/<PID>/PET_organ_seg.nii.gz (45-label scheme incl. thyroid; NOT the MR total_mr '
                                    'segmentation), tissues from seg/<PID>/PET_tissue_seg_fromMR.nii.gz (MR tissue segmentation registered to PET). '
                                    'Dixon FF uses the MR-space total_mr / tissue segmentation; organ agreement summarised by Dice (PET space, '
                                    'seg/PET_organ_seg_fromMR as the registered MR segmentation). PET/CT: identical CT-space masks for SUV and HU.'),
               dice_median=dict(zip(dsum.organ, dsum['50%'])))
    js(res, o / 'mapping_summary.json')
    print(res['PETMRI_status'], res['PETCT_status'], dsum.round(3).to_string(), flush=True)
    mark('00_mapping')


if __name__ == '__main__':
    main()
