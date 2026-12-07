"""Assemble the 122 anzhen_os.xlsx patients (NIfTI + organ/tissue seg) and fill missing
organ segmentations with the AKH_Fever pipeline (preprocess.segment_CT).

Stages (each is idempotent / skips finished work):
  copy      copy NIfTI + existing organ/tissue seg from HDD_3 Processed
  validate  re-run segment_CT ('total' + 'tissue_types') on 3 already-segmented cases,
            Dice vs the existing seg
  resample  re-derive every existing PET seg from its CT seg with resmaple_seg, compare
  organ     segment_CT('total') for every patient without organ seg, install the result
Run under: sg ds_fdg_anzhenhf_ro, taskset -c 0-11
"""
import os, sys, shutil, time
import numpy as np, pandas as pd, nibabel as nib

sys.path.insert(0, '/mnt/HDD_1/FDG/AKH_Fever/script')
import preprocess  # noqa: E402  (AKH_Fever code: segment_CT, resmaple_seg)

SRC = '/mnt/HDD_3/FDG/Anzhen_heart_failure/imaging/Processed'
OUT = '/mnt/HDD_1/HDD2_users/hanfei/age/anzhen_hf_122'
NIFTI = ['CT_WB.nii.gz', 'PET_WB.nii.gz', 'CT_BRAIN.nii.gz', 'PET_BRAIN.nii.gz']
SEG = {'organ': ['CT_WB_seg_seg.nii.gz', 'PET_WB_seg_seg.nii.gz'],
       'tissue': ['CT_WB_tissue_tissue.nii.gz', 'PET_WB_tissue_tissue.nii.gz']}
TASK_NAME = {'total': ('organ', 'CT_WB_seg_seg.nii.gz', 'PET_WB_seg_seg.nii.gz'),
             'tissue_types': ('tissue', 'CT_WB_tissue_tissue.nii.gz', 'PET_WB_tissue_tissue.nii.gz')}
AKH_NAME = {'total': 'organ', 'tissue_types': 'tissue'}  # segment_CT output: CT_<name>_seg.nii.gz


def log(*a):
    print(time.strftime('%F %T'), *a, flush=True)


def manifest():
    m = pd.read_csv(f'{OUT}/scripts/match_source.csv')
    m = m.rename(columns={'seg_pid': 'PID'})
    return m


def copy_file(src, dst):
    if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst + '.part')
    os.replace(dst + '.part', dst)


def stage_copy(m):
    rows = []
    for _, r in m.iterrows():
        pid, coh = r.PID, r.cohort
        rec = dict(name=r['name'], exam_date=r.exam_date, PID=pid, src_cohort=coh,
                   seg_date=r.seg_date, match_status=r.status, note=r.get('note', ''))
        for f in NIFTI:
            s = f'{SRC}/nifti/{coh}/{pid}/{f}'
            if os.path.exists(s):
                copy_file(s, f'{OUT}/nifti/{pid}/{f}')
            rec[f.replace('.nii.gz', '')] = os.path.exists(f'{OUT}/nifti/{pid}/{f}')
        for kind, files in SEG.items():
            ok = True
            for f in files:
                s = f'{SRC}/seg/{coh}/{pid}/{kind}/{f}'
                if os.path.exists(s):
                    copy_file(s, f'{OUT}/seg/{pid}/{kind}/{f}')
                else:
                    ok = False
            rec[f'{kind}_source'] = 'existing(HDD_3)' if ok else 'missing'
        rows.append(rec)
        log('copied', pid)
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT}/manifest.csv', index=False, encoding='utf-8-sig')
    log('copy done', len(df))
    return df


def link_inputs(work, pids):
    for pid in pids:
        d = f'{work}/nifti/{pid}'
        os.makedirs(d, exist_ok=True)
        for a, b in [('CT.nii.gz', 'CT_WB.nii.gz'), ('PET.nii.gz', 'PET_WB.nii.gz')]:
            if not os.path.lexists(f'{d}/{a}'):
                os.symlink(f'{OUT}/nifti/{pid}/{b}', f'{d}/{a}')


def dice_table(a, b, pid, task):
    rows = []
    for lab in np.union1d(np.unique(a), np.unique(b)):
        if lab == 0:
            continue
        x, y = a == lab, b == lab
        rows.append(dict(PID=pid, task=task, label=int(lab), vox_existing=int(x.sum()),
                         vox_rerun=int(y.sum()),
                         dice=2 * (x & y).sum() / (x.sum() + y.sum())))
    return rows


def stage_validate(df, n=3):
    work = f'{OUT}/_validation'
    pids = df[df.organ_source == 'existing(HDD_3)'].PID.head(n).tolist()
    link_inputs(work, pids)
    rows = []
    for task, (kind, ct_name, pet_name) in TASK_NAME.items():
        log('validate segment_CT', task, pids)
        preprocess.segment_CT(f'{work}/nifti', f'{work}/seg', seg_task=task)
        for pid in pids:
            new_ct = f'{work}/seg/{pid}/CT_{AKH_NAME[task]}_seg.nii.gz'
            new_pet = f'{work}/seg/{pid}/PET_{AKH_NAME[task]}_seg.nii.gz'
            if not os.path.exists(new_pet):
                log('  validation output missing', pid, task); continue
            for mod, new, old in [('CT', new_ct, f'{OUT}/seg/{pid}/{kind}/{ct_name}'),
                                  ('PET', new_pet, f'{OUT}/seg/{pid}/{kind}/{pet_name}')]:
                a = np.asarray(nib.load(old).dataobj); b = np.asarray(nib.load(new).dataobj)
                if a.shape != b.shape:
                    log('  shape mismatch', pid, task, mod, a.shape, b.shape); continue
                for r in dice_table(a, b, pid, task):
                    r['space'] = mod; rows.append(r)
    v = pd.DataFrame(rows)
    v.to_csv(f'{OUT}/qc/validation_rerun_dice.csv', index=False)
    if len(v):
        s = v.groupby(['task', 'space', 'PID']).agg(
            n_labels=('label', 'size'), mean_dice=('dice', 'mean'), median_dice=('dice', 'median'),
            vox_weighted_dice=('dice', lambda d: np.average(d, weights=v.loc[d.index, 'vox_existing'] + 1)))
        s.to_csv(f'{OUT}/qc/validation_rerun_summary.csv')
        log('validation summary\n' + s.round(4).to_string())


def stage_resample(df):
    rows = []
    for _, r in df.iterrows():
        pid = r.PID
        pet_nii = nib.load(f'{OUT}/nifti/{pid}/PET_WB.nii.gz')
        for kind, (ct_name, pet_name) in SEG.items():
            if r[f'{kind}_source'] != 'existing(HDD_3)':
                continue
            ct_seg = nib.load(f'{OUT}/seg/{pid}/{kind}/{ct_name}')
            old = np.asarray(nib.load(f'{OUT}/seg/{pid}/{kind}/{pet_name}').dataobj)
            new = preprocess.resmaple_seg(ct_seg, pet_nii)
            same_shape = old.shape == new.shape
            agree = float((old == new).mean()) if same_shape else np.nan
            fg = (old > 0) | (new > 0)
            fg_agree = float((old[fg] == new[fg]).mean()) if same_shape and fg.any() else np.nan
            rows.append(dict(PID=pid, kind=kind, same_shape=same_shape, voxel_agreement=agree,
                             foreground_agreement=fg_agree, identical=bool(same_shape and agree == 1.0)))
        log('resample check', pid)
    q = pd.DataFrame(rows)
    q.to_csv(f'{OUT}/qc/pet_seg_resample_check.csv', index=False)
    log('resample check summary\n' + q.groupby('kind')[['identical', 'voxel_agreement', 'foreground_agreement']]
        .agg(['mean', 'min']).round(5).to_string())


def stage_organ(df):
    work = f'{OUT}/_work_organ'
    pids = df[df.organ_source != 'existing(HDD_3)'].PID.tolist()
    log('organ segmentation for', len(pids), 'patients')
    link_inputs(work, pids)
    preprocess.segment_CT(f'{work}/nifti', f'{work}/seg', seg_task='total')
    for pid in pids:
        ct = f'{work}/seg/{pid}/CT_organ_seg.nii.gz'
        pet = f'{work}/seg/{pid}/PET_organ_seg.nii.gz'
        if os.path.exists(ct) and os.path.exists(pet):
            d = f'{OUT}/seg/{pid}/organ'
            os.makedirs(d, exist_ok=True)
            shutil.copyfile(ct, f'{d}/CT_WB_seg_seg.nii.gz')
            shutil.copyfile(pet, f'{d}/PET_WB_seg_seg.nii.gz')
            df.loc[df.PID == pid, 'organ_source'] = 'new(AKH_Fever segment_CT total)'
        else:
            log('  ORGAN FAILED', pid)
    df.to_csv(f'{OUT}/manifest.csv', index=False, encoding='utf-8-sig')
    log('organ done; organ_source counts\n' + df.organ_source.value_counts().to_string())


if __name__ == '__main__':
    os.makedirs(f'{OUT}/qc', exist_ok=True)
    stages = sys.argv[1:] or ['copy', 'validate', 'resample', 'organ']
    df = stage_copy(manifest()) if 'copy' in stages else pd.read_csv(f'{OUT}/manifest.csv')
    if 'validate' in stages: stage_validate(df)
    if 'resample' in stages: stage_resample(df)
    if 'organ' in stages: stage_organ(df)
    log('ALL DONE')
