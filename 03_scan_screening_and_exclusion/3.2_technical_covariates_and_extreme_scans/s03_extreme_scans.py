"""Stage 03: extreme-scan review (V0 non-reference residuals; nothing is excluded automatically).
z = residual / SD(residual) per organ; primary list |z| > 10 in any organ, secondary |z| > 5.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from b_common import *  # noqa
from concurrent.futures import ProcessPoolExecutor

TECH = ['m_median', 'dose_MBq', 'dose_MBq_per_kg', 'uptake_min', 'glucose', 'weight_kg', 'scan_date_days']


def volumes(co, pids):
    base = MRI_SUBJ if co == 'PETMRI' else CT_SUBJ
    rows = []
    for p in pids:
        q = pd.read_csv(base / p / 'qc.csv').set_index('roi').loc[NAMES, 'volume_ml']
        rows.append(q.rename(p))
    return pd.DataFrame(rows)


def image_paths(co):
    if co == 'PETMRI':
        s = pd.read_csv(MRI_SELECTED, dtype={'PID': str})
    else:
        s = pd.read_csv(CT / '00_QC' / 'analysis_subjects.csv', dtype={'PID': str})
    s = s.set_index('PID')[['pet', 'organ', 'tissue', 'SUV_ratio']].copy()
    for c in ['pet', 'organ', 'tissue']:   # PET/CT processed data were later moved to Processed/HC/<name>
        s[c] = [x if Path(x).exists() else x.replace('/data/Processed/', '/data/Processed/HC/') for x in s[c]]
    return s


def mip_png(args):
    co, pid, paths, z, title, outfile = args
    import nibabel as nib
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(DISC))
    import spatial_k4000 as sk
    try:
        img = nib.as_closest_canonical(nib.load(paths['pet']))
        pet = img.get_fdata(dtype=np.float32) * float(paths['SUV_ratio'])
        segi = {src: nib.as_closest_canonical(nib.load(paths[src])) for src in ['organ', 'tissue']}

        def coords(im):   # world mm coordinates of voxel centres along x, y, z (canonical RAS, diagonal affine)
            a = im.affine
            return [a[k, 3] + a[k, k] * np.arange(im.shape[k]) for k in range(3)]
        cp = coords(img)
        mip_cor = np.nanmax(pet, axis=1).T          # (z, x)
        mip_sag = np.nanmax(pet, axis=0).T          # (z, y)
        fig, axs = plt.subplots(1, 3, figsize=(13, 7.5), gridspec_kw=dict(width_ratios=[1, .75, .9]))
        cmap = plt.get_cmap('tab20')
        for ax, mip, axis, h in [(axs[0], mip_cor, 1, 0), (axs[1], mip_sag, 0, 1)]:
            ax.imshow(mip, cmap='gray_r', vmin=0, vmax=8, origin='lower', aspect='equal', interpolation='nearest',
                      extent=[cp[h][0], cp[h][-1], cp[2][0], cp[2][-1]])
            for k, n in enumerate(NAMES):
                src, labels = sk.ROI[n]
                arr = np.rint(segi[src].get_fdata(dtype=np.float32)).astype(np.int16)
                m = np.isin(arr, labels).any(axis=axis).T
                cs = coords(segi[src])
                if m.any():
                    ax.contour(cs[h], cs[2], m.astype(float), levels=[.5], colors=[cmap(k % 20)], linewidths=.6 if abs(z[k]) < 5 else 1.6)
            ax.set_xticks([]); ax.set_yticks([])
        axs[0].set_title('Coronal MIP (SUV 0-8) + organ contours'); axs[1].set_title('Sagittal MIP')
        ax = axs[2]
        order = np.argsort(np.abs(z))[::-1]
        ax.barh(np.arange(15), z[order], color=[cmap(i % 20) for i in order])
        ax.set_yticks(np.arange(15)); ax.set_yticklabels([NAMES[i] for i in order], fontsize=8); ax.invert_yaxis()
        ax.axvline(0, color='k', lw=.5)
        for v in (-10, -5, 5, 10):
            ax.axvline(v, color='grey', lw=.4, ls=':')
        ax.set_xlabel('V0 residual z'); ax.set_title('Organ residual z (thick contour: |z| > 5)')
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(outfile, dpi=110)
        plt.close(fig)
        return pid, 'ok'
    except Exception as e:  # noqa
        return pid, 'failed: ' + repr(e)[:200]


def judge(r, pct, vol_pct, zrow):
    """Preliminary, rule-based reason codes (visual confirmation required)."""
    why = []
    if pct.get('dose_MBq_per_kg', 50) < 1 or pct.get('dose_MBq_per_kg', 50) > 99:
        why.append('定标或剂量异常（剂量/kg 处于队列 1%/99% 分位外）')
    if pct.get('m_median', 50) < 1 or pct.get('m_median', 50) > 99:
        why.append('全身摄取水平异常（m 处于 1%/99% 分位外；可能定标/剂量/真实全身状态）')
    if np.isfinite(r.uptake_min) and (r.uptake_min < 40 or r.uptake_min > 120):
        why.append('摄取时间异常（<40 或 >120 min）')
    if np.isfinite(r.glucose) and r.glucose > 11.1:
        why.append('高血糖（>11.1 mmol/L）')
    big = [NAMES[k] for k in np.flatnonzero(np.abs(zrow) > 10)]
    seg = [n for n in big if vol_pct.get(n, 50) < 1 or vol_pct.get(n, 50) > 99]
    if seg:
        why.append('分割可疑（极端器官体积处于 1%/99% 分位外：' + ','.join(seg) + '）')
    n_sys = max(int((zrow > 3).sum()), int((zrow < -3).sum()))
    if n_sys >= 5 and not why:
        why.append(f'可能为真实的全身异常（{n_sys} 个器官同向 |z|>3，无技术标记）')
    if not why:
        why.append('无法判断（无技术标记；需目视核查 MIP，含注射外渗）')
    return '；'.join(why)


def main():
    ensure_dirs()
    out = RUN / '03_extreme_scans'
    (out / 'qc_images').mkdir(exist_ok=True)
    cfg = CONFIG['extreme']
    summary = {}
    for co in COHORTS:
        d = cohort(co)
        E = v0_residuals(co, d.PID)
        Z = E / E.std(0, ddof=1)
        zt = pd.DataFrame(Z, columns=NAMES).assign(PID=d.PID.values)
        zt['max_abs_z'] = np.abs(Z).max(1)
        zt['organ_max_abs_z'] = [NAMES[i] for i in np.abs(Z).argmax(1)]
        zt['n_organs_abs_z_gt5'] = (np.abs(Z) > 5).sum(1)
        zt['whole_body_deviation'] = Z.mean(1)
        zt.to_csv(out / f'residual_z_{co}.csv', index=False)
        tech = pd.read_csv(RUN / '02_tech_covariates' / f'tech_covariates_{co}.csv', dtype={'PID': str}).set_index('PID')
        tech = tech.loc[d.PID]
        vol = volumes(co, d.PID)
        vol.to_csv(out / f'organ_volumes_ml_{co}.csv', index_label='PID')
        prim = zt[zt.max_abs_z > cfg['z_primary']].sort_values('max_abs_z', ascending=False)
        sec = zt[(zt.max_abs_z > cfg['z_secondary'])].sort_values('max_abs_z', ascending=False)
        sec.assign(primary=sec.max_abs_z > cfg['z_primary']).to_csv(out / f'secondary_list_abs_z_gt5_{co}.csv', index=False)
        rows = []
        for p in sec.PID:
            r = tech.loc[p]
            zrow = zt.set_index('PID').loc[p, NAMES].to_numpy(float)
            pct = {v: float((tech[v] < r[v]).mean() * 100 + (tech[v] == r[v]).mean() * 50) if np.isfinite(r[v]) else np.nan for v in TECH}
            vpct = {n: float((vol[n] < vol.loc[p, n]).mean() * 100) for n in NAMES}
            row = dict(PID=p, primary=bool(p in set(prim.PID)), max_abs_z=float(np.abs(zrow).max()),
                       organs_abs_z_gt10=';'.join(NAMES[k] for k in np.flatnonzero(np.abs(zrow) > 10)),
                       organs_abs_z_gt5=';'.join(NAMES[k] for k in np.flatnonzero(np.abs(zrow) > 5)),
                       age=r.age, sex=r.gender, BMI=r.BMI, scan_date=r.scan_date_iso, device=r.device_group,
                       inject_location=r.get('inject_location'))
            for v in TECH:
                row[v] = r[v]; row[v + '_pct'] = pct[v]
            for k, n in enumerate(NAMES):
                row['z_' + n] = zrow[k]
            for n in NAMES:
                row['vol_' + n] = vol.loc[p, n]; row['volpct_' + n] = vpct[n]
            row['preliminary_reason'] = judge(r, pct, vpct, zrow)
            rows.append(row)
        ext = pd.DataFrame(rows)
        ext.to_csv(out / f'extreme_scans_{co}.csv', index=False)
        prim[['PID']].to_csv(out / f'extreme_primary_PIDs_{co}.csv', index=False)
        # images: all |z| > 5 subjects + 3 controls
        rng = np.random.default_rng(cfg['control_seed'])
        pool = zt[zt.max_abs_z < .5].PID.to_numpy()
        if len(pool) < 3:
            pool = zt.sort_values('max_abs_z').PID.to_numpy()[:20]
        ctrl = list(rng.choice(pool, min(cfg['controls'], len(pool)), replace=False))
        pd.DataFrame(dict(PID=ctrl)).to_csv(out / f'controls_{co}.csv', index=False)
        ip = image_paths(co)
        jobs = []
        zi = zt.set_index('PID')
        for p, kind in [(p, 'extreme' if p in set(prim.PID) else 'secondary') for p in sec.PID] + [(p, 'control') for p in ctrl]:
            title = f'{co} {kind}: {p}  max|z| = {zi.loc[p, "max_abs_z"]:.1f} ({zi.loc[p, "organ_max_abs_z"]})'
            jobs.append((co, p, ip.loc[p].to_dict(), zi.loc[p, NAMES].to_numpy(float), title, str(out / 'qc_images' / f'{co}_{kind}_{p}.png')))
        if PILOT:
            jobs = jobs[:2] + [j for j in jobs if 'control' in j[-1]][:1]
        with ProcessPoolExecutor(max_workers=min(WORKERS, 6)) as ex:
            st = dict(ex.map(mip_png, jobs))
        summary[co] = dict(n_nonref=len(d), n_primary_abs_z_gt10=len(prim), n_secondary_abs_z_gt5=len(sec),
                           primary_PIDs=prim.PID.tolist(), primary_organs=prim.organ_max_abs_z.value_counts().to_dict(),
                           images=st, controls=ctrl)
        print(co, summary[co]['n_primary_abs_z_gt10'], summary[co]['n_secondary_abs_z_gt5'], flush=True)
    js(summary, out / 'extreme_summary.json')


if __name__ == '__main__':
    main()
