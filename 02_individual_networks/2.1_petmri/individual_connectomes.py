"""K=4000 weighted PET individualized connectomes; runnable through notebook 02."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import spatial_k4000 as spatial

K = 4000
MIN_VOXELS = 20
AGE_GROUPS = ['<45', '45-60', '>60']
ROI_NAMES = spatial.ROI_NAMES
IU = np.triu_indices(len(ROI_NAMES), 1)


def age_group(age):
    age = float(age)
    if not np.isfinite(age) or age < 0:
        raise ValueError('年龄必须为非负有限数值')
    return '<45' if age < 45 else ('45-60' if age <= 60 else '>60')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_signature(path):
    p = Path(path)
    s = p.stat()
    return [str(p), s.st_size, s.st_mtime_ns]


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    os.replace(temp, path)


def build_cohort(base, metadata_path):
    """Audit all scan folders; conservatively keep first scan per subject key."""
    base = Path(base)
    d = pd.read_csv(metadata_path, dtype={'PID': str})
    d['PID'] = d.PID.str.strip()
    for col in ['age', 'SUV_ratio', 'BMI']:
        if col not in d:
            d[col] = np.nan
        d[col] = pd.to_numeric(d[col], errors='coerce')
    d['gender'] = d.gender.astype(str).str.strip().str.upper()
    relevant = ['age', 'gender', 'SUV_ratio', 'BMI']
    if 'subject_id' in d:
        relevant.append('subject_id')
    conflicts = d.groupby('PID')[relevant].nunique(dropna=False).gt(1).any(axis=1)
    bad = set(conflicts[conflicts].index)
    clean = d[~d.PID.isin(bad)].drop_duplicates('PID').set_index('PID')
    rows = []
    for folder in sorted((base/'seg').iterdir()):
        if not folder.is_dir():
            continue
        pid = folder.name
        info = clean.loc[pid].to_dict() if pid in clean.index else {}
        paths = dict(pet=base/'PET'/pid/'PET.nii.gz', organ=folder/'PET_organ_seg.nii.gz',
                     tissue=folder/'PET_tissue_seg_fromMR.nii.gz')
        reasons = []
        if pid in bad:
            reasons.append('conflicting_metadata')
        if not info:
            reasons.append('no_unique_metadata')
        for key, path in paths.items():
            if not path.exists():
                reasons.append('missing_' + key)
        age = info.get('age', np.nan)
        ratio = info.get('SUV_ratio', np.nan)
        if not np.isfinite(age) or age < 0:
            reasons.append('invalid_age')
        if not np.isfinite(ratio) or ratio <= 0:
            reasons.append('invalid_suv_ratio')
        if info.get('gender') not in ['M', 'F']:
            reasons.append('invalid_sex')
        subject = info.get('subject_id')
        if subject is None or pd.isna(subject) or not str(subject).strip():
            subject = pid.split('_PM')[0]
        rows.append(dict(PID=pid, subject_key=str(subject), **{k:str(v) for k,v in paths.items()},
                         age=age, age_group=age_group(age) if np.isfinite(age) and age >= 0 else '',
                         gender=info.get('gender', ''), BMI=info.get('BMI', np.nan), SUV_ratio=ratio,
                         eligible=not reasons, reason=';'.join(reasons)))
    manifest = pd.DataFrame(rows)
    eligible = manifest[manifest.eligible].copy()
    duplicates = eligible[eligible.duplicated('subject_key', keep='first')].copy()
    cohort = eligible.drop_duplicates('subject_key').reset_index(drop=True)
    return manifest, cohort, d[d.PID.isin(bad)], duplicates


def load_vectors(path, qc):
    """Validate weighted point masses before accepting any compression cache."""
    if set(qc.roi) != set(ROI_NAMES) or qc.roi.duplicated().any():
        raise ValueError('缓存 QC 节点与当前 15 节点不一致')
    q = qc.set_index('roi')
    if (q.n_raw < MIN_VOXELS).any():
        raise ValueError('缓存中存在缺失/过小 ROI')
    data = {}
    with np.load(path, allow_pickle=False) as z:
        cached_rois = {key.split('__')[0] for key in z.files if key.endswith('__suv')}
        if cached_rois != set(ROI_NAMES):
            raise ValueError('缓存向量节点不匹配')
        for roi in ROI_NAMES:
            a = z[roi+'__suv'].astype(float)
            w = z[roi+'__weight'].astype(float)
            p = z[roi+'__xyz_mm'].astype(float)
            if a.ndim != 1 or w.shape != a.shape or p.shape != (len(a), 3):
                raise ValueError('缓存向量维度不正确: '+roi)
            if len(a) != min(K, int(q.loc[roi, 'n_raw'])):
                raise ValueError('缓存不是 K=4000 的代表点数: '+roi)
            if not np.isfinite(p).all() or not np.isfinite(a).all() or not np.isfinite(w).all() or (w <= 0).any():
                raise ValueError('缓存存在非有限值或无效权重: '+roi)
            if not np.isclose(w.sum(), q.loc[roi, 'n_raw'], rtol=0, atol=1e-6):
                raise ValueError('缓存权重质量不守恒: '+roi)
            data[roi] = (p, a, w)
    return data


def make_connectome(vectors):
    """ED=2E|X-Y|-E|X-X'|-E|Y-Y'|, matching SciPy energy_distance**2."""
    dists = {roi:spatial.distribution(vectors[roi][1], vectors[roi][2]) for roi in ROI_NAMES}
    D = np.zeros((len(ROI_NAMES), len(ROI_NAMES)))
    for i, j in zip(*IU):
        D[i, j] = D[j, i] = spatial.ed_sorted(dists[ROI_NAMES[i]], dists[ROI_NAMES[j]])
    if not np.isfinite(D).all() or (D < 0).any():
        raise ValueError('无效 Energy distance')
    S = np.exp(-D)  # Mathematical similarity: diagonal exactly 1.
    A = S.copy()
    np.fill_diagonal(A, 0.)  # Graph adjacency: exclude self-loops.
    return D, S, A


def compatible_pilot_dirs(root):
    """Only the explicitly audited 15-node algorithm/version may be reused."""
    candidates = []
    if root is None:
        return candidates
    roi_config = json.loads(json.dumps(spatial.ROI))
    for directory in sorted(Path(root).glob('pilot_*')):
        try:
            c = json.loads((directory/'config.json').read_text())
            if (c['version'] != '2.0.0-pet-all-organs' or c['roi'] != roi_config
                or c['algorithm'] != spatial.ALGO or c['min_voxels'] != MIN_VOXELS
                or c['pet_already_suv'] or K not in c['targets']
                or c['label_maps'] != json.loads(json.dumps(spatial.QC_LABEL_MAPS))):
                continue
            candidates.append((directory, c))
        except (OSError, ValueError, KeyError):
            continue
    return candidates


def find_pilot_cache(row, metadata_path, candidates):
    required = [file_signature(metadata_path)] + [file_signature(row[key]) for key in ['pet','organ','tissue']]
    for directory, config in candidates:
        signatures = {item[0]:item for item in config['inputs']}
        if any(signatures.get(item[0]) != item for item in required):
            continue
        dest = directory/'subjects'/row.PID
        try:
            done = json.loads((dest/'complete.json').read_text())
            if done['PID'] != row.PID or done['run_id'] != directory.name.removeprefix('pilot_'):
                continue
            qc = pd.read_csv(dest/'qc.csv')
            vectors = load_vectors(dest/f'compressed_K{K}.npz', qc)
            return dest, qc, vectors
        except (OSError, ValueError, KeyError):
            continue
    return None


def process_subject(row, run_dir, settings, metadata_path, candidates):
    dest = run_dir/'subjects'/row.PID
    dest.mkdir(parents=True, exist_ok=True)
    fingerprint = digest(dict(settings=settings, metadata=dict(age=float(row.age), age_group=str(row.age_group),
        subject_key=str(row.subject_key), gender=str(row.gender), SUV_ratio=float(row.SUV_ratio)),
        files=[file_signature(row[key]) for key in ['pet','organ','tissue']]))
    marker = dest/'complete.json'
    products = ['compressed_K4000.npz', 'qc.csv', 'roi_summary.csv', 'connectome.npz',
                'energy_distance.csv', 'similarity_exp_neg_distance.csv', 'adjacency.csv', 'edges.csv']
    if marker.exists():
        old = json.loads(marker.read_text())
        if old.get('fingerprint') == fingerprint and all((dest/f).exists() for f in products):
            return {**old, 'resumed': True}
        marker.unlink()  # stale completion flag only; outputs replaced below
    start = time.perf_counter()
    cache = find_pilot_cache(row, metadata_path, candidates)
    if cache is not None:
        source, qc, vectors = cache
        shutil.copy2(source/f'compressed_K{K}.npz', dest/f'compressed_K{K}.npz')
        origin = str(source)
    else:
        raw, qc = spatial.load_subject(row)
        qc.to_csv(dest/'qc.csv', index=False)
        missing = qc[qc.n_raw < MIN_VOXELS]
        if len(missing):
            raise ValueError('缺失/过小 ROI: '+', '.join(f'{r.roi}={r.n_raw}' for r in missing.itertuples()))
        vectors, payload = {}, {}
        for roi in ROI_NAMES:
            points, vals = raw.pop(roi)
            p, a, w, history = spatial.compress(points, vals, K, **spatial.ALGO)
            vectors[roi] = (p, a, w)
            for key, value in [('xyz_mm',p),('suv',a),('weight',w),('history',history)]:
                payload[roi+'__'+key] = value
        np.savez_compressed(dest/f'compressed_K{K}.npz', **payload)
        origin = 'new_compression'
    qc.to_csv(dest/'qc.csv', index=False)
    D, S, A = make_connectome(vectors)
    np.savez_compressed(dest/'connectome.npz', roi_names=np.asarray(ROI_NAMES),
        energy_distance=D, similarity=S, adjacency=A, PID=np.asarray(row.PID),
        age=np.asarray(row.age), age_group=np.asarray(row.age_group), K=np.asarray(K))
    for filename, matrix in [('energy_distance.csv',D),('similarity_exp_neg_distance.csv',S),('adjacency.csv',A)]:
        pd.DataFrame(matrix, index=ROI_NAMES, columns=ROI_NAMES).to_csv(dest/filename, index_label='roi')
    edges = pd.DataFrame(dict(PID=row.PID, age=row.age, age_group=row.age_group,
        roi_i=np.asarray(ROI_NAMES)[IU[0]], roi_j=np.asarray(ROI_NAMES)[IU[1]],
        energy_distance=D[IU], connectivity=A[IU]))
    edges.to_csv(dest/'edges.csv', index=False)
    rows = []
    for roi, (_, a, w) in vectors.items():
        mean, sd, p05, median, p95 = spatial.summary(spatial.distribution(a, w))
        rows.append(dict(roi=roi, n_compressed=len(a), weight_sum=w.sum(),
            compressed_SUVmean=mean, compressed_SUVsd=sd, compressed_SUVp05=p05,
            compressed_SUVmedian=median, compressed_SUVp95=p95))
    qc.merge(pd.DataFrame(rows), on='roi', validate='one_to_one').to_csv(dest/'roi_summary.csv', index=False)
    done = dict(PID=row.PID, subject_key=row.subject_key, age=float(row.age), age_group=row.age_group,
        gender=row.gender, fingerprint=fingerprint, compression_origin=origin,
        seconds=time.perf_counter()-start, resumed=False, K=K, n_nodes=len(ROI_NAMES), n_edges=len(IU[0]))
    atomic_json(marker, done)
    return done


def run_pipeline(base, metadata_path, out_root, pilot_root=None, mode='all', smoke_n=2):
    """mode=all processes all deduplicated eligible subjects; cached is a test subset."""
    if mode not in ['all', 'smoke', 'cached']:
        raise ValueError('mode must be all / smoke / cached')
    manifest, cohort, conflicts, repeats = build_cohort(base, metadata_path)
    candidates = compatible_pilot_dirs(pilot_root)
    if mode == 'cached':
        available = {p.parent.name for directory, _ in candidates for p in (directory/'subjects').glob('*/complete.json')}
        cohort = cohort[cohort.PID.isin(available)].copy()
    elif mode == 'smoke':
        available = {p.parent.name for directory, _ in candidates for p in (directory/'subjects').glob('*/complete.json')}
        cohort = pd.concat([cohort[cohort.PID.isin(available)], cohort[~cohort.PID.isin(available)]]).head(smoke_n).copy()
    cohort = cohort.reset_index(drop=True)
    if cohort.empty:
        raise RuntimeError('没有入选病例')
    settings = dict(version='1.0.0', K=K, roi=spatial.ROI, algorithm=spatial.ALGO,
        min_voxels=MIN_VOXELS, pet_already_suv=False, age_groups={'<45':'age < 45','45-60':'45 <= age <= 60','>60':'age > 60'},
        distance='weighted ED = scipy.stats.energy_distance**2', similarity='exp(-ED)', adjacency_diagonal=0,
        helper_sha256=hashlib.sha256(Path(spatial.__file__).read_bytes()).hexdigest(),
        pipeline_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    run_id = digest(dict(settings=settings, mode=mode, selected=cohort.PID.tolist(),
                        metadata=file_signature(metadata_path)))[:12]
    run_dir = Path(out_root)/(mode+'_'+run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(run_dir/'config.json', dict(**settings, mode=mode, run_id=run_id,
        base=str(base), metadata_path=str(metadata_path), pilot_root=str(pilot_root)))
    manifest.to_csv(run_dir/'manifest.csv', index=False)
    cohort.to_csv(run_dir/'selected_subjects.csv', index=False)
    conflicts.to_csv(run_dir/'metadata_conflicts.csv', index=False)
    repeats.to_csv(run_dir/'repeat_scans_excluded.csv', index=False)
    pd.DataFrame([dict(index=i, roi=o, source=spatial.ROI[o][0], labels=json.dumps(spatial.ROI[o][1]))
                  for i,o in enumerate(ROI_NAMES)]).to_csv(run_dir/'roi_mapping.csv', index=False)
    print(f'Mode={mode}; folders={len(manifest)}; selected={len(cohort)}; K={K}; nodes=15; edges=105', flush=True)
    print('Output:', run_dir, flush=True)
    completed, failures = [], []
    for i, row in cohort.iterrows():
        try:
            completed.append(process_subject(row, run_dir, settings, metadata_path, candidates))
            status = ('resumed' if completed[-1]['resumed'] else
                      'new' if completed[-1]['compression_origin'] == 'new_compression' else 'pilot cache')
            print(f'{i+1}/{len(cohort)} completed ({status})', flush=True)
        except Exception as exc:
            failures.append(dict(PID=row.PID, age=row.age, age_group=row.age_group, error=repr(exc)))
            print(f'{i+1}/{len(cohort)} FAILED: {exc}', flush=True)
        pd.DataFrame(failures, columns=['PID','age','age_group','error']).to_csv(run_dir/'failures.csv', index=False)
    records = pd.DataFrame(completed)
    records.to_csv(run_dir/'completed_subjects.csv', index=False)
    counts = cohort.groupby('age_group').size().reindex(AGE_GROUPS, fill_value=0).rename('selected').to_frame()
    counts['completed'] = (records.groupby('age_group').size().reindex(AGE_GROUPS, fill_value=0)
                           if len(records) else 0)
    counts['failed'] = counts.selected-counts.completed
    counts.to_csv(run_dir/'completion_by_age_group.csv', index_label='age_group')
    if not len(records):
        raise RuntimeError(f'没有成功病例；检查 {run_dir}/failures.csv')
    aggregate(run_dir, records)
    import platform, scipy, nibabel, matplotlib
    atomic_json(run_dir/'versions.json', dict(python=platform.python_version(), numpy=np.__version__,
        pandas=pd.__version__, scipy=scipy.__version__, nibabel=nibabel.__version__, matplotlib=matplotlib.__version__))
    print(counts, flush=True)
    return run_dir, records, counts


def aggregate(run_dir, records):
    matrices, distances, edges = [], [], []
    for row in records.itertuples():
        dest = run_dir/'subjects'/row.PID
        with np.load(dest/'connectome.npz', allow_pickle=False) as z:
            matrices.append(z['adjacency']); distances.append(z['energy_distance'])
        edges.append(pd.read_csv(dest/'edges.csv'))
    A, D = np.stack(matrices), np.stack(distances)
    np.savez_compressed(run_dir/'all_connectomes.npz', PID=records.PID.to_numpy(dtype=str),
        age=records.age.to_numpy(dtype=float), age_group=records.age_group.to_numpy(dtype=str),
        roi_names=np.asarray(ROI_NAMES), adjacency=A, energy_distance=D)
    pd.concat(edges, ignore_index=True).to_csv(run_dir/'all_edges.csv', index=False)
    strength = records[['PID','age','age_group']].copy()
    for i, roi in enumerate(ROI_NAMES):
        strength[roi] = A[:, i, :].sum(axis=1)
    strength.to_csv(run_dir/'node_strength.csv', index=False)
    group_dir = run_dir/'age_groups';group_dir.mkdir(exist_ok=True)
    for group, slug in zip(AGE_GROUPS, ['lt45','45to60','gt60']):
        mask = records.age_group.to_numpy() == group
        if not mask.any():
            continue
        mean = A[mask].mean(axis=0)  # mean(exp(-D)), NOT exp(-mean(D))
        sd = A[mask].std(axis=0, ddof=1) if mask.sum() > 1 else np.full_like(mean, np.nan)
        pd.DataFrame(mean, index=ROI_NAMES, columns=ROI_NAMES).to_csv(group_dir/f'{slug}_mean_adjacency.csv')
        pd.DataFrame(sd, index=ROI_NAMES, columns=ROI_NAMES).to_csv(group_dir/f'{slug}_sd_adjacency.csv')
        pd.DataFrame(dict(roi_i=np.asarray(ROI_NAMES)[IU[0]], roi_j=np.asarray(ROI_NAMES)[IU[1]],
            n=int(mask.sum()), mean_connectivity=mean[IU], sd_connectivity=sd[IU])).to_csv(group_dir/f'{slug}_edge_summary.csv', index=False)


def plot_results(run_dir):
    """Descriptive figures only; save PDF, never PNG/JPG."""
    run_dir = Path(run_dir)
    records = pd.read_csv(run_dir/'completed_subjects.csv')
    mode = json.loads((run_dir/'config.json').read_text())['mode']
    fig_dir = run_dir/'figures';fig_dir.mkdir(exist_ok=True)
    with np.load(run_dir/'all_connectomes.npz', allow_pickle=False) as z:
        A = z['adjacency']
    fig, axes = plt.subplots(1, 3, figsize=(19, 6), constrained_layout=True)
    im = None
    for ax, group in zip(axes, AGE_GROUPS):
        mask = records.age_group.to_numpy() == group
        if not mask.any():
            ax.set_title(f'{group} years | n=0');ax.axis('off');continue
        im = ax.imshow(A[mask].mean(axis=0), vmin=0, vmax=1, cmap='viridis')
        ax.set(xticks=range(len(ROI_NAMES)), yticks=range(len(ROI_NAMES)),
               xticklabels=ROI_NAMES, yticklabels=ROI_NAMES, title=f'{group} years | n={mask.sum()}')
        ax.tick_params(axis='x', rotation=90, labelsize=8);ax.tick_params(axis='y', labelsize=8)
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=.65, label='Mean individual exp(-ED), diagonal=0')
    fig.suptitle(f'{mode} | K=4000 | Descriptive age-group means')
    fig.savefig(fig_dir/'age_group_mean_connectomes.pdf', bbox_inches='tight');plt.show();plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    im = ax.imshow(A[0], vmin=0, vmax=1, cmap='viridis')
    ax.set(xticks=range(len(ROI_NAMES)), yticks=range(len(ROI_NAMES)),
           xticklabels=ROI_NAMES, yticklabels=ROI_NAMES,
           title=f'{mode} | Example individual | Age group {records.age_group.iloc[0]} | K=4000')
    ax.tick_params(axis='x', rotation=90)
    fig.colorbar(im, ax=ax, label='exp(-ED), diagonal=0')
    fig.savefig(fig_dir/'example_individual_connectome.pdf', bbox_inches='tight');plt.show();plt.close(fig)
    counts = pd.read_csv(run_dir/'completion_by_age_group.csv').set_index('age_group').reindex(AGE_GROUPS)
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    counts[['completed','failed']].plot.bar(stacked=True, ax=ax, color=['tab:blue','tab:orange'])
    ax.set(xlabel='Age group (years)', ylabel='Subjects', title=f'{mode} | Completion by age group')
    ax.tick_params(axis='x', rotation=0)
    fig.savefig(fig_dir/'age_group_counts.pdf', bbox_inches='tight');plt.show();plt.close(fig)
    print('PDF figures:', fig_dir)
