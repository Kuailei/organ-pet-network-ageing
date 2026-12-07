"""Stage 00: version checks, cache-key mapping, linear-scaling verification, cohort tables."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r3_common import *  # noqa
import numpy as np
import pandas as pd
sys.path.insert(0, str(DISC))
import spatial_k4000 as frozen  # noqa: E402


def main():
    ensure_dirs()
    out = RUN / '00_QC'
    chk = {}
    # --- stage04 integrity
    oh = json.loads((S04 / 'output_hashes.json').read_text())
    chk['stage04_outputs_unchanged'] = all(sha(S04 / k) == v for k, v in oh.items())
    oh5 = json.loads((S05 / 'output_hashes.json').read_text())
    chk['stage05_data_outputs_unchanged'] = all(sha(S05 / k) == v for k, v in oh5.items() if not k.endswith('.pdf'))
    changed_pdfs = [k for k, v in oh5.items() if k.endswith('.pdf') and sha(S05 / k) != v]
    chk['stage05_source04_is_6d4b'] = json.loads((S05 / 'config.json').read_text())['source04'].endswith('organ_vulnerability_6d4b0dce22d3')
    for f in ['residual_correlation.csv', 'coaging_edges.csv', 'organ_gam_residuals.csv']:
        chk[f'stage05_38fff_identical_{f}'] = sha(S05 / f) == sha(S05_ALT / f)
    chk['petct_complete'] = (CT / 'analysis_manifest.json').exists()
    assert all(chk.values()), chk
    chk['stage05_figure_pdfs_rerendered_after_hashing (not used)'] = changed_pdfs
    # --- cohorts, key mapping
    rows = []
    for co in COHORTS:
        d, A0, ref = load_cohort(co)
        with np.load(cache_path(co, d.PID.iloc[0])) as z:
            files = z.files
        sx, sw = KEYS[co]
        assert all(n + sx in files and n + sw in files for n in NAMES), (co, files[:6])
        d.to_csv(out / f'cohort_{co}.csv', index=False)
        rows.append(dict(cohort=co, n=len(d), n_reference=int(ref.sum()), n_nonreference=int((~ref).sum()),
                         key_value=sx, key_weight=sw, keys_example=';'.join(files[:4]),
                         SUL_available=int(d.SUL_available.fillna(False).astype(bool).sum()),
                         missing_age=int(d.age.isna().sum()), missing_BMI=int(d.BMI.isna().sum()), sex=d.gender.value_counts().to_dict()))
    pd.DataFrame(rows).to_csv(out / 'cohort_summary.csv', index=False)
    # --- linear scaling verification on a few subjects
    lin = []
    rng = np.random.default_rng(20260917)
    for co in COHORTS:
        d, _, ref = load_cohort(co)
        sx, sw = KEYS[co]
        pick = d.PID.iloc[rng.choice(len(d), 3, replace=False)].tolist()
        dist = []
        for pid in pick:
            with np.load(cache_path(co, pid)) as z:
                dist.append({n: (z[n + sx].astype(float), z[n + sw].astype(float)) for n in NAMES})
        for c_ in [0.5, 1.7]:
            for k, (a, b) in enumerate([(0, 1), (1, 2)]):
                for n in ['liver', 'kidney', 'skeletal_muscle']:
                    X, Y = dist[a][n], dist[b][n]
                    e0 = frozen.ed_sorted(frozen.distribution(*X), frozen.distribution(*Y))
                    e1 = frozen.ed_sorted(frozen.distribution(X[0] * c_, X[1]), frozen.distribution(Y[0] * c_, Y[1]))
                    e2 = ov.energy(ov.distribution(X[0] * c_, X[1]), ov.distribution(Y[0] * c_, Y[1]))
                    lin.append(dict(cohort=co, organ=n, pair=k, c=c_, ED=e0, ED_scaled=e1, ED_scaled_ov=e2,
                                    rel_err=abs(e1 - c_ * e0) / e0, rel_err_ov=abs(e2 - c_ * e0) / e0))
            # mean_reference_energy homogeneity with three-subject reference
            for n in ['liver', 'brain']:
                base = ov.mean_reference_energy([ov.distribution(*dd[n]) for dd in dist], np.arange(3))
                sc = ov.mean_reference_energy([ov.distribution(dd[n][0] * c_, dd[n][1]) for dd in dist], np.arange(3))
                lin.append(dict(cohort=co, organ=n, pair='mean_reference_energy', c=c_, ED=float(base.mean()),
                                ED_scaled=float(sc.mean()), rel_err=float(np.max(np.abs(sc - c_ * base) / base))))
    lin = pd.DataFrame(lin)
    lin.to_csv(out / 'linear_scaling_check.csv', index=False)
    chk['linear_scaling_max_rel_err'] = float(lin.rel_err.max())
    assert lin.rel_err.max() < 1e-9, lin.rel_err.max()
    files = {'stage04_organ_deviation.npz': S04 / 'organ_deviation.npz', 'stage04_analysis_subjects.csv': S04 / 'analysis_subjects.csv',
             'stage04_organ_vulnerability.csv': S04 / 'organ_vulnerability.csv', 'stage04_gam_predictions': S04 / 'organ_gam_predictions.csv',
             'stage05_residual_correlation.csv': S05 / 'residual_correlation.csv', 'stage05_coaging_edges.csv': S05 / 'coaging_edges.csv',
             'stage05_residuals': S05 / 'organ_gam_residuals.csv', 'stage05_trajectory_summary': S05 / 'trajectory_vs_residual_summary.csv',
             'petct_organ_deviation.npz': CT / '02_network_scores' / 'organ_deviation.npz', 'petct_analysis_subjects': CT / '00_QC' / 'analysis_subjects.csv',
             'petct_coaging_edges': CT / '05_coaging' / 'validation_coaging_edges.csv', 'petct_residuals': CT / '05_coaging' / 'GAM_nonreference' / 'organ_gam_residuals.csv',
             'petct_concordance': CT / '05_coaging' / 'coaging_matrix_concordance.csv', 'petct_full_gam_predictions': CT / '01_replication' / 'organ_GAM' / 'organ_gam_predictions.csv',
             'petct_organ_vulnerability': CT / 'tables' / '20_organ_vulnerability_replication.csv',
             'R5_subjects_PETMRI': R5_RUN / '01_inputs' / 'subjects_PETMRI.csv', 'R5_subjects_PETCT': R5_RUN / '01_inputs' / 'subjects_PETCT.csv',
             'organ_vulnerability.py': DISC / 'organ_vulnerability.py', 'coaging.py': DISC / 'coaging.py',
             'organ_aging_common.py': DISC / 'organ_aging_common.py', 'organ_aging_gam.R': DISC / 'organ_aging_gam.R',
             'spatial_k4000.py': DISC / 'spatial_k4000.py', 'petct_statistics.py': ROOT / 'petct_statistics.py'}
    js(dict(config=CONFIG, config_hash=config_hash(), checks=chk, input_sha256={k: sha(v) for k, v in files.items()},
            input_paths={k: str(v) for k, v in files.items()}), out / 'locked_config.json')
    print(json.dumps(chk, indent=1))


if __name__ == '__main__':
    main()
