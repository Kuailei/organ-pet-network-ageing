"""Step 1: copy the input result files to OUT/source/ and EXTRACT (no re-analysis) the tables used by Figure 3 and Extended Data.
Allowed deterministic transforms only: unit conversion, standardisation of CIs with the same SD, sorting/merging, BH on existing p values
(not needed: R9 setting B q exists), Nadeau-Bengio paired difference from R9's own saved fold MAEs with R9's own function (P1 vs P2)."""
import sys
import json
import shutil
import hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from f3common import *  # noqa

sys.path.insert(1, str(AGE / 'R9_prediction' / 'code'))
from r9_common import nb_ttest   # noqa: E402  R9's own Nadeau-Bengio corrected repeated-CV t test


def copy_inputs():
    SRC.mkdir(exist_ok=True)
    m = []
    plan = [(PA / f, f) for f in ['fig3a_slices.npz', 'fig3a_distributions.csv', 'fig3a_selection.csv']]
    plan += [(R9 / '08_source_data' / 'fig3' / f'fig3c_{k}.csv', f'fig3b_{k}.csv') for k in ['mae', 'gain', 'sensitivity']]
    L17 = R9 / '17_lasso_noEX'                                     # Figure 3 b (user decision): lasso, EX-removed PET/MRI sample, setting B
    plan += [(L17 / f'noEX_{k}.csv', f'fig3b_lasso_noEX_{k}.csv') for k in ['gains', 'metrics', 'fold_mae', 'lasso_params']]
    plan += [(R9 / '03_cv_mri' / 'B_fold_mae.csv', 'R9_B_fold_mae.csv'), (R9 / '03_cv_mri' / 'B_mae.csv', 'R9_B_mae.csv'),
             (R9 / '08_source_data' / 'supp_descriptive_gains.csv', 'R9_descriptive_gains.csv')]
    plan += [(R8 / '07_source_data' / 'fig3' / f, f) for f in ['supp_fat_index_contrasts.csv', 'supp_fat_index_curves.csv',
                                                              'fig3f_mediation.csv', 'fig3f_summary.csv']]
    plan += [(R7 / '14_source_data' / 'fig3' / f, f) for f in ['fig3e_fat_fraction_curves.csv', 'fig3e_fat_fraction_contrasts.csv',
                                                              'fig3b_metric_benchmark.csv', 'fig3c_location_shape.csv', 'fig3c_summary.csv',
                                                              'fig3d_band_decomposition.csv', 'fig3d_summary.csv', 'fig3e_internal_mediation.csv']]
    for a, b in plan:
        shutil.copy(a, SRC / b)
        m.append((b, str(a.relative_to(AGE))))
    return m


def main():
    copied = copy_inputs()
    sel = pd.read_csv(PA / 'fig3a_selection.csv')
    # ---- 2.1 panel a
    rep = (PA / 'fig3a_report.md').read_text()
    assert '老年者：选中层在质心层上方约 5 mm' in rep and '年轻者：选中层即质心层' in rep
    note = {'young_1': 'through pancreas centroid (largest single-piece pancreas cross-section)',
            'old_1': 'largest single-piece pancreas cross-section, about 5 mm cranial to the pancreas centroid'}
    a = sel[sel.primary].set_index('code').loc[['young_1', 'old_1']].reset_index()
    # exact ages shown in panel a at the user's request (as in panel_a Figure3a_axial; stated in panel_a fig3a_report.md)
    assert '实际年龄**（38 岁、75 岁）' in rep
    age_disp = {'young_1': '38 y', 'old_1': '75 y'}
    pd.DataFrame(dict(subject=a.code, age_band=a.age_band, age_display=a.code.map(age_disp), sex=a.sex, ED=a.ED, W=a.W,
                      axial_slice_index_note=a.code.map(note))).to_csv(SRC / 'fig3a_panel.csv', index=False)
    # ---- 2.2 panel b (setting B)
    mae = pd.read_csv(SRC / 'fig3b_mae.csv'); gain = pd.read_csv(SRC / 'fig3b_gain.csv')
    bm = pd.read_csv(SRC / 'R9_B_mae.csv').set_index(['target', 'feature_set'])
    fold = pd.read_csv(SRC / 'R9_B_fold_mae.csv')
    rows, q_source = [], 'R9 fig3c_gain.csv (setting B q, BH over H1-H5 within target, computed by R9)'
    for tg in ['age', 'bmi']:
        mb = mae[(mae.setting == 'B') & (mae.target == tg)].set_index('feature_set')
        gb = gain[(gain.setting == 'B') & (gain.target == tg)].set_index('comparison')
        assert gb.q.notna().all()
        for sx, code, role in [('P0', 'H2', 'H2'), ('P1', None, 'descriptive'), ('P3', 'H1', 'H1 (primary)'), ('P4', 'H4', 'H4')]:
            r = dict(target=tg, set_x=sx, mae_x_mean=mb.loc[sx, 'mae'], mae_x_sd=bm.loc[(tg, sx), 'mae_sd'],
                     mae_P2_mean=mb.loc['P2', 'mae'], mae_P2_sd=bm.loc[(tg, 'P2'), 'mae_sd'], role=role)
            if code:
                g = gb.loc[code]; assert g.set_x == sx and g.set_ref == 'P2'
                r.update(gain=g.gain, gain_ci_low=g.gain_ci_low, gain_ci_high=g.gain_ci_high, p=g.p, q=g.q, source='R9 fig3c_gain.csv')
            else:
                f = fold[fold.target == tg]
                d = (f[f.feature_set == 'P2'].sort_values('split').mae.to_numpy() - f[f.feature_set == 'P1'].sort_values('split').mae.to_numpy())
                ntr, nte = f.n_train.mean(), f.n_test.mean()
                m_, lo, hi, p = nb_ttest(d, ntr, nte)
                r.update(gain=m_, gain_ci_low=lo, gain_ci_high=hi, p=p, q=np.nan,
                         source=f'R9 B_fold_mae.csv ({len(d)} folds) + R9 nb_ttest (not pre-specified; no q)')
            rows.append(r)
    pd.DataFrame(rows).to_csv(SRC / 'fig3b_gain_mri.csv', index=False)
    gain[(gain.setting == 'B') & gain.comparison.isin(['H3', 'H5'])].to_csv(SRC / 'fig3b_h3_h5_mri.csv', index=False)
    # ---- 2.3 panel c
    sc = pd.read_csv(SRC / 'supp_fat_index_contrasts.csv')
    fd = pd.read_csv(R8 / '04_fat_descriptives' / 'fat_index_contrasts.csv').set_index(['cohort', 'organ'])
    sc['sd'] = [fd.loc[(c, o), 'sd'] if (c, o) in fd.index else np.nan for c, o in zip(sc.cohort, sc.organ)]
    chk = (sc.contrast / sc.sd - sc.contrast_std).abs().max()
    assert chk < 1e-9, chk
    sc['std_ci_low'] = sc.ci_low / sc.sd; sc['std_ci_high'] = sc.ci_high / sc.sd
    sc['q_age'] = [fd.loc[(c, o), 'q_age'] if (c, o) in fd.index else np.nan for c, o in zip(sc.cohort, sc.organ)]
    sc['mediator'] = np.where(sc.cohort == 'PETMRI', 'dixon_ff', 'ct_fat_index')
    sc.to_csv(SRC / 'fig3c_fat_index_contrasts.csv', index=False)
    # ---- 2.4 panel d test table (R7 section 6.4)
    fc = pd.read_csv(SRC / 'fig3e_fat_fraction_contrasts.csv').set_index(['cohort', 'organ'])
    trows = []
    for co in ['PETMRI', 'PETCT']:
        js = json.loads((R7 / '11_fat_fraction' / f'top3_minus_spleen_{co}.json').read_text())
        r = dict(cohort=co, role=js['role'], top3_minus_spleen=js['top3_minus_spleen'], ci_low=js['ci'][0], ci_high=js['ci'][1], B=js['B'])
        for o in ['pancreas', 'adrenal_glands', 'vertebrae']:
            r[f'contrast_{o}'] = fc.loc[(co, o), 'contrast']; r[f'p_{o}'] = fc.loc[(co, o), 'p']; r[f'q_{o}'] = fc.loc[(co, o), 'q']
        for o in ['skeletal_muscle', 'liver', 'spleen']:
            r[f'contrast_{o}'] = fc.loc[(co, o), 'contrast']; r[f'p_{o}'] = fc.loc[(co, o), 'p']
        trows.append(r)
    pd.DataFrame(trows).to_csv(SRC / 'fig3d_fatlike_test.csv', index=False)
    # ---- 2.5 Extended Data tables
    mb7 = pd.read_csv(SRC / 'fig3b_metric_benchmark.csv')
    ms = pd.read_csv(R7 / '05_replication' / 'metric_summary.csv').set_index('metric')
    mb7['C4_cos_MRI'] = mb7.metric_code.map(ms.C4_cos_A_vs_M0_MRI); mb7['C4_cos_CT'] = mb7.metric_code.map(ms.C4_cos_A_vs_M0_CT)
    mb7[~mb7.metric_code.eq('M8s')].to_csv(SRC / 'ed_metric_criteria.csv', index=False)
    bs = pd.read_csv(R7 / '10_bands' / 'band_sensitivity_summary.csv')
    bl = pd.read_csv(R7 / '10_bands' / 'band_low_share_summary.csv').set_index('cohort')
    bs['ci_low'] = [bl.loc[c, 'ci_low'] if v == 'main' else np.nan for v, c in zip(bs.version, bs.cohort)]
    bs['ci_high'] = [bl.loc[c, 'ci_high'] if v == 'main' else np.nan for v, c in zip(bs.version, bs.cohort)]
    bs.to_csv(SRC / 'ed_band_thresholds.csv', index=False)
    fcor = pd.read_csv(R8 / '04_fat_descriptives' / 'fat_index_correlations.csv')
    fcor[['cohort', 'organ', 'spearman_R7_fatlike', 'spearman_BMI', 'median', 'n', 'n_R7']].to_csv(SRC / 'ed_ff_vs_fatlike.csv', index=False)
    dq = pd.read_csv(R8 / '03_qc' / 'dixon_qc.csv', dtype={'PID': str})
    dq.insert(0, 'subject_hash', dq.PID.map(lambda p: hashlib.sha256(p.encode()).hexdigest()[:12]))
    dq.drop(columns=['PID']).to_csv(SRC / 'ed_dixon_qc.csv', index=False)
    ds = pd.read_csv(R8 / '00_mapping' / 'dice_summary.csv')
    ds.rename(columns={'50%': 'dice_median', '25%': 'dice_q25', '75%': 'dice_q75', 'count': 'n'})[
        ['organ', 'n', 'dice_median', 'dice_q25', 'dice_q75']].to_csv(SRC / 'ed_mask_dice.csv', index=False)
    m105 = pd.read_csv(R8 / '05_mediation' / 'mediation_105_edges.csv')
    m105 = m105[m105.total_ci_excludes_0.astype(str) == 'True']
    m105.rename(columns={'edge': 'edge_id'})[['cohort', 'mediator', 'edge_id', 'group', 'proportion', 'prop_ci_low', 'prop_ci_high']].to_csv(
        SRC / 'ed_mediation_105.csv', index=False)
    allr = []
    for _, r in mae.iterrows():
        allr.append(dict(kind='mae', target=r.target, setting=r.setting, feature_set=r.feature_set, value=r.mae, ci_low=r.mae_ci_low,
                         ci_high=r.mae_ci_high, sd=bm.loc[(r.target, r.feature_set), 'mae_sd'] if r.setting == 'B' else np.nan))
    for _, r in gain.iterrows():
        allr.append(dict(kind='gain', target=r.target, setting=r.setting, comparison=r.comparison, set_x=r.set_x, set_ref=r.set_ref,
                         value=r.gain, ci_low=r.gain_ci_low, ci_high=r.gain_ci_high, p=r.p, q=r.q))
    for _, r in pd.read_csv(SRC / 'R9_descriptive_gains.csv').iterrows():
        allr.append(dict(kind='gain_descriptive', target=r.target, setting=r.setting, comparison=r.comparison, set_x=r.set_x, set_ref=r.set_ref,
                         value=r.gain, ci_low=r.gain_ci_low, ci_high=r.gain_ci_high, p=r.p))
    for _, r in pd.read_csv(SRC / 'fig3b_sensitivity.csv').iterrows():
        allr.append(dict(kind='sensitivity', target=r.target, setting='A', variant=r.variant, comparison=r.comparison, value=r.gain,
                         ci_low=r.gain_ci_low, ci_high=r.gain_ci_high))
    pd.DataFrame(allr).to_csv(SRC / 'ed_r9_all.csv', index=False)
    # ---- README
    lines = ['# Figure 3 source data', '', f'R9 run used: `{R9.name}`; R7 run `937f8570af28`; R8 run `cfedae007c14` (full run, not the pilot).', '',
             '## Copied input files', '', '| file here | original |', '|---|---|'] + [f'| {b} | {a} |' for b, a in copied] + [
             '', 'R9 `fig3c_*` files were renamed `fig3b_*` (Figure 3 panel b).', '',
             '## Extracted tables (no re-analysis)', '',
             '- `fig3a_panel.csv`: example subjects (code names, age band, displayed exact age, sex, ED, W); slice note from panel_a report section 5b.',
             '- `fig3b_lasso_noEX_*.csv`: **panel b** (user decision): R9 post hoc stage 17, lasso (inner 5-fold CV), setting B, EX-removed '
             'PET/MRI sample (n = 847); gains with Nadeau-Bengio CI and P (no multiplicity correction), metrics, fold MAEs, selected features.',
             '- `fig3b_gain_mri.csv` and other `fig3b_*` files below: locked ridge analysis (n = 863), kept for reference; no longer drawn.',
             f'- `fig3b_gain_mri.csv`: setting B, P0/P3/P4 vs P2 from R9 gains (H2/H1/H4; q from {q_source}); P1 vs P2 computed from R9 '
             'fold MAEs with R9 nb_ttest (descriptive, no q). MAE SD from R9 03_cv_mri/B_mae.csv.',
             '- `fig3b_h3_h5_mri.csv`: setting B H3 and H5.',
             '- `fig3c_fat_index_contrasts.csv`: R8 contrasts + std CI (raw CI / the same SD used for contrast_std) + q_age (R8 04_fat_descriptives).',
             '- `fig3d_fatlike_test.csv`: R7 section 6.4 (top-three minus spleen with bootstrap CI; one-sided p, BH q over the three top-row organs).',
             '- `ed_*.csv`: Extended Data tables (see figure3_checks.md). ed_dixon_qc uses subject_hash = sha256(PID)[:12] only.']
    (SRC / 'README.md').write_text('\n'.join(lines) + '\n')
    print('sources built:', len(list(SRC.iterdir())), 'files')


if __name__ == '__main__':
    main()
