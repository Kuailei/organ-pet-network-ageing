"""Source-data workbook, legend draft, numerical checks (section 5), comparison image, privacy scan."""
import sys
import json
import subprocess
import zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from f3common import *  # noqa

CHK = OUT / 'checks'


def workbook():
    sheets = {
        'a': [('fig3a_panel', src('fig3a_panel.csv')), ('fig3a_distributions', src('fig3a_distributions.csv'))],
        'b': [('fig3c_fat_index_contrasts', src('fig3c_fat_index_contrasts.csv'))],
        'c': [('fig3d_fatlike_test', src('fig3d_fatlike_test.csv')), ('fat_fraction_contrasts', src('fig3e_fat_fraction_contrasts.csv')),
              ('fat_fraction_curves', src('fig3e_fat_fraction_curves.csv'))],
        'd': [('dumbbell_PETMRI_key6', src('fig3f_mediation.csv').query('cohort == "PETMRI" and edge_id in @KEY6')),
              ('PETCT_key6_not_shown', src('fig3f_mediation.csv').query('cohort == "PETCT" and edge_id in @KEY6'))],
        'e': [('fig3b_lasso_noEX_gains', src('fig3b_lasso_noEX_gains.csv')), ('fig3b_lasso_noEX_metrics', src('fig3b_lasso_noEX_metrics.csv')),
              ('fig3b_lasso_noEX_fold_mae', src('fig3b_lasso_noEX_fold_mae.csv')), ('fig3b_lasso_noEX_lasso_params', src('fig3b_lasso_noEX_lasso_params.csv'))],
    }
    with pd.ExcelWriter(OUT / 'Figure3_source_data.xlsx') as xw:
        for sh, tabs in sheets.items():
            r0 = 0
            for name, t in tabs:
                pd.DataFrame([[name]]).to_excel(xw, sheet_name=sh, startrow=r0, index=False, header=False)
                t.to_excel(xw, sheet_name=sh, startrow=r0 + 1, index=False)
                r0 += len(t) + 4


def legend():
    pn = src('fig3a_panel.csv').set_index('subject'); bm = src('fig3b_lasso_noEX_metrics.csv').set_index('feature_set')
    mae_c0, mae_p2, mae_p3 = (bm.at[k, 'mae'] for k in ['C0', 'P2', 'P3'])
    ff = src('fig3e_fat_fraction_contrasts.csv').set_index(['cohort', 'organ']); ft = src('fig3d_fatlike_test.csv').set_index('cohort')
    dct = {o: (ff.loc[('PETCT', o), 'contrast'], ff.loc[('PETCT', o), 'q']) for o in ['pancreas', 'adrenal_glands', 'vertebrae', 'spleen']}
    dm3 = tuple(ft.loc['PETMRI', ['top3_minus_spleen', 'ci_low', 'ci_high']]); dct3 = tuple(ft.loc['PETCT', ['top3_minus_spleen', 'ci_low', 'ci_high']])
    sg = lambda v: ('−' if v < 0 else '+') + f'{abs(v):.1f}'
    md = src('fig3f_mediation.csv').query('cohort == "PETMRI"').set_index('edge_id')
    prop_txt = '; '.join(f"{edge_label(e).lower()} {100 * md.loc[e, 'proportion']:.0f}% ({100 * md.loc[e, 'prop_ci_low']:.0f} to {100 * md.loc[e, 'prop_ci_high']:.0f}%)" for e in KEY6)
    txt = f"""# Figure 3 legend (draft, neutral wording)

**Figure 3 | Organ fat and the age-related convergence of the pancreas–skeletal muscle edge.**

**a**, Pancreas–skeletal muscle edge in one younger ({pn.loc['young_1', 'age_display'].replace(' y', ' years')}) and one older ({pn.loc['old_1', 'age_display'].replace(' y', ' years')}) participant
from the PET/MRI discovery sample. Example participants were selected by a pre-specified rule (same sex; in each age window, the participant whose
W for this edge was closest to the window median; the older participant additionally required a pancreatic Dixon fat fraction at or above the
older-window median) and are shown for illustration only. Left, axial PET/MR fusion (Dixon in-phase MR; PET SUV 0–5, hot colour map with
opacity increasing with SUV; 1 mm display grid) at the level of the largest single-piece pancreas cross-section, with the pancreas (ochre) and
skeletal-muscle (slate blue; arms not outlined) masks used in the age analysis. Right,
the two organs' SUV distributions (weighted kernel density of the K = 4,000 representative points) with the energy distance (ED) and the edge
weight W = exp(−ED).

**b**, Age contrasts (68 vs 41 years, the 90th and 10th percentiles of PET/MRI age, used in both cohorts; in SD of each measure) of organ fat indices: Dixon signal fat fraction in PET/MRI (filled; n = 850) and
CT fat index (−HU) in PET/CT (open; n = 220). GAM with sex and BMI (PET/CT also scanner); 95% CI; faded, q ≥ 0.05 (BH across organs within
cohort, R8). Dixon fat fraction is a magnitude-based signal fat fraction, not PDFF; vertebral −HU reflects marrow fat and bone loss.

**c**, PET fat-like tissue fraction (proportion of the organ's uptake distribution below the person's own subcutaneous-fat P90) versus age in
PET/MRI (solid, n = 863) and PET/CT (dashed, n = 220); lines, GAM fits with 95% CI. Numbers: PET/MRI contrast 68 vs 41 years in percentage
points with one-sided P (BH q over the three top-row organs). PET/MRI top three minus spleen
{100 * dm3[0]:.1f} pp (95% CI {100 * dm3[1]:.1f} to {100 * dm3[2]:.1f}; subject bootstrap, 1,000 replicates). PET/CT: pancreas {sg(100 * dct['pancreas'][0])} pp (q = {dct['pancreas'][1]:.3f}), adrenal glands
{sg(100 * dct['adrenal_glands'][0])} pp (q = {dct['adrenal_glands'][1]:.2f}), vertebrae {sg(100 * dct['vertebrae'][0])} pp (q {'< 0.001' if dct['vertebrae'][1] < 0.001 else '= %.3f' % dct['vertebrae'][1]}),
spleen {sg(100 * dct['spleen'][0])} pp; top three minus spleen {100 * dct3[0]:.1f} pp (95% CI {100 * dct3[1]:.1f} to {100 * dct3[2]:.1f}).
Skeletal muscle uptake lies close to the threshold (median organ mean SUV 1.2 times the threshold, against 2.3 to 3.8 for the other
organs), so its fat-like fraction mainly tracks muscle uptake relative to subcutaneous fat rather than muscle fat (Spearman ρ with muscle
Dixon fat fraction −0.22, n = 850); the age change in muscle is examined at the voxel level in Fig. 4.

**d**, Age effect (68 vs 41 years, in SD of the edge in the PET/MRI sample) of four convergent and two divergent edges in PET/MRI
(n = 850 with Dixon fat fraction in both organs) before (filled; W ~ s(age) + sex + BMI) and after (open) adding smooth terms of the two
organs' Dixon fat fractions (k = 4). Proportion explained, (total − adjusted)/total, with 2,000 stratified subject-bootstrap 95% CIs:
{prop_txt}. Cross-sectional statistical decomposition, not causal mediation. PET/CT results are in the source data.

**e**, Individual prediction of age in PET/MRI after removing the 16 scans flagged by the objective screening (EX; n = 847):
reduction in mean absolute error (MAE) for organ SUVmean plus the ED network, organ SUVmean plus the SUVmean-difference network and the ED
network alone, each relative to organ SUVmean (top), and for the ED network relative to the SUVmean-difference network, the organ-averaged ED
(each organ's mean W to the other 14 organs), and the kurtosis- and skewness-difference networks (same 105 organ pairs; bottom); > 0 indicates a
smaller error of the first set. Lasso regression (features and sex standardised on the training data; penalty from 50 values between 10^-4 and 10
chosen by inner 5-fold cross-validation on the MAE), nested cross-validation with 10 outer folds × 5 repeats stratified by age decile and sex;
identical splits for all feature sets. Large point and bar, mean paired difference over the 50 folds with 95% CI from the Nadeau–Bengio
corrected repeated cross-validation t test; small points, individual folds; numbers, folds in which the first set had the smaller error and the
nominal P (no multiplicity correction). MAE: covariates only {mae_c0:.2f}, organ SUVmean {mae_p2:.2f}, organ SUVmean plus ED network {mae_p3:.2f} years.

Analysis runs: R8 cfedae007c14 (b, d), R7 937f8570af28 (c), R9 {R9.name} (e).
"""
    (OUT / 'Figure3_legend_draft_en.md').write_text(txt)


def compare_png():
    import matplotlib.image as mpimg
    subprocess.run(['pdftoppm', '-r', '300', '-png', '-singlefile', str(PA / 'Figure3a_axial.pdf'), str(CHK / '_pa_axial')], check=True)
    subprocess.run(['pdftoppm', '-r', '300', '-png', '-singlefile', '-x', '0', '-y', '0', '-W', str(int(108 / 25.4 * 300)),
                    '-H', str(int(87 / 25.4 * 300)), str(OUT / 'Figure3.pdf'), str(CHK / '_f3a')], check=True)
    a, b = mpimg.imread(CHK / '_pa_axial.png'), mpimg.imread(CHK / '_f3a.png')
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    ax[0].imshow(a); ax[0].set_title('panel_a/Figure3a_axial.pdf (PET/MR fusion, exact ages)', fontsize=9)
    ax[1].imshow(b); ax[1].set_title('Figure3.pdf panel a (same fusion, slice, window, contours, distributions; exact ages)', fontsize=9)
    for x in ax:
        x.axis('off')
    fig.tight_layout(); fig.savefig(CHK / 'fig3a_compare.png', dpi=110); plt.close(fig)
    for f in ['_pa_axial.png', '_f3a.png']:
        (CHK / f).unlink()


def numeric_checks():
    V = json.loads((CHK / 'figure3_values_used.json').read_text())
    rows = []

    def add(panel, item, got, exp, tol):
        ok = all(abs(float(g) - float(e)) <= tol for g, e in zip(np.atleast_1d(got), np.atleast_1d(exp)))
        rows.append((panel, item, ' / '.join(f'{float(g):.4g}' for g in np.atleast_1d(got)), ' / '.join(f'{e}' for e in np.atleast_1d(exp)), ok))
    pn = src('fig3a_panel.csv').set_index('subject'); sel = pd.read_csv(PA / 'fig3a_selection.csv').set_index('code')
    add('a', 'ED young_1 / old_1', [pn.loc['young_1', 'ED'], pn.loc['old_1', 'ED']], [round(sel.loc['young_1', 'ED'], 3), round(sel.loc['old_1', 'ED'], 3)], 5e-4)
    add('a', 'W young_1 / old_1 (= exp(-ED))', [pn.loc['young_1', 'W'], pn.loc['old_1', 'W']],
        [round(np.exp(-pn.loc['young_1', 'ED']), 3), round(np.exp(-pn.loc['old_1', 'ED']), 3)], 5e-4)
    rep = (PA / 'fig3a_report.md').read_text()
    add('a', 'W in panel_a report (0.510 / 0.703)', [pn.loc['young_1', 'W'], pn.loc['old_1', 'W']],
        [0.510 if '0.510（0.673）' in rep else np.nan, 0.703 if '0.703（0.352）' in rep else np.nan], 5e-4)
    c = V['b']
    add('b', 'PET/MRI std: muscle / vertebrae / heart / pancreas / liver',
        [c['mri'][o] for o in ['skeletal_muscle', 'vertebrae', 'heart', 'pancreas', 'liver']], [1.071, 1.044, 0.898, 0.707, -0.009], 5e-4)
    add('b', 'PET/CT std: vertebrae / muscle / pancreas / liver', [c['ct'][o] for o in ['vertebrae', 'skeletal_muscle', 'pancreas', 'liver']],
        [1.125, 1.096, 0.892, -0.119], 5e-4)
    d = V['c']['PETCT']
    add('c', 'PET/CT raw contrast pancreas / adrenal / vertebrae / spleen', [d['pancreas'][0], d['adrenal_glands'][0], d['vertebrae'][0], d['spleen'][0]],
        [0.0324, 0.0200, 0.0219, 0.0007], 5e-5)
    add('c', 'PET/CT q pancreas / adrenal / vertebrae', [d['pancreas'][1], d['adrenal_glands'][1], d['vertebrae'][1]], [0.0013, 0.0704, 0.0002], 5e-5)
    add('c', 'PET/CT top three - spleen [CI]', V['c']['top3'], [0.0241, 0.0031, 0.0376], 5e-5)
    dm = V['c']['PETMRI']
    add('c', 'PET/MRI raw contrast pancreas / adrenal / vertebrae / spleen (numbers in panel)',
        [dm['pancreas'][0], dm['adrenal_glands'][0], dm['vertebrae'][0], dm['spleen'][0]], [0.0129, 0.0109, 0.0260, 0.0029], 5e-5)
    add('c', 'PET/MRI q pancreas / adrenal / vertebrae', [dm['pancreas'][1], dm['adrenal_glands'][1], dm['vertebrae'][1]], [6.2e-6, 0.00026, 6.2e-6], 5e-6)
    add('c', 'PET/MRI one-sided p muscle / liver / spleen', [dm['skeletal_muscle'][2], dm['liver'][2], dm['spleen'][2]], [0.0518, 0.3969, 0.0688], 5e-5)
    add('c', 'PET/MRI top three - spleen [CI]', V['c']['top3_mri'], [0.0137, 0.0062, 0.0193], 5e-5)
    d = V['d']
    add('d', 'PET/MRI total age effect (6 edges, R8)', [d[k]['total'] for k in KEY6], [0.728, 0.610, 0.494, 0.339, -0.734, -0.688], 5e-4)
    add('d', 'PET/MRI fat-adjusted age effect (6 edges, R8)', [d[k]['adj'] for k in KEY6], [0.239, 0.206, 0.121, 0.094, -0.461, -0.342], 5e-4)
    add('d', 'PET/MRI proportions (legend)', [d[k]['proportion'] for k in KEY6], [0.671, 0.663, 0.755, 0.722, 0.371, 0.503], 5e-4)
    add('d', 'n PET/MRI', [d[k]['n'] for k in KEY6], [850] * 6, 0)
    b = V['e']; L17 = R9 / '17_lasso_noEX'
    G17 = pd.read_csv(L17 / 'noEX_gains.csv').set_index(['set_x', 'set_ref']); M17 = pd.read_csv(L17 / 'noEX_metrics.csv').set_index('feature_set')
    for k, (x, r) in [('P3_vs_P2', ('P3', 'P2')), ('P21_vs_P2', ('P21', 'P2')), ('P0_vs_P2', ('P0', 'P2')), ('P0_vs_P1', ('P0', 'P1')),
                      ('P0_vs_P0s', ('P0', 'P0s')), ('P0_vs_dKU', ('P0', 'dKU')), ('P0_vs_dSK', ('P0', 'dSK'))]:
        q = G17.loc[(x, r)]
        add('e', f'{k}: gain, CI, P, folds (figure vs R9 17_lasso_noEX)', [b[k]['gain'], b[k]['ci_low'], b[k]['ci_high'], b[k]['p'], b[k]['n_better']],
            [round(q.gain, 4), round(q.gain_ci_low, 4), round(q.gain_ci_high, 4), round(q.p, 4), int(q.n_better_folds)], 5e-5)
    add('e', 'MAE C0 / P2 / P3 (figure note vs R9 metrics)', [b['mae'][k] for k in ['C0', 'P2', 'P3']], [round(M17.at[k, 'mae'], 4) for k in ['C0', 'P2', 'P3']], 5e-5)
    cfg = json.loads((L17 / 'summary_config.json').read_text()); f17 = pd.read_csv(L17 / 'noEX_fold_mae.csv')
    add('e', 'n = 847 (EX removed); folds 10 x 5', [cfg['n_sample'], f17.groupby('feature_set').size().unique()[0]], [847, 50], 0)
    m = src('ed_metric_criteria.csv').set_index('metric_code')
    add('ED-M a', 'M0 rho / M3 rho / M3-M0 [CI]', [m.loc['M0', 'rho'], m.loc['M3', 'rho'], m.loc['M3', 'rho_diff_vs_M0'], m.loc['M3', 'rho_diff_ci_low'],
                                                    m.loc['M3', 'rho_diff_ci_high']], [0.586, 0.693, 0.106, -0.003, 0.271], 5e-4)
    add('ED-M a', 'M4, M6 rho diff vs M0 [CI]', [m.loc['M4', 'rho_diff_vs_M0'], m.loc['M4', 'rho_diff_ci_low'], m.loc['M4', 'rho_diff_ci_high'],
                                                 m.loc['M6', 'rho_diff_vs_M0'], m.loc['M6', 'rho_diff_ci_low'], m.loc['M6', 'rho_diff_ci_high']],
        [0.174, 0.071, 0.311, 0.137, 0.005, 0.292], 5e-4)
    add('ED-M a', 'M0 ICC median; M10 ICC diff [CI]', [m.loc['M0', 'icc_median'], m.loc['M10', 'icc_diff_vs_M0'], m.loc['M10', 'icc_diff_ci_low'],
                                                      m.loc['M10', 'icc_diff_ci_high']], [0.461, -0.308, -0.387, -0.025], 5e-4)
    add('ED-M a', 'C4 cosine MRI/CT M3, M5, M9', [m.loc[k, c_] for k in ['M3', 'M5', 'M9'] for c_ in ['C4_cos_MRI', 'C4_cos_CT']],
        [0.77, 0.82, 0.41, 0.40, 0.38, 0.38], 5e-3)
    su = src('fig3c_summary.csv').set_index('cohort')
    add('ED-M b', 'PET/MRI Spearman(M0, M5); shape share [CI]', [su.loc['PETMRI', 'spearman_full_vs_shape'], su.loc['PETMRI', 'shape_share_median'],
                                                                 su.loc['PETMRI', 'shape_share_ci_low'], su.loc['PETMRI', 'shape_share_ci_high']],
        [0.451, 0.057, 0.033, 0.102], 5e-4)
    add('ED-M b', 'PET/CT Spearman; shape share [CI]', [su.loc['PETCT', 'spearman_full_vs_shape'], su.loc['PETCT', 'shape_share_median'],
                                                        su.loc['PETCT', 'shape_share_ci_low'], su.loc['PETCT', 'shape_share_ci_high']],
        [0.329, 0.046, -0.001, 0.109], 5e-4)
    med = src('fig3f_mediation.csv'); fm = pd.read_csv(SRC / 'R9_B_fold_mae.csv')
    add('samples', 'PET/MRI E7 / R8 mediation PET/MRI / PET/CT',
        [fm.n_train.iloc[0] + fm.n_test.iloc[0], med[med.cohort == 'PETMRI'].n.iloc[0], med[med.cohort == 'PETCT'].n.iloc[0]], [863, 850, 220], 0)
    return rows, V


def privacy_scan():
    pids = pd.read_csv(AGE / 'age_pet_connectomes' / 'organ_vulnerability_results' / 'organ_vulnerability_6d4b0dce22d3' / 'analysis_subjects.csv',
                       dtype={'PID': str}).PID.tolist()
    ct = pd.read_csv(R8 / '03_qc' / 'ct_qc.csv', dtype={'PID': str}).PID.tolist()
    import re
    toks = {t for t in set(pids) | {p.rsplit('_', 2)[0] for p in pids if p.count('_') >= 2} if len(t) >= 6}
    num_re = re.compile(r'(?<![\d.])(' + '|'.join(sorted(map(re.escape, ct))) + r')(?![\d])')   # numeric IDs only as whole tokens
    hits, n = [], 0
    for f in OUT.rglob('*'):
        if not f.is_file() or 'private' in f.parts or 'panel_a' in f.parts:
            continue
        if f.suffix == '.pdf':
            text = subprocess.run(['pdftotext', str(f), '-'], capture_output=True, text=True).stdout
        elif f.suffix == '.xlsx':
            with zipfile.ZipFile(f) as z:
                text = ' '.join(z.read(n_).decode('utf8', 'ignore') for n_ in z.namelist())
        elif f.suffix == '.npz':
            text = ' '.join(np.load(f).files)
        elif f.suffix in ('.csv', '.md', '.py', '.json', '.txt'):
            text = f.read_text(errors='ignore')
        else:
            continue
        n += 1
        if any(t in text for t in toks) or num_re.search(text):
            hits.append(str(f.relative_to(OUT)))
    return n, hits


def main():
    workbook(); legend(); compare_png()
    rows, V = numeric_checks()
    n, hits = privacy_scan()
    ok = all(r[4] for r in rows)
    L = ['# Figure 3 checks', '', f'Output: `{OUT}`  |  R9 run: `{R9.name}`  |  R7 `937f8570af28`  |  R8 `cfedae007c14` (full run; pilot not used)', '',
         f'**Numerical checks: {"ALL PASS" if ok else "FAILURES PRESENT"}** ({sum(r[4] for r in rows)}/{len(rows)})', '',
         '| panel | item | value used in figure | expected | pass |', '|---|---|---|---|---|'] + \
        [f'| {p} | {i} | {g} | {e} | {"✅" if k else "❌"} |' for p, i, g, e, k in rows] + [
        '', '## Sources of values that were not directly in a result table', '',
        '- **Setting B q (panel b)**: taken from R9 (`fig3c_gain.csv`, setting B; BH over H1–H5 within target, computed by R9). No q was computed by the plotting scripts.',
        '- **P1 vs P2 (panel b)**: not pre-specified. R9 saved the 50 fold MAEs (`03_cv_mri/B_fold_mae.csv`); the paired difference and 95% CI were computed '
        'with R9\'s own `nb_ttest` (Nadeau–Bengio). Marked descriptive, no q, no star.',
        '- **Standardised CIs (panel c)**: raw CI / the SD used by R8 for `contrast_std` (checked: contrast / SD = contrast_std, max diff < 1e-9).',
        '- **No numbers were left blank.**', '',
        '## Decisions and deviations (please review)', '',
        f'- **Panel a**: direction caption **removed** at the user\'s request (data still convergent: W(old_1) = {V["a"]["W_old"]:.3f} > '
        f'W(young_1) = {V["a"]["W_young"]:.3f}). Row labels show **exact ages (38 y, 75 y)** at the user\'s request, as in `Figure3a_axial.pdf`; '
        'this deviates from the prompt §0.5 rule (age bands only); no other identifier is shown.',
        '- **Panel a rendering vs `Figure3a_axial.pdf`**: same participants, same axial slice, same SUV window (0–5), same contours and distributions '
        '(all read from `fig3a_slices.npz` / `fig3a_distributions.csv`); PET/MR fusion (Dixon in-phase MR, PET hot colour map, opacity rising with '
        'SUV, SUV colour bar); title line and 5 cm scale bar kept. Side-by-side: `checks/fig3a_compare.png`.',
        '- **Slice note (`fig3a_panel.csv`)**: the axial slice is the largest single-piece pancreas cross-section (panel_a report §5b): through the '
        'centroid for young_1, about 5 mm cranial to the centroid for old_1. The prompt asked for "through pancreas centroid" only; that would be '
        'inaccurate for old_1, so the true description is written.',
        '- **Panel b replaced (user decision)**: the user\'s layout (`R9_prediction/make_figure3b_v2.py`, lasso EX-removed version) with **real** '
        'fold dots. Data: R9 post hoc stage 17 (`runs/<R9>/17_lasso_noEX`): lasso, inner 5-fold CV, setting B, EX-removed PET/MRI sample (n = 847), '
        'nominal P (no multiplicity correction). This is **not** the pre-specified R9 analysis (ridge, all 863, BH over H1–H5; setting A primary); '
        'the legend draft states that it is post hoc. Old ridge panel-b sources (`fig3b_gain_mri.csv` etc.) are kept in `source/` but not drawn.',
        '- **Removed footnotes (user request)**: panel b method lines (old panel), panel d fat-like definition and top-three − spleen line, panel e '
        'symbol key, CI note and the 105-edge median summary. The corresponding information remains in the legend draft. Figure height 176 → 165 mm.',
        '- **Second layout revision (user request)**: panel b method footnote and the panel c note "Faded: q ≥ 0.05" removed; the filled/open '
        'symbol key (dark ink) moved to the top legend line of panel c and added to panel e, on the same line as the panel d key; panel b axes '
        'span the panel a histogram axes (14–77 mm); panels c, d, e share plot top/bottom (97–148 mm). Figure height 165 → 158 mm.',
        '- **ED-M b**: x = M0 standardised age effect (SD of W), y = M5 standardised age effect (own SD); the shape share is contrast(M5)/contrast(M1) '
        'on the distance scale (both numerator and denominator on the same ED scale; not the plotted M0 scale).',
        '- **Extended Data d (band thresholds)**: CIs exist only for the main version (R7 bootstrapped only the main definition).',
        '- **C6 (BMI direction)** not shown (reserved for Figure 5).', '',
        '## Manual checks', '',
        '- Text overlap / out of bounds: checked visually at 200 dpi for Figure 3 and the three Extended Data figures; collisions found in drafts were fixed.',
        f'- Panel a aspect ratio: images drawn with `extent` in mm from the npz pixel spacing (1 mm), same mm-per-mm scale for both participants '
        f'({V["a"]["scale"]:.4f} figure-mm per image-mm); no stretching.',
        '- 5 pt text at 50%: PNG at 450 dpi; 5 pt remains legible at 225 dpi equivalent (checked on the 200 dpi preview).',
        '- Filled = PET/MRI, open = PET/CT in c, e and Extended Data (ED-M a C4, ED-F c/d; ED-P c uses open points for PET/CT settings A and C).',
        f'- **Privacy**: {n} text files / PDF text layers / workbook / npz keys under `{OUT.name}/` (excluding `panel_a/`) scanned against all PET/MRI '
        f'PIDs and name stems (substring match) and PET/CT IDs (whole-token match; 8-digit runs inside decimals are not IDs) held in memory only: ' + ('no hits.' if not hits else f'HITS in {hits}')]
    (OUT / 'figure3_checks.md').write_text('\n'.join(L) + '\n')
    print('checks', 'ALL PASS' if ok else 'FAIL', sum(r[4] for r in rows), '/', len(rows), '| privacy hits', hits)
    for r in rows:
        if not r[4]:
            print('FAIL', r)


if __name__ == '__main__':
    main()
