"""Stage 07: reports (results zh/en, methods, figure legend, 验收报告) generated from the run outputs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from b_common import *  # noqa

R = RUN
rep = R / '09_report'


def f(x, d=2):
    try:
        return 'NA' if x is None or not np.isfinite(float(x)) else f'{float(x):.{d}f}'
    except (TypeError, ValueError):
        return str(x)


def md(df):
    cols = [str(c) for c in df.columns]
    out = '| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n'
    for r in df.itertuples(index=False):
        out += '| ' + ' | '.join(f(x, 4) if isinstance(x, (float, np.floating)) else str(x) for x in r) + ' |\n'
    return out


def fp(p):
    if p is None or not np.isfinite(p):
        return 'NA'
    return '< 0.001' if p < .001 else f'= {p:.3f}'


def load():
    D = {}
    D['repro'] = pd.read_csv(R / '01_reproduce' / 'baseline_reproduction.csv')
    D['integ'] = json.loads((R / '01_reproduce' / 'integrity_checks.json').read_text())
    D['qc'] = {co: json.loads((R / '02_tech_covariates' / f'qc_summary_{co}.json').read_text()) for co in COHORTS}
    D['tech'] = {co: pd.read_csv(R / '02_tech_covariates' / f'tech_covariates_{co}.csv', dtype={'PID': str}) for co in COHORTS}
    D['disc'] = {co: pd.read_csv(R / '00_QC' / f'glucose_field_discovery_{co}.csv') for co in COHORTS}
    al = R / '06_petct' / 'clinical_glucose_alignment_summary.json'
    D['align'] = json.loads(al.read_text()) if al.exists() else {}
    D['ext'] = {co: pd.read_csv(R / '03_extreme_scans' / f'extreme_scans_{co}.csv', dtype={'PID': str}) for co in COHORTS}
    D['extsum'] = json.loads((R / '03_extreme_scans' / 'extreme_summary.json').read_text())
    D['eig'] = pd.read_csv(R / '04_common_component' / 'eigenvalues.csv')
    D['ld'] = pd.read_csv(R / '04_common_component' / 'pc1_loadings.csv')
    D['cor'] = pd.read_csv(R / '04_common_component' / 'covariate_correlations.csv')
    D['reg'] = pd.read_csv(R / '04_common_component' / 'technical_regression.csv')
    D['met'] = pd.read_csv(R / '05_adjusted_coaging' / 'version_metrics.csv')
    D['cls'] = json.loads((R / '05_adjusted_coaging' / 'classification.json').read_text())
    D['cp'] = pd.read_csv(R / '06_petct' / 'crossplatform_concordance.csv')
    D['terms'] = pd.read_csv(R / '05_adjusted_coaging' / 'gam_terms_all_versions.csv')
    D['n'] = {co: pd.read_csv(R / '05_adjusted_coaging' / f'sample_sizes_{co}.csv') for co in COHORTS}
    return D


def pc1(D, co, ver='all'):
    e = D['eig']; e = e[(e.cohort == co) & (e.version == ver)]
    frac = float(e[e.component == '1'].var_fraction.iloc[0])
    ci = e[e.component == 'PC1_var_fraction_bootCI'].iloc[0]
    ld = D['ld'][(D['ld'].cohort == co) & (D['ld'].version == ver)]
    return frac, ci.ci_low, ci.ci_high, bool((ld.loading > 0).all() or (ld.loading < 0).all()), ld


def r2(D, co, model, ver='all', score='pc1_score'):
    g = D['reg'][(D['reg'].cohort == co) & (D['reg'].version == ver) & (D['reg'].score == score) & (D['reg'].model == model)]
    m = g[g.term == '(model)'].iloc[0]
    return m.R2, int(m.n), g[g.term != '(model)'][['term', 'partial_R2']]


def version_table(D, lang):
    met = D['met']
    h = ('| 队列 | 版本 | 相关 | n | 中位 r (95% CI) | IQR | 正相关边 | q<0.05 (正/负) | 相对保留 | 与 T0 结构 ρ (QAP P) | 肾–肝 r | 前三器官 | 跨平台 ρ (QAP P) |\n'
         if lang == 'zh' else
         '| Cohort | Version | Correlation | n | Median r (95% CI) | IQR | Positive edges | q<0.05 (pos/neg) | Retention vs T0 | Structure vs T0 ρ (QAP P) | Kidney–liver r | Top-3 organs | Cross-platform ρ (QAP P) |\n')
    h += '|' + '---|' * 13 + '\n'
    for r in met.itertuples():
        h += (f'| {r.cohort} | {r.version} | {r.method} | {r.n} | {f(r.median_r)} ({f(r.median_r_boot_low)}–{f(r.median_r_boot_high)}) | {f(r.q25)}–{f(r.q75)} | '
              f'{r.n_positive}/105 | {r.n_q05_positive}/{r.n_q05_negative} | {f(r.relative_median_vs_T0)} | {f(r.spearman_vs_T0)} (P {fp(r.qap_p_vs_T0)}) | '
              f'{f(r.kidney_liver_r)} | {r.top3} | {f(r.crossplatform_rho)} (P {fp(r.crossplatform_qap_p)}) |\n')
    return h


def cov_table(D, co, ver='all'):
    c = D['cor'][(D['cor'].cohort == co) & (D['cor'].version == ver) & (D['cor'].score == 'pc1_score')]
    s = '| covariate | ρ | 95% CI | P | q | n |\n|---|---|---|---|---|---|\n'
    for r in c.itertuples():
        s += f'| {r.covariate} | {f(r.rho)} | {f(r.ci_low)}–{f(r.ci_high)} | {fp(r.p)} | {fp(r.q)} | {r.n} |\n'
    return s


def results(D, lang):
    zh = lang == 'zh'
    L = []
    t = (lambda a, b: a if zh else b)
    L.append(t('# R3b 残差联动的共同成分溯源：结果', '# R3b Tracing the common component of residual co-ageing: results'))
    L.append(t(f'运行目录 `{R}`；配置哈希 `{config_hash()}`{"（试跑）" if PILOT else ""}。', f'Run directory `{R}`; config hash `{config_hash()}`{" (pilot)" if PILOT else ""}.'))
    # 1 covariates
    L.append(t('## 1. 技术协变量提取', '## 1. Technical covariates'))
    for co in COHORTS:
        q = D['qc'][co]
        L.append(t(f'**{co}**（全部 {q["n_all"]} 人，非参考 {q["n_nonref"]} 人）：PET 序列状态 {q["series_status"]}；设备/软件 {q["device_groups"]}；'
                   f'血糖 {q["glucose_status_all"]}（非参考组缺失比例 {f(100 * q["glucose_missing_fraction_nonref"], 1)}%），单位规则 {q["glucose_unit_rule"]}，'
                   f'多序列血糖不一致 {q["glucose_inconsistent_across_series"]} 例；摄取时间 <40 或 >120 min 的非参考受试者 {q["flag_uptake_nonref"]} 人，'
                   f'剂量/kg 超出 1%–99% 分位 {q["flag_dose_per_kg_nonref"]} 人；体重与 R5 不一致 {q["n_weight_mismatch_R5"]} 例，剂量最大差 {f(q["max_abs_dose_minus_R5"], 3)} MBq，'
                   f'摄取时间与 R5（头文件汇总表）差 > 2 min 的 {q["n_uptake_diff_gt2min_R5"]} 例（中位绝对差 {f(q["median_abs_uptake_minus_R5"], 1)} min）。',
                   f'**{co}** (all {q["n_all"]}, non-reference {q["n_nonref"]}): PET series status {q["series_status"]}; device/software {q["device_groups"]}; '
                   f'glucose {q["glucose_status_all"]} (non-reference missing {f(100 * q["glucose_missing_fraction_nonref"], 1)}%), unit rule {q["glucose_unit_rule"]}; '
                   f'uptake < 40 or > 120 min: {q["flag_uptake_nonref"]}; dose/kg outside 1–99%: {q["flag_dose_per_kg_nonref"]}; weight mismatches vs R5: {q["n_weight_mismatch_R5"]}; '
                   f'max dose difference vs R5 {f(q["max_abs_dose_minus_R5"], 3)} MBq; uptake differs from R5 header table by > 2 min in {q["n_uptake_diff_gt2min_R5"]} '
                   f'(median |Δ| {f(q["median_abs_uptake_minus_R5"], 1)} min).'))
    L.append(t('BloodGlucose 位置：`RadiopharmaceuticalInformationSequence[0] > (0061,1606)` 私有 ST 元素中的 JSON 键 `"BloodGlucose"`（联影 UIH；同值见 `(0067,100D)`，PrivateCreator10）；'
               '值为 "x.xmmol/L" 或不带单位的数字，按 mmol/L 处理（队列中位数 ≤ 30）。GE Discovery MI（PET/CT 部分受试者）头文件中没有命名的血糖元素；'
               'GEMS_PETD_01 私有元素 `(0009,10F3)` 只作为未经验证的候选值记录，未使用。',
               'BloodGlucose location: JSON key `"BloodGlucose"` inside the private ST element `RadiopharmaceuticalInformationSequence[0] > (0061,1606)` '
               '(United Imaging; identical value in `(0067,100D)`, PrivateCreator10); values are "x.xmmol/L" or bare numbers, treated as mmol/L (cohort median ≤ 30). '
               'GE Discovery MI headers (part of PET/CT) contain no named glucose element; the unnamed GEMS_PETD_01 element `(0009,10F3)` was recorded as an unverified candidate and not used.'))
    if D['align']:
        a = D['align']
        L.append(t(f'PET/CT 临床表对齐（`{a.get("source")}`，{a.get("rows_clinical")} 行，按登记号 + 检查日期）：有临床空腹血糖 {a.get("n_with_clinical")} 人，'
                   f'DICOM 血糖 {a.get("n_with_dicom")} 人，两者均有 {a.get("n_aligned_both")} 人；Pearson r = {f(a.get("pearson"))}，Spearman ρ = {f(a.get("spearman"))}，'
                   f'Bland–Altman 平均差（DICOM − 临床）= {f(a.get("bland_altman_mean_diff_dicom_minus_clinical"))} mmol/L，一致性界限 {", ".join(f(x) for x in a.get("limits_of_agreement", []))}。'
                   + (f' GE 候选元素 (0009,10F3) 与临床空腹血糖 Spearman ρ = {f(a["GE_0009_10F3_candidate_vs_clinical"]["spearman"])}（n = {a["GE_0009_10F3_candidate_vs_clinical"]["n"]}，仅描述）。' if 'GE_0009_10F3_candidate_vs_clinical' in a else ''),
                   f'PET/CT clinical alignment (`{a.get("source")}`, {a.get("rows_clinical")} rows, registration number + exam date): clinical fasting glucose {a.get("n_with_clinical")}, '
                   f'DICOM glucose {a.get("n_with_dicom")}, both {a.get("n_aligned_both")}; Pearson r = {f(a.get("pearson"))}, Spearman ρ = {f(a.get("spearman"))}, '
                   f'Bland–Altman mean difference (DICOM − clinical) = {f(a.get("bland_altman_mean_diff_dicom_minus_clinical"))} mmol/L, limits {", ".join(f(x) for x in a.get("limits_of_agreement", []))}.'
                   + (f' GE candidate (0009,10F3) vs clinical glucose Spearman ρ = {f(a["GE_0009_10F3_candidate_vs_clinical"]["spearman"])} (n = {a["GE_0009_10F3_candidate_vs_clinical"]["n"]}; descriptive only).' if 'GE_0009_10F3_candidate_vs_clinical' in a else '')))
    # 2 extreme scans
    L.append(t('## 2. 极端扫描核查', '## 2. Extreme scans'))
    for co in COHORTS:
        s = D['extsum'][co]
        L.append(t(f'**{co}**（非参考 {s["n_nonref"]} 人）：任一器官 |z| > 10 的 {s["n_primary_abs_z_gt10"]} 人（极端器官 {s["primary_organs"]}），|z| > 5 的 {s["n_secondary_abs_z_gt5"]} 人。',
                   f'**{co}** (non-reference {s["n_nonref"]}): {s["n_primary_abs_z_gt10"]} subjects with any organ |z| > 10 (organs {s["primary_organs"]}); {s["n_secondary_abs_z_gt5"]} with |z| > 5.'))
        e = D['ext'][co]
        e = e[e.primary.astype(bool)]
        if len(e):
            L.append('| PID | max|z| | organs |z|>10 | m pct | dose/kg pct | uptake (min) | glucose | ' + t('初步判断', 'preliminary reason') + ' |\n|---|---|---|---|---|---|---|---|')
            for r in e.itertuples():
                L.append(f'| {r.PID} | {f(r.max_abs_z, 1)} | {r.organs_abs_z_gt10} | {f(r.m_median_pct, 0)} | {f(r.dose_MBq_per_kg_pct, 0)} | {f(r.uptake_min, 0)} | {f(r.glucose, 1)} | {r.preliminary_reason} |')
    L.append(t('初步判断由预设规则生成（剂量/kg、m、摄取时间、血糖、器官体积分位），必须结合 `03_extreme_scans/qc_images/` 的 MIP 目视确认；未自动排除任何受试者。',
               'Preliminary reasons come from pre-set rules (dose/kg, m, uptake time, glucose, organ-volume percentiles) and must be confirmed visually on the MIPs in `03_extreme_scans/qc_images/`; nobody was excluded automatically.'))
    # 3 common component
    L.append(t('## 3. 共同成分（Figure 2 b1）', '## 3. Common component (Figure 2 b1)'))
    for co in COHORTS:
        for ver in ['all', 'no_extreme']:
            fr, lo, hi, same, ld = pc1(D, co, ver)
            R2a, na, _ = r2(D, co, 'technical_with_logm', ver)
            R2m, nm, part = r2(D, co, 'technical_measured_only', ver)
            R2g, ng, _ = r2(D, co, 'technical_measured_no_glucose', ver)
            R2l, nl, _ = r2(D, co, 'logm_only', ver)
            L.append(t(f'**{co}，{ver}**：PC1 解释 {f(100 * fr, 1)}% 残差方差（bootstrap 95% CI {f(100 * lo, 1)}–{f(100 * hi, 1)}%），15 个载荷{"全部同号" if same else "不全同号"}'
                       f'（范围 {f(ld.loading.min())}–{f(ld.loading.max())}）。PC1 ~ log m + log(剂量/kg) + 摄取时间 + 血糖 + 扫描日期：R² = {f(R2a, 3)}（n = {na}）；'
                       f'只含实测技术变量：R² = {f(R2m, 3)}（n = {nm}）；实测技术变量不含血糖：R² = {f(R2g, 3)}（n = {ng}）；只含 log m：R² = {f(R2l, 3)}。',
                       f'**{co}, {ver}**: PC1 explains {f(100 * fr, 1)}% of residual variance (bootstrap 95% CI {f(100 * lo, 1)}–{f(100 * hi, 1)}%); loadings {"all same sign" if same else "not all same sign"} '
                       f'(range {f(ld.loading.min())}–{f(ld.loading.max())}). PC1 ~ log m + log(dose/kg) + uptake + glucose + scan date: R² = {f(R2a, 3)} (n = {na}); '
                       f'measured technical only: R² = {f(R2m, 3)} (n = {nm}); measured without glucose: R² = {f(R2g, 3)} (n = {ng}); log m only: R² = {f(R2l, 3)}.'))
            if ver == 'all':
                L.append(t(f'偏 R²（完整模型）：', 'Partial R² (full model): ') + '; '.join(f'{r.term} {f(r.partial_R2, 3)}' for r in r2(D, co, 'technical_with_logm', ver)[2].itertuples()))
                L.append(cov_table(D, co, ver))
    L.append(t('注：Spearman 相关对单调变换不变，m_median 与 log(m_median) 的 ρ 相同。', 'Note: Spearman ρ is invariant to monotone transforms, so m_median and log(m_median) give identical ρ.'))
    # 4 adjusted
    L.append(t('## 4. 校正技术因素后的联动（Figure 2 b2）', '## 4. Co-ageing after technical adjustment (Figure 2 b2)'))
    for co in COHORTS:
        L.append(t(f'{co} 各版本样本量：', f'{co} sample sizes: ') + ', '.join(f'{r.version} {r.n}' for r in D['n'][co].itertuples()))
    L.append(version_table(D, lang))
    L.append(t('相对保留 = 版本中位相关 / 同一样本 T0 中位相关（`_noglucose` 版本相对 `T0_noglucose`）。T5 去掉第一主成分会机械地压低平均相关，不能与其他版本按“保留”比较。',
               'Retention = median of the version / median of T0 on the same sample (`_noglucose` versions vs `T0_noglucose`). Removing PC1 (T5) mechanically lowers the mean correlation and is not comparable as "retention".'))
    tt = D['terms']
    sm = tt[(tt.type == 'smooth') & tt.term.str.contains('uptake|scan_date')]
    if len(sm):
        L.append(t('技术样条 EDF（各器官范围）：', 'EDF of technical smooths (range over organs): ') + '; '.join(
            f'{co} {v} {term}: {f(g.estimate_or_edf.min())}–{f(g.estimate_or_edf.max())}' for (co, v, term), g in sm.groupby(['cohort', 'version', 'term'])))
    # 5 classification
    L.append(t('## 5. 按 §7 预设规则归类', '## 5. Classification by the pre-specified rules (§7)'))
    for k, v in D['cls'].items():
        c = v['criteria']
        L.append(f'- **{k}**{t("（主判断）", " (primary)") if v["primary"] else ""}: ' + '；'.join(v['applies']) +
                 f'. rel T1 {f(c["rel_T1"])}, T2 {f(c["rel_T2"])}, T3 {f(c["rel_T3"])}, T4 {f(c["rel_T4"])}; T3 structure {c["T3_structure"]}; replication {c["T3_replication"]}; '
                 f'R²(PC1 ~ measured technical) {f(c["R2_PC1_measured_technical"], 3)}; T4 vs T3 median change {f(c["T4_vs_T3_median_change_rel"])}, Spearman {f(c["T4_vs_T3_spearman"])}.')
    L.append(t('各规则同时评估、全部列出，不做调和。标化或校正全身摄取水平可能同时去掉真实的全身性衰老信号，因此 T1、T3 是“器官特异联动”的保守估计。',
               'All rules are evaluated and listed without reconciliation. Scaling or adjusting for the global uptake level may also remove a genuine whole-body ageing signal, so T1 and T3 are conservative estimates of organ-specific co-ageing.'))
    # 6 limitations
    L.append(t('## 6. 局限', '## 6. Limitations'))
    L.append(t('- 观察性分析，不做因果解释；协变量为单次测量。\n- PET/CT 中 GE 设备没有可验证的 DICOM 血糖，含血糖的版本（T2–T5）在 PET/CT 只包含联影受试者；因此另报“T3 不含血糖”版本。\n'
               '- DICOM 血糖为注射前即时测量，与临床空腹血糖并不等同。\n- 推断以固定的 GAM 拟合与参考组为条件，未传递拟合不确定性（与原 R3 一致）。\n- 极端扫描的原因为规则化初判，需目视确认；是否排除由研究者决定。',
               '- Observational; no causal interpretation; single measurements of covariates.\n- GE PET/CT headers have no verifiable glucose, so glucose-containing versions (T2–T5) in PET/CT include only United Imaging scans; a "T3 without glucose" version is reported.\n'
               '- DICOM glucose is a point-of-care pre-injection value, not equivalent to clinical fasting glucose.\n- Inference is conditional on fixed GAM fits and reference group (as in R3).\n- Reasons for extreme scans are rule-based and require visual confirmation; exclusion is the investigator\'s decision.'))
    return '\n\n'.join(L) + '\n'


METHODS_EN = """# Methods: tracing the common component of residual co-ageing (R3b)

**Technical covariates.** For every subject of the PET/MRI discovery cohort and the PET/CT validation cohort, the DICOM header of the PET series used to build the organ scores was read (PET/MRI: the FDG whole-body series whose header-derived SUV factor matched the frozen SUV factor within 1%; PET/CT: the analysed whole-body series). Injected activity (RadionuclideTotalDose, MBq; also MBq/kg body weight), injection time (RadiopharmaceuticalStartDateTime), acquisition start (earliest AcquisitionDateTime/AcquisitionTime over all slices), uptake time (acquisition start − injection, min), body weight (PatientWeight), scan date (days from the first scan of the cohort), scanner model and software were extracted. Pre-injection blood glucose was read from the vendor-specific BloodGlucose entry (United Imaging: JSON key "BloodGlucose" in a private element of RadiopharmaceuticalInformationSequence), converted to mmol/L and set to missing outside 2–30 mmol/L. GE headers contain no glucose entry. For PET/CT, DICOM glucose was compared with clinical fasting glucose matched by registration number and exam date.

**Residuals and extreme scans.** Organ scores (mean reference energy distance to the young reference, age < 45 years) and organ GAM residuals (score ~ s(age, cubic regression spline, k = 6) + sex + centred BMI; Gaussian, REML; fitted in the non-reference cohort) were taken unchanged from the frozen R3 analysis, whose 105 residual correlations were first reproduced exactly. Residuals were divided by their organ-wise SD; subjects with any |z| > 10 were defined as extreme scans (|z| > 5 listed as a secondary set) and reviewed with whole-body maximum-intensity projections overlaid with the organ masks; none was excluded automatically.

**Common component.** Principal component analysis was applied to the organ-standardised residuals. We report the variance fraction of each component, the PC1 loadings (sign fixed so that the mean loading is positive) with 95% subject-bootstrap intervals (1,000 resamples) and each subject's PC1 score; the mean of the 15 organ z-scores served as a PCA-free whole-body deviation score. Spearman correlations of PC1 score with the global uptake level m (weighted median SUV of the pooled 15-organ voxels), injected activity, uptake time, glucose, scan date, age, sex and BMI were estimated with bootstrap 95% intervals and Benjamini–Hochberg correction. Linear regression of PC1 on log m, log(activity per kg), uptake time, glucose and scan date (complete cases) gave the variance explained (R²) and partial R²; the model without log m quantified the share explained by measured technical factors alone.

**Technically adjusted co-ageing.** Organ GAMs were refitted with technical covariates added to the base model: T0, base model on the covariate-complete sample; T1, + log m; T2, + log(activity per kg) + s(uptake time, k = 4) + glucose + s(scan date, k = 4); T3 (primary), T1 + T2; T4, T3 without extreme scans; T5, T3 residuals after removal of their first principal component. Where glucose was missing in > 20% of a cohort, T3 without glucose was fitted on the larger sample. For each version, Pearson and Spearman residual correlations of the 105 organ pairs were tested with 4,999 within-stratum permutations (sex × age decade × BMI above/below median, each organ permuted separately) and 1,000 subject bootstrap resamples, with BH-FDR across the 105 edges; Spearman inference used the identical permutations and bootstrap draws applied to ranks (re-ranked within each bootstrap sample). We report the median correlation (bootstrap 95% CI), IQR, numbers of positive and significant edges, the median relative to T0 on the same sample, the Spearman correlation of the 105 correlations with T0 (QAP P, 4,999 synchronous organ-label permutations), organ participation (mean correlation with the other 14 organs), and cross-platform agreement between PET/MRI and PET/CT (Spearman, QAP P, sign agreement). Interpretation rules were fixed before the analysis. Scaling or adjusting for the global uptake level may also remove a genuine whole-body ageing signal; T1 and T3 therefore give conservative estimates of organ-specific co-ageing.
"""


def legend(D):
    n = {co: dict(zip(D['n'][co].version, D['n'][co].n)) for co in COHORTS}
    nn = {co: int(D['repro'].set_index('cohort').loc[co, 'n']) for co in COHORTS}
    return f"""# Figure legends (R3b)

**Fig. 2b1 | A common component dominates organ-residual covariation.** Left, variance of the organ-standardised GAM residuals explained by the first five principal components, and PC1 loadings of the 15 organs (points; bars, 95% subject-bootstrap intervals, 1,000 resamples). Right, Spearman correlation of each subject's PC1 score with the global uptake level m, injected activity, uptake time, pre-injection blood glucose, scan date, age, sex and BMI (bars, bootstrap 95% CI; filled, BH q < 0.05). PET/MRI non-reference cohort n = {nn['PETMRI']}; PET/CT n = {nn['PETCT']} (glucose available only for United Imaging PET/CT scans).

**Fig. 2b2 | Residual co-ageing after technical adjustment (T3).** Residual correlation matrices of 15 organs after organ GAMs additionally adjusted for log m, log(activity per kg), uptake time, glucose and scan date (complete cases: PET/MRI n = {n['PETMRI'].get('T3')}, PET/CT n = {n['PETCT'].get('T3')}); rows and columns ordered by average-linkage clustering on 1 − r (dendrogram). ×, BH q ≥ 0.05 (4,999 stratified permutations). Separate panels for Pearson and Spearman correlations.

**Fig. S1 | Versions T0–T5.** Median of the 105 residual correlations (bootstrap 95% CI) and number of positive edges (with BH q < 0.05 in parentheses) for each adjustment version, cohort and correlation type. T5 removes the first principal component and therefore lowers the mean correlation mechanically.

**Fig. S2 | PC1 score versus technical variables.** Red, extreme scans (any organ |z| > 10); orange, LOESS (descriptive).

**Fig. S3 | Structure retained after technical adjustment.** T3 versus T0 correlations of the 105 organ pairs on the same sample, with Spearman correlation and QAP P (4,999 synchronous organ-label permutations); dashed, identity.
"""


def acceptance(D):
    rp = D['repro']
    L = ['# 验收报告（R3b 共同成分溯源）', f'运行：`{R}`，配置哈希 `{config_hash()}`{"（试跑）" if PILOT else ""}。R3G 运行 = `R3_global_scale_check/runs/最终`（complete.json config_hash = abeda74d21e2；Prompt 中写作 runs/abeda74d21e2，实际目录名为“最终”）。']
    L.append('## 第 0 步复现')
    L.append(f'R3G 所用输出哈希未变：{D["integ"]["r3g_used_outputs_unchanged"]}；Stage 05 两个目录（246be65e8a64 哈希核验版 / 38fff343b896 Prompt 指定）数值一致：{D["integ"]["stage05_named_identical"]}。')
    L.append(md(rp.T.reset_index().rename(columns={'index': 'item'})))
    L.append('容差：r 1e-8，残差 1e-8，推断（p、q、CI）1e-10。')
    L.append('## 逐条核对')
    items = [
        ('§1 路径与版本核实', '完成', 'R3G 目录名为“最终”；DICOM：PET/MRI `/mnt/HDD_2/Screen/Dongfang-old/data/Dicom/Dongfang/<PID>/wb/`，PET/CT `/mnt/HDD_1/Screen/Shaoyifu_screen/data/Dicom/Dicom_healthy/<姓名>/<序列>/`；PET/CT 处理数据已迁至 `Processed/HC/`。'),
        ('§2 基准复现', '完成' if (not PILOT and rp.get('passed_r', pd.Series([True])).all()) else '试跑不比较', '见上表；Pearson 推断与 R3G V0 完全一致；Spearman 新基准见 01_reproduce/V0_baseline_*_spearman.csv。'),
        ('§3 技术协变量', '完成', 'BloodGlucose 位置已确定并写入配置；PET/CT 临床表实际为 `Info/临床信息.xlsx`（220 行，非 Prompt 所写 Clinical_data.xlsx 222 行）。PET/CT 摄取时间与 R5 使用的头文件汇总值系统性相差约 3 min（R5/冻结 SUV 因子用的是汇总表 post_inj_time），本分析按 Prompt 定义（最早采集 − 注射）。'),
        ('§4 极端扫描核查', '完成（排除待定）', '列表、百分位、体积、MIP（PNG）与规则化初判已输出；未排除任何人。'),
        ('§5 共同成分', '完成', '“全部”与“去掉极端扫描”两个版本。'),
        ('§6 校正后联动 T0–T5', '完成', '各版本、Pearson/Spearman 同一推断流程；血糖缺失 > 20% 的队列另跑 T0_noglucose / T3_noglucose。'),
        ('§7 归类', '完成', '规则在运行前锁定于配置（classification），见结果报告第 5 节。'),
        ('§8 运行方式', '完成', '先试跑（各队列 80 人，99 置换/100 bootstrap），后台 nohup 完整运行，≤ 12 核，日志与 .done、complete.json。'),
        ('§9 图', '完成', 'Fig2_b1、Fig2_b2（Pearson/Spearman）、Fig s1–s3（矢量 PDF）；极端扫描 PNG 仅内部质控。'),
        ('§10 交付', '完成', '报告、方法、图注、源数据与固定格式 CSV。'),
    ]
    L.append('| 条目 | 状态 | 说明 |\n|---|---|---|\n' + '\n'.join(f'| {a} | {b} | {c} |' for a, b, c in items))
    L.append('## 偏离与说明')
    L.append('- 样条 EDF ≈ 1 时照常保留（未改模型）。\n- `T5` 的相对保留无可比性（去掉 PC1 机械压低相关）。\n- PET/CT 含血糖版本仅包括联影（uMI 550）受试者；GE 受试者全部缺失血糖，因此 T0–T5 的 PET/CT 样本与原 R3 不同，跨平台比较需结合 `T3_noglucose` 一起看。\n'
             '- Spearman 推断：与 Pearson 使用完全相同的置换序列与 bootstrap 抽样（同一随机数流），bootstrap 样本内重新排秩。')
    L.append('## 需要你确认的事项')
    ext = {co: D['extsum'][co]['primary_PIDs'] for co in COHORTS}
    L.append(f'1. **极端扫描是否排除**：PET/MRI {len(ext["PETMRI"])} 人（{", ".join(ext["PETMRI"]) or "无"}）；PET/CT {len(ext["PETCT"])} 人（{", ".join(ext["PETCT"]) or "无"}）。请结合 `03_extreme_scans/qc_images/` 与 `extreme_scans_<cohort>.csv` 决定；T4 已给出排除后的结果。')
    a = D['align'].get('GE_0009_10F3_candidate_vs_clinical')
    L.append('2. **PET/CT 的 GE 受试者血糖**：DICOM 无 BloodGlucose。可选：(a) 维持缺失（当前做法）；(b) 用临床空腹血糖补缺；(c) 使用 GE 私有元素 (0009,10F3)'
             + (f'（与临床空腹血糖 Spearman ρ = {f(a["spearman"])}，n = {a["n"]}，含义未经厂商文档证实）' if a else '') + '。')
    L.append('3. PET/MRI 中头文件汇总表摄取时间与 DICOM 不一致的个别受试者（见 `02_tech_covariates/tech_covariates_PETMRI.csv` 的 `uptake_minus_R5`、`series_status`）是否需要回查原始记录。')
    return '\n\n'.join(L) + '\n'


def main():
    ensure_dirs()
    D = load()
    (rep / 'R3b_common_factor_results_zh.md').write_text(results(D, 'zh'))
    (rep / 'R3b_common_factor_results_en.md').write_text(results(D, 'en'))
    (rep / 'R3b_common_factor_methods_en.md').write_text(METHODS_EN)
    (rep / 'R3b_common_factor_figure_legend_en.md').write_text(legend(D))
    (rep / '验收报告.md').write_text(acceptance(D))
    # source-data index
    rows = [dict(file=p.name, bytes=p.stat().st_size) for p in sorted((R / '08_source_data').glob('*.csv'))]
    pd.DataFrame(rows).to_csv(R / '08_source_data' / 'INDEX.csv', index=False)
    print('reports written', flush=True)


if __name__ == '__main__':
    main()
