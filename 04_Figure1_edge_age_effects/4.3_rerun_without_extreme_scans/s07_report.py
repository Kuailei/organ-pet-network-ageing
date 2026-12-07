"""Stage 07: reports (zh/en results, methods, 验收报告) generated from the run outputs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from se_common import *  # noqa


def f(x, d=2):
    try:
        return 'NA' if x is None or not np.isfinite(float(x)) else f'{float(x):.{d}f}'
    except (TypeError, ValueError):
        return str(x)


def fp(p):
    try:
        p = float(p)
    except (TypeError, ValueError):
        return 'NA'
    return 'NA' if not np.isfinite(p) else ('< 0.001' if p < .001 else f'= {p:.4f}' if p < .01 else f'= {p:.3f}')


def load():
    L = lambda *a: json.loads((RUN.joinpath(*a)).read_text())
    return dict(rep=L('00_reproduce', 'reproduction.json'), scr=L('01_screening', 'screening_summary.json'),
                fl=pd.read_csv(RUN / '01_screening' / 'flagged_subjects.csv', dtype={'PID': str}),
                f1=L('02_fig1_edge_gam', 'fig1_comparison.json'), r5=L('03_R5', 'r5_comparison.json'),
                f2=pd.read_csv(RUN / '04_fig2_coaging' / 'version_metrics.csv'), r4=L('05_R4', 'r4_results.json'))


def fig2_table(t):
    s = '| version | method | n | median r (95% CI) | IQR | positive | q<.05 (+/−) | PC1 % (same sign) | top-3 | kidney–liver | vs original ρ (QAP P) | trajectory ρ | cross-platform ρ (QAP P, direction) |\n'
    s += '|' + '---|' * 13 + '\n'
    for r in t.itertuples():
        cp = f'{f(r.crossplatform_rho)} (P {fp(r.crossplatform_qap_p)}, {f(100 * r.crossplatform_direction, 0)}%)' if r.cohort == 'PETMRI' else '—'
        s += (f'| {r.version} | {r.method} | {r.n} | {f(r.median_r)} ({f(r.median_r_boot_low)}–{f(r.median_r_boot_high)}) | {f(r.q25)}–{f(r.q75)} | {r.n_positive} | '
              f'{r.n_q05_positive}/{r.n_q05_negative} | {f(100 * r.pc1_var_fraction, 1)} ({r.pc1_all_same_sign}) | {r.top3} | {f(r.kidney_liver_r)} | '
              f'{f(r.spearman_vs_original)} (P {fp(r.qap_p_vs_original)}) | {f(r.trajectory_vs_residual_spearman)} | {cp} |\n')
    return s


def results(D, zh):
    t = (lambda a, b: a if zh else b)
    S = D['scr']; L = []
    L.append(t('# 排除极端扫描后重跑：结果', '# Re-run without extreme scans: results'))
    L.append(t(f'运行 `{RUN}`（配置哈希 `{config_hash()}`{"，试跑" if PILOT else ""}）。主分析 E7 = 7 例 PET/MRI 极端扫描；EX = E7 + 客观筛查（仅敏感性）。',
               f'Run `{RUN}` (config hash `{config_hash()}`{", pilot" if PILOT else ""}). Primary E7 = 7 PET/MRI extreme scans; EX = E7 + objective screening (sensitivity only).'))
    # screening
    L.append(t('## 1. 全队列客观筛查', '## 1. Whole-cohort objective screening'))
    L.append(t(f'筛查人数：{S["n_screened"]}；各标准命中：{S["counts"]}。', f'Screened: {S["n_screened"]}; hits per criterion: {S["counts"]}.'))
    L.append(t(f'E7 各自命中的客观标准：{S["E7_criteria"]}（空 = 未被客观标准命中，仅凭目视核查）。', f'Objective criteria hit by E7: {S["E7_criteria"]} (empty = not caught by objective rules; visual review only).'))
    L.append(t(f'EX 在 E7 之外新增：PET/MRI {S["EX_added_beyond_E7"]["PETMRI"]}；PET/CT {S["EX_added_beyond_E7"]["PETCT"]}；其中年轻参考组成员：{S["EX_in_reference"]}。',
               f'EX adds beyond E7: PET/MRI {S["EX_added_beyond_E7"]["PETMRI"]}; PET/CT {S["EX_added_beyond_E7"]["PETCT"]}; young-reference members: {S["EX_in_reference"]}.'))
    fl = D['fl']; fl = fl[fl.in_EX.astype(str).eq('True') | fl.criteria.notna()]
    L.append('| cohort | PID | E7 | in EX | criteria | age | ref | m pct | dose/kg pct | glucose | uptake |\n|---|---|---|---|---|---|---|---|---|---|---|\n' + ''.join(
        f'| {r.cohort} | {r.PID} | {r.E7} | {r.in_EX} | {r.criteria if isinstance(r.criteria, str) else ""} | {f(r.age, 0)} | {r.is_ref} | {f(r.m_pct, 1)} | {f(r.dose_kg_pct, 1)} | {f(r.glucose, 1)} | {f(r.uptake_min, 0)} |\n'
        for r in fl.itertuples()))
    c6 = S['C6']['PETMRI']
    L.append(t(f'C6 批次检查（2023-07 至 2023-09，{c6.get("n_window")} 例）：窗口外 m 中位数 {f(c6.get("outside_median"), 3)}，P5–P95 {f(c6.get("outside_P5"), 3)}–{f(c6.get("outside_P95"), 3)}；'
               f'周中位数落在 P5–P95 外的周：{c6.get("weeks_outside_P5_P95")}；判定存在批次问题：{c6.get("batch_problem")}；窗口与窗口外 Mann–Whitney P = {f(c6.get("mannwhitney_window_vs_outside_p"), 3)}。',
               f'C6 batch check (2023-07 to 2023-09, {c6.get("n_window")} scans): outside-window m median {f(c6.get("outside_median"), 3)}, P5–P95 {f(c6.get("outside_P5"), 3)}–{f(c6.get("outside_P95"), 3)}; '
               f'weeks with median outside P5–P95: {c6.get("weeks_outside_P5_P95")}; batch problem: {c6.get("batch_problem")}; Mann–Whitney window vs outside P = {f(c6.get("mannwhitney_window_vs_outside_p"), 3)}.'))
    # fig1
    L.append(t('## 2. Figure 1（边年龄效应）', '## 2. Figure 1 (edge age effects)'))
    for k, r in D['f1'].items():
        cpo, cpn = r['crossplatform_orig'], r['crossplatform_new']
        L.append(t(f'**{k}**（n = {r["n_new"]}）：与原 105 个 Δ 的 Spearman = {f(r["spearman_delta"], 3)}，Pearson = {f(r["pearson_delta"], 3)}；最大/中位绝对变化 {f(r["max_abs_change"], 3)} / {f(r["median_abs_change"], 3)} SD；'
                   f'q < 0.05 边（趋同/分化）原 {r["sig_orig"]} → {r["sig_new"]}；新增显著 {r["new_sig_edges"]}，消失 {r["lost_sig_edges"]}；'
                   f'|Δ| 最大 4 条：' + '; '.join(f'{x["edge_id"]} Δ = {f(x["delta_std"])} (q = {f(x["q_age"], 4)})' for x in r['top4_new']) + f'（与原 4 条相同：{r["top4_unchanged"]}）；'
                   f'器官层面排序 Spearman = {f(r["organ_rank_spearman"], 3)}；跨平台 ρ {f(cpo["spearman_rho"], 3)} → {f(cpn["spearman_rho"], 3)}（QAP P {fp(cpn["qap_p"])}，显著边同号 {cpn["same_sign"]}，原 {cpo["same_sign"]}）。'
                   f'样本分位数端点 {r["sample_quantile_endpoints"]["endpoints"]}：与固定端点 Δ 的 Spearman = {f(r["sample_quantile_endpoints"]["spearman_vs_fixed"], 4)}。'
                   f'**§8 判断：结论{"不变" if r["decision_unchanged"] else "改变"}。**',
                   f'**{k}** (n = {r["n_new"]}): Spearman with the original 105 Δ = {f(r["spearman_delta"], 3)}, Pearson = {f(r["pearson_delta"], 3)}; max/median |change| {f(r["max_abs_change"], 3)} / {f(r["median_abs_change"], 3)} SD; '
                   f'q < 0.05 edges (convergent/divergent) {r["sig_orig"]} → {r["sig_new"]}; new {r["new_sig_edges"]}, lost {r["lost_sig_edges"]}; top-4 |Δ|: '
                   + '; '.join(f'{x["edge_id"]} Δ = {f(x["delta_std"])} (q = {f(x["q_age"], 4)})' for x in r['top4_new']) + f' (same set: {r["top4_unchanged"]}); '
                   f'organ ranking Spearman = {f(r["organ_rank_spearman"], 3)}; cross-platform ρ {f(cpo["spearman_rho"], 3)} → {f(cpn["spearman_rho"], 3)} (QAP P {fp(cpn["qap_p"])}, same sign {cpn["same_sign"]} vs {cpo["same_sign"]}). '
                   f'Sample-quantile endpoints {r["sample_quantile_endpoints"]["endpoints"]}: Spearman vs fixed = {f(r["sample_quantile_endpoints"]["spearman_vs_fixed"], 4)}. '
                   f'**§8: conclusion {"unchanged" if r["decision_unchanged"] else "changed"}.**'))
        L.append(t('变化最大的 10 条边：', 'Ten largest changes: ') + '; '.join(f'{x["edge_id"]} {f(x["delta_orig"])}→{f(x["delta_new"])}' for x in r['top10_changed']))
    # R5
    L.append(t('## 3. R5', '## 3. R5'))
    for k, r in D['r5'].items():
        pj = pd.DataFrame(r['projection'])
        txt = '; '.join(f'{x.cohort} {x.metric} {x.version} {f(x.point, 3)} ({f(x.ci_low, 3)}–{f(x.ci_high, 3)})' for x in pj.itertuples() if x.metric in ('c', 'cosine', 'aligned_energy_fraction'))
        L.append(t(f'**{k}**（PET/MRI n = {r["n_PETMRI"]}）：‖a‖ {f(r["norm_a_orig"], 3)} → {f(r["norm_a_new"], 3)}；新旧 A 的 cosine = {f(r["cosine_A_new_vs_orig"], 4)}；{txt}；'
                   f'器官贡献前 3：PET/MRI {r["organ_top3_PETMRI"]}，PET/CT {r["organ_top3_PETCT"]}；QAP：{r["qap"]}；跨平台 cosine {f(r["crossplatform_cosine"]["orig"], 3)} → {f(r["crossplatform_cosine"]["new"], 3)}；'
                   f'Supp_S3 a_CT 最大变化 {f(r["Supp_S3_a_CT_max_abs_change"], 4)}（σ 由新样本重估）。**§8 判断：结论{"不变" if r["decision_unchanged"] else "改变"}。**',
                   f'**{k}** (PET/MRI n = {r["n_PETMRI"]}): ||a|| {f(r["norm_a_orig"], 3)} → {f(r["norm_a_new"], 3)}; cosine(A_new, A_orig) = {f(r["cosine_A_new_vs_orig"], 4)}; {txt}; '
                   f'top-3 organ contributions: PET/MRI {r["organ_top3_PETMRI"]}, PET/CT {r["organ_top3_PETCT"]}; QAP: {r["qap"]}; cross-platform cosine {f(r["crossplatform_cosine"]["orig"], 3)} → {f(r["crossplatform_cosine"]["new"], 3)}; '
                   f'Supp_S3 a_CT max change {f(r["Supp_S3_a_CT_max_abs_change"], 4)} (σ re-estimated). **§8: conclusion {"unchanged" if r["decision_unchanged"] else "changed"}.**'))
    # fig2
    L.append(t('## 4. Figure 2（残差联动）', '## 4. Figure 2 (residual co-ageing)'))
    L.append(fig2_table(D['f2']))
    g = D['f2'].set_index(['version', 'method'])
    try:
        a, b = g.loc[('PETCT_CT0', 'pearson')], g.loc[('PETCT_scanner', 'pearson')]
        L.append(t(f'PET/CT 扫描仪校正：Pearson 中位 r {f(a.median_r)} → {f(b.median_r)}，与 CT0 结构 ρ = {f(b.spearman_vs_original)}；PC1 {f(100 * a.pc1_var_fraction, 1)}% → {f(100 * b.pc1_var_fraction, 1)}%。',
                   f'PET/CT scanner adjustment: Pearson median r {f(a.median_r)} → {f(b.median_r)}, structure vs CT0 ρ = {f(b.spearman_vs_original)}; PC1 {f(100 * a.pc1_var_fraction, 1)}% → {f(100 * b.pc1_var_fraction, 1)}%.'))
    except KeyError:
        pass
    L.append(t('Figure 2 不设判据，按 §8 以 E7 为主结果；主图默认使用 Spearman（Pearson 作补充）。', 'Figure 2 has no criterion; per §8, E7 is the primary result; the main figure uses Spearman by default (Pearson supplementary).'))
    # R4
    L.append(t('## 5. R4（PET–GTEx）', '## 5. R4 (PET–GTEx)'))
    r4 = D['r4']
    L.append(t(f'按 R4 原方法（能量距离、30→70 岁、无 BMI 项、10 器官 45 对）复现：{r4["reproduction"]}。', f'Reproduction with the original R4 method (energy distance, 30→70 y, no BMI term, 10 organs / 45 pairs): {r4["reproduction"]}.'))
    for k in ['E7', 'EX']:
        r = r4[k]
        h2 = '; '.join(f'{nm}: P_random = {fp(r[f"H2_{nm}"]["P_random_geneset"])}, competitive P = {fp(r[f"H2_{nm}"]["P_organ_permutation_competitive"])}' for nm in ['size', 'muD'] if isinstance(r.get(f'H2_{nm}'), dict))
        L.append(t(f'**{k}**（n = {r["n"]}）：ρ = {f(r["rho"], 3)}（原 {f(r4["orig"]["rho"], 3)}，变化 {f(r["rho_change"], 3)}），QAP P {fp(r["QAP_P"])}；随机基因集 {h2}；PET 45 对效应与原 Spearman = {f(r["pet_spearman_vs_orig"], 3)}。**§8 判断：结论{"不变" if r["decision_unchanged"] else "改变"}。**',
                   f'**{k}** (n = {r["n"]}): ρ = {f(r["rho"], 3)} (original {f(r4["orig"]["rho"], 3)}, change {f(r["rho_change"], 3)}), QAP P {fp(r["QAP_P"])}; random gene sets {h2}; PET 45-pair effects vs original Spearman = {f(r["pet_spearman_vs_orig"], 3)}. **§8: conclusion {"unchanged" if r["decision_unchanged"] else "changed"}.**'))
    L.append(t('## 6. 说明', '## 6. Notes'))
    L.append(t('- 论文所有分析统一使用 E7；EX 只作补充敏感性。\n- 不做因果解释；不换算为“年”。\n- R4 的 PET 输入与 Figure 1 不同（能量距离、30→70 岁、无 BMI），按其原方法重算。',
               '- All analyses in the paper use E7; EX is a supplementary sensitivity analysis.\n- No causal interpretation; no conversion to "years".\n- R4 uses its own PET input (energy distance, 30→70 y, no BMI), recomputed with its original method.'))
    return '\n\n'.join(L) + '\n'


METHODS = """# Methods: exclusion of extreme scans and sensitivity analyses

**Exclusion of extreme scans.** Organ residuals of the PET/MRI discovery cohort were screened for extreme values (any organ residual > 10 SD from the age-, sex- and BMI-adjusted organ GAM). Seven scans met this criterion; after visual review of whole-body maximum-intensity projections with organ masks, each had an identifiable cause (failed SUV quantification in three scans acquired within two weeks of August 2023, implausible injected-activity entry, a non-fasting/insulin-like uptake pattern with missing PET metadata, pre-injection glucose of 12.3 mmol/L, and multiple FDG-avid pulmonary lesions) and was excluded from all analyses (primary sample E7: PET/MRI n = 863, non-reference n = 733). None belonged to the young reference group (age < 45 years), so organ scores of all other subjects were unchanged (verified bit-identically). No PET/CT scan met the criterion.

**Objective screening (sensitivity sample EX).** All subjects of both cohorts, including the young reference group, were screened with pre-specified rules: global uptake level (weighted median SUV over the 15 organs) below the 0.5th or above the 99.5th percentile; injected activity per kg below the 1st percentile with global uptake above the 99th percentile, or the reverse; pre-injection blood glucose > 11.1 mmol/L; missing FDG PET series, injected activity or injection time; and, for a period with deviating weekly median uptake (July–September 2023), scans more than three scaled median absolute deviations from the median of all other scans. Uptake times < 40 or > 120 min were reported but not used. The EX sample excluded E7 plus all subjects meeting any of these rules and was analysed as a sensitivity analysis only.

**Re-analysis.** All per-subject quantities (segmentation, K = 4,000 compression, inter-organ similarity W, organ scores) were reused unchanged. Models, endpoints and random seeds were identical to the original analyses; only the sample changed. Edge age effects: W ~ s(age, cubic regression spline, k = 6) + sex + centred BMI (Gaussian, REML), contrast between 41 and 68 years (the original 10th/90th age percentiles, held fixed) divided by the SD of W, BH correction over 105 age-smooth tests; a version with the new sample's 10th/90th percentiles was a sensitivity analysis. The ageing direction and BMI projection (R5), residual co-ageing (organ GAM residual correlations with 4,999 stratified permutations and 1,000 subject bootstrap resamples; Pearson and Spearman) and the PET–GTEx correlation (R4; energy distance, 30–70 years, 45 organ pairs, 10,000 organ-label permutations) were recomputed with their original procedures. For PET/CT, residual co-ageing was additionally estimated with scanner model as a covariate in the organ GAMs. Results were compared with the original analyses with criteria fixed in advance (edge age effects: Spearman ≥ 0.95 with the original contrasts, same four largest edges, cross-platform ρ changing by < 0.05; ageing direction: cosine with the original ≥ 0.98 and projection intervals excluding 0; PET–GTEx: ρ changing by < 0.05 with QAP P < 0.05).
"""


def acceptance(D):
    rep = D['rep']; S = D['scr']
    L = ['# 验收报告（排除极端扫描后重跑）', f'运行 `{RUN}`，配置哈希 `{config_hash()}`{"（试跑）" if PILOT else ""}。']
    L.append('## 路径映射（与 Prompt 不同处）')
    L.append('- R3G：`R3_global_scale_check/runs/最终`（config_hash abeda74d21e2；Prompt 写作 runs/abeda74d21e2）。\n'
             '- R3B：`R3_global_scale_check/R3b_common_factor/runs/极端值`（config_hash 56ece7a87e61；Prompt 写作 runs/56ece7a87e61）。\n'
             '- R2：`age_pet_connectomes/age_effect_results_gam/age_effects_gam_4e059e9499d4`。\n'
             '- R4：`/mnt/HDD_1/HDD2_users/hanfei/GTEx_v8`（不在 age/ 下）；H1 = `scripts/calculate_within_donor_aging.py`，结果 `results/within_donor_aging_FDG17_muD/`；PET 输入 = 能量距离 GAM（30→70 岁，无 BMI），与 Figure 1 的 W 模型不同。R4 由本文件夹内独立脚本只读重算，未调用会覆盖原结果的 GTEx 脚本。')
    L.append('## 第 0 步复现')
    L.append('```json\n' + json.dumps(rep, ensure_ascii=False, indent=1) + '\n```')
    L.append(f'R4 复现：{D["r4"]["reproduction"]}（M_PET 原文件以 9 位有效数字保存，差 ~1e-9）。')
    L.append('## 逐条核对')
    items = [('§2 复现与核实', '完成', 'Figure 1、Figure 2（PET/MRI、PET/CT）差异 ≤ 1e-14；7 人均在队列、均非参考组；去掉后其余 863 人器官分数逐位相同；870→863、740→733。'),
             ('§3 全队列筛查', '完成', 'C1–C6；EX 名单见 exclusion_lists/EX.csv；MIP 图见 01_screening/qc_images/。'),
             ('§4 Figure 1', '完成', '固定 41/68 端点（主）与新样本 P10/P90（敏感性）；输出格式同原 R2。'),
             ('§5 R5', '完成', 'R5 原代码副本（仅端点断言改为固定 41/68、R2 路径改为重跑结果）；PET/CT 输入不变；σ 由新样本重估，故 a_CT 有微小变化。'),
             ('§6 Figure 2', '完成', 'PET/MRI E7、EX；PET/CT CT0、CT_scanner' + ('、CT_scanner_EX' if (D['f2'].version == 'PETCT_scanner_EX').any() else '') + '；Pearson 与 Spearman。'),
             ('§7 R4', '完成', 'ρ、QAP P 与随机基因集（复用原 GTEx 随机数组）均重算。'),
             ('§9 运行', '完成', '先试跑（PET/MRI 200 人、少量置换/bootstrap），后台 nohup 完整运行，≤ 12 核。'),
             ('§10 图', '完成', '06_figures/Check1–4（矢量 PDF）。'),
             ('§11 交付', '完成', '报告、方法段落、07_source_data（fig1/E7、fig2/PETMRI_E7、fig2/PETCT_scanner、r5/E7）。Figure 2 源数据默认相关 = Spearman（按用户 2026-11-16 决定；Pearson 文件带 _pearson 后缀）。')]
    L.append('| 条目 | 状态 | 说明 |\n|---|---|---|\n' + '\n'.join(f'| {a} | {b} | {c} |' for a, b, c in items))
    L.append('## 偏离与说明')
    L.append('- Figure 1 跨平台比较按 Prompt 使用原 Supp_S3 的 a_CT；R5 重跑导出的新 Supp_S3 中 a_CT 因 σ 重估略有变化（数值见结果报告）。\n'
             '- E7 样本的 P10/P90 仍为 41/68，因此 E7 的“新样本分位数”敏感性与主分析相同。\n'
             '- Figure 1 跨平台 QAP 与本地 make_figure1.py 一致（单侧，10,000 次，种子 20261116）。')
    L.append('## 需要你决定的事项')
    L.append(f'1. **EX 中 E7 以外的受试者是否加入主分析**：PET/MRI {S["EX_added_beyond_E7"]["PETMRI"]}；PET/CT {S["EX_added_beyond_E7"]["PETCT"]}（命中标准见结果报告第 1 节与 `01_screening/flagged_subjects.csv`，MIP 见 `01_screening/qc_images/`）。'
             f'其中参考组成员：{S["EX_in_reference"]}（若加入主分析，参考组改变，所有人器官分数需重算——EX 版本已按此执行）。')
    return '\n\n'.join(L) + '\n'


def main():
    ensure_dirs()
    D = load()
    out = RUN / '08_report'
    (out / '重跑结果_zh.md').write_text(results(D, True))
    (out / 'rerun_results_en.md').write_text(results(D, False))
    (out / 'methods_exclusion_en.md').write_text(METHODS)
    (out / '验收报告.md').write_text(acceptance(D))
    print('reports written', flush=True)


if __name__ == '__main__':
    main()
