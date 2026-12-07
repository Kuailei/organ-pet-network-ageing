"""R1 stage 04: reports (zh/en results, methods, figure legends, acceptance report, source-data index).
All numbers are read from stage outputs; wording follows fixed rules, not the observed direction."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r1_common import *  # noqa
import numpy as np
import pandas as pd

R = json.loads((RUN / '09_report' / 'results.json').read_text())
O = RUN / '09_report'
f2 = lambda x: 'NA' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.2f}'
f3 = lambda x: 'NA' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.3f}'
fp = lambda p: 'NA' if p is None else (f'{p:.1e}' if p < 0.001 else f'{p:.3f}')
KL_ZH = {'poor': '差', 'moderate': '中等', 'good': '好', 'excellent': '优秀'}


def kl(x):
    return 'undefined' if x is None else ('poor' if x < .5 else 'moderate' if x < .75 else 'good' if x < .9 else 'excellent')


def cats(d, prefix):
    return ', '.join(f"{k} {d.get(prefix + k, 0)}" for k in ['poor', 'moderate', 'good', 'excellent'])


def cats_zh(d, prefix):
    return '，'.join(f"{KL_ZH[k]} {d.get(prefix + k, 0)}" for k in ['poor', 'moderate', 'good', 'excellent'])


eW, eD, s = R['edge_W'], R['edge_D'], R['s']
fpz = R['fingerprint']
noise = pd.DataFrame(R['noise'])
cmp = pd.read_csv(RUN / '06_noise_structure' / 'noise_vs_R3_comparison.csv')
rSC = pd.read_csv(RUN / '05_derived_scores' / 'organ_score_reliability_PETCT_ref.csv')
rLO = pd.read_csv(RUN / '05_derived_scores' / 'organ_score_reliability_LOO.csv')
rSCn = pd.read_csv(RUN / '06_noise_structure' / 'organ_score_reliability_PETCT_ref_globalnorm.csv')
rS = pd.read_csv(RUN / '04_reliability' / 'organ_SUVmean_reliability.csv')
rV = pd.read_csv(RUN / '04_reliability' / 'organ_volume_reliability.csv')
rMD = pd.read_csv(RUN / '04_reliability' / 'edge_meanSUVdiff_reliability.csv')
ss = pd.read_csv(RUN / '05_derived_scores' / 'sample_size_s.csv')
od = pd.read_csv(RUN / '05_derived_scores' / 'organ_distribution_reproducibility.csv')
sc = pd.read_csv(RUN / '00_QC' / 'scan_conditions.csv')
qc = pd.read_csv(RUN / '00_QC' / 'roi_qc_all.csv')
lin = pd.read_csv(RUN / '00_QC' / 'compression_determinism_linearity.csv') if (RUN / '00_QC' / 'compression_determinism_linearity.csv').exists() else None
att = pd.read_csv(RUN / '06_noise_structure' / 'R3_attenuation_corrected.csv')
gl = pd.read_csv(RUN / '06_noise_structure' / 'delta_global_median_vs_delta_organ_scores.csv')
ex = pd.read_csv(RUN / '06_noise_structure' / 'exploratory_condition_associations.csv')
incl = pd.read_csv(RUN / '00_QC' / 'subject_inclusion.csv')
TYPE_EN = 'test–retest reproducibility (two scans on separate days, each with its own FDG injection)'
TYPE_ZH = '重测再现性（两次扫描在不同日、各自独立注射 FDG）'


def row(v, r3, m='pearson'):
    x = cmp[(cmp.variant == v) & (cmp.R3 == r3) & (cmp.noise_matrix == m)]
    return x.iloc[0] if len(x) else None


def verdict(v, lang):
    a, b = row(v, 'R3_PETMRI'), row(v, 'R3_PETCT')
    pos = a.median_offdiag_r > 0.1 and a.frac_positive > 0.75
    near0 = abs(a.median_offdiag_r) < 0.1
    corr = [(x.spearman > 0 and x.p_qap < 0.05) for x in (a, b)]
    if pos and any(corr):
        return ('Measurement-noise correlations were predominantly positive and their organ-pair structure corresponded to R3 '
                f"({'PET/MRI' if corr[0] else ''}{' and ' if all(corr) else ''}{'PET/CT' if corr[1] else ''}); "
                'part of the R3 residual co-ageing could therefore arise from shared measurement variation.') if lang == 'en' else \
            ('测量噪声相关以正相关为主，且其器官对结构与 R3 对应' f"（{'PET/MRI' if corr[0] else ''}{'、' if all(corr) else ''}{'PET/CT' if corr[1] else ''}）；"
             'R3 残差联动的一部分可能来自共享的测量变异。')
    if pos and not any(corr):
        return ('Measurement-noise correlations were predominantly positive (a shared, global component), but their organ-pair structure did not '
                'correspond to R3 (QAP P ≥ 0.05). A global positive noise component could still inflate the overall level of R3 correlations, '
                'although it does not reproduce their pattern.') if lang == 'en' else \
            ('测量噪声相关以正相关为主（存在共享的全局成分），但其器官对结构与 R3 不对应（QAP P ≥ 0.05）。全局正噪声成分仍可能抬高 R3 相关的整体水平，'
             '但不能复现其结构。')
    if near0 and not any(corr):
        return ('Measurement-noise correlations were close to zero and their structure did not correspond to R3; this supports R3 not being a '
                'measurement artefact.') if lang == 'en' else '测量噪声相关接近 0，且结构与 R3 不对应；支持 R3 不是测量伪影。'
    if any(corr):
        return ('Noise-correlation structure corresponded to R3 (positive Spearman, QAP P < 0.05) although off-diagonal noise correlations were not '
                'uniformly positive; a measurement contribution to R3 cannot be excluded.') if lang == 'en' else \
            '噪声相关结构与 R3 对应（Spearman 为正、QAP P < 0.05），尽管非对角噪声相关并非普遍为正；不能排除测量对 R3 的贡献。'
    return ('Noise correlations were neither near zero nor predominantly positive, and their structure did not correspond to R3; the result is '
            'inconclusive by the pre-specified rule.') if lang == 'en' else '噪声相关既不接近 0 也非普遍为正，结构与 R3 不对应；按预设规则无法定论。'


def organ_tab(df, cols=('ICC21', 'ICC21_boot_low', 'ICC21_boot_high', 'wSD', 'MDC95')):
    t = df.set_index('measure').reindex(NAMES)
    lines = ['| Organ | n | ICC(2,1) [95% bootstrap CI] | wSD | MDC95 |', '|---|---|---|---|---|']
    for nm, r in t.iterrows():
        lines.append(f"| {DISPLAY[nm]} | {int(r.n)} | {f2(r.ICC21)} [{f2(r.ICC21_boot_low)}, {f2(r.ICC21_boot_high)}] | {f3(r.wSD)} | {f3(r.MDC95)} |")
    return '\n'.join(lines)


def ss_tab():
    lines = ['| Δ (projection units) | 80% power | 90% power |', '|---|---|---|']
    for lab, g in ss.groupby('delta_label', sort=False):
        lines.append(f"| {lab} | {int(g[g.power == .8].n_per_arm.iloc[0])} | {int(g[g.power == .9].n_per_arm.iloc[0])} |")
    return '\n'.join(lines)


def noise_tab():
    lines = ['| Organ score variant | n | median off-diag r | % positive | ρ vs R3 PET/MRI (QAP P) | ρ vs R3 PET/CT (QAP P) |', '|---|---|---|---|---|---|']
    for v in ['PETCT_ref', 'PETCT_ref_globalnorm', 'LOO', 'LOO_globalnorm']:
        a, b = row(v, 'R3_PETMRI'), row(v, 'R3_PETCT')
        lines.append(f"| {v} | {int(a.n)} | {f2(a.median_offdiag_r)} | {100 * a.frac_positive:.0f}% | {f2(a.spearman)} ({fp(a.p_qap)}) | {f2(b.spearman)} ({fp(b.p_qap)}) |")
    return '\n'.join(lines)


excl = incl[~incl.main_analysis]
excl_txt = 'none' if excl.empty else '; '.join(f'{r.PID} ({r.reason})' for r in excl.itertuples())
small = qc[(qc.status != 'ok')] if 'status' in qc else qc.iloc[:0]
tiny = qc[(qc.status == 'ok') & (qc.n_raw < 200)][['PID', 'session', 'roi', 'n_raw', 'volume_ml']]
gm = R['global_median']
gcv = R['global_median_compressed_vs_voxel']
lin_txt = ''
if lin is not None:
    d_ = lin[lin['mode'] == 'determinism']
    l_ = lin[lin['mode'] == 'linearity']
    lin_txt = (f"Determinism: {len(d_)} organ compressions (2 participants × 2 sessions) re-run, bitwise identical: {bool(d_.identical_bitwise.all())}. "
               f"Scale linearity (SUV/global median, 1 participant × 2 sessions, {len(l_)} organs): {int(l_.identical_bitwise.sum())} bitwise identical; "
               f"others differ only through floating-point tie order, max ED between recompressed and linearly rescaled distributions = {l_.ed_between_versions.max():.1e}.")
ip = sc[['delta_uptake_min', 'delta_dose_MBq', 'delta_weight_kg', 'interval_scan_d']].describe().T
att_s = att.groupby('R3').agg(nund=('flag', lambda x: int((x == 'ICC<=0: undefined').sum())), ngt1=('flag', lambda x: int((x == '>1: exceeds bound').sum())),
                              med=('r_corrected', 'median'), medobs=('r_obs', 'median'))
dgo = gl[gl.variant == 'PETCT_ref']
dgo_n = gl[gl.variant == 'PETCT_ref_globalnorm']
nsig_g = int((dgo.pearson_p < .05).sum())
bias_s = f"{f3(s['bias'])} [{f3(s['bias_low'])}, {f3(s['bias_high'])}], paired t P = {fp(s['p_paired_t'])}"
od_med_auc = od.AUC_self_vs_other.median()

# ------------------------------------------------------------------ English results
en = f"""# R1 — Test–retest reliability of individualized metabolic connectomes (QUADRA_HC)

Run: `{RUN}` (config hash `{config_hash()}`). Reliability type: **{TYPE_EN}**. All numbers below are in the units stated; nothing is converted to years.

## Cohort and design
- {R['n_subjects_total']} participants with Test and Retest scans; {R['n_main']} had complete 15-node networks in both sessions and form the primary edge/projection analysis. Excluded from the primary analysis: {excl_txt}.
- Test–Retest interval (provider column 'Scan [d]', interpreted as interval): median {ip.loc['interval_scan_d', '50%']:.0f} d (range {ip.loc['interval_scan_d', 'min']:.0f}–{ip.loc['interval_scan_d', 'max']:.0f}). Separate injections (distinct injected activity and uptake time per session). Retest − Test: uptake time median {ip.loc['delta_uptake_min', '50%']:.1f} min (range {ip.loc['delta_uptake_min', 'min']:.1f} to {ip.loc['delta_uptake_min', 'max']:.1f}); injected activity median {ip.loc['delta_dose_MBq', '50%']:.1f} MBq (range {ip.loc['delta_dose_MBq', 'min']:.1f} to {ip.loc['delta_dose_MBq', 'max']:.1f}); weight median {ip.loc['delta_weight_kg', '50%']:.1f} kg (range {ip.loc['delta_weight_kg', 'min']:.1f} to {ip.loc['delta_weight_kg', 'max']:.1f}).
- Scan dates/times, scanner model, reconstruction parameters and blood glucose are not recorded in the locally available files (NIfTI only, no DICOM headers).

## Edge-level reliability (primary, W = exp(−D), 105 edges)
- ICC(2,1): median {f2(eW['median'])} (IQR {f2(eW['q25'])}–{f2(eW['q75'])}; range {f2(eW['min'])}–{f2(eW['max'])}). ICC(3,1) median {f2(eW['ICC31_median'])}.
- Koo & Li by point estimate: {cats(eW, 'point_')}. By lower 95% bootstrap bound: {cats(eW, 'bootlower_')}. By lower F-based bound: {cats(eW, 'Flower_')}.
- Systematic Test–Retest bias: {eW['n_bias_q05_t']} / 105 edges with BH q < 0.05 (paired t), {eW['n_bias_q05_wilcoxon']} / 105 (Wilcoxon). |d| associated with the mean (Spearman P < 0.05, uncorrected) in {eW['n_hetero_p05']} edges.
- D (supplementary): median ICC(2,1) {f2(eD['median'])} (IQR {f2(eD['q25'])}–{f2(eD['q75'])}); {eD['n_bias_q05_t']} edges with BH q < 0.05 for bias.

## Comparators (conventional measures)
- Organ SUVmean (15 organs, n = {int(rS.n.iloc[0])}): median ICC(2,1) {f2(R['organ_SUVmean']['median'])} (IQR {f2(R['organ_SUVmean']['q25'])}–{f2(R['organ_SUVmean']['q75'])}).
- Organ volume: median ICC(2,1) {f2(R['organ_volume']['median'])} (IQR {f2(R['organ_volume']['q25'])}–{f2(R['organ_volume']['q75'])}).
- Mean-only edges |ΔSUVmean| (105): median ICC(2,1) {f2(R['edge_meanSUVdiff']['median'])} (IQR {f2(R['edge_meanSUVdiff']['q25'])}–{f2(R['edge_meanSUVdiff']['q75'])}).

## Projection onto the frozen ageing axis s (primary for MDC)
- s = Σ_e A_e·W_e/σ_e with the R5-frozen PET/MRI axis A and discovery σ (no reference subtraction). Units: discovery edge-SD projection units (same coordinate as R5 c).
- ICC(2,1) = {f3(s['ICC21'])} (bootstrap 95% CI {f3(s['ICC21_boot_low'])}–{f3(s['ICC21_boot_high'])}; F-based {f3(s['ICC21_F_low'])}–{f3(s['ICC21_F_high'])}); ICC(3,1) = {f3(s['ICC31'])}; Koo & Li category: {kl(s['ICC21'])}.
- wSD = {f3(s['wSD'])} (95% CI {f3(s['wSD_boot_low'])}–{f3(s['wSD_boot_high'])}); MDC95 = {f3(s['MDC95'])} (95% CI {f3(s['MDC95_boot_low'])}–{f3(s['MDC95_boot_high'])}).
- Scale-free: wSD / between-subject SD (variance component) = {f2(s['wSD_over_between_SD'])}; wSD / SD of Test s = {f2(s['wSD_over_SD_Test'])}.
- Bias (Retest − Test) = {bias_s}; Bland–Altman 95% limits {f3(s['LoA_low'])} to {f3(s['LoA_high'])}.
- R5 PET/CT c (projection per 5 kg/m² BMI) = {f3(R['R5_c_PETCT'])}; MDC95 / c = {f2(R['MDC95_over_c_PETCT'])} (scale reference only; not an 'equivalent BMI').
- The MDC is expressed in discovery-cohort σ units; because the test–retest cohort used a different scanner and segmentation pipeline from the discovery cohort, transfer to other platforms is approximate.

### Sample size (lower bound; excludes between-person variability of true change)
{ss_tab()}

## Organ scores (mean energy distance to young reference)
Primary: PET/CT young reference (age < 45, n = 88, fixed for both sessions). Median ICC(2,1) across 15 organs {f2(R['organ_score_ref']['median'])} (IQR {f2(R['organ_score_ref']['q25'])}–{f2(R['organ_score_ref']['q75'])}); Koo & Li: {cats(R['organ_score_ref'], 'point_')}.

{organ_tab(rSC)}

Secondary (leave-one-out within-session typicality, no external reference): median ICC(2,1) {f2(R['organ_score_loo']['median'])} (IQR {f2(R['organ_score_loo']['q25'])}–{f2(R['organ_score_loo']['q75'])}).

{organ_tab(rLO)}

## Individual specificity
- Fingerprinting (n = {fpz['n']}): identification Test→Retest {100 * fpz['id_rate_test_to_retest']:.1f}% (permutation P = {fp(fpz['p_id_test_to_retest'])}), Retest→Test {100 * fpz['id_rate_retest_to_test']:.1f}% (P = {fp(fpz['p_id_retest_to_test'])}); chance ≈ {100 / fpz['n']:.1f}%. Idiff = {f2(fpz['Idiff'])} (null mean {f2(fpz['null_Idiff_mean'])}, P = {fp(fpz['p_Idiff'])}); mean self r {f3(fpz['mean_self_r'])}, mean other r {f3(fpz['mean_other_r'])}.
- Organ distribution reproducibility: median across organs of AUC(self < other) = {f2(od_med_auc)}; per-organ values in `05_derived_scores/organ_distribution_reproducibility.csv`.

## Measurement-noise structure versus R3
Δ = organ score(Retest) − organ score(Test), correlated across participants.

{noise_tab()}

- Pre-specified interpretation (raw SUV, PET/CT reference): {verdict('PETCT_ref', 'en')}
- After global-median normalisation: {verdict('PETCT_ref_globalnorm', 'en')}
- Global uptake scale: whole-body (15-ROI union) SUV median ICC(2,1) = {f2(gm['ICC21'])}, bias = {f3(gm['bias'])} (paired t P = {fp(gm['p_paired_t'])}). Δ global median correlated with Δ organ score with median Pearson r = {f2(dgo.pearson_r.median())} across organs (P < 0.05 in {nsig_g}/15); after normalisation median r = {f2(dgo_n.pearson_r.median())}.
- Reference normalisation used the compressed-domain weighted median (PET/CT voxels unavailable); in QUADRA, compressed/voxel median ratio median {f3(gcv['median_ratio'])} (range {f3(gcv['min_ratio'])}–{f3(gcv['max_ratio'])}).
- Attenuation correction of R3 using organ-score ICC(2,1) (PET/CT reference): PET/MRI median r {f2(att_s.loc['R3_PETMRI', 'medobs'])} → {f2(att_s.loc['R3_PETMRI', 'med'])} ({att_s.loc['R3_PETMRI', 'ngt1']} edges > 1, {att_s.loc['R3_PETMRI', 'nund']} undefined); PET/CT median r {f2(att_s.loc['R3_PETCT', 'medobs'])} → {f2(att_s.loc['R3_PETCT', 'med'])} ({att_s.loc['R3_PETCT', 'ngt1']} > 1, {att_s.loc['R3_PETCT', 'nund']} undefined). Values > 1 are reported as is. ICCs come from a different scanner/population; the correction is approximate.
- Exploratory associations of Δ uptake time, Δ dose and Δ weight with Δ s / Δ organ scores: `06_noise_structure/exploratory_condition_associations.csv` (descriptive only; {int((ex.p < .05).sum())} of {len(ex)} uncorrected P < 0.05).

## Technical QC
- {lin_txt}
- ROIs below 200 voxels (retained per frozen ≥ {MIN_VOXELS}-voxel rule): {len(tiny)} organ-sessions ({', '.join(sorted(set(tiny.roi)))}).
- Visceral adipose tissue (TotalSegmentator 'torso_fat') SUVmean is high in lean participants (identical to provider extraction table); interpreted as segmentation/partial-volume property, retained.

## Limitations
- Reliability type is {TYPE_EN}; it includes day-to-day biology, injection/uptake differences, segmentation and acquisition noise; it does not isolate any one source.
- n = {R['n_main']} healthy volunteers on one platform; ICC depends on between-subject spread of this cohort.
- Scanner, reconstruction parameters, scan dates and glucose not available locally; uptake-time and dose differences are described only.
- The test–retest platform differs from the discovery (PET/MRI) and validation (PET/CT) cohorts; MDC and attenuation corrections transfer approximately.
- Whole vertebrae are not marrow; 'Visceral adipose tissue' is the TotalSegmentator torso_fat compartment.
- These results describe reliability under this test–retest design only; they do not establish the network as a validated biomarker.
"""
(O / 'R1_results_en.md').write_text(en)

# ------------------------------------------------------------------ Chinese results
zh = f"""# R1 个体化代谢连接组的重测信度（QUADRA_HC）

运行目录：`{RUN}`（配置哈希 `{config_hash()}`）。信度类型：**{TYPE_ZH}**。所有数值均以所述单位报告，未换算成"年"。

## 队列与设计
- 共 {R['n_subjects_total']} 人有 Test/Retest；{R['n_main']} 人两次均有完整 15 节点网络，进入主分析。主分析排除：{excl_txt if excl_txt != 'none' else '无'}。
- 两次间隔（表头 'Scan [d]'，按间隔天数解释）：中位 {ip.loc['interval_scan_d', '50%']:.0f} 天（{ip.loc['interval_scan_d', 'min']:.0f}–{ip.loc['interval_scan_d', 'max']:.0f}）。两次各自注射（剂量与摄取时间分别记录）。Retest − Test：摄取时间中位 {ip.loc['delta_uptake_min', '50%']:.1f} min（{ip.loc['delta_uptake_min', 'min']:.1f} 至 {ip.loc['delta_uptake_min', 'max']:.1f}），注射剂量中位 {ip.loc['delta_dose_MBq', '50%']:.1f} MBq（{ip.loc['delta_dose_MBq', 'min']:.1f} 至 {ip.loc['delta_dose_MBq', 'max']:.1f}），体重中位 {ip.loc['delta_weight_kg', '50%']:.1f} kg（{ip.loc['delta_weight_kg', 'min']:.1f} 至 {ip.loc['delta_weight_kg', 'max']:.1f}）。
- 本地文件仅含 NIfTI，无 DICOM 表头：扫描日期/时间、扫描仪型号、重建参数、血糖均不可得。

## 边层面信度（主要；W = exp(−D)，105 条边）
- ICC(2,1) 中位数 {f2(eW['median'])}（IQR {f2(eW['q25'])}–{f2(eW['q75'])}；范围 {f2(eW['min'])}–{f2(eW['max'])}）；ICC(3,1) 中位数 {f2(eW['ICC31_median'])}。
- Koo & Li（点估计）：{cats_zh(eW, 'point_')}；按 bootstrap CI 下界：{cats_zh(eW, 'bootlower_')}；按 F 分布 CI 下界：{cats_zh(eW, 'Flower_')}。
- 系统偏差：{eW['n_bias_q05_t']}/105 条边 BH q < 0.05（配对 t），{eW['n_bias_q05_wilcoxon']}/105（Wilcoxon）。异方差（|d| 与均值 Spearman P < 0.05，未校正）{eW['n_hetero_p05']} 条。
- D（补充）：ICC(2,1) 中位数 {f2(eD['median'])}（IQR {f2(eD['q25'])}–{f2(eD['q75'])}）。

## 常规指标对照
- 器官 SUVmean：ICC(2,1) 中位数 {f2(R['organ_SUVmean']['median'])}（IQR {f2(R['organ_SUVmean']['q25'])}–{f2(R['organ_SUVmean']['q75'])}）；器官体积：{f2(R['organ_volume']['median'])}（IQR {f2(R['organ_volume']['q25'])}–{f2(R['organ_volume']['q75'])}）。
- 只用均值的边 |ΔSUVmean|：ICC(2,1) 中位数 {f2(R['edge_meanSUVdiff']['median'])}（IQR {f2(R['edge_meanSUVdiff']['q25'])}–{f2(R['edge_meanSUVdiff']['q75'])}）。

## 衰老方向投影 s（主要，用于 MDC）
- s = Σ A_e·W_e/σ_e（R5 冻结 A 与发现队列 σ，不减参考均值）；单位为发现队列边 SD 坐标中的投影单位，与 R5 的 c 同一坐标。
- ICC(2,1) = {f3(s['ICC21'])}（bootstrap 95% CI {f3(s['ICC21_boot_low'])}–{f3(s['ICC21_boot_high'])}；F 分布 {f3(s['ICC21_F_low'])}–{f3(s['ICC21_F_high'])}），ICC(3,1) = {f3(s['ICC31'])}，Koo & Li：{KL_ZH.get(kl(s['ICC21']), kl(s['ICC21']))}。
- wSD = {f3(s['wSD'])}（{f3(s['wSD_boot_low'])}–{f3(s['wSD_boot_high'])}）；MDC95 = {f3(s['MDC95'])}（{f3(s['MDC95_boot_low'])}–{f3(s['MDC95_boot_high'])}）。
- 与尺度无关：wSD / 受试者间 SD（方差分量）= {f2(s['wSD_over_between_SD'])}；wSD / Test s 的 SD = {f2(s['wSD_over_SD_Test'])}。
- 偏差（Retest − Test）= {bias_s}；一致性界限 {f3(s['LoA_low'])} 至 {f3(s['LoA_high'])}。
- R5 PET/CT c（每 5 kg/m² BMI 的投影）= {f3(R['R5_c_PETCT'])}；MDC95 / c = {f2(R['MDC95_over_c_PETCT'])}（仅作尺度参照，不解释为"相当于多少 BMI"）。
- 重测队列与发现队列的扫描仪和分割不同，发现队列 σ 下的 MDC 只能近似迁移到其他平台。

### 样本量参考（下限，未包含真实变化的个体差异）
{ss_tab()}

## 器官分数
主参考（PET/CT 年轻参考组 age < 45，n = 88，两次扫描同一参考）：15 个器官 ICC(2,1) 中位数 {f2(R['organ_score_ref']['median'])}（IQR {f2(R['organ_score_ref']['q25'])}–{f2(R['organ_score_ref']['q75'])}）；Koo & Li：{cats_zh(R['organ_score_ref'], 'point_')}。补充（留一法组内典型性）：中位数 {f2(R['organ_score_loo']['median'])}（IQR {f2(R['organ_score_loo']['q25'])}–{f2(R['organ_score_loo']['q75'])}）。逐器官见英文报告表格与 `05_derived_scores/`。

## 个体特异性
- 网络指纹（n = {fpz['n']}）：Test→Retest 识别率 {100 * fpz['id_rate_test_to_retest']:.1f}%（置换 P = {fp(fpz['p_id_test_to_retest'])}），Retest→Test {100 * fpz['id_rate_retest_to_test']:.1f}%（P = {fp(fpz['p_id_retest_to_test'])}），机会水平约 {100 / fpz['n']:.1f}%；Idiff = {f2(fpz['Idiff'])}（P = {fp(fpz['p_Idiff'])}）。
- 器官分布可重复性：各器官"自身 < 他人"AUC 的中位数 {f2(od_med_auc)}。

## 测量噪声结构与 R3
{noise_tab()}

- 预设解释规则（原始 SUV，PET/CT 参考）：{verdict('PETCT_ref', 'zh')}
- 全局中位数标化后：{verdict('PETCT_ref_globalnorm', 'zh')}
- 全身（15 ROI 并集）SUV 中位数 ICC(2,1) = {f2(gm['ICC21'])}，偏差 {f3(gm['bias'])}（配对 t P = {fp(gm['p_paired_t'])}）。Δ全局中位数与各器官 Δ 分数的 Pearson r 中位数 {f2(dgo.pearson_r.median())}（{nsig_g}/15 个 P < 0.05）；标化后 {f2(dgo_n.pearson_r.median())}。
- 衰减校正：PET/MRI R3 中位 r {f2(att_s.loc['R3_PETMRI', 'medobs'])} → {f2(att_s.loc['R3_PETMRI', 'med'])}（{att_s.loc['R3_PETMRI', 'ngt1']} 条 > 1，{att_s.loc['R3_PETMRI', 'nund']} 条无定义）；PET/CT {f2(att_s.loc['R3_PETCT', 'medobs'])} → {f2(att_s.loc['R3_PETCT', 'med'])}（{att_s.loc['R3_PETCT', 'ngt1']} 条 > 1）。> 1 的结果如实标出；ICC 来自不同扫描仪与人群，仅为近似。

## 局限
- 信度类型为{TYPE_ZH}，包含日间生物学变异、注射与摄取差异、分割与采集噪声，无法分离各来源。
- n = {R['n_main']} 名健康志愿者、单一平台；ICC 依赖本队列的受试者间离散度。
- 扫描仪、重建参数、扫描日期与血糖本地不可得。
- 重测平台与发现/验证队列不同，MDC 与衰减校正只能近似迁移。
- 椎体为整椎体而非骨髓；"内脏脂肪"为 TotalSegmentator torso_fat 分区。
- 以上仅说明"在该重测设计下的信度为……"，不证明网络是稳定的生物标志物。
"""
(O / 'R1_results_zh.md').write_text(zh)

# ------------------------------------------------------------------ Methods
methods = f"""# Methods — Test–retest reliability (R1)

**Cohort and design.** We analysed the QUADRA_HC cohort of {R['n_subjects_total']} healthy volunteers, each scanned twice with [18F]FDG whole-body PET/CT (Test and Retest). Each session used a separate injection (separately recorded injected activity and uptake time) on a different day (Test–Retest interval median {ip.loc['interval_scan_d', '50%']:.0f} days, range {ip.loc['interval_scan_d', 'min']:.0f}–{ip.loc['interval_scan_d', 'max']:.0f}); reliability is therefore reported as test–retest reproducibility, which includes day-to-day biological variation, injection and uptake differences, segmentation and acquisition noise. Scanner reconstruction parameters, scan times and blood glucose were not available in the analysed files; glucose was not used.

**Image processing.** PET images were provided in body-weight SUV (SUVbw) and were not rescaled. Organs and tissues were segmented on the CT with TotalSegmentator (total and tissue_types tasks) and resampled by nearest neighbour to the PET grid; the label scheme was verified on every session by label sets, volumes and centroid positions. Fifteen nodes were defined exactly as in the PET/CT validation cohort (brain, spleen, kidneys, liver, stomach, pancreas, adrenal glands, lungs, thyroid, intestine, heart, subcutaneous adipose tissue, visceral adipose tissue [TotalSegmentator torso fat], skeletal muscle, vertebrae). ROIs with fewer than {MIN_VOXELS} voxels were treated as missing. For every participant, session and organ, voxel SUV values and positions were compressed to K = 4000 weighted representative points with the frozen discovery-cohort algorithm (unchanged parameters), with exact conservation of voxel mass and mean SUV verified for every organ. Inter-organ distance was the weighted energy distance D = 2E|X−Y| − E|X−X′| − E|Y−Y′| between the compressed SUV distributions (the square of SciPy energy_distance), and connectivity W = exp(−D) with a zero diagonal, giving 105 edges. Repeating the compression for two participants × two sessions reproduced all outputs bitwise.

**Derived scores.** The projection onto the frozen ageing axis was s = Σ_e A_e W_e/σ_e, where A is the unit-norm PET/MRI ageing direction and σ_e the discovery-cohort SD of each edge (both frozen in R5); no reference mean was subtracted because it cancels in test–retest differences. Organ scores were the exact mean of individual energy distances between a participant's organ distribution and the same organ of each member of the fixed PET/CT young reference group (age < 45 years, n = 88), identical to the definition used for residual co-ageing (R3). A reference-free secondary score was the leave-one-out mean energy distance to all other participants in the same session.

**Reliability statistics.** The participant was the unit of analysis. For each measure we computed ICC(2,1) (two-way random effects, absolute agreement, single measurement; primary) and ICC(3,1) (consistency), with 95% confidence intervals from a participant-level bootstrap (B = 2000, seed 20261111, resampling participants with both sessions) and from the F distribution (McGraw & Wong). Within-subject SD was wSD = √(Σd²/2n) with d = Retest − Test, and the minimal detectable change MDC95 = 1.96 × √2 × wSD. Systematic bias was assessed by the mean difference with t-based 95% CI, paired t and Wilcoxon tests (Benjamini–Hochberg across the 105 edges), and Bland–Altman limits of agreement; heteroscedasticity was examined by the Spearman correlation of |d| with the pair mean. ICCs were categorised after Koo & Li (2016) using both point estimates and lower confidence bounds. As comparators we computed the same statistics for organ SUVmean, organ volume and 105 mean-only edges |SUVmean_i − SUVmean_j|.

**Individual specificity.** For connectome fingerprinting, each W edge was z-standardised across participants within session and Pearson correlations were computed between every Test and every Retest network; we report the identification rate in both directions and the differential identifiability Idiff = (mean self-correlation − mean other-correlation) × 100, with null distributions from 4,999 permutations of Retest labels. For each organ we compared the energy distance between a participant's Test and Retest distributions with that to other participants' Retest distributions (AUC).

**Measurement-noise structure.** Session differences in organ scores were correlated across participants (Pearson; Spearman supplementary) to obtain a 15 × 15 measurement-noise correlation matrix, which was compared with the PET/MRI R3 residual co-ageing matrix and its PET/CT replication by the Spearman correlation of the 105 off-diagonal elements, with significance from 4,999 synchronous organ-label permutations (QAP). To assess the contribution of global uptake scale, the analysis was repeated after dividing each session's SUV by its whole-body median (union of the 15 ROIs); because the compression is scale-equivariant (verified numerically: maximum energy distance between recompressed and rescaled representations {lin['ed_between_versions'].max() if lin is not None else float('nan'):.1e}), this was implemented by rescaling the compressed representations, and reference participants were normalised by the weighted median of their compressed representations. R3 correlations were corrected for attenuation with r/√(ICC_i ICC_j) using organ-score ICC(2,1); values exceeding 1 were reported as such.

**Sample size.** For a two-arm parallel design comparing change in s (α = 0.05 two-sided, power 80% and 90%), n per arm = 2(z₁₋α/₂ + z₁₋β)² σΔ²/Δ² with σΔ² = 2·wSD², a lower bound that ignores between-person variability in true change.

**Software.** Image processing and statistics were performed in Python 3.10 (NumPy, SciPy, nibabel, pandas); figures were produced in R 4.5 (ggplot2, patchwork).
"""
(O / 'R1_methods_en.md').write_text(methods)

legends = f"""# Figure legends — R1

All panels: QUADRA_HC, {TYPE_EN}. n = {R['n_main']} participants with complete networks in both sessions unless stated.

**Figure R1-a. Edge-level reliability matrix.** Lower triangle: ICC(2,1) (two-way random, absolute agreement) of W = exp(−D) for each of 105 organ pairs; values printed (negative ICCs shown in the lightest colour with their value). Upper triangle: within-subject SD (wSD) of W (unitless, 0–1). Organs ordered as in the R3 residual co-ageing heatmap.

**Figure R1-b. Distribution of ICC(2,1) across measures.** Each point is one measure ranked by ICC(2,1), with 95% participant-bootstrap CI (B = 2000). Left, 105 energy-distance edges (W); middle, 105 mean-only edges |ΔSUVmean|; right, 15 organ SUVmean values. Background bands: Koo & Li categories. Dashed line: median.

**Figure R1-c. Reliability of the projection onto the frozen ageing axis.** s = Σ A_e W_e/σ_e (discovery edge-SD projection units; same coordinate as R5 c; not years). Left: Test versus Retest (dashed identity line). Right: Bland–Altman plot with bias (solid), 95% limits of agreement (dashed) and ±MDC95 (dotted, shaded).

**Figure R1-d. Connectome fingerprinting.** Pearson correlations between each participant's Test network (rows) and every Retest network (columns) after within-session z-standardisation of the 105 W edges; outlined diagonal = same participant. Identification rates and Idiff with permutation P (4,999 permutations).

**Figure R1-e. Measurement-noise correlation versus R3 residual co-ageing.** Noise correlation = Pearson correlation across participants of Retest − Test differences in organ scores (mean energy distance to the PET/CT young reference). Top row: raw SUV; bottom row: after dividing each session by its whole-body median SUV. Middle: R3 PET/MRI and PET/CT residual co-ageing matrices. Right: the 105 off-diagonal elements, with Spearman ρ and QAP P (4,999 synchronous organ-label permutations).

**Supplementary Figure S1.** Scan-condition distributions (Test–Retest interval, Retest − Test differences in uptake time, injected activity and body weight).
**Supplementary Figure S2.** Bland–Altman plots of organ SUVmean (SUVbw).
**Supplementary Figure S3.** Bland–Altman plots of organ volume (mL).
**Supplementary Figure S4.** Organ-score ICC(2,1) with 95% bootstrap CI for the PET/CT young reference, leave-one-out typicality, and global-median-normalised PET/CT reference definitions.
**Supplementary Figure S5.** Participants per arm (lower bound) to detect between-arm differences in change of s.
**Supplementary Figure S6.** Edge ICC(2,1) for W versus D.
"""
(O / 'R1_figure_legend_en.md').write_text(legends)

# ------------------------------------------------------------------ acceptance report
figs = sorted(p.name for p in (RUN / '07_figures').glob('*.pdf'))
srcs = sorted(p.name for p in (RUN / '08_source_data').glob('*.csv'))
excl_org = []
for r in incl.itertuples():
    for s_ in SESSIONS:
        m_ = getattr(r, f'missing_organs_{s_}')
        if isinstance(m_, str) and m_:
            excl_org.append(f'{r.PID} {s_}: {m_}')
acc = f"""# R1 验收报告

运行：`{RUN}`；配置哈希 `{config_hash()}`；生成时间 {pd.Timestamp.now():%Y-%m-%d %H:%M}。

## 逐条对照
| Prompt 条目 | 状态 | 说明 |
|---|---|---|
| §0.2 上游只读、产物仅写入 R1_test_retest | 完成 | 所有写操作位于 `{R1}`；Python 设置 dont_write_bytecode，未在上游目录生成缓存 |
| §0.3 冻结压缩/距离（ALGO、compress、distribution、ed_sorted，K=4000） | 完成 | 直接导入 `spatial_k4000.py`（sha256 记录于 01_inputs/locked_config.json） |
| §0.4 15 节点与显示名 | 完成 | torso_fat 显示为 Visceral adipose tissue；vertebrae 显示为 Vertebrae |
| §0.5 不换算成年 | 完成 | 全部以 SD/投影单位报告 |
| §0.6 不用 MAS/NAB/KDE 指标 | 完成 | 未计算 |
| §0.7 血糖 | 不可得 | Demographics 表无血糖；未调整、未筛选 |
| §0.8 R 作图、矢量 PDF | 完成 | {len(figs)} 个 PDF（cairo_pdf，Arial 嵌入）；QA 位图只在临时目录 |
| §1 数据定位 | 完成 | PET：`Imaging Data/<PID>/<ses>/<PID>_<ses>_PT-SUV.nii.gz`；分割：seg/；扫描条件：Demographics (All).xlsx；R5：runs/5cd2063a451c；R3：coaging_246be65e8a64（两次运行数值一致，此版本代码哈希与当前代码一致，且被 PET/CT 统计引用）；PET/CT R3：05_coaging/validation_coaging_edges.csv；年轻参考 88 人缓存哈希见 01_inputs |
| §2 扫描条件审计 | 部分完成 | 剂量、摄取时间、体重、间隔已汇总（00_QC/scan_conditions.csv）；扫描日期/时间、扫描仪、重建参数、PET 单位表头**本地不可得**（无 DICOM）；单位按文件名 PT-SUV 及提供方脚本注释"already SUV-scaled"认定 |
| §2 信度命名 | 完成 | 不同日、各自注射 → 重测再现性 |
| §3.1 受试者清单 | 完成 | {R['n_subjects_total']} 人；主分析 {R['n_main']} 人 |
| §3.2 标签方案证明 | 完成 | 96/96 会话通过 TotalSegmentator v2 规则（体积、左右侧、头尾顺序），MOOSE 方案 0/96 通过；见 00_QC/label_scheme_* |
| §3.3 网格 | 完成 | 96/96 会话 PET_*_seg 与 PET 网格一致（atol 1e-4），未重采样 |
| §3.4 SUV | 完成（有前提） | PET 已为 SUVbw，SUV_ratio = 1，未二次乘系数；无法从表头核验衰减校正细节 |
| §3.5 ROI QC | 完成 | 00_QC/roi_qc_all.csv；<200 体素的 ROI {len(tiny)} 个（保留，规则为 ≥{MIN_VOXELS}） |
| §3.6 压缩守恒、D/W | 完成 | 每器官检验 Σw 与均值守恒 |
| §3.7 确定性 | 完成 | {lin_txt} |
| §3.8 断点续跑 | 完成 | 每受试者×会话 complete.json 含输入 sha256 指纹 |
| §4.1 边层面信度 | 完成 | 04_reliability/edge_reliability_W.csv / _D.csv |
| §4.2 投影 s | 完成 | 05_derived_scores/s_reliability.csv |
| §4.3 器官分数（两种参考） | 完成 | 05_derived_scores/organ_score_reliability_*.csv |
| §4.4 常规指标对照 | 完成 | SUVmean、体积、均值差边 |
| §5 指纹与器官分布 | 完成 | fingerprint_*、organ_distribution_reproducibility.csv |
| §6.1–6.2 噪声相关与 R3 QAP | 完成 | 06_noise_structure/noise_vs_R3_comparison.csv |
| §6.3 全局摄取尺度 | 完成（偏离见下） | 线性缩放压缩表示（经验证）；参考组按压缩表示加权中位数标化 |
| §6.4 衰减校正 | 完成 | R3_attenuation_corrected.csv；>1 如实标出 |
| §6.5 探索性条件关联 | 完成 | 仅描述 |
| §7 样本量表 | 完成 | sample_size_s.csv |
| §8 图 | 完成 | {', '.join(figs)} |
| §9 报告 | 完成 | 本目录 |
| §10 后台运行 ≤12 核 | 完成 | run_all.sh，nohup；12 个影像进程，线程数=1 |

## 偏离及原因
1. 统计计算在 Python（NumPy/SciPy）中实现，R 仅用于作图；ICC 与 McGraw–Wong CI 自行实现（R452 环境无 irr/psych），公式见 02_stats.py。
2. §6.3 的标化采用"在已压缩表示上线性缩放"，而非重新压缩；数值验证见 00_QC/compression_determinism_linearity.csv。PET/CT 参考组无体素级全身中位数，故用其压缩表示（15 器官并集、体素权重）加权中位数标化；在 QUADRA 中压缩/体素中位数之比中位 {f3(gcv['median_ratio'])}（{f3(gcv['min_ratio'])}–{f3(gcv['max_ratio'])}）。
3. 'Scan [d]'（Difference 组）按 Test–Retest 间隔天数解释；表中无扫描日期，无法直接核验。
4. 器官分数 bootstrap 每器官使用种子 20261111 + 偏移（100+j、200+j、300+j），边与 s 使用种子 20261111。
5. wSD 按 Prompt 定义 √(Σd²/2n)，包含系统偏差成分。

## 排除与缺失
- 主分析排除的受试者：{excl_txt if excl_txt != 'none' else '无'}。
- 缺失器官（<{MIN_VOXELS} 体素）：{'; '.join(excl_org) if excl_org else '无'}。
- 小 ROI（保留）：{'; '.join(f'{r.PID} {r.session} {r.roi} ({int(r.n_raw)} vox, {r.volume_ml:.2f} mL)' for r in tiny.itertuples()) if len(tiny) else '无'}。

## 需要您确认的事项
1. PET 单位：仅依据文件名 `PT-SUV` 与提供方处理脚本注释认定为 SUVbw；如有原始 DICOM，可核验 Units/衰减校正/体重。
2. 'Scan [d]' 是否确为 Test–Retest 间隔天数。
3. 扫描仪与重建参数（推测为 Biograph Vision Quadra，未核验）。
4. Visceral adipose tissue（torso_fat）在偏瘦受试者 SUVmean 偏高（与提供方表一致），是否需要在正文中说明为分割/部分容积特性。
"""
(O / '验收报告.md').write_text(acc)
idx = pd.DataFrame(dict(file=srcs))
idx.to_csv(RUN / '08_source_data' / 'INDEX.csv', index=False)
print('reports written')
