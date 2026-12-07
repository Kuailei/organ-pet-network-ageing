"""Stage 05: reports (zh/en results, methods, legends, acceptance). Wording follows locked rules in CONFIG."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r3_common import *  # noqa
import numpy as np
import pandas as pd

O = RUN / '09_report'
met = pd.read_csv(RUN / '05_coaging' / 'variant_metrics.csv')
pcs = pd.read_csv(RUN / '06_pca' / 'pca_summary.csv')
cp = pd.read_csv(RUN / '05_coaging' / 'crossplatform_concordance.csv')
lvs = {co: pd.read_csv(RUN / '02_global_level' / f'level_gam_{co}_stats.csv') for co in COHORTS}
lvd = {co: pd.read_csv(RUN / '02_global_level' / f'global_level_{co}.csv') for co in COHORTS}
rep_s = json.loads((RUN / '01_reproduce_V0' / 'organ_score_reproduction_summary.json').read_text())
rep_r = pd.read_csv(RUN / '01_reproduce_V0' / 'residual_correlation_reproduction.csv')
rep_i = pd.read_csv(RUN / '01_reproduce_V0' / 'inference_reproduction.csv') if (RUN / '01_reproduce_V0' / 'inference_reproduction.csv').exists() else None
lock = json.loads((RUN / '00_QC' / 'locked_config.json').read_text())
nodes = pd.read_csv(RUN / '05_coaging' / 'organ_participation.csv')
f2 = lambda x: 'NA' if x is None or not np.isfinite(x) else f'{x:.2f}'
f3 = lambda x: 'NA' if x is None or not np.isfinite(x) else f'{x:.3f}'
fp = lambda p: 'NA' if p is None or not np.isfinite(p) else (f'{p:.1e}' if p < 0.001 else f'{p:.3f}')
VL = {'V0': 'V0 original SUV', 'V1': 'V1 SUV ÷ m_median (primary)', 'V2': 'V2 SUV ÷ m_mean', 'V3': 'V3 SUL',
      'V4': 'V4 GAM + log m_median', 'V5_V0': 'V5: V0 minus PC1', 'V5_V1': 'V5: V1 minus PC1'}


def M(co, v):
    return met[(met.cohort == co) & (met.variant == v)].iloc[0]


def classify(co):
    a = M(co, 'V1')
    c = dict(positive=a.median_r_boot_low > 0, structure=(a.spearman_vs_V0 > 0) and (a.qap_p_vs_V0 < .05),
             hub=max(a.rank_kidney, a.rank_liver, a.rank_pancreas) <= 5, replication=(a.crossplatform_rho > 0) and (a.crossplatform_qap_p < .05),
             retained_level=a.relative_median_vs_V0 >= .75)
    if c['positive'] and c['retained_level'] and c['structure'] and c['hub'] and c['replication']:
        k = 1
    elif c['positive'] and c['structure'] and not c['retained_level']:
        k = 2
    elif (not c['positive']) or (not c['structure']):
        k = 3
    else:
        k = 0
    return k, c


TXT = {1: ('Co-ageing is not produced by the global uptake scale; the core R3 conclusion holds.', '联动不是全局摄取尺度造成的，R3 核心结论成立。'),
       2: ('Co-ageing is weakened after removing the global level but its structure is retained: part reflects the global level, organ-specific co-ageing persists; report both versions.',
           '去掉全局水平后联动整体减弱，但结构保留：一部分来自全局水平，器官特异的联动仍然存在；正文报告两个版本。'),
       3: ('After removing the global level, co-ageing is near zero or its structure no longer corresponds: the "co-ageing" mainly reflects whole-body uptake level, and R3 should be rewritten as systemic deviation rather than inter-organ co-ageing.',
           '去掉全局水平后联动接近 0 或结构不再对应："联动"主要反映全身摄取水平，R3 需要改写为"全身性偏离"而非"器官间联动"。'),
       0: ('Mixed pattern not covered by a single category; criteria listed individually.', '结果为混合模式，不完全符合单一类别；各判据逐项列出。')}
CRIT = {'positive': ('V1 median r CI > 0', 'V1 中位 r 的 CI 下界 > 0'), 'structure': ('structure vs V0 (QAP P < 0.05)', '与 V0 结构对应（QAP P < 0.05）'),
        'hub': ('kidney/liver/pancreas in top 5', '肾/肝/胰腺均在参与度前 5'), 'replication': ('PET/MRI–PET/CT replication (QAP P < 0.05)', 'PET/MRI–PET/CT 重复（QAP P < 0.05）'),
        'retained_level': ('median r retained ≥ 75% of V0', '中位 r 保留 ≥ V0 的 75%')}


def vtab(co):
    L = ['| Variant | n | median r [95% CI] | IQR | range | r>0 | q<0.05 (+/−) | V/V0 | ρ vs V0 (QAP P) | kidney–liver r | top-3 organs | rank K/L/P | PET/MRI–PET/CT ρ (QAP P) | traj. ρ |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for v in COAGING_VARIANTS:
        a = M(co, v)
        L.append(f"| {VL[v]} | {a.n} | {f3(a.median_r)} [{f3(a.median_r_boot_low)}, {f3(a.median_r_boot_high)}] | {f2(a.q25)}–{f2(a.q75)} | {f2(a.min_r)}–{f2(a.max_r)} | "
                 f"{a.n_positive} | {a.n_q05} ({a.n_q05_positive}/{a.n_q05_negative}) | {f2(a.relative_median_vs_V0)} | {f2(a.spearman_vs_V0)} ({fp(a.qap_p_vs_V0)}) | "
                 f"{f2(a.kidney_liver_r)} | {a.top3.replace(';', ', ')} | {a.rank_kidney}/{a.rank_liver}/{a.rank_pancreas} | {f2(a.crossplatform_rho)} ({fp(a.crossplatform_qap_p)}) | {f2(a.trajectory_vs_residual_spearman)} |")
    return '\n'.join(L)


def level_txt(co, lang):
    s = lvs[co].set_index(['sample', 'outcome'])
    a = s.loc[('all', 'm_median')]
    b = s.loc[('nonreference', 'm_median')]
    d = lvd[co]
    if lang == 'en':
        return (f"{co}: m_median median {d.m_median.median():.3f} (IQR {d.m_median.quantile(.25):.3f}–{d.m_median.quantile(.75):.3f}); m_mean median {d.m_mean.median():.3f}; "
                f"Spearman(m_median, m_mean) = {d[['m_median', 'm_mean']].corr('spearman').iloc[0, 1]:.2f}. All subjects (n = {int(a.n)}): GAM age P = {fp(a.p_age)} (edf {a.edf_age:.1f}), "
                f"linear slope {a.linear_age_slope_per_10y:+.4f} SUV per 10 years (P = {fp(a.linear_age_p)}), Spearman with age {a.spearman_age:.2f}; male β = {a.beta_male:+.4f} (P = {fp(a.p_male)}); "
                f"BMI β = {a.beta_BMI:+.4f} per kg/m² (P = {fp(a.p_BMI)}), Spearman with BMI {a.spearman_BMI:.2f}. Non-reference (n = {int(b.n)}): GAM age P = {fp(b.p_age)}.")
    return (f"{co}：m_median 中位数 {d.m_median.median():.3f}（IQR {d.m_median.quantile(.25):.3f}–{d.m_median.quantile(.75):.3f}）；m_mean 中位数 {d.m_mean.median():.3f}；"
            f"二者 Spearman = {d[['m_median', 'm_mean']].corr('spearman').iloc[0, 1]:.2f}。全体（n = {int(a.n)}）：GAM 年龄 P = {fp(a.p_age)}（edf {a.edf_age:.1f}），"
            f"线性斜率 {a.linear_age_slope_per_10y:+.4f} SUV/10 年（P = {fp(a.linear_age_p)}），与年龄 Spearman {a.spearman_age:.2f}；男性 β = {a.beta_male:+.4f}（P = {fp(a.p_male)}）；"
            f"BMI β = {a.beta_BMI:+.4f}/(kg/m²)（P = {fp(a.p_BMI)}）。非参考队列（n = {int(b.n)}）：GAM 年龄 P = {fp(b.p_age)}。")


def pca_tab():
    L = ['| Cohort | Base | PC1 var % | PC2 var % | loadings >0 (/15) | all same sign | ρ(PC1, m_median) | ρ(PC1, age) | cos(loadings, signed V_PET) |', '|---|---|---|---|---|---|---|---|---|']
    for r in pcs.itertuples():
        L.append(f"| {r.cohort} | {r.variant[3:]} | {100 * r.pc1_var_fraction:.1f} | {100 * r.pc2_var_fraction:.1f} | {r.n_positive_loadings} | {r.all_same_sign} | "
                 f"{f2(r.spearman_pc1_m_median)} (P = {fp(r.p_pc1_m)}) | {f2(r.spearman_pc1_age)} (P = {fp(r.p_pc1_age)}) | {f2(r.cosine_loading_vs_signed_V_PET)} |")
    return '\n'.join(L)


cls = {co: classify(co) for co in COHORTS}
crit_en = lambda co: '; '.join(f"{CRIT[k][0]}: {'yes' if v else 'no'}" for k, v in cls[co][1].items())
crit_zh = lambda co: '；'.join(f"{CRIT[k][1]}：{'是' if v else '否'}" for k, v in cls[co][1].items())
consistent = {co: [v for v in ['V2', 'V3', 'V4', 'V5_V1'] if M(co, v).median_r_boot_low > 0] for co in COHORTS}
repro_en = '; '.join(f"{co}: organ scores max |Δ| = {v['max_abs_diff']:.2e} ({'pass' if v['passed'] else 'FAIL'})" for co, v in rep_s.items()) + '; ' + \
    '; '.join(f"{r.cohort}: residual r max |Δ| = {r.max_abs_diff_r:.2e} ({'pass' if r.passed else 'FAIL'})" for r in rep_r.itertuples())
if rep_i is not None:
    repro_en += '; ' + '; '.join(f"{r.cohort}: permutation P max |Δ| = {r.max_abs_diff_p:.2e}, CI low max |Δ| = {r.max_abs_diff_ci_low:.2e}, identical significance calls = {r.same_significant}" for r in rep_i.itertuples())
CAVEAT_EN = ('The global uptake level may itself be a genuine whole-body ageing-related signal; normalisation can remove part of the true signal. '
             'V1 is therefore a conservative estimate of organ-specific co-ageing, not the only estimate of true co-ageing; the relation of m to age is reported separately.')
CAVEAT_ZH = '全局水平本身可能是真实的全身性衰老信号，标化可能同时去掉一部分真实信号。因此 V1 是"器官特异联动"的保守估计，不是"真实联动"的唯一估计；mᵢ 与年龄的关系单独报告。'

en = f"""# R3 global SUV-scale check — results

Run `{RUN}` (config hash `{config_hash()}`). Cohorts: PET/MRI discovery (non-reference n = {M('PETMRI', 'V0').n}) and PET/CT validation (non-reference n = {M('PETCT', 'V0').n}). Units: residual Pearson r; organ scores in SUV-scaled energy-distance units; no conversion to years.

## V0 reproduction (gate)
{repro_en}.

## Global uptake level m_i
- {level_txt('PETMRI', 'en')}
- {level_txt('PETCT', 'en')}
- m is computed on the K = 4000 compressed representation (pooled 15 organs, voxel-count weights). The weighted mean equals the voxel mean of the pooled ROIs exactly; the weighted median is an approximation (no voxel-level union median available for these cohorts).

## Variants — PET/MRI
{vtab('PETMRI')}

## Variants — PET/CT
{vtab('PETCT')}

Columns: V/V0 = median r relative to V0; ρ vs V0 = Spearman of 105 r with V0, QAP P from {CONFIG['qap']['n_perm']} synchronous organ-label permutations; rank K/L/P = participation ranks of kidney/liver/pancreas; traj. ρ = Spearman between residual r and mean-trajectory shape similarity (original PET/MRI value 0.10).

## PCA (V5)
{pca_tab()}

The ageing direction A of R5 is a 105-edge vector and is not compared with the 15-dimensional loadings. Removing PC1 mechanically pushes the average remaining correlation slightly below zero; V5 tests whether modular structure exists beyond the whole-body axis, not the level of co-ageing.

## Classification (pre-specified §6 rules, V1 primary)
- PET/MRI: **{TXT[cls['PETMRI'][0]][0]}** ({crit_en('PETMRI')}).
- PET/CT: **{TXT[cls['PETCT'][0]][0]}** ({crit_en('PETCT')}).
- Supporting variants with median-r CI above 0 — PET/MRI: {', '.join(consistent['PETMRI']) or 'none'}; PET/CT: {', '.join(consistent['PETCT']) or 'none'}. Where supporting variants disagree with V1 this is listed above, not reconciled.
- {CAVEAT_EN}

## Limitations
- m_i is estimated from the compressed representation; the median is approximate.
- Inference is conditional on the frozen young reference and fitted nuisance GAMs (as in the original R3); permutations are approximate within sex × age-decade × BMI-half strata.
- SUL (V3) uses R5's Janmahasatian LBM factors derived from DICOM weight/height.
- PET/CT inference uses its original seed (20260920) so that V0 reproduces the published PET/CT replication exactly; PET/MRI uses 20260917.
- No technical covariates, measurement-noise, volume or glucose adjustment (out of scope by design).
"""
(O / 'R3_global_scale_results_en.md').write_text(en)

zh = f"""# R3 全局 SUV 尺度检查：结果

运行目录 `{RUN}`（配置哈希 `{config_hash()}`）。队列：PET/MRI 发现队列（非参考 n = {M('PETMRI', 'V0').n}）与 PET/CT 验证队列（非参考 n = {M('PETCT', 'V0').n}）。单位：残差 Pearson r；不换算成"年"。

## V0 复现（前置条件）
{repro_en}。

## 全局摄取水平 mᵢ
- {level_txt('PETMRI', 'zh')}
- {level_txt('PETCT', 'zh')}
- mᵢ 在 K = 4000 压缩表示上计算（15 器官并集，体素数权重）；加权均值与体素均值精确一致，加权中位数为近似（这两个队列没有体素级并集中位数可供核对）。

## 各变体（PET/MRI）
{vtab('PETMRI')}

## 各变体（PET/CT）
{vtab('PETCT')}

## 主成分分析（V5）
{pca_tab()}

R5 的衰老方向 A 是 105 维边向量，未与 15 维载荷比较。去掉第一主成分会机械性地使剩余相关的平均值略低于 0；V5 检验的是全身主轴之外是否存在模块结构，而不是联动的强度。

## 按 §6 规则归类（V1 为主）
- PET/MRI：**{TXT[cls['PETMRI'][0]][1]}**（{crit_zh('PETMRI')}）。
- PET/CT：**{TXT[cls['PETCT'][0]][1]}**（{crit_zh('PETCT')}）。
- 中位 r 的 CI 下界 > 0 的支持性变体：PET/MRI {', '.join(consistent['PETMRI']) or '无'}；PET/CT {', '.join(consistent['PETCT']) or '无'}。支持性变体与 V1 不一致之处如上表如实列出。
- {CAVEAT_ZH}

## 局限
- mᵢ 基于压缩表示，中位数为近似。
- 推断以冻结的年轻参考组和已拟合的 GAM 为条件（与原 R3 相同）；置换在性别 × 年龄十年段 × BMI 高低层内近似可交换。
- V3 使用 R5 的 Janmahasatian LBM 因子。
- PET/CT 使用其原始种子 20260920 以精确复现原 PET/CT 结果；PET/MRI 使用 20260917。
- 按设计未做技术协变量、测量噪声、体积或血糖调整。
"""
(O / 'R3_global_scale_results_zh.md').write_text(zh)

methods = f"""# Methods — Global SUV-scale sensitivity analysis of residual co-ageing

Organ scores are non-negative energy distances that scale with SUV, so a participant with globally higher or lower uptake could deviate from the young reference in all organs simultaneously and thereby induce uniformly positive residual co-ageing. To test this, we defined each participant's global uptake level m_i as the weighted median SUV of the pooled K = 4000 compressed representations of all 15 organs (weights = number of original voxels represented by each point; the weighted mean was used as a secondary definition). Because the energy distance is homogeneous of degree one in SUV (verified numerically, maximum relative error {lock['checks']['linear_scaling_max_rel_err']:.1e}), all variants were computed exactly on the existing compressed representations without returning to voxel data.

We recomputed organ scores (exact mean of individual energy distances to each member of the age < 45 young reference group, leave-one-out for reference members) after (V1, primary) dividing every participant's and every reference member's SUV by their own m_median; (V2) by their own weighted mean; and (V3) converting SUVbw to lean-body-mass SUV (SUL, Janmahasatian formula, factors reused from the obesity-direction analysis). In V4 the original organ scores were retained and log(m_median) was added as a linear covariate to the organ GAMs. For each variant, organ scores of the non-reference participants were modelled with the original Gaussian REML GAM (score ~ s(age, cubic regression spline, k = 6) + sex + centred BMI), and Pearson correlations of response residuals between the 15 organs were tested with the original procedure: 4,999 permutations shuffling each organ within sex × age-decade × BMI-half strata, 1,000 participant bootstrap resamples for percentile CIs, and Benjamini–Hochberg correction across 105 organ pairs. In V5, the first principal component of the standardised residuals (from V0 and V1) was removed before recomputing correlations with the same inference. Before any variant, the original pipeline (V0) was re-run from the compressed caches and reproduced the published organ scores and residual correlations within numerical tolerance (organ scores ≤ {CONFIG['tolerances']['score_abs']:g}, r ≤ {CONFIG['tolerances']['r_abs']:g}).

For each variant we report the median r (participant-bootstrap 95% CI), interquartile range, number of positive and FDR-significant pairs, the median relative to V0, structural agreement with V0 (Spearman correlation of the 105 r values with significance from 4,999 synchronous organ-label permutations, QAP), organ participation (mean r with the other 14 organs), and cross-platform replication between PET/MRI and PET/CT (Spearman ρ, QAP P, sign concordance). The association of m_i with age, sex and BMI was assessed with the same GAM specification. Results were classified with pre-specified rules (median-r CI above zero; ≥75% of V0 median retained; QAP structural agreement; kidney, liver and pancreas within the five most connected organs; cross-platform QAP P < 0.05), with V1 as the primary variant. PET/MRI analyses used seed 20260917 and PET/CT analyses seed 20260920, matching the original analyses. Computations used Python 3.10 (NumPy, SciPy) and R 4.5 (mgcv); figures were produced with ggplot2.
"""
(O / 'R3_global_scale_methods_en.md').write_text(methods)

leg = """# Figure legends — R3 global SUV-scale check

**Fig a.** Global uptake level m (weighted median SUV of the pooled 15-organ compressed representation) versus age in PET/MRI and PET/CT; points coloured by young-reference membership; orange curve: GAM m ~ s(age, k = 6) + sex + BMI evaluated at mean sex and centred BMI with 95% CI; inset statistics from the same model.
**Fig b.** Residual co-ageing matrices (Pearson r of organ-score GAM residuals, non-reference participants) for V0 (original SUV) and V1 (SUV divided by each participant's global median), both cohorts, shared colour scale, R3 heatmap organ order.
**Fig c.** Distribution of the 105 residual correlations for each variant (points; blue = BH q < 0.05 from 4,999 within-stratum permutations); diamonds: median r with 95% participant-bootstrap CI.
**Fig d.** V1 versus V0 residual correlations for the 105 organ pairs; dashed identity line; orange points and labels: five strongest V0 pairs; Spearman ρ and QAP P (4,999 synchronous organ-label permutations).
**Fig e.** Organ participation (mean residual r with the other 14 organs) per variant; numbers give the rank within the variant.
**Fig f.** Principal component analysis of standardised organ residuals: PC1 loadings for V0 and V1 residuals; explained variance, cosine with the signed organ age effects (V_PET) and Spearman correlations of PC1 scores with m and age; residual correlations after removing PC1 (V1).
"""
(O / 'R3_global_scale_figure_legend_en.md').write_text(leg)

figs = sorted(p.name for p in (RUN / '07_figures').glob('*.pdf'))
acc = f"""# R3 全局尺度检查 验收报告

运行：`{RUN}`；配置哈希 `{config_hash()}`；生成 {pd.Timestamp.now():%Y-%m-%d %H:%M}。

## 逐条对照
| 条目 | 状态 | 说明 |
|---|---|---|
| §0.2 只用 PET/MRI 与 PET/CT 既有缓存 | 完成 | 未使用 QUADRA/GTEx |
| §0.4 上游只读，新结果仅写入 R3_global_scale_check | 完成 | dont_write_bytecode；GAM 临时文件在系统临时目录 |
| §0.5 不回体素、不重压缩；线性缩放验证 | 完成 | 最大相对误差 {lock['checks']['linear_scaling_max_rel_err']:.1e}（00_QC/linear_scaling_check.csv） |
| §0.6 同一定义（mean_reference_energy、GAM、residual_inference） | 完成 | 直接导入冻结模块；V4 为 organ_aging_gam.R 的逐字副本，仅增加 logm 协变量 |
| §1 版本核实 | 完成（偏离见下） | Stage 04 = 6d4b0dce22d3（output_hashes 全部一致）；Stage 05 用 246be65e8a64 做哈希核验，Prompt 指定的 38fff343b896 无 output_hashes.json，但 residual_correlation/coaging_edges/organ_gam_residuals 与 246be 逐字节一致；PET/CT 键名 __x/__w，PET/MRI 键名 __suv/__weight |
| §2 V0 复现 | {'通过' if all(v['passed'] for v in rep_s.values()) and rep_r.passed.all() else '未通过'} | {repro_en} |
| §3 全局水平 | 完成 | 02_global_level/；无体素级并集中位数，未能精确核对中位数 |
| §4 V0–V5 | 完成 | 两队列全部变体；V3 无缺失（SUL 因子 870/220 全部可得），无需完整病例子集 |
| §5 指标 | 完成 | 05_coaging/variant_metrics.csv 等 |
| §6 归类 | 完成 | PET/MRI 类别 {cls['PETMRI'][0]}，PET/CT 类别 {cls['PETCT'][0]}（规则写入配置，先于完整结果锁定） |
| §7 后台运行 ≤12 核 | 完成 | run_all.sh；R1 运行期间排队等待，避免两项分析合计超过 12 核 |
| §8 图 | 完成 | {', '.join(figs)} |
| §9 报告 | 完成 | 本目录与 08_source_data |

## 偏离及原因
1. PET/CT 推断使用原 PET/CT 种子 20260920（不是 20260917），以便 V0 精确复现原 PET/CT 置换 P 与 CI；PET/MRI 使用 20260917。
2. 试跑使用每队列 80 人（15 参考 + 65 非参考）而非 20 人：coaging.residual_inference 要求可交换层内至少 max(20, n/2) 人，20 人无法运行冻结函数。
3. 器官分数按"队列 × 变体"缓存（带内容指纹），而非按受试者 × 变体：参考组聚合分布在同一变体内共享，逐人缓存不带来续跑收益。
4. §6 的"明显为正""结构保留"等用可操作规则定义（见 config classification_rules），在完整结果产生前写入配置哈希。
5. Stage 05 的 4 个图 PDF 在记录哈希后被重新渲染；数据文件未变，未使用这些图。

## 样本量
{chr(10).join(f"- {co}: 全体 {len(lvd[co])}，参考 {int(lvd[co].is_ref.sum())}，非参考（推断）{M(co, 'V0').n}；所有变体同一样本，无排除" for co in COHORTS)}

## 需要确认的事项
- 若需要体素级全局中位数精确核对 m_median，需要回到原始体素（本 Prompt 禁止），目前仅报告压缩表示上的近似。
"""
(O / '验收报告.md').write_text(acc)
pd.DataFrame(dict(file=sorted(p.name for p in (RUN / '08_source_data').glob('*.csv')))).to_csv(RUN / '08_source_data' / 'INDEX.csv', index=False)
print('reports written; class PETMRI', cls['PETMRI'][0], 'PETCT', cls['PETCT'][0])
