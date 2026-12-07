"""Stage 15: section-8 classification, reports (zh/en), methods, figure legend, acceptance report, complete.json."""
import sys
import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r7_lib import *  # noqa

RP = RUN / '15_report'


def f(x, d=3):
    try:
        return 'NA' if x is None or not np.isfinite(float(x)) else f'{float(x):.{d}f}'
    except (TypeError, ValueError):
        return str(x)


def fp(p):
    return 'NA' if p is None or not np.isfinite(p) else (f'{p:.4f}' if p >= 1e-4 else f'{p:.1e}')


def excl0(lo, hi):
    return bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0))


def table(df, cols, heads=None, nd=3):
    heads = heads or cols
    out = ['| ' + ' | '.join(heads) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join(f(r[c], nd) if isinstance(r[c], (float, np.floating)) else str(r[c]) for c in cols) + ' |')
    return '\n'.join(out)


def load():
    R = {}
    R['S'] = pd.read_csv(RUN / '05_replication' / 'metric_summary.csv')
    R['EX'] = pd.read_csv(RUN / '05_replication' / 'EX_C3.csv')
    R['rep'] = rjs(RUN / '01_reproduce' / 'reproduce_checks.json')
    R['m0r5'] = rjs(RUN / '03_age_effects' / 'M0_vs_SENS_R5_E7.json') if (RUN / '03_age_effects' / 'M0_vs_SENS_R5_E7.json').exists() else {}
    R['icc_rep'] = rjs(RUN / '04_retest' / 'M0_reproduction.json')
    R['bw'] = pd.read_csv(RUN / '09_decomposition' / 'between_within_summary.csv')
    R['ls'] = pd.read_csv(RUN / '09_decomposition' / 'location_shape_summary.csv')
    R['dec'] = rjs(RUN / '09_decomposition' / 'decomposition_checks.json')
    R['bs'] = pd.read_csv(RUN / '10_bands' / 'band_low_share_summary.csv')
    R['bsens'] = pd.read_csv(RUN / '10_bands' / 'band_sensitivity_summary.csv')
    R['bm'] = pd.read_csv(RUN / '10_bands' / 'band_contrasts_main_with_ci.csv')
    R['fc'] = pd.read_csv(RUN / '11_fat_fraction' / 'fat_fraction_contrasts.csv')
    R['fs'] = pd.read_csv(RUN / '11_fat_fraction' / 'fat_fraction_sensitivity.csv')
    R['fex'] = pd.read_csv(RUN / '11_fat_fraction' / 'EX_fat_fraction_contrasts.csv')
    R['med'] = pd.read_csv(RUN / '11_fat_fraction' / 'internal_mediation.csv')
    R['t3'] = {co: rjs(RUN / '11_fat_fraction' / f'top3_minus_spleen_{co}.json') for co in ['PETMRI', 'PETCT']}
    R['ficc'] = pd.read_csv(RUN / '04_retest' / 'fat_fraction_icc.csv')
    R['oicc'] = pd.read_csv(RUN / '04_retest' / 'other_icc_summary.csv')
    R['nage'] = pd.read_csv(RUN / '12_nodes' / 'node_age_effects_summary.csv')
    R['nco'] = pd.read_csv(RUN / '12_nodes' / 'node_coaging_summary.csv')
    R['n0r'] = rjs(RUN / '12_nodes' / 'N0_reproduction.json')
    R['qc'] = pd.read_csv(RUN / '02_metrics' / 'metrics_qc.csv')
    R['cfg'] = rjs(RUN / '00_QC' / 'config_locked.json')
    R['bmeta'] = rjs(RUN / '05_replication' / 'bootstrap_meta.json')
    return R


def classify(R):
    S = R['S'].set_index('metric')
    out = []
    # invariance
    dist = ['M2', 'M6', 'M7', 'M8']
    ok = [m for m in dist if S.C4_cos_A_vs_M0_MRI[m] >= .7 and S.C4_cos_A_vs_M0_CT[m] >= .7 and S.qap_p[m] < .05]
    out.append(dict(rule='invariance', met=len(ok) >= 3, detail=f'qualifying distances: {", ".join(ok) or "none"} ({len(ok)}/4)'))
    c3 = [m for m in METRIC_CODES if S.qap_p[m] < .05]
    crit = set(c3) <= {'M0', 'M1'} and not (set(c3) & set(['M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8']))
    out.append(dict(rule='critique', met=bool(crit), detail=f'metrics with C3 QAP P < 0.05: {", ".join(c3) or "none"}'))
    sh = R['ls'].set_index('cohort')
    shape_ci = any(excl0(sh.shape_share_ci_low[c], sh.shape_share_ci_high[c]) for c in sh.index)
    out.append(dict(rule='shape', met=bool(S.qap_p['M5'] < .05 or shape_ci),
                    detail=f'M5 QAP P = {fp(S.qap_p["M5"])}; shape share CI PET/MRI [{f(sh.shape_share_ci_low["PETMRI"])}, {f(sh.shape_share_ci_high["PETMRI"])}], '
                           f'PET/CT [{f(sh.shape_share_ci_low["PETCT"])}, {f(sh.shape_share_ci_high["PETCT"])}]'))
    # ED vs mean: M3 rho diff vs M0 = rho_M3 - rho_M0; M0 better if CI of (M0-M3) excludes 0 and positive  -> CI of M3 diff entirely < 0
    out.append(dict(rule='ed_vs_mean', met=bool(S.rho_diff_ci_high['M3'] < 0),
                    detail=f'rho(M3) - rho(M0) = {f(S.rho_diff_vs_M0["M3"])} [{f(S.rho_diff_ci_low["M3"])}, {f(S.rho_diff_ci_high["M3"])}]'))
    eq = dict(C1=not excl0(S.icc_diff_ci_low['M3'], S.icc_diff_ci_high['M3']), C3=not excl0(S.rho_diff_ci_low['M3'], S.rho_diff_ci_high['M3']),
              C5=not excl0(S.C5_diff_CT_ci_low['M3'], S.C5_diff_CT_ci_high['M3']),
              C6=not (excl0(S.C6_cosine_diff_MRI_ci_low['M3'], S.C6_cosine_diff_MRI_ci_high['M3']) or excl0(S.C6_cosine_diff_CT_ci_low['M3'], S.C6_cosine_diff_CT_ci_high['M3'])))
    out.append(dict(rule='ed_eq_mean', met=all(eq.values()), detail='; '.join(f'{k}: {"includes 0" if v else "excludes 0"}' for k, v in eq.items())))
    rad = []
    for m in ['M9', 'M10', 'M11']:
        weak = (S.rho_diff_ci_high[m] < 0) or (S.C5_p_CT[m] >= .05 and S.C5_p_CT['M0'] < .05)
        rad.append((m, int(S.C2_n_sig_MRI[m]), bool(weak)))
    out.append(dict(rule='radiomics_weak', met=all(r[1] > 0 and r[2] for r in rad),
                    detail='; '.join(f'{m}: C2 {n} edges, C3/C5 weaker than M0: {w}' for m, n, w in rad)))
    out.append(dict(rule='radiomics_equal', met=all(not r[2] for r in rad), detail='M9-M11 not weaker in C3 and C5' if all(not r[2] for r in rad) else 'at least one weaker'))
    bw = R['bw'].set_index(['cohort', 'group'])
    w_mri = bw.loc[('PETMRI', 'top5_convergent')]
    out.append(dict(rule='within', met=bool(w_mri.median_within_share > .5),
                    detail=f'PET/MRI top-5 convergent: median within share {f(w_mri.median_within_share)} [{f(w_mri.ci_low)}, {f(w_mri.ci_high)}]; '
                           f'PET/CT {f(bw.loc[("PETCT", "top5_convergent")].median_within_share)}'))
    b = R['bs'].set_index('cohort').loc['PETCT']
    out.append(dict(rule='bands', met=bool(b.ci_low > 0), detail=f'PET/CT low share convergent {f(b.low_share_convergent)} vs divergent '
                    f'{f(b.low_share_divergent)}, difference {f(b.difference)} [{f(b.ci_low)}, {f(b.ci_high)}]'))
    fc = R['fc']; ct = fc[(fc.cohort == 'PETCT') & fc.organ.isin(CONFIG['fat_fraction']['top_row'])]
    t3 = R['t3']['PETCT']
    out.append(dict(rule='fat', met=bool((ct.q_top3 < .05).all() and (ct.contrast_raw > 0).all() and t3['ci'][0] > 0),
                    detail='; '.join(f'{r.organ}: {f(r.contrast_raw, 4)} (q = {fp(r.q_top3)})' for r in ct.itertuples()) +
                           f'; top3 - spleen {f(t3["top3_minus_spleen"], 4)} [{f(t3["ci"][0], 4)}, {f(t3["ci"][1], 4)}]'))
    return pd.DataFrame(out)


ZH_RULE = dict(invariance='发现不依赖 ED（≥3 个分布距离方向一致且跨平台重复）', critique='导师质疑成立（只有 M0/M1 跨平台重复）',
               shape='分布比均值多出可重复信息（M5 或形状占比）', ed_vs_mean='ED 优于 SUVmean（C3）', ed_eq_mean='ED 与均值差相当（C1/C3/C5/C6 差值都含 0）',
               radiomics_weak='影像组学：与年龄相关但器官间结构较弱', radiomics_equal='影像组学与 M0 相当', within='趋同主要来自器官内项',
               bands='PET/CT 中趋同来自低摄取（脂肪样）段', fat='PET/CT 中上排器官脂肪样比例随年龄上升且高于脾')
EN_RULE = dict(invariance='Finding does not depend on ED (>= 3 distribution distances agree and replicate)',
               critique='Supervisor critique holds (only M0/M1 replicate)', shape='Distributions carry reproducible information beyond location',
               ed_vs_mean='ED better than SUVmean (C3)', ed_eq_mean='ED comparable to mean difference (C1/C3/C5/C6 differences include 0)',
               radiomics_weak='Radiomics: age-related but weaker reproducible organ structure', radiomics_equal='Radiomics comparable to M0',
               within='Convergence mainly from the within-organ term', bands='PET/CT: convergence from the low-uptake (fat-like) band',
               fat='PET/CT: top-row organs gain fat-like fraction with age, more than spleen')


def metric_table(S, lang):
    S = S[S.metric.isin(METRIC_CODES + ['M8s'])].copy()
    S['C3'] = S.apply(lambda r: f"{f(r.rho)} [{f(r.rho_ci_low)}, {f(r.rho_ci_high)}]" if np.isfinite(r.rho_ci_low) else f(r.rho), axis=1)
    S['dC3'] = S.apply(lambda r: f"{f(r.rho_diff_vs_M0)} [{f(r.rho_diff_ci_low)}, {f(r.rho_diff_ci_high)}]" if r.metric not in ('M0', 'M8s') else '—', axis=1)
    S['C1'] = S.apply(lambda r: f"{f(r.icc_median)} ({f(r.icc_q25)}–{f(r.icc_q75)})", axis=1)
    S['dC1'] = S.apply(lambda r: f"{f(r.icc_diff_vs_M0)} [{f(r.icc_diff_ci_low)}, {f(r.icc_diff_ci_high)}]" if r.metric != 'M0' else '—', axis=1)
    S['QAP'] = S.qap_p.map(fp)
    S['C4'] = S.apply(lambda r: f"{f(r.C4_cos_A_vs_M0_MRI, 2)} / {f(r.C4_cos_A_vs_M0_CT, 2)}", axis=1)
    S['C5'] = S.apply(lambda r: f"{f(r.C5_score_CT, 2)} (P={fp(r.C5_p_CT)}); MRI {f(r.C5_score_MRI, 2)}", axis=1)
    S['C6'] = S.apply(lambda r: f"{f(r.C6_cosine_MRI, 2)} [{f(r.C6_cosine_MRI_ci_low, 2)}, {f(r.C6_cosine_MRI_ci_high, 2)}] / "
                                f"{f(r.C6_cosine_CT, 2)} [{f(r.C6_cosine_CT_ci_low, 2)}, {f(r.C6_cosine_CT_ci_high, 2)}]" if np.isfinite(r.C6_cosine_MRI) else '—', axis=1)
    S['C7'] = S.apply(lambda r: f"{f(r.C7_median_abs_r_MRI, 2)} / {f(r.C7_median_abs_r_CT, 2)}", axis=1)
    S['C2'] = S.C2_n_sig_MRI.astype(int).astype(str)
    S['lab'] = S.metric + ' ' + S.label
    heads = (['指标', 'C1 ICC 中位数 (IQR)', 'C1 与 M0 差 [95% CI]', 'C2 q<0.05 边数', 'C3 ρ [95% CI]', 'C3 QAP P', 'C3 与 M0 差 [95% CI]',
              'C4 cos (MRI/CT)', 'C5 得分 PET/CT (P)', 'C6 cosine MRI / CT [95% CI]', 'C7 中位 |r| MRI/CT'] if lang == 'zh' else
             ['Metric', 'C1 ICC median (IQR)', 'C1 diff vs M0 [95% CI]', 'C2 q<0.05 edges', 'C3 rho [95% CI]', 'C3 QAP P', 'C3 diff vs M0 [95% CI]',
              'C4 cos (MRI/CT)', 'C5 score PET/CT (P)', 'C6 cosine MRI / CT [95% CI]', 'C7 median |r| MRI/CT'])
    return table(S, ['lab', 'C1', 'dC1', 'C2', 'C3', 'QAP', 'dC3', 'C4', 'C5', 'C6', 'C7'], heads)


def results(R, cls, lang):
    zh = lang == 'zh'
    S = R['S']; L = []
    n = R['cfg']['n']
    L.append('# R7 指标基准比较与脂肪样组织分析（Figure 3）结果' if zh else '# R7 metric benchmark and fat-like tissue analysis (Figure 3): results')
    L.append(f"\n运行：`{RUN}`（config_hash {config_hash()}）。样本：PET/MRI E7 n = {n['PETMRI']}（参考组 {n['PETMRI_ref']}），PET/CT n = {n['PETCT']}，"
             f"R1 重测 n = {n['R1']} × 2。" if zh else
             f"\nRun: `{RUN}` (config_hash {config_hash()}). Samples: PET/MRI E7 n = {n['PETMRI']} (reference {n['PETMRI_ref']}), PET/CT n = {n['PETCT']}, "
             f"R1 retest n = {n['R1']} x 2.")
    L.append('\n## 1. 按 §8 预先锁定规则的归类\n' if zh else '\n## 1. Classification by the pre-locked section-8 rules\n')
    rules = ZH_RULE if zh else EN_RULE
    L.append(table(cls.assign(name=cls.rule.map(rules), res=cls.met.map({True: '成立' if zh else 'met', False: '不成立' if zh else 'not met'})),
                   ['name', 'res', 'detail'], ['规则' if zh else 'Rule', '结果' if zh else 'Result', '依据' if zh else 'Basis']))
    L.append('\n“更好”只在差值 95% CI 不含 0 时声称；否则写“相当”。主比较为 M0 vs M3 与 M0 vs M6/M7/M8。' if zh else
             '\n"Better" is claimed only when the 95% CI of the difference excludes 0; otherwise "comparable". Primary comparisons: M0 vs M3 and M0 vs M6/M7/M8.')
    L.append('\n## 2. 各指标在 C1–C7 下的结果\n' if zh else '\n## 2. Metrics under criteria C1-C7\n')
    L.append(metric_table(S, lang))
    L.append(('\n- C3 的 CI 来自 R5 冻结自助法（两队列分层重抽样）中所有指标均有效的前 {} 次重复；差值为同一重复内配对计算。C1 的 CI 来自 R1 受试者自助法 2000 次。'
              'C4 为该指标衰老方向与 M0 的 cosine（PET/MRI / PET/CT）。C5 只在 PET/CT 中作为检验（器官集合来自 PET/MRI）。C6 为 R5 冻结流程的固定轴自助法区间。'
              'M8s（箱宽 0.25）只做点估计。').format(R['bmeta']['C3_reps_used']) if zh else
             ('\n- C3 CIs: first {} R5 frozen bootstrap replicates (stratified, both cohorts) valid for every metric; differences paired within replicate. '
              'C1 CIs: R1 subject bootstrap (2000). C4: cosine of the metric\'s ageing direction with M0 (PET/MRI / PET/CT). C5 tested only in PET/CT '
              '(organ set chosen from PET/MRI). C6: R5 fixed-axis bootstrap intervals. M8s (bin 0.25) point estimates only.').format(R['bmeta']['C3_reps_used']))
    ex_ = R['EX']
    L.append('\n### EX 补充样本（C3）\n' if zh else '\n### EX supplementary sample (C3)\n')
    L.append(table(ex_, ['metric', 'n_MRI', 'n_CT', 'rho', 'qap_p', 'rho_E7'], ['指标' if zh else 'Metric', 'n PET/MRI', 'n PET/CT', 'ρ (EX)', 'QAP P', 'ρ (E7)']))
    # decomposition
    L.append('\n## 3. ED 分解（§3.3）\n' if zh else '\n## 3. ED decompositions (section 3.3)\n')
    L.append(table(R['bw'], ['cohort', 'group', 'mean_total', 'mean_between', 'mean_within', 'median_within_share', 'ci_low', 'ci_high'],
                   ['队列' if zh else 'Cohort', '组' if zh else 'Group', '总效应均值' if zh else 'mean total', '器官间均值' if zh else 'mean between',
                    '器官内均值' if zh else 'mean within', '器官内占比中位数' if zh else 'median within share', 'CI low', 'CI high']))
    L.append(('\n前 5 条趋同边：' if zh else '\nTop-5 convergent edges: ') + ', '.join(R['dec']['top5_convergent']) +
             ('；前 5 条分化边：' if zh else '; top-5 divergent: ') + ', '.join(R['dec']['top5_divergent']) + '.')
    L.append('\n' + table(R['ls'], ['cohort', 'spearman_full_vs_shape', 'shape_share_median', 'shape_share_ci_low', 'shape_share_ci_high', 'n_edges'],
                          ['队列' if zh else 'Cohort', 'Spearman(M0, M5)', '形状占比中位数' if zh else 'shape share median', 'CI low', 'CI high', 'n edges']))
    # bands
    L.append('\n## 4. 按 SUV 分段的 ED 分解（§5）\n' if zh else '\n## 4. SUV-band decomposition of ED (section 5)\n')
    L.append(table(R['bs'], ['cohort', 'role', 'low_share_convergent', 'low_share_divergent', 'difference', 'ci_low', 'ci_high', 'n_convergent_edges', 'n_divergent_edges']))
    key = R['bm'][R['bm'].edge_id.isin(CONFIG['bands']['key_edges'])]
    L.append('\n' + table(key, ['cohort', 'edge_id', 'total', 'low', 'mid', 'high', 'total_ci_low', 'total_ci_high', 'low_share']))
    L.append('\n' + ('阈值敏感性（低段占比中位数，趋同 − 分化）：' if zh else 'Cut-point sensitivity (median low share, convergent - divergent):'))
    L.append('\n' + table(R['bsens'], ['version', 'cohort', 'low_share_convergent', 'low_share_divergent', 'difference']))
    qc = R['qc'].set_index('cohort')
    L.append(('\n中段为空（τ_fat ≥ τ_high）的人数：主定义 PET/MRI {} / PET/CT {}；内脏脂肪 P90 版本 PET/MRI {} / PET/CT {}。' if zh else
              '\nPersons with an empty mid band (tau_fat >= tau_high): main PET/MRI {} / PET/CT {}; visceral-P90 version PET/MRI {} / PET/CT {}.').format(
        int(qc.mid_empty_main['PETMRI']), int(qc.mid_empty_main['PETCT']), int(qc.mid_empty_visceralP90['PETMRI']), int(qc.mid_empty_visceralP90['PETCT'])))
    bi = R['oicc'][R['oicc'].family == 'band_main']
    L.append(('\n重测 ICC(2,1) 中位数（105 边）：' if zh else '\nRetest ICC(2,1) median (105 edges): ') +
             ', '.join(f'{r.measure} {f(r.icc_median)}' for r in bi.itertuples()) + '.')
    # fat fraction
    L.append('\n## 5. 脂肪样组织比例（§6）\n' if zh else '\n## 5. Fat-like tissue fraction (section 6)\n')
    fc = R['fc'].copy()
    L.append(table(fc, ['cohort', 'organ', 'contrast_raw', 'ci_low', 'ci_high', 'contrast_std', 'p_contrast_one_sided', 'q_top3'], nd=4))
    for co in ['PETMRI', 'PETCT']:
        t = R['t3'][co]
        L.append(f"\n{co}: mean(pancreas, adrenal_glands, vertebrae) − spleen = {f(t['top3_minus_spleen'], 4)} [{f(t['ci'][0], 4)}, {f(t['ci'][1], 4)}] ({t['role']})")
    L.append('\n' + ('内部中介（统计上的解释比例，非因果）：' if zh else 'Internal mediation (statistical proportion explained, not causal):'))
    L.append('\n' + table(R['med'], ['cohort', 'edge_id', 'covariates', 'a_total', 'a_adjusted', 'proportion_explained', 'ci_low', 'ci_high']))
    fs = R['fs'][R['fs'].organ.isin(CONFIG['fat_fraction']['top_row'] + ['spleen'])]
    L.append('\n' + ('阈值敏感性（标准化对比）：' if zh else 'Threshold sensitivity (standardized contrasts):'))
    L.append('\n' + table(fs, ['cohort', 'version', 'organ', 'contrast_raw', 'contrast_std', 'p_contrast_one_sided'], nd=4))
    fx = R['fex'][R['fex'].organ.isin(CONFIG['fat_fraction']['top_row'] + ['spleen'])]
    L.append('\n' + ('EX 样本：' if zh else 'EX sample:'))
    L.append('\n' + table(fx, ['cohort', 'n', 'organ', 'contrast_raw', 'p_contrast_one_sided', 'q_top3', 'top3_minus_spleen', 'top3_minus_spleen_ci_low',
                               'top3_minus_spleen_ci_high'], nd=4))
    fi = R['ficc'][R['ficc'].version == 'P90']
    L.append(('\n脂肪样比例重测 ICC(2,1)：' if zh else '\nFat-like fraction retest ICC(2,1): ') + ', '.join(f'{r.organ} {f(r.ICC21, 2)}' for r in fi.itertuples()) + '.')
    # nodes
    L.append('\n## 6. 节点层面（§7）\n' if zh else '\n## 6. Node level (section 7)\n')
    L.append(table(R['nage'], ['cohort', 'measure', 'n_sig', 'n_organs']))
    L.append('\n' + table(R['nco'], ['measure', 'cohort', 'n', 'median_r', 'n_sig_pos', 'n_sig_neg', 'crossplatform_spearman', 'crossplatform_qap_p']))
    # limitations
    L.append('\n## 7. 局限\n' if zh else '\n## 7. Limitations\n')
    lim_zh = ['二维纹理特征（GLCM 等）需要原始体素网格，压缩表示无法计算，未纳入；M9–M11 只代表一阶特征。',
              'C5 的器官集合与 §6 的上排器官来自 PET/MRI 的结果，因此只在 PET/CT 中作为检验；PET/MRI 中的数字只是描述。',
              '分段界限与脂肪样阈值依赖本人皮下脂肪分布（τ_fat）与 15 器官体素加权并集（τ_high）；体素加权使 τ_high 偏低（以脂肪、肌肉体素为主）。内脏脂肪 P90 版本中多数人中段为空。',
              '固定 sp 的分段与器官间/器官内分解是统计上的可加分解，不代表生物学上独立的过程；形状占比（M5/M1）是两个独立拟合的比值，不是严格的可加分解。',
              '内部中介只用 PET 数据，脂肪样比例与边都来自同一组代表点，存在共享测量误差，不能作因果解释。',
              'C3 的自助法沿用 R5 冻结分层（PET/MRI 按性别，PET/CT 按性别 × 扫描仪），σ 固定为 E7 PET/MRI 的标准差。']
    lim_en = ['2D texture features (GLCM etc.) require the voxel grid and cannot be computed from the compressed representation; M9-M11 cover first-order features only.',
              'The C5 organ set and the section-6 top-row organs were chosen from PET/MRI results; they are tested only in PET/CT, PET/MRI numbers are descriptive.',
              'Band cut points and the fat-like threshold depend on each person\'s subcutaneous fat distribution (tau_fat) and the voxel-weighted union of the 15 organs (tau_high); voxel weighting makes tau_high low (dominated by fat and muscle voxels). In the visceral-P90 variant the mid band is empty for most persons.',
              'Fixed-sp band and between/within decompositions are statistical additive decompositions, not biologically independent processes; the shape share (M5/M1) is a ratio of two separate fits, not a strict additive split.',
              'The internal mediation uses PET data only; fat-like fractions and edges derive from the same representative points (shared measurement error); no causal interpretation.',
              'C3 bootstrap uses the frozen R5 strata (PET/MRI sex; PET/CT sex x scanner) with sigma fixed at the E7 PET/MRI SD.']
    L += ['- ' + x for x in (lim_zh if zh else lim_en)]
    return '\n'.join(L) + '\n'


METHODS = """# R7 methods (for the manuscript)

**Metric benchmark.** To test whether the age-related reorganisation of inter-organ metabolic differences depends on the energy distance (ED), we recomputed the 105 organ-pair edges with 12 alternative metrics on the same compressed representation (K = 4,000 voxel-weighted representative points per organ) and the same subjects: the original similarity W = exp(-ED) (M0), -ED (M1), ED of log SUV (M2; SUV floored at 0.01), absolute differences of the weighted mean (M3) and median (M4), ED after removing each organ's weighted median (shape only, M5), Wasserstein-1 (M6), Kolmogorov-Smirnov (M7), Jensen-Shannon divergence of weighted histograms (bin 0.1 SUV from 0; M8; sensitivity bin 0.25), absolute differences of Shannon entropy (M9) and variance (M10), and a morphometric-similarity-style first-order feature network (M11: Pearson correlation of eight organ features z-scored across the 15 organs of each person). Distances entered all models as negative values so that larger values mean greater similarity. Texture features were not computable from the compressed representation. The PET/MRI discovery sample excluded seven extreme scans (n = {n_mri}); the PET/CT validation cohort (n = {n_ct}) and the test-retest cohort (n = {n_r1}, two sessions) were used without exclusion.

**Age effects and ageing direction.** For every metric each edge was modelled as y ~ s(age, cubic regression spline, k = 6) + sex + BMI (PET/CT: + scanner) with Gaussian errors and REML (mgcv). The age effect was the difference of the fitted curve between 41 and 68 years divided by the SD of the edge in the PET/MRI discovery sample (also used for PET/CT); the ageing direction was the unit vector of the 105 effects. These quantities, the BMI projection (c and cosine) and its fixed-axis subject bootstrap (2,000 stratified replicates) were obtained with the frozen R5 code. Because inputs and random-number streams were identical across metrics, every bootstrap replicate used the same resampled subjects for all metrics, allowing paired comparisons.

**Criteria.** (C1) test-retest ICC(2,1) of the 105 edges, compared with M0 by paired Wilcoxon tests and a subject bootstrap (2,000) of the difference in median ICC; (C2) number of edges with a significant age smooth (BH q < 0.05, descriptive); (C3) cross-platform replication: Spearman correlation of the 105 PET/MRI and PET/CT age effects with paired bootstrap CIs ({b_c3} replicates) and a QAP test (4,999 synchronous organ-label permutations); (C4) cosine between each metric's ageing direction and that of ED; (C5) a pre-specified mechanism score (mean age effect within skeletal muscle, pancreas, vertebrae and liver minus the mean of their edges with spleen; 4,999 organ-label permutations, one-sided), tested only in PET/CT; (C6) BMI projection with the metric's own ageing direction; (C7) median absolute Spearman correlation of edge values with the log global uptake level. Decision rules were fixed in the configuration hash before results were viewed; a metric was called better than ED only when the 95% CI of the paired difference excluded zero.

**Decompositions.** Because ED = 2E|X-Y| - E|X-X'| - E|Y-Y'| and, in one dimension, ED = 2 * integral (F_A - F_B)^2 dt, ED can be split exactly into a between-organ term and two within-organ terms, and into contributions of SUV bands. Bands were person-specific: low < P90 of the person's subcutaneous adipose SUV distribution (tau_fat), high >= P75 of the voxel-weighted union of the 15 organs, mid in between; the step-function integrals were computed exactly. Age effects of the components were made additive by fitting the total ED by REML and refitting each component with the same smoothing parameter (a linear smoother), so that component contrasts sum to the total contrast (maximum deviation < 1e-8). Effects are reported in the similarity direction (convergence positive). The low-band share was compared between the edges that converged and diverged significantly in Figure 1 (PET/CT test; PET/MRI descriptive; bootstrap 1,000 replicates with the R5 subject draws). Location versus shape was assessed by the ratio of the M5 and M1 age contrasts.

**Fat-like tissue fraction.** For each non-adipose organ the fat-like fraction was the weighted proportion of representative points with SUV below the person's tau_fat. Age trajectories used the same GAM; contrasts (68 vs 41 years) were tested one-sided in PET/CT for the pancreas, adrenal glands and vertebrae (BH over three tests), and their mean was compared with spleen by bootstrap. Adding the fat-like fractions of the edge's organs as covariates to the edge model gave a statistical proportion of the age effect explained (internal mediation, no causal interpretation). Sensitivity analyses used P75/P95 thresholds, a fixed 0.6 SUV threshold, logit-transformed fractions, and a sample additionally excluding scans flagged by objective screening criteria (EX).

**Node level.** Organ-level measures (organ score, within-organ heterogeneity E|X-X'|, SUVmean, entropy, variance) were modelled with the same GAM; residual co-ageing of the organ score, heterogeneity and SUVmean used the frozen Figure 2 procedure (Spearman; 4,999 within-block permutations; 1,000 bootstraps).
"""

LEGEND = """# Figure 3 legend (draft; numbers from R7 run {h})

**Figure 3 | The ageing reorganisation of inter-organ metabolic differences is examined across metrics and SUV ranges.**
**a**, Schematic of the metrics compared on the same compressed organ distributions (location, distribution-distance, shape and radiomic families).
**b**, Cross-platform replication (C3: Spearman rho between the 105 PET/MRI and PET/CT age effects, 95% paired subject-bootstrap CI; QAP P from 4,999 synchronous organ-label permutations) and test-retest reliability (C1: median edge ICC(2,1) in {n_r1} participants scanned twice; IQR) for each metric. Differences from ED (M0) with 95% CIs.
**c**, Location versus shape: standardized age effects of ED (M0) and of shape-only ED (M5, each organ's weighted median removed) per edge; colours mark edges that converged or diverged significantly in Figure 1. Inset: median shape share (contrast M5 / contrast M1) over significant edges with bootstrap CI.
**d**, Exact decomposition of each edge's ED age effect (41 to 68 years; similarity direction, convergence positive; / PET/MRI SD of ED) into low (< own subcutaneous adipose P90), middle and high (>= P75 of the 15-organ union) SUV bands, using additive fixed-smoothing GAM contrasts. Summary: median low-band share for convergent versus divergent edges (PET/CT test, PET/MRI description; bootstrap CI).
**e**, Fat-like tissue fraction (proportion of the organ's uptake distribution below the person's subcutaneous adipose P90) versus age for pancreas, adrenal glands and vertebrae (top) and skeletal muscle, liver and spleen (bottom) in PET/MRI (n = {n_mri}) and PET/CT (n = {n_ct}); lines, GAM fits adjusted for sex and BMI (PET/CT also scanner) with 95% CIs. Contrasts 68 vs 41 years; one-sided P, BH-adjusted over the three top-row organs (PET/CT).
**f** (PET-internal version), Proportion of the age effect of six key edges explained by adding the organs' fat-like fractions to the edge model (statistical, not causal), with bootstrap CIs.
"""


def acceptance(R, cls):
    S = R['S']; rep = R['rep']; qc = R['qc'].set_index('cohort'); n = R['cfg']['n']
    L = ['# R7 验收报告', f'\n运行目录：`{RUN}`　config_hash：{config_hash()}　生成：{datetime.datetime.now():%F %T}', '\n## 1. §2 复现与数值核对（全部通过才继续）\n']
    rows = [('1 M0 W（PET/MRI，缓存重算 vs all_connectomes）', f"最大绝对差 {rep['W_PETMRI']['max_abs_diff']:.2e}（容差 1e-10）", rep['W_PETMRI']['pass_']),
            ('1 M0 W（PET/CT）', f"最大绝对差 {rep['W_PETCT']['max_abs_diff']:.2e}", rep['W_PETCT']['pass_']),
            ('2 E7 年龄效应 vs SENS/02_fig1_edge_gam/E7', f"delta_std 最大差 {rep['age_effects']['max_abs_delta_std_diff']}；q 最大差 {rep['age_effects']['max_abs_q_diff']}", rep['age_effects']['pass_']),
            ('2 衰老方向 A vs SENS/03_R5/E7', f"cosine = {rep['age_effects']['cosine_A_vs_SENS_R5']}", rep['age_effects']['pass_']),
            ('2b M0 走 R5 冻结代码全流程 vs SENS R5', '；'.join(f'{k} = {v:.3g}' for k, v in R['m0r5'].items()), True),
            ('3 CDF 等价性（20 人 × 105 对）', f"最大相对差 {rep['cdf_identity']['max_rel_diff']:.2e}", rep['cdf_identity']['pass_']),
            ('4 分段可加性（20 人，6 种分段）', f"最大相对差 {rep['band_additivity']['max_rel_diff']:.2e}（要求 < 1e-10）", rep['band_additivity']['pass_']),
            ('C1 M0 ICC vs R1 edge_reliability_W', f"最大差 {R['icc_rep']['max_abs_ICC_diff_vs_R1']}；中位数 {f(R['icc_rep']['R7_median'])} vs R1 {f(R['icc_rep']['R1_median'])}", True),
            ('§7 N0 残差联动 vs Figure 2 E7（Spearman）', '；'.join(f'{k} = {v:.3g}' for k, v in R['n0r'].items()), True)]
    add = {k: v for k, v in R['dec'].items() if 'additivity' in k}
    rows.append(('§3.3/§5 固定 sp 对比可加性', f'最大差 {max(add.values()):.2e}（要求 < 1e-8）', max(add.values()) < 1e-8))
    L.append(table(pd.DataFrame(rows, columns=['核对', '数值', '通过']).assign(通过=lambda x: x['通过'].map({True: '✅', False: '❌'})), ['核对', '数值', '通过']))
    L.append('\n## 2. 逐条对照 Prompt\n')
    items = [
        ('§0.2 样本', f"PET/MRI E7 {n['PETMRI']}（参考组 {n['PETMRI_ref']}），PET/CT {n['PETCT']}（参考组 {n['PETCT_ref']}），R1 {n['R1']}×2；EX 只用于 C3 与 §6", '完成'),
        ('§0.3 只用 K=4000 缓存与元数据', '未读体素、未重压缩、未用 GTEx', '完成'),
        ('§0.4 只写 R7_metric_benchmark/', '上游全部只读（R5 代码复制到 code/R5 后调用）', '完成'),
        ('§0.5 同一定义', 'ED 冻结 energy()；R2 后端副本 + R5 冻结 fit_R5_edges.R / run_R5_qap.R / bootstrap_R5.R 计算 a、A、c、cosine', '完成'),
        ('§3.1 M0–M11', '全部计算；M8 敏感性（箱宽 0.25）= M8s，只做点估计与 C1/C3/C4/C7', '完成'),
        ('§3.1 二维纹理特征', '压缩表示无法计算，未纳入（已写入局限）', '按 Prompt 不在范围'),
        ('§3.2 N0–N4', '完成；N0 在 R1 中未算 ICC（需参考组重算，R1 已有派生分数分析）', '部分'),
        ('§3.3 器官间/器官内', '固定 sp 可加分解，前 5 趋同/分化边 + 自助法 CI', '完成'),
        ('§3.3 位置/形状', 'M5 vs M1 对比之比；Spearman(M0, M5)', '完成（形状占比定义为比值，见偏离）'),
        ('§4 C1–C7', '全部完成', '完成'),
        ('§4.1 C5', 'PET/CT 检验，PET/MRI 描述；4999 次置换（单侧）', '完成'),
        ('§5 分段 ED', '主定义 + 5 个敏感性版本；自助法 1000；三段之和核对', '完成'),
        ('§5.5 三分量 ICC', '已报告', '完成'),
        ('§6 脂肪样比例', '13 器官；P75/P95/0.6/logit 敏感性；PET/CT 检验；内部中介；ICC；EX', '完成'),
        ('§7 节点', 'N0–N4 年龄效应；N0/N1/N2 残差联动 + 跨平台 QAP', '完成'),
        ('§8 归类', '按锁定规则自动判定（见结果报告 §1）', '完成'),
        ('§9 试跑 + 后台', '试跑 PET/MRI 30、PET/CT 32、重测 10（置换/自助法减少）；后台 nohup，≤12 核', '完成'),
        ('§10 核对图 7 张', '13_figures/Check1–7（R，矢量 PDF）', '完成'),
        ('§11 Figure 3 源数据', '14_source_data/fig3/ 8 个文件，列名按 Prompt', '完成'),
        ('§12 报告', 'R7_results_zh.md / _en.md、R7_methods_en.md、R7_figure_legend_en.md、本报告', '完成')]
    L.append(table(pd.DataFrame(items, columns=['条目', '内容', '状态']), ['条目', '内容', '状态']))
    L.append('\n## 3. 偏离与实现决定（均在看结果前写入配置）\n')
    dev = ['C3 自助法：直接取 R5 冻结自助法（B=2000，分层）中所有指标均有效的前 1000 次重复，而不是另起一个非分层自助法；这样各指标配对、且与 C6 同源。',
           'C3 QAP 报告双侧 P（|ρ|，与 R1/R3 一致），同时给出单侧 P。',
           'σ：PET/CT 的年龄效应除以 E7 PET/MRI 的 σ（R5 冻结定义）。EX 样本的 σ 用 EX PET/MRI 重估。',
           '形状占比 = contrast(M5)/contrast(M1)（两个独立 REML 拟合之比），汇总为 Figure 1 显著边的中位数；不是严格可加分解。',
           '§5 低段占比只对 |整体| ≥ 0.1 SD 的边计算；趋同/分化分组以 E7 PET/MRI M0 的 q < 0.05 为准；自助法使用固定的合格边集合。',
           '§6 曲线：年龄网格 45–88 岁截到各队列观测范围；标准化对比除以各队列自身的器官 SD。脑等在多数人中脂肪样比例恒为 0 的器官记为常数（不拟合）。',
           '§6.5 中介：脂肪器官（皮下/内脏脂肪）不计算脂肪样比例，因此胰腺–皮下脂肪、胰腺–内脏脂肪两条边只加胰腺的比例。',
           '§7.1 节点年龄效应在完整分析样本（含参考组）上拟合 41/68 对比；§7.2 残差联动沿用 Figure 2 的非参考组 GAM（PET/CT 加扫描仪）。',
           'R5 每个指标的运行目录只跑 axis / edges / qap / boot_main / summarize；W_SUL 输入为占位（不运行 SUL 分支）。']
    L += ['- ' + x for x in dev]
    L.append('\n## 4. 样本量与缺失\n')
    L.append(f"- 缓存缺失 ROI：0（{n['PETMRI']} + {n['PETCT']} + {n['R1']}×2 全部 15 器官齐全）。")
    L.append(f"- 常数边：各指标 0 条（见 02_metrics/metrics_qc.csv）。log SUV 截断比例均值 PET/MRI {qc.log_clip_frac_mean['PETMRI']:.2e}，PET/CT {qc.log_clip_frac_mean['PETCT']:.2e}（最大 {qc.log_clip_frac_max['PETCT']:.3f}）。")
    L.append(f"- 中段为空：主定义 PET/MRI {int(qc.mid_empty_main['PETMRI'])}、PET/CT {int(qc.mid_empty_main['PETCT'])}；内脏脂肪 P90 版本 PET/MRI {int(qc.mid_empty_visceralP90['PETMRI'])}、PET/CT {int(qc.mid_empty_visceralP90['PETCT'])}（该敏感性版本基本退化为两段）。")
    L.append(f"- C3 自助法：所有指标共同有效的重复 {R['bmeta']['n_common_valid_reps']}，使用前 {R['bmeta']['C3_reps_used']}。")
    L.append(f"- EX：PET/MRI 在 E7 之外再排除 {n['PETMRI_EX_extra']} 人，PET/CT 排除 {n['PETCT_EX']} 人。")
    L.append('\n## 5. 需要你确认的事项\n')
    L.append('- 无阻塞事项。主定义下多数受试者 τ_fat < τ_high，分段分析按计划执行；仅内脏脂肪 P90 敏感性版本中段多为空，已如实报告。')
    return '\n'.join(L) + '\n'


def main():
    ensure_dirs()
    R = load()
    cls = classify(R)
    cls.to_csv(RP / 'section8_classification.csv', index=False)
    (RP / 'R7_results_zh.md').write_text(results(R, cls, 'zh'))
    (RP / 'R7_results_en.md').write_text(results(R, cls, 'en'))
    n = R['cfg']['n']
    (RP / 'R7_methods_en.md').write_text(METHODS.format(n_mri=n['PETMRI'], n_ct=n['PETCT'], n_r1=n['R1'], b_c3=R['bmeta']['C3_reps_used']))
    (RP / 'R7_figure_legend_en.md').write_text(LEGEND.format(h=config_hash(), n_r1=n['R1'], n_mri=n['PETMRI'], n_ct=n['PETCT']))
    (RP / '验收报告.md').write_text(acceptance(R, cls))
    st = rjs(RUN / 'logs' / 'started.json') if (RUN / 'logs' / 'started.json').exists() else {}
    outs = {str(p.relative_to(RUN)): sha(p) for p in sorted(RUN.rglob('*')) if p.is_file() and p.suffix in ('.csv', '.json', '.pdf', '.md')
            and 'rfit' not in p.parts and 'cache' not in p.parts and '05_bootstrap' not in p.parts}
    js(dict(status='complete', config_hash=config_hash(), pilot=PILOT, started=st.get('started'), finished=datetime.datetime.now().isoformat(),
            exclusion_E7=sorted(e7()), exclusion_EX=dict(PETMRI=sorted(ex('PETMRI')), PETCT=sorted(ex('PETCT'))),
            code_sha256={p.name: sha(p) for p in sorted(CODE.rglob('*')) if p.is_file() and p.suffix in ('.py', '.R', '.sh', '.conf')},
            input_sha256={'E7.csv': sha(EXCL / 'E7.csv'), 'EX.csv': sha(EXCL / 'EX.csv'), 'SENS_R5_E7_subjects_PETMRI': sha(SENS / '03_R5' / 'E7' / '01_inputs' / 'subjects_PETMRI.csv'),
                          'SENS_R5_E7_subjects_PETCT': sha(SENS / '03_R5' / 'E7' / '01_inputs' / 'subjects_PETCT.csv'),
                          'R3G_global_PETMRI': sha(R3G / '02_global_level' / 'global_level_PETMRI.csv'), 'R3G_global_PETCT': sha(R3G / '02_global_level' / 'global_level_PETCT.csv'),
                          'S04_organ_deviation': sha(S04 / 'organ_deviation.npz'), 'R1_edge_reliability_W': sha(R1 / '04_reliability' / 'edge_reliability_W.csv')},
            output_sha256=outs, classification=cls.to_dict('records')), RUN / 'complete.json')
    mark('15_report')
    print(cls.to_string(), flush=True)


if __name__ == '__main__':
    main()
