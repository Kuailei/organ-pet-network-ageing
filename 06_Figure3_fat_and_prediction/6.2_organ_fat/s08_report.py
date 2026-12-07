"""Stage 08: section-6 classification, reports (zh/en), methods, legend, acceptance report, complete.json."""
import sys
import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r8_common import *  # noqa

RP = RUN / '08_report'


def f(x, d=3):
    try:
        return 'NA' if x is None or not np.isfinite(float(x)) else f'{float(x):.{d}f}'
    except (TypeError, ValueError):
        return str(x)


def table(df, cols, heads=None, nd=3):
    out = ['| ' + ' | '.join(heads or cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join(f(r[c], nd) if isinstance(r[c], (float, np.floating)) else str(r[c]) for c in cols) + ' |')
    return '\n'.join(out)


def excl0(lo, hi):
    return bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0))


def classify(P, S):
    k = P[P.edge.isin(KEY6)].set_index(['cohort', 'edge'])
    s = S.set_index('cohort')
    conv = KEY_EDGES['convergent']
    sig_m = [e for e in conv if excl0(k.loc[('PETMRI', e)].prop_ci_low, k.loc[('PETMRI', e)].prop_ci_high)]
    sig_c = [e for e in conv if excl0(k.loc[('PETCT', e)].prop_ci_low, k.loc[('PETCT', e)].prop_ci_high)]
    dm = s.loc['PETMRI']; dc = s.loc['PETCT']
    out = []
    out.append(dict(rule='fattening', met=bool(len(sig_m) >= 3 and dm.ci_low > 0 and dc.difference > 0),
                    detail=f'PET/MRI convergent key edges with proportion CI excluding 0: {", ".join(sig_m) or "none"} ({len(sig_m)}/4); '
                           f'PET/MRI convergent - divergent {f(dm.difference)} [{f(dm.ci_low)}, {f(dm.ci_high)}]; PET/CT {f(dc.difference)} [{f(dc.ci_low)}, {f(dc.ci_high)}]'))
    panc = [e for e in conv if 'pancreas' in e]
    out.append(dict(rule='pancreas_only', met=bool(sig_m and all(e in panc for e in sig_m) and 'skeletal_muscle__vertebrae' not in sig_m),
                    detail=f'explained (PET/MRI): {", ".join(sig_m) or "none"}; skeletal_muscle__vertebrae explained: {"skeletal_muscle__vertebrae" in sig_m}'))
    tech = bool(sig_m and (not sig_c or dc.difference <= 0))
    out.append(dict(rule='technical', met=tech, detail=f'PET/CT convergent key edges with CI excluding 0: {", ".join(sig_c) or "none"}; PET/CT difference {f(dc.difference)}'))
    out.append(dict(rule='nonspecific', met=bool(not excl0(dm.ci_low, dm.ci_high)), detail=f'PET/MRI difference CI [{f(dm.ci_low)}, {f(dm.ci_high)}]'))
    return pd.DataFrame(out)


ZH = dict(fattening='趋同部分由组织脂肪化解释', pancreas_only='脂肪化主要发生在胰腺', technical='可能受 Dixon 衰减校正技术耦合影响，结论降级',
          nonspecific='脂肪指标对边的解释不具特异性')
EN = dict(fattening='Convergence partly explained by tissue fattening', pancreas_only='Fattening mainly in the pancreas',
          technical='Possible Dixon attenuation-correction coupling; downgrade', nonspecific='Explanation not specific to convergent edges')


def results(lang, R, cls):
    zh = lang == 'zh'
    m, q, P, S, K, Cr, Sens = R['map'], R['qc'], R['P'], R['S'], R['K'], R['Cr'], R['Sens']
    L = ['# R8 Dixon 脂肪分数与 CT 值中介分析结果' if zh else '# R8 Dixon fat fraction and CT fat index mediation: results',
         f'\n运行：`{RUN}`（config_hash {config_hash()}）' if zh else f'\nRun: `{RUN}` (config_hash {config_hash()})']
    L.append('\n## 1. 样本与映射\n' if zh else '\n## 1. Samples and mapping\n')
    L.append((f"- PET/MRI E7 {m['n_PETMRI']} 人：Dixon 与 MR 分割可用 {m['PETMRI_status'].get('ok', 0)}，排除 {m['PETMRI_status'].get('excluded', 0)}；"
              f"脂水翻转（全局）排除 {q['PETMRI']['global_swap']} 人；局部翻转（去除对应 10 cm 段体素）{q['PETMRI']['local_swap_subjects']} 人。") if zh else
             (f"- PET/MRI E7 {m['n_PETMRI']}: Dixon + MR segmentation available {m['PETMRI_status'].get('ok', 0)}, excluded {m['PETMRI_status'].get('excluded', 0)}; "
              f"global fat-water swap excluded {q['PETMRI']['global_swap']}; local swaps (voxels of the affected 10-cm bands removed) in {q['PETMRI']['local_swap_subjects']}."))
    L.append((f"- PET/CT {m['n_PETCT']} 人：CT 与 CT 分割可用 {m['PETCT_status'].get('ok', 0)}；HU 质控排除 {q['PETCT']['excluded']} 人。扫描仪：{m['PETCT_scanner']}。") if zh else
             (f"- PET/CT {m['n_PETCT']}: CT + CT segmentation available {m['PETCT_status'].get('ok', 0)}; HU QC excluded {q['PETCT']['excluded']}. Scanners: {m['PETCT_scanner']}."))
    L.append(('- 解剖定义：PET/MRI 年龄分析的器官掩膜（seg/PET_organ_seg，45 标签方案）**不是** Dixon 所用的 MR total_mr 分割；组织掩膜来自 MR 组织分割配准到 PET。'
              'Dixon FF 在 MR 空间用 MR 分割统计；两套器官定义的 Dice 中位数：' if zh else
              '- Anatomy: PET/MRI age-analysis organ masks (seg/PET_organ_seg, 45-label scheme) are **not** the MR total_mr segmentation used for Dixon; '
              'tissue masks are the MR tissue segmentation registered to PET. Dixon FF uses the MR segmentation in MR space; median Dice of the organ definitions: ')
             + ', '.join(f'{k} {f(v, 2)}' for k, v in m['dice_median'].items()) + ('。甲状腺无 MR 标签（FF 缺失）。PET/CT 中 SUV 与 HU 用同一套 CT 分割。' if zh else
             '. Thyroid has no MR label (FF missing). PET/CT: SUV and HU from the same CT segmentation.'))
    L.append(('\n## 2. 质控\n' if zh else '\n## 2. QC\n'))
    bn = q['PETMRI']['brain_noise_floor']
    L.append((f"- 皮下脂肪 FF 中位数的分位数（1/5/50/95%）：{', '.join(f(v, 1) for v in q['PETMRI']['sat_median_quantiles'].values())}%；< 70% 者 {q['PETMRI']['sat_below_70']} 人。"
              f"\n- 噪声底（脑 FF 中位数）：中位 {f(bn.get('50%'), 1)}%，P25–P75 {f(bn.get('25%'), 1)}–{f(bn.get('75%'), 1)}%（脑缺失 {q['PETMRI']['brain_missing']} 人）。"
              f"\n- PET/CT：肝 HU 异常 {q['PETCT']['liver_flag']} 人。") if zh else
             (f"- Subcutaneous FF median quantiles (1/5/50/95%): {', '.join(f(v, 1) for v in q['PETMRI']['sat_median_quantiles'].values())}%; < 70% in {q['PETMRI']['sat_below_70']}."
              f"\n- Noise floor (brain FF median): median {f(bn.get('50%'), 1)}%, IQR {f(bn.get('25%'), 1)}-{f(bn.get('75%'), 1)}% (brain missing {q['PETMRI']['brain_missing']})."
              f"\n- PET/CT: implausible liver HU in {q['PETCT']['liver_flag']}."))
    L.append('\n## 3. 脂肪指标的年龄变化（68 vs 41 岁）\n' if zh else '\n## 3. Age change of fat indices (68 vs 41 years)\n')
    L.append(table(K, ['cohort', 'organ', 'n', 'contrast', 'ci_low', 'ci_high', 'contrast_std', 'q_age']))
    L.append('\n' + table(Cr, ['cohort', 'organ', 'n', 'median', 'spearman_BMI', 'spearman_R7_fatlike'] if 'spearman_R7_fatlike' in Cr else ['cohort', 'organ', 'n', 'median', 'spearman_BMI']))
    L.append('\n## 4. 中介分析：6 条预先指定的边\n' if zh else '\n## 4. Mediation: six pre-specified edges\n')
    k6 = P[P.edge.isin(KEY6)].copy()
    L.append(table(k6, ['cohort', 'edge', 'group', 'n', 'a_total_fullsample', 'a_total', 'a_total_ci_low', 'a_total_ci_high', 'a_adj', 'a_adj_ci_low', 'a_adj_ci_high',
                        'proportion', 'prop_ci_low', 'prop_ci_high', 'b_i', 'b_j']))
    L.append(('\n- a_total_fullsample 为全样本（不要求中介可得）的总效应，与子集上的 a_total 比较可区分"换样本"与"加中介"。b_i、b_j 为线性中介模型中脂肪指标的系数（调整年龄后与 W 的关联方向）。' if zh else
              '\n- a_total_fullsample: total effect in the full sample (mediator not required); comparison with a_total separates sample change from adjustment. b_i, b_j: '
              'coefficients of the fat indices in the linear-mediator model (direction of association with W after age adjustment).'))
    L.append('\n### 敏感性（点估计）\n' if zh else '\n### Sensitivity (point estimates)\n')
    L.append(table(Sens, ['cohort', 'variant', 'edge', 'n', 'a_total', 'a_adj', 'proportion_raw']))
    L.append('\n## 5. 105 条边汇总\n' if zh else '\n## 5. Summary over 105 edges\n')
    L.append(table(S, ['cohort', 'mediator', 'prop_convergent_median', 'prop_divergent_median', 'difference', 'ci_low', 'ci_high', 'n_convergent', 'n_divergent', 'B']))
    L.append('\n## 6. 按 §6 预先锁定规则的归类\n' if zh else '\n## 6. Classification by the pre-locked section-6 rules\n')
    L.append(table(cls.assign(name=cls.rule.map(ZH if zh else EN), res=cls.met.map({True: '成立' if zh else 'met', False: '不成立' if zh else 'not met'})),
                   ['name', 'res', 'detail'], ['规则' if zh else 'Rule', '结果' if zh else 'Result', '依据' if zh else 'Basis']))
    L.append('\n## 7. 技术混杂与局限\n' if zh else '\n## 7. Technical confounding and limitations\n')
    lim = (['PET/MRI 的衰减校正图来自 Dixon 脂水分割，器官 FF 可能通过衰减校正与 SUV 存在技术性耦合；PET/CT 用 CT 衰减校正，其结果是不受此混杂影响的独立检验。',
            'Dixon FF 为幅值图像上的信号脂肪分数 fat/(fat+water)，未做 T2*、T1 偏倚与噪声校正，不等同于定量 PDFF（脂肪组织约 75–80% 而非 ~95%，低脂器官受噪声底约 5% 抬高）。',
            '椎体 HU 同时受骨髓脂肪化与骨量丢失影响（−HU 升高可来自任一过程）；椎体 Dixon FF 含骨皮质与椎间结构的部分容积。',
            'PET/MRI 年龄分析的器官掩膜与 Dixon 用的 MR 分割不是同一套（见 §1 Dice），胰腺、肾上腺、椎体一致性较低。',
            'PET/CT 样本量 220，区间宽属预期。横断面统计中介，不作因果解释。'] if zh else
           ['PET/MRI attenuation maps derive from the Dixon fat-water segmentation, so organ FF may be technically coupled to SUV via attenuation correction; '
            'PET/CT uses CT-based attenuation correction and is an independent test free of this confound.',
            'Dixon FF is a magnitude-based signal fat fraction fat/(fat+water) without T2*, T1-bias or noise correction, not quantitative PDFF (adipose tissue ~75-80%, '
            'low-fat organs raised by a ~5% noise floor).',
            'Vertebral HU reflects both marrow fat and bone loss; vertebral Dixon FF includes partial volume of cortex and discs.',
            'PET/MRI age-analysis organ masks are not the MR segmentation used for Dixon (Dice in section 1); agreement is lowest for pancreas, adrenal glands and vertebrae.',
            'PET/CT n = 220, wide intervals expected. Cross-sectional statistical mediation; no causal interpretation.'])
    L += ['- ' + x for x in lim]
    return '\n'.join(L) + '\n'


METHODS = """# R8 methods

**Organ fat indices.** In the PET/MRI cohort (E7 sample) organ fat content was estimated from the two-point Dixon water and fat magnitude images acquired for attenuation correction and anatomy (T1 wfi3d). The voxel-wise signal fat fraction FF = fat / (fat + water) (voxels with a non-positive denominator excluded, clipped to 0-100%) was summarised as the median within each organ mask of the MR segmentation (TotalSegmentator total_mr and tissue types; kidneys, adrenal glands and lungs merged left/right; intestine = small bowel + duodenum + colon), after one-voxel 3D erosion to reduce partial volume (sensitivity: no erosion and two voxels); masks with < 50 voxels were set missing. Because no T2*, T1 or noise correction was applied, we refer to this quantity as Dixon fat fraction, not PDFF. Fat-water swaps were detected from the subcutaneous adipose FF per 10-cm craniocaudal band: bands with a median below 50% were removed voxel-wise from all organs, and participants with global swap patterns (subcutaneous median < 50%, liver or skeletal-muscle median > 60%, or >= half of the bands swapped) were excluded ({n_swap} participants; local swaps in {n_local}). In the PET/CT cohort the CT fat index was the negative median HU within each CT-space organ mask (the masks of the PET/CT network analysis) after one-voxel erosion, restricted to -250 to 250 HU (vertebrae: interior after two-voxel erosion, -250 to 1,000 HU).

**Mediation.** Edges were the existing individual similarities W = exp(-ED). For each edge, the total age effect was the GAM contrast between 68 and 41 years (W ~ s(age) + sex + BMI [+ scanner]; cubic regression spline, k = 6; REML) divided by the SD of the edge in the PET/MRI discovery sample, estimated in participants with both organ fat indices available; the adjusted effect added s(F_i) + s(F_j) (k = 4) of the two organs' fat indices. The proportion explained, (a_total - a_adj) / a_total, was reported when the bootstrap CI of a_total excluded zero; 95% percentile intervals came from 2,000 stratified subject bootstraps in which both models were refitted. Convergent and divergent edges were defined by Figure 1; their median proportions were compared with the same bootstrap. Sensitivity analyses used linear mediators, single-organ adjustment, alternative erosion, and, in PET/CT, omission of the vertebral index and a spleen-referenced liver index. This is a cross-sectional statistical decomposition and not a causal mediation analysis.
"""

LEGEND = """# Figure 3 f legend (draft)

**f**, Proportion of the age effect (41 to 68 years) of pre-specified convergent edges (pancreas-skeletal muscle, skeletal muscle-vertebrae, pancreas-subcutaneous and pancreas-visceral adipose tissue) and divergent control edges (spleen-pancreas, spleen-vertebrae) explained by the two organs' fat indices: Dixon signal fat fraction in PET/MRI (n = {n_mri}) and negative CT attenuation in PET/CT (n = {n_ct}). Points, total and fat-adjusted standardized age contrasts (GAM, / discovery SD); bars, 95% subject-bootstrap intervals (2,000). Proportions are shown only when the total effect interval excludes zero. Inset, median proportion for all Figure 1 convergent versus divergent edges. Dixon FF is a magnitude-based signal fat fraction (not PDFF); PET/MRI attenuation correction is Dixon-based, whereas PET/CT (CT-based attenuation correction) provides an independent test. Cross-sectional statistical mediation, not causal.
"""


def acceptance(R, cls):
    m, q = R['map'], R['qc']
    L = ['# R8 验收报告', f'\n运行目录：`{RUN}`　config_hash：{config_hash()}　生成：{datetime.datetime.now():%F %T}', '\n## 1. 第 0 步核实\n']
    L.append(f"1. PID 映射：{m['pid_mapping']}。PET/MRI {m['n_PETMRI']} 人中 Dixon 水相+脂相+MR 器官/组织分割齐全且网格一致：{m['PETMRI_status'].get('ok', 0)}；"
             f"排除：{m['PETMRI_status'].get('excluded', 0)}。特殊情况：" + '; '.join(f"{r['PID']}: {r['reason']}" for r in m['PETMRI_reasons']))
    L.append(f"2. 解剖定义：{m['age_mask_definition']} Dice 中位数（40 人，PET 空间）：" + ', '.join(f'{k} {v:.2f}' for k, v in m['dice_median'].items()) + '。')
    L.append('3. 标签映射：见 00_mapping/label_mapping.csv（MR：脑 50、脾 1、肾 2+3、肝 5、胃 6、胰腺 7、肾上腺 8+9、肺 10+11、肠 13+14+15、心脏 22、椎体 19；'
             '组织 1/2/3；甲状腺在 total_mr 中无标签。CT：与 PET/CT 网络分析的 CT_ROI 完全相同）。')
    L.append('4. 水相/脂相/分割 shape 与 affine：逐人核对，不一致者排除（见 mapping_PETMRI.csv grid_consistent）。')
    L.append(f"5. PET/CT：CT_WB 与 CT 空间器官/组织分割 {m['PETCT_status']}；扫描仪 {m['PETCT_scanner']}。")
    L.append('\n## 2. 逐条对照\n')
    items = [('§0.3 只读、输出路径', '全部输出在 R8_fat_mediation/；未调用参考代码 calculate_PDFF（自行实现同一公式，不写 /home/hanfei/data/result）', '完成'),
             ('§0.4 边与模型', 'W 读自既有 all_connectomes.npz；GAM 用 R5 冻结库 RHS；σ 来自 E7 R5 frozen_age_axis', '完成'),
             ('§2 FF', '分母≤0 设缺失；截断 [0,1]；腐蚀 0/1/2；<50 体素缺失；中位数/均值/P25/P75/体素数', '完成'),
             ('§2.4 质控', f"全局翻转排除 {q['PETMRI']['global_swap']}；局部翻转 {q['PETMRI']['local_swap_subjects']} 人（去除受影响 10 cm 段体素）；脑噪声底；20 人质控图 03_qc/ff_png", '完成（局部翻转处理见偏离）'),
             ('§3 HU', '−250..250；椎体腐蚀 2、−250..1000；CT 脂肪指数 = −HU；肝−脾敏感性；肝 HU 质控', '完成'),
             ('§4 描述', '年龄模型、曲线 45–88、FF–BMI 相关、与 R7 脂肪样比例的 Spearman', '完成'),
             ('§5 中介', '6 条预先指定边 + 105 条边；bootstrap 2000；a/b 路径；敏感性；汇总比较', '完成（敏感性为点估计）'),
             ('§5.7 技术混杂说明', '写入结果报告 §7', '完成'),
             ('§7 核对图', '06_figures/Check1–5', '完成'), ('§9 源数据', '07_source_data/fig3/ 4 个文件', '完成'), ('§10 报告', '中/英结果、方法、图注、本报告', '完成')]
    L.append(table(pd.DataFrame(items, columns=['条目', '内容', '状态']), ['条目', '内容', '状态']))
    L.append('\n## 3. 偏离与决定\n')
    L += ['- 局部脂水翻转：试跑 20 人中 5 人在身体两端（足/小腿、头顶）出现局部翻转。若按"翻转者整体排除"会失去约 1/4 样本；改为去除受影响 10 cm 段内所有体素（对所有器官），'
          '只在全局翻转时整人排除。此规则在看中介结果之前（试跑质控阶段）写入配置。',
          '- 甲状腺：MR total_mr 无甲状腺标签，PET/MRI 中甲状腺 FF 缺失；105 边汇总中甲状腺相关边只调整另一器官。',
          '- 敏感性分析（线性、单器官、腐蚀 0/2、去椎体、肝−脾）只做点估计，不做 bootstrap。',
          '- bootstrap 分层：PET/MRI 按性别，PET/CT 按性别 × 扫描仪（与 R5 一致）；每次重抽样后各边在其完整病例子集上拟合。',
          '- 解释比例只在总效应 bootstrap 区间不含 0 时报告；汇总比较的合格边集合固定为点估计时合格的边。']
    L.append('\n## 4. 需要你确认的事项\n')
    L.append('- PET/MRI 年龄分析的器官掩膜与 Dixon 所用 MR 分割不是同一套（胰腺 Dice 约 0.7、椎体约 0.4）。若需要完全相同的解剖定义，需要 MR→PET 的配准变换（当前未找到），可将 FF 图重采样到 PET 空间后用年龄分析掩膜重算。')
    return '\n'.join(L) + '\n'


def main():
    ensure_dirs()
    R = dict(map=rjs(RUN / '00_mapping' / 'mapping_summary.json'), qc=rjs(RUN / '03_qc' / 'qc_summary.json'),
             P=pd.read_csv(RUN / '05_mediation' / 'mediation_105_edges.csv'), S=pd.read_csv(RUN / '05_mediation' / 'mediation_summary.csv'),
             K=pd.read_csv(RUN / '04_fat_descriptives' / 'fat_index_contrasts.csv'), Cr=pd.read_csv(RUN / '04_fat_descriptives' / 'fat_index_correlations.csv'),
             Sens=pd.read_csv(RUN / '05_mediation' / 'mediation_sensitivity_key6.csv'))
    cls = classify(R['P'], R['S']); cls.to_csv(RP / 'section6_classification.csv', index=False)
    (RP / 'R8_results_zh.md').write_text(results('zh', R, cls)); (RP / 'R8_results_en.md').write_text(results('en', R, cls))
    nm = int(R['P'][(R['P'].cohort == 'PETMRI')].n.max()); nc = int(R['P'][(R['P'].cohort == 'PETCT')].n.max())
    (RP / 'R8_methods_en.md').write_text(METHODS.format(n_swap=R['qc']['PETMRI']['global_swap'], n_local=R['qc']['PETMRI']['local_swap_subjects']))
    (RP / 'R8_figure_legend_en.md').write_text(LEGEND.format(n_mri=nm, n_ct=nc))
    (RP / '验收报告.md').write_text(acceptance(R, cls))
    st = rjs(RUN / 'logs' / 'started.json') if (RUN / 'logs' / 'started.json').exists() else {}
    js(dict(status='complete', config_hash=config_hash(), pilot=PILOT, started=st.get('started'), finished=datetime.datetime.now().isoformat(),
            exclusion_E7=sorted(pd.read_csv(EXCL / 'E7.csv').PID), code_sha256={p.name: sha(p) for p in sorted(CODE.rglob('*')) if p.is_file() and p.suffix in ('.py', '.R', '.sh')},
            output_sha256={str(p.relative_to(RUN)): sha(p) for p in sorted(RUN.rglob('*')) if p.is_file() and p.suffix in ('.csv', '.json', '.pdf', '.md')
                           and 'cache' not in p.parts and 'rfit' not in p.parts}, classification=cls.to_dict('records')), RUN / 'complete.json')
    mark('08_report'); print(cls.to_string(), flush=True)


if __name__ == '__main__':
    main()
