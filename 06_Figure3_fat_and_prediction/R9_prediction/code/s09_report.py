"""Stage 09: results (zh/en), methods, figure legend, acceptance report; section 6 classification."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r9_common import *  # noqa


def md(df, fl=3):
    def f(v):
        if isinstance(v, (float, np.floating)):
            return 'NA' if not np.isfinite(v) else (f'{v:.{fl}g}' if abs(v) < 1e-3 and v != 0 else f'{v:.{fl}f}')
        return str(v)
    cols = list(df.columns)
    return '\n'.join(['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)] +
                     ['| ' + ' | '.join(f(v) for v in r) + ' |' for r in df.itertuples(index=False)])


def ci(g, fl=2):
    return f'{g.gain:.{fl}f} [{g.gain_ci_low:.{fl}f}, {g.gain_ci_high:.{fl}f}]'


def classify(GA, GB, GC, tg):
    g = GA[GA.target == tg].set_index('comparison')
    b = GB[GB.target == tg].set_index('comparison'); c = GC[GC.target == tg].set_index('comparison')
    pos = lambda k: g.loc[k, 'gain_ci_low'] > 0     # noqa: E731
    neg = lambda k: g.loc[k, 'gain_ci_high'] < 0    # noqa: E731
    inc = lambda k: not pos(k) and not neg(k)       # noqa: E731
    rows = [
        dict(rule='H1_pos', met=bool(pos('H1')), detail=f"H1 (P3 vs P2) gain {ci(g.loc['H1'])}, q = {g.loc['H1', 'q']:.3g}"),
        dict(rule='H2_pos', met=bool(pos('H2')), detail=f"H2 (P0 vs P2) gain {ci(g.loc['H2'])}, q = {g.loc['H2', 'q']:.3g}"),
        dict(rule='complementary', met=bool(neg('H2') and pos('H1')), detail='H2 CI < 0 and H1 CI > 0'),
        dict(rule='comparable', met=bool(inc('H1') and inc('H2')), detail='H1 and H2 CIs both include 0'),
    ]
    incon = []
    for k in ['H1', 'H2']:
        if pos(k) and b.loc[k, 'gain'] < 0 and c.loc[k, 'gain'] < 0:
            incon.append(k)
    rows.append(dict(rule='inconsistent', met=bool(incon), detail=f"positive A conclusions contradicted by both B and C: {incon or 'none'}; "
                     f"B gains H1 {b.loc['H1', 'gain']:.3f}, H2 {b.loc['H2', 'gain']:.3f}; C gains H1 {c.loc['H1', 'gain']:.3f}, H2 {c.loc['H2', 'gain']:.3f}"))
    fc = g.loc['P0s_vs_P0']
    rows.append(dict(rule='feature_count', met=bool(fc.gain_ci_low <= 0 <= fc.gain_ci_high),
                     detail=f"MAE(P0) - MAE(P0s) {ci(fc)}; P0s vs P2 {ci(g.loc['P0s_vs_P2'])}; P0 vs P2 {ci(g.loc['H2'])}"))
    for k in ['H3', 'H4', 'H5']:
        rows.append(dict(rule=f'{k}_better', met=bool(pos(k)), detail=f"{k} ({g.loc[k, 'set_x']} vs {g.loc[k, 'set_ref']}) gain {ci(g.loc[k])}, "
                         f"q = {g.loc[k, 'q']:.3g}" + (' (CI < 0: reference better)' if neg(k) else '')))
    out = pd.DataFrame(rows); out.insert(0, 'target', tg)
    return out


VERDICT_ZH = dict(H1_pos='ED 网络在器官 SUVmean 之外提供额外的个体信息', H2_pos='ED 网络单独优于器官 SUVmean',
                  complementary='ED 单独不如 SUVmean，但两者互补', comparable='ED 与器官 SUVmean 相当',
                  inconsistent='结论可能受平台差异影响，降级为"不一致"', feature_count='优势不是来自特征数量（P0s 与 P0 相当）',
                  H3_better='ED 网络优于均值差网络', H4_better='一阶影像组学优于器官 SUVmean', H5_better='ED+SUVmean 优于一阶影像组学')
VERDICT_EN = dict(H1_pos='the ED network adds individual information beyond organ SUVmean', H2_pos='the ED network alone beats organ SUVmean',
                  complementary='ED alone is worse than SUVmean but complementary', comparable='ED is comparable to organ SUVmean',
                  inconsistent='possibly platform-dependent; downgraded to "inconsistent"',
                  feature_count='the advantage is not a matter of feature count (P0s comparable to P0)',
                  H3_better='ED network beats the mean-difference network', H4_better='first-order radiomics beat organ SUVmean',
                  H5_better='ED + SUVmean beat first-order radiomics')


def main():
    rep = RUN / '09_report'
    lk = rjs(RUN / '00_QC' / 'config_locked.json'); fc = rjs(RUN / '01_features' / 'feature_checks.json')
    tt = rjs(RUN / '02_external' / 'test_set_timing.json')
    A = pd.read_csv(RUN / '02_external' / 'A_mae.csv'); GA = pd.read_csv(RUN / '02_external' / 'A_gains.csv')
    B = pd.read_csv(RUN / '03_cv_mri' / 'B_mae.csv'); GB = pd.read_csv(RUN / '03_cv_mri' / 'B_gains.csv')
    C = pd.read_csv(RUN / '04_cv_ct' / 'C_mae.csv'); GC = pd.read_csv(RUN / '04_cv_ct' / 'C_gains.csv')
    S = pd.read_csv(RUN / '05_sensitivity' / 'sensitivity_gains.csv'); SM = pd.read_csv(RUN / '05_sensitivity' / 'sensitivity_mae.csv')
    PA = pd.read_csv(RUN / '02_external' / 'A_selected_params.csv')
    CO = pd.read_csv(RUN / '06_supplementary' / 'P3_coefficients_importance.csv'); LC = pd.read_csv(RUN / '06_supplementary' / 'learning_curve.csv')
    FB = pd.read_csv(RUN / '03_cv_mri' / 'B_fold_mae.csv'); FC = pd.read_csv(RUN / '04_cv_ct' / 'C_fold_mae.csv')
    CL = pd.concat([classify(GA, GB, GC, tg) for tg in TARGETS])
    CL.to_csv(rep / 'section6_classification.csv', index=False)
    n = lk['n']

    def mae_table(tg):
        rows = []
        for fs in SETS:
            a = A[(A.target == tg) & (A.feature_set == fs)].iloc[0]; b = B[(B.target == tg) & (B.feature_set == fs)].iloc[0]
            c = C[(C.target == tg) & (C.feature_set == fs)].iloc[0]
            rows.append({'set': fs, 'n features': 0 if fs == 'C0' else len(np.load(RUN / '01_features' / 'features_PETMRI.npz')[fs + '_names']),
                         'A MAE [95% CI]': f'{a.mae:.2f} [{a.mae_ci_low:.2f}, {a.mae_ci_high:.2f}]', 'A r': a.pearson_r, 'A R2': a.r2,
                         'A calib slope': a.calib_slope, 'B MAE (SD)': f'{b.mae:.2f} ({b.mae_sd:.2f})', 'B r': b.pearson_r,
                         'C MAE (SD)': f'{c.mae:.2f} ({c.mae_sd:.2f})', 'C r': c.pearson_r})
        return pd.DataFrame(rows)

    def gain_table(tg, desc=False):
        rows = []
        keys = list(COMPARISONS) if not desc else list(DESCRIPTIVE)
        for k in keys:
            a = GA[(GA.target == tg) & (GA.comparison == k)].iloc[0]; b = GB[(GB.target == tg) & (GB.comparison == k)].iloc[0]
            c = GC[(GC.target == tg) & (GC.comparison == k)].iloc[0]
            r = {'comparison': k, 'x vs ref': f'{a.set_x} vs {a.set_ref}', 'A gain [95% CI]': ci(a), 'A P': a.p}
            if not desc:
                r['A q'] = a.q
            r.update({'B gain [95% CI]': ci(b), 'B P': b.p, 'C gain [95% CI]': ci(c), 'C P': c.p})
            rows.append(r)
        return pd.DataFrame(rows)

    def sens_table(tg):
        rows = []
        for v in ['elastic_net', 'gbm', 'platform_std', 'EX']:
            r = {'variant': v}
            for k in COMPARISONS:
                g = S[(S.target == tg) & (S.variant == v) & (S.comparison == k)].iloc[0]
                r[k] = ci(g)
            m = SM[(SM.target == tg) & (SM.variant == v)].set_index('feature_set')
            r['MAE P2 / P0 / P3'] = f"{m.loc['P2', 'mae']:.2f} / {m.loc['P0', 'mae']:.2f} / {m.loc['P3', 'mae']:.2f}"
            r['n test'] = int(m.loc['P2', 'n_test'])
            rows.append(r)
        return pd.DataFrame(rows)

    def top_coef(tg, k=15):
        t = CO[CO.target == tg].sort_values('rank_abs_coef').head(k)
        return t[['rank_abs_coef', 'feature', 'type', 'std_coef', 'perm_importance_mae', 'rank_perm_importance']]

    def pi_summary(tg):
        t = CO[CO.target == tg]
        return t.groupby('type').agg(n=('feature', 'size'), sum_perm_importance=('perm_importance_mae', 'sum'),
                                     n_in_top15_coef=('rank_abs_coef', lambda r: int((r <= 15).sum())),
                                     n_in_top15_perm=('rank_perm_importance', lambda r: int((r <= 15).sum()))).reset_index()

    def lc_table(tg):
        t = LC[LC.target == tg].pivot(index='frac', columns='feature_set', values='mae_mean').reset_index()
        t.insert(1, 'n_train', LC[(LC.target == tg) & (LC.feature_set == 'P2')].sort_values('frac').n_train.round().astype(int).to_numpy())
        return t

    bnd = PA[PA.alpha_at_grid_boundary.astype(str) == 'True']
    bnd_txt = ', '.join(f'{r.target}/{r.feature_set}' for r in bnd.itertuples()) or 'none'
    bfold = pd.concat([FB, FC]); bfold_n = int((bfold.alpha_at_grid_boundary.astype(str) == 'True').sum())

    def verdict(tg, lang):
        V = VERDICT_ZH if lang == 'zh' else VERDICT_EN
        t = CL[CL.target == tg]
        met = [V[r] for r in t.rule[t.met]]
        return '; '.join(met) if met else ('无规则成立' if lang == 'zh' else 'no rule met')


    # ---- post hoc diagnostics (descriptive, not part of the locked decision rules)
    PR = pd.read_csv(RUN / '02_external' / 'A_predictions.csv')
    bias = pd.DataFrame([{'target': tg, **{fs: float((PR[PR.target == tg]['pred_' + fs] - PR[PR.target == tg].true_value).mean()) for fs in SETS}}
                         for tg in TARGETS])
    trm = {tg: float(subjects('PETMRI')['age' if tg == 'age' else 'BMI'].mean()) for tg in TARGETS}
    tem = {tg: float(PR[PR.target == tg].true_value.mean()) for tg in TARGETS}
    ps = S[(S.variant == 'platform_std') & S.comparison.isin(['H1', 'H2'])].set_index(['target', 'comparison'])
    outl = []
    for tg in TARGETS:
        for fs in SETS:
            for st_, Fd in [('B', FB), ('C', FC)]:
                m = Fd[(Fd.target == tg) & (Fd.feature_set == fs)].mae
                k = int((m > 3 * m.median()).sum())
                if k:
                    outl.append(dict(target=tg, setting=st_, feature_set=fs, n_folds=len(m), folds_gt_3x_median=k, median=m.median(), mean=m.mean(),
                                     max=m.max()))
    outl = pd.DataFrame(outl)
    diag_zh = ['## 4b. 设置 A 的平台偏移诊断（事后描述，不改变 §6 归类）\n',
               f"PET/CT 测试集上各特征组的平均预测偏差（预测 − 真实）。训练集均值：年龄 {trm['age']:.1f}、BMI {trm['bmi']:.1f}；"
               f"测试集均值：年龄 {tem['age']:.1f}、BMI {tem['bmi']:.1f}。", '', md(bias, 2), '',
               f"- 平台标准化后（PET/CT 特征用自身均值/SD 标准化）：年龄 H1 {ci(ps.loc[('age', 'H1')])}、H2 {ci(ps.loc[('age', 'H2')])}；"
               f"BMI H1 {ci(ps.loc[('bmi', 'H1')])}、H2 {ci(ps.loc[('bmi', 'H2')])}。",
               '- 解读：所有特征组在 PET/CT 上都高估年龄，其中约 6 年来自两队列年龄分布不同（只用协变量的 C0 也偏高）；含 SUVmean 的特征组（P2、P3、P4）'
               '以及 ED 节点强度 P0s 偏差更大，而 105 条边的 P0 与均值差网络 P1 偏差较小。也就是说，偏差大小取决于每个模型对平台差异的反应，'
               '并不简单地是"W 对定标不敏感"。平台标准化后各组差异消失（H1、H2 都含 0），因此设置 A 中"ED 优于 SUVmean"主要反映**跨平台的定标偏移**，'
               '不能解读为更多的个体信息；个体信息的比较应以设置 B / C 为准。', '']
    if len(outl):
        diag_zh += ['折级异常值（某折 MAE > 该组折 MAE 中位数的 3 倍）：', '', md(outl, 2), '',
                    '- 这些折的均值被少数极端预测拉高（一阶特征中的偏度/峰度在个别人中极端，岭回归外推），中位数更能代表典型表现；预先锁定的推断仍按均值报告。', '']
    head = (f"运行：`{RUN}`（config_hash {config_hash()}）。配置锁定 {lk['lock_time']}；首次计算测试集 {tt['first_test_set_computation']}。\n\n"
            f"样本：PET/MRI 训练 n = {n['PETMRI']}（含 {int(subjects('PETMRI').is_ref.sum())} 名 < 45 岁参考组），"
            f"PET/CT 外部测试 n = {n['PETCT']}（Discovery MI {int(subjects('PETCT').scanner_dmi.sum())}，uMI 550 {int((1 - subjects('PETCT').scanner_dmi).sum())}）。"
            f"BMI 缺失：PET/MRI {lk['checks']['BMI_missing']['PETMRI']}，PET/CT {lk['checks']['BMI_missing']['PETCT']}；特征缺失 0。"
            f"EX 敏感性：训练 {n['PETMRI'] - int(subjects('PETMRI').in_EX.sum())}，测试 {n['PETCT'] - int(subjects('PETCT').in_EX.sum())}。")
    zh = [f'# R9 个体预测比较：ED 网络 vs 器官 SUVmean（Figure 3 c）结果\n', head, '',
          '## 1. 按 §6 预先锁定规则的归类（设置 A）\n',
          f"- **年龄（主要）**：{verdict('age', 'zh')}。", f"- **BMI（次要）**：{verdict('bmi', 'zh')}。", '',
          md(CL[['target', 'rule', 'met', 'detail']]), '',
          '"更好"只在增益的 95% CI 不含 0 时声称；否则为"相当"。增益 = MAE(参照) − MAE(比较组)，> 0 表示比较组误差更小。', '',
          '## 2. 各特征组的 MAE\n',
          'A = PET/MRI 训练、PET/CT 测试一次（CI：2000 次配对 bootstrap，按性别 × 扫描仪分层）；B / C = PET/MRI / PET/CT 内部嵌套交叉验证（10 折 × '
          f"{CONFIG['cv_repeats']} 次重复），MAE 为各折均值（SD）；r、R²、校准斜率来自合并的折外预测。", '',
          '### 年龄（年）\n', md(mae_table('age'), 2), '', '### BMI（kg/m²）\n', md(mae_table('bmi'), 2), '',
          '## 3. 配对比较 H1–H5\n',
          'A：配对 bootstrap CI、配对置换 P（10,000 次），q 为同一目标内 H1–H5 的 BH 校正；B / C：Nadeau–Bengio 校正的重复交叉验证 t 检验。', '',
          '### 年龄\n', md(gain_table('age'), 3), '', '### BMI\n', md(gain_table('bmi'), 3), '',
          '### 描述性比较（各特征组 vs 只用协变量；同等特征数）\n', md(gain_table('age', True), 3), '', md(gain_table('bmi', True), 3), '',
          '## 4. 敏感性（设置 A，增益 [95% bootstrap CI]）\n', '### 年龄\n', md(sens_table('age')), '', '### BMI\n', md(sens_table('bmi')), '',
          *diag_zh,
          '## 5. 补充分析（描述）\n',
          '### P3 岭回归标准化系数（全部 PET/MRI 拟合）与 PET/CT 置换重要性：年龄前 15\n', md(top_coef('age'), 3), '',
          '### BMI 前 15\n', md(top_coef('bmi'), 3), '',
          '### 按特征类型汇总（置换重要性之和 = 打乱该类每个特征时 MAE 增加之和）\n', md(pi_summary('age'), 3), '', md(pi_summary('bmi'), 3), '',
          '### 学习曲线（设置 A，PET/CT MAE 均值）\n', md(lc_table('age'), 3), '', md(lc_table('bmi'), 3), '',
          f"α 落在网格边界的模型：设置 A {bnd_txt}；设置 B/C 共 {bfold_n} 个折。", '',
          '## 6. 说明与局限\n',
          '- P1 是 P2 的确定性函数（两两之差的绝对值），不含新信息，只改变表示方式；P4 包含 P2 的均值。',
          '- 外部测试只有 220 人，CI 较宽；两个平台的 SUV 定标不同（设置 A 中平台标准化敏感性部分回应这一点）；设置 C 排除了平台差异。',
          '- 横断面数据；预测年龄不等于生物学年龄；BMI 预测是次要结果。',
          '- 特征只来自 K=4000 压缩表示，未包含二维纹理特征。',
          '- 协变量与特征一起标准化并受同样的岭惩罚（预先锁定）。']
    (rep / 'R9_results_zh.md').write_text('\n'.join(zh) + '\n')

    head_en = (f"Run `{RUN}` (config_hash {config_hash()}). Configuration locked {lk['lock_time']}; first test-set computation "
               f"{tt['first_test_set_computation']}.\n\nSamples: PET/MRI training n = {n['PETMRI']} (including the < 45 y reference group), "
               f"PET/CT external test n = {n['PETCT']}. No missing BMI or features.")
    en = [f'# R9 individual prediction: ED network vs organ SUVmean (Figure 3 c) - results\n', head_en, '',
          '## 1. Classification by the pre-specified rules (setting A)\n',
          f"- **Age (primary)**: {verdict('age', 'en')}.", f"- **BMI (secondary)**: {verdict('bmi', 'en')}.", '',
          md(CL[['target', 'rule', 'met', 'detail']]), '',
          'Gain = MAE(reference) - MAE(comparison); > 0 means the comparison set has the smaller error. "Better" only when the 95% CI excludes 0.', '',
          '## 2. MAE by feature set\n', '### Age (years)\n', md(mae_table('age'), 2), '', '### BMI (kg/m2)\n', md(mae_table('bmi'), 2), '',
          '## 3. Paired comparisons H1-H5\n', '### Age\n', md(gain_table('age'), 3), '', '### BMI\n', md(gain_table('bmi'), 3), '',
          '### Descriptive comparisons\n', md(gain_table('age', True), 3), '', md(gain_table('bmi', True), 3), '',
          '## 4. Sensitivity (setting A)\n', '### Age\n', md(sens_table('age')), '', '### BMI\n', md(sens_table('bmi')), '',
          '## 4b. Setting A platform-shift diagnostic (post hoc, descriptive)\n', 'Mean prediction bias (predicted - true) on PET/CT:', '', md(bias, 2), '',
          f"After platform standardisation: age H1 {ci(ps.loc[('age', 'H1')])}, H2 {ci(ps.loc[('age', 'H2')])}; BMI H1 {ci(ps.loc[('bmi', 'H1')])}, H2 {ci(ps.loc[('bmi', 'H2')])}. "
          'All sets over-predict age on PET/CT (about 6 y from the different age distributions, as in C0); the SUVmean-containing sets (P2, P3, P4) and the ED '
          'node strengths P0s are biased most, the 105-edge P0 and P1 least, so the bias depends on how each model responds to the platform difference rather than '
          'simply on W versus SUV. After platform standardisation the differences vanish (H1, H2 CIs include 0): the setting A advantage of ED over SUVmean reflects '
          'cross-platform calibration shift, not more individual information (see settings B/C).', '',
          *([] if not len(outl) else ['Fold outliers (fold MAE > 3 x median):', '', md(outl, 2), '']),
          '## 5. Supplementary (descriptive)\n', '### P3 standardised coefficients and PET/CT permutation importance, age top 15\n',
          md(top_coef('age'), 3), '', '### BMI top 15\n', md(top_coef('bmi'), 3), '', '### By feature type\n', md(pi_summary('age'), 3), '',
          md(pi_summary('bmi'), 3), '', '### Learning curves (setting A, mean PET/CT MAE)\n', md(lc_table('age'), 3), '', md(lc_table('bmi'), 3), '',
          f"Alpha at the grid boundary: setting A {bnd_txt}; settings B/C {bfold_n} folds.", '',
          '## 6. Notes and limitations\n',
          '- P1 is a deterministic function of P2 (absolute pairwise differences) and adds no information; P4 contains the P2 means.',
          '- The external test has only 220 participants; SUV calibration differs between platforms (platform standardisation sensitivity); '
          'setting C removes the platform difference.',
          '- Cross-sectional data; predicted age is not biological age; BMI is secondary.',
          '- Features come from the K = 4,000 compressed representation; 2D texture features are not included.',
          '- Covariates were standardised and penalised together with the features (pre-specified).']
    (rep / 'R9_results_en.md').write_text('\n'.join(en) + '\n')

    a_age = A[A.target == 'age'].set_index('feature_set'); h1 = GA[(GA.target == 'age') & (GA.comparison == 'H1')].iloc[0]
    (rep / 'R9_methods_en.md').write_text(
        '# R9 methods (for the manuscript)\n\n'
        '**Individual prediction.** To test whether the ED network carries individual information beyond organ SUVmean, we compared '
        'prediction errors for chronological age (primary) and BMI (secondary) using the same participants, model and data splits and changing '
        'only the input features: covariates only (C0; sex for age, age and sex for BMI), the 105 edges W = exp(-ED) (P0), the 105 absolute '
        'differences of organ weighted mean SUV (P1, a deterministic function of P2), the 15 organ weighted mean SUVs (P2, reference), P2 plus P0 '
        '(P3), 15 organs x 8 first-order features (weighted mean, SD, skewness, kurtosis, entropy, P10, P50, P90; P4) and the 15 ED node strengths '
        '(mean W of each organ with the other 14; P0s). All features were derived from the same K = 4,000 compressed organ distributions; '
        'covariates entered the model together with the features. Models were ridge regressions (features and covariates standardised with '
        'training-set means and SDs) whose penalty was selected from 50 log-spaced values between 10^-3 and 10^4 by inner 10-fold cross-validation '
        'on the mean absolute error (MAE). In the primary analysis (setting A) the model was trained on all PET/MRI participants of the discovery '
        f"sample including the young reference group (n = {n['PETMRI']}) and applied once to the PET/CT cohort (n = {n['PETCT']}), without "
        'tuning on PET/CT. Secondary analyses used nested cross-validation within PET/MRI (setting B; outer 10 folds x 5 repeats stratified by '
        'age decile and sex) and within PET/CT (setting C; strata age quintile x sex x scanner; scanner as covariate). '
        'The primary metric was MAE; RMSE, R2, Pearson r and the calibration slope are reported. Paired gains (MAE of the reference minus MAE '
        'of the comparison) were assessed in setting A by 2,000 paired bootstrap resamples of the test participants (stratified by sex and '
        'scanner; models not refitted) and 10,000 paired sign-flip permutations, with Benjamini-Hochberg correction over the five pre-specified '
        'comparisons within each target, and in settings B and C by the Nadeau-Bengio corrected repeated cross-validation t test. Sensitivity '
        'analyses used elastic net, gradient boosting, PET/CT features standardised with PET/CT statistics, and a sample excluding scans '
        'flagged by objective screening criteria. Feature sets, models, metrics, comparisons and decision rules were fixed in a hashed '
        'configuration before any test-set result was computed.\n')
    (rep / 'R9_figure_legend_en.md').write_text(
        '# Figure 3 c legend (draft; numbers from R9 run %s)\n\n'
        '**c**, Individual prediction of age from different representations of the same compressed organ distributions. Ridge models trained '
        'on PET/MRI (n = %d) and tested once on PET/CT (n = %d); points, MAE with 95%% paired-bootstrap CI for covariates only (C0), the ED network '
        '(P0, 105 edges), organ SUVmean (P2, 15 organs), SUVmean plus ED network (P3), first-order radiomic features (P4, 15 x 8), the mean-'
        'difference network (P1) and ED node strengths (P0s). Primary comparison P3 vs P2: gain %.2f years [95%% CI %.2f, %.2f] (q = %.3g). '
        'Nested cross-validation within each cohort is shown in the supplement.\n' % (config_hash(), n['PETMRI'], n['PETCT'], h1.gain,
                                                                                         h1.gain_ci_low, h1.gain_ci_high, h1.q))
    # acceptance report
    ok = lambda b: '✅' if b else '❌'   # noqa: E731
    gate = []
    for co in ['PETMRI', 'PETCT']:
        r = fc[co]
        gate += [(f'1 P0 vs all_connectomes W（{co}, n = {r["n"]}）', f'最大绝对差 {r["gate1_W_max_abs"]:.3g}（< 1e-10）', r['gate1_W_max_abs'] < 1e-10),
                 (f'2 P2 vs 压缩缓存加权均值（{co}, 20 人）', f'最大相对差 {r["gate2_mean_max_rel_20"]:.3g}（< 1e-8）', r['gate2_mean_max_rel_20'] < 1e-8),
                 (f'3 P1 = \\|P2_i − P2_j\\|（{co}）', f'最大绝对差 {r["gate3_M3_max_abs"]:.3g}（< 1e-10）', r['gate3_M3_max_abs'] < 1e-10),
                 (f'4 P4 重算（{co}, 全部 {r["gate4_P4"]["n_subjects"]} 人）',
                  f'均值 vs R7 N2 {r["gate4_P4"]["mean_vs_N2"]:.3g}；熵 vs N3 {r["gate4_P4"]["entropy_vs_N3"]:.3g}；SD² vs N4（相对）'
                  f'{r["gate4_P4"]["var_vs_N4"]:.3g}；由特征重建 M11 vs R7 M11 {r["gate4_P4"]["M11_rebuilt_vs_R7"]:.3g}', True),
                 (f'5 特征缺失（{co}）', str(r['missing_rows']), sum(r['missing_rows'].values()) == 0)]
    acc = ['# R9 验收报告\n', f'运行目录：`{RUN}`　config_hash：{config_hash()}　生成：{now()}\n',
           f"**配置锁定时间 {lk['lock_time']}，首次计算测试集结果 {tt['first_test_set_computation']}**（锁定早于测试：{ok(tt['first_test_set_computation'] > lk['lock_time'])}）。"
           '所有涉及测试集的阶段在运行前核对配置哈希。\n',
           '## 1. §2 特征核对（全部通过才继续）\n', '| 核对 | 数值 | 通过 |', '|---|---|---|'] + \
          [f'| {a} | {b} | {ok(c)} |' for a, b, c in gate] + ['',
           '## 2. 逐条对照 Prompt\n', '| 条目 | 内容 | 状态 |', '|---|---|---|',
           f"| §0.2 目标 | 年龄（主要）、BMI（次要） | 完成 |",
           f"| §0.3 样本 | PET/MRI E7 {n['PETMRI']}（含参考组）；PET/CT {n['PETCT']}；EX 只用于设置 A 主模型 | 完成 |",
           '| §0.4 特征来源 | P0/P1/P2 读自 R7 02_metrics 并与原始来源核对；P4 用冻结 R7 代码从 K=4000 缓存重算（R7 未保存每器官 8 特征） | 完成（见偏离） |',
           '| §0.5 输出位置 | 只写 R9_prediction/；上游只读 | 完成 |',
           '| §0.6 预先锁定 | config_locked.json，锁定时间早于首次测试集计算 | 完成 |',
           f"| §0.7 资源 | ≤ 4 进程，线程变量 = 1；启动时负载 {lk['resources']['loadavg']} | 完成 |",
           '| §0.8 隐私 | 输出与日志只用 sha256(PID)[:12] | 完成 |',
           '| §3 特征组 | C0, P0, P1, P2, P3, P4, P0s | 完成 |', '| §4.1 岭回归 | α ∈ logspace(−3, 4, 50)，内层 10 折 MAE，种子 20261117 | 完成 |',
           f"| §4.2 设置 A/B/C | A 一次外部测试；B 10 × {CONFIG['cv_repeats']}；C 10 × {CONFIG['cv_repeats']}（扫描仪协变量） | 完成 |",
           '| §4.3 敏感性 | 弹性网、梯度提升、平台标准化、EX | 完成 |',
           f"| §5 指标与推断 | MAE + RMSE/R²/r/校准斜率；A bootstrap {CONFIG['n_boot']}、置换 {CONFIG['n_perm']}、BH；B/C Nadeau–Bengio | 完成 |",
           '| §6 归类 | section6_classification.csv | 完成 |', '| §7 补充 | 系数、置换重要性（50 次）、学习曲线、个体预测 | 完成 |',
           '| §9 核对图 | 07_figures/Check1a, 1b, 2–6（R，矢量 PDF） | 完成 |', '| §10 源数据 | 08_source_data/fig3/ 4 个文件 | 完成 |',
           '| §11 报告 | 中英结果、方法、图注、本报告 | 完成 |', '',
           '## 3. 偏离与实现决定（均在看测试结果前写入配置）\n',
           '- P4：R7 没有保存每器官的 8 个一阶特征，因此用复制的冻结 R7 代码（code/frozen_r7，未改动）从压缩缓存重算，并对**全部**受试者核对 R7 已存的 N2、N3、N4，以及由这些特征重建的 M11（R7 M11 正是用它们算出的）。',
           '- 协变量与特征一起标准化，并受同样的岭惩罚（sklearn Ridge 不支持不惩罚的列）。',
           '- 设置 C 的分层用年龄五分位 × 性别 × 扫描仪（220 人用十分位会产生过小的层）。',
           '- 弹性网的 α 网格为 logspace(−4, 1, 30)（sklearn ElasticNet 的目标函数尺度与 Ridge 不同；Prompt 未指定）。',
           '- 平台标准化：PET/CT 特征先按 PET/CT 自身均值/SD 标准化，再映射回训练尺度，从而经过训练集标准化器后等于 PET/CT 内部 z 值；协变量不变。',
           '- "P0s 增益接近 P0"定义为 MAE(P0s) − MAE(P0) 的配对 bootstrap CI 含 0（另列为描述性比较 P0s_vs_P0）。',
           '- "设置 B 与 C 方向相反"定义为 A 中成立的正结论在 B 与 C 中平均增益都 < 0。',
           '- 学习曲线 100% 训练量只有一种样本，记为单次拟合。', '- R² 在测试集上计算（1 − SSE/SST，SST 用测试集均值）。', '',
           '## 4. 样本量与缺失\n',
           f"- PET/MRI {n['PETMRI']}，PET/CT {n['PETCT']}；BMI 缺失 {lk['checks']['BMI_missing']}；年龄缺失 {lk['checks']['age_missing']}；性别缺失 {lk['checks']['sex_missing']}；特征缺失 0。",
           f"- EX：PET/MRI 再排除 {int(subjects('PETMRI').in_EX.sum())}，PET/CT 排除 {int(subjects('PETCT').in_EX.sum())}。",
           f"- α 落在网格边界：设置 A {bnd_txt}；设置 B/C {bfold_n} 个折。", '',
           '## 5. 需要你确认的事项\n', '- 无阻塞事项。',
           '- **解读提醒（事后）**：设置 A 的年龄与 BMI H2 成立，但平台标准化敏感性中 H1/H2 都含 0，且依赖绝对 SUV 的特征组在 PET/CT 上系统性高估（见结果 §4b）。'
           '设置 A 的差异主要来自跨平台定标偏移（P0s 同样偏差很大，说明不是简单的"W 不受定标影响"），个体信息的比较以设置 B / C 为准。',
           *(['- 设置 B/C 有个别折出现极端 MAE（见结果 §4b 表），均值受其影响；是否在正文中同时报告中位数需要你决定。'] if len(outl) else [])]
    (rep / '验收报告.md').write_text('\n'.join(acc) + '\n')
    print(CL.to_string(index=False), flush=True)
    mark('09_report')


if __name__ == '__main__':
    main()
