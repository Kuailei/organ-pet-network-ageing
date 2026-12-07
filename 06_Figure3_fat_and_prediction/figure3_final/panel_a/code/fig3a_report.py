"""Figure 3 a, step 3: report (no identity: code names only)."""
import json
import time
from pathlib import Path
import pandas as pd

OUT = Path('/mnt/HDD_1/HDD2_users/hanfei/age/figure3_final/panel_a')
PRIV = OUT / 'private'


def main():
    st = json.load(open(PRIV / 'selection_state.json')); rs = json.load(open(PRIV / 'render_state.json'))
    T = pd.read_csv(PRIV / 'code_to_PID_and_checks.csv').drop(columns=['PID'])
    S = pd.read_csv(OUT / 'fig3a_selection.csv')
    y, o = rs['primary']['young'], rs['primary']['old']
    ry, ro = T.set_index('code').loc[y], T.set_index('code').loc[o]
    dW = ro.W_from_cache - ry.W_from_cache
    W = st['windows']
    chk = T[['code', 'grid_consistent', 'pancreas_voxel_mean', 'pancreas_cache_mean', 'pancreas_mean_rel_diff', 'skeletal_muscle_voxel_mean',
             'skeletal_muscle_cache_mean', 'skeletal_muscle_mean_rel_diff', 'ED', 'W_from_cache', 'W_stored', 'W_abs_diff', 'pass']]

    def md(df):
        f = lambda v: f'{v:.4g}' if isinstance(v, float) else str(v)   # noqa: E731
        return '\n'.join(['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * df.shape[1]] +
                         ['| ' + ' | '.join(f(v) for v in r) + ' |' for r in df.itertuples(index=False)])

    sel = S.copy()
    for c in ['W', 'window_median', 'gam_fit', 'ED']:
        sel[c] = sel[c].round(3)
    sel['window_pct'] = sel.window_pct.round(0); sel['pancreas_dixon_ff_pct'] = sel.pancreas_dixon_ff_pct.round(1)
    txt = f"""# Figure 3 a 报告：胰腺–骨骼肌边的示例受试者

生成：{time.strftime('%Y-%m-%d %H:%M')}　选择规则配置哈希：**{st['config_hash']}**（规则全文见 `code/fig3a_select.py` 的 CONFIG）

## 1. 结果摘要

| | 年轻（主选） | 老年（主选） |
|---|---|---|
| 代号 | {y} | {o} |
| 年龄段 | {ry.window} | {ro.window} |
| 性别 | {ry.sex} | {ro.sex} |
| BMI 段 | {S.set_index('code').loc[y, 'bmi_band']} | {S.set_index('code').loc[o, 'bmi_band']} |
| W（ED） | {ry.W_from_cache:.3f}（{ry.ED:.3f}） | {ro.W_from_cache:.3f}（{ro.ED:.3f}） |
| 窗内中位数 / 百分位 | {ry.window_median:.3f} / {ry.window_pct:.0f} | {ro.window_median:.3f} / {ro.window_pct:.0f} |
| E7 边 GAM 在该年龄的拟合值 | {ry.gam_fit:.3f} | {ro.gam_fit:.3f} |
| 胰腺 Dixon FF（R8） | {ry.pancreas_ff:.1f}% | {ro.pancreas_ff:.1f}% |

**§2.3 方向检查**：W(老) − W(年轻) = {dW:+.3f}，{'与 Figure 1 方向一致（老年 > 年轻，趋同）' if dW > 0 else '与 Figure 1 方向相反（按规则不换人）'}。

**顺延**：{'无。' if not rs['skips'] else '; '.join(f'{k}: {v}' for k, v in rs['skips'].items())}8 位候选人的冠状、轴位图与分布逐一目视检查（`fig3a_candidates.pdf`），胰腺轮廓都落在胰腺区域，未见 §2.4 所列的错位、掩膜错误或截断。

## 2. 选择规则与各窗人数

- 样本：Stage 04 analysis_subjects（870）排除 E7 名单与 EX 名单（PET/MRI）。
- 性别：老年窗（70–76 岁，排除后，BMI ≤ 25）中人数较多的性别 → **{st['sex']}**。日志：{st['log'][0]}
- 年轻窗 {W['young']['window']}：n = {W['young']['n']}（BMI ≤ {W['young']['bmi_cap']:g}），W 中位数 {W['young']['median_W']:.3f}（IQR {W['young']['W_q25']:.3f}–{W['young']['W_q75']:.3f}）；放宽：{'; '.join(W['young']['steps']) or '无'}。
- 老年窗 {W['old']['window']}：n = {W['old']['n']}（BMI ≤ {W['old']['bmi_cap']:g}），W 中位数 {W['old']['median_W']:.3f}（IQR {W['old']['W_q25']:.3f}–{W['old']['W_q75']:.3f}）；{'; '.join(W['old']['steps'])}；年龄/BMI 放宽：无。
- 代表性：按 |W − 窗内中位数|（中位数用整个窗）排序，第 1 位主选，第 2–4 位替补；老年组只在胰腺脂肪化者中排序。

**两处需要你确认的规则解释（Prompt 未写明，按以下方式执行并写入配置哈希）：**

1. **BMI 基础上限**：Prompt 只写了"BMI 上限放宽到 27"，没有给出基础上限。我取 **BMI ≤ 25**（正常体重上限），不设下限。结果年轻主选的 BMI 段为 {S.set_index('code').loc[y, 'bmi_band']}{'（偏瘦）' if ry.BMI < 18.5 else ''}。
2. **"老年人选取胰腺脂肪化的"**：定义为 R8 的 Dixon 胰腺 FF（QC 通过，腐蚀 1 体素，中位数）**≥ 老年窗中位数（{W['old']['ff_median']:.2f}%）**，无 FF 者不入选。年轻窗胰腺 FF 中位数为 {W['young']['ff_median']:.2f}%。

## 3. §1 核对（全部候选人）

{md(chk)}

- 体素均值与压缩缓存加权均值的相对差 < 1e-7（单精度舍入；K=4000 压缩按设计保持均值）；ED 由冻结 `energy()` 从压缩缓存计算，exp(−ED) 与 `all_connectomes.npz` 的 W 一致。

## 4. 候选人一览（fig3a_selection.csv）

{md(sel)}

## 5. 渲染

- 冠状面：以胰腺掩膜质心为中心、前后 10 mm 的 slab。PET 前后方向体素为 4 mm，因此按精确的部分体素权重平均（slab 权重 {json.loads(T.qc.iloc[0])['slab_voxel_weights']}），不用 MIP。
- 轮廓：slab 内掩膜的加权占比 ≥ 0.5（"至少一半厚度属于该器官"），重采样到 1 mm 后用 `find_contours(0.5)`。胰腺 `#B87814` 实线 0.8 pt；骨骼肌 `#4D4D4D` 虚线 0.6 pt。
- 裁剪：上界 = 甲状腺掩膜上缘 + 20 mm（不显示头面部）；下界 = 股骨掩膜中点（大腿中段）；左右为体表 ± 10 mm；体外区域（全部标签与平滑 PET > 0.03 的并集，逐层填洞）设为白色。
- 显示：灰度反转，两人同一窗 **0–5 SUV**（按 Prompt），1 mm 各向同性线性重采样，两人用同一比例（真实比例），放射学方位（患者右侧在图左），10 cm 比例尺。
- **SUV 窗的提示**：本队列的 SUV 数值整体偏低（胰腺约 0.7–0.9，肌肉约 0.3–0.45，分布横轴上限 P99.5 仅 {rs['xmax']:g}），0–5 窗下图像很淡。另附 `Figure3a_window0-2.5_comparison.pdf/png`（窗 0–2.5，图上标注"COMPARISON ONLY"）供你比较；正式版仍为 0–5。
- 分布：压缩缓存代表点加权 KDE，加权 Silverman 带宽；横轴 0 到两人四个分布 P99.5 的最大值，向上取整到 0.5（= {rs['xmax']:g}）；图中 ED/W 与 §3 核对值相同。

## 5b. 轴位备选版本：PET/MR 融合（`Figure3a_axial.pdf`）

- 背景：原生 Dixon 水相 + 脂相幅值（近似同相位，T1 样解剖；0.91 × 0.91 × 2 mm），在扫描仪世界坐标中按 1 mm 显示网格三线性采样。
- **层面选择**：在年龄分析的 PET 空间胰腺掩膜中，选择胰腺截面为**单一连通块**（4 连通）且面积最大的轴位层（并列时取最接近三维质心者），避免胰腺在图中被切成几段。年轻者：选中层即质心层（截面 67 体素）；老年者：选中层在质心层上方约 5 mm（截面 105 体素）。左、中两列使用同一层面。每人按体内 P99 设窗，灰度不反转。
- 对齐依据：PET/MR 为同机同时采集，共享扫描仪坐标。在胰腺层面及其上下 ±10 层，原生 MR 与流程中"配准到 PET 的 MR"（`MR_T1_water_registered`，PET 网格 4 mm）与 PET 体表轮廓的一致性相同（Dice 差 ≤ 0.015），平移搜索也没有改善相关，因此使用分辨率更高的原生 MR。该层面不在 Dixon 局部脂水翻转段内（R8 质控）。
- 叠加：PET SUV，窗 0–5（与主版本相同），标准 PET hot 色带（黑 → 红 → 黄 → 白）；不透明度随 SUV 线性上升（窗的 6% 以下透明，最高 0.75），体外白色，并附 SUV 色条。面板不含标题行与脚注。
- 轮廓：仍为年龄分析的 PET 空间掩膜（胰腺 `#B87814` 实线、骨骼肌 `#4D4D4D` 虚线），加细白色描边以便在 MR 上可见；骨骼肌只勾躯干内的部分（该层面最大的连通体部），两侧手臂不勾轮廓。
- **面板版式**：左为 PET/MR 融合（年轻者在上、老年者在下，两侧手臂在画面内但不勾轮廓），右为 SUV 分布；无标题行、无脚注、无右下角说明。曾试过加一列胰腺区域的高分辨 MRI 放大图，已按你的要求删除。
- **年龄标注**：应你的要求，轴位版本的行标题写两位受试者的**实际年龄**（38 岁、75 岁），而不是年龄段；这偏离了 Prompt §0.4"图中年龄只写年龄段"的隐私规则（主版本冠状图仍为年龄段）。
- 原 PET 单独的轴位版本改名为 `Figure3a_axial_PETonly.pdf` 保留；另附 `Figure3a_axial_window0-2.5_comparison.pdf/png`（窗 0–2.5，仅供比较）。
- `fig3a_slices.npz` 已加入融合用的 MR、SUV 数组与轮廓（键名 `*_axl_fusion_*`）。

## 6. 交付

`Figure3a.pdf/.png`（600 dpi）、`Figure3a_axial.pdf/.png`（PET/MR 融合）、`Figure3a_axial_PETonly.pdf`、`Figure3a_axial_window0-2.5_comparison.pdf/png`、`Figure3a_window0-2.5_comparison.pdf/png`（非规范，比较用）、`fig3a_candidates.pdf`（8 页）、`fig3a_slices.npz`、`fig3a_distributions.csv`、`fig3a_selection.csv`、本报告、`code/`。
`private/`（代号–PID 对照、中间数组）只留在服务器，不要拷回本地。

## 7. 局限

- 单个示例不代表群体，群体层面的证据见 Figure 1 与 Figure 3 b–f。
- slab 平均使轮廓边缘有部分容积；PET 体素 4 × 4 × 2.8 mm，1 mm 显示只是插值。
- 骨骼肌轮廓来自 MR 组织分割配准到 PET，冠状 slab 中只显示经过该层面的肌肉（腹壁、大腿等）。
- 胰腺脂肪化依据 Dixon 信号 FF（非 PDFF），且 Dixon 所用 MR 分割与年龄分析的 PET 掩膜不是同一套（R8 中胰腺 Dice 约 0.64）。
"""
    (OUT / 'fig3a_report.md').write_text(txt)
    print('report written')


if __name__ == '__main__':
    main()
