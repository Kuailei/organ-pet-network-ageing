"""Supplementary Tables 6–8 (formerly 3B, 3A, 3C; S5–S7 until 2026-12-09). Metabolic indices and the healthy-ageing direction (healthy PET/CT, n = 217).

Reads figure5_bmi_hf/metabolic_upstream/results (2,000 subject bootstraps, 4,999 organ-label permutations).
Cosines on the 78-edge direction (A78, used in Fig. 5d) are recomputed here from the stored effect vectors.
"""
from sstyle import *

MU = F5 / 'metabolic_upstream/results'
pr = pd.read_csv(MU / 'projection.csv')
qap = pd.read_csv(MU / 'qap.csv').set_index('exposure')
ed = pd.read_csv(MU / 'edges_main.csv')
ed['edge'] = ed.edge_id.map(canon_edge)
a78 = pd.read_csv(F5 / 'results/A78_axis.csv')
a78['edge'] = a78.edge_id.map(canon_edge)
e78 = ed.merge(a78[['edge', 'A']].rename(columns={'A': 'A78'}), on='edge')
assert len(e78) == 78

name = {'log_TG_HDL': 'log TG/HDL-C', 'log_CRP': 'log CRP', 'log_ALT': 'log ALT', 'uric_acid': 'Uric acid', 'eGFR': 'eGFR'}
rows = []
for k, lab in name.items():
    p = pr[pr.exposure == k].set_index('stat')
    D78 = e78[f'D_{k}'].values; A78 = e78.A78.values
    cos78 = A78 @ D78 / (np.linalg.norm(A78) * np.linalg.norm(D78))
    D = ed[f'D_{k}'].values
    ci = lambda s: f'{p.loc[s, "est"]:.2f} ({p.loc[s, "lo"]:.2f} to {p.loc[s, "hi"]:.2f})'
    rows.append({
        'Index (per 1 SD)': lab,
        'Projection c, 105 edges (95% CI)': ci('c'),
        'Cosine, 105 edges (95% CI)': ci('cos'),
        '‖D‖, 105 edges': f'{np.linalg.norm(D):.2f}',
        'Organ-label permutation P': fmt_p(qap.loc[k, 'P_QAP']) if qap.loc[k, 'P_QAP'] > 2e-4 else '< 0.001 (0.0002)',
        'BH q (secondary indices)': '— (primary)' if k == 'log_TG_HDL' else fmt_p(p.loc['c', 'q_BH']),
        'Projection c, 78 edges A78 (95% CI)': ci('c (A78)'),
        'Cosine, 78 edges A78': f'{cos78:.2f}',
        'Projection c, without fat nodes (95% CI)': ci('c (no fat nodes)'),
    })
tA = pd.DataFrame(rows)

# B. share of the BMI projection explained
se = pd.read_csv(MU / 'share_explained.csv').set_index('stat')
f = lambda s, pc=False: (f'{100 * se.loc[s, "est"]:.0f}% ({100 * se.loc[s, "lo"]:.0f} to {100 * se.loc[s, "hi"]:.0f}%)' if pc
                         else f'{se.loc[s, "est"]:.2f} ({se.loc[s, "lo"]:.2f} to {se.loc[s, "hi"]:.2f})')
tB = pd.DataFrame([
    {'Model (edge W ~ s(age) + sex + scanner + BMI + …)': 'none added (reference)', 'BMI projection c per 5 kg m⁻² (95% CI)': f('fat set: c_BMI M0'), 'Share explained (95% CI)': '—'},
    {'Model (edge W ~ s(age) + sex + scanner + BMI + …)': '+ CT fat indices of both organs', 'BMI projection c per 5 kg m⁻² (95% CI)': f('fat set: c_BMI M_fat'), 'Share explained (95% CI)': f('fat set: share M_fat', True)},
    {'Model (edge W ~ s(age) + sex + scanner + BMI + …)': '+ four metabolic indices', 'BMI projection c per 5 kg m⁻² (95% CI)': f('fat set: c_BMI M_met'), 'Share explained (95% CI)': f('fat set: share M_met', True)},
    {'Model (edge W ~ s(age) + sex + scanner + BMI + …)': '+ both', 'BMI projection c per 5 kg m⁻² (95% CI)': f('fat set: c_BMI M_both'), 'Share explained (95% CI)': f('fat set: share M_both', True)},
    {'Model (edge W ~ s(age) + sex + scanner + BMI + …)': '+ four metabolic indices, 78 edges (A78)', 'BMI projection c per 5 kg m⁻² (95% CI)': f'{f("c_BMI M0 (A78)")} → {f("c_BMI M_met (A78)")}', 'Share explained (95% CI)': f('share M_met (A78)', True)},
    {'Model (edge W ~ s(age) + sex + scanner + BMI + …)': '+ four metabolic indices, without fat nodes', 'BMI projection c per 5 kg m⁻² (95% CI)': f'{f("c_BMI M0 (no fat nodes)")} → {f("c_BMI M_met (no fat nodes)")}', 'Share explained (95% CI)': f('share M_met (no fat nodes)', True)},
])

# C. sensitivity of the TG/HDL projection
sn = pd.read_csv(MU / 'sensitivity.csv')
lab = {'main': 'Main analysis', 'S1_same_day': 'Laboratory tests on the day of the scan only',
       'S2_uptake_dose': '+ uptake time and injected activity', 'S5_SUL': 'SUL (lean-body-mass SUV) instead of SUV',
       'S6_bloodpool': '+ aortic blood-pool SUV', 'S7a_glucose_cov': '+ fasting glucose',
       'S7b_glucose_lt7': 'Fasting glucose < 7.0 mmol L⁻¹ only'}
p = pr[pr.exposure == 'log_TG_HDL'].set_index('stat')
rows = [{'Analysis': lab['main'], 'n': 217, 'TG/HDL projection c (95% CI)': f'{p.loc["c", "est"]:.2f} ({p.loc["c", "lo"]:.2f} to {p.loc["c", "hi"]:.2f})',
         'Cosine (95% CI)': f'{p.loc["cos", "est"]:.2f} ({p.loc["cos", "lo"]:.2f} to {p.loc["cos", "hi"]:.2f})',
         'Share of BMI projection explained by metabolic indices (95% CI)': f('share explained M_met', True)}]
for a, g in sn.groupby('analysis', sort=False):
    g = g.set_index('stat')
    rows.append({'Analysis': lab[a], 'n': int(g.n.iloc[0]),
                 'TG/HDL projection c (95% CI)': f'{g.loc["TGHDL_c", "est"]:.2f} ({g.loc["TGHDL_c", "lo"]:.2f} to {g.loc["TGHDL_c", "hi"]:.2f})',
                 'Cosine (95% CI)': f'{g.loc["TGHDL_cos", "est"]:.2f} ({g.loc["TGHDL_cos", "lo"]:.2f} to {g.loc["TGHDL_cos", "hi"]:.2f})',
                 'Share of BMI projection explained by metabolic indices (95% CI)':
                     f'{100 * g.loc["expl_met", "est"]:.0f}% ({100 * g.loc["expl_met", "lo"]:.0f} to {100 * g.loc["expl_met", "hi"]:.0f}%)'})
tC = pd.DataFrame(rows)

for k, t in zip([7, 6, 8], [tA, tB, tC]):          # Table S7 = former 3A, S6 = 3B (cited first in the text), S8 = 3C
    t.to_csv(TAB / f'Table_S{k}.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
print(tA.to_string()); print(tB.to_string()); print(tC.to_string())
