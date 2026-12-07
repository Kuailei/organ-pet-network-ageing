"""Supplementary Data 1 (edge-level results, 105 organ pairs) and Supplementary Data 2 (residual co-ageing, 105 organ pairs).

All values are read from finished runs; nothing is refitted. Edge ids are put into one organ order (sstyle.ORGANS).
"""
from sstyle import *

# ---------------- Supplementary Data 1: edges
f1 = pd.read_csv(SEF / 'fig1/Fig1_source_edges.csv'); f1['edge'] = f1.edge_id.map(canon_edge)
ax = pd.read_csv(SE / '03_R5/E7/02_age_axis/frozen_age_axis.csv'); ax['edge'] = ax.edge_id.map(canon_edge)
r7 = pd.read_csv(R7 / '03_age_effects/age_effects_long.csv'); r7 = r7[r7.metric == 'M0'].copy(); r7['edge'] = r7.edge_id.map(canon_edge)
ex = pd.read_csv(SE / '02_fig1_edge_gam/EX/edge_age_effects_gam.csv'); ex['edge'] = (ex.roi_i + '__' + ex.roi_j).map(canon_edge)
fa = pd.read_csv(R8 / '05_mediation/mediation_105_edges.csv'); fa = fa[(fa.cohort == 'PETMRI') & (fa.mediator == 'dixon_ff')].copy()
fa['edge'] = fa.edge.map(canon_edge)
bm = pd.read_csv(SE / '03_R5/E7/03_edge_effects/edge_effects_PETMRI.csv'); bm['edge'] = bm.edge_id.map(canon_edge)
bc = pd.read_csv(SE / '03_R5/E7/03_edge_effects/edge_effects_PETCT.csv'); bc['edge'] = bc.edge_id.map(canon_edge)
mu = pd.read_csv(F5 / 'metabolic_upstream/results/edges_main.csv'); mu['edge'] = mu.edge_id.map(canon_edge)
a78 = pd.read_csv(F5 / 'results/A78_axis.csv'); a78['edge'] = a78.edge_id.map(canon_edge)
a78['D_HF'] = np.load(F5 / 'nicms/results/D_hf_vs_nicms_raw.npy')

t = pd.DataFrame({'edge': EDGES})
t['Organ 1'] = t.edge.str.split('__').str[0].map(LABEL)
t['Organ 2'] = t.edge.str.split('__').str[1].map(LABEL)
t = t.merge(f1[['edge', 'delta_std', 'delta_ci_low', 'delta_ci_high', 'q_age', 'edf']].rename(columns={
    'delta_std': 'PET/MRI Δ (SD), 68 vs 41 y', 'delta_ci_low': 'PET/MRI Δ 95% CI low', 'delta_ci_high': 'PET/MRI Δ 95% CI high',
    'q_age': 'PET/MRI q (age smooth, BH)', 'edf': 'PET/MRI edf'}), on='edge')
t = t.merge(ax[['edge', 'sigma', 'A']].rename(columns={'sigma': 'Discovery SD of W (σ)', 'A': 'Ageing direction A (unit vector)'}), on='edge')
t = t.merge(r7[['edge', 'a_CT', 'q_CT']].rename(columns={'a_CT': 'PET/CT Δ (discovery SD units)', 'q_CT': 'PET/CT q (age smooth, BH)'}), on='edge')
t = t.merge(ex[['edge', 'delta_std', 'q_age', 'n']].rename(columns={'delta_std': 'EX sample Δ (SD)', 'q_age': 'EX sample q', 'n': 'EX n'}), on='edge')
t = t.merge(fa[['edge', 'n', 'a_total', 'a_adj', 'proportion', 'prop_ci_low', 'prop_ci_high']].rename(columns={
    'n': 'Fat adjustment n', 'a_total': 'Δ before fat adjustment (same n)', 'a_adj': 'Δ after Dixon fat adjustment of both organs',
    'proportion': 'Proportion explained by organ fat', 'prop_ci_low': 'Proportion 95% CI low', 'prop_ci_high': 'Proportion 95% CI high'}), on='edge')
t = t.merge(bm[['edge', 'D_std', 'D_ci_low', 'D_ci_high', 'q_BMI']].rename(columns={
    'D_std': 'BMI effect per 5 kg m⁻², PET/MRI (σ units)', 'D_ci_low': 'BMI PET/MRI 95% CI low', 'D_ci_high': 'BMI PET/MRI 95% CI high', 'q_BMI': 'BMI PET/MRI q'}), on='edge')
t = t.merge(bc[['edge', 'D_std', 'D_ci_low', 'D_ci_high', 'q_BMI']].rename(columns={
    'D_std': 'BMI effect per 5 kg m⁻², PET/CT (σ units)', 'D_ci_low': 'BMI PET/CT 95% CI low', 'D_ci_high': 'BMI PET/CT 95% CI high', 'q_BMI': 'BMI PET/CT q'}), on='edge')
t = t.merge(mu[['edge', 'D_log_TG_HDL', 'D_log_CRP', 'D_log_ALT', 'D_uric_acid', 'D_eGFR']].rename(columns={
    'D_log_TG_HDL': 'log TG/HDL-C effect per SD, PET/CT (σ units)', 'D_log_CRP': 'log CRP effect per SD (σ units)',
    'D_log_ALT': 'log ALT effect per SD (σ units)', 'D_uric_acid': 'Uric acid effect per SD (σ units)', 'D_eGFR': 'eGFR effect per SD (σ units)'}), on='edge')
t = t.merge(a78[['edge', 'A', 'D_HF']].rename(columns={'A': 'A78 (78-edge direction, unit vector)',
                                                      'D_HF': 'HFrEF − NICMS mean difference (σ units)'}), on='edge', how='left')
assert len(t) == 105 and t['PET/MRI Δ (SD), 68 vs 41 y'].notna().all()
# checks against manuscript
nsig = (t['PET/MRI q (age smooth, BH)'] < .05).sum(); nconv = ((t['PET/MRI q (age smooth, BH)'] < .05) & (t['PET/MRI Δ (SD), 68 vs 41 y'] > 0)).sum()
assert (nsig, nconv) == (60, 32), (nsig, nconv)
t.insert(0, 'Edge', t.edge.map(edge_label)); t = t.drop(columns='edge')

readme1 = pd.DataFrame({'Column': list(t.columns), 'Description': [''] * len(t.columns)})
desc = {
    'PET/MRI Δ (SD), 68 vs 41 y': 'GAM W ~ s(age) + sex + BMI, difference of fitted values at 68 and 41 years divided by the edge SD (n = 863)',
    'PET/MRI q (age smooth, BH)': 'Benjamini–Hochberg over 105 edges', 'Ageing direction A (unit vector)': 'PET/MRI Δ scaled to unit length (‖a‖ = 2.65)',
    'PET/CT Δ (discovery SD units)': 'Same model with scanner (n = 220)', 'EX sample Δ (SD)': 'Sensitivity sample after objective screening (n = 847)',
    'Proportion explained by organ fat': '(Δ_total − Δ_adjusted)/Δ_total; 2,000 stratified bootstraps; unstable when Δ_total is near 0',
    'HFrEF − NICMS mean difference (σ units)': 'Brain and heart edges not used (78 edges)'}
readme1['Description'] = readme1.Column.map(desc).fillna('')

# ---------------- Supplementary Data 2: residual co-ageing
f2 = pd.read_csv(SEF / 'fig2/Fig2_source_pairs.csv'); f2['edge'] = (f2.o1 + '__' + f2.o2).map(canon_edge)
v = pd.read_csv(SE / '04_fig2_coaging/edges_all_versions.csv')
ci = v[(v.version == 'PETMRI_E7') & (v.method == 'spearman')].copy(); ci['edge'] = (ci.roi_i + '__' + ci.roi_j).map(canon_edge)
ct = v[(v.version == 'PETCT_scanner') & (v.method == 'spearman')].copy(); ct['edge'] = (ct.roi_i + '__' + ct.roi_j).map(canon_edge)
c = pd.DataFrame({'edge': EDGES})
c = c.merge(f2[['edge', 'r', 'p_perm', 'q', 'traj']], on='edge').merge(ci[['edge', 'ci_low', 'ci_high']], on='edge')
c = c.merge(ct[['edge', 'r', 'p_permutation', 'q_fdr']].rename(columns={'r': 'r_ct', 'p_permutation': 'p_ct', 'q_fdr': 'q_ct'}), on='edge')
assert len(c) == 105
assert np.allclose(c.r_ct, f2.set_index('edge').loc[c.edge, 'r_ct'].values, atol=1e-9)
assert ((c.q < .05).sum(), ((c.q < .05) & (c.r > 0)).sum()) == (57, 56)
c.insert(0, 'Organ pair', c.edge.map(edge_label))
c = c.drop(columns='edge').rename(columns={
    'r': 'PET/MRI residual co-ageing ρ (n = 733)', 'p_perm': 'PET/MRI stratified permutation P', 'q': 'PET/MRI q (BH)',
    'ci_low': 'PET/MRI ρ 95% CI low (bootstrap)', 'ci_high': 'PET/MRI ρ 95% CI high (bootstrap)',
    'traj': 'Trajectory similarity r (fitted population curves)', 'r_ct': 'PET/CT residual co-ageing ρ (n = 132)',
    'p_ct': 'PET/CT permutation P', 'q_ct': 'PET/CT q (BH)'})
part = pd.read_csv(SEF / 'fig2/Fig2_source_participation.csv')

with pd.ExcelWriter(DAT / 'Supplementary_Data_1_edge_results.xlsx') as xw:
    readme1.to_excel(xw, sheet_name='README', index=False)
    t.to_excel(xw, sheet_name='edges_105', index=False)
with pd.ExcelWriter(DAT / 'Supplementary_Data_2_residual_coageing.xlsx') as xw:
    pd.DataFrame({'Note': [
        'Organ score = mean ED between a participant\'s organ distribution and the same organ of every young-reference member (< 45 years).',
        'Residuals from score ~ s(age, k = 6) + sex + BMI (PET/CT: + scanner) in non-reference participants.',
        'Spearman ρ between residuals of two organs; 4,999 permutations within sex × age-decade × BMI-half strata; BH over 105 pairs; 1,000 participant bootstraps for CIs.']}
    ).to_excel(xw, sheet_name='README', index=False)
    c.to_excel(xw, sheet_name='pairs_105', index=False)
    part.to_excel(xw, sheet_name='organ_participation', index=False)
print(t.head(3).T.to_string()); print(c.head(3).T.to_string()); print(part.head())
