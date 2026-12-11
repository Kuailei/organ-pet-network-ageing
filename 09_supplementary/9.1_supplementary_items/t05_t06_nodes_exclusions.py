"""Supplementary Table 12 (network nodes; formerly 5) and Supplementary Table 14 (formerly 6A; S11 and S13 until 2026-12-09; the screening rules and EX results, formerly 6B,C, now go to checks/; excluded and flagged scans; no identifiers)."""
from sstyle import *

# ---------------- Table 5. Nodes. Class names verified against totalsegmentator.map_to_binary.class_map.
ct = {
    'brain': 'brain (90)', 'spleen': 'spleen (1)', 'kidney': 'kidney_right, kidney_left (2, 3)', 'liver': 'liver (5)',
    'stomach': 'stomach (6)', 'pancreas': 'pancreas (7)', 'adrenal_glands': 'adrenal_gland_right, adrenal_gland_left (8, 9)',
    'lung': 'five lung lobes (10–14)', 'thyroid_gland': 'thyroid_gland (17)',
    'intestine': 'small_bowel, duodenum, colon (18–20)', 'heart': 'heart (51)',
    'subcutaneous_fat': 'tissue_types: subcutaneous_fat (1)', 'torso_fat': 'tissue_types: torso_fat (2)',
    'skeletal_muscle': 'tissue_types: skeletal_muscle (3)', 'vertebrae': 'vertebrae_S1 … vertebrae_C1 (26–50)'}
mr = {
    'brain': 'brain (50)', 'spleen': 'spleen (1)', 'kidney': 'kidney_right, kidney_left (2, 3)', 'liver': 'liver (5)',
    'stomach': 'stomach (6)', 'pancreas': 'pancreas (7)', 'adrenal_glands': 'adrenal_gland_right, adrenal_gland_left (8, 9)',
    'lung': 'lung_left, lung_right (10, 11)', 'thyroid_gland': 'not available (no Dixon fat fraction)',
    'intestine': 'small_bowel, duodenum, colon (13–15)', 'heart': 'heart (22)',
    'subcutaneous_fat': 'tissue_types_mr: subcutaneous_fat (1)', 'torso_fat': 'tissue_types_mr: torso_fat (2)',
    'skeletal_muscle': 'tissue_types_mr: skeletal_muscle (3)', 'vertebrae': 'vertebrae (19)'}
note = {
    'brain': 'Only partly inside the PET/CT field of view; not used in the heart-failure analyses (78-edge direction)',
    'heart': 'Myocardial uptake depends on fasting and substrate use; not used in the heart-failure analyses',
    'torso_fat': 'TotalSegmentator torso-fat class; contains visceral fat but is not restricted to it',
    'vertebrae': 'All vertebrae combined; bone and marrow. CT fat index from the interior after two-voxel erosion (−250 to 1,000 HU)',
    'thyroid_gland': 'No class in the MR fat-fraction segmentation',
    'lung': 'All lobes merged', 'kidney': 'Left and right merged', 'adrenal_glands': 'Left and right merged',
    'intestine': 'Small bowel, duodenum and colon merged'}
t5 = pd.DataFrame([{'Node': LABEL[o], 'Structures': ct[o].split(' (')[0].replace('tissue_types: ', ''),
                    'PET/CT, test–retest, HFrEF and NICMS: TotalSegmentator CT class (ID)': ct[o],
                    'PET/MRI Dixon fat fraction: TotalSegmentator MR class (ID)': mr[o],
                    'Note': note.get(o, '')} for o in ORGANS])
t5.to_csv(TAB / 'Table_S12.csv', index=False)

# ---------------- Table 6. Excluded and flagged scans
reason_en = {
    'SUV 定量失败（MIP 几乎无摄取，m 第 0 百分位）':
        'Failed SUV quantification: almost no uptake on the MIP; global uptake at the 0th percentile',
    'SUV 被高估（m 第 100 百分位、剂量/kg 第 0 百分位，疑剂量录入错误）':
        'Implausible injected-activity entry: global uptake at the 100th and injected activity per kg at the 0th percentile',
    '非禁食或胰岛素摄取模式（肌肉高、脑低），PET 序列与剂量信息缺失':
        'Non-fasting/insulin-like uptake pattern (high muscle, low brain uptake); PET series and dose metadata missing',
    '注射前血糖 12.3 mmol/L（> 11.1），脾弥漫高摄取': 'Pre-injection glucose 12.3 mmol/L with diffusely high splenic uptake',
    '双肺多发 FDG 高摄取病变': 'Multiple FDG-avid pulmonary lesions',
}
SHORT = {'C1': 'extreme global uptake', 'C2': 'discordant activity per kg and uptake', 'C3': 'glucose > 11.1 mmol/L',
         'C4': 'missing PET series or dose data', 'C6': 'deviating July–September 2023 period'}   # rule names for Table S14
e7 = pd.read_csv(AGE / 'sensitivity_extreme_scans/exclusion_lists/E7.csv')
fl = pd.read_csv(SE / '01_screening/flagged_subjects.csv')
e7 = e7.merge(fl[['PID', 'scan_date_iso', 'criteria', 'is_ref']], on='PID', how='left')
t6a = pd.DataFrame({'Scan': [f'E{i + 1}' for i in range(len(e7))],
                    'Scan month': pd.to_datetime(e7.scan_date_iso).dt.strftime('%Y-%m').fillna('not recorded'),
                    'Reason (review of whole-body MIP with organ masks)': e7.reason.map(reason_en),
                    'Objective screening rules also met (Methods)': e7.criteria.fillna('').map(
                        lambda c: '; '.join(SHORT[x] for x in c.split(';') if x) or 'none'),
                    'Young reference member': e7.is_ref.map({True: 'yes', False: 'no'}).fillna('no')})
assert t6a['Reason (review of whole-body MIP with organ masks)'].notna().all()
t6a.to_csv(TAB / 'Table_S14.csv', index=False)

rule = {'C1': 'Global uptake (weighted median SUV of the 15 organs) < 0.5th or > 99.5th percentile',
        'C2': 'Injected activity per kg < 1st percentile with global uptake > 99th percentile, or the reverse',
        'C3': 'Pre-injection glucose > 11.1 mmol/L',
        'C4': 'FDG PET series, injected activity or injection time missing',
        'C6': 'Scan in the July–September 2023 period with deviating weekly median uptake and > 3 scaled MAD from the median of all other scans',
        'C5': 'Uptake time < 40 or > 120 min (reported only; not used for EX)'}
ex = fl[fl.in_EX | fl.criteria.fillna('').str.contains('C5')].copy()
rows = []
for k in ['C1', 'C2', 'C3', 'C4', 'C6', 'C5']:
    for co, lab in [('PETMRI', 'PET/MRI'), ('PETCT', 'PET/CT')]:
        g = fl[(fl.cohort == co) & fl.criteria.fillna('').str.split(';').map(lambda c: k in c)]
        rows.append({'Rule': k, 'Definition': rule[k], 'Cohort': lab, 'Scans meeting the rule': len(g),
                     'of which among the 7 excluded scans': int(g.E7.sum())})
t6b = pd.DataFrame(rows)
summ = pd.DataFrame([
    {'Rule': 'EX', 'Definition': 'Excluded in the EX sensitivity sample (any of C1–C4, C6, plus the 7 excluded scans)', 'Cohort': 'PET/MRI',
     'Scans meeting the rule': int(fl[(fl.cohort == 'PETMRI') & fl.in_EX].shape[0]), 'of which among the 7 excluded scans': 7},
    {'Rule': 'EX', 'Definition': 'Excluded in the EX sensitivity sample (any of C1–C4, C6)', 'Cohort': 'PET/CT',
     'Scans meeting the rule': int(fl[(fl.cohort == 'PETCT') & fl.in_EX].shape[0]), 'of which among the 7 excluded scans': 0}])
t6b = pd.concat([t6b, summ], ignore_index=True)
t6b.to_csv(CHK / 'ex_screening_rules.csv', index=False)   # formerly Table 6B (S14 before 2026-12-07 renumbering); dropped from the tables 2026-12-07

# ---- Table 6C: results in the EX sample (replaces the former Supplementary Fig. 1, 2026-12-07)
from scipy import stats
e7 = pd.read_csv(SE / '02_fig1_edge_gam/E7/edge_age_effects_gam.csv')
exg = pd.read_csv(SE / '02_fig1_edge_gam/EX/edge_age_effects_gam.csv')
for d in (e7, exg):
    d['edge'] = (d.roi_i + '__' + d.roi_j).map(canon_edge)
e = e7[['edge', 'delta_std', 'q_age']].merge(exg[['edge', 'delta_std', 'q_age']], on='edge', suffixes=('_e7', '_ex'))
assert len(e) == 105
top = lambda col: list(e.reindex(e[col].abs().sort_values(ascending=False).index).edge[:4])
org = pd.DataFrame([(o, e.loc[e.edge.str.split('__').map(lambda q: o in q), 'delta_std_e7'].mean(),
                     e.loc[e.edge.str.split('__').map(lambda q: o in q), 'delta_std_ex'].mean()) for o in ORGANS],
                   columns=['organ', 'e7', 'ex'])
v = pd.read_csv(SE / '04_fig2_coaging/edges_all_versions.csv'); v = v[v.method == 'spearman']
cv = {k: v[v.version == f'PETMRI_{k}'].assign(edge=lambda d: (d.roi_i + '__' + d.roi_j).map(canon_edge)) for k in ('E7', 'EX')}
cc = cv['E7'][['edge', 'r', 'q_fdr', 'n']].merge(cv['EX'][['edge', 'r', 'q_fdr', 'n']], on='edge', suffixes=('_e7', '_ex'))
assert len(cc) == 105
nsig = lambda d, q: f"{int((d[q] < .05).sum())}"
sig = lambda col, q: f"{int((e[q] < .05).sum())} ({int(((e[q] < .05) & (e[col] > 0)).sum())} convergent, {int(((e[q] < .05) & (e[col] < 0)).sum())} divergent)"
f2 = lambda x: f'{x:.2f}'
t6c = pd.DataFrame([
    {'Result': 'Participants', 'Primary sample': f'{int(e7.n.iloc[0])}', 'EX sample': f'{int(exg.n.iloc[0])}', 'Agreement': ''},
    {'Result': 'Edges with a significant age term (q < 0.05)', 'Primary sample': sig('delta_std_e7', 'q_age_e7'),
     'EX sample': sig('delta_std_ex', 'q_age_ex'), 'Agreement': ''},
    {'Result': 'Age effect Δ of the 105 edges', 'Primary sample': '', 'EX sample': '',
     'Agreement': 'Spearman ρ = ' + f2(stats.spearmanr(e.delta_std_e7, e.delta_std_ex)[0])},
    {'Result': 'Four edges with the largest |Δ|', 'Primary sample': '; '.join(edge_label(x) for x in top('delta_std_e7')),
     'EX sample': '; '.join(edge_label(x) for x in top('delta_std_ex')),
     'Agreement': 'same four edges' if set(top('delta_std_e7')) == set(top('delta_std_ex')) else 'different'},
    {'Result': "Organ-level effect (mean Δ of each organ's 14 edges)", 'Primary sample': '', 'EX sample': '',
     'Agreement': 'Spearman ρ = ' + f2(stats.spearmanr(org.e7, org.ex)[0])},
    {'Result': 'Residual co-ageing, participants outside the young reference group', 'Primary sample': f"{int(cc.n_e7.iloc[0])}",
     'EX sample': f"{int(cc.n_ex.iloc[0])}", 'Agreement': ''},
    {'Result': 'Residual co-ageing, pairs with q < 0.05', 'Primary sample': nsig(cc, 'q_fdr_e7'), 'EX sample': nsig(cc, 'q_fdr_ex'), 'Agreement': ''},
    {'Result': 'Residual co-ageing ρ of the 105 organ pairs', 'Primary sample': f"median {cc.r_e7.median():.2f}",
     'EX sample': f"median {cc.r_ex.median():.2f}", 'Agreement': 'Spearman ρ = ' + f2(stats.spearmanr(cc.r_e7, cc.r_ex)[0])}])
t6c.to_csv(CHK / 'ex_sample_results.csv', index=False)    # formerly Table 6C (S15 before 2026-12-07 renumbering); dropped from the tables 2026-12-07

pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 90)
print(t5.to_string()); print(t6a.to_string()); print(t6b.to_string()); print(t6c.to_string())
