"""Supplementary Table 2 (added 2026-12-09). Residual co-ageing after adjustment for blood-pool SUV and acquisition factors.

Reads the finished R3c analysis (R3_global_scale_check/R3c_blood_pool/results and results_EX; code c01_bloodpool_coaging.py).
Spearman correlations of organ-score residuals, 4,999 stratified permutations, BH over 105 pairs, as in the main analysis.
"""
from sstyle import *

R3C = AGE / 'R3_global_scale_check/R3c_blood_pool'
SRC = {'Main sample': R3C / 'results', 'Sample EX': R3C / 'results_EX'}
ACQ = 'acquisition factors'
ROWS = [('Main sample', 'B0', 'None (main analysis)'),
        ('Main sample', 'B1', 'Log aortic blood-pool SUV'),
        ('Main sample', 'B2', 'Spline of log aortic blood-pool SUV (k = 4)'),
        ('Main sample', 'B3', 'Log caval blood-pool SUV'),
        ('Main sample', 'B5', 'Acquisition factors'),
        ('Main sample', 'B4', 'Log aortic blood-pool SUV + acquisition factors'),
        ('Sample EX', 'B0', 'None'),
        ('Sample EX', 'B1', 'Log aortic blood-pool SUV'),
        ('Sample EX', 'B4', 'Log aortic blood-pool SUV + acquisition factors')]


def f2(x):
    return f'{x:.2f}'


met = {k: pd.read_csv(p / 'version_metrics.csv').query("method == 'spearman'").set_index('version') for k, p in SRC.items()}
# the unadjusted main-sample model must reproduce the main text (Fig. 2b): n = 733, 57 pairs q < 0.05, 56 positive, median 0.10
b0 = met['Main sample'].loc['B0']
assert (b0.n, b0.n_q05, b0.n_q05_pos) == (733, 57, 56) and round(b0.median_r, 2) == 0.10, b0
assert met['Sample EX'].loc['B0'].n == 720

rows = []
for samp, v, lab in ROWS:
    r = met[samp].loc[v]
    struct = '—' if v == 'B0' else f"{f2(r.structure_rho)} ({'< 0.001' if r.structure_qap_p < .001 else f2(r.structure_qap_p)})"
    rows.append({'Sample': samp, 'Added to the organ model': lab, 'n': int(r.n),
                 'Median ρ (95% CI)': f'{f2(r.median_r)} ({f2(r.median_r_lo)} to {f2(r.median_r_hi)})',
                 'Positive pairs (of 105)': int(r.n_positive),
                 'Pairs with q < 0.05 (positive/negative)': f'{int(r.n_q05)} ({int(r.n_q05_pos)}/{int(r.n_q05_neg)})',
                 'Median relative to unadjusted': '—' if v == 'B0' else f2(r.retention),
                 'Structure vs unadjusted, ρ (QAP P)': struct,
                 'Highest participation': ', '.join(LABEL[o] for o in r.top3.split(';'))})
t = pd.DataFrame(rows)
t.to_csv(TAB / 'Table_S2.csv', index=False)

# numbers quoted in the text and the table note
link = {k: pd.read_csv(p / 'base_residual_vs_bloodpool.csv').set_index('target') for k, p in SRC.items()}
chk = []
for k in SRC:
    for tgt, row in link[k].iterrows():
        chk.append(dict(sample=k, target=tgt, spearman_vs_log_aortic_bp=row.rho, p=row.p, q=row.q))
pd.DataFrame(chk).to_csv(CHK / 'stable2_bloodpool_links.csv', index=False)
pd.concat([m.assign(sample=k) for k, m in met.items()]).to_csv(CHK / 'stable2_numbers.csv')
print(t.to_string(index=False))
print('PC1 vs log aortic BP:', {k: round(v.loc['PC1 (B0)', 'rho'], 3) for k, v in link.items()})
