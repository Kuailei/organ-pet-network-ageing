"""Supplementary Fig. 9. Quality control of the organ fat indices.

PET/MRI: Dixon signal fat fraction (FF); fat–water swaps detected from the subcutaneous-fat FF in 10-cm craniocaudal bands
(band median < 50%: band removed from all organs; global swap: subcutaneous median < 50%, liver or muscle median > 60%,
or >= half of the bands swapped -> participant excluded). PET/CT: CT fat index (negative median HU in the eroded mask).
Reads R8 (fat mediation run) QC outputs; no participant identifiers are written.
"""
import json
from sstyle import *

Q = R8 / '03_qc'
q = pd.read_csv(Q / 'dixon_qc.csv')
zb = pd.read_csv(R8 / '01_dixon_ff/sat_zbands.csv')
bands = []
for _, r in zb.iterrows():
    b = json.loads(r.bands_json); nb = len(b)
    for k, x in enumerate(sorted(b, key=lambda x: x['z_from'])):   # band indices skip bands with < 2,000 fat voxels
        bands.append(dict(pid=r.PID, rel=k / max(nb - 1, 1), median=x['median'], swapped=x['swapped'], n=x['n']))
bands = pd.DataFrame(bands)
bands = bands.merge(q[['PID', 'global_swap']], left_on='pid', right_on='PID', how='left')
ff = pd.read_csv(Q / 'mediator_PETMRI_dixon_ff_e1.csv')
ff = ff[ff.PID.isin(q.PID[~q.excluded])]
hu = pd.read_csv(Q / 'mediator_PETCT_ct_fat_index_e1.csv')
summ = json.load(open(Q / 'qc_summary.json'))['PETMRI']
num = dict(n_dixon=len(q), global_swap=int(q.global_swap.sum()), local_swap_subjects=int(q.local_swap.sum()),
           swapped_bands=int(q.n_swapped_bands.sum()), total_bands=len(bands), n_with_ff=len(ff),
           swapped_band_share_end_bands=float(bands[bands.swapped].rel.isin([0, 1]).mean()))
assert num['global_swap'] == summ['global_swap'] and num['n_with_ff'] == 850
pd.Series(num).to_csv(CHK / 'sfig9_numbers.csv'); print(pd.Series(num))

F = Fig(183, 112)
a = F.ax(14, 9, 40, 34)
bins = np.linspace(0, 100, 51)
a.hist(bands['median'][~bands.swapped], bins=bins, color=GREY, label=f'kept bands (n = {int((~bands.swapped).sum()):,})')
a.hist(bands['median'][bands.swapped], bins=bins, color=RED, label=f'swapped bands (n = {int(bands.swapped.sum())})')
a.axvline(50, color=RED, ls='--', lw=0.6)
a.set_yscale('log'); a.set_xlabel('Median subcutaneous-fat FF of a 10-cm band (%)'); a.set_ylabel('Bands')
a.legend(loc='upper left', fontsize=4.9, handlelength=1.0)
despine(a)
F.tag(2, 4, 'a')

b = F.ax(72, 9, 40, 34)
pos = np.round(bands.rel * 10).astype(int)
sh = bands.assign(pos=pos).groupby('pos').swapped.mean() * 100
print(sh.round(1).to_dict())
b.bar(sh.index / 10, sh.values, width=0.08, color=RED)
b.set_xlabel('Relative band position\n(0 = lowest, 1 = highest z)'); b.set_ylabel('Bands swapped (%)')
b.set_xticks([0, 0.5, 1])
despine(b)
F.tag(60, 4, 'b')

c = F.ax(130, 9, 46, 34)
sm = q.sat_median
c.hist(sm[~q.global_swap], bins=np.linspace(40, 85, 46), color=GREY, label=f'included (n = {int((~q.global_swap).sum())})')
c.hist(sm[q.global_swap], bins=np.linspace(40, 85, 46), color=RED, label=f'global swap, excluded (n = {int(q.global_swap.sum())})')
c.set_yscale('log'); c.set_ylim(0.8, 600)
c.axvline(70, color=MUTED, ls=':', lw=0.6); c.text(69.5, 30, 'expected\n> 70%', fontsize=4.6, color=MUTED, ha='right')
c.set_xlabel('Subcutaneous-fat FF after band removal,\nparticipant median (%)'); c.set_ylabel('Participants')
c.legend(loc='upper left', fontsize=4.9, handlelength=1.0)
despine(c)
F.tag(118, 4, 'c')

ORG_FF = [o for o in ORGANS if o in ff.columns and ff[o].notna().sum() > 0]
d = F.ax(20, 62, 72, 36)
data = [ff[o].dropna().values for o in ORG_FF]
bp = d.boxplot(data, widths=0.6, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=0.8),
               boxprops=dict(lw=0.5), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
for p_ in bp['boxes']:
    p_.set_facecolor(LIGHT)
d.set_xticks(range(1, len(ORG_FF) + 1)); d.set_xticklabels([LABEL[o] for o in ORG_FF], rotation=40, ha='right', fontsize=5.0)
d.set_ylabel('Dixon fat fraction (%)')
d.text(ORG_FF.index('lung') + 1, 53, 'air:\nnot\ninformative', ha='center', va='bottom', fontsize=4.3, color=MUTED)
d.set_title(f'PET/MRI, organ medians after one-voxel erosion (n = {len(ff)})', fontsize=5.6, pad=3)
despine(d)
F.tag(2, 56, 'd')

ORG_HU = [o for o in ORGANS if o in hu.columns and hu[o].notna().sum() > 0]
e = F.ax(110, 62, 68, 36)
data = [hu[o].dropna().values for o in ORG_HU]
bp = e.boxplot(data, widths=0.6, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=0.8),
               boxprops=dict(lw=0.5), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
for p_ in bp['boxes']:
    p_.set_facecolor(LIGHT)
e.set_xticks(range(1, len(ORG_HU) + 1)); e.set_xticklabels([LABEL[o] for o in ORG_HU], rotation=40, ha='right', fontsize=5.0)
e.set_ylabel('CT fat index (−median HU)')
e.text(ORG_HU.index('lung') + 1, 172, 'air: not informative', ha='center', va='bottom', fontsize=4.3, color=MUTED)
e.set_title(f'PET/CT, eroded masks (n = {len(hu)})', fontsize=5.6, pad=3)
e.axhline(0, color=GREY, lw=0.4)
despine(e)
F.tag(98, 56, 'e')
F.save('Supplementary_Fig_9')
