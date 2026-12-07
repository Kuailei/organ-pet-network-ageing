"""Stage 02: CT HU per subject x organ in CT space (erosion 0 / 1 / 2; vertebrae erosion +1, window -250..1000; others -250..250)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r8_common import *  # noqa
import nibabel as nib
from s01_ff import erode
from concurrent.futures import ProcessPoolExecutor

D2 = RUN / '02_ct_hu'


def one(args):
    pid, ct, organ, tissue = args
    out = D2 / 'cache' / f'{pid}.csv'
    if out.exists():
        return str(out)
    hu = np.asanyarray(nib.load(ct).dataobj).astype(np.float32)
    segs = {'organ': np.rint(np.asanyarray(nib.load(organ).dataobj)).astype(np.uint8),
            'tissue': np.rint(np.asanyarray(nib.load(tissue).dataobj)).astype(np.uint8)}
    C = CONFIG['ct']; rows = []
    for n in NAMES:
        src, lab = CT_ROI[n]
        m = np.isin(segs[src], lab); nb = int(m.sum())
        lo, hi = C['vertebrae']['window'] if n == 'vertebrae' else C['window']
        for e in (0, 1, 2):
            ee = e + C['vertebrae']['erosion_offset'] if n == 'vertebrae' else e
            me = erode(m, ee); v = hu[me]; n_all = len(v); v = v[(v >= lo) & (v <= hi)]
            r = dict(PID=pid, organ=n, erosion=e, erosion_voxels=ee, n_before=nb, n_after=int(me.sum()), n_in_window=len(v),
                     frac_in_window=len(v) / n_all if n_all else np.nan)
            if len(v) >= CONFIG['dixon']['erosion']['min_voxels']:
                p25, med, p75 = np.percentile(v, [25, 50, 75])
                r.update(median=float(med), mean=float(v.mean()), p25=float(p25), p75=float(p75))
            else:
                r.update(median=np.nan, mean=np.nan, p25=np.nan, p75=np.nan)
            rows.append(r)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp'); pd.DataFrame(rows).to_csv(tmp, index=False); tmp.rename(out)
    return str(out)


def main():
    (D2 / 'cache').mkdir(parents=True, exist_ok=True)
    s = subjects('PETCT'); s = s[s.status == 'ok']
    with ProcessPoolExecutor(WORKERS) as ex:
        for k, _ in enumerate(ex.map(one, [(r.PID, r.ct, r.organ_seg, r.tissue_seg) for r in s.itertuples()], chunksize=1)):
            if k % 50 == 0:
                print('hu', k, '/', len(s), flush=True)
    t = pd.concat([pd.read_csv(D2 / 'cache' / f'{p}.csv', dtype={'PID': str}) for p in s.PID])
    t.to_csv(D2 / 'hu_long.csv', index=False)
    print(t[t.erosion == 1].groupby('organ')['median'].describe().round(1).to_string(), flush=True)
    mark('02_ct_hu', dict(n=int(t.PID.nunique())))


if __name__ == '__main__':
    main()
