"""Per-subject metric computation on the K=4000 compressed representation (one subject x session -> one cache file)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r7_common import *  # noqa

BAND_VERSIONS = ['main', 'fatP75', 'fatP95', 'visceralP90', 'highP90', 'fixed']
FF_VERSIONS = ['P90', 'P75', 'P95', 'fixed06']
CACHE_VERSION = 'r7_metrics_v1'


def wq(x, cw, q):
    """x sorted, cw normalised cumulative weights (len n). First index with cw >= q."""
    return float(x[min(np.searchsorted(cw, q - 1e-15, side='left'), len(x) - 1)])


class Dist:
    def __init__(self, x, w):
        x = np.asarray(x, float); w = np.asarray(w, float)
        self.raw = (x, w)
        self.fz = ov.distribution(x, w)              # frozen: sorted x, normalised w, cw, wx, within
        self.x, self.w = self.fz[0], self.fz[1]
        self.cw = np.cumsum(self.w); self.cw[-1] = 1.0
        self.mean = float(self.w @ self.x)
        d = self.x - self.mean
        self.var = float(self.w @ d ** 2)
        self.sd = np.sqrt(self.var)
        self.skew = float(self.w @ d ** 3) / self.var ** 1.5
        self.kurt = float(self.w @ d ** 4) / self.var ** 2 - 3
        self.p10, self.p50, self.p90 = (wq(self.x, self.cw, q) for q in (.1, .5, .9))
        self.within = self.fz[4]

    def q(self, p):
        return wq(self.x, self.cw, p)

    def hist(self, bw, nb):
        b = np.clip(np.floor(self.x / bw).astype(int), 0, None)
        h = np.bincount(np.minimum(b, nb - 1), weights=self.w, minlength=nb)
        return h

    def nbins(self, bw):
        return int(np.floor(max(self.x[-1], 0) / bw)) + 1


def entropy(h):
    h = h[h > 0]
    return float(-(h * np.log2(h)).sum())


def jsd(p, q):
    m = .5 * (p + q)
    def kl(a):
        k = a > 0
        return float((a[k] * np.log2(a[k] / m[k])).sum())
    return .5 * kl(p) + .5 * kl(q)


def cdf_grid(a, b):
    """Exact step-function representation on the merged support: z (grid), dF = F_A - F_B on [z_k, z_{k+1})."""
    z = np.unique(np.concatenate([a.x, b.x]))
    fa = np.r_[0., a.cw][np.searchsorted(a.x, z[:-1], side='right')]
    fb = np.r_[0., b.cw][np.searchsorted(b.x, z[:-1], side='right')]
    return z, fa - fb


def band_integrals(z, dF, cuts):
    """2 * integral of dF^2 over (-inf, c) for each cut c (exact, partial intervals handled)."""
    dz = np.diff(z); s = dF ** 2
    cum = np.r_[0., np.cumsum(dz * s)]
    out = []
    for c in cuts:
        if c <= z[0]:
            out.append(0.0); continue
        if c >= z[-1]:
            out.append(2 * cum[-1]); continue
        k = np.searchsorted(z, c, side='right') - 1
        out.append(2 * (cum[k] + (c - z[k]) * s[k]))
    return np.array(out)


def subject_metrics(dists, union_x, union_w, with_bands=True):
    """dists: dict organ -> Dist. Returns dict of arrays."""
    D = [dists[n] for n in NAMES]
    out = {}
    # node level
    out['N1_within'] = np.array([d.within for d in D])
    out['N2_mean'] = np.array([d.mean for d in D])
    out['N4_var'] = np.array([d.var for d in D])
    nb = max(d.nbins(.1) for d in D); nbs = max(d.nbins(.25) for d in D)
    H = [d.hist(.1, nb) for d in D]; Hs = [d.hist(.25, nbs) for d in D]
    out['N3_entropy'] = np.array([entropy(h) for h in H])
    # log and shape versions
    lg = [Dist(np.log(np.maximum(d.raw[0], CONFIG['metric_details']['log_floor'])), d.raw[1]) for d in D]
    out['log_clip_frac'] = np.array([float(d.raw[1][d.raw[0] <= CONFIG['metric_details']['log_floor']].sum() / d.raw[1].sum()) for d in D])
    sh = [ov.distribution(d.x - d.p50, d.w) for d in D]
    # cut points
    sc, vf = dists['subcutaneous_fat'], dists['torso_fat']
    o = np.argsort(union_x, kind='stable'); ux = union_x[o]; uw = np.cumsum(union_w[o]); uw /= uw[-1]
    tau = dict(fatP90=sc.q(.9), fatP75=sc.q(.75), fatP95=sc.q(.95), visceralP90=vf.q(.9), highP75=wq(ux, uw, .75), highP90=wq(ux, uw, .9))
    out['tau'] = np.array([tau[k] for k in ['fatP90', 'fatP75', 'fatP95', 'visceralP90', 'highP75', 'highP90']])
    bands = dict(main=(tau['fatP90'], tau['highP75']), fatP75=(tau['fatP75'], tau['highP75']), fatP95=(tau['fatP95'], tau['highP75']),
                  visceralP90=(tau['visceralP90'], tau['highP75']), highP90=(tau['fatP90'], tau['highP90']), fixed=(0.6, 2.0))
    # fat-like fraction (13 non-fat organs)
    for v, t in zip(FF_VERSIONS, [tau['fatP90'], tau['fatP75'], tau['fatP95'], 0.6]):
        out['ff_' + v] = np.array([float(dists[n].w[dists[n].x < t].sum()) for n in NONFAT])
    # M11 features
    F = np.array([[d.mean, d.sd, d.skew, d.kurt, entropy(h), d.p10, d.p50, d.p90] for d, h in zip(D, H)])
    Fz = (F - F.mean(0)) / F.std(0)
    R11 = np.corrcoef(Fz)
    ne = len(IU[0])
    E = {k: np.empty(ne) for k in ['ED', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8', 'M8s', 'M9', 'M10', 'C']}
    BANDS = {v: np.empty((ne, 3)) for v in BANDS_V} if with_bands else {}
    for e, (i, j) in enumerate(zip(*IU)):
        a, b = D[i], D[j]
        E['ED'][e] = ov.energy(a.fz, b.fz)
        E['C'][e] = ov.cross_abs(a.fz, b.fz)
        E['M2'][e] = ov.energy(lg[i].fz, lg[j].fz)
        E['M3'][e] = abs(a.mean - b.mean)
        E['M4'][e] = abs(a.p50 - b.p50)
        E['M5'][e] = ov.energy(sh[i], sh[j])
        z, dF = cdf_grid(a, b)
        E['M6'][e] = float(np.dot(np.diff(z), np.abs(dF)))
        E['M7'][e] = float(np.abs(dF).max())
        E['M8'][e] = jsd(H[i], H[j]); E['M8s'][e] = jsd(Hs[i], Hs[j])
        E['M9'][e] = abs(out['N3_entropy'][i] - out['N3_entropy'][j])
        E['M10'][e] = abs(a.var - b.var)
        if with_bands:
            tot = band_integrals(z, dF, [np.inf])[0]
            for v, (tf, th) in bands.items():
                lo_, mid_ = band_integrals(z, dF, [tf, max(tf, th)])
                BANDS[v][e] = (lo_, mid_ - lo_, tot - mid_)
    out['M0'] = np.exp(-E['ED']); out['M1'] = -E['ED']
    for k in ['M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8', 'M8s', 'M9', 'M10']:
        out[k] = -E[k]
    out['M11'] = R11[IU]
    out['ED'] = E['ED']; out['C'] = E['C']
    for v in BANDS:
        out['band_' + v] = BANDS[v]
    out['mid_empty'] = np.array([bands[v][0] >= bands[v][1] for v in BANDS_V])
    return out


BANDS_V = BAND_VERSIONS


def load(co, pid, ses=None):
    sx, sw = KEYS[co]
    with np.load(cache_path(co, pid, ses)) as z:
        miss = [n for n in NAMES if n + sx not in z.files]
        if miss:
            raise KeyError(f'{co} {pid} {ses}: missing ROI {miss}')
        raw = {n: (z[n + sx].astype(float), z[n + sw].astype(float)) for n in NAMES}
    return raw


def compute_one(args):
    co, pid, ses = args
    f = RUN / '02_metrics' / 'cache' / co / (pid + (f'__{ses}' if ses else '') + '.npz')
    if f.exists():
        with np.load(f) as z:
            if str(z['version']) == CACHE_VERSION:
                return str(f)
    raw = load(co, pid, ses)
    dists = {n: Dist(*raw[n]) for n in NAMES}
    ux = np.concatenate([raw[n][0] for n in NAMES]); uw = np.concatenate([raw[n][1] for n in NAMES])
    res = subject_metrics(dists, ux, uw)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix('.tmp.npz')
    np.savez(tmp, version=CACHE_VERSION, **res)
    tmp.rename(f)
    return str(f)
