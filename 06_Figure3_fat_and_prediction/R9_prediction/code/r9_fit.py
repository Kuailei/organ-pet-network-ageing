"""Shared fitting / evaluation routines for settings A, B, C and the sensitivity analyses."""
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r9_common import *  # noqa

warnings.filterwarnings('ignore', category=UserWarning)


def fit_predict(task):
    """task: dict(train=co, test=co, target, fset, model, seed, train_idx=None, test_idx=None, scanner=False, platform=False,
    exclude_EX=False). Indices refer to rows of the subject tables. Returns predictions on the test rows and the chosen parameters."""
    from sklearn.base import clone   # noqa: F401
    t = task
    s_tr, s_te = subjects(t['train']), subjects(t['test'])
    F_tr = features(t['train']); F_te = F_tr if t['test'] == t['train'] else features(t['test'])
    Xtr, ytr, names, ncov, oktr = design(t['train'], t['target'], t['fset'], s_tr, F_tr, t.get('scanner', False))
    Xte, yte, _, _, okte = design(t['test'], t['target'], t['fset'], s_te, F_te, t.get('scanner', False))
    itr = np.flatnonzero(oktr) if t.get('train_idx') is None else np.asarray(t['train_idx'])
    ite = np.flatnonzero(okte) if t.get('test_idx') is None else np.asarray(t['test_idx'])
    if t.get('exclude_EX'):
        itr = itr[~s_tr.in_EX.to_numpy()[itr]]; ite = ite[~s_te.in_EX.to_numpy()[ite]]
    itr = itr[oktr[itr]]; ite = ite[okte[ite]]
    gs = SEARCH[t.get('model', 'ridge')](t['seed'])
    gs.fit(Xtr[itr], ytr[itr])
    Xp = Xte[ite].copy()
    if t.get('platform'):
        nf = Xp.shape[1] - ncov
        mtr, sdtr = Xtr[itr, :nf].mean(0), Xtr[itr, :nf].std(0)
        mte, sdte = Xte[ite, :nf].mean(0), Xte[ite, :nf].std(0)
        Xp[:, :nf] = mtr + sdtr * (Xp[:, :nf] - mte) / np.where(sdte > 0, sdte, 1)
    pred = gs.predict(Xp)
    out = dict(key=t.get('key'), test_idx=ite, pred=pred, y=yte[ite], n_train=len(itr), n_test=len(ite), params=best_param(gs),
               boundary=at_boundary(gs))
    if t.get('return_model'):
        out['model'] = gs.best_estimator_; out['names'] = names; out['Xte'] = Xp
    return out


def eval_external(preds, y, strata, B, P, seed, comparisons, descriptive=None):
    """preds: dict set -> prediction vector (same subjects, same order). Returns (mae table, gain table)."""
    sets = list(preds)
    AE = {k: np.abs(preds[k] - y) for k in sets}
    idx = strat_boot(strata, B, seed)
    BM = {k: AE[k][idx].mean(1) for k in sets}
    mrows = []
    for k in sets:
        sc = scores(y, preds[k]); lo, hi = np.quantile(BM[k], [.025, .975])
        mrows.append(dict(feature_set=k, n_test=len(y), **sc, mae_ci_low=float(lo), mae_ci_high=float(hi)))
    grows = []
    for j, (code, (x, ref, _)) in enumerate({**comparisons, **(descriptive or {})}.items()):
        if x not in AE or ref not in AE:
            continue
        g = BM[ref] - BM[x]
        grows.append(dict(comparison=code, set_x=x, set_ref=ref, gain=float(AE[ref].mean() - AE[x].mean()),
                          gain_ci_low=float(np.quantile(g, .025)), gain_ci_high=float(np.quantile(g, .975)),
                          p=paired_perm(AE[ref], AE[x], P, seed + 101 + j), primary=code in comparisons))
    g = pd.DataFrame(grows)
    g['q'] = np.nan
    pm = g.primary
    if pm.any():
        g.loc[pm, 'q'] = bh(g.loc[pm, 'p'].to_numpy())
    return pd.DataFrame(mrows), g
