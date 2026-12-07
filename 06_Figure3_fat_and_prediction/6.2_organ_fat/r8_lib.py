"""Shared helpers: covariate tables, edge matrices, R engine calls."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r8_common import *  # noqa


def cov_csv(co, f):
    s = subjects(co)
    cols = ['PID', 'age', 'male', 'BMI', 'sex'] + (['scanner'] if co == 'PETCT' else [])
    s[cols].to_csv(f, index=False)
    return str(f)


def bmi_mean():
    return float(pd.read_csv(SENS / '03_R5' / 'E7' / '01_inputs' / 'subjects_PETMRI.csv').BMI.mean())


def edges_W(co):
    s = subjects(co)
    f = SRC / 'all_connectomes.npz' if co == 'PETMRI' else CTV / '02_network_scores' / 'all_connectomes.npz'
    with np.load(f) as z:
        assert list(z['roi_names'].astype(str)) == NAMES
        A = z['adjacency'] if 'adjacency' in z.files else z['W']
        idx = {p: k for k, p in enumerate(z['PID'].astype(str))}
        return np.array([A[idx[p]][IU] for p in s.PID])


def sigma():
    ax = pd.read_csv(SENS / '03_R5' / 'E7' / '02_age_axis' / 'frozen_age_axis.csv')
    assert ax.edge_id.tolist() == EDGE_ID
    return ax.sigma.to_numpy()


def fig1_groups():
    t = pd.read_csv(SENS / '02_fig1_edge_gam' / 'E7' / 'edge_age_effects_gam.csv')
    eid = (t.roi_i + '__' + t.roi_j).tolist(); assert eid == EDGE_ID
    sig = t.q_age.lt(.05)
    return pd.Series(np.where(sig & (t.delta_std > 0), 'convergent', np.where(sig & (t.delta_std < 0), 'divergent', 'other')), index=EDGE_ID)


def rfit(spec, tag):
    d = RUN / 'logs' / 'rfit'; d.mkdir(parents=True, exist_ok=True)
    js(spec, d / f'{tag}.json')
    run_r(CODE / 'r8_fit.R', d / f'{tag}.json', log=d / f'{tag}.log')


def mediator(co, version='e1'):
    if co == 'PETMRI':
        f = RUN / '03_qc' / f'mediator_PETMRI_dixon_ff_{version}.csv'
    else:
        f = RUN / '03_qc' / (f'mediator_PETCT_ct_fat_index_{version}.csv' if version != 'liverminusspleen' else 'mediator_PETCT_ct_fat_index_liverminusspleen_e1.csv')
    t = pd.read_csv(f, dtype={'PID': str})
    assert t.PID.tolist() == subjects(co).PID.tolist()
    return t
