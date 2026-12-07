"""Stage 05: setting A sensitivity - elastic net, gradient boosting, platform standardisation, EX sample (point + bootstrap CI)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s02_external import *  # noqa

VARIANTS = dict(elastic_net=dict(model='enet'), gbm=dict(model='gbm'), platform_std=dict(platform=True), EX=dict(exclude_EX=True))


def main():
    assert_locked()
    out = RUN / '05_sensitivity'
    M, G, prm = [], [], []
    for v, kw in VARIANTS.items():
        m, g, _, p = run_A(tag=v, **kw)
        m.insert(0, 'variant', v); g.insert(0, 'variant', v)
        M.append(m); G.append(g); prm.append(p)
        print(v, flush=True); print(g[g.primary].round(4).to_string(index=False), flush=True)
    pd.concat(M).to_csv(out / 'sensitivity_mae.csv', index=False)
    pd.concat(G).to_csv(out / 'sensitivity_gains.csv', index=False)
    pd.concat(prm).to_csv(out / 'sensitivity_selected_params.csv', index=False)
    mark('05_sensitivity')


if __name__ == '__main__':
    main()
