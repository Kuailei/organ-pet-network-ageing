"""Stage 11 (section 6): fat-like tissue fraction per organ; age models, PET/CT tests, internal mediation, EX re-run."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from r7_lib import *  # noqa
from r7_metrics import FF_VERSIONS
from s06_decomposition import boot

D11 = RUN / '11_fat_fraction'
FC = CONFIG['fat_fraction']
TOP, BOT = FC['top_row'], FC['bottom_row']
KEY6 = CONFIG['bands']['key_edges']
GRID = np.arange(45, 88.0001, .5)


def logit(p):
    p = np.clip(p, .001, .999)
    return np.log(p / (1 - p))


def fit_ff(co, s, F, tag, curves=True, bmi=None):
    r = contrasts(co, s, F, NONFAT, tag, curves=curves, grid=GRID, bmi=bmi)
    t, cur = (r if curves else (r, None))
    t['organ'] = NONFAT; t['contrast_std'] = t.contrast_raw / F.std(0, ddof=1)
    return t, cur


def main():
    ensure_dirs()
    out_c, out_cur, out_sens, med = [], [], [], []
    sigW = matrix('PETMRI', 'M0').std(0, ddof=1)
    for co in ['PETMRI', 'PETCT']:
        s = subjects(co)
        F = matrix(co, 'ff_P90')
        t, cur = fit_ff(co, s, F, f'ff_P90_{co}')
        t['cohort'] = co; cur['cohort'] = co
        sel = t.organ.isin(TOP)
        t['p_one_sided'] = t.p_contrast_one_sided
        t['q_top3'] = np.nan; t.loc[sel, 'q_top3'] = bh(t.p_contrast_one_sided[sel])
        t['ci_low'] = t.contrast_raw - 1.96 * t.contrast_se; t['ci_high'] = t.contrast_raw + 1.96 * t.contrast_se
        t['role'] = 'test' if co == 'PETCT' else 'descriptive'
        out_c.append(t); out_cur.append(cur.rename(columns={'outcome': 'organ'}))
        for v in FF_VERSIONS[1:] + ['logitP90']:
            Fv = logit(F) if v == 'logitP90' else matrix(co, 'ff_' + v)
            tv, _ = fit_ff(co, s, Fv, f'ff_{v}_{co}', curves=False)
            tv['cohort'] = co; tv['version'] = v; out_sens.append(tv)
        # bootstrap: fat-fraction contrasts + mediation (R5 subject draws)
        W = matrix(co, 'M0'); ix = [EDGE_ID.index(e) for e in KEY6]
        ca = np.column_stack([F[:, NONFAT.index(e.split('__')[0])] if e.split('__')[0] in NONFAT else F[:, NONFAT.index(e.split('__')[1])] for e in KEY6])
        cb = np.column_stack([F[:, NONFAT.index(e.split('__')[1])] if (e.split('__')[0] in NONFAT and e.split('__')[1] in NONFAT) else ca[:, k]
                              for k, e in enumerate(KEY6)])
        has_b = [bool(e.split('__')[0] in NONFAT and e.split('__')[1] in NONFAT) for e in KEY6]
        X = {'ff': F, 'W6': W[:, ix], 'ca': ca, 'cb': cb}
        d = RUN / 'logs' / 'rfit' / f'boot_fat_{co}'; d.mkdir(parents=True, exist_ok=True)
        if not (d / 'boot_meta.json').exists():
            spec = dict(mode='boot', cohort=co, subjects=subj_csv(s, d / 'subjects.csv'), rhs=stats_rhs(co), bmi_mean=bmi_mean(),
                        B=CONFIG['n_boot_custom'], seed=CONFIG['seeds']['r5'], min_stratum_n=3 if PILOT else 10,
                        strata=['sex'] if co == 'PETMRI' else ['sex', 'scanner'], outdir=str(d),
                        tasks={'ff': dict(type='contrast', Y='ff'), 'med': dict(type='mediation', Y='W6', cov_a='ca', cov_b='cb', has_b=has_b)},
                        matrices={'ff': tmpcsv(F, NONFAT, d / 'm_ff.csv'), 'W6': tmpcsv(X['W6'], KEY6, d / 'm_W6.csv'),
                                  'ca': tmpcsv(ca, KEY6, d / 'm_ca.csv'), 'cb': tmpcsv(cb, KEY6, d / 'm_cb.csv')})
            rfit(spec, f'boot_fat_{co}')
        bf = pd.read_csv(d / 'ff.csv').pivot(index='rep', columns='col', values='value').to_numpy()     # (B, 13) raw contrasts
        top_ix = [NONFAT.index(n) for n in TOP]; sp = NONFAT.index('spleen')
        tb = bf[:, top_ix].mean(1) - bf[:, sp]
        tp = float(t.contrast_raw[top_ix].mean() - t.contrast_raw[sp])
        js(dict(cohort=co, top3_minus_spleen=tp, ci=ci(tb), B=len(tb), role='test' if co == 'PETCT' else 'descriptive'), D11 / f'top3_minus_spleen_{co}.json')
        t.loc[:, 'top3_minus_spleen'] = tp; t.loc[:, 'top3_minus_spleen_ci_low'], t.loc[:, 'top3_minus_spleen_ci_high'] = ci(tb)
        # mediation point (same model as the bootstrap) + CI
        mb = pd.read_csv(d / 'med.csv')     # rep, col, V1 (total), V2 (adjusted)
        vc = [c for c in mb.columns if c not in ('rep', 'col')]
        for k, e in enumerate(KEY6):
            g = mb[mb.col == k + 1]
            tot_b, adj_b = g[vc[0]].to_numpy(), g[vc[1]].to_numpy()
            extra = {'fa': ca[:, [k]]}
            if has_b[k]:
                extra['fb'] = cb[:, [k]]
            t0 = contrasts(co, s, W[:, [ix[k]]], [e], f'med_total_{co}_{k}')
            t1 = contrasts(co, s, W[:, [ix[k]]], [e], f'med_adj_{co}_{k}', extra=extra)
            a0, a1 = float(t0.contrast_raw[0]), float(t1.contrast_raw[0])
            pe = 1 - adj_b / tot_b
            med.append(dict(cohort=co, edge_id=e, covariates='+'.join(x for x in e.split('__') if x in NONFAT), a_total=a0 / sigW[ix[k]],
                            a_adjusted=a1 / sigW[ix[k]], proportion_explained=1 - a1 / a0, ci_low=ci(pe)[0], ci_high=ci(pe)[1], B=len(pe)))
    C = pd.concat(out_c); C.to_csv(D11 / 'fat_fraction_contrasts.csv', index=False)
    pd.concat(out_cur).to_csv(D11 / 'fat_fraction_curves.csv', index=False)
    pd.concat(out_sens).to_csv(D11 / 'fat_fraction_sensitivity.csv', index=False)
    pd.DataFrame(med).to_csv(D11 / 'internal_mediation.csv', index=False)
    # EX re-run of 6.2 and 6.4
    exr = []
    for co in ['PETMRI', 'PETCT']:
        s = subjects(co); k = ~s.in_EX.to_numpy(); se = s[k].reset_index(drop=True)
        F = matrix(co, 'ff_P90')[k]
        t, _ = fit_ff(co, se, F, f'EX_ff_P90_{co}', curves=False, bmi=bmi_mean('EX'))
        sel = t.organ.isin(TOP); t['q_top3'] = np.nan; t.loc[sel, 'q_top3'] = bh(t.p_contrast_one_sided[sel])
        d = RUN / 'logs' / 'rfit' / f'boot_fat_EX_{co}'; d.mkdir(parents=True, exist_ok=True)
        if not (d / 'boot_meta.json').exists():
            spec = dict(mode='boot', cohort=co, subjects=subj_csv(se, d / 'subjects.csv'), rhs=stats_rhs(co), bmi_mean=bmi_mean('EX'),
                        B=CONFIG['n_boot_custom'], seed=CONFIG['seeds']['r5'], min_stratum_n=3 if PILOT else 10,
                        strata=['sex'] if co == 'PETMRI' else ['sex', 'scanner'], outdir=str(d), tasks={'ff': dict(type='contrast', Y='ff')},
                        matrices={'ff': tmpcsv(F, NONFAT, d / 'm_ff.csv')})
            rfit(spec, f'boot_fat_EX_{co}')
        bf = pd.read_csv(d / 'ff.csv').pivot(index='rep', columns='col', values='value').to_numpy()
        top_ix = [NONFAT.index(n) for n in TOP]; sp = NONFAT.index('spleen')
        tb = bf[:, top_ix].mean(1) - bf[:, sp]
        t['cohort'] = co; t['sample'] = 'EX'; t['n'] = len(se)
        t['top3_minus_spleen'] = float(t.contrast_raw[top_ix].mean() - t.contrast_raw[sp]); t['top3_minus_spleen_ci_low'], t['top3_minus_spleen_ci_high'] = ci(tb)
        exr.append(t)
    pd.concat(exr).to_csv(D11 / 'EX_fat_fraction_contrasts.csv', index=False)
    print(C[['cohort', 'organ', 'contrast_raw', 'contrast_std', 'p_contrast_one_sided', 'q_top3']].round(4).to_string(),
          pd.DataFrame(med).round(3).to_string(), sep='\n', flush=True)
    mark('07_fat')


if __name__ == '__main__':
    main()
