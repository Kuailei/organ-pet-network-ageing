"""Stage 03: R5 (ageing direction vs BMI projection) on E7 and EX with the original R5 code (copy in code/R5; only change:
endpoints asserted fixed 41/68 and R2 path from config). PET/MRI inputs = original R5 01_inputs minus excluded rows;
PET/CT inputs unchanged. Age axis from the re-run R2 output of the same sample."""
import sys
import shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from se_lib import *  # noqa

R5C = CODE / 'R5'
SUBDIRS = ['00_QC', '01_inputs', '02_age_axis', '03_edge_effects', '04_projection', '05_bootstrap', '06_sensitivity', '07_figures',
           '08_source_data', '09_report', 'logs']
STAGES = [('axis', 'fit_R5_edges.R', ['axis']), ('edges', 'fit_R5_edges.R', ['edges']), ('qap', 'run_R5_qap.R', []),
          ('sens_point', 'run_R5_sensitivity.R', ['point'])] + \
         [(f'boot_{b}', 'bootstrap_R5.R', ['run', b]) for b in ['main', 'S2_SUL', 'S4a_uptake_dose', 'S4b_reconstruction', 'S4c_same_day']] + \
         [('boot_summary', 'bootstrap_R5.R', ['summarize']), ('sens_assemble', 'run_R5_sensitivity.R', ['assemble']), ('figures', 'plot_R5_main.R', [])]


def build_inputs(S, rd):
    excl = exclusion(S)['PETMRI']
    src = R5_RUN / '01_inputs'
    keep_pids = None
    if PILOT:
        keep_pids = pd.read_csv(RUN / '02_fig1_edge_gam' / S / 'analysis_subjects.csv', dtype={'PID': str}).PID
    for f in sorted(src.iterdir()):
        if f.name == 'config_locked_resolved.json':
            continue
        if f.name.endswith('_PETMRI.csv'):
            # filter rows as raw text so that every retained value stays byte-identical (no float re-serialisation)
            import csv
            lines = f.read_text().splitlines(keepends=True)
            head = next(csv.reader([lines[0]]))
            assert head[0] == 'PID', f.name
            ks = set(keep_pids) if keep_pids is not None else None
            kept = [lines[0]] + [ln for ln in lines[1:] if (lambda pid: pid not in excl and (ks is None or pid in ks))(next(csv.reader([ln]))[0])]
            (rd / '01_inputs' / f.name).write_text(''.join(kept))
        else:
            shutil.copy(f, rd / '01_inputs' / f.name)
    cfg = json.loads((src / 'config_locked_resolved.json').read_text())
    cfg['paths']['disc_R2_dir_abs'] = str(RUN / '02_fig1_edge_gam' / S)
    cfg['sensitivity_extreme_scans'] = dict(sample=S, excluded_PETMRI=sorted(excl), original_run=str(R5_RUN),
                                            note='PET/MRI rows removed from original 01_inputs; PET/CT unchanged; age axis from re-run R2 (fixed 41/68)')
    if PILOT:
        cfg['bootstrap'].update(B_main=20, B_sensitivity=20, batch_size=10)
        cfg['qap']['n_perm'] = 199
    (rd / '01_inputs' / 'config_locked_resolved.json').write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    # R2 subject order must equal the R5 PET/MRI row order (axis stage checks y/age/BMI equality)
    sm = pd.read_csv(rd / '01_inputs' / 'subjects_PETMRI.csv', dtype={'PID': str})
    r2s = pd.read_csv(RUN / '02_fig1_edge_gam' / S / 'analysis_subjects.csv', dtype={'PID': str})
    assert sm.PID.tolist() == r2s.PID.tolist(), 'R5 / R2 subject order mismatch'
    return len(sm)


def run_sample(S):
    rd = RUN / '03_R5' / S
    for d in SUBDIRS:
        (rd / d).mkdir(parents=True, exist_ok=True)
    n = build_inputs(S, rd)
    env = {**os.environ, 'R5_WORKERS': str(WORKERS)}
    env.pop('R5_DEBUG_B', None)
    status = {}
    for name, script, args in STAGES:
        mark = rd / 'logs' / f'{name}.done'
        if mark.exists():
            continue
        p = subprocess.run([RSCRIPT, str(R5C / script), str(rd), *args], text=True, capture_output=True, env=env)
        (rd / 'logs' / f'{name}.log').write_text(p.stdout + '\n' + p.stderr)
        if p.returncode:
            raise RuntimeError(f'R5 {S} {name} failed: ' + p.stderr[-3000:])
        mark.write_text('ok')
        print('R5', S, name, 'done', flush=True)
    return n


def compare(S):
    from scipy import stats
    rd = RUN / '03_R5' / S
    o, n = R5_RUN, rd
    axo, axn = pd.read_csv(o / '02_age_axis' / 'frozen_age_axis.csv'), pd.read_csv(n / '02_age_axis' / 'frozen_age_axis.csv')
    res = dict(sample=S, norm_a_orig=float(axo.norm_a.iloc[0]), norm_a_new=float(axn.norm_a.iloc[0]),
               cosine_A_new_vs_orig=float(np.dot(axo.A, axn.A)), max_abs_sigma_rel_change=float((axn.sigma / axo.sigma - 1).abs().max()))
    io, inn = pd.read_csv(o / '05_bootstrap' / 'intervals_all.csv'), pd.read_csv(n / '05_bootstrap' / 'intervals_all.csv')
    rows = []
    for co in ['PETMRI', 'PETCT']:
        for met in ['c', 'cosine', 'aligned_energy_fraction']:
            for lab, t in [('orig', io), ('new', inn)]:
                r = t[(t.branch == 'main') & (t.interval_type == 'fixed_axis_subject_bootstrap') & (t.cohort == co) & (t.metric == met)]
                rf = t[(t.branch == 'main') & (t.interval_type != 'fixed_axis_subject_bootstrap') & (t.cohort == co) & (t.metric == met)]
                rows.append(dict(cohort=co, metric=met, version=lab, point=r.point.iloc[0] if len(r) else np.nan,
                                 ci_low=r.ci_low.iloc[0] if len(r) else np.nan, ci_high=r.ci_high.iloc[0] if len(r) else np.nan,
                                 full_pipeline_ci_low=rf.ci_low.iloc[0] if len(rf) else np.nan, full_pipeline_ci_high=rf.ci_high.iloc[0] if len(rf) else np.nan,
                                 B=int(r.B_used.iloc[0]) if len(r) else 0))
    proj = pd.DataFrame(rows)
    proj.to_csv(rd / 'comparison_projection.csv', index=False)
    res['projection'] = proj.to_dict('records')
    ci_ok = proj[(proj.version == 'new') & proj.metric.isin(['c', 'cosine'])]
    res['c_cosine_CI_exclude_0'] = bool(((ci_ok.ci_low > 0) | (ci_ok.ci_high < 0)).all())
    oco, ocn = pd.read_csv(o / '04_projection' / 'organ_contributions.csv'), pd.read_csv(n / '04_projection' / 'organ_contributions.csv')
    for co in ['PETMRI', 'PETCT']:
        a = oco[oco.cohort == co].sort_values('organ_contribution', ascending=False).organ.head(3).tolist()
        b = ocn[ocn.cohort == co].sort_values('organ_contribution', ascending=False).organ.head(3).tolist()
        res[f'organ_top3_{co}'] = dict(orig=a, new=b, unchanged=a == b)
    qo, qn = pd.read_csv(o / '04_projection' / 'qap_results.csv'), pd.read_csv(n / '04_projection' / 'qap_results.csv')
    res['qap'] = [dict(test=t, orig_cos=qo.observed_cosine[i], orig_p=qo.p_two_sided[i], new_cos=qn.observed_cosine[i], new_p=qn.p_two_sided[i])
                  for i, t in enumerate(qo.test)]
    co_, cn_ = pd.read_csv(o / '04_projection' / 'age_axis_crossplatform.csv'), pd.read_csv(n / '04_projection' / 'age_axis_crossplatform.csv')
    res['crossplatform_cosine'] = dict(orig=float(co_.cosine.iloc[0]), new=float(cn_.cosine.iloc[0]), spearman_orig=float(co_.spearman.iloc[0]),
                                       spearman_new=float(cn_.spearman.iloc[0]))
    s3o, s3n = pd.read_csv(o / '08_source_data' / 'Supp_S3_age_axis.csv'), pd.read_csv(n / '08_source_data' / 'Supp_S3_age_axis.csv')
    res['Supp_S3_a_CT_max_abs_change'] = float((s3o.a_CT - s3n.a_CT).abs().max())
    res['Supp_S3_a_MRI_vs_fig1_delta_max_abs_diff'] = float(np.abs(s3n.a_MRI.to_numpy() -
                                                              pd.read_csv(RUN / '02_fig1_edge_gam' / S / 'edge_age_effects_gam.csv').delta_std.to_numpy()).max())
    so, sn = pd.read_csv(o / '08_source_data' / 'Supp_S7_sensitivity.csv'), pd.read_csv(n / '08_source_data' / 'Supp_S7_sensitivity.csv')
    so.assign(version='orig').pipe(lambda x: pd.concat([x, sn.assign(version='new')])).to_csv(rd / 'comparison_sensitivity_branches.csv', index=False)
    res['decision_unchanged'] = bool(res['cosine_A_new_vs_orig'] >= .98 and res['c_cosine_CI_exclude_0'])
    return res


def main():
    ensure_dirs()
    allres = {}
    for S in ['E7', 'EX']:
        n = run_sample(S)
        allres[S] = dict(n_PETMRI=n, **compare(S))
        print(S, {k: allres[S][k] for k in ['n_PETMRI', 'norm_a_new', 'cosine_A_new_vs_orig', 'c_cosine_CI_exclude_0', 'decision_unchanged']}, flush=True)
    js(allres, RUN / '03_R5' / 'r5_comparison.json')
    for S, dst in [('E7', RUN / '07_source_data' / 'r5' / 'E7')]:
        dst.mkdir(parents=True, exist_ok=True)
        for f in (RUN / '03_R5' / S / '08_source_data').glob('*.csv'):
            shutil.copy(f, dst / f.name)
        shutil.copy(RUN / '03_R5' / S / '08_source_data' / 'Supp_S3_age_axis.csv', RUN / '07_source_data' / 'fig1' / 'E7' / 'Supp_S3_age_axis.csv')


if __name__ == '__main__':
    main()
