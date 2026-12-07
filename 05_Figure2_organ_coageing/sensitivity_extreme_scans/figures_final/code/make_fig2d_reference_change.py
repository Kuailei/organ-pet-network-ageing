"""Source table for Figure 2d: each organ's mean ageing trajectory relative to the young reference.

value(organ, age) = [f_organ(age) - mean young-reference score] / SD(residuals of the organ)

  f_organ        non-reference GAM (score ~ s(age, cr, k=6) + male + BMI_c, n = 733, 45-88 y),
                 evaluated at the cohort's mean sex and mean BMI (organ_gam_predictions.csv)
  reference      participants < 45 y.  Their scores are adjusted to the non-reference cohort's mean
                 sex and BMI with the GAM's own sex and BMI coefficients, then averaged.
                 Reference participants flagged by the EX screening rules are left out of this mean
                 (one of them, flagged C4, has organ scores up to ~470 robust SD from the other
                 reference participants and would shift the baseline of spleen and kidney by ~1 SD).
  SD             SD of the organ's GAM residuals (the unit of Figure 2a).

Also writes each organ's age-term P value from the 45-88 y fit (panel d) and the 20-88 y fit
(trajectory similarity on the x axis of panel e).

Usage: python make_fig2d_reference_change.py --run <runs/<id>> --out <figures_final/fig2>
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="sensitivity_extreme_scans/runs/<id>")
ap.add_argument("--out", required=True)
a = ap.parse_args()
run, out = Path(a.run), Path(a.out)
R = run / "04_fig2_coaging/PETMRI_E7"

S = pd.read_csv(R / "organ_scores.csv").merge(
    pd.read_csv(run / "02_fig1_edge_gam/E7/analysis_subjects.csv")[["PID", "age", "gender", "BMI"]], on="PID")
organs = [c for c in S.columns if c not in ("PID", "is_ref", "age", "gender", "BMI")]
S["male"] = S.gender.eq("M").astype(float)
ex = set(pd.read_csv(run / "01_screening/EX.csv").PID)
non = S[~S.is_ref].set_index("PID")
ref_all = S[S.is_ref]
ref = ref_all[~ref_all.PID.isin(ex)]
adj = pd.read_csv(R / "gam_nonref/organ_gam_adjusted.csv").set_index("PID").loc[non.index]
res = pd.read_csv(R / "gam_nonref/organ_gam_residuals.csv")
res = res.set_index("PID").loc[non.index] if "PID" in res.columns else res
pred = pd.read_csv(R / "gam_nonref/organ_gam_predictions.csv").pivot_table(index="roi", columns="age", values="predicted")

X = np.c_[non.male - non.male.mean(), non.BMI - non.BMI.mean()]
rows, base = [], []
for o in organs:
    # adjusted = y - b_male*(male - mean) - b_BMI*BMI_c  ->  recover the two GAM coefficients exactly
    b, *_ = np.linalg.lstsq(X, (non[o] - adj[o]).to_numpy(), rcond=None)
    assert np.abs(X @ b - (non[o] - adj[o]).to_numpy()).max() < 1e-8, o
    y_ref = ref[o] - b[0] * (ref.male - non.male.mean()) - b[1] * (ref.BMI - non.BMI.mean())
    sd = float(res[o].std(ddof=1))
    base.append(dict(organ=o, reference_mean=y_ref.mean(), reference_n=len(y_ref),
                     reference_n_excluded_EX=len(set(ref_all.PID) & ex), residual_sd=sd,
                     b_male=b[0], b_BMI=b[1]))
    for age, v in pred.loc[o].items():
        rows.append(dict(organ=o, age=age, change_sd=(v - y_ref.mean()) / sd))

p_ = {}
for fit in ("gam_nonref", "gam_all"):
    st = pd.read_csv(R / fit / "organ_gam_statistics.csv").set_index("roi")
    p_[f"p_age_{fit}"] = st.p_age
    p_[f"edf_{fit}"] = st.edf
pd.DataFrame(rows).to_csv(out / "Fig2_source_panel_d.csv", index=False)
pd.DataFrame(base).merge(pd.DataFrame(p_), left_on="organ", right_index=True).to_csv(
    out / "Fig2_source_organ_age_terms.csv", index=False)
print(pd.DataFrame(rows).pivot(index="organ", columns="age", values="change_sd").iloc[:, [0, -1]].round(2))
