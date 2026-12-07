"""Run make_figure1.py / make_figure2.py exactly as in the Prompt and, from the same figure object, also export every
panel (a-f) as its own vector PDF + 450 dpi PNG (crop of the full figure; nothing is redrawn).
Outputs: ../fig1, ../fig2 (full figures, as before) and ../panels/{Figure1,Figure2}/Fig?x.{pdf,png}.
Usage: python export_panels.py"""
import sys
import runpy
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.figure as mfig
from matplotlib.transforms import Bbox

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
SRC = Path("/mnt/HDD_1/HDD2_users/hanfei/age/sensitivity_extreme_scans/runs/33be5720fd2d/07_source_data")

# panel boxes in mm (x0, y0, x1, y1), origin top-left; derived from the axmm()/tag() coordinates of each script
BOXES = {
    "Figure1": dict(H=159, prefix="Fig1", boxes={"a": (0, 0, 76.5, 86), "b": (76.5, 0, 134.8, 86), "c": (134.8, 0, 183, 86),
                                                 "d": (0, 86, 51.5, 159), "e": (51.5, 86, 117.5, 159), "f": (117.5, 86, 183, 159)}),
    "Figure2": dict(H=158, prefix="Fig2", boxes={"a": (0, 0, 109, 85), "b": (109, 0, 183, 85), "c": (0, 85, 42, 158),
                                                 "d": (42, 85, 72, 158), "e": (72, 85, 129, 158), "f": (129, 85, 183, 158)}),
}
_orig = mfig.Figure.savefig
STATE = {}


def _hook(self, fname, *a, **k):
    _orig(self, fname, *a, **k)
    name = Path(str(fname)).stem              # Figure1 / Figure2 / Figure2_pearson
    if not str(fname).endswith(".pdf") or name not in STATE.get("targets", ()):
        return
    spec = BOXES[name.split("_")[0]]
    W = self.get_figwidth() * 25.4
    assert abs(self.get_figheight() * 25.4 - spec["H"]) < 0.01 and abs(W - 183) < 0.01, "figure size changed"
    d = OUT / "panels" / name
    d.mkdir(parents=True, exist_ok=True)
    for p, (x0, y0, x1, y1) in spec["boxes"].items():
        bb = Bbox([[x0 / 25.4, (spec["H"] - y1) / 25.4], [x1 / 25.4, (spec["H"] - y0) / 25.4]])
        for ext in ("pdf", "png"):
            _orig(self, d / f"{spec['prefix']}{p}.{ext}", dpi=450, bbox_inches=bb)
    print(f"panels written: {d}", flush=True)


mfig.Figure.savefig = _hook


def run(script, args, targets):
    STATE["targets"] = targets
    sys.argv = [script] + args
    runpy.run_path(str(HERE / script), run_name="__main__")


if __name__ == "__main__":
    run("make_figure1.py", ["--mode", "server", "--gam-run", str(SRC / "fig1/E7"), "--age-axis", str(SRC / "fig1/E7/Supp_S3_age_axis.csv"),
                            "--n-ct", "220", "--out", str(OUT / "fig1")], ("Figure1",))
    for corr, tgt in (("spearman", "Figure2"),):          # Pearson version dropped (2026-11-29)
        run("make_figure2.py", ["--corr", corr, "--mri-run", str(SRC / "fig2/PETMRI_E7"), "--ct-run", str(SRC / "fig2/PETCT_scanner"),
                                "--out", str(OUT / "fig2")], (tgt,))
