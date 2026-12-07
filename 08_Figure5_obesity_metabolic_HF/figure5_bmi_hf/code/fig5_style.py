"""Shared Figure 5 style (Figure 1-4 conventions: Arial 5-7 pt, pdf.fonttype 42, axmm()/tag())."""
import logging
import matplotlib as mpl
import matplotlib.pyplot as plt

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
RED, RED_L, BLUE, GREY, INK, MUTED = "#B2182B", "#D6604D", "#2166AC", "#BDBDBD", "#222222", "#6B6B6B"
HF, HF_L, LIGHT = "#5E3C99", "#B2ABD2", "#ECECEC"
CMAP = mpl.colormaps["RdBu_r"]
mpl.rcParams.update({
    "font.family": ["Arial"], "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.fallback": None,  # all text in Arial (2026-12-06)
     "font.size": 6.5,
    "axes.labelsize": 6.3, "xtick.labelsize": 5.8, "ytick.labelsize": 5.8, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.2,
    "ytick.major.size": 2.2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
})
NAMES = ['brain', 'spleen', 'kidney', 'liver', 'stomach', 'pancreas', 'adrenal_glands', 'lung', 'thyroid_gland',
         'intestine', 'heart', 'subcutaneous_fat', 'torso_fat', 'skeletal_muscle', 'vertebrae']
DISPLAY = {'brain': 'Brain', 'spleen': 'Spleen', 'kidney': 'Kidneys', 'liver': 'Liver', 'stomach': 'Stomach',
           'pancreas': 'Pancreas', 'adrenal_glands': 'Adrenal glands', 'lung': 'Lungs', 'thyroid_gland': 'Thyroid',
           'intestine': 'Intestine', 'heart': 'Heart', 'subcutaneous_fat': 'Subcutaneous fat',
           'torso_fat': 'Visceral fat', 'skeletal_muscle': 'Skeletal muscle', 'vertebrae': 'Vertebrae'}


class MMFig:
    def __init__(self, w_mm, h_mm):
        self.W, self.H = w_mm, h_mm
        self.fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4))

    def axmm(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H], **kw)

    def tag(self, x, y, letter):
        self.fig.text(x / self.W, 1 - y / self.H, letter, fontsize=8, fontweight="bold", va="top")

    def txt(self, x, y, s, **kw):
        kw.setdefault("fontsize", 5.0); kw.setdefault("color", MUTED); kw.setdefault("va", "top")
        return self.fig.text(x / self.W, 1 - y / self.H, s, **kw)


def despine(ax, left=True):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_visible(left)
