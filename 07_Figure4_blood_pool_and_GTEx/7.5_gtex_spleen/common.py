"""Shared paths and image helpers for the spleen H&E pipeline (Figure 4, step 6).

Working resolution: 4 um/px (white pulp nodules are 0.2-1 mm, i.e. 50-250 px).
Ages and sex come from the Figure 4 spleen sample list (GTEx v8 SubjectPhenotypes bins), never from IDC PatientAge.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import io
import json
from pathlib import Path

import numpy as np
import pydicom
from pydicom.encaps import generate_frames
from PIL import Image
from scipy import ndimage as ndi
from skimage import morphology

Image.MAX_IMAGE_PIXELS = None
BASE = Path('/mnt/HDD_1/HDD2_users/hanfei/基因关联')
DICOM = BASE / 'Data/GTEx_HE_spleen/dicom'
META = Path('/mnt/HDD_1/HDD2_users/hanfei/GTEx_v8/results/GTEx_glucose_expression_preprocessed/spleen/sample_metadata.csv')
SAMPLE_ATTR = Path('/mnt/HDD_1/HDD2_users/hanfei/GTEx_v8/raw/metadata/GTEx_v8_SampleAttributes.txt')
GCT = BASE / 'Data/GTEx_v8_counts/gene_reads_2017-06-05_v8_spleen.gct.gz'
RES = BASE / 'spleen/results'
EXTRACT = RES / '01_extract'
SEGMENT = RES / '02_segment'
UM = 4.0                      # um per pixel of the working image
SMOOTH_UM = 25.0              # smoothing of stain maps (a few lymphocyte diameters)
N_WORKERS = 4                 # server rule: at most 4 cores


def mm2(npx):
    return npx * (UM / 1000) ** 2


def read_slide(donor_dir, target_um=UM):
    """Return (rgb uint8 at target_um, source um/px). Uses the coarsest pyramid level not coarser than target."""
    levels = []
    for f in sorted(Path(donor_dir).glob('*.dcm')):
        ds = pydicom.dcmread(f, stop_before_pixels=True)
        if 'VOLUME' not in ds.ImageType:
            continue
        sp = float(ds.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].PixelSpacing[0]) * 1000
        levels.append((sp, f))
    ok = [lv for lv in levels if lv[0] <= target_um * 1.01]
    if not ok:
        raise RuntimeError(f'no pyramid level <= {target_um} um in {donor_dir}: {levels}')
    sp, f = max(ok)
    ds = pydicom.dcmread(f)
    if ds.get('DimensionOrganizationType', 'TILED_FULL') != 'TILED_FULL':
        raise RuntimeError(f'not TILED_FULL: {f}')
    W, H, tw, th = int(ds.TotalPixelMatrixColumns), int(ds.TotalPixelMatrixRows), int(ds.Columns), int(ds.Rows)
    nx, ny = -(-W // tw), -(-H // th)
    img = np.full((ny * th, nx * tw, 3), 255, np.uint8)
    for i, fr in enumerate(generate_frames(ds.PixelData, number_of_frames=int(ds.NumberOfFrames))):
        y, x = divmod(i, nx)
        img[y * th:(y + 1) * th, x * tw:(x + 1) * tw] = np.asarray(Image.open(io.BytesIO(fr)).convert('RGB'))
    img = img[:H, :W]
    out = (max(1, round(W * sp / target_um)), max(1, round(H * sp / target_um)))
    if out != (W, H):
        img = np.asarray(Image.fromarray(img).resize(out, Image.BOX))
    return img, sp


def background_io(rgb):
    """Per-channel white level (99th percentile of a pixel subsample, clipped to 200-255)."""
    rng = np.random.default_rng(0)
    px = rgb.reshape(-1, 3)[rng.integers(0, rgb.shape[0] * rgb.shape[1], 400_000)]
    return np.clip(np.percentile(px, 99, axis=0), 200, 255).astype(np.float32)


def optical_density(rgb, io_):
    return -np.log(np.clip(rgb.astype(np.float32), 1, None) / io_[None, None, :])


def tissue_mask(od):
    m = od.max(2) > 0.15
    m = morphology.binary_closing(m, morphology.disk(8))
    m = morphology.remove_small_objects(m, int(0.05 / (UM / 1000) ** 2))         # < 0.05 mm2 debris
    m = morphology.remove_small_holes(m, int(0.01 / (UM / 1000) ** 2))          # fill holes < 0.01 mm2
    return m


def macenko(od, mask, beta=0.15, alpha=1.0):
    """Stain matrix (rows: H, E; unit OD vectors) and 99th-percentile concentrations (Macenko 2009)."""
    rng = np.random.default_rng(0)
    x = od[mask]
    x = x[(x > beta).all(1)]
    if len(x) > 300_000:
        x = x[rng.choice(len(x), 300_000, replace=False)]
    _, vec = np.linalg.eigh(np.cov(x.T))
    v = vec[:, [2, 1]]
    v[:, 0] *= np.sign(v[0, 0]) or 1
    v[:, 1] *= np.sign(v[0, 1]) or 1
    t = x @ v
    phi = np.arctan2(t[:, 1], t[:, 0])
    lo, hi = np.percentile(phi, [alpha, 100 - alpha])
    v1 = v @ np.array([np.cos(lo), np.sin(lo)])
    v2 = v @ np.array([np.cos(hi), np.sin(hi)])
    he = np.array([v1, v2]) if v1[0] > v2[0] else np.array([v2, v1])      # H has the larger red-channel OD
    he = he / np.linalg.norm(he, axis=1, keepdims=True)
    c = x @ np.linalg.pinv(he)
    return he.astype(np.float32), np.percentile(c, 99, axis=0).astype(np.float32)


def concentrations(od, he):
    """H and E concentration maps (float32, same HxW)."""
    c = od.reshape(-1, 3) @ np.linalg.pinv(he).astype(np.float32)
    return c[:, 0].reshape(od.shape[:2]), c[:, 1].reshape(od.shape[:2])


def smooth_within(x, mask, sigma_px):
    """Normalised convolution: Gaussian mean of x over mask only (no bleeding from glass at the tissue edge)."""
    m = mask.astype(np.float32)
    num = ndi.gaussian_filter(x * m, sigma_px)
    den = ndi.gaussian_filter(m, sigma_px)
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0).astype(np.float32)


def load_extract(donor):
    d = EXTRACT / donor
    rgb = np.asarray(Image.open(d / 'rgb4.jpg').convert('RGB'))
    tis = np.asarray(Image.open(d / 'tissue.png')) > 0
    info = json.loads((d / 'stain.json').read_text())
    return rgb, tis, info


def stain_features(rgb, tis, info):
    """Smoothed raw H and E concentration maps of one slide (not yet intensity-normalised)."""
    od = optical_density(rgb, np.array(info['io'], np.float32))
    h, e = concentrations(od, np.array(info['he'], np.float32))
    s = SMOOTH_UM / UM
    return smooth_within(h, tis, s), smooth_within(e, tis, s)


def pilot_donors(meta, per_bin=4):
    """Deterministic pilot set: first `per_bin` donor IDs of each age bin (70-79 pooled with 60-69)."""
    b = meta.age_bin.replace({'70-79': '60-69'})
    return sorted(meta.assign(b=b).sort_values('donor_id').groupby('b').head(per_bin).donor_id)
