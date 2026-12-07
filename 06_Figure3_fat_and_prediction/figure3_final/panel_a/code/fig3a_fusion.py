"""Figure 3 a, axial alternative as PET/MR fusion.
Background: native Dixon water + fat magnitude (approximately in-phase, T1-like anatomy, 0.91 x 0.91 x 2 mm), sampled in scanner (world)
coordinates on a 1 mm display grid through the pancreas centroid. Simultaneous PET/MR shares scanner coordinates; native and the
pipeline's PET-registered MR agree equally well with the PET body outline (checked; see report), so the native high-resolution image is used.
Overlay: PET SUV (same 0-5 window), standard PET 'hot' colour map, opacity rising with SUV, white outside the body with SUV-dependent opacity. Contours: the age-analysis masks (PET space).
Reads ../private/ only for file locations; writes no identity."""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np                                  # noqa: E402
import pandas as pd                                 # noqa: E402
import nibabel as nib                               # noqa: E402
from scipy import ndimage                           # noqa: E402
import fig3a_select as fs                           # noqa: E402  frozen loaders / masks / body mask
import fig3a_render as fr                           # noqa: E402  style, axmm, KDE, distribution drawing
from fig3a_render import plt, mpl, axmm, INK, MUTED, PANC, MUSC, EDGE   # noqa: E402
import matplotlib.patheffects as pe                 # noqa: E402

OUT, PRIV = fs.OUT, fs.PRIV
R8MAP = fs.R8 / '00_mapping' / 'mapping_PETMRI.csv'
PET_CMAP = mpl.colormaps['hot']          # standard PET hot: black -> red -> yellow -> white
FUSION_ALPHA = 0.6


def sample(vol, aff, world, order=1):
    """Trilinear sample of a (sub)volume at world points (N x 3)."""
    v = nib.affines.apply_affine(np.linalg.inv(aff), world).T
    return ndimage.map_coordinates(vol, v, order=order, cval=0.0, mode='constant')


def mr_plane(path, world):
    im = nib.load(path)
    v = nib.affines.apply_affine(np.linalg.inv(im.affine), world)
    k0 = max(int(np.floor(v[:, 2].min())) - 1, 0); k1 = min(int(np.ceil(v[:, 2].max())) + 1, im.shape[2] - 1)
    blk = np.asarray(im.dataobj[:, :, k0:k1 + 1], dtype=np.float32)
    sub = im.affine @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, k0], [0, 0, 0, 1]], float)
    return sample(blk, sub, world)


def pick_slice(pm):
    """Axial slice through the pancreas where the (PET-space, age-analysis) pancreas mask is ONE connected piece (4-connectivity)
    with the largest area; ties -> closest to the 3D centroid. Avoids showing the pancreas cut into separate pieces."""
    pc = np.argwhere(pm).mean(0)[2]
    cand = []
    for k in np.flatnonzero(pm.any((0, 1))):
        lab, n = ndimage.label(pm[:, :, k])
        cand.append((int(k), int(n), int(pm[:, :, k].sum())))
    single = [c for c in cand if c[1] == 1]
    assert single, 'no axial slice with a single-piece pancreas'
    k = sorted(single, key=lambda c: (-c[2], abs(c[0] - pc)))[0][0]
    kc = int(round(pc))
    return k, dict(chosen_slice=k, chosen_area_vox=[c for c in cand if c[0] == k][0][2], centroid_slice=kc,
                   centroid_slice_pieces=[c for c in cand if c[0] == kc][0][1] if any(c[0] == kc for c in cand) else None,
                   n_slices_with_pancreas=len(cand), n_single_piece_slices=len(single),
                   offset_from_centroid_mm=float((k - pc) * 2.8))


def prepare_fusion(r, mp):
    img = nib.load(r.pet)
    can = nib.as_closest_canonical(img)
    pet, O, T, zm, grid_ok = fs.load_volumes(r)
    M = fs.masks(O, T)
    B = fs.body_mask(O, T, pet)
    pet = np.where(np.isfinite(pet), pet, 0)
    kz, slice_info = pick_slice(M['pancreas'])
    bx = np.flatnonzero(B[:, :, kz].any(1)); by = np.flatnonzero(B[:, :, kz].any(0))
    lo = nib.affines.apply_affine(can.affine, [bx.min(), by.min(), kz]) - [10, 10, 0]
    hi = nib.affines.apply_affine(can.affine, [bx.max(), by.max(), kz]) + [10, 10, 0]
    xs = np.arange(hi[0], lo[0], -1.0)        # columns: patient right (larger x in RAS) -> left  (radiological)
    ys = np.arange(hi[1], lo[1], -1.0)        # rows: anterior -> posterior
    X, Y = np.meshgrid(xs, ys)
    world = np.stack([X.ravel(), Y.ravel(), np.full(X.size, lo[2])], 1)
    shp = X.shape
    D = dict(suv=sample(pet, can.affine, world).reshape(shp), body=sample(B.astype(np.float32), can.affine, world).reshape(shp),
             **{n: sample(M[n].astype(np.float32), can.affine, world).reshape(shp) for n in EDGE})
    mr = mr_plane(mp.water, world) + mr_plane(mp.fat, world)
    D['mr'] = mr.reshape(shp)
    p99 = float(np.percentile(D['mr'][D['body'] >= .5], 99.0))
    mb = ndimage.binary_fill_holes(ndimage.binary_opening(D['mr'] > 0.08 * p99, iterations=2))
    lab, nl = ndimage.label(mb)
    if nl > 1:
        sz = ndimage.sum(mb, lab, range(1, nl + 1)); mb = np.isin(lab, 1 + np.flatnonzero(sz >= 0.01 * sz.max()))
    inside = (D['body'] >= .5) & mb                                    # MR body outline (avoids a dark rim of air)
    D['mr_window'] = [0.0, p99]
    lab, nl = ndimage.label(inside)                                    # torso = largest connected body component on the slice
    torso = lab == (1 + int(np.argmax(ndimage.sum(inside, lab, range(1, nl + 1))))) if nl else inside
    D['skeletal_muscle'] = D['skeletal_muscle'] * torso                # no muscle outline on the arms
    D['torso'] = torso
    D['suv'] = np.where(inside, D['suv'], np.nan); D['mr'] = np.where(inside, D['mr'], np.nan)
    return D, dict(slice_world_z=float(lo[2]), grid_ok=grid_ok, **slice_info), dict(pmask=M['pancreas'].astype(np.float32), aff=can.affine, kz=kz)


def draw_fusion(ax, D, scale, vmax, bar):
    mr = (D['mr'] - D['mr_window'][0]) / (D['mr_window'][1] - D['mr_window'][0])
    rgb = np.dstack([np.clip(np.nan_to_num(mr, nan=1.0), 0, 1)] * 3)
    rgb[np.isnan(D['mr'])] = 1.0                                       # outside the body: white
    s = np.clip(np.nan_to_num(D['suv']) / vmax, 0, 1)
    a = np.where(np.isnan(D['suv']), 0, 0.75 * np.clip((s - 0.06) / 0.30, 0, 1))   # transparent below 6% of the window, max 0.75
    col = PET_CMAP(s)[..., :3]
    out = rgb * (1 - a[..., None]) + col * a[..., None]
    h, w = out.shape[:2]
    ax.imshow(out, origin='upper', extent=(0, w, h, 0), interpolation='bilinear')
    for n, c, ls, lw, hw in [('skeletal_muscle', MUSC, (0, (2.2, 1.4)), 0.6, 1.1), ('pancreas', PANC, '-', 0.8, 1.5)]:
        halo = [pe.Stroke(linewidth=hw, foreground='white', alpha=0.75), pe.Normal()]
        for cc in fr.contours(D[n]):
            ax.plot(cc[:, 1], cc[:, 0], color=c, lw=lw, ls=ls, path_effects=halo, solid_capstyle='round')
    ax.set_xlim(scale[0]); ax.set_ylim(scale[1]); ax.set_axis_off()
    if bar:
        x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
        bx = x1 - 0.04 * (x1 - x0) - 100; by = min(y0 - 0.03 * (y0 - y1), h + 18)   # below the image, bottom right
        ax.plot([bx, bx + 100], [by, by], color=INK, lw=1.0, solid_capstyle='butt')
        ax.text(bx + 50, by - 4, '10 cm', ha='center', va='bottom', fontsize=5.5, color=INK)


ZOOM_MM = (120.0, 84.0)        # left-right x anterior-posterior extent of the pancreas zoom
ZOOM_STEP = 0.5                # display grid (native Dixon 0.91 x 0.91 x 2 mm)
FF_WINDOW = (0.0, 30.0)        # Dixon signal fat fraction (%), kept in the npz
FAT_WINDOW = (0.0, 40.0)       # Dixon fat-only (kept in the npz): % of subcutaneous-fat signal
T1_WINDOW = (0.0, 120.0)       # T1 in-phase display: % of the person's subcutaneous-fat signal on this slice (same for both)


def prepare_zoom(mp, z0, ex):
    """T1-weighted in-phase image (same 3D T1 Dixon acquisition) around the pancreas at the fusion slice level, NATIVE pixels
    (0.91 mm, no resampling of the image). Pancreas outline = the SAME age-analysis PET-space mask as the fusion column, sampled at
    the same plane (world z = z0) on the MR pixel grid. Intensity scaled to the median in-phase signal of visceral adipose tissue
    (MR tissue label 2) on the same MR slice (slab of +-5 slices if fewer than 300 pixels)."""
    ipf = sorted(Path(mp.case_dir).glob('*wfi3d_ip.nii*'))
    assert len(ipf) == 1, 'in-phase image not found'
    ip = nib.load(ipf[0])
    assert nib.aff2axcodes(ip.affine) == ('L', 'P', 'S')
    sp = float(abs(ip.affine[0, 0])); assert np.isclose(sp, abs(ip.affine[1, 1]))
    kz = int(round(nib.affines.apply_affine(np.linalg.inv(ip.affine), [0, 0, z0])[2]))
    # centre: bounding-box centre of the PET-space pancreas mask on the chosen slice (whole organ cross-section in view)
    pa = np.argwhere(ex['pmask'][:, :, ex['kz']] > 0); pk = (pa.min(0) + pa.max(0)) / 2
    cw = nib.affines.apply_affine(ex['aff'], [pk[0], pk[1], ex['kz']])
    ic, jc, _ = np.round(nib.affines.apply_affine(np.linalg.inv(ip.affine), cw)).astype(int)
    hi_, hj = int(round(ZOOM_MM[0] / 2 / sp)), int(round(ZOOM_MM[1] / 2 / sp))
    i0, i1 = max(ic - hi_, 0), min(ic + hi_, ip.shape[0]); j0, j1 = max(jc - hj, 0), min(jc + hj, ip.shape[1])
    ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing='ij')
    world = nib.affines.apply_affine(ip.affine, np.stack([ii, jj, np.full_like(ii, kz)], -1).reshape(-1, 3))
    world[:, 2] = z0                                                   # exactly the fusion plane
    pfrac = sample(ex['pmask'], ex['aff'], world).reshape(ii.shape)
    ipsl = np.asarray(ip.dataobj[:, :, kz], dtype=np.float32)
    tis_img = nib.load(mp.tissue_seg)
    vat = np.asarray(tis_img.dataobj[:, :, kz]) == 2; slab = False
    vals = ipsl[vat]
    if vat.sum() < 300:
        k0, k1 = max(kz - 5, 0), min(kz + 6, ip.shape[2])
        vals = np.asarray(ip.dataobj[:, :, k0:k1], dtype=np.float32)[np.asarray(tis_img.dataobj[:, :, k0:k1]) == 2]; slab = True
    vat_ref = float(np.median(vals))
    wat = np.asarray(nib.load(mp.water).dataobj[i0:i1, j0:j1, kz], dtype=np.float32)
    fat = np.asarray(nib.load(mp.fat).dataobj[i0:i1, j0:j1, kz], dtype=np.float32)
    den = wat + fat
    ff = np.where(den > 0, 100 * fat / np.where(den > 0, den, 1), np.nan)
    # L-P-S grid: axis 0 -> patient left, axis 1 -> posterior; transpose = rows anterior->posterior, columns patient right->left
    return dict(t1=(100 * ipsl[i0:i1, j0:j1] / vat_ref).T, t1_pancreas=pfrac.T, t1_step=sp, ff=ff.T, vat_ref=vat_ref,
                n_vat=int(len(vals)), vat_slab=slab, mr_slice=kz)


def draw_zoom(ax, Z, ff_value, bar):
    st = Z['t1_step']; h, w = Z['t1'].shape
    ax.imshow(Z['t1'], cmap='gray', vmin=T1_WINDOW[0], vmax=T1_WINDOW[1], interpolation='lanczos',
              origin='upper', extent=(0, w * st, h * st, 0))
    up = 4                                                             # smooth outline (PET mask fraction on the MR grid)
    for cc in fr.contours(ndimage.zoom(Z['t1_pancreas'], up, order=1)):
        ax.plot((cc[:, 1] / up + 0.5) * st, (cc[:, 0] / up + 0.5) * st, color=PANC, lw=0.7, solid_capstyle='round')
    Z = dict(Z, step=st, img=Z['t1'])
    dark = [pe.Stroke(linewidth=1.4, foreground='black', alpha=0.8), pe.Normal()]
    ax.text(2.5, 2.5, f'Pancreas FF {ff_value:.1f}%', color='white', fontsize=5.5, ha='left', va='top', path_effects=dark)
    if bar:
        W = w * Z['step']; H = h * Z['step']
        light = [pe.Stroke(linewidth=1.6, foreground='white', alpha=0.8), pe.Normal()]
        ax.plot([W - 4 - 20, W - 4], [H - 4, H - 4], color=INK, lw=1.0, solid_capstyle='butt')
        ax.text(W - 14, H - 6, '2 cm', color=INK, fontsize=5.0, ha='center', va='bottom', path_effects=light)
    ax.set_xlim(0, w * Z['step']); ax.set_ylim(h * Z['step'], 0); ax.set_axis_off()


def torso_crop(D, margin=8):
    """Crop the 1 mm fusion arrays to the torso bounding box + margin (mm)."""
    t = D['torso']; r = np.flatnonzero(t.any(1)); c = np.flatnonzero(t.any(0))
    r0, r1 = max(r.min() - margin, 0), min(r.max() + margin + 1, t.shape[0])
    c0, c1 = max(c.min() - margin, 0), min(c.max() + margin + 1, t.shape[1])
    out = {k: (v[r0:r1, c0:c1] if isinstance(v, np.ndarray) and v.shape == t.shape else v) for k, v in D.items()}
    return out


def panel(P, T, y, o, f, vmax=5.0, note=None):
    """78 x 60 mm: PET/MR fusion (left, younger above older) | SUV distributions (right). No title, no footnote."""
    fig = plt.figure(figsize=(78 / 25.4, 60 / 25.4))
    ry, ro = T.loc[y], T.loc[o]
    lims, s = fr.fit_limits([P[y]['mr'], P[o]['mr']], 39, 22.5)
    for k, (c, r, y0) in enumerate([(y, ry, 5.5), (o, ro, 31.0)]):
        ax = axmm(fig, 1.0, y0, 39, 22.5)
        draw_fusion(ax, P[c], lims[k], vmax, bar=(k == 1))
        fig.text(20.5 / 78, 1 - (y0 - 0.4) / 60, f"{'Younger' if k == 0 else 'Older'} ({int(r.age)} y)", ha='center', va='bottom',
                 fontsize=6.0, color=INK)
    cax = axmm(fig, 41.2, 32.5, 1.2, 12)
    cb = mpl.colorbar.ColorbarBase(cax, cmap=PET_CMAP, norm=mpl.colors.Normalize(0, vmax), orientation='vertical')
    cb.set_ticks([0, vmax]); cb.ax.tick_params(labelsize=5, length=1.5, pad=1); cb.outline.set_linewidth(0.4)
    cax.set_title('SUV', fontsize=5, pad=5.5)
    xmax = fr.xrange_of(fr.P_ALL, [y, o]); grid = np.linspace(0, xmax, 600)
    ymax = 1.08 * max(fr.wkde(*fr.P_ALL[c]['dist'][n], grid)[0].max() for c in [y, o] for n in EDGE)
    a1 = axmm(fig, 48.0, 4.5, 27, 17); a2 = axmm(fig, 48.0, 25.0, 27, 17)
    fr.draw_dist(a1, fr.P_ALL[y]['dist'], grid, xmax, ry.ED, ry.W_from_cache, 'Younger', True, False, ymax)
    fr.draw_dist(a2, fr.P_ALL[o]['dist'], grid, xmax, ro.ED, ro.W_from_cache, 'Older', False, True, ymax)
    if note:
        fig.text(1.0 / 78, 1 - 59.2 / 60, note, fontsize=5, color='#B2182B', va='bottom')
    fig.savefig(f, dpi=600); fig.savefig(str(f)[:-4] + '.png', dpi=600)
    plt.close(fig)
    return s


def main():
    T, P_all, st = fr.load(); fr.P_ALL = P_all
    rs = json.load(open(PRIV / 'render_state.json'))
    y, o = rs['primary']['young'], rs['primary']['old']
    pool = fs.subject_pool().set_index('PID')
    mp = pd.read_csv(R8MAP).set_index('PID')
    Ti = T.set_index('code')
    P, info, Z = {}, {}, {}
    for c in [y, o]:
        pid = Ti.loc[c, 'PID']
        r = pool.loc[pid]; r = r.copy(); r['PID'] = pid
        D, inf, ex = prepare_fusion(r, mp.loc[pid]); P[c] = D; info[c] = inf
    old = OUT / 'Figure3a_axial.pdf'
    if old.exists() and not (OUT / 'Figure3a_axial_PETonly.pdf').exists():
        old.rename(OUT / 'Figure3a_axial_PETonly.pdf')                 # keep the PET-only version
    s = panel(P, Ti, y, o, OUT / 'Figure3a_axial.pdf')
    panel(P, Ti, y, o, OUT / 'Figure3a_axial_window0-2.5_comparison.pdf', vmax=2.5,
          note='COMPARISON ONLY: SUV window 0–2.5 (spec: 0–5)')
    z = dict(np.load(OUT / 'fig3a_slices.npz'))
    for c in [y, o]:
        z[f'{c}_axl_fusion_mr'] = P[c]['mr'].astype(np.float32); z[f'{c}_axl_fusion_mr_window'] = np.array(P[c]['mr_window'])
        z[f'{c}_axl_fusion_suv'] = P[c]['suv'].astype(np.float32)
        for k_ in [k_ for k_ in list(z) if k_.startswith(f'{c}_zoom_')]:
            del z[k_]                                                  # MRI zoom column removed
        for k_ in [k_ for k_ in list(z) if k_.startswith(f'{c}_axl_fusion_contour_')]:
            del z[k_]
        for n in EDGE:
            for k, cc in enumerate(fr.contours(P[c][n])):
                z[f'{c}_axl_fusion_contour_{n}_{k}'] = cc.astype(np.float32)
    np.savez_compressed(OUT / 'fig3a_slices.npz', **z)
    json.dump(dict(scale=s, info=info), open(PRIV / 'fusion_state.json', 'w'), indent=2)
    print('fusion done', s)


if __name__ == '__main__':
    main()
